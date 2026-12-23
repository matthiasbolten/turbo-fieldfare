import Foundation
@testable import TurboFieldfare

/// Token-by-token CPU forward pass of Qwen4, written from mlx-lm's
/// `qwen4_exp` (`layers.py`, `model.py`) in the pack's conventions. It rounds
/// to FP16 where the GPU path stores FP16 (GEMV inputs and outputs, KV cache,
/// block outputs), so the comparison measures kernel arithmetic, not storage.
final class Qwen4Reference {
    private let w: [String: [Float]]
    private let experts: [[(gate: [Float], up: [Float], down: [Float])]]
    private let tables: [[Float]]
    private let cfg: ArchConfig
    private let q: Qwen4Config
    private var hasher: Qwen4NGramHasher
    private let eps: Float

    // State.
    private var position = 0
    /// (t, h, w) of every row so far; what the ropes use.
    private var thw: [[Int]] = []
    private var kCache: [Int: [[Float]]] = [:]
    private var vCache: [Int: [[Float]]] = [:]
    private var convTail: [Int: [[Float]]] = [:]
    private var deltaState: [Int: [Float]] = [:]
    private var pleHistory: [[Float]]
    private var rawIndexKeys: [Int: [[Float]]] = [:]

    /// Rows that attended over a sparse selection.
    private(set) var sparseRows = 0
    /// Smallest gap between the last picked and the first dropped block score.
    private(set) var smallestIndexerMargin: Float = .infinity
    /// Per layer, the sparse selection of the last step (empty when dense),
    /// and the smallest indexer gap of that step.
    private(set) var lastSelections: [[Int]] = []
    private(set) var lastStepIndexerMargin: Float = .infinity

    private(set) var lastRoutedExperts: [[Int]] = []
    /// Smallest gap between the 8th and 9th router logit seen so far.
    private(set) var smallestRouterMargin: Float = .infinity
    /// The same gap over the layers of the last step.
    private(set) var lastStepRouterMargin: Float = .infinity

    init(toy: Qwen4Toy) {
        w = toy.weights
        experts = toy.expertWeights
        tables = toy.tables
        cfg = toy.arch
        q = cfg.qwen4!
        eps = Float(q.rmsNormEps)
        hasher = Qwen4NGramHasher(multipliers: q.ngramMultipliers, tableSizes: q.ngramTableSizes,
                                  eos: Int32(q.ngramEosTokenID))
        let hc = q.hcCount * cfg.hiddenSize
        pleHistory = Array(repeating: [Float](repeating: 0, count: hc),
                           count: (q.pleConvKernelSize - 1) * q.pleConvDilation)
    }

    private func W(_ name: String) -> [Float] { w["language_model.model." + name] ?? w[name]! }

    /// FP16 logits of `token` at the next KV index. An image row brings its
    /// feature in place of the token's embedding; `at` is the row's MRoPE
    /// position, the KV index in all three axes when nil. The n-gram hash
    /// sees `token` either way.
    func step(token: Int32, at row: [Int]? = nil, feature: [Float]? = nil) -> [Float] {
        thw.append(row ?? [position, position, position])
        let D = cfg.hiddenSize, S = q.hcCount
        let e = half(feature ?? Array(W("embed_tokens.weight")[(Int(token) * D)..<((Int(token) + 1) * D)]))
        var H = (0..<S).flatMap { _ in e }
        let rows = hasher.rows(for: token)
        var routed: [[Int]] = []
        lastStepRouterMargin = .infinity
        lastStepIndexerMargin = .infinity
        lastSelections = Array(repeating: [], count: cfg.numLayers)
        for L in 0..<cfg.numLayers {
            let p = "layers.\(L)."
            if L == q.pleLayer { ple(&H, rows: rows) }
            var (x, inj) = hyper(H, prefix: p + "attn_hyper_connection", inject: true)
            let y = cfg.layerIsLinear(L) ? gdn(x, layer: L) : attention(x, layer: L)
            inject(&H, y, inj)
            (x, inj) = hyper(H, prefix: p + "mlp_hyper_connection", inject: true)
            let (m, chosen) = moe(x, layer: L)
            routed.append(chosen)
            inject(&H, m, inj)
        }
        lastRoutedExperts = routed
        let (x, _) = hyper(H, prefix: "hyper_connection_mixer", inject: false)
        position += 1
        return half(matvec(w["language_model.lm_head.weight"]!, x, out: cfg.vocabSize))
    }

    /// Interleaved MRoPE of `v`'s first `rot` dims at the position of row
    /// `row`: pair i turns by t, h, w for i mod 3 = 0, 1, 2.
    private func rope(_ v: [Float], row: Int, rot: Int) -> [Float] {
        var out = v
        for i in 0..<(rot / 2) {
            let angle = Float(thw[row][i % 3]) * powf(Float(cfg.fullRopeTheta), -Float(2 * i) / Float(rot))
            out[i] = v[i] * cosf(angle) - v[i + rot / 2] * sinf(angle)
            out[i + rot / 2] = v[i] * sinf(angle) + v[i + rot / 2] * cosf(angle)
        }
        return out
    }

    // MARK: - Blocks

    private func hyper(_ H: [Float], prefix: String, inject: Bool) -> (x: [Float], inj: [Float]) {
        let D = cfg.hiddenSize, S = q.hcCount, R = q.hcLowrank
        let hn = half(groupNorm(H, W(prefix + ".hc_norm.weight"), group: D))
        let down = half(matvec(W(prefix + ".input_mix_weight_down.weight"), hn, out: R + (inject ? S : 0)))
        let a = half(down[0..<R].map { silu($0 / Float(S)) })
        let inj = inject ? down[R...].map { 2 * sigmoid($0 / Float(S)) } : []
        let up = half(matvec(W(prefix + ".input_mix_weight_up.weight"), a, out: S * D))
        let x = (0..<D).map { i in
            (0..<S).reduce(Float(0)) { $0 + sigmoid(up[$1 * D + i]) * hn[$1 * D + i] } / Float(S)
        }
        return (half(x), inj)
    }

    private func inject(_ H: inout [Float], _ y: [Float], _ inj: [Float]) {
        let D = cfg.hiddenSize
        for s in 0..<q.hcCount { for i in 0..<D { H[s * D + i] += inj[s] * y[i] } }
    }

    private func ple(_ H: inout [Float], rows: [Int64]) {
        let D = cfg.hiddenSize, S = q.hcCount, hc = S * D
        let p = "layers.\(q.pleLayer).ple."
        let dim = q.pleEmbedDim / q.ngramTableCount
        let E = half(rows.enumerated().flatMap { k, r in tables[k][(Int(r) * dim)..<((Int(r) + 1) * dim)] })
        let key = half(matvec(W(p + "key_proj.weight"), E, out: hc))
        let kn = half(groupNorm(key, W(p + "norm_key.weight"), group: D))
        let v = half(matvec(W(p + "value_proj.weight"), E, out: D))
        let qn = half(groupNorm(H, W(p + "norm_query.weight"), group: D))
        var G = [Float](repeating: 0, count: hc)
        for s in 0..<S {
            var g = (0..<D).reduce(Float(0)) { $0 + kn[s * D + $1] * qn[s * D + $1] } / Float(D).squareRoot()
            g = (g < 0 ? -1 : (g > 0 ? 1 : 0)) * max(abs(g), 1e-6).squareRoot()
            for i in 0..<D { G[s * D + i] = sigmoid(g) * v[i] }
        }
        let gn = half(groupNorm(G, W(p + "norm_conv.weight"), group: D))
        // MLX conv1d weight [C, K, 1], dilation 3: y_t = sum_j w[c, j] x[t - (K-1-j) * dil].
        let K = q.pleConvKernelSize, dil = q.pleConvDilation
        let cw = W(p + "conv1d.weight")
        let L = pleHistory.count
        for c in 0..<hc {
            var acc = cw[c * K + K - 1] * gn[c]
            for j in 0..<(K - 1) { acc += cw[c * K + j] * pleHistory[L - (K - 1 - j) * dil][c] }
            H[c] += G[c] + silu(acc)
        }
        pleHistory.removeFirst()
        pleHistory.append(gn)
    }

    private func gdn(_ x: [Float], layer L: Int) -> [Float] {
        let la = cfg.linearAttention
        let p = "layers.\(L).linear_attn."
        let C = la.qkvDim, K = la.convKernelSize, Hk = la.numKHeads, Hv = la.numVHeads
        let Dk = la.keyHeadDim, Dv = la.valueHeadDim
        let qkv = half(matvec(W(p + "in_proj_qkv.weight"), x, out: C))
        let z = half(matvec(W(p + "in_proj_z.weight"), x, out: la.valueDim))
        let a = half(matvec(W(p + "in_proj_a.weight"), x, out: Hv))
        let b = half(matvec(W(p + "in_proj_b.weight"), x, out: Hv))
        let cw = W(p + "conv1d.weight")
        var tail = convTail[L] ?? Array(repeating: [Float](repeating: 0, count: C), count: K - 1)
        var conv = [Float](repeating: 0, count: C)
        for c in 0..<C {
            var acc = qkv[c] * cw[c * K + K - 1]
            for j in 0..<(K - 1) { acc += tail[j][c] * cw[c * K + j] }
            conv[c] = Float(Float16(silu(acc)))
        }
        tail.removeFirst(); tail.append(qkv)
        convTail[L] = tail
        // l2 norm of q and k per head; q also by Dk^-0.5.
        var n = conv
        for head in 0..<(2 * Hk) {
            let base = head * Dk
            let l2 = (0..<Dk).reduce(Float(0)) { $0 + conv[base + $1] * conv[base + $1] }
            let inv = 1 / (l2 / Float(Dk) + 1e-6).squareRoot()
            let scale = head < Hk ? 1 / Float(Dk) : 1 / Float(Dk).squareRoot()
            for i in 0..<Dk { n[base + i] = Float(Float16(conv[base + i] * inv * scale)) }
        }
        var state = deltaState[L] ?? [Float](repeating: 0, count: Hv * Dv * Dk)
        let aLog = W(p + "A_log"), dtBias = W(p + "dt_bias")
        var y = [Float](repeating: 0, count: Hv * Dv)
        for h in 0..<Hv {
            let hk = h / (Hv / Hk)
            let qb = hk * Dk, kb = Hk * Dk + hk * Dk, vb = 2 * Hk * Dk + h * Dv
            let g = expf(-expf(aLog[h]) * softplus(a[h] + dtBias[h]))
            let beta = sigmoid(b[h])
            for dv in 0..<Dv {
                let row = (h * Dv + dv) * Dk
                var kv: Float = 0
                for i in 0..<Dk { state[row + i] *= g; kv += state[row + i] * n[kb + i] }
                let delta = (n[vb + dv] - kv) * beta
                var out: Float = 0
                for i in 0..<Dk { state[row + i] += n[kb + i] * delta; out += state[row + i] * n[qb + i] }
                y[h * Dv + dv] = Float(Float16(out))
            }
        }
        deltaState[L] = state
        let normW = W(p + "norm.weight")
        var gated = [Float](repeating: 0, count: Hv * Dv)
        for h in 0..<Hv {
            let base = h * Dv
            let ss = (0..<Dv).reduce(Float(0)) { $0 + y[base + $1] * y[base + $1] }
            let inv = 1 / (ss / Float(Dv) + 1e-6).squareRoot()
            for i in 0..<Dv { gated[base + i] = y[base + i] * inv * normW[i] * sigmoid(z[base + i]) }
        }
        return half(matvec(W(p + "out_proj.weight"), half(gated), out: cfg.hiddenSize))
    }

    private func attention(_ x: [Float], layer L: Int) -> [Float] {
        let p = "layers.\(L).self_attn."
        let heads = cfg.numHeads, kvHeads = cfg.numFullKVHeads, hd = cfg.fullHeadDim
        let rot = Int(Double(hd) * cfg.partialRotaryFactor)
        let packed = half(matvec(W(p + "q_proj.weight"), x, out: 2 * heads * hd))
        let k = half(matvec(W(p + "k_proj.weight"), x, out: kvHeads * hd))
        let v = half(matvec(W(p + "v_proj.weight"), x, out: kvHeads * hd))
        let qn = W(p + "q_norm.weight"), kn = W(p + "k_norm.weight")
        func rope(_ head: [Float]) -> [Float] { self.rope(head, row: position, rot: rot) }
        // Per head: [query (hd) ; gate (hd)].
        var qs: [[Float]] = [], gates: [Float] = []
        for h in 0..<heads {
            let base = h * 2 * hd
            qs.append(half(rope(half(rmsNorm(Array(packed[base..<(base + hd)]), qn)))))
            gates += packed[(base + hd)..<(base + 2 * hd)]
        }
        var ks: [Float] = [], vs: [Float] = []
        for h in 0..<kvHeads {
            ks += half(rope(half(rmsNorm(Array(k[(h * hd)..<((h + 1) * hd)]), kn))))
            vs += v[(h * hd)..<((h + 1) * hd)]
        }
        kCache[L, default: []].append(ks)
        vCache[L, default: []].append(vs)
        let allowed = indexerSelection(x, layer: L)
        let keys = allowed.map { kCache[L]![$0] }, values = allowed.map { vCache[L]![$0] }
        var out = [Float](repeating: 0, count: heads * hd)
        for h in 0..<heads {
            let g = h / (heads / kvHeads)
            let scores = keys.map { key in
                (0..<hd).reduce(Float(0)) { $0 + qs[h][$1] * key[g * hd + $1] } * Float(cfg.attentionScale)
            }
            let m = scores.max()!
            let ex = scores.map { expf($0 - m) }
            let sum = ex.reduce(0, +)
            for i in 0..<hd {
                let acc = zip(ex, values).reduce(Float(0)) { $0 + $1.0 * $1.1[g * hd + i] }
                out[h * hd + i] = acc / sum
            }
        }
        let gatedOut = half(zip(half(out), gates).map { $0 * sigmoid($1) })
        return half(matvec(W(p + "o_proj.weight"), gatedOut, out: cfg.hiddenSize))
    }

    /// QSA indexer (mlx-lm `QSAIndexer`): the visible positions this query
    /// attends to. Every position while the query sees at most
    /// `budget / ratio` complete blocks; else the tokens of the best blocks
    /// plus the query's own partial block.
    private func indexerSelection(_ x: [Float], layer L: Int) -> [Int] {
        let p = "layers.\(L).self_attn.indexer."
        let heads = q.indexerNumHeads, ihd = q.indexerHeadDim, r = q.indexerCompressRatio
        let topK = q.indexerBudget / r
        let rot = Int(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor)
        let qk = half(matvec(W(p + "index_qk_proj.weight"), x, out: (heads + 1) * ihd))
        rawIndexKeys[L, default: []].append(Array(qk[(heads * ihd)...]))
        let visible = position + 1, blocks = visible / r
        guard blocks > topK else { return Array(0..<visible) }
        sparseRows += 1

        // Queries at their row's position, a block key at its first token's.
        func rope(_ v: [Float], at row: Int) -> [Float] { self.rope(v, row: row, rot: rot) }
        let raw = rawIndexKeys[L]!
        let kn = W(p + "k_layernorm.weight"), qn = W(p + "q_layernorm.weight")
        let blockKeys = (0..<blocks).map { n -> [Float] in
            let pooled = half((0..<ihd).map { i in (0..<r).reduce(Float(0)) { $0 + raw[n * r + $1][i] } / Float(r) })
            return half(rope(rmsNorm(pooled, kn), at: n * r))
        }
        let queries = (0..<heads).map { h in rope(rmsNorm(Array(qk[(h * ihd)..<((h + 1) * ihd)]), qn), at: position) }
        let products = blockKeys.map { key in
            queries.map { qh in (0..<ihd).reduce(Float(0)) { $0 + qh[$1] * key[$1] } / Float(ihd).squareRoot() }
        }
        let scores = products.map { $0.reduce(Float(0)) { $0 + max(0, $1) } }
        let order = (0..<blocks).sorted { scores[$0] != scores[$1] ? scores[$0] > scores[$1] : $0 < $1 }
        // Exact zeros (every head clipped by the ReLU) tie identically on
        // both sides (the lower block wins), as long as no product of a
        // clipped block lies so close below zero that rounding lifts it.
        let (inside, outside) = (scores[order[topK - 1]], scores[order[topK]])
        let margin = inside > 0 ? inside - outside
            : products.filter { $0.allSatisfy { $0 <= 0 } }.map { -$0.max()! }.min()!
        smallestIndexerMargin = min(smallestIndexerMargin, margin)
        lastStepIndexerMargin = min(lastStepIndexerMargin, margin)
        let picked = order.prefix(topK).sorted()
        let selection = picked.flatMap { ($0 * r)..<(($0 + 1) * r) } + Array((blocks * r)..<visible)
        lastSelections[L] = selection
        return selection
    }

    private func moe(_ x: [Float], layer L: Int) -> ([Float], [Int]) {
        let D = cfg.hiddenSize, F = cfg.moeIntermediateSize, Fs = cfg.intermediateSize
        let p = "layers.\(L).mlp."
        let logits = matvec(W(p + "gate.weight"), x, out: cfg.numExperts)
        let order = (0..<cfg.numExperts).sorted { logits[$0] != logits[$1] ? logits[$0] > logits[$1] : $0 < $1 }
        let top = Array(order.prefix(cfg.topKExperts))
        let margin = logits[order[cfg.topKExperts - 1]] - logits[order[cfg.topKExperts]]
        smallestRouterMargin = min(smallestRouterMargin, margin)
        lastStepRouterMargin = min(lastStepRouterMargin, margin)
        let mx = logits[top[0]]
        let ex = top.map { expf(logits[$0] - mx) }
        let weights = half(ex.map { $0 / ex.reduce(0, +) })

        // Gated shared expert.
        let sg = half(matvec(W(p + "shared_expert.gate_proj.weight"), x, out: Fs))
        let su = half(matvec(W(p + "shared_expert.up_proj.weight"), x, out: Fs))
        let sAct = half(zip(sg, su).map { silu($0) * $1 })
        let sDown = half(matvec(W(p + "shared_expert.down_proj.weight"), sAct, out: D))
        let gate = half(matvec(W(p + "shared_expert_gate.weight"), x, out: 1))[0]
        var out = half(sDown.map { $0 * sigmoid(gate) })
        for (slot, e) in top.enumerated() {
            let ew = experts[L][e]
            let g = matvec(ew.gate, x, out: F), u = matvec(ew.up, x, out: F)
            let act = half(zip(g, u).map { silu($0) * $1 })
            let d = matvec(ew.down, act, out: D)
            for i in 0..<D { out[i] += weights[slot] * d[i] }
        }
        return (half(out), top.sorted())
    }

    // MARK: - Math

    private func matvec(_ m: [Float], _ v: [Float], out: Int) -> [Float] {
        let n = v.count
        precondition(m.count == out * n, "matvec \(m.count) != \(out) x \(n)")
        return (0..<out).map { r in
            var acc: Float = 0
            for c in 0..<n { acc += m[r * n + c] * v[c] }
            return acc
        }
    }

    private func groupNorm(_ x: [Float], _ g: [Float], group: Int) -> [Float] {
        var out = x
        for start in stride(from: 0, to: x.count, by: group) {
            let ss = (start..<(start + group)).reduce(Float(0)) { $0 + x[$1] * x[$1] }
            let inv = 1 / (ss / Float(group) + eps).squareRoot()
            for i in start..<(start + group) { out[i] = x[i] * inv * g[i] }
        }
        return out
    }

    private func rmsNorm(_ x: [Float], _ g: [Float]) -> [Float] { groupNorm(x, g, group: x.count) }
    private func half(_ v: [Float]) -> [Float] { v.map { Float(Float16($0)) } }
    private func half<C: Collection>(_ v: C) -> [Float] where C.Element == Float { v.map { Float(Float16($0)) } }
    private func sigmoid(_ v: Float) -> Float { 1 / (1 + expf(-v)) }
    private func silu(_ v: Float) -> Float { v * sigmoid(v) }
    private func softplus(_ v: Float) -> Float { v > 20 ? v : logf(1 + expf(v)) }
}
