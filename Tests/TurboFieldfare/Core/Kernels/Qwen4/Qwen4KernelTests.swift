import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// GPU kernels of `qwen4.metal` against straight-line CPU references of the
/// Transformers Qwen4 math (`modeling_qwen4_moe.py`), with random inputs at
/// reduced sizes. Multi-row calls stand for prefill, one row for decode.
@Suite(.serialized) struct Qwen4KernelTests {
    let ctx: MetalContext
    let kernels: Qwen4Kernels

    init() throws {
        ctx = try MetalContext()
        kernels = try Qwen4Kernels(context: ctx)
    }

    // MARK: - Norms

    @Test(arguments: [true, false])
    func groupRMSNorm(floatInput: Bool) throws {
        let d = 96, groups = 4, rows = 3, stride = groups * d + 8, eps: Float = 1e-6
        var rng = SeededRandom(seed: floatInput ? 101 : 102)
        var x = (0..<(rows * stride)).map { _ in Float.random(in: -3...3, using: &rng) }
        if !floatInput { x = x.map(halfRound) }
        let w = (0..<(groups * d)).map { _ in Float.random(in: 0.5...1.5, using: &rng) }.map(bf16Round)
        let out = try buffer(bytes: rows * groups * d * 2)
        run { enc in
            kernels.encodeGroupRMSNorm(encoder: enc, x: floatInput ? floatBuffer(x) : halfBuffer(x),
                                       floatInput: floatInput, xStride: stride,
                                       weight: bf16Buffer(w), weightOffset: 0, out: out,
                                       d: d, groups: groups, rows: rows, eps: eps)
        }
        var want: [Float] = []
        for r in 0..<rows {
            for g in 0..<groups {
                let seg = Array(x[(r * stride + g * d)..<(r * stride + g * d + d)])
                let inv = 1 / sqrtf(seg.reduce(0) { $0 + $1 * $1 } / Float(d) + eps)
                want += seg.enumerated().map { $0.element * inv * w[g * d + $0.offset] }
            }
        }
        expectClose(readHalf(out, count: want.count), want, rel: 2e-3, abs: 2e-3)
    }

    // MARK: - Hyper-connections

    /// One hyper-connection round as the decoder layer runs it: expand,
    /// activate the down output, mix the up output, inject a block output.
    @Test func hyperConnectionChain() throws {
        let d = 64, s = 4, rank = 16, rows = 3
        var rng = SeededRandom(seed: 111)
        let e = (0..<(rows * d)).map { _ in Float.random(in: -1...1, using: &rng) }.map(halfRound)
        let down = (0..<(rows * (rank + s))).map { _ in Float.random(in: -6...6, using: &rng) }.map(halfRound)
        let up = (0..<(rows * s * d)).map { _ in Float.random(in: -4...4, using: &rng) }.map(halfRound)
        let hn = (0..<(rows * s * d)).map { _ in Float.random(in: -2...2, using: &rng) }.map(halfRound)
        let y = (0..<(rows * d)).map { _ in Float.random(in: -2...2, using: &rng) }.map(halfRound)

        let h = try buffer(bytes: rows * s * d * 4)
        let a = try buffer(bytes: rows * rank * 2)
        let inj = try buffer(bytes: rows * s * 4)
        let x = try buffer(bytes: rows * d * 2)
        let yBuf = halfBuffer(y)
        run { enc in
            kernels.encodeHCExpand(encoder: enc, embeddings: halfBuffer(e), h: h, d: d, streams: s, rows: rows)
            kernels.encodeHCActivate(encoder: enc, down: halfBuffer(down), a: a, inject: inj,
                                     rank: rank, streams: s, injectCount: s, rows: rows)
            kernels.encodeHCMix(encoder: enc, up: halfBuffer(up), hn: halfBuffer(hn), out: x,
                                d: d, streams: s, rows: rows)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeHCInject(encoder: enc, h: h, inject: inj, y: yBuf, d: d, streams: s, rows: rows)
        }

        var wantA: [Float] = [], wantInj: [Float] = [], wantX: [Float] = [], wantH: [Float] = []
        for r in 0..<rows {
            let row = Array(down[(r * (rank + s))..<((r + 1) * (rank + s))]).map { $0 / Float(s) }
            wantA += row[0..<rank].map(silu)
            let rowInj = row[rank...].map { 2 * sigmoid($0) }
            wantInj += rowInj
            for i in 0..<d {
                var acc: Float = 0
                for st in 0..<s { acc += sigmoid(up[(r * s + st) * d + i]) * hn[(r * s + st) * d + i] }
                wantX.append(acc / Float(s))
            }
            for st in 0..<s {
                for i in 0..<d { wantH.append(e[r * d + i] + rowInj[st] * y[r * d + i]) }
            }
        }
        expectClose(readHalf(a, count: wantA.count), wantA, rel: 2e-3, abs: 1e-3)
        expectClose(readFloat(inj, count: wantInj.count), wantInj, rel: 1e-5, abs: 1e-6)
        expectClose(readHalf(x, count: wantX.count), wantX, rel: 2e-3, abs: 1e-3)
        expectClose(readFloat(h, count: wantH.count), wantH, rel: 1e-5, abs: 1e-5)
    }

    /// The final mixer has no inject rows.
    @Test func hyperConnectionActivateWithoutInject() throws {
        let rank = 16, s = 4
        let down = (0..<rank).map { Float($0 - 8) * 0.5 }
        let a = try buffer(bytes: rank * 2)
        run { enc in
            kernels.encodeHCActivate(encoder: enc, down: halfBuffer(down), a: a, inject: nil,
                                     rank: rank, streams: s, injectCount: 0)
        }
        expectClose(readHalf(a, count: rank), down.map { silu($0 / Float(s)) }, rel: 2e-3, abs: 1e-3)
    }

    // MARK: - Router

    @Test func routerLogitsAndTopK() throws {
        let experts = 64, d = 256, rows = 3, k = 8
        var rng = SeededRandom(seed: 121)
        let w = (0..<(experts * d)).map { _ in Float.random(in: -0.2...0.2, using: &rng) }.map(bf16Round)
        let x = (0..<(rows * d)).map { _ in Float.random(in: -1...1, using: &rng) }.map(halfRound)
        let logits = try buffer(bytes: rows * experts * 4)
        let indices = try buffer(bytes: rows * k * 4)
        let weights = try buffer(bytes: rows * k * 2)
        run { enc in
            kernels.encodeRouterLogits(encoder: enc, weight: bf16Buffer(w), weightOffset: 0, x: halfBuffer(x),
                                       logits: logits, experts: experts, d: d, rows: rows)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeRouterTopK(encoder: enc, logits: logits, indices: indices, weights: weights,
                                     experts: experts, k: k, rows: rows)
        }
        let gotLogits = readFloat(logits, count: rows * experts)
        let gotIdx = readUInt(indices, count: rows * k)
        let gotW = readHalf(weights, count: rows * k)
        for r in 0..<rows {
            let want = (0..<experts).map { e in (0..<d).reduce(Float(0)) { $0 + w[e * d + $1] * x[r * d + $1] } }
            expectClose(Array(gotLogits[(r * experts)..<((r + 1) * experts)]), want, rel: 1e-4, abs: 1e-4)
            // Softmax over all, top-k, renormalize.
            let m = want.max()!
            let p = want.map { expf($0 - m) }
            let order = (0..<experts).sorted { p[$0] != p[$1] ? p[$0] > p[$1] : $0 < $1 }
            let top = Array(order.prefix(k))
            let sum = top.reduce(Float(0)) { $0 + p[$1] }
            #expect(gotIdx[(r * k)..<((r + 1) * k)].map(Int.init) == top)
            expectClose(Array(gotW[(r * k)..<((r + 1) * k)]), top.map { p[$0] / sum }, rel: 2e-3, abs: 1e-4)
        }
    }

    @Test func routerTopKPrefersTheLowerIndexOnTies() throws {
        let experts = 16, k = 4
        let logits = floatBuffer([Float](repeating: 0.5, count: experts))
        let indices = try buffer(bytes: k * 4), weights = try buffer(bytes: k * 2)
        run { enc in
            kernels.encodeRouterTopK(encoder: enc, logits: logits, indices: indices, weights: weights,
                                     experts: experts, k: k)
        }
        #expect(readUInt(indices, count: k) == [0, 1, 2, 3])
        #expect(readHalf(weights, count: k) == [0.25, 0.25, 0.25, 0.25])
    }

    // MARK: - PLE

    @Test func pleDequant() throws {
        let c = 128, g = 64, tables = 3, rows = 2
        let record = Qwen4Kernels.pleRecordBytes(channels: c, groupSize: g)
        #expect(record == 72)
        var rng = SeededRandom(seed: 131)
        var staged = [UInt8](repeating: 0, count: rows * tables * record)
        var want: [Float] = []
        for rec in 0..<(rows * tables) {
            let base = rec * record
            for i in 0..<(c / 2) { staged[base + i] = rng.byte() }
            let scales = (0..<(c / g)).map { _ in bf16Round(Float.random(in: 0.01...0.1, using: &rng)) }
            let biases = (0..<(c / g)).map { _ in bf16Round(Float.random(in: -0.5...0.5, using: &rng)) }
            for (j, v) in (scales + biases).enumerated() {
                let bits = UInt16(truncatingIfNeeded: v.bitPattern >> 16)
                staged[base + c / 2 + 2 * j] = UInt8(bits & 0xFF)
                staged[base + c / 2 + 2 * j + 1] = UInt8(bits >> 8)
            }
            for ch in 0..<c {
                let byte = staged[base + ch / 2]
                let q = ch % 2 == 1 ? byte >> 4 : byte & 0x0F
                want.append(halfRound(scales[ch / g] * Float(q) + biases[ch / g]))
            }
        }
        let stagedBuf = try #require(ctx.device.makeBuffer(bytes: staged, length: staged.count,
                                                          options: .storageModeShared))
        let out = try buffer(bytes: want.count * 2)
        run { enc in
            kernels.encodePLEDequant(encoder: enc, staged: stagedBuf, out: out,
                                     channels: c, groupSize: g, tables: tables, rows: rows)
        }
        #expect(readHalf(out, count: want.count) == want)
    }

    @Test func pleGate() throws {
        let d = 128, s = 4, rows = 2
        var rng = SeededRandom(seed: 141)
        let kn = (0..<(rows * s * d)).map { _ in Float.random(in: -2...2, using: &rng) }.map(halfRound)
        let qn = (0..<(rows * s * d)).map { _ in Float.random(in: -2...2, using: &rng) }.map(halfRound)
        let v = (0..<(rows * d)).map { _ in Float.random(in: -1...1, using: &rng) }.map(halfRound)
        let g = try buffer(bytes: rows * s * d * 4)
        run { enc in
            kernels.encodePLEGate(encoder: enc, kn: halfBuffer(kn), qn: halfBuffer(qn), v: halfBuffer(v),
                                  g: g, d: d, streams: s, rows: rows)
        }
        var want: [Float] = []
        for r in 0..<rows {
            for st in 0..<s {
                let base = (r * s + st) * d
                var dot: Float = 0
                for i in 0..<d { dot += kn[base + i] * qn[base + i] }
                var gs = dot / sqrtf(Float(d))
                gs = (gs < 0 ? -1 : (gs > 0 ? 1 : 0)) * sqrtf(max(abs(gs), 1e-6))
                want += (0..<d).map { sigmoid(gs) * v[r * d + $0] }
            }
        }
        expectClose(readFloat(g, count: want.count), want, rel: 1e-4, abs: 1e-5)
    }

    /// Chunks of 5, 1, 1 and 4 rows through one state equal one pass over
    /// all 11 rows of the dilated causal conv (kernel 4, dilation 3).
    @Test func pleConvCarriesStateAcrossCalls() throws {
        let c = 48, kernel = 4, dil = 3, total = 11
        let chunks = [5, 1, 1, 4]
        let stateLen = (kernel - 1) * dil
        var rng = SeededRandom(seed: 151)
        let w = (0..<(c * kernel)).map { _ in Float.random(in: -1...1, using: &rng) }.map(bf16Round)
        let gn = (0..<(total * c)).map { _ in Float.random(in: -2...2, using: &rng) }.map(halfRound)
        let gv = (0..<(total * c)).map { _ in Float.random(in: -1...1, using: &rng) }
        let h0 = (0..<(total * c)).map { _ in Float.random(in: -1...1, using: &rng) }
        let wBuf = bf16Buffer(w)
        let state = floatBuffer([Float](repeating: 0, count: stateLen * c))

        var gotH: [Float] = []
        var start = 0
        for n in chunks {
            let range = (start * c)..<((start + n) * c)
            let h = floatBuffer(Array(h0[range]))
            run { enc in
                kernels.encodePLEConv(encoder: enc, gn: halfBuffer(Array(gn[range])), g: floatBuffer(Array(gv[range])),
                                      weight: wBuf, weightOffset: 0, state: state, h: h,
                                      channels: c, kernel: kernel, dilation: dil, rows: n)
            }
            gotH += readFloat(h, count: n * c)
            start += n
        }

        var wantH: [Float] = []
        for t in 0..<total {
            for ch in 0..<c {
                var acc: Float = 0
                for j in 0..<kernel {
                    let src = t - (kernel - 1 - j) * dil
                    if src >= 0 { acc += w[ch * kernel + j] * gn[src * c + ch] }
                }
                wantH.append(h0[t * c + ch] + gv[t * c + ch] + silu(acc))
            }
        }
        expectClose(gotH, wantH, rel: 1e-4, abs: 1e-5)
        let wantState = (0..<stateLen).flatMap { i in (0..<c).map { gn[(total - stateLen + i) * c + $0] } }
        #expect(readFloat(state, count: stateLen * c) == wantState)
    }

    // MARK: - Indexer

    private static let hd = 128, rot = 64, heads = 4, ratio = 4
    private static let theta: Float = 10_000_000, eps: Float = 1e-6

    /// Interleaved MRoPE: pair i turns by t, h, w for i mod 3 = 0, 1, 2.
    private static func rope(_ v: [Float], position: [Int]) -> [Float] {
        var out = v
        for pair in 0..<(rot / 2) {
            let angle = Float(position[pair % 3]) * powf(theta, -Float(2 * pair) / Float(rot))
            let (c, s) = (cosf(angle), sinf(angle))
            out[pair] = v[pair] * c - v[pair + rot / 2] * s
            out[pair + rot / 2] = v[pair] * s + v[pair + rot / 2] * c
        }
        return out
    }

    private static func rmsNorm(_ v: [Float], _ w: [Float]) -> [Float] {
        let inv = 1 / sqrtf(v.reduce(0) { $0 + $1 * $1 } / Float(v.count) + eps)
        return v.enumerated().map { $0.element * inv * w[$0.offset] }
    }

    /// Text positions (one value in all three axes, at the KV index and
    /// behind an image at an offset), and image rows with a grid position of
    /// their own; the raw keys go to their KV index in every case.
    @Test(arguments: ["text", "text after an image", "image"])
    func indexerQueryAndBlockKeys(layout: String) throws {
        let (hd, heads, ratio) = (Self.hd, Self.heads, Self.ratio)
        let rows = 3, p0 = 9, positions = 16
        let thw: [[Int]] = (0..<positions).map { i in
            switch layout {
            case "text": [i, i, i]
            case "text after an image": [i + 40, i + 40, i + 40]
            default: [5, 5 + i / 4, 5 + i % 4 * 3]
            }
        }
        func positionBuffer(_ rows: [[Int]]) -> MTLBuffer {
            let values = rows.flatMap { $0 }.map { UInt32($0) }
            return ctx.device.makeBuffer(bytes: values, length: values.count * 4, options: .storageModeShared)!
        }
        var rng = SeededRandom(seed: 161)
        let qk = (0..<(rows * (heads + 1) * hd)).map { _ in Float.random(in: -2...2, using: &rng) }.map(halfRound)
        let wq = (0..<hd).map { _ in Float.random(in: 0.5...1.5, using: &rng) }.map(bf16Round)
        let wk = (0..<hd).map { _ in Float.random(in: 0.5...1.5, using: &rng) }.map(bf16Round)
        var raw = (0..<(positions * hd)).map { _ in Float.random(in: -2...2, using: &rng) }.map(halfRound)
        let rawBuf = halfBuffer(raw)
        let q = try buffer(bytes: rows * heads * hd * 4)
        let blockKeys = try buffer(bytes: (positions / ratio) * hd * 2)
        run { enc in
            kernels.encodeIndexerQuery(encoder: enc, qk: halfBuffer(qk), qNorm: bf16Buffer(wq), qNormOffset: 0,
                                       q: q, rawKeys: rawBuf, heads: heads, headDim: hd, rotaryDim: Self.rot,
                                       p0: p0, rowPositions: positionBuffer(Array(thw[p0..<(p0 + rows)])),
                                       theta: Self.theta, eps: Self.eps, rows: rows)
            enc.memoryBarrier(scope: .buffers)
            // Positions 9..11 complete block 2; blocks 0..2 are pooled here.
            kernels.encodeIndexerBlockKeys(encoder: enc, rawKeys: rawBuf, kNorm: bf16Buffer(wk), kNormOffset: 0,
                                           blockKeys: blockKeys, headDim: hd, ratio: ratio, firstBlock: 0,
                                           count: 3, blockPositions: positionBuffer([thw[0], thw[4], thw[8]]),
                                           rotaryDim: Self.rot, theta: Self.theta, eps: Self.eps)
        }
        var wantQ: [Float] = []
        for r in 0..<rows {
            for h in 0..<heads {
                let base = (r * (heads + 1) + h) * hd
                wantQ += Self.rope(Self.rmsNorm(Array(qk[base..<(base + hd)]), wq), position: thw[p0 + r])
            }
            let keyBase = (r * (heads + 1) + heads) * hd
            raw.replaceSubrange(((p0 + r) * hd)..<((p0 + r + 1) * hd), with: qk[keyBase..<(keyBase + hd)])
        }
        expectClose(readFloat(q, count: wantQ.count), wantQ, rel: 1e-3, abs: 1e-3)
        #expect(readHalf(rawBuf, count: positions * hd) == raw)

        var wantK: [Float] = []
        for b in 0..<3 {
            let mean = (0..<hd).map { i in
                halfRound((0..<ratio).reduce(Float(0)) { $0 + raw[(b * ratio + $1) * hd + i] } / Float(ratio))
            }
            wantK += Self.rope(Self.rmsNorm(mean, wk), position: thw[b * ratio]).map(halfRound)
        }
        expectClose(readHalf(blockKeys, count: wantK.count), wantK, rel: 4e-3, abs: 2e-3)
    }

    @Test func indexerScores() throws {
        let (hd, heads) = (Self.hd, Self.heads)
        let blocks = 37
        var rng = SeededRandom(seed: 171)
        let q = (0..<(heads * hd)).map { _ in Float.random(in: -1...1, using: &rng) }
        let k = (0..<(blocks * hd)).map { _ in Float.random(in: -1...1, using: &rng) }.map(halfRound)
        let scores = try buffer(bytes: blocks * 4)
        run { enc in
            kernels.encodeIndexerScores(encoder: enc, q: floatBuffer(q), blockKeys: halfBuffer(k), scores: scores,
                                        heads: heads, headDim: hd, blocks: blocks)
        }
        let want = (0..<blocks).map { b in
            (0..<heads).reduce(Float(0)) { total, h in
                total + max(0, (0..<hd).reduce(Float(0)) { $0 + q[h * hd + $1] * k[b * hd + $1] })
            } / sqrtf(Float(hd))
        }
        expectClose(readFloat(scores, count: blocks), want, rel: 1e-4, abs: 1e-5)
    }

    /// Reference selection: best `topK` blocks, lower index first on equal
    /// scores, expanded in ascending block order, then the tail.
    private static func selectReference(scores: [Float], visible: Int, topK: Int) -> [UInt32] {
        let blocks = visible / ratio
        let chosen = (0..<blocks).sorted { scores[$0] != scores[$1] ? scores[$0] > scores[$1] : $0 < $1 }
            .prefix(topK).sorted()
        return chosen.flatMap { b in (0..<ratio).map { UInt32(b * ratio + $0) } }
            + (blocks * ratio..<visible).map(UInt32.init)
    }

    /// Random scores, scores with many ties (including negative zero next
    /// to zero), and fewer blocks than the budget.
    @Test(arguments: [(1500, 3, false), (1500, 2, true), (700, 1, false), (300, 0, true), (0, 3, false)])
    func indexerSelect(blocks: Int, tail: Int, ties: Bool) throws {
        let topK = 512, visible = blocks * Self.ratio + tail
        var rng = SeededRandom(seed: UInt64(blocks * 10 + tail))
        let scores: [Float] = (0..<max(blocks, 1)).map { _ in
            ties ? [Float(-0.0), 0, 0.5, 1, 1, 2].randomElement(using: &rng)!
                 : Float.random(in: -1...3, using: &rng)
        }
        let count = Qwen4Kernels.selectedTokenCount(visible: visible, ratio: Self.ratio, topK: topK)
        let want = Self.selectReference(scores: scores, visible: visible, topK: topK)
        #expect(count == want.count)
        let tokens = try buffer(bytes: max(count, 1) * 4)
        run { enc in
            kernels.encodeIndexerSelect(encoder: enc, scores: floatBuffer(scores), tokens: tokens,
                                        visible: visible, ratio: Self.ratio, topK: topK)
        }
        #expect(readUInt(tokens, count: count) == want)
    }

    @Test func indexerSelectBreaksExactTiesByBlockIndex() throws {
        let blocks = 600, topK = 512
        let scores = (0..<blocks).map { $0 % 3 == 0 ? Float(1) : Float(0.5) }
        let visible = blocks * Self.ratio
        let tokens = try buffer(bytes: topK * Self.ratio * 4)
        run { enc in
            kernels.encodeIndexerSelect(encoder: enc, scores: floatBuffer(scores), tokens: tokens,
                                        visible: visible, ratio: Self.ratio, topK: topK)
        }
        #expect(readUInt(tokens, count: topK * Self.ratio)
                == Self.selectReference(scores: scores, visible: visible, topK: topK))
    }

    @Test func gatherKV() throws {
        let width = 2 * 256, positions = 20
        var rng = SeededRandom(seed: 181)
        let k = (0..<(positions * width)).map { _ in Float.random(in: -4...4, using: &rng) }.map(halfRound)
        let v = (0..<(positions * width)).map { _ in Float.random(in: -4...4, using: &rng) }.map(halfRound)
        let picks: [UInt32] = [0, 1, 2, 3, 12, 13, 14, 15, 18, 19]
        let tokens = try #require(ctx.device.makeBuffer(bytes: picks, length: picks.count * 4,
                                                       options: .storageModeShared))
        let kOut = try buffer(bytes: picks.count * width * 2), vOut = try buffer(bytes: picks.count * width * 2)
        run { enc in
            kernels.encodeGatherKV(encoder: enc, kCache: halfBuffer(k), vCache: halfBuffer(v), tokens: tokens,
                                   kOut: kOut, vOut: vOut, width: width, count: picks.count)
        }
        let rowsOf = { (src: [Float]) in picks.flatMap { src[(Int($0) * width)..<((Int($0) + 1) * width)] } }
        #expect(readHalf(kOut, count: picks.count * width) == rowsOf(k))
        #expect(readHalf(vOut, count: picks.count * width) == rowsOf(v))
    }

    // MARK: - GDN output gate

    /// Qwen4's linear attention gates its output with sigmoid instead of
    /// SiLU (`gdnOutputGateActivation`).
    @Test(arguments: [false, true])
    func gdnGatedNorm(sigmoidGate: Bool) throws {
        let cfg = LinearAttentionConfig(numKHeads: 2, numVHeads: 4, keyHeadDim: 32, valueHeadDim: 64,
                                        convKernelSize: 4)
        let gdn = try GDN(context: ctx, config: cfg)
        let rows = 2, width = cfg.numVHeads * cfg.valueHeadDim
        var rng = SeededRandom(seed: sigmoidGate ? 191 : 192)
        let y = (0..<(rows * width)).map { _ in Float.random(in: -2...2, using: &rng) }.map(halfRound)
        let z = (0..<(rows * width)).map { _ in Float.random(in: -4...4, using: &rng) }.map(halfRound)
        let w = (0..<cfg.valueHeadDim).map { _ in Float.random(in: 0.5...1.5, using: &rng) }.map(bf16Round)
        let out = try buffer(bytes: rows * width * 2)
        let cb = try #require(ctx.queue.makeCommandBuffer())
        gdn.encodeGatedNorm(commandBuffer: cb, y: halfBuffer(y), z: halfBuffer(z), weight: bf16Buffer(w),
                            weightOffset: 0, out: out, rows: rows, sigmoidGate: sigmoidGate)
        cb.commit()
        cb.waitUntilCompleted()
        var want: [Float] = []
        for head in 0..<(rows * cfg.numVHeads) {
            let base = head * cfg.valueHeadDim
            let normed = Self.rmsNorm(Array(y[base..<(base + cfg.valueHeadDim)]), w)
            want += normed.enumerated().map { i, n in
                let zi = z[base + i]
                return n * (sigmoidGate ? sigmoid(zi) : silu(zi))
            }
        }
        expectClose(readHalf(out, count: want.count), want, rel: 3e-3, abs: 2e-3)
    }

    // MARK: - Helpers

    private func run(_ body: (MTLComputeCommandEncoder) -> Void) {
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        body(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        #expect(cb.status == .completed, "command buffer error: \(String(describing: cb.error))")
    }

    private func buffer(bytes: Int) throws -> MTLBuffer {
        let b = try #require(ctx.device.makeBuffer(length: max(bytes, 4), options: .storageModeShared))
        memset(b.contents(), 0, b.length)
        return b
    }

    private func floatBuffer(_ values: [Float]) -> MTLBuffer {
        ctx.device.makeBuffer(bytes: values, length: max(values.count, 1) * 4, options: .storageModeShared)!
    }

    private func halfBuffer(_ values: [Float]) -> MTLBuffer {
        let halves = values.map { Float16($0) }
        return ctx.device.makeBuffer(bytes: halves, length: max(halves.count, 1) * 2, options: .storageModeShared)!
    }

    private func bf16Buffer(_ values: [Float]) -> MTLBuffer {
        let bits = values.map { UInt16(truncatingIfNeeded: $0.bitPattern >> 16) }
        return ctx.device.makeBuffer(bytes: bits, length: max(bits.count, 1) * 2, options: .storageModeShared)!
    }

    private func readFloat(_ buffer: MTLBuffer, count: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: Float.self, capacity: count), count: count))
    }

    private func readUInt(_ buffer: MTLBuffer, count: Int) -> [UInt32] {
        Array(UnsafeBufferPointer(start: buffer.contents().bindMemory(to: UInt32.self, capacity: count), count: count))
    }

    private func readHalf(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }

    private func expectClose(_ got: [Float], _ expected: [Float], rel: Float, abs absTol: Float,
                             sourceLocation: SourceLocation = #_sourceLocation) {
        #expect(got.count == expected.count, sourceLocation: sourceLocation)
        var worst: (index: Int, got: Float, want: Float)?
        for (i, (g, e)) in zip(got, expected).enumerated()
        where !(abs(g - e) <= absTol + rel * abs(e)) {
            worst = (i, g, e)
            break
        }
        #expect(worst == nil, "first mismatch \(String(describing: worst))", sourceLocation: sourceLocation)
    }
}

private func halfRound(_ x: Float) -> Float { Float(Float16(x)) }
private func bf16Round(_ x: Float) -> Float { Float(bitPattern: x.bitPattern & 0xFFFF_0000) }
private func sigmoid(_ x: Float) -> Float { 1 / (1 + expf(-x)) }
private func silu(_ x: Float) -> Float { x * sigmoid(x) }

/// The Swift n-gram hasher against the Phase 0 goldens from Transformers.
struct Qwen4NGramHasherTests {
    struct Golden: Decodable {
        struct Case: Decodable {
            let input_ids: [Int32]
            let table_rows: [[Int64]]
        }
        let eos_token_id: Int32
        let layer_multipliers: [Int64]
        let head_vocab_sizes: [Int]
        let cases: [String: Case]
    }

    static func golden() throws -> Golden {
        let url = try #require(Bundle.module.url(forResource: "ngram-hash-golden", withExtension: "json",
                                                 subdirectory: "Fixtures/Qwen4"))
        return try JSONDecoder().decode(Golden.self, from: Data(contentsOf: url))
    }

    @Test(arguments: ["chat", "plain", "with_endoftext"])
    func matchesTheReference(_ name: String) throws {
        let golden = try Self.golden()
        let item = try #require(golden.cases[name])
        var hasher = Qwen4NGramHasher(multipliers: golden.layer_multipliers, tableSizes: golden.head_vocab_sizes,
                                      eos: golden.eos_token_id)
        #expect(hasher.tableCount == 16)
        // Prefill-style chunk for the first half, decode-style tokens after.
        let split = item.input_ids.count / 2
        let chunk = hasher.rows(for: Array(item.input_ids[..<split]))
        var got = stride(from: 0, to: chunk.count, by: 16).map { Array(chunk[$0..<($0 + 16)]) }
        for id in item.input_ids[split...] { got.append(hasher.rows(for: id)) }
        #expect(got == item.table_rows)

        hasher.reset()
        #expect(hasher.rows(for: item.input_ids[0]) == item.table_rows[0])
    }
}
