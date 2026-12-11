import Foundation
import Metal
import Testing
@testable import TurboFieldfare

/// End-to-end check of `InklingForwardRunner` on the repacked toy model
/// against a CPU forward pass written from mlx-lm's Inkling 2 code. The CPU
/// pass rounds to FP16 where the GPU path stores FP16 (GEMV inputs and
/// outputs, KV cache, expert activations).
@Suite(.serialized) struct InklingRunnerTests {

    // Seeds whose routing has clear margins (see the margin check below).
    @Test(arguments: [UInt64(0x1A4C_7017), 0xBEEF_0001, 0x1A4C_7014])
    func runnerMatchesCPUReferenceOverSeveralTokens(seed: UInt64) async throws {
        let toy = try InklingToy.build(seed: seed)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch)
        let runner = try makeForwardRunner(model: model, context: ctx, maxContext: 32)
        #expect(runner is InklingForwardRunner)
        let logits = try #require(ctx.device.makeBuffer(length: InklingToy.vocab * 2, options: .storageModeShared))

        let reference = InklingReference(weights: toy.weights)
        // Seven positions: the sliding ring (window 4) wraps and the global
        // layer's temperature exceeds 1 from position 4 on.
        let tokens: [Int32] = [3, 17, 99, 42, 7, 200, 128]
        var worstRatio: Float = 0
        for (position, token) in tokens.enumerated() {
            try await runner.produce(token: token, position: position, into: logits)
            let got = readHalf(logits, count: InklingToy.vocab)
            let want = reference.step(token: Int(token), position: position)
            let gpuRunner = try #require(runner as? InklingForwardRunner)
            #expect(expertSets(gpuRunner.lastRoutedExperts) == expertSets(reference.lastRoutedExperts),
                    "position \(position) experts gpu \(gpuRunner.lastRoutedExperts) cpu \(reference.lastRoutedExperts)")
            let finite = (0..<InklingToy.unpaddedVocab)
            let scale = finite.map { abs(want[$0]) }.max()!
            let worst = finite.map { abs(got[$0] - want[$0]) }.max()!
            #expect(worst <= 0.01 * scale + 0.01,
                    "position \(position): max |gpu - cpu| \(worst) at logit scale \(scale)")
            worstRatio = max(worstRatio, worst / scale)
            #expect(argmax(got, finite) == argmax(want, finite), "position \(position)")
            #expect(got[InklingToy.unpaddedVocab...].allSatisfy { $0 == -.infinity })
        }
        #expect(runner.continuationPosition == tokens.count)
        // Some fetches mixed cached and missing experts, so the cached ones
        // ran while the misses were read.
        let overlapped = try #require(runner as? InklingForwardRunner).overlappedFetches
        #expect(overlapped > 0, "no fetch overlapped cached experts with reads")
        // Expert choices near a tie may legitimately differ between FP paths;
        // the toy data must keep every routing decision clear.
        #expect(reference.smallestRouterMargin > 5e-4,
                "router margin \(reference.smallestRouterMargin) too small for a stable comparison")
        print("seed \(seed): worst |gpu - cpu| / logit scale \(worstRatio), "
              + "router margin \(reference.smallestRouterMargin)")
    }

    /// Chunked prefill (QMM projections, grouped experts, multi-row
    /// attention and convs) then decode, against the token-by-token CPU
    /// pass. Chunk sizes 3 and 7 split the 7-token prompt into three chunks
    /// or run it as one chunk wider than the sliding window.
    /// Two cache slots per layer force batches of two and evictions between
    /// them (a public caller may configure fewer slots than the kernels').
    @Test(arguments: [(3, 16), (7, 16), (7, 2)])
    func chunkedPrefillThenDecodeMatchesCPUReference(chunk: Int, slots: Int) async throws {
        let toy = try InklingToy.build(seed: 0x1A4C_7017)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch,
                                   streamingMode: .pread(slotCount: slots))
        let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 32, chunkTokens: chunk)
        let logits = try #require(ctx.device.makeBuffer(length: InklingToy.vocab * 2, options: .storageModeShared))
        let prompt: [Int32] = [3, 17, 99, 42, 7, 200, 128]
        let reference = InklingReference(weights: toy.weights)
        var expected: [Float] = []
        var expertsPerVisit: [Set<Int>] = []
        for (position, token) in prompt.enumerated() {
            expected = reference.step(token: Int(token), position: position)
            if position % chunk == 0 { expertsPerVisit = [] }
            for (visit, experts) in reference.lastRoutedExperts.enumerated() {
                if visit == expertsPerVisit.count { expertsPerVisit.append([]) }
                expertsPerVisit[visit].formUnion(experts)
            }
        }
        if chunk == prompt.count {
            // One chunk routes more distinct experts than one fetch batch.
            #expect(expertsPerVisit.contains { $0.count > InklingKernels.maxSlots })
        }

        var progress: [Int] = []
        let result = try await runner.prefillChunked(tokens: prompt[...], startPosition: 0,
                                                     outputMode: .logits, config: .defaultChunked,
                                                     into: logits) { progress.append($0) }
        #expect(result == PrefillResult(newPosition: prompt.count, seed: .logitsWritten))
        if slots < InklingKernels.maxSlots {
            // Batches smaller than a visit's experts reuse slots within the chunk.
            #expect(model.expertEvictionCount() > 0)
        }
        #expect(progress == stride(from: chunk, to: prompt.count, by: chunk).map { $0 } + [prompt.count])
        #expect(expertSets(runner.lastRoutedExperts) == expertSets(reference.lastRoutedExperts))
        expectClose(readHalf(logits, count: InklingToy.vocab), expected, "prefill")

        try runner.prepareForContinuation(expectedPosition: prompt.count)
        #expect(throws: PrefillError.self) { try runner.prepareForContinuation(expectedPosition: 4) }
        try await runner.produce(token: 11, position: prompt.count, into: logits)
        let next = reference.step(token: 11, position: prompt.count)
        #expect(expertSets(runner.lastRoutedExperts) == expertSets(reference.lastRoutedExperts))
        expectClose(readHalf(logits, count: InklingToy.vocab), next, "decode after prefill")

        runner.reset()
        #expect(runner.continuationPosition == 0)
    }

    /// The scoring mode's prefill path: every row's logits of every chunk
    /// against the token-by-token CPU pass, including a last partial chunk.
    @Test(arguments: [3, 7])
    func prefillScoringWritesEveryRowsLogits(chunk: Int) async throws {
        let toy = try InklingToy.build(seed: 0x1A4C_7017)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch)
        let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 32, chunkTokens: chunk)
        let tokens: [Int32] = [3, 17, 99, 42, 7, 200, 128]
        let rowCount = InklingToy.vocab
        var all: [Float16] = []
        var chunkRows: [Int] = []
        try await runner.scoreChunked(tokens: tokens, startPosition: 0, chunkTokens: chunk) { bytes in
            chunkRows.append(bytes.count / (rowCount * 2))
            all.append(contentsOf: bytes.bindMemory(to: Float16.self))
        }
        #expect(runner.continuationPosition == tokens.count)
        #expect(chunkRows == stride(from: 0, to: tokens.count, by: chunk).map { min(chunk, tokens.count - $0) })
        #expect(all.count == tokens.count * rowCount)
        let reference = InklingReference(weights: toy.weights)
        for (position, token) in tokens.enumerated() {
            let want = reference.step(token: Int(token), position: position)
            let got = (0..<rowCount).map { Float(all[position * rowCount + $0]) }
            expectClose(got, want, "row \(position) of chunk size \(chunk)")
            #expect(got[InklingToy.unpaddedVocab...].allSatisfy { $0 == -.infinity })
        }
    }

    private func expectClose(_ got: [Float], _ want: [Float], _ label: String,
                             sourceLocation: SourceLocation = #_sourceLocation) {
        let finite = 0..<InklingToy.unpaddedVocab
        let scale = finite.map { abs(want[$0]) }.max()!
        let worst = finite.map { abs(got[$0] - want[$0]) }.max()!
        #expect(worst <= 0.01 * scale + 0.01, "\(label): max |gpu - cpu| \(worst) at scale \(scale)",
                sourceLocation: sourceLocation)
        #expect(argmax(got, finite) == argmax(want, finite), "\(label)", sourceLocation: sourceLocation)
    }

    @Test func positionMustFollowTheCursor() async throws {
        let toy = try InklingToy.build(seed: 0xC0)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch)
        let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 4)
        let logits = try #require(ctx.device.makeBuffer(length: InklingToy.vocab * 2, options: .storageModeShared))
        await #expect(throws: PrefillError.self) { try await runner.produce(token: 1, position: 1, into: logits) }
        for p in 0..<4 { try await runner.produce(token: 1, position: p, into: logits) }
        await #expect(throws: PrefillError.self) { try await runner.produce(token: 1, position: 4, into: logits) }
    }

    /// A step that fails after earlier visits advanced their KV and conv
    /// state blocks every continuation until `reset()`.
    @Test func failedStepBlocksContinuationUntilReset() async throws {
        let toy = try InklingToy.build(seed: 0xC1)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch)
        let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 8, chunkTokens: 4)
        let logits = try #require(ctx.device.makeBuffer(length: InklingToy.vocab * 2, options: .storageModeShared))

        // The last layer's expert file opens lazily on its first visit, after
        // every earlier visit has written its state for position 0.
        let lastLayer = InklingToy.numLayers - 1
        let file = toy.model.appendingPathComponent(
            String(format: "packed_experts/layer_%02d.bin", lastLayer))
        try FileManager.default.removeItem(at: file)
        await #expect(throws: (any Error).self) { try await runner.produce(token: 2, position: 0, into: logits) }

        // The cursor still reads 0; the failed step must still block it.
        #expect(runner.continuationPosition == 0)
        #expect(throws: PrefillError.self) { try runner.prepareForContinuation(expectedPosition: 0) }
        await #expect(throws: PrefillError.self) { try await runner.produce(token: 2, position: 0, into: logits) }
        await #expect(throws: PrefillError.self) {
            _ = try await runner.prefillChunked(tokens: [2, 3][...], startPosition: 0, outputMode: .logits,
                                                config: .defaultChunked, into: logits) { _ in }
        }

        runner.reset()
        try runner.prepareForContinuation(expectedPosition: 0)
    }

    /// A resident tensor stored with another dtype than its kernel reads is
    /// rejected when the runner binds it, not misread on the GPU.
    @Test(arguments: ["forget_gate_proj.weight", "mlp.gate.weight", "final_input.query"])
    func residentTensorsWithOtherDtypesAreRejected(_ suffix: String) async throws {
        let toy = try InklingToy.build(seed: 0xC3, storeAsBF16: [suffix])
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch)
        #expect(throws: ModelError.self) {
            _ = try InklingForwardRunner(model: model, context: ctx, maxContext: 8)
        }
    }

    /// A tensor whose shape agrees with its own bytes but is shorter than
    /// the kernel reads is rejected too.
    @Test(arguments: ["message_input.query", "final_input.query", "mlp_input.query"])
    func residentTensorsShorterThanTheKernelReadAreRejected(_ suffix: String) async throws {
        let toy = try InklingToy.build(seed: 0xC4, storeShort: [suffix])
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch)
        #expect(throws: ModelError.self) {
            _ = try InklingForwardRunner(model: model, context: ctx, maxContext: 8)
        }
    }

    /// Ids outside the embedding table are rejected before any GPU work and
    /// leave the runner usable.
    @Test func outOfRangeTokenIdsAreRejected() async throws {
        let toy = try InklingToy.build(seed: 0xC2)
        defer { try? FileManager.default.removeItem(at: toy.root) }
        let ctx = try MetalContext()
        let model = try Model.load(directoryURL: toy.model, device: ctx.device, expecting: InklingToy.arch)
        let runner = try InklingForwardRunner(model: model, context: ctx, maxContext: 8, chunkTokens: 4)
        let logits = try #require(ctx.device.makeBuffer(length: InklingToy.vocab * 2, options: .storageModeShared))

        for bad in [Int32(-1), Int32(InklingToy.vocab)] {
            await #expect(throws: PrefillError.self) { try await runner.produce(token: bad, position: 0, into: logits) }
        }
        try runner.prepareForContinuation(expectedPosition: 0)
        try await runner.produce(token: 2, position: 0, into: logits)
        #expect(runner.continuationPosition == 1)
    }

    /// Expert order within top-k does not change the layer output.
    private func expertSets(_ experts: [[Int]]) -> [Set<Int>] {
        experts.map(Set.init)
    }

    private func readHalf(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let p = buffer.contents().bindMemory(to: Float16.self, capacity: count)
        return (0..<count).map { Float(p[$0]) }
    }

    private func argmax(_ v: [Float], _ range: Range<Int>) -> Int {
        range.max { v[$0] < v[$1] }!
    }
}

/// CPU forward pass of the toy model, written from mlx-lm's `inkling2`
/// `layers.py` / `model.py`.
final class InklingReference {
    typealias T = InklingToy
    private let w: InklingToy.Weights
    private var kCache: [[Float]] = [], vCache: [[Float]] = []
    private var capacity: [Int] = []
    private var conv: [[[Float]]] = []   // per visit: k, v, post-attn, post-mlp windows (oldest first)
    private let visits: [(layer: Int, message: Int?, startsPass: Int?)]
    private(set) var lastRoutedExperts: [[Int]] = []
    /// Smallest gap between the k-th and (k+1)-th biased router score seen.
    private(set) var smallestRouterMargin: Float = .infinity

    init(weights: InklingToy.Weights) {
        w = weights
        var v: [(Int, Int?, Int?)] = (0..<T.coreStart).map { ($0, nil, nil) }
        for pass in 0..<T.passes {
            for L in T.coreStart..<T.coreEnd {
                v.append((L, pass > 0 ? L - T.coreStart : nil, L == T.coreStart ? pass : nil))
            }
        }
        v += (T.coreEnd..<T.numLayers).map { ($0, nil, nil) }
        visits = v
        let kv = T.kvHeads * T.headDim
        for visit in visits {
            let global = T.globalLayers.contains(visit.0)
            let cap = global ? 64 : T.window
            capacity.append(cap)
            kCache.append([Float](repeating: 0, count: T.kvHeads * cap * T.headDim))
            vCache.append([Float](repeating: 0, count: T.kvHeads * cap * T.headDim))
            conv.append([zeros(3 * kv), zeros(3 * kv), zeros(3 * T.d), zeros(3 * T.d)])
        }
    }

    /// `embedding` replaces the normalized token embedding (an image row).
    func step(token: Int, position: Int, embedding: [Float]? = nil) -> [Float] {
        let embed = w.matrices["embed"]!
        let row = (0..<T.d).map { h16(embed.values[token * T.d + $0]) }
        var hidden = embedding ?? rms(row, gamma: w.vectors["embed_norm"]!, eps: Float(T.eps))
        var blocks: [[Float]] = []
        var preludeHidden = hidden, preludeBlocks = 0
        var messages: [[[Float]]] = []   // [core layer][4][D]
        lastRoutedExperts = []
        for (index, visit) in visits.enumerated() {
            if let pass = visit.startsPass {
                if pass == 0 {
                    preludeHidden = hidden
                    preludeBlocks = blocks.count
                } else {
                    let bank = Array(blocks.dropFirst(preludeBlocks + 1)) + [rms(hidden, eps: 1e-6)]
                    let queries = w.vectors["message_input"]!
                    messages = (0..<(T.coreEnd - T.coreStart)).map { i in
                        depth(bank, queries: (0..<4).map { j in
                            Array(queries[((i * 4 + j) * T.d)..<((i * 4 + j + 1) * T.d)])
                        })
                    }
                    hidden = preludeHidden
                    blocks = Array(blocks.prefix(preludeBlocks))
                }
            }
            layer(visit.layer, visit: index, message: visit.message.map { messages[$0] },
                  hidden: &hidden, blocks: &blocks, position: position)
        }
        let final = depth(blocks + [rms(hidden, eps: 1e-6)], queries: [w.vectors["final_input"]!])[0]
        let normed = rms(final, gamma: w.vectors["norm"]!, eps: Float(T.eps)).map(h16)
        var logits = gemv("lm_head", normed)
        for i in T.unpaddedVocab..<T.vocab { logits[i] = -.infinity }
        return logits
    }

    private func layer(_ L: Int, visit v: Int, message: [[Float]]?,
                       hidden: inout [Float], blocks: inout [[Float]], position: Int) {
        let p = "layers.\(L).", a = p + "attn."
        let global = T.globalLayers.contains(L)
        let eps = Float(T.eps)
        let normedResidual = rms(hidden, eps: 1e-6)
        var attnInputs: [[Float]]? = nil
        if L > 0 {
            let q = w.vectors[p + "attention_input"]!
            attnInputs = depth(blocks + [normedResidual],
                               queries: (0..<(global ? 3 : 1)).map { Array(q[($0 * T.d)..<(($0 + 1) * T.d)]) })
        }
        var sources = (0..<3).map { j in attnInputs.map { $0[global ? j : 0] } ?? hidden }
        if let message {
            sources = (0..<3).map { j in
                messageGate(sources[j], message[j], key: p + ["q", "k", "v"][j] + "_gate")
            }
        }
        let norms = global ? ["q", "k", "v"].map { p + "\($0)_input_layernorm" }
                           : Array(repeating: p + "input_layernorm", count: 3)
        let inputs = (0..<3).map { rms(sources[$0], gamma: w.vectors[norms[$0]]!, eps: eps).map(h16) }
        let (qIn, kIn, vIn) = (inputs[0], inputs[1], inputs[2])

        let q = gemv(a + "q", qIn), kProj = gemv(a + "k", kIn), vProj = gemv(a + "v", vIn)
        let r = gemv(a + "r", qIn), gate = gemv(a + "gate", qIn), sinks = gemv(a + "sink", qIn)
        let kConv: [Float], vConv: [Float]
        if global {
            kConv = dynamicConv(kProj, dyn: gemv(a + "k_sconv.proj", kIn), key: a + "k_sconv.static", state: &conv[v][0])
            vConv = dynamicConv(vProj, dyn: gemv(a + "v_sconv.proj", vIn), key: a + "v_sconv.static", state: &conv[v][1])
        } else {
            kConv = staticConv(kProj, key: a + "k_sconv", state: &conv[v][0])
            vConv = staticConv(vProj, key: a + "v_sconv", state: &conv[v][1])
        }
        // Cache: clipped keys, normalized values.
        let hd = T.headDim, cap = capacity[v], slot = position % cap
        for h in 0..<T.kvHeads {
            let kh = Array(kConv[(h * hd)..<((h + 1) * hd)]), vh = Array(vConv[(h * hd)..<((h + 1) * hd)])
            let kf = min(Float(T.qkThreshold) / (norm(kh) + 1e-6), 1)
            let vf = 1 / sqrtf(kh.isEmpty ? 1 : vh.reduce(0) { $0 + $1 * $1 } / Float(hd) + eps)
            for e in 0..<hd {
                kCache[v][(h * cap + slot) * hd + e] = h16(kh[e] * kf)
                vCache[v][(h * cap + slot) * hd + e] = h16(vh[e] * vf)
            }
        }
        let tau: Float = global
            ? Float(1 + T.logAlpha * log(max(Double(position + 1) / Double(T.logFloor), 1))) : 1
        let qc = clip(q, scale: w.vectors[a + "q_clip"]!, heads: T.heads, dim: hd,
                      threshold: Float(T.qkThreshold), tau: tau)
        let rc = clip(r, scale: w.vectors[a + "rel_clip"]!, heads: T.heads, dim: T.dRel,
                      threshold: Float(T.relThreshold), tau: tau)
        let buckets = global ? T.relExtent : T.window
        let proj = w.vectors[a + "rel_proj"]!
        let numKeys = global ? position + 1 : min(position + 1, T.window)
        var attn = [Float](repeating: 0, count: T.heads * hd)
        for h in 0..<T.heads {
            let kvh = h / (T.heads / T.kvHeads)
            var logits: [Float] = [], slots: [Int] = []
            for j in 0..<numKeys {
                let s = (position - j) % cap
                slots.append(s)
                var score: Float = 0
                for e in 0..<hd { score += qc[h * hd + e] * kCache[v][(kvh * cap + s) * hd + e] }
                score /= Float(hd).squareRoot()
                if j < buckets {
                    score += (0..<T.dRel).reduce(Float(0)) { $0 + rc[h * T.dRel + $1] * proj[$1 * buckets + j] }
                }
                logits.append(score)
            }
            let m = max(logits.max()!, sinks[h])
            let ex = logits.map { expf($0 - m) }
            let z = ex.reduce(0, +) + expf(sinks[h] - m)
            for e in 0..<hd {
                let o = (0..<numKeys).reduce(Float(0)) { $0 + ex[$1] / z * vCache[v][(kvh * cap + slots[$1]) * hd + e] }
                attn[h * hd + e] = h16(o / (1 + expf(-gate[h * hd + e])))
            }
        }
        let postAttn = staticConv(gemv(a + "o", attn), key: p + "post_attn_conv", state: &conv[v][2])

        let residual: [Float]
        if L % T.blockSize == 0 {
            blocks.append(normedResidual)
            residual = postAttn
        } else {
            residual = zip(hidden, postAttn).map(+)
        }
        var mlpIn = depth(blocks + [rms(residual, eps: 1e-6)], queries: [w.vectors[p + "mlp_input"]!])[0]
        if let message { mlpIn = messageGate(mlpIn, message[3], key: p + "mlp_gate") }
        let x = rms(mlpIn, gamma: w.vectors[p + "post_attention_layernorm"]!, eps: eps).map(h16)

        // Router and experts.
        let router = w.vectors[p + "router"]!, bias = w.vectors[p + "router_bias"]!
        let scores = (0..<T.experts).map { e in
            1 / (1 + expf(-(0..<T.d).reduce(Float(0)) { $0 + router[e * T.d + $1] * x[$1] }))
        }
        let chosen = Array((0..<T.experts).sorted {
            let sa = scores[$0] + bias[$0], sb = scores[$1] + bias[$1]
            return sa != sb ? sa > sb : $0 < $1
        }.prefix(T.topK))
        lastRoutedExperts.append(chosen)
        let ranked = (0..<T.experts).map { scores[$0] + bias[$0] }.sorted(by: >)
        smallestRouterMargin = min(smallestRouterMargin, ranked[T.topK - 1] - ranked[T.topK])
        let total = chosen.reduce(Float(0)) { $0 + scores[$1] }
        var moe = [Float](repeating: 0, count: T.d)
        for e in chosen {
            let expert = w.experts[L][e]
            let acts = (0..<T.intermediate).map { f -> Float in
                let g = dot(expert.gateUp, row: 2 * f, x), u = dot(expert.gateUp, row: 2 * f + 1, x)
                return h16(tanhf(g / 4) * 4 * (1 / (1 + expf(-g))) * tanhf(u / 25) * 25)
            }
            let weight = scores[e] / (total + 1e-20) * 8
            for dd in 0..<T.d { moe[dd] += weight * dot(expert.down, row: dd, acts) }
        }
        let postMLP = staticConv(moe.map(h16), key: p + "post_mlp_conv", state: &conv[v][3])
        hidden = zip(residual, postMLP).map(+)
    }

    // MARK: - Building blocks

    private func gemv(_ key: String, _ x: [Float]) -> [Float] {
        let m = w.matrices[key]!
        return (0..<m.rows).map { h16(dot(m, row: $0, x)) }
    }

    private func dot(_ m: InklingToy.Matrix, row: Int, _ x: [Float]) -> Float {
        (0..<m.cols).reduce(Float(0)) { $0 + m.values[row * m.cols + $1] * x[$1] }
    }

    private func rms(_ x: [Float], gamma: [Float]? = nil, eps: Float) -> [Float] {
        let inv = 1 / sqrtf(x.reduce(0) { $0 + $1 * $1 } / Float(x.count) + eps)
        return x.indices.map { x[$0] * inv * (gamma?[$0] ?? 1) }
    }

    private func norm(_ x: [Float]) -> Float { sqrtf(x.reduce(0) { $0 + $1 * $1 }) }

    private func clip(_ x: [Float], scale: [Float], heads: Int, dim: Int,
                      threshold: Float, tau: Float) -> [Float] {
        var out = [Float](repeating: 0, count: heads * dim)
        for h in 0..<heads {
            let v = (0..<dim).map { x[h * dim + $0] * scale[h * dim + $0] }
            let f = min(threshold / (norm(v) + 1e-6), 1) * tau
            for i in 0..<dim { out[h * dim + i] = v[i] * f }
        }
        return out
    }

    private func depth(_ sources: [[Float]], queries: [[Float]]) -> [[Float]] {
        let scale = 1 / Float(T.d).squareRoot()
        return queries.map { q in
            let logits = sources.map { s in zip(s, q).reduce(Float(0)) { $0 + $1.0 * $1.1 } * scale }
            let m = logits.max()!
            let ex = logits.map { expf($0 - m) }
            let z = ex.reduce(0, +)
            return (0..<T.d).map { dd in sources.indices.reduce(Float(0)) { $0 + ex[$1] / z * sources[$1][dd] } }
        }
    }

    private func messageGate(_ h: [Float], _ m: [Float], key: String) -> [Float] {
        let input = rms(h, eps: 1e-6).map(bf16Nearest) + rms(m, eps: 1e-6).map(bf16Nearest)
        let down = w.vectors[key + ".down"]!, forget = w.vectors[key + ".forget"]!
        let message = w.vectors[key + ".message"]!
        let r = T.gateRank
        let s = (0..<r).map { row in
            bf16Nearest((0..<(2 * T.d)).reduce(Float(0)) { $0 + down[row * 2 * T.d + $1] * input[$1] })
        }
        return (0..<T.d).map { i in
            let f = tanhf((0..<r).reduce(Float(0)) { $0 + forget[i * r + $1] * s[$1] })
            let g = tanhf((0..<r).reduce(Float(0)) { $0 + message[i * r + $1] * s[$1] })
            return (1 - f) * h[i] + g * m[i]
        }
    }

    /// win[K-1] is the current row; state holds the K-1 previous rows.
    private func staticConv(_ x: [Float], key: String, state: inout [Float]) -> [Float] {
        let c = x.count, k = T.convKernel, wt = w.vectors[key]!
        let window = (0..<(k - 1)).map { Array(state[($0 * c)..<(($0 + 1) * c)]) } + [x]
        let out = (0..<c).map { ch in
            ((0..<k).reduce(Float(0)) { $0 + wt[ch * k + $1] * window[$1][ch] } + x[ch]) / sqrtf(Float(k + 1))
        }
        state = Array(window.dropFirst().joined())
        return out
    }

    private func dynamicConv(_ x: [Float], dyn: [Float], key: String, state: inout [Float]) -> [Float] {
        let c = x.count, k = T.convKernel, sw = w.vectors[key]!
        let window = (0..<(k - 1)).map { Array(state[($0 * c)..<(($0 + 1) * c)]) } + [x]
        let out = (0..<c).map { ch -> Float in
            let h = ch / (c / T.kvHeads)
            let acc = (0..<k).reduce(Float(0)) { $0 + (sw[$1 * c + ch] + dyn[h * k + $1]) * window[k - 1 - $1][ch] }
            return (acc + x[ch]) / sqrtf(Float(2 * k + 1))
        }
        state = Array(window.dropFirst().joined())
        return out
    }

    private func zeros(_ n: Int) -> [Float] { [Float](repeating: 0, count: n) }
}

private func h16(_ x: Float) -> Float { Float(Float16(x)) }

private func bf16Nearest(_ x: Float) -> Float {
    let bits = x.bitPattern
    return Float(bitPattern: (bits &+ 0x7FFF &+ ((bits >> 16) & 1)) & 0xFFFF_0000)
}
