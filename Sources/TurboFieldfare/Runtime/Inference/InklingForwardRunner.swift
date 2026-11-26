import Foundation
import Metal

/// Decode-path forward pass of Inkling 2 (looped transformer), following
/// mlx-lm's `inkling2` model:
///
///     h = embed_norm(embed(token))
///     prelude layers [0, coreStart)
///     core layers [coreStart, coreEnd) x passes; pass p > 0 restarts from the
///         prelude output and mixes in messages from the previous pass
///     coda layers [coreEnd, numLayers)
///     logits = lm_head(norm(final_input(blocks, rms(h))))
///
/// Every layer visit has its own KV cache (ring buffer for sliding layers)
/// and four rolling short-conv states; routed experts stream per physical
/// layer, so the passes share the expert cache. Prompts are processed one
/// token at a time.
public final class InklingForwardRunner: ForwardRunner, ChunkedPrefillRunner,
                                         ContextWindowReporting, @unchecked Sendable {
    public let maxContext: Int
    public private(set) var counters = ForwardRunnerCounters()
    public var continuationPosition: Int { position }

    private struct Visit {
        let layer: Int
        /// Index of the layer inside the looped core when it runs with
        /// messages (passes after the first), else nil.
        let messageIndex: Int?
        /// Set on the first layer of each core pass.
        let startsPass: Int?
    }

    private struct LayerWeights {
        let global: Bool
        let inputNorms: [TensorView]           // local: [input]; global: [q, k, v]
        let attentionQuery: TensorView?        // nil for layer 0
        let messageGates: [(down: TensorView, forget: TensorView, message: TensorView)]  // q, k, v, mlp
        let q, k, v, r, gate, sink, o: TensorView
        let qClipScale, relClipScale, relProj: TensorView
        let kConv, vConv: TensorView           // local conv1d [C, K] / global static [K, C]
        let kDynProj, vDynProj: TensorView?    // global only
        let postAttentionConv, postMLPConv: TensorView
        let mlpQuery, postAttentionNorm: TensorView
        let router, routerBias: TensorView
        let buckets: Int
        let expertOffsets: InklingExpertOffsets
        let expertFormat: ExpertQuantFormat
    }

    private let model: Model
    private let ctx: MetalContext
    private let cfg: ArchConfig
    private let ink: InklingConfig
    private let kernels: InklingKernels
    private let int4: DequantInt4GEMV
    private let embedLookup: EmbedLookupInt4
    private let layers: [LayerWeights]
    private let visits: [Visit]
    private let embedNorm, finalNorm, finalQuery, messageQueries: TensorView

    // Per-visit state.
    private let kCaches: [MTLBuffer]
    private let vCaches: [MTLBuffer]
    private let capacities: [Int]
    private let convStates: [[MTLBuffer]]      // k, v, post-attention, post-MLP

    // Scratch.
    private let embHalf, hidden, preludeHidden, residual: MTLBuffer
    private let blocks, bank, messages, attnInputs, gated, msgStates: MTLBuffer
    private let qIn, kIn, vIn: MTLBuffer
    private let qOut, kOut, vOut, rOut, gateOut, sinkOut, dynOut: MTLBuffer
    private let kConvOut, vConvOut, qClip, relClip, bias: MTLBuffer
    private let attnOut, oOut, postAttn, mlpIn, normedMLP: MTLBuffer
    private let routerLogits, routerIndices, routerWeights, acts: MTLBuffer
    private let moeOut, moeHalf, postMLP, finalHidden, finalHalf: MTLBuffer

    private var position = 0
    /// Experts routed at each layer visit of the last token (diagnostics).
    private(set) var lastRoutedExperts: [[Int]] = []

    private var d: Int { cfg.hiddenSize }
    private var floatRow: Int { cfg.hiddenSize * MemoryLayout<Float>.stride }

    public init(model: Model, context: MetalContext, maxContext: Int) throws {
        guard model.config.family == .inkling2, let ink = model.config.inkling else {
            throw ModelError.unsupportedFamily(family: model.config.family.rawValue,
                                               detail: "InklingForwardRunner needs an inkling2 model")
        }
        let cfg = model.config
        self.model = model
        self.ctx = context
        self.cfg = cfg
        self.ink = ink
        self.maxContext = maxContext
        self.kernels = try InklingKernels(context: context)
        self.int4 = try DequantInt4GEMV(context: context)
        self.embedLookup = try EmbedLookupInt4(context: context)

        precondition(cfg.headDim == cfg.fullHeadDim && cfg.numHeads == ink.fullNumHeads
                     && cfg.numKVHeads == cfg.numFullKVHeads,
                     "sliding and global attention shapes must agree")
        precondition(cfg.topKExperts <= InklingKernels.maxSlots)

        // Weights.
        func t(_ name: String) throws -> TensorView { try model.resident(name: name) }
        let coreRange = ink.loopCoreStart..<ink.loopCoreEnd
        var layers: [LayerWeights] = []
        for L in 0..<cfg.numLayers {
            let p = "language_model.model.layers.\(L)."
            let a = p + "self_attn."
            let global = cfg.layerIsFull(L)
            let gates = coreRange.contains(L) ? try ["q", "k", "v", "mlp"].map { g in
                (down: try t(p + "\(g)_message_gate.down_proj.weight"),
                 forget: try t(p + "\(g)_message_gate.forget_gate_proj.weight"),
                 message: try t(p + "\(g)_message_gate.message_gate_proj.weight"))
            } : []
            let expert = model.packedExpertsLayout.expert(layer: L, expert: 0)
            func off(_ key: String) -> UInt32 { UInt32(expert.subTensors[key]?.offset ?? 0) }
            layers.append(LayerWeights(
                global: global,
                inputNorms: global
                    ? try ["q", "k", "v"].map { try t(p + "\($0)_input_layernorm.weight") }
                    : [try t(p + "input_layernorm.weight")],
                attentionQuery: L > 0 ? try t(p + "attention_input.query") : nil,
                messageGates: gates,
                q: try t(a + "q_proj.weight"), k: try t(a + "k_proj.weight"),
                v: try t(a + "v_proj.weight"), r: try t(a + "r_proj.weight"),
                gate: try t(a + "gate_proj.weight"), sink: try t(a + "sink_proj.weight"),
                o: try t(a + "o_proj.weight"),
                qClipScale: try t(a + "q_l2_clip.scale"),
                relClipScale: try t(a + "rel_l2_clip.scale"),
                relProj: try t(a + "rel_logits_proj.proj"),
                kConv: try t(a + (global ? "k_sconv.static_weight" : "k_sconv.conv1d.weight")),
                vConv: try t(a + (global ? "v_sconv.static_weight" : "v_sconv.conv1d.weight")),
                kDynProj: global ? try t(a + "k_sconv.weight_proj.weight") : nil,
                vDynProj: global ? try t(a + "v_sconv.weight_proj.weight") : nil,
                postAttentionConv: try t(p + "post_attention_convolution.conv1d.weight"),
                postMLPConv: try t(p + "post_mlp_convolution.conv1d.weight"),
                mlpQuery: try t(p + "mlp_input.query"),
                postAttentionNorm: try t(p + "post_attention_layernorm.weight"),
                router: try t(p + "mlp.gate.weight"),
                routerBias: try t(p + "mlp.gate.e_score_correction_bias"),
                buckets: global ? ink.relExtent : cfg.slidingWindow,
                expertOffsets: InklingExpertOffsets(
                    gateUpWeights: off("gate_up"), gateUpScales: off("gate_up_scales"),
                    gateUpGlobalScale: off("gate_up_global_scale"),
                    downWeights: off("down"), downScales: off("down_scales"),
                    downGlobalScale: off("down_global_scale")),
                expertFormat: model.packedExpertsLayout.layers[L].quant))
        }
        self.layers = layers
        self.embedNorm = try t("language_model.model.embed_norm.weight")
        self.finalNorm = model.finalNorm
        self.finalQuery = try t("language_model.model.final_input.query")
        self.messageQueries = try t("language_model.model.message_input.query")

        // Visit schedule.
        var visits: [Visit] = (0..<ink.loopCoreStart).map {
            Visit(layer: $0, messageIndex: nil, startsPass: nil)
        }
        for pass in 0..<ink.loopNumPasses {
            for L in coreRange {
                visits.append(Visit(layer: L,
                                    messageIndex: pass > 0 ? L - ink.loopCoreStart : nil,
                                    startsPass: L == ink.loopCoreStart ? pass : nil))
            }
        }
        visits += (ink.loopCoreEnd..<cfg.numLayers).map {
            Visit(layer: $0, messageIndex: nil, startsPass: nil)
        }
        self.visits = visits

        // State.
        let device = context.device
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            return b
        }
        let hd = cfg.headDim, kvDim = cfg.numKVHeads * hd, qDim = cfg.numHeads * hd
        let K = ink.sconvKernelSize
        var kCaches: [MTLBuffer] = [], vCaches: [MTLBuffer] = [], capacities: [Int] = []
        var convStates: [[MTLBuffer]] = []
        for visit in visits {
            let capacity = cfg.layerIsFull(visit.layer) ? maxContext : min(cfg.slidingWindow, maxContext)
            capacities.append(capacity)
            kCaches.append(try buffer(cfg.numKVHeads * capacity * hd * 2))
            vCaches.append(try buffer(cfg.numKVHeads * capacity * hd * 2))
            convStates.append([try buffer((K - 1) * kvDim * 4), try buffer((K - 1) * kvDim * 4),
                               try buffer((K - 1) * cfg.hiddenSize * 4),
                               try buffer((K - 1) * cfg.hiddenSize * 4)])
        }
        self.kCaches = kCaches
        self.vCaches = vCaches
        self.capacities = capacities
        self.convStates = convStates

        let D = cfg.hiddenSize, coreCount = coreRange.count
        let rows = InklingKernels.maxDepthSources
        embHalf = try buffer(D * 2); hidden = try buffer(D * 4)
        preludeHidden = try buffer(D * 4); residual = try buffer(D * 4)
        blocks = try buffer(rows * D * 4); bank = try buffer(rows * D * 4)
        messages = try buffer(coreCount * 4 * D * 4)
        attnInputs = try buffer(3 * D * 4); gated = try buffer(4 * D * 4)
        msgStates = try buffer(ink.loopGateRank * 4)
        qIn = try buffer(D * 2); kIn = try buffer(D * 2); vIn = try buffer(D * 2)
        qOut = try buffer(qDim * 2); kOut = try buffer(kvDim * 2); vOut = try buffer(kvDim * 2)
        rOut = try buffer(cfg.numHeads * ink.dRel * 2); gateOut = try buffer(qDim * 2)
        sinkOut = try buffer(cfg.numHeads * 2); dynOut = try buffer(cfg.numKVHeads * K * 2)
        kConvOut = try buffer(kvDim * 4); vConvOut = try buffer(kvDim * 4)
        qClip = try buffer(qDim * 4); relClip = try buffer(cfg.numHeads * ink.dRel * 4)
        bias = try buffer(cfg.numHeads * max(ink.relExtent, cfg.slidingWindow) * 4)
        attnOut = try buffer(qDim * 2); oOut = try buffer(D * 2); postAttn = try buffer(D * 4)
        mlpIn = try buffer(D * 4); normedMLP = try buffer(D * 2)
        routerLogits = try buffer(cfg.numExperts * 4)
        routerIndices = try buffer(cfg.topKExperts * 4); routerWeights = try buffer(cfg.topKExperts * 4)
        acts = try buffer(cfg.topKExperts * cfg.moeIntermediateSize * 2)
        moeOut = try buffer(D * 4); moeHalf = try buffer(D * 2); postMLP = try buffer(D * 4)
        finalHidden = try buffer(D * 4); finalHalf = try buffer(D * 2)

        reset()
    }

    // MARK: - LogitProducer

    public func reset() {
        position = 0
        let cb = ctx.queue.makeCommandBuffer()!
        let blit = cb.makeBlitCommandEncoder()!
        for states in convStates {
            for state in states { blit.fill(buffer: state, range: 0..<state.length, value: 0) }
        }
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }

    public func prepareForContinuation(expectedPosition: Int) throws {
        guard expectedPosition == position else {
            throw PrefillError.prefillCursorMismatch(
                "continuation expects \(expectedPosition) but the runner is at \(position)")
        }
    }

    public func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
        try await step(token: token, position: position, logits: logits)
    }

    func prefillChunked(tokens: ArraySlice<Int32>,
                        startPosition: Int,
                        outputMode: PrefillOutputMode,
                        config: PrefillRuntimeConfig,
                        into logits: MTLBuffer,
                        onProgress: (Int) -> Void) async throws -> PrefillResult {
        var cursor = startPosition
        for (index, token) in tokens.enumerated() {
            try Task.checkCancellation()
            let last = index == tokens.count - 1
            try await step(token: token, position: cursor, logits: last ? logits : nil)
            cursor += 1
            onProgress(index + 1)
        }
        return PrefillResult(newPosition: cursor, seed: .logitsWritten)
    }

    // MARK: - Token step

    /// Runs one token; writes FP16 logits when `logits` is given.
    private func step(token: Int32, position: Int, logits: MTLBuffer?) async throws {
        guard position == self.position else {
            throw PrefillError.prefillCursorMismatch(
                "produce cursor \(self.position) != position \(position)")
        }
        guard position < maxContext else {
            throw PrefillError.prefillCursorMismatch(
                "produce position \(position) exceeds maxContext \(maxContext)")
        }
        let D = d, eps = Float(ink.rmsNormEps)

        // Embedding.
        var cb = ctx.queue.makeCommandBuffer()!
        let emb = model.embedding
        embedLookup.encode(commandBuffer: cb,
                           table: emb.buffer, tableOffset: Int(emb.offset),
                           scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                           biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                           out: embHalf, tokenId: UInt32(bitPattern: token), d: UInt32(D),
                           outScale: 1)
        kernels.encodeRMSNormHalfToFloat(commandBuffer: cb, x: embHalf,
                                         gamma: view(embedNorm), out: hidden, d: D, eps: eps)
        cb.commit()

        var blockCount = 0
        var preludeBlocks = 0
        lastRoutedExperts = []
        for (index, visit) in visits.enumerated() {
            if let pass = visit.startsPass {
                if pass == 0 {
                    // Remember the prelude output every pass restarts from.
                    preludeBlocks = blockCount
                    copy(hidden, to: preludeHidden)
                } else {
                    prepareMessages(preludeBlocks: preludeBlocks, blockCount: blockCount)
                    copy(preludeHidden, to: hidden)
                    blockCount = preludeBlocks
                }
            }
            blockCount = try await runLayer(visit: visit, visitIndex: index,
                                            blockCount: blockCount, position: position)
        }

        if let logits {
            let tHead = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            cb = ctx.queue.makeCommandBuffer()!
            kernels.encodeRMSNorm(commandBuffer: cb, x: hidden, out: blocks,
                                  outOffset: blockCount * floatRow, d: D, eps: 1e-6)
            kernels.encodeDepthAttention(commandBuffer: cb, sources: blocks, count: blockCount + 1,
                                         queries: finalQuery.buffer, queriesOffset: Int(finalQuery.offset),
                                         queryCount: 1, out: finalHidden, d: D)
            kernels.encodeRMSNormToHalf(commandBuffer: cb, x: finalHidden, gamma: view(finalNorm),
                                        out: finalHalf, d: D, eps: eps)
            let lm = model.lmHead
            gemv(cb, lm, x: finalHalf, y: logits, rows: cfg.vocabSize, cols: D)
            kernels.encodeMaskPaddedLogits(commandBuffer: cb, logits: logits,
                                           unpadded: ink.unpaddedVocabSize, vocab: cfg.vocabSize)
            cb.commit()
            Self.wait(cb)
            counters.headNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tHead
        }
        self.position = position + 1
    }

    /// Bank for the next pass: the blocks recorded after the previous pass's
    /// first core block plus rms(hidden); one depth attention per core layer
    /// gives its four messages (query, key, value, MLP).
    private func prepareMessages(preludeBlocks: Int, blockCount: Int) {
        let D = d
        let first = preludeBlocks + 1
        let carried = max(blockCount - first, 0)
        let cb = ctx.queue.makeCommandBuffer()!
        if carried > 0 {
            let blit = cb.makeBlitCommandEncoder()!
            blit.copy(from: blocks, sourceOffset: first * floatRow, to: bank,
                      destinationOffset: 0, size: carried * floatRow)
            blit.endEncoding()
        }
        kernels.encodeRMSNorm(commandBuffer: cb, x: hidden, out: bank,
                              outOffset: carried * floatRow, d: D, eps: 1e-6)
        let coreCount = ink.loopCoreEnd - ink.loopCoreStart
        for i in 0..<coreCount {
            kernels.encodeDepthAttention(
                commandBuffer: cb, sources: bank, count: carried + 1,
                queries: messageQueries.buffer,
                queriesOffset: Int(messageQueries.offset) + i * 4 * floatRow,
                queryCount: 4, out: messages, outOffset: i * 4 * floatRow, d: D)
        }
        cb.commit()
    }

    /// One decoder-layer visit. Returns the updated block count.
    private func runLayer(visit: Visit, visitIndex v: Int,
                          blockCount: Int, position: Int) async throws -> Int {
        let L = visit.layer
        let w = layers[L]
        let D = d, eps = Float(ink.rmsNormEps)
        let hd = cfg.headDim, Hq = cfg.numHeads, Hkv = cfg.numKVHeads
        let qDim = Hq * hd, kvDim = Hkv * hd, K = ink.sconvKernelSize
        var blockCount = blockCount
        let messageBase = visit.messageIndex.map { $0 * 4 * floatRow }

        let tCb1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let cb = ctx.queue.makeCommandBuffer()!

        // Attention input: depth attention over the blocks and rms(h).
        kernels.encodeRMSNorm(commandBuffer: cb, x: hidden, out: blocks,
                              outOffset: blockCount * floatRow, d: D, eps: 1e-6)
        let queryCount = w.global ? 3 : 1
        if let query = w.attentionQuery {
            kernels.encodeDepthAttention(commandBuffer: cb, sources: blocks, count: blockCount + 1,
                                         queries: query.buffer, queriesOffset: Int(query.offset),
                                         queryCount: queryCount, out: attnInputs, d: D)
        }
        // Sources of q/k/v: depth-attention rows, or h itself at layer 0.
        func source(_ j: Int) -> (MTLBuffer, Int) {
            guard w.attentionQuery != nil else { return (hidden, 0) }
            return (attnInputs, (w.global ? j : 0) * floatRow)
        }
        let inputs = [qIn, kIn, vIn]
        if let messageBase {
            for j in 0..<3 {
                let (src, off) = source(j)
                let g = w.messageGates[j]
                kernels.encodeMessageGate(commandBuffer: cb, h: src, hOffset: off,
                                          m: messages, mOffset: messageBase + j * floatRow,
                                          down: view(g.down), forget: view(g.forget),
                                          message: view(g.message), states: msgStates,
                                          out: gated, outOffset: j * floatRow,
                                          d: D, rank: ink.loopGateRank, eps: 1e-6)
                kernels.encodeRMSNormToHalf(commandBuffer: cb, x: gated, xOffset: j * floatRow,
                                            gamma: view(w.inputNorms[w.global ? j : 0]),
                                            out: inputs[j], d: D, eps: eps)
            }
        } else if w.global {
            for j in 0..<3 {
                let (src, off) = source(j)
                kernels.encodeRMSNormToHalf(commandBuffer: cb, x: src, xOffset: off,
                                            gamma: view(w.inputNorms[j]), out: inputs[j], d: D, eps: eps)
            }
        } else {
            let (src, off) = source(0)
            kernels.encodeRMSNormToHalf(commandBuffer: cb, x: src, xOffset: off,
                                        gamma: view(w.inputNorms[0]), out: qIn, d: D, eps: eps)
        }
        let kInput = (messageBase != nil || w.global) ? kIn : qIn
        let vInput = (messageBase != nil || w.global) ? vIn : qIn

        // Projections.
        gemv(cb, w.q, x: qIn, y: qOut, rows: qDim, cols: D)
        gemv(cb, w.k, x: kInput, y: kOut, rows: kvDim, cols: D)
        gemv(cb, w.v, x: vInput, y: vOut, rows: kvDim, cols: D)
        gemv(cb, w.r, x: qIn, y: rOut, rows: Hq * ink.dRel, cols: D)
        gemv(cb, w.gate, x: qIn, y: gateOut, rows: qDim, cols: D)
        gemv(cb, w.sink, x: qIn, y: sinkOut, rows: Hq, cols: D)

        // Key/value short convolutions, then the cache write.
        let states = convStates[v]
        if let kDyn = w.kDynProj, let vDyn = w.vDynProj {
            gemv(cb, kDyn, x: kInput, y: dynOut, rows: Hkv * K, cols: D)
            kernels.encodeShortConvDynamic(commandBuffer: cb, x: kOut, staticW: w.kConv.buffer,
                                           staticWOffset: Int(w.kConv.offset), dyn: dynOut,
                                           state: states[0], out: kConvOut,
                                           channels: kvDim, kernel: K, heads: Hkv)
            gemv(cb, vDyn, x: vInput, y: dynOut, rows: Hkv * K, cols: D)
            kernels.encodeShortConvDynamic(commandBuffer: cb, x: vOut, staticW: w.vConv.buffer,
                                           staticWOffset: Int(w.vConv.offset), dyn: dynOut,
                                           state: states[1], out: vConvOut,
                                           channels: kvDim, kernel: K, heads: Hkv)
        } else {
            kernels.encodeShortConvStatic(commandBuffer: cb, x: kOut, inputIsFloat: false,
                                          w: w.kConv.buffer, wOffset: Int(w.kConv.offset),
                                          state: states[0], out: kConvOut, channels: kvDim, kernel: K)
            kernels.encodeShortConvStatic(commandBuffer: cb, x: vOut, inputIsFloat: false,
                                          w: w.vConv.buffer, wOffset: Int(w.vConv.offset),
                                          state: states[1], out: vConvOut, channels: kvDim, kernel: K)
        }
        let capacity = capacities[v]
        kernels.encodeKVStore(commandBuffer: cb, k: kConvOut, v: vConvOut,
                              kCache: kCaches[v], vCache: vCaches[v],
                              kvHeads: Hkv, dim: hd, capacity: capacity, slot: position % capacity,
                              threshold: Float(ink.qkL2ClipThreshold), eps: eps)

        // Queries and relative features: clip, then the global-layer temperature.
        let tau: Float = w.global
            ? Float(1 + ink.logScalingAlpha
                    * log(max(Double(position + 1) / Double(ink.logScalingNFloor), 1)))
            : 1
        kernels.encodeL2Clip(commandBuffer: cb, x: qOut, scale: view(w.qClipScale), out: qClip,
                             heads: Hq, dim: hd, threshold: Float(ink.qkL2ClipThreshold), tau: tau)
        kernels.encodeL2Clip(commandBuffer: cb, x: rOut, scale: view(w.relClipScale), out: relClip,
                             heads: Hq, dim: ink.dRel, threshold: Float(ink.relL2ClipThreshold), tau: tau)
        kernels.encodeRelativeBias(commandBuffer: cb, rel: relClip, proj: w.relProj.buffer,
                                   projOffset: Int(w.relProj.offset), bias: bias,
                                   heads: Hq, dRel: ink.dRel, buckets: w.buckets)
        let numKeys = w.global ? position + 1 : min(position + 1, cfg.slidingWindow)
        kernels.encodeAttentionDecode(commandBuffer: cb, q: qClip, kCache: kCaches[v], vCache: vCaches[v],
                                      bias: bias, sinks: sinkOut, gate: gateOut, out: attnOut,
                                      qHeads: Hq, kvHeads: Hkv, headDim: hd, capacity: capacity,
                                      position: position, numKeys: numKeys, buckets: w.buckets,
                                      scale: 1 / Float(hd).squareRoot())
        gemv(cb, w.o, x: attnOut, y: oOut, rows: D, cols: qDim)
        kernels.encodeShortConvStatic(commandBuffer: cb, x: oOut, inputIsFloat: false,
                                      w: w.postAttentionConv.buffer,
                                      wOffset: Int(w.postAttentionConv.offset),
                                      state: states[2], out: postAttn, channels: D, kernel: K)

        // Residual: a block boundary records rms(h) as a block and restarts
        // the residual stream from the attention output.
        let residualStream: MTLBuffer
        if L % ink.attnResBlockSize == 0 {
            blockCount += 1
            residualStream = postAttn
        } else {
            kernels.encodeAdd(commandBuffer: cb, a: hidden, b: postAttn, out: residual, count: D)
            residualStream = residual
        }

        // MLP input: depth attention, optional message gate, post-attention norm.
        kernels.encodeRMSNorm(commandBuffer: cb, x: residualStream, out: blocks,
                              outOffset: blockCount * floatRow, d: D, eps: 1e-6)
        kernels.encodeDepthAttention(commandBuffer: cb, sources: blocks, count: blockCount + 1,
                                     queries: w.mlpQuery.buffer, queriesOffset: Int(w.mlpQuery.offset),
                                     queryCount: 1, out: mlpIn, d: D)
        var mlpSource = (buffer: mlpIn, offset: 0)
        if let messageBase {
            let g = w.messageGates[3]
            kernels.encodeMessageGate(commandBuffer: cb, h: mlpIn, m: messages,
                                      mOffset: messageBase + 3 * floatRow,
                                      down: view(g.down), forget: view(g.forget),
                                      message: view(g.message), states: msgStates,
                                      out: gated, outOffset: 3 * floatRow,
                                      d: D, rank: ink.loopGateRank, eps: 1e-6)
            mlpSource = (gated, 3 * floatRow)
        }
        kernels.encodeRMSNormToHalf(commandBuffer: cb, x: mlpSource.buffer, xOffset: mlpSource.offset,
                                    gamma: view(w.postAttentionNorm), out: normedMLP, d: D, eps: eps)
        kernels.encodeRouter(commandBuffer: cb, w: w.router.buffer, wOffset: Int(w.router.offset),
                             bias: w.routerBias.buffer, biasOffset: Int(w.routerBias.offset),
                             x: normedMLP, logits: routerLogits, indices: routerIndices,
                             weights: routerWeights, experts: cfg.numExperts, d: D,
                             topK: cfg.topKExperts, routeScale: Float(ink.routeScale))
        cb.commit()
        Self.wait(cb)
        if let error = cb.error { throw error }
        counters.cb1Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb1

        // Routed experts.
        let tIO = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let indices = routerIndices.contents().bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
        let experts = (0..<cfg.topKExperts).map { min(Int(indices[$0]), cfg.numExperts - 1) }
        lastRoutedExperts.append(experts)
        let blobs = try await model.fetchRoutedExperts(layer: L, experts: experts)
        counters.ioNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIO

        let tCb2 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let cb2 = ctx.queue.makeCommandBuffer()!
        let slots = blobs.map { (buffer: $0.buffer, offset: Int($0.offset)) }
        kernels.encodeExpertGateUp(commandBuffer: cb2, format: w.expertFormat, slots: slots,
                                   offsets: w.expertOffsets, x: normedMLP, acts: acts,
                                   d: D, f: cfg.moeIntermediateSize,
                                   gateSoftcap: Float(ink.mlpGateSoftcap),
                                   upSoftcap: Float(ink.mlpUpSoftcap))
        kernels.encodeExpertDown(commandBuffer: cb2, format: w.expertFormat, slots: slots,
                                 offsets: w.expertOffsets, acts: acts, weights: routerWeights,
                                 out: moeOut, d: D, f: cfg.moeIntermediateSize)
        kernels.encodeToHalf(commandBuffer: cb2, x: moeOut, out: moeHalf, count: D)
        kernels.encodeShortConvStatic(commandBuffer: cb2, x: moeHalf, inputIsFloat: false,
                                      w: w.postMLPConv.buffer, wOffset: Int(w.postMLPConv.offset),
                                      state: states[3], out: postMLP, channels: D, kernel: K)
        kernels.encodeAdd(commandBuffer: cb2, a: residualStream, b: postMLP, out: hidden, count: D)
        cb2.commit()
        counters.cb2Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb2
        return blockCount
    }

    // MARK: - Helpers

    private func view(_ t: TensorView) -> (buffer: MTLBuffer, offset: Int) {
        (t.buffer, Int(t.offset))
    }

    private func gemv(_ cb: MTLCommandBuffer, _ t: TensorView, x: MTLBuffer, y: MTLBuffer,
                      rows: Int, cols: Int) {
        int4.encode(commandBuffer: cb,
                    weights: t.buffer, weightsOffset: Int(t.offset),
                    scales: t.buffer, scalesOffset: Int(t.scaleOffset),
                    biases: t.buffer, biasesOffset: Int(t.biasOffset),
                    x: x, y: y, m: UInt32(rows), n: UInt32(cols))
    }

    /// Synchronous wait, callable from the async token step.
    private static func wait(_ cb: MTLCommandBuffer) {
        cb.waitUntilCompleted()
    }

    private func copy(_ source: MTLBuffer, to destination: MTLBuffer) {
        let cb = ctx.queue.makeCommandBuffer()!
        let blit = cb.makeBlitCommandEncoder()!
        blit.copy(from: source, sourceOffset: 0, to: destination, destinationOffset: 0, size: floatRow)
        blit.endEncoding()
        cb.commit()
    }
}
