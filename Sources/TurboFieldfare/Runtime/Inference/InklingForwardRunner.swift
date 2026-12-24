import Foundation
import Metal

/// Forward pass of Inkling 2 (looped transformer), following mlx-lm's
/// `inkling2` model:
///
///     h = embed_norm(embed(tokens))
///     prelude layers [0, coreStart)
///     core layers [coreStart, coreEnd) x passes; pass p > 0 restarts from the
///         prelude output and mixes in messages from the previous pass
///     coda layers [coreEnd, numLayers)
///     logits = lm_head(norm(final_input(blocks, rms(h))))   (last row)
///
/// A step processes `rows` consecutive tokens: one for decode, up to
/// `chunkTokens` (default `defaultChunkTokens`) for chunked prefill. Every layer visit has its own KV
/// cache and four rolling short-conv states. Sliding-layer caches are ring
/// buffers of `window + chunkTokens - 1` rows, so writing a whole chunk
/// never overwrites a key an earlier row of the chunk still attends to.
/// Routed experts stream per physical layer (the passes share the expert
/// cache); a chunk loads each distinct expert once.
public final class InklingForwardRunner: ForwardRunner, ChunkedPrefillRunner,
                                         ContextWindowReporting, @unchecked Sendable {
    public static let defaultChunkTokens = 64

    public let maxContext: Int
    /// Rows per prefill step; also sizes the scratch buffers.
    public let chunkTokens: Int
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
    private let qmm: PrefillInt4QMM
    private let embedLookup: EmbedLookupInt4
    private let layers: [LayerWeights]
    private let visits: [Visit]
    private let embedNorm, finalNorm, finalQuery, messageQueries: TensorView
    private let embedding, lmHead: TensorView

    // Per-visit state.
    private let kCaches: [MTLBuffer]
    private let vCaches: [MTLBuffer]
    /// Per visit, so a layer inside the loop counts once for every pass.
    public var contextBytes: UInt64? {
        (kCaches + vCaches).reduce(0) { $0 + UInt64($1.length) }
    }
    private let capacities: [Int]
    private let convStates: [[MTLBuffer]]      // k, v, post-attention, post-MLP

    // Scratch, sized for chunkTokens rows.
    private let embHalf, hidden, preludeHidden, residual: MTLBuffer
    private let blocks, bank, messages, attnInputs, gated, msgStates: MTLBuffer
    private let qIn, kIn, vIn: MTLBuffer
    private let qOut, kOut, vOut, rOut, gateOut, sinkOut, dynOut, dynOutV: MTLBuffer
    private let kConvOut, vConvOut, qClip, relClip, bias: MTLBuffer
    private let attnOut, oOut, postAttn, mlpIn, normedMLP: MTLBuffer
    private let routerLogits, routerIndices, routerWeights, assignments: MTLBuffer
    private let acts, partial, moeOut, moeHalf, postMLP, finalHidden, finalHalf: MTLBuffer

    /// The state `capturePromptSnapshot()` saved. The conv states are copied
    /// at once. A sliding ring keeps the rows the snapshot needs until a step
    /// writes `ringSafeEnd` or beyond, so the rings are copied only right
    /// before such a step; short conversations never copy them. Global caches
    /// need no copy: every write after the snapshot lands at or past it.
    private struct SavedPrompt {
        let snapshot: PromptStateSnapshot
        let ringSafeEnd: Int
        var ringsCopied: Bool
    }
    private var saved: SavedPrompt?
    /// Snapshot storage, kept across snapshots until `discardPromptSnapshot()`.
    private var savedConvStates: [[MTLBuffer]] = []
    private var savedRings: [Int: (k: MTLBuffer, v: MTLBuffer)] = [:]

    private var position = 0
    /// Set while a step runs; still set when a step failed midway, which
    /// leaves some visit states advanced. Only `reset()` clears it.
    private var inconsistent = false
    /// Committed command buffers whose errors are not yet checked.
    private var unchecked: [MTLCommandBuffer] = []
    /// Distinct experts per fetch: the kernels' slot count, capped by the
    /// model's expert cache slots per layer.
    private let expertBatchLimit: Int
    /// False once an embedding or projection dispatch of the current step
    /// got no compute encoder (those kernels are shared with other runners).
    private var sharedEncoded = true
    /// Why the last `reset()` could not clear the state, if it failed.
    private var resetFailure: String?
    /// Experts routed at each layer visit of the last row of the last step
    /// (diagnostics).
    private(set) var lastRoutedExperts: [[Int]] = []
    /// Expert fetches whose cached experts ran on the GPU while the misses
    /// were read (diagnostics, tests).
    private(set) var overlappedFetches = 0

    private var d: Int { cfg.hiddenSize }
    private var floatRow: Int { cfg.hiddenSize * MemoryLayout<Float>.stride }

    public init(model: Model, context: MetalContext, maxContext: Int,
                chunkTokens: Int = InklingForwardRunner.defaultChunkTokens) throws {
        precondition(chunkTokens >= 1)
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
        self.chunkTokens = chunkTokens
        self.kernels = try InklingKernels(context: context)
        // Constant-folded GEMVs for every decode projection shape.
        let gemvD = cfg.hiddenSize, heads = cfg.numHeads
        let gemvShapes: [(m: Int, n: Int)] = [
            (heads * cfg.headDim, gemvD), (cfg.numKVHeads * cfg.headDim, gemvD),
            (heads * ink.dRel, gemvD), (heads, gemvD),
            (cfg.numKVHeads * ink.sconvKernelSize, gemvD), (gemvD, heads * cfg.headDim),
            (cfg.vocabSize, gemvD),
        ]
        self.int4 = try DequantInt4GEMV(context: context, additionalShapes: gemvShapes)
        self.qmm = try PrefillInt4QMM(context: context)
        self.embedLookup = try EmbedLookupInt4(context: context)

        precondition(cfg.headDim == cfg.fullHeadDim && cfg.numHeads == ink.fullNumHeads
                     && cfg.numKVHeads == cfg.numFullKVHeads,
                     "sliding and global attention shapes must agree")
        precondition(cfg.topKExperts <= InklingKernels.maxSlots)
        guard model.expertSlotsPerLayer >= 1 else {
            throw ModelError.indexCorrupt(detail: "the expert cache needs at least one slot per layer")
        }
        // One fetch holds at most what both the kernels and the cache can.
        self.expertBatchLimit = min(InklingKernels.maxSlots, model.expertSlotsPerLayer)

        // Weights. Each tensor is checked against what its kernel reads
        // (dtype byte 0 = U32, 1 = BF16, 3 = FP32), so a checkpoint converted
        // with other dtypes fails here instead of being misread on the GPU.
        let D = cfg.hiddenSize, K = ink.sconvKernelSize, rank = ink.loopGateRank
        let kvDim = cfg.numKVHeads * cfg.headDim, qDim = cfg.numHeads * cfg.headDim
        /// Every byte range of `view` lies inside its buffer.
        func inBuffer(_ view: TensorView) -> Bool {
            let limit = UInt64(view.buffer.length)
            return [(view.offset, view.length), (view.scaleOffset, view.scaleLength),
                    (view.biasOffset, view.biasLength)].allSatisfy { start, length in
                let (end, overflow) = start.addingReportingOverflow(length)
                return !overflow && end <= limit
            }
        }
        func typed(_ name: String, dtype: UInt8, count: Int) throws -> TensorView {
            let view = try model.resident(name: name)
            let size = dtype == 1 ? 2 : 4
            let dims = [view.shape.0, view.shape.1, view.shape.2, view.shape.3].filter { $0 > 0 }
            let elements = dims.reduce(1) { $0 * Int($1) }
            guard view.dtype == dtype, view.scaleLength == 0, inBuffer(view),
                  Int(view.length) == elements * size,
                  count == elements else {
                throw ModelError.indexCorrupt(detail:
                    "\(name): dtype \(view.dtype), shape \(dims), \(view.length) bytes; the kernel reads "
                    + "\(dtype == 1 ? "BF16" : "FP32") x \(count)")
            }
            return view
        }
        func f32(_ name: String, _ count: Int) throws -> TensorView { try typed(name, dtype: 3, count: count) }
        func bf16(_ name: String, _ count: Int) throws -> TensorView { try typed(name, dtype: 1, count: count) }
        /// MLX affine 4-bit projection `[out, in]` with scales and biases.
        func q4(_ name: String, out: Int, in inFeatures: Int, view given: TensorView? = nil) throws -> TensorView {
            let view = try given ?? model.resident(name: name)
            // One BF16 scale and bias per group of `Quantization.groupSize` inputs.
            let groupBytes = out * (inFeatures / Quantization.groupSize) * 2
            guard view.dtype == 0, inFeatures % Quantization.groupSize == 0, inBuffer(view),
                  Int(view.length) * 2 == out * inFeatures,
                  Int(view.scaleLength) == groupBytes, Int(view.biasLength) == groupBytes else {
                throw ModelError.indexCorrupt(detail:
                    "\(name): \(view.length) bytes (dtype \(view.dtype)); the kernel reads 4-bit affine [\(out), \(inFeatures)]")
            }
            return view
        }
        let coreRange = ink.loopCoreStart..<ink.loopCoreEnd
        var layers: [LayerWeights] = []
        for L in 0..<cfg.numLayers {
            let p = "language_model.model.layers.\(L)."
            let a = p + "self_attn."
            let global = cfg.layerIsFull(L)
            let gates = coreRange.contains(L) ? try ["q", "k", "v", "mlp"].map { g in
                (down: try bf16(p + "\(g)_message_gate.down_proj.weight", rank * 2 * D),
                 forget: try f32(p + "\(g)_message_gate.forget_gate_proj.weight", D * rank),
                 message: try f32(p + "\(g)_message_gate.message_gate_proj.weight", D * rank))
            } : []
            let expert = model.packedExpertsLayout.expert(layer: L, expert: 0)
            // Offsets fit UInt32 (checked by the layout geometry at load);
            // global scales exist only for NVFP4.
            let nvfp4 = model.packedExpertsLayout.layers[L].quant.mode == .nvfp4
            func off(_ key: String) -> UInt32 {
                guard nvfp4 || !key.hasSuffix("_global_scale") else { return 0 }
                return UInt32(clamping: expert.subTensors[key]?.offset ?? 0)
            }
            layers.append(LayerWeights(
                global: global,
                inputNorms: global
                    ? try ["q", "k", "v"].map { try bf16(p + "\($0)_input_layernorm.weight", D) }
                    : [try bf16(p + "input_layernorm.weight", D)],
                attentionQuery: L > 0 ? try f32(p + "attention_input.query", (global ? 3 : 1) * D) : nil,
                messageGates: gates,
                q: try q4(a + "q_proj.weight", out: qDim, in: D), k: try q4(a + "k_proj.weight", out: kvDim, in: D),
                v: try q4(a + "v_proj.weight", out: kvDim, in: D),
                r: try q4(a + "r_proj.weight", out: cfg.numHeads * ink.dRel, in: D),
                gate: try q4(a + "gate_proj.weight", out: qDim, in: D),
                sink: try q4(a + "sink_proj.weight", out: cfg.numHeads, in: D),
                o: try q4(a + "o_proj.weight", out: D, in: qDim),
                qClipScale: try bf16(a + "q_l2_clip.scale", qDim),
                relClipScale: try bf16(a + "rel_l2_clip.scale", cfg.numHeads * ink.dRel),
                relProj: try bf16(a + "rel_logits_proj.proj",
                                  ink.dRel * (global ? ink.relExtent : cfg.slidingWindow)),
                kConv: try bf16(a + (global ? "k_sconv.static_weight" : "k_sconv.conv1d.weight"), kvDim * K),
                vConv: try bf16(a + (global ? "v_sconv.static_weight" : "v_sconv.conv1d.weight"), kvDim * K),
                kDynProj: global ? try q4(a + "k_sconv.weight_proj.weight", out: cfg.numKVHeads * K, in: D) : nil,
                vDynProj: global ? try q4(a + "v_sconv.weight_proj.weight", out: cfg.numKVHeads * K, in: D) : nil,
                postAttentionConv: try bf16(p + "post_attention_convolution.conv1d.weight", D * K),
                postMLPConv: try bf16(p + "post_mlp_convolution.conv1d.weight", D * K),
                mlpQuery: try f32(p + "mlp_input.query", D),
                postAttentionNorm: try bf16(p + "post_attention_layernorm.weight", D),
                router: try f32(p + "mlp.gate.weight", cfg.numExperts * D),
                routerBias: try f32(p + "mlp.gate.e_score_correction_bias", cfg.numExperts),
                buckets: global ? ink.relExtent : cfg.slidingWindow,
                expertOffsets: InklingExpertOffsets(
                    gateUpWeights: off("gate_up"), gateUpScales: off("gate_up_scales"),
                    gateUpGlobalScale: off("gate_up_global_scale"),
                    downWeights: off("down"), downScales: off("down_scales"),
                    downGlobalScale: off("down_global_scale")),
                expertFormat: model.packedExpertsLayout.layers[L].quant))
        }
        self.layers = layers
        self.embedNorm = try bf16("language_model.model.embed_norm.weight", D)
        self.finalNorm = try bf16("language_model.model.norm.weight", D)
        self.finalQuery = try f32("language_model.model.final_input.query", D)
        self.messageQueries = try f32("language_model.model.message_input.query", coreRange.count * 4 * D)
        // Through throwing lookups: Model's accessors trap on a missing tensor.
        let embedding = try q4("language_model.model.embed_tokens.weight", out: cfg.vocabSize, in: D)
        self.embedding = embedding
        self.lmHead = cfg.tieWordEmbeddings
            ? embedding
            : try q4("language_model.lm_head.weight", out: cfg.vocabSize, in: D)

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
        let rows = chunkTokens
        let hd = cfg.headDim, coreCount = coreRange.count
        var kCaches: [MTLBuffer] = [], vCaches: [MTLBuffer] = [], capacities: [Int] = []
        var convStates: [[MTLBuffer]] = []
        for visit in visits {
            let capacity = cfg.layerIsFull(visit.layer)
                ? maxContext
                : min(cfg.slidingWindow + rows - 1, maxContext)
            capacities.append(capacity)
            kCaches.append(try buffer(cfg.numKVHeads * capacity * hd * 2))
            vCaches.append(try buffer(cfg.numKVHeads * capacity * hd * 2))
            convStates.append([try buffer((K - 1) * kvDim * 4), try buffer((K - 1) * kvDim * 4),
                               try buffer((K - 1) * D * 4), try buffer((K - 1) * D * 4)])
        }
        self.kCaches = kCaches
        self.vCaches = vCaches
        self.capacities = capacities
        self.convStates = convStates

        let sources = InklingKernels.maxDepthSources
        let assignmentsPerStep = rows * cfg.topKExperts
        embHalf = try buffer(rows * D * 2); hidden = try buffer(rows * D * 4)
        preludeHidden = try buffer(rows * D * 4); residual = try buffer(rows * D * 4)
        blocks = try buffer(sources * rows * D * 4); bank = try buffer(sources * rows * D * 4)
        messages = try buffer(coreCount * rows * 4 * D * 4)
        attnInputs = try buffer(rows * 3 * D * 4); gated = try buffer(rows * 4 * D * 4)
        // One state region per attention-input gate, so the three can overlap.
        msgStates = try buffer(3 * rows * ink.loopGateRank * 4)
        qIn = try buffer(rows * D * 2); kIn = try buffer(rows * D * 2); vIn = try buffer(rows * D * 2)
        qOut = try buffer(rows * qDim * 2); kOut = try buffer(rows * kvDim * 2)
        vOut = try buffer(rows * kvDim * 2)
        rOut = try buffer(rows * cfg.numHeads * ink.dRel * 2); gateOut = try buffer(rows * qDim * 2)
        sinkOut = try buffer(rows * cfg.numHeads * 2); dynOut = try buffer(rows * cfg.numKVHeads * K * 2)
        dynOutV = try buffer(rows * cfg.numKVHeads * K * 2)
        kConvOut = try buffer(rows * kvDim * 4); vConvOut = try buffer(rows * kvDim * 4)
        qClip = try buffer(rows * qDim * 4); relClip = try buffer(rows * cfg.numHeads * ink.dRel * 4)
        bias = try buffer(rows * cfg.numHeads * max(ink.relExtent, cfg.slidingWindow) * 4)
        attnOut = try buffer(rows * qDim * 2); oOut = try buffer(rows * D * 2)
        postAttn = try buffer(rows * D * 4)
        mlpIn = try buffer(rows * D * 4); normedMLP = try buffer(rows * D * 2)
        routerLogits = try buffer(rows * cfg.numExperts * 4)
        routerIndices = try buffer(assignmentsPerStep * 4)
        routerWeights = try buffer(assignmentsPerStep * 4)
        assignments = try buffer(assignmentsPerStep * 8)
        acts = try buffer(assignmentsPerStep * cfg.moeIntermediateSize * 2)
        partial = try buffer(assignmentsPerStep * D * 4)
        moeOut = try buffer(rows * D * 4); moeHalf = try buffer(rows * D * 2)
        postMLP = try buffer(rows * D * 4)
        finalHidden = try buffer(D * 4); finalHalf = try buffer(D * 2)

        reset()
    }

    // MARK: - LogitProducer

    /// Clears the convolution states. The runner stays unusable (every step
    /// throws) until a reset whose GPU clear provably completed.
    public func reset() {
        inconsistent = true
        position = 0
        saved = nil
        // Command buffers of an abandoned step must not write after the clear.
        for cb in unchecked { Self.wait(cb) }
        unchecked.removeAll()
        guard let cb = ctx.queue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else {
            resetFailure = "could not create the reset command buffer"
            return
        }
        for states in convStates {
            for state in states { blit.fill(buffer: state, range: 0..<state.length, value: 0) }
        }
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error {
            resetFailure = "reset failed: \(error.localizedDescription)"
        } else if cb.status != .completed {
            resetFailure = "reset command buffer ended with status \(cb.status.rawValue)"
        } else {
            resetFailure = nil
            inconsistent = false
        }
    }

    private func inconsistentError() -> PrefillError {
        .prefillCursorMismatch(resetFailure.map { "the runner is unusable: \($0); reset again" }
                               ?? "a failed step left the runner inconsistent; reset first")
    }

    public func prepareForContinuation(expectedPosition: Int) throws {
        guard !inconsistent else { throw inconsistentError() }
        guard expectedPosition == position else {
            throw PrefillError.prefillCursorMismatch(
                "continuation expects \(expectedPosition) but the runner is at \(position)")
        }
    }

    public func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
        try await step(tokens: [token], startPosition: position, logits: logits)
    }

    /// Prefill in chunks of up to `config.chunkTokens` rows (capped by the
    /// runner's `chunkTokens` capacity); only the last chunk computes logits
    /// (for its last row).
    func prefillChunked(tokens: ArraySlice<Int32>,
                        startPosition: Int,
                        outputMode: PrefillOutputMode,
                        config: PrefillRuntimeConfig,
                        into logits: MTLBuffer,
                        onProgress: (Int) -> Void) async throws -> PrefillResult {
        var cursor = startPosition
        var done = 0
        let all = Array(tokens)
        let limit = max(1, min(config.chunkTokens, chunkTokens))
        while done < all.count {
            try Task.checkCancellation()
            let chunk = Array(all[done..<min(done + limit, all.count)])
            let last = done + chunk.count == all.count
            try await step(tokens: chunk, startPosition: cursor, logits: last ? logits : nil)
            cursor += chunk.count
            done += chunk.count
            onProgress(done)
            await ModelTurn.current?.didPrefillChunk()
        }
        return PrefillResult(newPosition: cursor, seed: .logitsWritten)
    }

    /// Rows of `hidden` that a step overwrites after `embed_norm`: image
    /// features, as mlx-lm's `splice` replaces the image tokens' embeddings.
    struct RowSplice {
        let chunkRow: Int
        let rows: Int
        let buffer: MTLBuffer
        let offset: Int
    }

    /// Chunked prefill with FP32 rows of width `hiddenSize` in place of the
    /// embeddings of `imageRows` (ranges relative to `tokens`). Attention stays
    /// causal, as in the reference, so an image may span chunk boundaries.
    func prefillSpliced(tokens: [Int32],
                        imageRows: [(range: Range<Int>, buffer: MTLBuffer, offset: Int)],
                        startPosition: Int,
                        chunkTokens requested: Int,
                        into logits: MTLBuffer,
                        onProgress: (Int) -> Void) async throws -> PrefillResult {
        var previous = 0
        for image in imageRows {
            guard !image.range.isEmpty, image.range.lowerBound >= previous,
                  image.range.upperBound <= tokens.count,
                  image.offset >= 0,
                  image.buffer.length - image.offset >= image.range.count * floatRow else {
                throw PrefillError.prefillCursorMismatch("image rows do not fit the prompt or their buffer")
            }
            previous = image.range.upperBound
        }
        let limit = max(1, min(requested, chunkTokens))
        var done = 0
        while done < tokens.count {
            try Task.checkCancellation()
            let end = min(done + limit, tokens.count)
            let chunk = done..<end
            let splices = imageRows.compactMap { image -> RowSplice? in
                let overlap = image.range.clamped(to: chunk)
                guard !overlap.isEmpty else { return nil }
                return RowSplice(chunkRow: overlap.lowerBound - done, rows: overlap.count,
                                 buffer: image.buffer,
                                 offset: image.offset + (overlap.lowerBound - image.range.lowerBound) * floatRow)
            }
            try await step(tokens: Array(tokens[chunk]), startPosition: startPosition + done,
                           logits: end == tokens.count ? logits : nil, splices: splices)
            done = end
            onProgress(done)
            await ModelTurn.current?.didPrefillChunk()
        }
        return PrefillResult(newPosition: startPosition + tokens.count, seed: .logitsWritten)
    }

    /// Diagnostics: runs `tokens` through the prefill path in chunks of up
    /// to `chunkTokens` rows and hands `onChunk` the FP16 logits after every
    /// token of each chunk (one row of `vocabSize` values per token, as a
    /// decode step would write them). The bytes are valid only during the call.
    public func scoreChunked(tokens: [Int32], startPosition: Int, chunkTokens limit: Int,
                             onChunk: (UnsafeRawBufferPointer) throws -> Void) async throws {
        let rowBytes = cfg.vocabSize * 2
        precondition(limit >= 1 && limit <= chunkTokens)
        guard let rowScratch = ctx.device.makeBuffer(length: rowBytes, options: .storageModeShared),
              let chunkLogits = ctx.device.makeBuffer(length: limit * rowBytes, options: .storageModeShared)
        else { throw PrefillError.prefillCursorMismatch("could not allocate the scoring buffers") }
        var done = 0
        while done < tokens.count {
            try Task.checkCancellation()
            let chunk = Array(tokens[done..<min(done + limit, tokens.count)])
            try await step(tokens: chunk, startPosition: startPosition + done,
                           logits: chunkLogits, everyRow: rowScratch)
            try onChunk(UnsafeRawBufferPointer(start: chunkLogits.contents(),
                                               count: chunk.count * rowBytes))
            done += chunk.count
        }
    }

    // MARK: - Step

    /// Runs `tokens` at positions `startPosition...`; writes the FP16 logits
    /// of the last row when `logits` is given. With `everyRow` (a scratch of
    /// one logit row) it writes the logits of every row, row after row.
    private func step(tokens: [Int32], startPosition: Int, logits: MTLBuffer?,
                      everyRow: MTLBuffer? = nil, splices: [RowSplice] = []) async throws {
        let rows = tokens.count
        precondition(rows >= 1 && rows <= chunkTokens)
        guard !inconsistent else { throw inconsistentError() }
        guard startPosition == position else {
            throw PrefillError.prefillCursorMismatch(
                "produce cursor \(position) != position \(startPosition)")
        }
        guard startPosition + rows <= maxContext else {
            throw PrefillError.prefillCursorMismatch(
                "positions up to \(startPosition + rows - 1) exceed maxContext \(maxContext)")
        }
        // The embedding lookup reads row `token` unchecked.
        if let bad = tokens.first(where: { $0 < 0 || Int($0) >= cfg.vocabSize }) {
            throw PrefillError.prefillCursorMismatch(
                "token id \(bad) is outside the embedding table (\(cfg.vocabSize) rows)")
        }
        inconsistent = true
        if let pending = saved, !pending.ringsCopied, startPosition + rows > pending.ringSafeEnd {
            try saveRings()
            saved?.ringsCopied = true
        }
        let missingEncoders = kernels.missingEncoders
        sharedEncoded = true
        let D = d, eps = Float(ink.rmsNormEps)
        let blockStride = rows * D          // elements between block sources

        // Embedding.
        var cb = try commandBuffer()
        let emb = embedding
        for (row, token) in tokens.enumerated() {
            sharedEncoded = embedLookup.encode(commandBuffer: cb,
                               table: emb.buffer, tableOffset: Int(emb.offset),
                               scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                               biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                               out: embHalf, outOffset: row * D * 2,
                               tokenId: UInt32(bitPattern: token), d: UInt32(D), outScale: 1) && sharedEncoded
        }
        kernels.encodeRMSNormHalfToFloat(commandBuffer: cb, x: embHalf, gamma: view(embedNorm),
                                         out: hidden, d: D, rows: rows, eps: eps)
        if !splices.isEmpty {
            let blit = try blitEncoder(cb)
            for splice in splices {
                precondition(splice.chunkRow >= 0 && splice.chunkRow + splice.rows <= rows)
                blit.copy(from: splice.buffer, sourceOffset: splice.offset, to: hidden,
                          destinationOffset: splice.chunkRow * floatRow, size: splice.rows * floatRow)
            }
            blit.endEncoding()
        }
        submit(cb)

        var blockCount = 0
        var preludeBlocks = 0
        lastRoutedExperts = []
        for (index, visit) in visits.enumerated() {
            if let pass = visit.startsPass {
                if pass == 0 {
                    // Remember the prelude output every pass restarts from.
                    preludeBlocks = blockCount
                    try copy(hidden, to: preludeHidden, bytes: rows * floatRow)
                } else {
                    try prepareMessages(preludeBlocks: preludeBlocks, blockCount: blockCount, rows: rows)
                    try copy(preludeHidden, to: hidden, bytes: rows * floatRow)
                    blockCount = preludeBlocks
                }
            }
            blockCount = try await runLayer(visit: visit, visitIndex: index, blockCount: blockCount,
                                            startPosition: startPosition, rows: rows)
        }

        if let logits {
            let tHead = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            cb = try commandBuffer()
            if let everyRow {
                // Row by row through the decode head; each row's logits are
                // copied out before the next row reuses the head scratch.
                let rowBytes = cfg.vocabSize * 2
                for row in 0..<rows {
                    encodeHead(cb, row: row, blockCount: blockCount, blockStride: blockStride, into: everyRow)
                    let blit = try blitEncoder(cb)
                    blit.copy(from: everyRow, sourceOffset: 0, to: logits,
                              destinationOffset: row * rowBytes, size: rowBytes)
                    blit.endEncoding()
                }
            } else {
                encodeHead(cb, row: rows - 1, blockCount: blockCount, blockStride: blockStride, into: logits)
            }
            submit(cb)
            try drain()
            counters.headNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tHead
        }
        try drain()
        guard kernels.missingEncoders == missingEncoders, sharedEncoded else {
            throw PrefillError.prefillCursorMismatch(
                "a dispatch had no compute encoder; the step's output is incomplete")
        }
        position = startPosition + rows
        inconsistent = false
    }

    /// Final norm, depth attention over the recorded blocks, output norm and
    /// LM head for one row of the current step.
    private func encodeHead(_ cb: MTLCommandBuffer, row: Int, blockCount: Int, blockStride: Int,
                            into logits: MTLBuffer) {
        let D = d
        kernels.encodeRMSNorm(commandBuffer: cb, x: hidden, xOffset: row * floatRow, out: blocks,
                              outOffset: (blockCount * blockStride + row * D) * 4, d: D, eps: 1e-6)
        kernels.encodeDepthAttention(commandBuffer: cb, sources: blocks,
                                     sourcesOffset: row * floatRow, count: blockCount + 1,
                                     sourceStride: blockStride,
                                     queries: finalQuery.buffer, queriesOffset: Int(finalQuery.offset),
                                     queryCount: 1, out: finalHidden, d: D)
        kernels.encodeRMSNormToHalf(commandBuffer: cb, x: finalHidden, gamma: view(finalNorm),
                                    out: finalHalf, d: D, eps: Float(ink.rmsNormEps))
        project(cb, lmHead, x: finalHalf, y: logits, rows: 1, outFeatures: cfg.vocabSize, inFeatures: D)
        kernels.encodeMaskPaddedLogits(commandBuffer: cb, logits: logits,
                                       unpadded: ink.unpaddedVocabSize, vocab: cfg.vocabSize)
    }

    /// Bank for the next pass, per row: the blocks recorded after the previous
    /// pass's first core block plus rms(hidden); one depth attention per core
    /// layer gives its four messages (query, key, value, MLP).
    private func prepareMessages(preludeBlocks: Int, blockCount: Int, rows: Int) throws {
        let D = d, blockBytes = rows * floatRow
        let first = preludeBlocks + 1
        let carried = max(blockCount - first, 0)
        let cb = try commandBuffer()
        if carried > 0 {
            let blit = try blitEncoder(cb)
            blit.copy(from: blocks, sourceOffset: first * blockBytes, to: bank,
                      destinationOffset: 0, size: carried * blockBytes)
            blit.endEncoding()
        }
        kernels.encodeRMSNorm(commandBuffer: cb, x: hidden, out: bank,
                              outOffset: carried * blockBytes, d: D, rows: rows, eps: 1e-6)
        let coreCount = ink.loopCoreEnd - ink.loopCoreStart
        for i in 0..<coreCount {
            kernels.encodeDepthAttention(
                commandBuffer: cb, sources: bank, count: carried + 1, sourceStride: rows * D,
                queries: messageQueries.buffer,
                queriesOffset: Int(messageQueries.offset) + i * 4 * floatRow,
                queryCount: 4, out: messages, outOffset: i * rows * 4 * floatRow, outStride: 4 * D,
                d: D, rows: rows)
        }
        submit(cb)
    }

    /// One decoder-layer visit over `rows` tokens. Returns the updated block
    /// count.
    private func runLayer(visit: Visit, visitIndex v: Int, blockCount: Int,
                          startPosition: Int, rows: Int) async throws -> Int {
        let L = visit.layer
        let w = layers[L]
        let D = d, eps = Float(ink.rmsNormEps)
        let hd = cfg.headDim, Hq = cfg.numHeads, Hkv = cfg.numKVHeads
        let qDim = Hq * hd, kvDim = Hkv * hd, K = ink.sconvKernelSize
        let blockStride = rows * D
        var blockCount = blockCount
        let messageBase = visit.messageIndex.map { $0 * rows * 4 * floatRow }

        let tCb1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let cb = try commandBuffer()
        // Decode encodes the visit's dispatches into one serial compute
        // encoder; prefill's QMM opens its own encoders.
        if rows == 1 { kernels.beginSharedEncoder(cb, concurrent: true) }

        // Attention input: depth attention over the blocks and rms(h).
        kernels.encodeRMSNorm(commandBuffer: cb, x: hidden, out: blocks,
                              outOffset: blockCount * blockStride * 4, d: D, rows: rows, eps: 1e-6)
        if let query = w.attentionQuery {
            kernels.encodeDepthAttention(commandBuffer: cb, sources: blocks, count: blockCount + 1,
                                         sourceStride: blockStride,
                                         queries: query.buffer, queriesOffset: Int(query.offset),
                                         queryCount: w.global ? 3 : 1, out: attnInputs,
                                         outStride: 3 * D, d: D, rows: rows)
        }
        // Source j of q/k/v per row: depth-attention rows, or h at layer 0.
        func source(_ j: Int) -> (buffer: MTLBuffer, offset: Int, stride: Int) {
            guard w.attentionQuery != nil else { return (hidden, 0, D) }
            return (attnInputs, (w.global ? j : 0) * floatRow, 3 * D)
        }
        let inputs = [qIn, kIn, vIn]
        if let messageBase {
            // The three gates are independent: each phase runs them together.
            let stateBytes = rows * ink.loopGateRank * 4
            for parts in [InklingKernels.MessageGateParts.down, .apply] {
                kernels.concurrently {
                    for j in 0..<3 {
                        let src = source(j)
                        let g = w.messageGates[j]
                        kernels.encodeMessageGate(commandBuffer: cb, h: src.buffer, hOffset: src.offset,
                                                  hStride: src.stride,
                                                  m: messages, mOffset: messageBase + j * floatRow, mStride: 4 * D,
                                                  down: view(g.down), forget: view(g.forget),
                                                  message: view(g.message), states: msgStates,
                                                  statesOffset: j * stateBytes,
                                                  out: gated, outOffset: j * floatRow, outStride: 4 * D,
                                                  d: D, rank: ink.loopGateRank, rows: rows, eps: 1e-6,
                                                  parts: parts)
                    }
                }
            }
            kernels.concurrently {
                for j in 0..<3 {
                    kernels.encodeRMSNormToHalf(commandBuffer: cb, x: gated, xOffset: j * floatRow,
                                                xStride: 4 * D,
                                                gamma: view(w.inputNorms[w.global ? j : 0]),
                                                out: inputs[j], d: D, rows: rows, eps: eps)
                }
            }
        } else if w.global {
            kernels.concurrently {
                for j in 0..<3 {
                    let src = source(j)
                    kernels.encodeRMSNormToHalf(commandBuffer: cb, x: src.buffer, xOffset: src.offset,
                                                xStride: src.stride, gamma: view(w.inputNorms[j]),
                                                out: inputs[j], d: D, rows: rows, eps: eps)
                }
            }
        } else {
            let src = source(0)
            kernels.encodeRMSNormToHalf(commandBuffer: cb, x: src.buffer, xOffset: src.offset,
                                        xStride: src.stride, gamma: view(w.inputNorms[0]),
                                        out: qIn, d: D, rows: rows, eps: eps)
        }
        let kInput = (messageBase != nil || w.global) ? kIn : qIn
        let vInput = (messageBase != nil || w.global) ? vIn : qIn

        // Projections (independent: each reads an input row and writes its
        // own output).
        kernels.concurrently {
            project(cb, w.q, x: qIn, y: qOut, rows: rows, outFeatures: qDim, inFeatures: D)
            project(cb, w.k, x: kInput, y: kOut, rows: rows, outFeatures: kvDim, inFeatures: D)
            project(cb, w.v, x: vInput, y: vOut, rows: rows, outFeatures: kvDim, inFeatures: D)
            project(cb, w.r, x: qIn, y: rOut, rows: rows, outFeatures: Hq * ink.dRel, inFeatures: D)
            project(cb, w.gate, x: qIn, y: gateOut, rows: rows, outFeatures: qDim, inFeatures: D)
            project(cb, w.sink, x: qIn, y: sinkOut, rows: rows, outFeatures: Hq, inFeatures: D)
            if let kDyn = w.kDynProj, let vDyn = w.vDynProj {
                project(cb, kDyn, x: kInput, y: dynOut, rows: rows, outFeatures: Hkv * K, inFeatures: D)
                project(cb, vDyn, x: vInput, y: dynOutV, rows: rows, outFeatures: Hkv * K, inFeatures: D)
            }
        }

        // Key/value short convolutions and the query/relative clips
        // (clip, then the global-layer temperature), then the cache writes
        // and the relative bias.
        let states = convStates[v]
        let taus: [Float] = (0..<rows).map { r in
            guard w.global else { return 1 }
            let p = Double(startPosition + r + 1) / Double(ink.logScalingNFloor)
            return Float(1 + ink.logScalingAlpha * log(max(p, 1)))
        }
        kernels.concurrently {
            if w.kDynProj != nil, w.vDynProj != nil {
                kernels.encodeShortConvDynamic(commandBuffer: cb, x: kOut, staticW: w.kConv.buffer,
                                               staticWOffset: Int(w.kConv.offset), dyn: dynOut,
                                               state: states[0], out: kConvOut,
                                               channels: kvDim, kernel: K, heads: Hkv, rows: rows)
                kernels.encodeShortConvDynamic(commandBuffer: cb, x: vOut, staticW: w.vConv.buffer,
                                               staticWOffset: Int(w.vConv.offset), dyn: dynOutV,
                                               state: states[1], out: vConvOut,
                                               channels: kvDim, kernel: K, heads: Hkv, rows: rows)
            } else {
                kernels.encodeShortConvStatic(commandBuffer: cb, x: kOut, inputIsFloat: false,
                                              w: w.kConv.buffer, wOffset: Int(w.kConv.offset),
                                              state: states[0], out: kConvOut,
                                              channels: kvDim, kernel: K, rows: rows)
                kernels.encodeShortConvStatic(commandBuffer: cb, x: vOut, inputIsFloat: false,
                                              w: w.vConv.buffer, wOffset: Int(w.vConv.offset),
                                              state: states[1], out: vConvOut,
                                              channels: kvDim, kernel: K, rows: rows)
            }
            kernels.encodeL2Clip(commandBuffer: cb, x: qOut, scale: view(w.qClipScale), out: qClip,
                                 heads: Hq, dim: hd, threshold: Float(ink.qkL2ClipThreshold), taus: taus)
            kernels.encodeL2Clip(commandBuffer: cb, x: rOut, scale: view(w.relClipScale), out: relClip,
                                 heads: Hq, dim: ink.dRel, threshold: Float(ink.relL2ClipThreshold), taus: taus)
        }
        let capacity = capacities[v]
        kernels.concurrently {
            kernels.encodeKVStore(commandBuffer: cb, k: kConvOut, v: vConvOut,
                                  kCache: kCaches[v], vCache: vCaches[v],
                                  kvHeads: Hkv, dim: hd, capacity: capacity, p0: startPosition, rows: rows,
                                  threshold: Float(ink.qkL2ClipThreshold), eps: eps)
            kernels.encodeRelativeBias(commandBuffer: cb, rel: relClip, proj: w.relProj.buffer,
                                       projOffset: Int(w.relProj.offset), bias: bias,
                                       heads: rows * Hq, dRel: ink.dRel, buckets: w.buckets)
        }
        kernels.encodeAttention(commandBuffer: cb, q: qClip, kCache: kCaches[v], vCache: vCaches[v],
                                bias: bias, sinks: sinkOut, gate: gateOut, out: attnOut,
                                qHeads: Hq, kvHeads: Hkv, headDim: hd, capacity: capacity,
                                p0: startPosition, rows: rows,
                                window: w.global ? 0 : cfg.slidingWindow,
                                buckets: w.buckets, scale: 1 / Float(hd).squareRoot())
        project(cb, w.o, x: attnOut, y: oOut, rows: rows, outFeatures: D, inFeatures: qDim)
        kernels.encodeShortConvStatic(commandBuffer: cb, x: oOut, inputIsFloat: false,
                                      w: w.postAttentionConv.buffer,
                                      wOffset: Int(w.postAttentionConv.offset),
                                      state: states[2], out: postAttn, channels: D, kernel: K, rows: rows)

        // Residual: a block boundary records rms(h) as a block and restarts
        // the residual stream from the attention output.
        let residualStream: MTLBuffer
        if L % ink.attnResBlockSize == 0 {
            blockCount += 1
            residualStream = postAttn
        } else {
            kernels.encodeAdd(commandBuffer: cb, a: hidden, b: postAttn, out: residual, count: rows * D)
            residualStream = residual
        }

        // MLP input: depth attention, optional message gate, post-attention norm.
        kernels.encodeRMSNorm(commandBuffer: cb, x: residualStream, out: blocks,
                              outOffset: blockCount * blockStride * 4, d: D, rows: rows, eps: 1e-6)
        kernels.encodeDepthAttention(commandBuffer: cb, sources: blocks, count: blockCount + 1,
                                     sourceStride: blockStride,
                                     queries: w.mlpQuery.buffer, queriesOffset: Int(w.mlpQuery.offset),
                                     queryCount: 1, out: mlpIn, d: D, rows: rows)
        var mlpSource = (buffer: mlpIn, offset: 0, stride: D)
        if let messageBase {
            let g = w.messageGates[3]
            kernels.encodeMessageGate(commandBuffer: cb, h: mlpIn,
                                      m: messages, mOffset: messageBase + 3 * floatRow, mStride: 4 * D,
                                      down: view(g.down), forget: view(g.forget),
                                      message: view(g.message), states: msgStates,
                                      out: gated, outOffset: 3 * floatRow, outStride: 4 * D,
                                      d: D, rank: ink.loopGateRank, rows: rows, eps: 1e-6)
            mlpSource = (gated, 3 * floatRow, 4 * D)
        }
        kernels.encodeRMSNormToHalf(commandBuffer: cb, x: mlpSource.buffer, xOffset: mlpSource.offset,
                                    xStride: mlpSource.stride, gamma: view(w.postAttentionNorm),
                                    out: normedMLP, d: D, rows: rows, eps: eps)
        kernels.encodeRouter(commandBuffer: cb, w: w.router.buffer, wOffset: Int(w.router.offset),
                             bias: w.routerBias.buffer, biasOffset: Int(w.routerBias.offset),
                             x: normedMLP, logits: routerLogits, indices: routerIndices,
                             weights: routerWeights, experts: cfg.numExperts, d: D,
                             topK: cfg.topKExperts, routeScale: Float(ink.routeScale), rows: rows)
        kernels.endSharedEncoder()
        submit(cb)
        try drain()
        counters.cb1Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb1

        try await runExperts(layer: L, weights: w, rows: rows)

        let cb2 = try commandBuffer()
        kernels.beginSharedEncoder(cb2)
        kernels.encodeToHalf(commandBuffer: cb2, x: moeOut, out: moeHalf, count: rows * D)
        kernels.encodeShortConvStatic(commandBuffer: cb2, x: moeHalf, inputIsFloat: false,
                                      w: w.postMLPConv.buffer, wOffset: Int(w.postMLPConv.offset),
                                      state: states[3], out: postMLP, channels: D, kernel: K, rows: rows)
        kernels.encodeAdd(commandBuffer: cb2, a: residualStream, b: postMLP, out: hidden, count: rows * D)
        kernels.endSharedEncoder()
        submit(cb2)
        return blockCount
    }

    /// Routed experts for every row: each distinct expert is fetched once and
    /// applied to all rows that chose it, at most `expertBatchLimit` at a time
    /// (the next fetch may reuse their cache slots, so each batch completes
    /// first). Leaves `moeOut[t, :]` (FP32).
    private func runExperts(layer L: Int, weights w: LayerWeights, rows: Int) async throws {
        let K = cfg.topKExperts, D = d, F = cfg.moeIntermediateSize
        let count = rows * K
        let picked = routerIndices.contents().bindMemory(to: UInt32.self, capacity: count)
        let choices = (0..<count).map { min(Int(picked[$0]), cfg.numExperts - 1) }
        lastRoutedExperts.append(Array(choices[((rows - 1) * K)..<(rows * K)]))
        var distinct: [Int] = []
        for e in choices where !distinct.contains(e) { distinct.append(e) }

        if distinct.count <= expertBatchLimit, model.routedExpertCacheSlotCount(layer: L) != nil,
           let plan = try model.planRoutedExperts(layer: L, experts: distinct) {
            try await runExpertsOverlapped(layer: L, weights: w, rows: rows,
                                           choices: choices, plan: plan)
            return
        }

        let table = assignments.contents().bindMemory(to: UInt32.self, capacity: count * 2)
        var written = 0
        var batchStart = 0
        while batchStart < distinct.count {
            let batch = Array(distinct[batchStart..<min(batchStart + expertBatchLimit, distinct.count)])
            batchStart += batch.count
            let tIO = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let blobs = try await model.fetchRoutedExperts(layer: L, experts: batch)
            counters.ioNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIO

            let first = written
            for (g, expert) in choices.enumerated() {
                guard let slot = batch.firstIndex(of: expert) else { continue }
                table[2 * written] = UInt32(g)
                table[2 * written + 1] = UInt32(slot)
                written += 1
            }
            let tCb = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let cb = try commandBuffer()
            let slots = blobs.map { (buffer: $0.buffer, offset: Int($0.offset)) }
            kernels.encodeExpertGroupedGateUp(
                commandBuffer: cb, format: w.expertFormat, slots: slots, offsets: w.expertOffsets,
                x: normedMLP, acts: acts, assignments: assignments, assignmentsOffset: first * 8,
                count: written - first, d: D, f: F, k: K,
                gateSoftcap: Float(ink.mlpGateSoftcap), upSoftcap: Float(ink.mlpUpSoftcap))
            kernels.encodeExpertGroupedDown(
                commandBuffer: cb, format: w.expertFormat, slots: slots, offsets: w.expertOffsets,
                acts: acts, weights: routerWeights, partial: partial,
                assignments: assignments, assignmentsOffset: first * 8,
                count: written - first, d: D, f: F, k: K)
            if batchStart >= distinct.count {
                kernels.encodeMoEReduce(commandBuffer: cb, partial: partial, out: moeOut,
                                        d: D, k: K, rows: rows)
            }
            submit(cb)
            try drain()
            counters.cb2Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb
        }
    }

    /// One fetch for all distinct experts, with the cached ones computed
    /// while the misses are read: the plan reserves the hit slots, so the
    /// misses never overwrite a slot the hit command buffer reads. Each
    /// assignment `g` writes only `acts[g]` and `partial[g]`, so the split
    /// gives the same result as one batch. Returns without waiting for the
    /// GPU; the next visit's router wait covers these command buffers.
    private func runExpertsOverlapped(layer L: Int, weights w: LayerWeights, rows: Int,
                                      choices: [Int], plan: RoutedExpertFetchPlan) async throws {
        let K = cfg.topKExperts, D = d, F = cfg.moeIntermediateSize
        let missed = Set(plan.misses)
        let hitIndices = plan.experts.indices.filter { !missed.contains($0) }
        let missIndices = plan.misses
        let views = try model.routedExpertBuffers(for: plan)

        // Assignments: the hit group first, then the miss group; each slot
        // number indexes its group's slot table.
        let table = assignments.contents().bindMemory(to: UInt32.self, capacity: choices.count * 2)
        var written = 0
        func writeGroup(_ group: [Int]) -> (first: Int, count: Int) {
            let first = written
            for (g, expert) in choices.enumerated() {
                guard let slot = group.firstIndex(where: { plan.experts[$0] == expert }) else { continue }
                table[2 * written] = UInt32(g)
                table[2 * written + 1] = UInt32(slot)
                written += 1
            }
            return (first, written - first)
        }
        let hitRange = writeGroup(hitIndices)
        let missRange = writeGroup(missIndices)

        func encodeGroup(_ cb: MTLCommandBuffer, _ group: [Int], _ range: (first: Int, count: Int),
                         _ blobs: [TensorView]) {
            guard !group.isEmpty else { return }
            let slots = group.map { (buffer: blobs[$0].buffer, offset: Int(blobs[$0].offset)) }
            kernels.encodeExpertGroupedGateUp(
                commandBuffer: cb, format: w.expertFormat, slots: slots, offsets: w.expertOffsets,
                x: normedMLP, acts: acts, assignments: assignments, assignmentsOffset: range.first * 8,
                count: range.count, d: D, f: F, k: K,
                gateSoftcap: Float(ink.mlpGateSoftcap), upSoftcap: Float(ink.mlpUpSoftcap))
            kernels.encodeExpertGroupedDown(
                commandBuffer: cb, format: w.expertFormat, slots: slots, offsets: w.expertOffsets,
                acts: acts, weights: routerWeights, partial: partial,
                assignments: assignments, assignmentsOffset: range.first * 8,
                count: range.count, d: D, f: F, k: K)
        }

        var tCb = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        var blobs = views
        if !missIndices.isEmpty {
            if !hitIndices.isEmpty {
                let hitCB = try commandBuffer()
                kernels.beginSharedEncoder(hitCB)
                encodeGroup(hitCB, hitIndices, hitRange, views)
                kernels.endSharedEncoder()
                submit(hitCB)
                overlappedFetches += 1
            }
            counters.cb2Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb
            let tIO = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            blobs = try await model.fetchRoutedExperts(plan: plan)
            counters.ioNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIO
            tCb = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        }
        let cb = try commandBuffer()
        kernels.beginSharedEncoder(cb)
        if missIndices.isEmpty {
            encodeGroup(cb, hitIndices, hitRange, blobs)
        } else {
            encodeGroup(cb, missIndices, missRange, blobs)
        }
        kernels.encodeMoEReduce(commandBuffer: cb, partial: partial, out: moeOut, d: D, k: K, rows: rows)
        kernels.endSharedEncoder()
        // No wait: the next visit's command buffers queue behind this one
        // and depend on its output, so the CPU next waits for the next
        // router result. The cache slots read here are only refilled at this
        // layer's next visit, after that wait.
        submit(cb)
        counters.cb2Nanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tCb
    }

    // MARK: - Helpers

    private func view(_ t: TensorView) -> (buffer: MTLBuffer, offset: Int) {
        (t.buffer, Int(t.offset))
    }

    /// Affine INT4 projection of `rows` FP16 rows: GEMV for one row (the
    /// decode path), the prefill QMM for a chunk.
    private func project(_ cb: MTLCommandBuffer, _ t: TensorView, x: MTLBuffer, y: MTLBuffer,
                         rows: Int, outFeatures: Int, inFeatures: Int) {
        let encoded: Bool
        if rows == 1, let encoder = kernels.sharedEncoder(for: cb) {
            int4.encode(encoder: encoder,
                        weights: t.buffer, weightsOffset: Int(t.offset),
                        scales: t.buffer, scalesOffset: Int(t.scaleOffset),
                        biases: t.buffer, biasesOffset: Int(t.biasOffset),
                        x: x, y: y, m: UInt32(outFeatures), n: UInt32(inFeatures))
            kernels.didEncode(on: encoder)
            encoded = true
        } else if rows == 1 {
            encoded = int4.encode(commandBuffer: cb,
                        weights: t.buffer, weightsOffset: Int(t.offset),
                        scales: t.buffer, scalesOffset: Int(t.scaleOffset),
                        biases: t.buffer, biasesOffset: Int(t.biasOffset),
                        x: x, y: y, m: UInt32(outFeatures), n: UInt32(inFeatures))
        } else {
            encoded = qmm.encode(commandBuffer: cb,
                       weights: t.buffer, weightsOffset: Int(t.offset),
                       scales: t.buffer, scalesOffset: Int(t.scaleOffset),
                       biases: t.buffer, biasesOffset: Int(t.biasOffset),
                       x: x, y: y, t: rows, n: outFeatures, k: inFeatures)
        }
        if !encoded { sharedEncoded = false }
    }

    /// Synchronous wait, callable from the async step.
    private static func wait(_ cb: MTLCommandBuffer) {
        cb.waitUntilCompleted()
    }

    private func copy(_ source: MTLBuffer, to destination: MTLBuffer, bytes: Int) throws {
        let cb = try commandBuffer()
        let blit = try blitEncoder(cb)
        blit.copy(from: source, sourceOffset: 0, to: destination, destinationOffset: 0, size: bytes)
        blit.endEncoding()
        submit(cb)
    }

    /// Metal can return no command buffer or encoder (device loss); the
    /// step then fails instead of trapping.
    private func commandBuffer() throws -> MTLCommandBuffer {
        guard let cb = ctx.queue.makeCommandBuffer() else {
            throw PrefillError.prefillCursorMismatch("Metal returned no command buffer")
        }
        return cb
    }

    private func blitEncoder(_ cb: MTLCommandBuffer) throws -> MTLBlitCommandEncoder {
        guard let blit = cb.makeBlitCommandEncoder() else {
            throw PrefillError.prefillCursorMismatch("Metal returned no blit encoder")
        }
        return blit
    }

    private func submit(_ cb: MTLCommandBuffer) {
        cb.commit()
        unchecked.append(cb)
    }

    /// Waits for every submitted command buffer, then throws the first
    /// error. A failed buffer must not skip the waits on the ones behind it:
    /// the caller may refill their cache slots right after this returns.
    private func drain() throws {
        let pending = unchecked
        unchecked.removeAll()
        var firstError: Error?
        for cb in pending {
            Self.wait(cb)
            guard firstError == nil else { continue }
            if let error = cb.error {
                firstError = error
            } else if cb.status != .completed {
                firstError = PrefillError.prefillCursorMismatch(
                    "command buffer ended with status \(cb.status.rawValue)")
            }
        }
        if let firstError { throw firstError }
    }
}

extension InklingForwardRunner: MultimodalPrefillRunner {
    /// Image prompts: Inkling 2 features (FP32, `hiddenSize` wide) replace
    /// the embeddings of their image tokens; everything else is the text
    /// prefill. Fails closed on features of another family.
    public func prefillMultimodal(input: MultimodalPrefillInput,
                                  startPosition: Int,
                                  outputMode: PrefillOutputMode,
                                  config: PrefillRuntimeConfig,
                                  into logits: MTLBuffer,
                                  onProgress: (Int) -> Void) async throws -> PrefillResult {
        guard input.featureLayout == .inkling2,
              input.imageSpans.allSatisfy({ $0.features.hiddenSize == cfg.hiddenSize }) else {
            throw PrefillError.chunkedUnsupported("these image features are not Inkling 2's")
        }
        let tokens = input.embeddingTokenIDs
        guard !tokens.isEmpty else {
            return PrefillResult(newPosition: startPosition, seed: .logitsWritten)
        }
        return try await prefillSpliced(
            tokens: tokens,
            imageRows: input.imageSpans.map { ($0.tokenRange, $0.features.buffer, 0) },
            startPosition: startPosition, chunkTokens: config.chunkTokens,
            into: logits, onProgress: onProgress)
    }
}

extension InklingForwardRunner: PromptStateSnapshotting {
    public func capturePromptSnapshot() throws -> PromptStateSnapshot {
        guard !inconsistent else { throw inconsistentError() }
        guard position > 0 else {
            throw PrefillError.prefillCursorMismatch("a prompt snapshot needs at least one token")
        }
        saved = nil
        if savedConvStates.isEmpty {
            savedConvStates = try convStates.map { states in
                try states.map { try stateBuffer(length: $0.length) }
            }
        }
        let cb = try commandBuffer()
        let blit = try blitEncoder(cb)
        for (live, copies) in zip(convStates, savedConvStates) {
            for (state, copy) in zip(live, copies) {
                blit.copy(from: state, sourceOffset: 0, to: copy, destinationOffset: 0, size: state.length)
            }
        }
        blit.endEncoding()
        submit(cb)
        try drain()
        // A query at q reads the keys of q - window + 1 ... q, so the first
        // restored step needs the window before the snapshot less one. A write
        // lands on the slot of the position one capacity earlier.
        let lowestNeeded = max(0, position - cfg.slidingWindow + 1)
        let ringSafeEnd = localVisits.map { lowestNeeded + capacities[$0] }.min() ?? .max
        let snapshot = PromptStateSnapshot(position: position)
        saved = SavedPrompt(snapshot: snapshot, ringSafeEnd: ringSafeEnd, ringsCopied: false)
        return snapshot
    }

    public func restorePromptSnapshot(_ snapshot: PromptStateSnapshot) throws {
        guard !inconsistent else { throw inconsistentError() }
        guard let saved, saved.snapshot == snapshot else {
            throw PrefillError.prefillCursorMismatch("the prompt snapshot is no longer current")
        }
        // Positions only grow between a capture and a reset, which drops it.
        guard position >= snapshot.position else {
            throw PrefillError.prefillCursorMismatch(
                "the runner is at \(position), before the snapshot at \(snapshot.position)")
        }
        let cb = try commandBuffer()
        let blit = try blitEncoder(cb)
        for (live, copies) in zip(convStates, savedConvStates) {
            for (state, copy) in zip(live, copies) {
                blit.copy(from: copy, sourceOffset: 0, to: state, destinationOffset: 0, size: state.length)
            }
        }
        if saved.ringsCopied {
            for (visit, copy) in savedRings {
                blit.copy(from: copy.k, sourceOffset: 0, to: kCaches[visit], destinationOffset: 0,
                          size: kCaches[visit].length)
                blit.copy(from: copy.v, sourceOffset: 0, to: vCaches[visit], destinationOffset: 0,
                          size: vCaches[visit].length)
            }
        }
        blit.endEncoding()
        // A restore that fails midway leaves a mix of both states.
        inconsistent = true
        submit(cb)
        try drain()
        position = snapshot.position
        inconsistent = false
    }

    public func discardPromptSnapshot() {
        saved = nil
        savedConvStates = []
        savedRings = [:]
    }

    public var promptSnapshotBytes: Int {
        savedConvStates.joined().reduce(0) { $0 + $1.length }
            + savedRings.values.reduce(0) { $0 + $1.k.length + $1.v.length }
    }

    /// Indices of the visits whose KV cache is a sliding ring.
    private var localVisits: [Int] {
        visits.indices.filter { !cfg.layerIsFull(visits[$0].layer) }
    }

    /// Copies every sliding ring into the snapshot, before a step overwrites a
    /// row the snapshot still needs. Waits, so the step cannot overtake it.
    private func saveRings() throws {
        for visit in localVisits where savedRings[visit] == nil {
            savedRings[visit] = (try stateBuffer(length: kCaches[visit].length),
                                 try stateBuffer(length: vCaches[visit].length))
        }
        let cb = try commandBuffer()
        let blit = try blitEncoder(cb)
        for (visit, copy) in savedRings {
            blit.copy(from: kCaches[visit], sourceOffset: 0, to: copy.k, destinationOffset: 0,
                      size: kCaches[visit].length)
            blit.copy(from: vCaches[visit], sourceOffset: 0, to: copy.v, destinationOffset: 0,
                      size: vCaches[visit].length)
        }
        blit.endEncoding()
        submit(cb)
        try drain()
    }

    private func stateBuffer(length: Int) throws -> MTLBuffer {
        guard let buffer = ctx.device.makeBuffer(length: max(length, 16), options: .storageModeShared) else {
            throw ModelError.residentBufferWrapFailed
        }
        return buffer
    }
}
