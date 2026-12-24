import Foundation
import Metal

/// Forward pass of Qwen4-35B-A3B, following mlx-lm's `qwen4_exp` model:
///
///     H = [e, e, e, e]                       4 residual streams, FP32
///     per layer: H += PLE(H, ids)            (PLE layer only)
///                x, inj = HC_attn(H); H += inj * (GDN | attention)(x)
///                x, inj = HC_mlp(H);  H += inj * MoE(x)
///     logits = lm_head(mixer(H))             no final norm
///
/// Attention layers run the QSA indexer (docs/QWEN4_PLAN.md, phase 4, M2):
/// every step stores the raw index keys and pools each completed block of
/// `indexerCompressRatio` keys into a block key. A query row that sees at
/// most `indexerBudget / ratio` complete blocks attends densely (the
/// indexer would keep every token); any later row attends over the tokens
/// of its best `budget / ratio` blocks plus its own partial block, gathered
/// from the KV cache. A step runs one decode row or a
/// prefill chunk of up to `chunkCapacity` rows; the Qwen4 kernels take rows,
/// the projections switch from GEMV to QMM, and GDN, attention and the
/// experts use the prefill kernels of the Qwen 3.6 path.
///
/// Images (docs/QWEN4_VISION_PLAN.md) replace the embeddings of their pad
/// tokens; every token then has a (t, h, w) position (`QwenMRoPE`). The
/// attention's Q and K and the indexer's queries rotate at the row's
/// position, a block key at the position of the block's first token. The
/// n-gram hash still sees the pad tokens' ids.
public final class Qwen4ForwardRunner: ForwardRunner, ChunkedPrefillRunner, ContextWindowReporting,
                                       @unchecked Sendable {
    public let maxContext: Int
    /// Rows of one prefill chunk.
    public let chunkCapacity: Int
    public private(set) var counters = ForwardRunnerCounters()
    public var continuationPosition: Int { position }

    private struct HyperConnection {
        let norm: TensorView        // BF16 [streams * d], stored 1 + w
        let down: TensorView        // 4-bit [rank (+ streams), streams * d]
        let up: TensorView          // 4-bit [streams * d, rank]
        let inject: Bool
    }

    private struct Indexer {
        let qk: TensorView          // 4-bit [(heads + 1) * headDim, d]
        let qNorm, kNorm: TensorView
        let rawKeys: MTLBuffer      // FP16 [maxContext, headDim]
        let blockKeys: MTLBuffer    // FP16 [maxContext / ratio, headDim]
    }

    private struct LayerWeights {
        let linear: Bool
        let indexer: Indexer?
        let attnHC: HyperConnection
        let mlpHC: HyperConnection
        let router: TensorView      // BF16 [experts, d]
        let shared: (gate: SharedExpertProjection, up: SharedExpertProjection,
                     down: SharedExpertProjection)
        let sharedGate: TensorView  // 4-bit [1, d]
    }

    private struct PLEWeights {
        let keyProj, valueProj: TensorView
        let normKey, normQuery, normConv, conv: TensorView
        let tables: [ManifestPLETable]
        let file: FileHandle
        let recordBytes: Int
        let tableDim: Int
    }

    private let model: Model
    private let ctx: MetalContext
    private let cfg: ArchConfig
    private let q4cfg: Qwen4Config
    private let kernels: Qwen4Kernels
    private let int4: DequantInt4GEMV
    private let qmm: PrefillInt4QMM
    private let embedLookup: EmbedLookupInt4
    private let prefillEmbed: PrefillEmbedLookupInt4
    private let floatRows: PrefillFloatRowsToHalf
    private let rms: RMSNorm
    private let rope: RoPE
    private let elementwise: Elementwise
    private let attention: Attention
    private let prefillQKVEpilogue: PrefillQKVEpilogue
    private let prefillAttention: PrefillAttention
    private let gdn: GDN
    private let gdnState: GDNStateManager
    private let kv: KVCacheManager
    public var contextBytes: UInt64? {
        layers.reduce(kv.allocatedBytes) { sum, layer in
            sum + UInt64((layer.indexer?.rawKeys.length ?? 0) + (layer.indexer?.blockKeys.length ?? 0))
        }
    }
    private let shared: SharedExpertRuntime
    private let prefillShared: PrefillSharedExpert
    private let moe: MoE
    private let prefillGroupedMoE: PrefillGroupedRoutedMoE
    private let prefillMoE: PrefillMoE
    private let layers: [LayerWeights]
    private let mixer: HyperConnection
    private let ple: PLEWeights
    private var hasher: Qwen4NGramHasher

    // Scratch for `chunkCapacity` rows.
    private let tokenIDs, embHalf, h, hn, down, act, inj, up, x: MTLBuffer
    private let pleStaged, pleE, pleKey, pleKn, pleV, pleQn, pleG, pleGn, pleConvState: MTLBuffer
    private let qPacked, q, gate, kStage, vStage, attnOut, blockOut: MTLBuffer
    private let gdnQKV, gdnConv, gdnZ, gdnA, gdnB, gdnY, gdnOut: MTLBuffer
    private let routerLogits, routerIndices, routerWeights: MTLBuffer
    private let sharedOut, routedOut, sharedGateOut, sharedScratchGate, sharedScratchUp, sharedScratchAct: MTLBuffer
    private let moeActs, routePartials, routedGateUpAct, routedDown: MTLBuffer
    private let idxQK, idxQ, idxScores, idxTokens, gatherK, gatherV: MTLBuffer
    private static let pairMicrobatchRows = 32

    /// (t, h, w) of each row of the running step, three `UInt32` per row.
    private let rowPositions: MTLBuffer
    /// (t, h, w) of the first token of each indexer block, written when that
    /// token runs. Append-only like the raw keys, so a block that a later
    /// step (or one after a snapshot restore) completes still finds it.
    private let blockPositions: MTLBuffer

    private var position = 0
    /// The MRoPE offset Δ of the KV lineage: a text token at KV index `k`
    /// rotates at `k + Δ`. 0 until an image has been prefilled.
    private(set) var ropeDelta = 0
    /// Attention rows that used the sparse selection (diagnostics, tests).
    public private(set) var sparseAttentionRows = 0
    /// Per layer, the positions the last row of the last step attended to
    /// when it used the sparse selection (empty for dense rows and GDN layers).
    /// Read from the selection buffer on demand (tests).
    var lastSelectedPositions: [[Int]] {
        let selected = idxTokens.contents().bindMemory(to: UInt32.self, capacity: cfg.numLayers * maxSelected)
        return lastSelectedCounts.enumerated().map { L, count in
            (0..<count).map { Int(selected[L * maxSelected + $0]) }
        }
    }
    private var lastSelectedCounts: [Int] = []
    private let maxSelected: Int
    /// Set while a step runs; a failed step leaves it set until `reset()`.
    private var inconsistent = false
    private let eps: Float

    /// The state `capturePromptSnapshot()` saved. Everything that carries
    /// over from one token to the next and is overwritten in place is copied:
    /// the gated-DeltaNet states and conv tails, the PLE conv state and the
    /// n-gram hasher, with the MRoPE offset. The attention KV, the indexer
    /// keys and the block positions are append-only
    /// past the snapshot (a block key is written only once its block is
    /// complete), so returning needs only the position.
    private struct SavedPrompt {
        let snapshot: PromptStateSnapshot
        let hasher: Qwen4NGramHasher
        let ropeDelta: Int
    }
    private var saved: SavedPrompt?
    /// Snapshot storage, parallel to `snapshotSources`; kept across snapshots
    /// and resets until `discardPromptSnapshot()`.
    private var savedStates: [MTLBuffer] = []

    private var d: Int { cfg.hiddenSize }
    private var streams: Int { q4cfg.hcCount }

    public init(model: Model, context: MetalContext, maxContext: Int,
                chunkTokens: Int = PrefillRuntimeConfig.maxChunkTokens) throws {
        guard model.config.family == .qwen4, let q4cfg = model.config.qwen4 else {
            throw ModelError.unsupportedFamily(family: model.config.family.rawValue,
                                               detail: "Qwen4ForwardRunner needs a qwen4 model")
        }
        let cfg = model.config
        self.model = model
        self.ctx = context
        self.cfg = cfg
        self.q4cfg = q4cfg
        self.eps = Float(q4cfg.rmsNormEps)
        self.maxContext = maxContext
        self.chunkCapacity = max(1, min(chunkTokens, PrefillRuntimeConfig.maxChunkTokens))
        guard cfg.topKExperts == MoE.maxStreamedExperts else {
            throw ModelError.indexCorrupt(detail: "the routed MoE kernels need top-\(MoE.maxStreamedExperts)")
        }
        guard q4cfg.indexerKVHeads == 1, q4cfg.indexerHeadDim <= Qwen4Kernels.maxIndexerDim,
              q4cfg.indexerNumHeads <= Qwen4Kernels.maxIndexerHeads,
              q4cfg.indexerBudget % q4cfg.indexerCompressRatio == 0 else {
            throw ModelError.indexCorrupt(detail: "unsupported QSA indexer shape")
        }
        guard q4cfg.gdnOutputGateActivation == "sigmoid" else {
            throw ModelError.indexCorrupt(detail: "unsupported GDN output gate \(q4cfg.gdnOutputGateActivation)")
        }
        guard let pleManifest = model.manifest.ple, pleManifest.layer == q4cfg.pleLayer else {
            throw ModelError.indexCorrupt(detail: "manifest.json has no ple section for layer \(q4cfg.pleLayer)")
        }

        let D = cfg.hiddenSize, S = q4cfg.hcCount, R = q4cfg.hcLowrank
        let la = cfg.linearAttention
        self.kernels = try Qwen4Kernels(context: context)
        self.int4 = try DequantInt4GEMV(context: context, additionalShapes: cfg.decodeInt4GEMVShapes)
        self.qmm = try PrefillInt4QMM(context: context)
        self.embedLookup = try EmbedLookupInt4(context: context)
        self.prefillEmbed = try PrefillEmbedLookupInt4(context: context)
        self.rms = try RMSNorm(context: context)
        self.rope = try RoPE(context: context)
        self.elementwise = try Elementwise(context: context)
        self.attention = try Attention(context: context)
        self.prefillQKVEpilogue = try PrefillQKVEpilogue(context: context, mrope: true)
        self.floatRows = try PrefillFloatRowsToHalf(context: context)
        self.prefillAttention = try PrefillAttention(context: context)
        self.gdn = try GDN(context: context, config: la, specializedHiddenSize: D)
        self.gdnState = try GDNStateManager(device: context.device, config: cfg)
        self.kv = try KVCacheManager(device: context.device, config: cfg, maxContext: self.maxContext,
                                     fp16RingEnabled: false, slidingWindow: cfg.slidingWindow,
                                     maxPrefillChunkTokens: PrefillRuntimeConfig.maxChunkTokens)
        self.shared = try SharedExpertRuntime(context: context, weightBits: model.sharedExpertWeightBits,
                                              siluActivation: true)
        self.prefillShared = try PrefillSharedExpert(context: context, weightBits: model.sharedExpertWeightBits,
                                                     siluActivation: true)
        self.moe = try MoE(context: context, siluActivation: true,
                           specializedD: UInt32(D), specializedF: UInt32(cfg.moeIntermediateSize),
                           specializedNumExperts: UInt32(cfg.numExperts))
        self.prefillGroupedMoE = try PrefillGroupedRoutedMoE(context: context, siluActivation: true)
        self.prefillMoE = try PrefillMoE(context: context)

        // Weights, checked against what the kernels read.
        func view(_ name: String) throws -> TensorView { try model.resident(name: name) }
        func bf16(_ name: String, _ count: Int) throws -> TensorView {
            let v = try view(name)
            guard v.dtype == 1, v.scaleLength == 0, Int(v.length) == count * 2 else {
                throw ModelError.indexCorrupt(detail: "\(name): dtype \(v.dtype), \(v.length) bytes; expected BF16 x \(count)")
            }
            return v
        }
        func q4(_ name: String, out: Int, in inFeatures: Int) throws -> TensorView {
            let v = try view(name)
            let groupBytes = out * (inFeatures / Quantization.groupSize) * 2
            guard v.dtype == 0, inFeatures % Quantization.groupSize == 0,
                  Int(v.length) * 2 == out * inFeatures,
                  Int(v.scaleLength) == groupBytes, Int(v.biasLength) == groupBytes else {
                throw ModelError.indexCorrupt(detail: "\(name): \(v.length) bytes; expected 4-bit affine [\(out), \(inFeatures)]")
            }
            return v
        }
        func hyper(_ p: String, inject: Bool) throws -> HyperConnection {
            HyperConnection(norm: try bf16(p + ".hc_norm.weight", S * D),
                            down: try q4(p + ".input_mix_weight_down.weight", out: R + (inject ? S : 0), in: S * D),
                            up: try q4(p + ".input_mix_weight_up.weight", out: S * D, in: R),
                            inject: inject)
        }
        func sharedProj(_ v: TensorView, rows: Int, cols: Int) -> SharedExpertProjection {
            SharedExpertProjection(weights: v.buffer, scales: v.buffer, biases: v.buffer,
                                   weightsOffset: Int(v.offset), scalesOffset: Int(v.scaleOffset),
                                   biasesOffset: Int(v.biasOffset), rows: UInt32(rows), cols: UInt32(cols))
        }
        let F = cfg.intermediateSize
        let ihd = q4cfg.indexerHeadDim
        func indexer(_ p: String) throws -> Indexer {
            let a = p + ".self_attn.indexer"
            guard let raw = context.device.makeBuffer(length: max(maxContext, 1) * ihd * 2,
                                                      options: .storageModeShared),
                  let blocks = context.device.makeBuffer(
                    length: max(maxContext / q4cfg.indexerCompressRatio, 1) * ihd * 2,
                    options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            return Indexer(qk: try q4(a + ".index_qk_proj.weight", out: (q4cfg.indexerNumHeads + 1) * ihd, in: D),
                           qNorm: try bf16(a + ".q_layernorm.weight", ihd),
                           kNorm: try bf16(a + ".k_layernorm.weight", ihd),
                           rawKeys: raw, blockKeys: blocks)
        }
        var layers: [LayerWeights] = []
        for L in 0..<cfg.numLayers {
            let p = "language_model.model.layers.\(L)"
            let m = p + ".mlp"
            let gateW = try q4(m + ".shared_expert.gate_proj.weight", out: F, in: D)
            let upW = try q4(m + ".shared_expert.up_proj.weight", out: F, in: D)
            let downW = try q4(m + ".shared_expert.down_proj.weight", out: D, in: F)
            layers.append(LayerWeights(
                linear: cfg.layerIsLinear(L),
                indexer: cfg.layerIsLinear(L) ? nil : try indexer(p),
                attnHC: try hyper(p + ".attn_hyper_connection", inject: true),
                mlpHC: try hyper(p + ".mlp_hyper_connection", inject: true),
                router: try bf16(m + ".gate.weight", cfg.numExperts * D),
                shared: (sharedProj(gateW, rows: F, cols: D), sharedProj(upW, rows: F, cols: D),
                         sharedProj(downW, rows: D, cols: F)),
                sharedGate: try q4(m + ".shared_expert_gate.weight", out: 1, in: D)))
        }
        self.layers = layers
        self.mixer = try hyper("language_model.model.hyper_connection_mixer", inject: false)
        _ = try q4("language_model.model.embed_tokens.weight", out: cfg.vocabSize, in: D)
        _ = try q4("language_model.lm_head.weight", out: cfg.vocabSize, in: D)

        // PLE tables are read from ple.bin per token.
        let pp = "language_model.model.layers.\(q4cfg.pleLayer).ple"
        let tables = pleManifest.tables
        guard tables.count == q4cfg.ngramTableCount, let first = tables.first,
              tables.allSatisfy({ $0.columns == first.columns && $0.bits == 4 && $0.groupSize == first.groupSize }),
              first.columns * tables.count == q4cfg.pleEmbedDim else {
            throw ModelError.indexCorrupt(detail: "ple tables do not match the qwen4 config")
        }
        let tableDim = first.columns
        self.ple = PLEWeights(
            keyProj: try q4(pp + ".key_proj.weight", out: S * D, in: q4cfg.pleEmbedDim),
            valueProj: try q4(pp + ".value_proj.weight", out: D, in: q4cfg.pleEmbedDim),
            normKey: try bf16(pp + ".norm_key.weight", S * D),
            normQuery: try bf16(pp + ".norm_query.weight", S * D),
            normConv: try bf16(pp + ".norm_conv.weight", S * D),
            conv: try bf16(pp + ".conv1d.weight", S * D * q4cfg.pleConvKernelSize),
            tables: tables,
            file: try model.openPLEFile(),
            recordBytes: Qwen4Kernels.pleRecordBytes(channels: tableDim, groupSize: first.groupSize),
            tableDim: tableDim)
        self.hasher = Qwen4NGramHasher(multipliers: q4cfg.ngramMultipliers, tableSizes: q4cfg.ngramTableSizes,
                                       eos: Int32(q4cfg.ngramEosTokenID))

        // Scratch.
        let device = context.device
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            return b
        }
        let C = chunkCapacity, K = cfg.topKExperts, Fm = cfg.moeIntermediateSize
        let hc = S * D
        let qDim = cfg.numHeads * cfg.fullHeadDim, kvDim = cfg.numFullKVHeads * cfg.fullHeadDim
        tokenIDs = try buffer(C * 4)
        rowPositions = try buffer(C * 3 * 4)
        blockPositions = try buffer((maxContext / q4cfg.indexerCompressRatio + 1) * 3 * 4)
        embHalf = try buffer(C * D * 2); h = try buffer(C * hc * 4); hn = try buffer(C * hc * 2)
        down = try buffer(C * (R + S) * 2); act = try buffer(C * R * 2); inj = try buffer(C * S * 4)
        up = try buffer(C * hc * 2); x = try buffer(C * D * 2)
        pleStaged = try buffer(C * tables.count * ple.recordBytes)
        pleE = try buffer(C * q4cfg.pleEmbedDim * 2); pleKey = try buffer(C * hc * 2)
        pleKn = try buffer(C * hc * 2); pleV = try buffer(C * D * 2); pleQn = try buffer(C * hc * 2)
        pleG = try buffer(C * hc * 4); pleGn = try buffer(C * hc * 2)
        pleConvState = try buffer((q4cfg.pleConvKernelSize - 1) * q4cfg.pleConvDilation * hc * 4)
        qPacked = try buffer(C * 2 * qDim * 2); q = try buffer(C * qDim * 2); gate = try buffer(C * qDim * 2)
        kStage = try buffer(C * kvDim * 2); vStage = try buffer(C * kvDim * 2)
        attnOut = try buffer(C * qDim * 2); blockOut = try buffer(C * D * 2)
        gdnQKV = try buffer(C * la.qkvDim * 2); gdnConv = try buffer(C * la.qkvDim * 2)
        gdnZ = try buffer(C * la.valueDim * 2); gdnA = try buffer(C * la.numVHeads * 2)
        gdnB = try buffer(C * la.numVHeads * 2)
        gdnY = try buffer(C * la.valueDim * 2); gdnOut = try buffer(C * la.valueDim * 2)
        routerLogits = try buffer(C * cfg.numExperts * 4)
        routerIndices = try buffer(C * K * 4); routerWeights = try buffer(C * K * 2)
        sharedOut = try buffer(C * D * 2); routedOut = try buffer(C * D * 2); sharedGateOut = try buffer(C * 2)
        sharedScratchGate = try buffer(F * 2); sharedScratchUp = try buffer(F * 2)
        sharedScratchAct = try buffer(F * 2)
        moeActs = try buffer(K * Fm * 2)
        routePartials = try buffer(C * K * D * 2)
        routedGateUpAct = try buffer(3 * Self.pairMicrobatchRows * Fm * 2)
        routedDown = try buffer(Self.pairMicrobatchRows * D * 2)
        let ratio = q4cfg.indexerCompressRatio, blockTopK = q4cfg.indexerBudget / ratio
        let maxSelected = blockTopK * ratio + ratio - 1
        self.maxSelected = maxSelected
        idxQK = try buffer(C * (q4cfg.indexerNumHeads + 1) * ihd * 2)
        idxQ = try buffer(C * q4cfg.indexerNumHeads * ihd * 4)
        idxScores = try buffer(max(maxContext / ratio, 1) * 4)
        // One selection list per layer, so the last row's lists survive the step.
        idxTokens = try buffer(cfg.numLayers * maxSelected * 4)
        gatherK = try buffer(maxSelected * kvDim * 2); gatherV = try buffer(maxSelected * kvDim * 2)

        reset()
    }

    deinit { try? ple.file.close() }

    // MARK: - LogitProducer

    public func reset() {
        position = 0
        ropeDelta = 0
        saved = nil
        sparseAttentionRows = 0
        hasher.reset()
        kv.reset()
        gdnState.reset()
        memset(pleConvState.contents(), 0, pleConvState.length)
        inconsistent = false
    }

    public func prepareForContinuation(expectedPosition: Int) throws {
        guard !inconsistent else {
            throw PrefillError.prefillCursorMismatch("a failed step left the runner inconsistent; reset first")
        }
        guard expectedPosition == position else {
            throw PrefillError.prefillCursorMismatch(
                "continuation expects \(expectedPosition) but the runner is at \(position)")
        }
    }

    public func produce(token: Int32, position: Int, into logits: MTLBuffer) async throws {
        try await run(tokens: [token], startPosition: position, logits: logits)
    }

    /// Prefill in chunks of up to `config.chunkTokens` rows (capped by
    /// `chunkCapacity`); only the last chunk computes logits (of its last row).
    func prefillChunked(tokens: ArraySlice<Int32>,
                        startPosition: Int,
                        outputMode: PrefillOutputMode,
                        config: PrefillRuntimeConfig,
                        into logits: MTLBuffer,
                        onProgress: (Int) -> Void) async throws -> PrefillResult {
        try prepareForContinuation(expectedPosition: startPosition)
        let all = Array(tokens)
        guard startPosition + all.count <= maxContext else {
            throw PrefillError.chunkedUnsupported(
                "prefill to position \(startPosition + all.count) exceeds maxContext \(maxContext)")
        }
        let limit = max(1, min(config.chunkTokens, chunkCapacity))
        var done = 0
        while done < all.count {
            try Task.checkCancellation()
            let chunk = Array(all[done..<min(done + limit, all.count)])
            let last = done + chunk.count == all.count
            try await run(tokens: chunk, startPosition: startPosition + done, logits: last ? logits : nil)
            done += chunk.count
            await ModelTurn.current?.didPrefillChunk()
            onProgress(done)
        }
        return PrefillResult(newPosition: position, seed: .logitsWritten)
    }

    /// Diagnostics: runs `tokens` through the prefill path in chunks of up
    /// to `chunkTokens` rows and hands `onChunk` the FP16 logits after every
    /// token of each chunk (one row of `vocabSize` values per token, as a
    /// decode step would write them). The bytes are valid only during the call.
    public func scoreChunked(tokens: [Int32], startPosition: Int, chunkTokens limit: Int,
                             onChunk: (UnsafeRawBufferPointer) throws -> Void) async throws {
        precondition(limit >= 1 && limit <= chunkCapacity)
        let rowBytes = cfg.vocabSize * 2
        guard let chunkLogits = ctx.device.makeBuffer(length: limit * rowBytes, options: .storageModeShared)
        else { throw PrefillError.prefillCursorMismatch("could not allocate the scoring buffer") }
        var done = 0
        while done < tokens.count {
            try Task.checkCancellation()
            let chunk = Array(tokens[done..<min(done + limit, tokens.count)])
            try await run(tokens: chunk, startPosition: startPosition + done, logits: chunkLogits, everyRow: true)
            try onChunk(UnsafeRawBufferPointer(start: chunkLogits.contents(), count: chunk.count * rowBytes))
            done += chunk.count
        }
    }

    /// The image rows of one step: a (t, h, w) position for every row of the
    /// step, the features that replace embeddings, and Δ after the step.
    private struct ImageRows {
        let positions: ArraySlice<Int>
        let features: [PrefillFeatureRows]
        let deltaAfter: Int
    }

    private func run(tokens: [Int32], startPosition: Int, logits: MTLBuffer?,
                     everyRow: Bool = false, images: ImageRows? = nil) async throws {
        try prepareForContinuation(expectedPosition: startPosition)
        precondition(!tokens.isEmpty && tokens.count <= chunkCapacity)
        guard startPosition + tokens.count <= maxContext else {
            throw PrefillError.prefillCursorMismatch(
                "position \(startPosition + tokens.count - 1) exceeds maxContext \(maxContext)")
        }
        if let bad = tokens.first(where: { $0 < 0 || Int($0) >= cfg.vocabSize }) {
            throw PrefillError.prefillCursorMismatch("token \(bad) is outside the vocabulary")
        }
        inconsistent = true
        writePositions(rows: tokens.count, images: images)
        try await step(tokens: tokens, logits: logits, everyRow: everyRow, images: images)
        position += tokens.count
        if let images { ropeDelta = images.deltaAfter }
        inconsistent = false
    }

    /// Fills `rowPositions` for the step at `position` and `blockPositions`
    /// for the indexer blocks that start in it. No step is on the GPU here:
    /// every step waits for its command buffers.
    private func writePositions(rows t: Int, images: ImageRows?) {
        let row = rowPositions.contents().bindMemory(to: UInt32.self, capacity: 3 * t)
        if let images {
            precondition(images.positions.count == 3 * t)
            for (i, p) in images.positions.enumerated() { row[i] = UInt32(p) }
        } else {
            for i in 0..<(3 * t) { row[i] = UInt32(position + ropeDelta + i / 3) }
        }
        let ratio = q4cfg.indexerCompressRatio
        let block = blockPositions.contents().assumingMemoryBound(to: UInt32.self)
        for r in 0..<t where (position + r) % ratio == 0 {
            let b = (position + r) / ratio
            for axis in 0..<3 { block[3 * b + axis] = row[3 * r + axis] }
        }
    }

    // MARK: - Step

    /// Experts routed at each layer for the last row of the last step
    /// (diagnostics, tests).
    private(set) var lastRoutedExperts: [[Int]] = []

    /// Tests only: a step fails after this layer's attention and router have
    /// run, leaving the recurrent state, PLE conv, hasher and KV rows of the
    /// step half written, as a failed expert read would.
    var failingLayerForTesting: Int?

    /// Writes the FP16 logits of the last row when `logits` is given, or with
    /// `everyRow` those of every row, row after row.
    private func step(tokens: [Int32], logits: MTLBuffer?, everyRow: Bool, images: ImageRows?) async throws {
        let D = d, S = streams, t = tokens.count, K = cfg.topKExperts
        try stagePLERows(tokens: tokens)
        var routed: [[Int]] = []
        lastSelectedCounts = Array(repeating: 0, count: cfg.numLayers)

        var cb = try commandBuffer()
        let emb = try model.resident(name: "language_model.model.embed_tokens.weight")
        if t == 1 {
            _ = embedLookup.encode(commandBuffer: cb, table: emb.buffer, tableOffset: Int(emb.offset),
                                   scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                   biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                   out: embHalf, tokenId: UInt32(bitPattern: tokens[0]), d: UInt32(D), outScale: 1)
        } else {
            let ids = tokenIDs.contents().bindMemory(to: UInt32.self, capacity: t)
            for (i, token) in tokens.enumerated() { ids[i] = UInt32(bitPattern: token) }
            prefillEmbed.encode(commandBuffer: cb, table: emb.buffer, tableOffset: Int(emb.offset),
                                scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                                biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                                tokens: tokenIDs, out: embHalf, t: UInt32(t), d: UInt32(D), outScale: 1)
        }
        for rows in images?.features ?? [] {
            try floatRows.encode(commandBuffer: cb, source: rows.buffer, sourceOffset: rows.byteOffset,
                                 target: embHalf, targetOffset: rows.chunkRow * D * MemoryLayout<Float16>.stride,
                                 count: rows.rowCount * D)
        }
        try encode(cb) { enc in
            kernels.encodeHCExpand(encoder: enc, embeddings: embHalf, h: h, d: D, streams: S, rows: t)
        }

        for L in 0..<cfg.numLayers {
            let w = layers[L]
            if L == q4cfg.pleLayer { try encodePLE(cb, rows: t) }

            try encodeHyperConnection(cb, w.attnHC, rows: t)
            if w.linear {
                try encodeLinearAttention(cb, layer: L, rows: t)
            } else {
                try encodeAttention(cb, layer: L, rows: t, gridPositions: images != nil)
            }
            try encode(cb) { enc in
                kernels.encodeHCInject(encoder: enc, h: h, inject: inj, y: blockOut, d: D, streams: S, rows: t)
            }

            // MLP hyper-connection and router; the routed experts need the
            // indices on the CPU.
            try encodeHyperConnection(cb, w.mlpHC, rows: t)
            try encode(cb) { enc in
                kernels.encodeRouterLogits(encoder: enc, weight: w.router.buffer, weightOffset: Int(w.router.offset),
                                           x: x, logits: routerLogits, experts: cfg.numExperts, d: D, rows: t)
                enc.memoryBarrier(scope: .buffers)
                kernels.encodeRouterTopK(encoder: enc, logits: routerLogits, indices: routerIndices,
                                         weights: routerWeights, experts: cfg.numExperts, k: K, rows: t)
            }
            try submitAndWait(cb)
            if L == failingLayerForTesting {
                throw PrefillError.prefillCursorMismatch("injected failure at layer \(L)")
            }

            let idx = routerIndices.contents().bindMemory(to: UInt32.self, capacity: t * K)
            let choices = (0..<(t * K)).map { min(Int(idx[$0]), cfg.numExperts - 1) }
            routed.append(Array(choices[((t - 1) * K)...]))
            if t == 1 {
                cb = try await encodeDecodeMoE(layer: L, weights: w, experts: choices)
            } else {
                try await runPrefillMoE(layer: L, weights: w, rows: t, choices: choices)
                cb = try commandBuffer()
            }
            try encode(cb) { enc in
                kernels.encodeHCInject(encoder: enc, h: h, inject: inj, y: routedOut, d: D, streams: S, rows: t)
            }
        }

        // Final mixer of the last row (or each row) straight into the LM head.
        if let logits {
            let lm = try model.resident(name: "language_model.lm_head.weight")
            for (slot, row) in (everyRow ? 0..<t : (t - 1)..<t).enumerated() {
                try encodeHyperConnection(cb, mixer, rows: 1, hRow: row)
                try project(cb, lm, x: x, y: logits, yOffset: slot * cfg.vocabSize * 2,
                            rows: 1, outFeatures: cfg.vocabSize, inFeatures: D)
            }
        }
        try submitAndWait(cb)
        kv.advance(by: t)
        lastRoutedExperts = routed
    }

    /// One decode row: gated shared expert plus the routed persistent
    /// kernels into `routedOut`. Returns the open command buffer.
    private func encodeDecodeMoE(layer L: Int, weights w: LayerWeights,
                                 experts: [Int]) async throws -> MTLCommandBuffer {
        let D = d, topK = UInt32(cfg.topKExperts)
        let tIO = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let blobs = try await model.fetchRoutedExperts(layer: L, experts: experts)
        counters.ioNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIO

        let cb = try commandBuffer()
        try shared.encode(commandBuffer: cb, x: x, gate: w.shared.gate, up: w.shared.up, down: w.shared.down,
                          y: sharedOut, scratchGate: sharedScratchGate, scratchUp: sharedScratchUp,
                          scratchAct: sharedScratchAct)
        try project(cb, w.sharedGate, x: x, y: sharedGateOut, rows: 1, outFeatures: 1, inFeatures: D)
        elementwise.encodeSigmoidScalarMul(commandBuffer: cb, y: sharedOut, gate: sharedGateOut, count: D)
        let buffers = blobs.map(\.buffer)
        let offsets = model.routedExpertOffsets(layer: L)
        let argBuffer = moe.makeReusedRoutedArgumentBuffer(routedBlobs: buffers, topK: topK)
        moe.encodeRoutedPersistentPhase1U16Load(commandBuffer: cb, routedArgBuffer: argBuffer,
                                                routedBlobs: buffers, routedOffsets: offsets, x: x,
                                                acts: moeActs, d: UInt32(D),
                                                f: UInt32(cfg.moeIntermediateSize), topK: topK)
        // Phase 2 adds the routed experts onto the gated shared expert.
        moe.encodeRoutedPersistentPhase2Reduce(commandBuffer: cb, routedArgBuffer: argBuffer,
                                               routedBlobs: buffers, routedOffsets: offsets, acts: moeActs,
                                               routingWeights: routerWeights, residual: sharedOut,
                                               y: routedOut, d: UInt32(D),
                                               f: UInt32(cfg.moeIntermediateSize), topK: topK)
        return cb
    }

    /// A prefill chunk: gated shared expert per row, the routed experts in
    /// expert tiles (fetched and run one tile after the other), then
    /// `routedOut = Σ w · experts + shared`.
    private func runPrefillMoE(layer L: Int, weights w: LayerWeights, rows t: Int, choices: [Int]) async throws {
        let D = d, K = cfg.topKExperts, half = MemoryLayout<Float16>.stride

        var cb = try commandBuffer()
        try prefillShared.encodeBlock(commandBuffer: cb, x: x, y: sharedOut,
                                      gate: w.shared.gate, up: w.shared.up, down: w.shared.down,
                                      scratchGate: sharedScratchGate, scratchUp: sharedScratchUp,
                                      scratchAct: sharedScratchAct, queryCount: t, d: D,
                                      intermediate: cfg.intermediateSize, xStrideElements: D, yStrideElements: D)
        for row in 0..<t {
            try project(cb, w.sharedGate, x: x, xOffset: row * D * half, y: sharedGateOut, yOffset: row * half,
                        rows: 1, outFeatures: 1, inFeatures: D)
        }
        for row in 0..<t {
            elementwise.encodeSigmoidScalarMul(commandBuffer: cb, y: sharedOut, yOffset: row * D * half,
                                               gate: sharedGateOut, gateOffset: row * half, count: D)
        }
        try submitAndWait(cb)

        let weightPtr = routerWeights.contents().bindMemory(to: Float16.self, capacity: t * K)
        let pairs = PrefillRouter.makeTokenExpertPairs(indices: choices.map(UInt32.init),
                                                       weights: (0..<(t * K)).map { weightPtr[$0] },
                                                       queryCount: t, topK: K)
        let tileExperts = min(16, model.routedExpertCacheSlotCount(layer: L) ?? 16)
        let routes = try PrefillMoEGrouping.groupTokenExpertPairs(
            pairs, queryCount: t, topK: K, numExperts: cfg.numExperts, tileExpertCount: tileExperts,
            expertSortKeys: model.routedExpertPhysicalOffsets(layer: L))
        let metadata = try prefillGroupedMoE.makeStreamedMetadataBuffers(device: ctx.device, routes: routes)
        let offsets = model.routedExpertOffsets(layer: L)
        for (tileIndex, tile) in routes.tiles.enumerated() {
            let tIO = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let fetch = try await PrefillStreamedTileBinding.fetchBindingForTile(
                model: model, layer: L, tileIndex: tileIndex, routes: routes)
            counters.ioNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIO
            try fetch.binding.validateCoversPairs(routes.sortedPairs, pairStart: Int(tile.pairStart),
                                                  pairCount: Int(tile.pairCount))
            let argumentBuffer = try prefillGroupedMoE.makeStreamedArgumentBuffer(device: ctx.device,
                                                                                  binding: fetch.binding)
            let params = PrefillGroupedRoutedMoEStreamedParams(
                pairStart: tile.pairStart, pairCount: tile.pairCount, d: UInt32(D),
                routedIntermediate: UInt32(cfg.moeIntermediateSize), topK: UInt32(K),
                hiddenStrideElements: UInt32(D), binding: fetch.binding, offsets: offsets)
            let tileCB = try commandBuffer()
            _ = prefillGroupedMoE.encodeStreamedBatched(
                commandBuffer: tileCB, hidden: x, sortedPairs: metadata.sortedPairs,
                routePartials: routePartials, gateUpActScratch: routedGateUpAct, downScratch: routedDown,
                argumentBuffer: argumentBuffer, binding: fetch.binding, params: params,
                pairMicrobatchRows: Self.pairMicrobatchRows)
            try withExtendedLifetime((fetch, argumentBuffer)) { try submitAndWait(tileCB) }
        }
        cb = try commandBuffer()
        prefillMoE.encodeReduceTokenMajor(commandBuffer: cb, routePartials: routePartials,
                                          routeWeights: routerWeights, h2: routedOut,
                                          queryCount: UInt32(t), topK: UInt32(K), d: UInt32(D))
        elementwise.encodeResidualAdd(commandBuffer: cb, hidden: routedOut, delta: sharedOut, count: t * D)
        try withExtendedLifetime(metadata) { try submitAndWait(cb) }
    }

    /// `x` (FP16, block input) and, for an inject connection, `inj` (FP32)
    /// for `rows` rows of `h` starting at row `hRow`.
    private func encodeHyperConnection(_ cb: MTLCommandBuffer, _ c: HyperConnection,
                                       rows: Int, hRow: Int = 0) throws {
        let D = d, S = streams, R = q4cfg.hcLowrank
        try encode(cb) { enc in
            kernels.encodeGroupRMSNorm(encoder: enc, x: h, xOffset: hRow * S * D * 4, floatInput: true,
                                       weight: c.norm.buffer, weightOffset: Int(c.norm.offset), out: hn,
                                       d: D, groups: S, rows: rows, eps: eps)
        }
        try project(cb, c.down, x: hn, y: down, rows: rows, outFeatures: R + (c.inject ? S : 0), inFeatures: S * D)
        try encode(cb) { enc in
            kernels.encodeHCActivate(encoder: enc, down: down, a: act, inject: c.inject ? inj : nil,
                                     rank: R, streams: S, injectCount: c.inject ? S : 0, rows: rows)
        }
        try project(cb, c.up, x: act, y: up, rows: rows, outFeatures: S * D, inFeatures: R)
        try encode(cb) { enc in
            kernels.encodeHCMix(encoder: enc, up: up, hn: hn, out: x, d: D, streams: S, rows: rows)
        }
    }

    /// `H += G + silu(conv(norm(G)))` from the staged n-gram rows.
    private func encodePLE(_ cb: MTLCommandBuffer, rows t: Int) throws {
        let D = d, S = streams, hc = S * D
        try encode(cb) { enc in
            kernels.encodePLEDequant(encoder: enc, staged: pleStaged, out: pleE, channels: ple.tableDim,
                                     groupSize: ple.tables[0].groupSize, tables: ple.tables.count, rows: t)
            kernels.encodeGroupRMSNorm(encoder: enc, x: h, floatInput: true, weight: ple.normQuery.buffer,
                                       weightOffset: Int(ple.normQuery.offset), out: pleQn, d: D, groups: S,
                                       rows: t, eps: eps)
        }
        try project(cb, ple.keyProj, x: pleE, y: pleKey, rows: t, outFeatures: hc, inFeatures: q4cfg.pleEmbedDim)
        try project(cb, ple.valueProj, x: pleE, y: pleV, rows: t, outFeatures: D, inFeatures: q4cfg.pleEmbedDim)
        try encode(cb) { enc in
            kernels.encodeGroupRMSNorm(encoder: enc, x: pleKey, floatInput: false, weight: ple.normKey.buffer,
                                       weightOffset: Int(ple.normKey.offset), out: pleKn, d: D, groups: S,
                                       rows: t, eps: eps)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodePLEGate(encoder: enc, kn: pleKn, qn: pleQn, v: pleV, g: pleG, d: D, streams: S, rows: t)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeGroupRMSNorm(encoder: enc, x: pleG, floatInput: true, weight: ple.normConv.buffer,
                                       weightOffset: Int(ple.normConv.offset), out: pleGn, d: D, groups: S,
                                       rows: t, eps: eps)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodePLEConv(encoder: enc, gn: pleGn, g: pleG, weight: ple.conv.buffer,
                                  weightOffset: Int(ple.conv.offset), state: pleConvState, h: h, channels: hc,
                                  kernel: q4cfg.pleConvKernelSize, dilation: q4cfg.pleConvDilation, rows: t)
        }
    }

    /// Hashes `tokens` and reads each row of every table into `pleStaged`
    /// (record `row * tables + table`: weights, then scales, then biases).
    private func stagePLERows(tokens: [Int32]) throws {
        let ids = hasher.rows(for: tokens)
        let tables = ple.tables.count
        let base = pleStaged.contents()
        let t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let fd = ple.file.fileDescriptor
        for r in 0..<tokens.count {
            for (k, table) in ple.tables.enumerated() {
                let row = UInt64(ids[r * tables + k])
                guard row < UInt64(table.rows) else {
                    throw ModelError.indexCorrupt(detail: "n-gram row \(row) outside table \(k)")
                }
                var cursor = base.advanced(by: (r * tables + k) * ple.recordBytes)
                for (offset, size) in [(table.weightsOffset, table.weightsRowBytes),
                                       (table.scalesOffset, table.scalesRowBytes),
                                       (table.biasesOffset, table.scalesRowBytes)] {
                    try Self.readFull(fd, into: cursor, count: Int(size), offset: off_t(offset + row * size))
                    cursor = cursor.advanced(by: Int(size))
                }
            }
        }
        counters.ioNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0
    }

    /// Reads `count` bytes at `offset`: continues partial reads, retries
    /// interrupted ones, and tells an I/O error from the end of the file.
    static func readFull(_ fd: Int32, into destination: UnsafeMutableRawPointer, count: Int,
                         offset: off_t) throws {
        var filled = 0
        while filled < count {
            let n = pread(fd, destination.advanced(by: filled), count - filled, offset + off_t(filled))
            if n < 0 {
                let error = errno
                if error == EINTR { continue }
                throw ModelError.posixFailed(call: "pread(ple.bin)", errno: error)
            }
            guard n > 0 else {
                throw ModelError.indexCorrupt(detail: "ple.bin ends at byte \(offset + off_t(filled)), inside a table")
            }
            filled += n
        }
    }

    /// Gated DeltaNet with the sigmoid output gate: `x` to `blockOut`.
    private func encodeLinearAttention(_ cb: MTLCommandBuffer, layer L: Int, rows t: Int) throws {
        let la = cfg.linearAttention
        let convW = try model.linearConv1d(layer: L)
        let aLog = try model.linearALog(layer: L)
        let dtBias = try model.linearDtBias(layer: L)
        let normW = try model.linearNorm(layer: L)
        let tail = gdnState.convTailBuffer(layer: L)
        if t == 1 {
            gdn.encodeInputProjections(commandBuffer: cb, x: x,
                                       qkv: try model.linearInProjQKV(layer: L), qkvOut: gdnQKV,
                                       z: try model.linearInProjZ(layer: L), zOut: gdnZ,
                                       a: try model.linearInProjA(layer: L), aOut: gdnA,
                                       b: try model.linearInProjB(layer: L), bOut: gdnB,
                                       hiddenSize: d)
            gdn.encodeConvDecode(commandBuffer: cb, tail: tail, qkv: gdnQKV,
                                 convWeight: convW.buffer, convWeightOffset: Int(convW.offset), out: gdnConv)
            gdn.encodeQKNorm(commandBuffer: cb, convOut: gdnConv)
            gdn.encodeDeltaStepDecode(commandBuffer: cb, convOut: gdnConv, aProj: gdnA, bProj: gdnB,
                                      aLog: aLog.buffer, aLogOffset: Int(aLog.offset),
                                      dtBias: dtBias.buffer, dtBiasOffset: Int(dtBias.offset),
                                      state: gdnState.stateBuffer(layer: L), y: gdnY)
        } else {
            try project(cb, try model.linearInProjQKV(layer: L), x: x, y: gdnQKV, rows: t,
                        outFeatures: la.qkvDim, inFeatures: d)
            try project(cb, try model.linearInProjZ(layer: L), x: x, y: gdnZ, rows: t,
                        outFeatures: la.valueDim, inFeatures: d)
            try project(cb, try model.linearInProjA(layer: L), x: x, y: gdnA, rows: t,
                        outFeatures: la.numVHeads, inFeatures: d)
            try project(cb, try model.linearInProjB(layer: L), x: x, y: gdnB, rows: t,
                        outFeatures: la.numVHeads, inFeatures: d)
            gdn.encodeConvPrefill(commandBuffer: cb, tail: tail, qkvRows: gdnQKV, convWeight: convW.buffer,
                                  convWeightOffset: Int(convW.offset), out: gdnConv, rows: t)
            gdn.encodeConvTailUpdate(commandBuffer: cb, tail: tail, qkvRows: gdnQKV, rows: t)
            gdn.encodeQKNorm(commandBuffer: cb, convOut: gdnConv, rows: t)
            gdn.encodeDeltaStepPrefill(commandBuffer: cb, convOut: gdnConv, aProj: gdnA, bProj: gdnB,
                                       aLog: aLog.buffer, aLogOffset: Int(aLog.offset),
                                       dtBias: dtBias.buffer, dtBiasOffset: Int(dtBias.offset),
                                       state: gdnState.stateBuffer(layer: L), y: gdnY, rows: t)
        }
        gdn.encodeGatedNorm(commandBuffer: cb, y: gdnY, z: gdnZ, weight: normW.buffer,
                            weightOffset: Int(normW.offset), out: gdnOut, rows: t, sigmoidGate: true)
        try project(cb, try model.linearOutProj(layer: L), x: gdnOut, y: blockOut, rows: t,
                    outFeatures: d, inFeatures: la.valueDim)
    }

    /// Whether the row at `position` sees more complete blocks than the
    /// indexer budget keeps, so it attends over its selection.
    private func usesSparseAttention(at position: Int) -> Bool {
        let ratio = q4cfg.indexerCompressRatio
        return (position + 1) / ratio > q4cfg.indexerBudget / ratio
    }

    /// Gated full attention: `x` to `blockOut`. Dense over every cached
    /// position unless all rows use the indexer's selection.
    /// `gridPositions`: rows rotate at `rowPositions`, else at KV index + Δ.
    private func encodeAttention(_ cb: MTLCommandBuffer, layer L: Int, rows t: Int,
                                 gridPositions: Bool) throws {
        let headDim = cfg.fullHeadDim, heads = cfg.numHeads, kvHeads = cfg.numFullKVHeads
        let qDim = heads * headDim, kvDim = kvHeads * headDim
        let qNorm = try model.qNorm(layer: L), kNorm = try model.kNorm(layer: L)
        let rotaryDim = UInt32(Double(headDim) * cfg.partialRotaryFactor)
        let theta = Float(cfg.fullRopeTheta)
        // Rows are in order, so the first sparse row makes all later ones sparse.
        let needsDense = !usesSparseAttention(at: position)
        try project(cb, try model.qProj(layer: L), x: x, y: qPacked, rows: t, outFeatures: 2 * qDim, inFeatures: d)
        elementwise.encodeSplitQGate(commandBuffer: cb, packed: qPacked, q: q, gate: gate,
                                     heads: heads, dim: headDim, rows: t)
        let ropeStart = UInt32(position + ropeDelta)
        if t == 1, !gridPositions {
            let kSlot = kv.kSlot(layer: L, position: position)
            let vSlot = kv.vSlot(layer: L, position: position)
            try project(cb, try model.kProj(layer: L), x: x, y: kSlot.buffer, yOffset: kSlot.offset,
                        rows: 1, outFeatures: kvDim, inFeatures: d)
            try project(cb, try model.vProj(layer: L), x: x, y: vSlot.buffer, yOffset: vSlot.offset,
                        rows: 1, outFeatures: kvDim, inFeatures: d)
            rms.encodeBF16WPerHead(commandBuffer: cb, x: q, weight: qNorm.buffer, weightOffset: Int(qNorm.offset),
                                   out: q, headDim: UInt32(headDim), numHeads: heads, eps: eps)
            rms.encodeBF16WPerHead(commandBuffer: cb, x: kSlot.buffer, xOffset: kSlot.offset,
                                   weight: kNorm.buffer, weightOffset: Int(kNorm.offset),
                                   out: kSlot.buffer, outOffset: kSlot.offset,
                                   headDim: UInt32(headDim), numHeads: kvHeads, eps: eps)
            rope.encodeNeoxSubdim(commandBuffer: cb, data: q, position: ropeStart, headDim: UInt32(headDim),
                                  numHeads: UInt32(heads), rotaryDim: rotaryDim, theta: theta)
            rope.encodeNeoxSubdim(commandBuffer: cb, data: kSlot.buffer, dataOffset: kSlot.offset,
                                  position: ropeStart, headDim: UInt32(headDim), numHeads: UInt32(kvHeads),
                                  rotaryDim: rotaryDim, theta: theta)
            if needsDense {
                attention.encodeFull(commandBuffer: cb, q: q, k: kSlot.buffer, kOffset: 0,
                                     v: vSlot.buffer, vOffset: 0,
                                     out: attnOut, headDim: UInt32(headDim), numQHeads: UInt32(heads),
                                     numKVHeads: UInt32(kvHeads), seqLen: UInt32(position + 1),
                                     scale: Float(cfg.attentionScale))
            }
        } else {
            try project(cb, try model.kProj(layer: L), x: x, y: kStage, rows: t, outFeatures: kvDim, inFeatures: d)
            try project(cb, try model.vProj(layer: L), x: x, y: vStage, rows: t, outFeatures: kvDim, inFeatures: d)
            if gridPositions {
                try prefillQKVEpilogue.encodeMRoPENeoxSubdimNoVNorm(
                    commandBuffer: cb, q: q, k: kStage,
                    qWeight: qNorm.buffer, qWeightOffset: Int(qNorm.offset),
                    kWeight: kNorm.buffer, kWeightOffset: Int(kNorm.offset),
                    positions: rowPositions, queryCount: UInt32(t), headDim: UInt32(headDim),
                    numQHeads: UInt32(heads), numKVHeads: UInt32(kvHeads),
                    qTokenStrideElements: UInt32(qDim), kvTokenStrideElements: UInt32(kvDim),
                    theta: theta, rotaryDim: rotaryDim, eps: eps)
            } else {
                prefillQKVEpilogue.encodeNeoxSubdimNoVNorm(
                    commandBuffer: cb, q: q, k: kStage,
                    qWeight: qNorm.buffer, qWeightOffset: Int(qNorm.offset),
                    kWeight: kNorm.buffer, kWeightOffset: Int(kNorm.offset),
                    startPosition: ropeStart, queryCount: UInt32(t), headDim: UInt32(headDim),
                    numQHeads: UInt32(heads), numKVHeads: UInt32(kvHeads),
                    qTokenStrideElements: UInt32(qDim), kvTokenStrideElements: UInt32(kvDim),
                    theta: theta, rotaryDim: rotaryDim, eps: eps)
            }
            // The cache holds maxContext positions, so the chunk never wraps.
            let kDst = kv.kRange(layer: L, start: position, count: t)
            let vDst = kv.vRange(layer: L, start: position, count: t)
            guard let blit = cb.makeBlitCommandEncoder() else {
                throw PrefillError.prefillCursorMismatch("Metal returned no blit encoder")
            }
            blit.copy(from: kStage, sourceOffset: 0, to: kDst.buffer, destinationOffset: kDst.offset,
                      size: t * kvDim * 2)
            blit.copy(from: vStage, sourceOffset: 0, to: vDst.buffer, destinationOffset: vDst.offset,
                      size: t * kvDim * 2)
            blit.endEncoding()
            let valid = position + t
            let params = PrefillAttentionParams(
                startPosition: UInt32(position), queryCount: UInt32(t), headDim: UInt32(headDim),
                numQHeads: UInt32(heads), numKVHeads: UInt32(kvHeads), kvValidCount: UInt32(valid),
                slidingWindow: UInt32(valid), kvTokenStrideElements: UInt32(kvDim),
                qTokenStrideElements: UInt32(qDim), oTokenStrideElements: UInt32(qDim),
                scale: Float(cfg.attentionScale))
            if needsDense {
                prefillAttention.encodeCausal(commandBuffer: cb, q: q,
                                              k: kv.keyBuffer(layer: L, validTokenCount: valid),
                                              v: kv.valueBuffer(layer: L, validTokenCount: valid),
                                              out: attnOut, params: params)
            }
        }
        if let indexer = layers[L].indexer {
            try encodeSparseAttention(cb, layer: L, indexer: indexer, rows: t)
        }
        elementwise.encodeSigmoidGateMul(commandBuffer: cb, out: attnOut, gate: gate, count: t * qDim)
        try project(cb, try model.oProj(layer: L), x: attnOut, y: blockOut, rows: t, outFeatures: d, inFeatures: qDim)
    }

    /// QSA indexer for the `t` rows at `position...`: stores their raw keys,
    /// pools the blocks they complete, and recomputes `attnOut` for every row
    /// that sees more complete blocks than the budget keeps (the dense
    /// attention above is exact for the others). Needs the rows' K/V in the
    /// cache and their normed, rotated queries in `q`.
    private func encodeSparseAttention(_ cb: MTLCommandBuffer, layer L: Int, indexer: Indexer, rows t: Int) throws {
        let heads = q4cfg.indexerNumHeads, ihd = q4cfg.indexerHeadDim, ratio = q4cfg.indexerCompressRatio
        let blockTopK = q4cfg.indexerBudget / ratio
        // The indexer's RoPE spans the attention head's rotary part.
        let rotaryDim = Int(Double(cfg.fullHeadDim) * cfg.partialRotaryFactor)
        let theta = Float(cfg.fullRopeTheta)
        let headDim = cfg.fullHeadDim, qDim = cfg.numHeads * headDim
        let kvDim = cfg.numFullKVHeads * headDim
        try project(cb, indexer.qk, x: x, y: idxQK, rows: t, outFeatures: (heads + 1) * ihd, inFeatures: d)
        let firstBlock = position / ratio, lastBlock = (position + t) / ratio
        try encode(cb) { enc in
            kernels.encodeIndexerQuery(encoder: enc, qk: idxQK, qNorm: indexer.qNorm.buffer,
                                       qNormOffset: Int(indexer.qNorm.offset), q: idxQ, rawKeys: indexer.rawKeys,
                                       heads: heads, headDim: ihd, rotaryDim: rotaryDim, p0: position,
                                       rowPositions: rowPositions, theta: theta, eps: eps, rows: t)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeIndexerBlockKeys(encoder: enc, rawKeys: indexer.rawKeys, kNorm: indexer.kNorm.buffer,
                                           kNormOffset: Int(indexer.kNorm.offset), blockKeys: indexer.blockKeys,
                                           headDim: ihd, ratio: ratio, firstBlock: firstBlock,
                                           count: lastBlock - firstBlock, blockPositions: blockPositions,
                                           rotaryDim: rotaryDim,
                                           theta: theta, eps: eps)
        }
        let kCache = kv.keyBuffer(layer: L, validTokenCount: position + t)
        let vCache = kv.valueBuffer(layer: L, validTokenCount: position + t)
        for row in 0..<t {
            let visible = position + row + 1
            let blocks = visible / ratio
            guard usesSparseAttention(at: position + row) else {
                if row == t - 1 { lastSelectedCounts[L] = 0 }
                continue
            }
            let count = Qwen4Kernels.selectedTokenCount(visible: visible, ratio: ratio, topK: blockTopK)
            let tokensOffset = L * maxSelected * 4
            try encode(cb) { enc in
                kernels.encodeIndexerScores(encoder: enc, q: idxQ, qOffset: row * heads * ihd * 4,
                                            blockKeys: indexer.blockKeys, scores: idxScores,
                                            heads: heads, headDim: ihd, blocks: blocks)
                enc.memoryBarrier(scope: .buffers)
                kernels.encodeIndexerSelect(encoder: enc, scores: idxScores, tokens: idxTokens,
                                            tokensOffset: tokensOffset, visible: visible, ratio: ratio,
                                            topK: blockTopK)
                enc.memoryBarrier(scope: .buffers)
                kernels.encodeGatherKV(encoder: enc, kCache: kCache, vCache: vCache, tokens: idxTokens,
                                       tokensOffset: tokensOffset, kOut: gatherK, vOut: gatherV,
                                       width: kvDim, count: count)
            }
            attention.encodeFull(commandBuffer: cb, q: q, qOffset: row * qDim * 2, k: gatherK, v: gatherV,
                                 out: attnOut, outOffset: row * qDim * 2, headDim: UInt32(headDim),
                                 numQHeads: UInt32(cfg.numHeads), numKVHeads: UInt32(cfg.numFullKVHeads),
                                 seqLen: UInt32(count), scale: Float(cfg.attentionScale))
            sparseAttentionRows += 1
            if row == t - 1 { lastSelectedCounts[L] = count }
        }
    }

    // MARK: - Helpers

    /// Affine INT4 projection of `rows` FP16 rows: GEMV for one row, the
    /// prefill QMM for a chunk.
    private func project(_ cb: MTLCommandBuffer, _ t: TensorView, x: MTLBuffer, xOffset: Int = 0,
                         y: MTLBuffer, yOffset: Int = 0, rows: Int, outFeatures: Int, inFeatures: Int) throws {
        let encoded: Bool
        if rows == 1 {
            encoded = int4.encode(commandBuffer: cb, weights: t.buffer, weightsOffset: Int(t.offset),
                                  scales: t.buffer, scalesOffset: Int(t.scaleOffset),
                                  biases: t.buffer, biasesOffset: Int(t.biasOffset),
                                  x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                                  m: UInt32(outFeatures), n: UInt32(inFeatures))
        } else {
            encoded = qmm.encode(commandBuffer: cb, weights: t.buffer, weightsOffset: Int(t.offset),
                                 scales: t.buffer, scalesOffset: Int(t.scaleOffset),
                                 biases: t.buffer, biasesOffset: Int(t.biasOffset),
                                 x: x, xOffset: xOffset, y: y, yOffset: yOffset,
                                 t: rows, n: outFeatures, k: inFeatures)
        }
        guard encoded else { throw PrefillError.prefillCursorMismatch("Metal returned no compute encoder") }
    }

    private func encode(_ cb: MTLCommandBuffer, _ body: (MTLComputeCommandEncoder) -> Void) throws {
        guard let enc = cb.makeComputeCommandEncoder() else {
            throw PrefillError.prefillCursorMismatch("Metal returned no compute encoder")
        }
        body(enc)
        enc.endEncoding()
    }

    private func commandBuffer() throws -> MTLCommandBuffer {
        guard let cb = ctx.queue.makeCommandBuffer() else {
            throw PrefillError.prefillCursorMismatch("Metal returned no command buffer")
        }
        return cb
    }

    private func submitAndWait(_ cb: MTLCommandBuffer) throws {
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error {
            throw PrefillError.prefillCursorMismatch("GPU step failed: \(error.localizedDescription)")
        }
    }
}

extension Qwen4ForwardRunner: MultimodalPrefillRunner {
    /// Image prompts. Fails closed on features of another family.
    public func prefillMultimodal(input: MultimodalPrefillInput,
                                  startPosition: Int,
                                  outputMode: PrefillOutputMode,
                                  config: PrefillRuntimeConfig,
                                  into logits: MTLBuffer,
                                  onProgress: (Int) -> Void) async throws -> PrefillResult {
        let (tokens, images) = try Self.imageRows(of: input, hiddenSize: cfg.hiddenSize)
        return try await prefillImages(
            tokens: tokens, images: images,
            startPosition: startPosition, config: config, into: logits, onProgress: onProgress)
    }

    /// The tokens and images `prefillImages` takes for `input`. Qwen 3.6's
    /// features have the same width, so only their layout tells them apart.
    static func imageRows(of input: MultimodalPrefillInput,
                          hiddenSize: Int) throws -> (tokens: [Int32], images: [QwenPrefillImage]) {
        guard input.featureLayout == .qwen4,
              input.imageSpans.allSatisfy({ $0.features.hiddenSize == hiddenSize }) else {
            throw PrefillError.chunkedUnsupported("these image features are not Qwen4's")
        }
        // The effective ids: a replay writes 0 into the embedding ids of the
        // image rows, but the n-gram hash needs the pad tokens there.
        return (input.effectiveTokenIDs, input.imageSpans.map {
            QwenPrefillImage(range: $0.tokenRange, grid: $0.grid, features: $0.features.buffer)
        })
    }

    /// Chunked prefill of `tokens` with each image's FP32 merger rows in
    /// place of its pad-token embeddings. An image may cross chunk
    /// boundaries. Chunks without image rows take the text path at KV index
    /// + Δ. `images` ranges are relative to `tokens`.
    func prefillImages(tokens: [Int32],
                       images: [QwenPrefillImage],
                       startPosition: Int,
                       config: PrefillRuntimeConfig,
                       into logits: MTLBuffer,
                       onProgress: (Int) -> Void) async throws -> PrefillResult {
        try prepareForContinuation(expectedPosition: startPosition)
        guard startPosition + tokens.count <= maxContext else {
            throw PrefillError.chunkedUnsupported(
                "prefill to position \(startPosition + tokens.count) exceeds maxContext \(maxContext)")
        }
        // All of them before the first chunk: a chunk refused later would
        // leave the ones before it in the KV.
        if let bad = tokens.first(where: { $0 < 0 || Int($0) >= cfg.vocabSize }) {
            throw PrefillError.chunkedUnsupported("token \(bad) is outside the vocabulary")
        }
        let rowBytes = cfg.hiddenSize * MemoryLayout<Float>.stride
        var placed: [QwenMRoPE.Image] = []
        var previous = 0
        for image in images {
            guard let grid = image.grid, grid.rows > 0, grid.columns > 0,
                  !image.range.isEmpty, image.range.lowerBound >= previous,
                  image.range.upperBound <= tokens.count,
                  grid.tokenCount == image.range.count,
                  image.features.length / rowBytes >= image.range.count else {
                throw PrefillError.chunkedUnsupported(
                    "image rows do not fit the prompt, their grid or their buffer")
            }
            placed.append(QwenMRoPE.Image(range: image.range, grid: grid))
            previous = image.range.upperBound
        }
        let positions: QwenMRoPE.Positions
        do {
            positions = try QwenMRoPE.positions(tokenCount: tokens.count, startIndex: startPosition,
                                                delta: ropeDelta, images: placed)
        } catch {
            throw PrefillError.chunkedUnsupported("image positions are out of range")
        }

        let limit = max(1, min(config.chunkTokens, chunkCapacity))
        var done = 0
        do {
            while done < tokens.count {
                try Task.checkCancellation()
                let end = min(done + limit, tokens.count)
                let features = images.compactMap { image -> PrefillFeatureRows? in
                    let overlap = image.range.clamped(to: done..<end)
                    guard !overlap.isEmpty else { return nil }
                    return PrefillFeatureRows(
                        chunkRow: overlap.lowerBound - done, rowCount: overlap.count, buffer: image.features,
                        byteOffset: (overlap.lowerBound - image.range.lowerBound) * rowBytes)
                }
                try await run(tokens: Array(tokens[done..<end]), startPosition: startPosition + done,
                              logits: end == tokens.count ? logits : nil,
                              images: features.isEmpty ? nil : ImageRows(
                                positions: positions.thw[(3 * done)..<(3 * end)], features: features,
                                deltaAfter: positions.deltaAt[end]))
                done = end
                await ModelTurn.current?.didPrefillChunk()
                onProgress(done)
            }
        } catch {
            // A stop or failure inside an image: the rest of it needs its
            // features and grid, which no continuation carries, so the lineage
            // is unusable until `reset()`, as after a failed step.
            if images.contains(where: { $0.range.lowerBound < done && done < $0.range.upperBound }) {
                inconsistent = true
            }
            throw error
        }
        return PrefillResult(newPosition: position, seed: .logitsWritten)
    }
}

extension Qwen4ForwardRunner: PromptStateSnapshotting {
    public func capturePromptSnapshot() throws -> PromptStateSnapshot {
        guard !inconsistent else {
            throw PrefillError.prefillCursorMismatch("a failed step left the runner inconsistent; reset first")
        }
        guard position > 0 else {
            throw PrefillError.prefillCursorMismatch("a prompt snapshot needs at least one token")
        }
        saved = nil
        let sources = snapshotSources
        if savedStates.isEmpty {
            savedStates = try sources.map { source in
                guard let copy = ctx.device.makeBuffer(length: source.length, options: .storageModeShared) else {
                    throw ModelError.residentBufferWrapFailed
                }
                copy.label = "qwen4.snapshot." + (source.label ?? "state")
                return copy
            }
        }
        try copy(sources, to: savedStates)
        let snapshot = PromptStateSnapshot(position: position)
        saved = SavedPrompt(snapshot: snapshot, hasher: hasher, ropeDelta: ropeDelta)
        return snapshot
    }

    public func restorePromptSnapshot(_ snapshot: PromptStateSnapshot) throws {
        guard !inconsistent else {
            throw PrefillError.prefillCursorMismatch("a failed step left the runner inconsistent; reset first")
        }
        guard let saved, saved.snapshot == snapshot else {
            throw PrefillError.prefillCursorMismatch("the prompt snapshot is no longer current")
        }
        // Positions only grow between a capture and a reset, which drops it.
        guard position >= snapshot.position else {
            throw PrefillError.prefillCursorMismatch(
                "the runner is at \(position), before the snapshot at \(snapshot.position)")
        }
        // A copy that fails midway leaves a mix of both states.
        inconsistent = true
        try copy(savedStates, to: snapshotSources)
        hasher = saved.hasher
        ropeDelta = saved.ropeDelta
        kv.rewind(to: snapshot.position)
        position = snapshot.position
        inconsistent = false
    }

    public func discardPromptSnapshot() {
        saved = nil
        savedStates = []
    }

    public var promptSnapshotBytes: Int {
        savedStates.reduce(0) { $0 + $1.length }
    }

    /// The buffers overwritten in place from token to token.
    private var snapshotSources: [MTLBuffer] {
        gdnState.recurrentBuffers + [pleConvState]
    }

    /// Blits `sources` onto `destinations` of the same lengths and waits.
    private func copy(_ sources: [MTLBuffer], to destinations: [MTLBuffer]) throws {
        precondition(sources.count == destinations.count)
        let cb = try commandBuffer()
        guard let blit = cb.makeBlitCommandEncoder() else {
            throw PrefillError.prefillCursorMismatch("Metal returned no blit encoder")
        }
        for (source, destination) in zip(sources, destinations) {
            precondition(source.length == destination.length)
            blit.copy(from: source, sourceOffset: 0, to: destination, destinationOffset: 0, size: source.length)
        }
        blit.endEncoding()
        try submitAndWait(cb)
    }
}
