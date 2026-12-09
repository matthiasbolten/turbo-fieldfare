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
/// Milestone M1 (docs/QWEN4_PLAN.md, phase 4): decode one token at a time
/// with dense attention. While at most `indexerBudget` tokens are visible the
/// QSA indexer keeps every token, so dense attention is exact; the runner
/// therefore reports at most that many positions as its context. Prefill
/// runs the decode step per token.
public final class Qwen4ForwardRunner: ForwardRunner, ContextWindowReporting, @unchecked Sendable {
    public let maxContext: Int
    public private(set) var counters = ForwardRunnerCounters()
    public var continuationPosition: Int { position }

    private struct HyperConnection {
        let norm: TensorView        // BF16 [streams * d], stored 1 + w
        let down: TensorView        // 4-bit [rank (+ streams), streams * d]
        let up: TensorView          // 4-bit [streams * d, rank]
        let inject: Bool
    }

    private struct LayerWeights {
        let linear: Bool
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
    private let embedLookup: EmbedLookupInt4
    private let rms: RMSNorm
    private let rope: RoPE
    private let elementwise: Elementwise
    private let attention: Attention
    private let gdn: GDN
    private let gdnState: GDNStateManager
    private let kv: KVCacheManager
    private let shared: SharedExpertRuntime
    private let moe: MoE
    private let layers: [LayerWeights]
    private let mixer: HyperConnection
    private let ple: PLEWeights
    private var hasher: Qwen4NGramHasher

    // Scratch (one token).
    private let embHalf, h, hn, down, act, inj, up, x: MTLBuffer
    private let pleStaged, pleE, pleKey, pleKn, pleV, pleQn, pleG, pleGn, pleConvState: MTLBuffer
    private let qPacked, q, gate, attnOut, blockOut: MTLBuffer
    private let gdnQKV, gdnConv, gdnZ, gdnA, gdnB, gdnY, gdnOut: MTLBuffer
    private let routerLogits, routerIndices, routerWeights: MTLBuffer
    private let sharedOut, routedOut, sharedGateOut, sharedScratchGate, sharedScratchUp, sharedScratchAct: MTLBuffer
    private let moeActs: MTLBuffer

    private var position = 0
    /// Set while a step runs; a failed step leaves it set until `reset()`.
    private var inconsistent = false
    private let eps: Float

    private var d: Int { cfg.hiddenSize }
    private var streams: Int { q4cfg.hcCount }

    public init(model: Model, context: MetalContext, maxContext: Int) throws {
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
        // Dense attention is exact only while the indexer keeps every token.
        self.maxContext = min(maxContext, q4cfg.indexerBudget)
        guard cfg.topKExperts == MoE.maxStreamedExperts else {
            throw ModelError.indexCorrupt(detail: "the routed MoE kernels need top-\(MoE.maxStreamedExperts)")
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
        self.embedLookup = try EmbedLookupInt4(context: context)
        self.rms = try RMSNorm(context: context)
        self.rope = try RoPE(context: context)
        self.elementwise = try Elementwise(context: context)
        self.attention = try Attention(context: context)
        self.gdn = try GDN(context: context, config: la, specializedHiddenSize: D)
        self.gdnState = try GDNStateManager(device: context.device, config: cfg)
        self.kv = try KVCacheManager(device: context.device, config: cfg, maxContext: self.maxContext,
                                     fp16RingEnabled: false, slidingWindow: cfg.slidingWindow,
                                     maxPrefillChunkTokens: PrefillRuntimeConfig.maxChunkTokens)
        self.shared = try SharedExpertRuntime(context: context, weightBits: model.sharedExpertWeightBits,
                                              siluActivation: true)
        self.moe = try MoE(context: context, siluActivation: true,
                           specializedD: UInt32(D), specializedF: UInt32(cfg.moeIntermediateSize),
                           specializedNumExperts: UInt32(cfg.numExperts))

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
        var layers: [LayerWeights] = []
        for L in 0..<cfg.numLayers {
            let p = "language_model.model.layers.\(L)"
            let m = p + ".mlp"
            let gateW = try q4(m + ".shared_expert.gate_proj.weight", out: F, in: D)
            let upW = try q4(m + ".shared_expert.up_proj.weight", out: F, in: D)
            let downW = try q4(m + ".shared_expert.down_proj.weight", out: D, in: F)
            layers.append(LayerWeights(
                linear: cfg.layerIsLinear(L),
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
        let pleURL = model.directoryURL.appendingPathComponent(pleManifest.file)
        let tableDim = first.columns
        self.ple = PLEWeights(
            keyProj: try q4(pp + ".key_proj.weight", out: S * D, in: q4cfg.pleEmbedDim),
            valueProj: try q4(pp + ".value_proj.weight", out: D, in: q4cfg.pleEmbedDim),
            normKey: try bf16(pp + ".norm_key.weight", S * D),
            normQuery: try bf16(pp + ".norm_query.weight", S * D),
            normConv: try bf16(pp + ".norm_conv.weight", S * D),
            conv: try bf16(pp + ".conv1d.weight", S * D * q4cfg.pleConvKernelSize),
            tables: tables,
            file: try FileHandle(forReadingFrom: pleURL),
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
        let hc = S * D
        let qDim = cfg.numHeads * cfg.fullHeadDim
        embHalf = try buffer(D * 2); h = try buffer(hc * 4); hn = try buffer(hc * 2)
        down = try buffer((R + S) * 2); act = try buffer(R * 2); inj = try buffer(S * 4)
        up = try buffer(hc * 2); x = try buffer(D * 2)
        pleStaged = try buffer(tables.count * ple.recordBytes)
        pleE = try buffer(q4cfg.pleEmbedDim * 2); pleKey = try buffer(hc * 2); pleKn = try buffer(hc * 2)
        pleV = try buffer(D * 2); pleQn = try buffer(hc * 2); pleG = try buffer(hc * 4)
        pleGn = try buffer(hc * 2)
        pleConvState = try buffer((q4cfg.pleConvKernelSize - 1) * q4cfg.pleConvDilation * hc * 4)
        qPacked = try buffer(2 * qDim * 2); q = try buffer(qDim * 2); gate = try buffer(qDim * 2)
        attnOut = try buffer(qDim * 2); blockOut = try buffer(D * 2)
        gdnQKV = try buffer(la.qkvDim * 2); gdnConv = try buffer(la.qkvDim * 2)
        gdnZ = try buffer(la.valueDim * 2); gdnA = try buffer(la.numVHeads * 2); gdnB = try buffer(la.numVHeads * 2)
        gdnY = try buffer(la.valueDim * 2); gdnOut = try buffer(la.valueDim * 2)
        routerLogits = try buffer(cfg.numExperts * 4)
        routerIndices = try buffer(cfg.topKExperts * 4); routerWeights = try buffer(cfg.topKExperts * 2)
        sharedOut = try buffer(D * 2); routedOut = try buffer(D * 2); sharedGateOut = try buffer(16)
        sharedScratchGate = try buffer(F * 2); sharedScratchUp = try buffer(F * 2)
        sharedScratchAct = try buffer(F * 2)
        moeActs = try buffer(cfg.topKExperts * cfg.moeIntermediateSize * 2)

        reset()
    }

    deinit { try? ple.file.close() }

    // MARK: - LogitProducer

    public func reset() {
        position = 0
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
        try prepareForContinuation(expectedPosition: position)
        guard position < maxContext else {
            throw PrefillError.prefillCursorMismatch(
                "position \(position) exceeds the dense-attention context \(maxContext) (indexer not implemented)")
        }
        guard token >= 0, Int(token) < cfg.vocabSize else {
            throw PrefillError.prefillCursorMismatch("token \(token) is outside the vocabulary")
        }
        inconsistent = true
        try await step(token: token, logits: logits)
        self.position += 1
        inconsistent = false
    }

    // MARK: - Step

    /// Experts routed at each layer for the last token (diagnostics, tests).
    private(set) var lastRoutedExperts: [[Int]] = []

    private func step(token: Int32, logits: MTLBuffer) async throws {
        let D = d, S = streams
        try stagePLERows(token: token)
        var routed: [[Int]] = []

        var cb = try commandBuffer()
        let emb = try model.resident(name: "language_model.model.embed_tokens.weight")
        _ = embedLookup.encode(commandBuffer: cb, table: emb.buffer, tableOffset: Int(emb.offset),
                               scales: emb.buffer, scalesOffset: Int(emb.scaleOffset),
                               biases: emb.buffer, biasesOffset: Int(emb.biasOffset),
                               out: embHalf, tokenId: UInt32(bitPattern: token), d: UInt32(D), outScale: 1)
        try encode(cb) { enc in
            kernels.encodeHCExpand(encoder: enc, embeddings: embHalf, h: h, d: D, streams: S)
        }

        for L in 0..<cfg.numLayers {
            let w = layers[L]
            if L == q4cfg.pleLayer { try encodePLE(cb) }

            try encodeHyperConnection(cb, w.attnHC)
            if w.linear {
                try encodeLinearAttention(cb, layer: L)
            } else {
                try encodeAttention(cb, layer: L)
            }
            try encode(cb) { enc in
                kernels.encodeHCInject(encoder: enc, h: h, inject: inj, y: blockOut, d: D, streams: S)
            }

            // MLP hyper-connection and router; the routed experts need the
            // indices on the CPU.
            try encodeHyperConnection(cb, w.mlpHC)
            try encode(cb) { enc in
                kernels.encodeRouterLogits(encoder: enc, weight: w.router.buffer, weightOffset: Int(w.router.offset),
                                           x: x, logits: routerLogits, experts: cfg.numExperts, d: D)
                enc.memoryBarrier(scope: .buffers)
                kernels.encodeRouterTopK(encoder: enc, logits: routerLogits, indices: routerIndices,
                                         weights: routerWeights, experts: cfg.numExperts, k: cfg.topKExperts)
            }
            try submitAndWait(cb)

            let idx = routerIndices.contents().bindMemory(to: UInt32.self, capacity: cfg.topKExperts)
            let experts = (0..<cfg.topKExperts).map { min(Int(idx[$0]), cfg.numExperts - 1) }
            routed.append(experts)
            let tIO = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            let blobs = try await model.fetchRoutedExperts(layer: L, experts: experts)
            counters.ioNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - tIO

            cb = try commandBuffer()
            try shared.encode(commandBuffer: cb, x: x, gate: w.shared.gate, up: w.shared.up, down: w.shared.down,
                              y: sharedOut, scratchGate: sharedScratchGate, scratchUp: sharedScratchUp,
                              scratchAct: sharedScratchAct)
            try gemv(cb, w.sharedGate, x: x, y: sharedGateOut, m: 1, n: D)
            elementwise.encodeSigmoidScalarMul(commandBuffer: cb, y: sharedOut, gate: sharedGateOut, count: D)
            let buffers = blobs.map(\.buffer)
            let topK = UInt32(cfg.topKExperts)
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
            try encode(cb) { enc in
                kernels.encodeHCInject(encoder: enc, h: h, inject: inj, y: routedOut, d: D, streams: S)
            }
        }

        // Final mixer straight into the LM head.
        try encodeHyperConnection(cb, mixer)
        let lm = try model.resident(name: "language_model.lm_head.weight")
        try gemv(cb, lm, x: x, y: logits, m: cfg.vocabSize, n: D)
        try submitAndWait(cb)
        kv.advance()
        lastRoutedExperts = routed
    }

    /// `x` (FP16, block input) and, for an inject connection, `inj` (FP32).
    private func encodeHyperConnection(_ cb: MTLCommandBuffer, _ c: HyperConnection) throws {
        let D = d, S = streams, R = q4cfg.hcLowrank
        try encode(cb) { enc in
            kernels.encodeGroupRMSNorm(encoder: enc, x: h, floatInput: true, weight: c.norm.buffer,
                                       weightOffset: Int(c.norm.offset), out: hn, d: D, groups: S, eps: eps)
        }
        try gemv(cb, c.down, x: hn, y: down, m: R + (c.inject ? S : 0), n: S * D)
        try encode(cb) { enc in
            kernels.encodeHCActivate(encoder: enc, down: down, a: act, inject: c.inject ? inj : nil,
                                     rank: R, streams: S, injectCount: c.inject ? S : 0)
        }
        try gemv(cb, c.up, x: act, y: up, m: S * D, n: R)
        try encode(cb) { enc in
            kernels.encodeHCMix(encoder: enc, up: up, hn: hn, out: x, d: D, streams: S)
        }
    }

    /// `H += G + silu(conv(norm(G)))` from the staged n-gram rows.
    private func encodePLE(_ cb: MTLCommandBuffer) throws {
        let D = d, S = streams, hc = S * D
        try encode(cb) { enc in
            kernels.encodePLEDequant(encoder: enc, staged: pleStaged, out: pleE, channels: ple.tableDim,
                                     groupSize: ple.tables[0].groupSize, tables: ple.tables.count)
            kernels.encodeGroupRMSNorm(encoder: enc, x: h, floatInput: true, weight: ple.normQuery.buffer,
                                       weightOffset: Int(ple.normQuery.offset), out: pleQn, d: D, groups: S, eps: eps)
        }
        try gemv(cb, ple.keyProj, x: pleE, y: pleKey, m: hc, n: q4cfg.pleEmbedDim)
        try gemv(cb, ple.valueProj, x: pleE, y: pleV, m: D, n: q4cfg.pleEmbedDim)
        try encode(cb) { enc in
            kernels.encodeGroupRMSNorm(encoder: enc, x: pleKey, floatInput: false, weight: ple.normKey.buffer,
                                       weightOffset: Int(ple.normKey.offset), out: pleKn, d: D, groups: S, eps: eps)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodePLEGate(encoder: enc, kn: pleKn, qn: pleQn, v: pleV, g: pleG, d: D, streams: S)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodeGroupRMSNorm(encoder: enc, x: pleG, floatInput: true, weight: ple.normConv.buffer,
                                       weightOffset: Int(ple.normConv.offset), out: pleGn, d: D, groups: S, eps: eps)
            enc.memoryBarrier(scope: .buffers)
            kernels.encodePLEConv(encoder: enc, gn: pleGn, g: pleG, weight: ple.conv.buffer,
                                  weightOffset: Int(ple.conv.offset), state: pleConvState, h: h, channels: hc,
                                  kernel: q4cfg.pleConvKernelSize, dilation: q4cfg.pleConvDilation)
        }
    }

    /// Hashes `token` and reads its row of every table into `pleStaged`
    /// (weights, then scales, then biases per record).
    private func stagePLERows(token: Int32) throws {
        let rows = hasher.rows(for: token)
        let base = pleStaged.contents()
        let t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let fd = ple.file.fileDescriptor
        for (k, table) in ple.tables.enumerated() {
            let row = UInt64(rows[k])
            guard row < UInt64(table.rows) else {
                throw ModelError.indexCorrupt(detail: "n-gram row \(row) outside table \(k)")
            }
            var cursor = base.advanced(by: k * ple.recordBytes)
            for (offset, size) in [(table.weightsOffset, table.weightsRowBytes),
                                   (table.scalesOffset, table.scalesRowBytes),
                                   (table.biasesOffset, table.scalesRowBytes)] {
                let n = pread(fd, cursor, Int(size), off_t(offset + row * size))
                guard n == Int(size) else {
                    throw ModelError.indexCorrupt(detail: "short read from ple.bin (table \(k), row \(row))")
                }
                cursor = cursor.advanced(by: Int(size))
            }
        }
        counters.ioNanos &+= clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0
    }

    /// Gated DeltaNet with the sigmoid output gate: `x` to `blockOut`.
    private func encodeLinearAttention(_ cb: MTLCommandBuffer, layer L: Int) throws {
        let la = cfg.linearAttention
        let convW = try model.linearConv1d(layer: L)
        let aLog = try model.linearALog(layer: L)
        let dtBias = try model.linearDtBias(layer: L)
        let normW = try model.linearNorm(layer: L)
        let outW = try model.linearOutProj(layer: L)
        gdn.encodeInputProjections(commandBuffer: cb, x: x,
                                   qkv: try model.linearInProjQKV(layer: L), qkvOut: gdnQKV,
                                   z: try model.linearInProjZ(layer: L), zOut: gdnZ,
                                   a: try model.linearInProjA(layer: L), aOut: gdnA,
                                   b: try model.linearInProjB(layer: L), bOut: gdnB,
                                   hiddenSize: d)
        gdn.encodeConvDecode(commandBuffer: cb, tail: gdnState.convTailBuffer(layer: L), qkv: gdnQKV,
                             convWeight: convW.buffer, convWeightOffset: Int(convW.offset), out: gdnConv)
        gdn.encodeQKNorm(commandBuffer: cb, convOut: gdnConv)
        gdn.encodeDeltaStepDecode(commandBuffer: cb, convOut: gdnConv, aProj: gdnA, bProj: gdnB,
                                  aLog: aLog.buffer, aLogOffset: Int(aLog.offset),
                                  dtBias: dtBias.buffer, dtBiasOffset: Int(dtBias.offset),
                                  state: gdnState.stateBuffer(layer: L), y: gdnY)
        gdn.encodeGatedNorm(commandBuffer: cb, y: gdnY, z: gdnZ, weight: normW.buffer,
                            weightOffset: Int(normW.offset), out: gdnOut, sigmoidGate: true)
        try gemv(cb, outW, x: gdnOut, y: blockOut, m: d, n: la.valueDim)
    }

    /// Gated full attention over every cached position: `x` to `blockOut`.
    private func encodeAttention(_ cb: MTLCommandBuffer, layer L: Int) throws {
        let headDim = cfg.fullHeadDim, heads = cfg.numHeads, kvHeads = cfg.numFullKVHeads
        let qDim = heads * headDim, kvDim = kvHeads * headDim
        let kSlot = kv.kSlot(layer: L, position: position)
        let vSlot = kv.vSlot(layer: L, position: position)
        let qNorm = try model.qNorm(layer: L), kNorm = try model.kNorm(layer: L)
        let rotaryDim = UInt32(Double(headDim) * cfg.partialRotaryFactor)
        try gemv(cb, try model.qProj(layer: L), x: x, y: qPacked, m: 2 * qDim, n: d)
        try gemv(cb, try model.kProj(layer: L), x: x, y: kSlot.buffer, yOffset: kSlot.offset, m: kvDim, n: d)
        try gemv(cb, try model.vProj(layer: L), x: x, y: vSlot.buffer, yOffset: vSlot.offset, m: kvDim, n: d)
        elementwise.encodeSplitQGate(commandBuffer: cb, packed: qPacked, q: q, gate: gate,
                                     heads: heads, dim: headDim)
        rms.encodeBF16WPerHead(commandBuffer: cb, x: q, weight: qNorm.buffer, weightOffset: Int(qNorm.offset),
                               out: q, headDim: UInt32(headDim), numHeads: heads, eps: eps)
        rms.encodeBF16WPerHead(commandBuffer: cb, x: kSlot.buffer, xOffset: kSlot.offset,
                               weight: kNorm.buffer, weightOffset: Int(kNorm.offset),
                               out: kSlot.buffer, outOffset: kSlot.offset,
                               headDim: UInt32(headDim), numHeads: kvHeads, eps: eps)
        rope.encodeNeoxSubdim(commandBuffer: cb, data: q, position: UInt32(position), headDim: UInt32(headDim),
                              numHeads: UInt32(heads), rotaryDim: rotaryDim, theta: Float(cfg.fullRopeTheta))
        rope.encodeNeoxSubdim(commandBuffer: cb, data: kSlot.buffer, dataOffset: kSlot.offset,
                              position: UInt32(position), headDim: UInt32(headDim), numHeads: UInt32(kvHeads),
                              rotaryDim: rotaryDim, theta: Float(cfg.fullRopeTheta))
        attention.encodeFull(commandBuffer: cb, q: q, k: kSlot.buffer, kOffset: 0, v: vSlot.buffer, vOffset: 0,
                             out: attnOut, headDim: UInt32(headDim), numQHeads: UInt32(heads),
                             numKVHeads: UInt32(kvHeads), seqLen: UInt32(position + 1),
                             scale: Float(cfg.attentionScale))
        elementwise.encodeSigmoidGateMul(commandBuffer: cb, out: attnOut, gate: gate, count: qDim)
        try gemv(cb, try model.oProj(layer: L), x: attnOut, y: blockOut, m: d, n: qDim)
    }

    // MARK: - Helpers

    private func gemv(_ cb: MTLCommandBuffer, _ t: TensorView, x: MTLBuffer, y: MTLBuffer, yOffset: Int = 0,
                      m: Int, n: Int) throws {
        guard int4.encode(commandBuffer: cb, weights: t.buffer, weightsOffset: Int(t.offset),
                          scales: t.buffer, scalesOffset: Int(t.scaleOffset),
                          biases: t.buffer, biasesOffset: Int(t.biasOffset),
                          x: x, y: y, yOffset: yOffset, m: UInt32(m), n: UInt32(n)) else {
            throw PrefillError.prefillCursorMismatch("Metal returned no compute encoder")
        }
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
