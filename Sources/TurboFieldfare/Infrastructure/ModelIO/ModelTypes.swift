import Foundation
import Metal

/// Model family discriminator. Selects the tensor-name contract, the layer
/// graph shape (norm sandwich vs plain pre-norm), and family-specific kernel
/// behavior. Stored in `manifest.json -> arch.family`; absent means Gemma 4
/// (the format's original architecture).
public enum ModelFamily: String, Sendable, Equatable {
    case gemma4 = "gemma4"
    case qwen36 = "qwen36"
    case inkling2 = "inkling2"
    case qwen4 = "qwen4"
}

/// Inkling 2 (looped transformer) parameters without a slot in the shared
/// `ArchConfig` fields. Decoded from `manifest.json -> arch.inkling`; the
/// installer writes the same key names.
public struct InklingConfig: Sendable, Equatable, Codable, CustomStringConvertible {
    /// Real vocabulary; logits past it (padding rows) are masked.
    public let unpaddedVocabSize: Int
    /// Global-layer query heads (sliding layers use `ArchConfig.numHeads`).
    public let fullNumHeads: Int
    /// Relative-position bias: per-head `d_rel` features projected onto
    /// `relExtent` distance buckets.
    public let dRel: Int
    public let relExtent: Int
    /// Global-layer query temperature `1 + alpha * log(max((pos+1)/floor, 1))`.
    public let logScalingNFloor: Int
    public let logScalingAlpha: Double
    public let rmsNormEps: Double
    public let qkL2ClipThreshold: Double
    public let relL2ClipThreshold: Double
    public let valueNormNoGamma: Bool
    public let sconvKernelSize: Int
    /// A block-attention-residual state is recorded every `attnResBlockSize` layers.
    public let attnResBlockSize: Int
    public let attnResNormalizeValues: Bool
    public let mlpGateSoftcap: Double
    public let mlpUpSoftcap: Double
    public let routeScale: Double
    public let routerGateBias: Bool
    /// Layers `loopCoreStart..<loopCoreEnd` run `loopNumPasses` times.
    public let loopCoreStart: Int
    public let loopCoreEnd: Int
    public let loopNumPasses: Int
    public let loopGateRank: Int

    public init(unpaddedVocabSize: Int, fullNumHeads: Int, dRel: Int, relExtent: Int,
                logScalingNFloor: Int, logScalingAlpha: Double, rmsNormEps: Double,
                qkL2ClipThreshold: Double, relL2ClipThreshold: Double,
                valueNormNoGamma: Bool, sconvKernelSize: Int, attnResBlockSize: Int,
                attnResNormalizeValues: Bool, mlpGateSoftcap: Double, mlpUpSoftcap: Double,
                routeScale: Double, routerGateBias: Bool, loopCoreStart: Int,
                loopCoreEnd: Int, loopNumPasses: Int, loopGateRank: Int) {
        self.unpaddedVocabSize = unpaddedVocabSize
        self.fullNumHeads = fullNumHeads
        self.dRel = dRel
        self.relExtent = relExtent
        self.logScalingNFloor = logScalingNFloor
        self.logScalingAlpha = logScalingAlpha
        self.rmsNormEps = rmsNormEps
        self.qkL2ClipThreshold = qkL2ClipThreshold
        self.relL2ClipThreshold = relL2ClipThreshold
        self.valueNormNoGamma = valueNormNoGamma
        self.sconvKernelSize = sconvKernelSize
        self.attnResBlockSize = attnResBlockSize
        self.attnResNormalizeValues = attnResNormalizeValues
        self.mlpGateSoftcap = mlpGateSoftcap
        self.mlpUpSoftcap = mlpUpSoftcap
        self.routeScale = routeScale
        self.routerGateBias = routerGateBias
        self.loopCoreStart = loopCoreStart
        self.loopCoreEnd = loopCoreEnd
        self.loopNumPasses = loopNumPasses
        self.loopGateRank = loopGateRank
    }

    /// Number of layer applications per token (prelude + looped core + coda).
    public func layerVisitCount(numLayers: Int) -> Int {
        numLayers + (loopCoreEnd - loopCoreStart) * (loopNumPasses - 1)
    }

    public var description: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(self) else { return "InklingConfig" }
        return String(decoding: data, as: UTF8.self)
    }
}

/// Qwen4 MoE parameters without a slot in the shared `ArchConfig` fields:
/// hyper-connections, the PLE n-gram layer, the QSA indexer and the GDN
/// output gate. Decoded from `manifest.json -> arch.qwen4`; the installer
/// writes the same key names. docs/QWEN4_PLAN.md section 2.3 describes the
/// arithmetic.
public struct Qwen4Config: Sendable, Equatable, Codable, CustomStringConvertible {
    /// Residual streams and the rank of their low-rank mix.
    public let hcCount: Int
    public let hcLowrank: Int
    /// 0-based decoder layer whose input receives the PLE features.
    public let pleLayer: Int
    public let pleEmbedDim: Int
    public let pleConvKernelSize: Int
    public let pleConvDilation: Int
    public let ngramSize: Int
    public let headsPerNgram: Int
    public let ngramVocabSizeBase: Int
    public let ngramSeed: Int
    /// An occurrence of this token starts a new n-gram segment.
    public let ngramEosTokenID: Int
    /// Rows of each n-gram table (tables of 2-grams first).
    public let ngramTableSizes: [Int]
    /// Hash multipliers, one per n-gram position.
    public let ngramMultipliers: [Int64]
    public let indexerNumHeads: Int
    public let indexerKVHeads: Int
    public let indexerHeadDim: Int
    /// Tokens the indexer keeps per query; below `indexerBudget +
    /// indexerCompressRatio - 1` visible tokens attention is dense.
    public let indexerBudget: Int
    public let indexerCompressRatio: Int
    /// Activation of the gated-DeltaNet output gate ("sigmoid" for Qwen4).
    public let gdnOutputGateActivation: String
    public let rmsNormEps: Double

    public init(hcCount: Int, hcLowrank: Int, pleLayer: Int, pleEmbedDim: Int,
                pleConvKernelSize: Int, pleConvDilation: Int, ngramSize: Int,
                headsPerNgram: Int, ngramVocabSizeBase: Int, ngramSeed: Int,
                ngramEosTokenID: Int, ngramTableSizes: [Int], ngramMultipliers: [Int64],
                indexerNumHeads: Int, indexerKVHeads: Int, indexerHeadDim: Int,
                indexerBudget: Int, indexerCompressRatio: Int,
                gdnOutputGateActivation: String, rmsNormEps: Double) {
        self.hcCount = hcCount
        self.hcLowrank = hcLowrank
        self.pleLayer = pleLayer
        self.pleEmbedDim = pleEmbedDim
        self.pleConvKernelSize = pleConvKernelSize
        self.pleConvDilation = pleConvDilation
        self.ngramSize = ngramSize
        self.headsPerNgram = headsPerNgram
        self.ngramVocabSizeBase = ngramVocabSizeBase
        self.ngramSeed = ngramSeed
        self.ngramEosTokenID = ngramEosTokenID
        self.ngramTableSizes = ngramTableSizes
        self.ngramMultipliers = ngramMultipliers
        self.indexerNumHeads = indexerNumHeads
        self.indexerKVHeads = indexerKVHeads
        self.indexerHeadDim = indexerHeadDim
        self.indexerBudget = indexerBudget
        self.indexerCompressRatio = indexerCompressRatio
        self.gdnOutputGateActivation = gdnOutputGateActivation
        self.rmsNormEps = rmsNormEps
    }

    /// N-gram tables the PLE layer reads.
    public var ngramTableCount: Int { (ngramSize - 1) * headsPerNgram }
    /// Columns of one n-gram table row.
    public var ngramTableDim: Int { pleEmbedDim / max(ngramTableCount, 1) }

    public var description: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(self) else { return "Qwen4Config" }
        return String(decoding: data, as: UTF8.self)
    }
}

/// Gated-DeltaNet (linear attention) dimensions. Zeroed for architectures
/// without linear-attention layers.
public struct LinearAttentionConfig: Sendable, Equatable {
    public let numKHeads: Int
    public let numVHeads: Int
    public let keyHeadDim: Int
    public let valueHeadDim: Int
    public let convKernelSize: Int

    public init(numKHeads: Int, numVHeads: Int,
                keyHeadDim: Int, valueHeadDim: Int,
                convKernelSize: Int) {
        self.numKHeads = numKHeads
        self.numVHeads = numVHeads
        self.keyHeadDim = keyHeadDim
        self.valueHeadDim = valueHeadDim
        self.convKernelSize = convKernelSize
    }

    public static let none = LinearAttentionConfig(
        numKHeads: 0, numVHeads: 0, keyHeadDim: 0, valueHeadDim: 0,
        convKernelSize: 0)

    /// Fused qkv projection rows: 2 * K-dim + V-dim. Also the depthwise conv
    /// channel count.
    public var qkvDim: Int { 2 * numKHeads * keyHeadDim + numVHeads * valueHeadDim }
    /// Value dim, also the z-gate projection rows and out_proj columns.
    public var valueDim: Int { numVHeads * valueHeadDim }
}

/// Compile-time architecture baseline. `manifest.json -> arch` must match this
/// field-by-field at load time; mismatches throw `ModelError.archMismatch`.
///
/// `fullAttentionLayerMask` values: 0 = sliding-window attention,
/// 1 = full attention, 2 = gated-DeltaNet linear attention.
public struct ArchConfig: Sendable, Equatable {
    public let hiddenSize: Int
    public let intermediateSize: Int          // shared expert FFN (== ffnIntermediate in manifest)
    public let moeIntermediateSize: Int       // per-expert FFN
    public let numHeads: Int
    public let numKVHeads: Int
    public let numFullKVHeads: Int
    public let headDim: Int
    public let fullHeadDim: Int
    public let vocabSize: Int
    public let slidingWindow: Int
    public let finalLogitSoftcap: Double
    public let ropeTheta: Double
    public let fullRopeTheta: Double
    public let partialRotaryFactor: Double
    public let numLayers: Int
    public let numExperts: Int
    public let topKExperts: Int
    public let tieWordEmbeddings: Bool
    public let attentionKEqV: Bool
    public let fullAttentionLayerMask: [UInt8]
    public let hiddenActivation: String
    /// The checkpoint's `max_position_embeddings`. The one ceiling every
    /// surface refuses above; not a manifest-compared field, so
    /// `ManifestReader.validateArch` does not read it.
    public let maxPositionEmbeddings: Int

    // Family-dependent extensions. Defaults describe Gemma 4 so that legacy
    // manifests (which omit them) validate unchanged.
    public let family: ModelFamily
    /// Full-attention q_proj emits `2 * numHeads * fullHeadDim` rows: per-head
    /// [query ; gate] halves. Attention output is multiplied by sigmoid(gate)
    /// before o_proj.
    public let attnOutputGate: Bool
    /// Softmax scale for full attention. Gemma 4 uses 1.0.
    public let attentionScale: Double
    /// Embedding lookup is multiplied by sqrt(hiddenSize) (Gemma) or not (Qwen).
    public let embeddingScaledBySqrtHidden: Bool
    /// Router has `router.scale` (input multiplier) and `per_expert_scale`
    /// tensors (Gemma). False: plain quantized linear router with renormalized
    /// top-k softmax weights and no auxiliary scale tensors.
    public let routerScaled: Bool
    /// Gemma's dual-branch FFN sandwich: pre/post feedforward norms plus a
    /// per-layer residual scalar. False = plain pre-norm residual block.
    public let ffnSandwichNorms: Bool
    /// Shared expert output is gated by sigmoid(shared_expert_gate(x)) (Qwen).
    public let sharedExpertGated: Bool
    /// Partial RoPE convention. False (Gemma): pairs (i, headDim/2 + i) for
    /// i < rotatedPairs with frequency divisor = headDim. True (Qwen/NeoX
    /// sub-dim): rotation confined to the first `rotaryDim` elements, pairing
    /// (i, rotaryDim/2 + i), frequency divisor = rotaryDim.
    public let ropeNeoxSubdim: Bool
    /// Gated-DeltaNet dimensions for layers with mask value 2.
    public let linearAttention: LinearAttentionConfig
    /// Inkling 2 extension; nil for every other family.
    public let inkling: InklingConfig?
    /// Qwen4 extension; nil for every other family.
    public let qwen4: Qwen4Config?

    public init(
        hiddenSize: Int,
        intermediateSize: Int,
        moeIntermediateSize: Int,
        numHeads: Int,
        numKVHeads: Int,
        numFullKVHeads: Int,
        headDim: Int,
        fullHeadDim: Int,
        vocabSize: Int,
        slidingWindow: Int,
        finalLogitSoftcap: Double,
        ropeTheta: Double,
        fullRopeTheta: Double,
        partialRotaryFactor: Double,
        numLayers: Int,
        numExperts: Int,
        topKExperts: Int,
        tieWordEmbeddings: Bool,
        attentionKEqV: Bool,
        fullAttentionLayerMask: [UInt8],
        hiddenActivation: String,
        maxPositionEmbeddings: Int = 262_144,
        family: ModelFamily = .gemma4,
        attnOutputGate: Bool = false,
        attentionScale: Double = 1.0,
        embeddingScaledBySqrtHidden: Bool = true,
        routerScaled: Bool = true,
        ffnSandwichNorms: Bool = true,
        sharedExpertGated: Bool = false,
        ropeNeoxSubdim: Bool = false,
        linearAttention: LinearAttentionConfig = .none,
        inkling: InklingConfig? = nil,
        qwen4: Qwen4Config? = nil
    ) {
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.moeIntermediateSize = moeIntermediateSize
        self.numHeads = numHeads
        self.numKVHeads = numKVHeads
        self.numFullKVHeads = numFullKVHeads
        self.headDim = headDim
        self.fullHeadDim = fullHeadDim
        self.vocabSize = vocabSize
        self.slidingWindow = slidingWindow
        self.finalLogitSoftcap = finalLogitSoftcap
        self.ropeTheta = ropeTheta
        self.fullRopeTheta = fullRopeTheta
        self.partialRotaryFactor = partialRotaryFactor
        self.numLayers = numLayers
        self.numExperts = numExperts
        self.topKExperts = topKExperts
        self.tieWordEmbeddings = tieWordEmbeddings
        self.attentionKEqV = attentionKEqV
        self.fullAttentionLayerMask = fullAttentionLayerMask
        self.hiddenActivation = hiddenActivation
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.family = family
        self.attnOutputGate = attnOutputGate
        self.attentionScale = attentionScale
        self.embeddingScaledBySqrtHidden = embeddingScaledBySqrtHidden
        self.routerScaled = routerScaled
        self.ffnSandwichNorms = ffnSandwichNorms
        self.sharedExpertGated = sharedExpertGated
        self.ropeNeoxSubdim = ropeNeoxSubdim
        self.linearAttention = linearAttention
        self.inkling = inkling
        self.qwen4 = qwen4
    }

    /// Canonical Gemma 4 26B-A4B baseline, checked against the installed
    /// model manifest.
    /// `intermediateSize = 2112` is the shared-expert FFN width (3 × moe).
    public static let gemma4_26B_A4B = ArchConfig(
        hiddenSize: 2816,
        intermediateSize: 2112,
        moeIntermediateSize: 704,
        numHeads: 16,
        numKVHeads: 8,
        numFullKVHeads: 2,
        headDim: 256,
        fullHeadDim: 512,
        vocabSize: 262144,
        slidingWindow: 1024,
        finalLogitSoftcap: 30.0,
        ropeTheta: 10_000.0,
        fullRopeTheta: 1_000_000.0,
        partialRotaryFactor: 0.25,
        numLayers: 30,
        numExperts: 128,
        topKExperts: 8,
        tieWordEmbeddings: true,
        attentionKEqV: true,
        fullAttentionLayerMask: Self.gemma4LayerMask(),
        hiddenActivation: "gelu_pytorch_tanh",
        maxPositionEmbeddings: 262_144
    )

    private static func gemma4LayerMask() -> [UInt8] {
        var mask = [UInt8](repeating: 0, count: 30)
        for i in stride(from: 5, to: 30, by: 6) { mask[i] = 1 }
        return mask
    }

    /// Canonical Qwen3.6-35B-A3B baseline: a 40-layer hybrid of 30
    /// gated-DeltaNet linear-attention layers and 10 full-attention layers
    /// (every 4th layer), 256 routed experts (top-8) plus a sigmoid-gated
    /// shared expert, SwiGLU activations, untied lm_head, no logit softcap.
    ///
    /// The sliding-window slots (`numKVHeads`/`headDim`/`slidingWindow`/
    /// `ropeTheta`) mirror the full-attention values; the architecture has no
    /// sliding-window layers so they are never used to size storage.
    public static let qwen36_35B_A3B = ArchConfig(
        hiddenSize: 2048,
        intermediateSize: 512,
        moeIntermediateSize: 512,
        numHeads: 16,
        numKVHeads: 2,
        numFullKVHeads: 2,
        headDim: 256,
        fullHeadDim: 256,
        vocabSize: 248_320,
        slidingWindow: 0,
        finalLogitSoftcap: 0.0,
        ropeTheta: 10_000_000.0,
        fullRopeTheta: 10_000_000.0,
        partialRotaryFactor: 0.25,
        numLayers: 40,
        numExperts: 256,
        topKExperts: 8,
        tieWordEmbeddings: false,
        attentionKEqV: false,
        fullAttentionLayerMask: Self.qwen36LayerMask(),
        hiddenActivation: "silu",
        family: .qwen36,
        attnOutputGate: true,
        attentionScale: 0.0625,   // 256^-0.5
        embeddingScaledBySqrtHidden: false,
        routerScaled: false,
        ffnSandwichNorms: false,
        sharedExpertGated: true,
        ropeNeoxSubdim: true,
        linearAttention: LinearAttentionConfig(
            numKHeads: 16, numVHeads: 32,
            keyHeadDim: 128, valueHeadDim: 128,
            convKernelSize: 4)
    )

    private static func qwen36LayerMask() -> [UInt8] {
        // Layer kinds: 2 = gated-DeltaNet linear, 1 = full attention on every
        // 4th layer ((i + 1) % 4 == 0).
        var mask = [UInt8](repeating: 2, count: 40)
        for i in stride(from: 3, to: 40, by: 4) { mask[i] = 1 }
        return mask
    }

    /// Canonical Inkling 2 Mini baseline: 24 layers (20 sliding-window, 4
    /// global at 5/11/17/23) whose core 6..<18 runs three times, 128 routed
    /// experts (top-8, no shared expert) with a sigmoid router, no RoPE
    /// (learned relative-position bias), untied lm_head, logit softcap 30.
    /// Sliding and global layers share 24 query / 8 KV heads of dim 128.
    public static let inkling2Mini = ArchConfig(
        hiddenSize: 2304,
        intermediateSize: 0,
        moeIntermediateSize: 1152,
        numHeads: 24,
        numKVHeads: 8,
        numFullKVHeads: 8,
        headDim: 128,
        fullHeadDim: 128,
        vocabSize: 201_024,
        slidingWindow: 1024,
        finalLogitSoftcap: 30.0,
        ropeTheta: 0,
        fullRopeTheta: 0,
        partialRotaryFactor: 0,
        numLayers: 24,
        numExperts: 128,
        topKExperts: 8,
        tieWordEmbeddings: false,
        attentionKEqV: false,
        fullAttentionLayerMask: (0..<24).map { [5, 11, 17, 23].contains($0) ? 1 : 0 },
        hiddenActivation: "silu_softcapped",
        maxPositionEmbeddings: 1_048_576,
        family: .inkling2,
        attnOutputGate: true,
        attentionScale: 1.0 / Double(128).squareRoot(),
        embeddingScaledBySqrtHidden: false,
        routerScaled: false,
        ffnSandwichNorms: false,
        sharedExpertGated: false,
        ropeNeoxSubdim: false,
        linearAttention: .none,
        inkling: InklingConfig(
            unpaddedVocabSize: 200_058,
            fullNumHeads: 24,
            dRel: 16,
            relExtent: 1024,
            logScalingNFloor: 8192,
            logScalingAlpha: 0.1,
            rmsNormEps: 1e-6,
            qkL2ClipThreshold: 22.627416997969522,
            relL2ClipThreshold: 8.0,
            valueNormNoGamma: true,
            sconvKernelSize: 4,
            attnResBlockSize: 6,
            attnResNormalizeValues: true,
            mlpGateSoftcap: 4.0,
            mlpUpSoftcap: 25.0,
            routeScale: 8.0,
            routerGateBias: true,
            loopCoreStart: 6,
            loopCoreEnd: 18,
            loopNumPasses: 3,
            loopGateRank: 64)
    )

    /// Canonical Qwen4-35B-A3B baseline. The backbone equals Qwen 3.6
    /// (40 layers, 3 gated-DeltaNet : 1 full attention, 256 experts top-8,
    /// sigmoid-gated shared expert); the hyper-connections, the PLE n-gram
    /// layer on layer 1 and the QSA indexer live in `qwen4`.
    public static let qwen4_35B_A3B = ArchConfig(
        hiddenSize: 2048,
        intermediateSize: 512,
        moeIntermediateSize: 512,
        numHeads: 16,
        numKVHeads: 2,
        numFullKVHeads: 2,
        headDim: 256,
        fullHeadDim: 256,
        vocabSize: 248_320,
        slidingWindow: 0,
        finalLogitSoftcap: 0.0,
        ropeTheta: 10_000_000.0,
        fullRopeTheta: 10_000_000.0,
        partialRotaryFactor: 0.25,
        numLayers: 40,
        numExperts: 256,
        topKExperts: 8,
        tieWordEmbeddings: false,
        attentionKEqV: false,
        fullAttentionLayerMask: Self.qwen36LayerMask(),
        hiddenActivation: "silu",
        maxPositionEmbeddings: 1_048_576,
        family: .qwen4,
        attnOutputGate: true,
        attentionScale: 0.0625,
        embeddingScaledBySqrtHidden: false,
        routerScaled: false,
        ffnSandwichNorms: false,
        sharedExpertGated: true,
        ropeNeoxSubdim: true,
        linearAttention: LinearAttentionConfig(
            numKHeads: 16, numVHeads: 32,
            keyHeadDim: 128, valueHeadDim: 128,
            convKernelSize: 4),
        qwen4: Qwen4Config(
            hcCount: 4,
            hcLowrank: 256,
            pleLayer: 1,
            pleEmbedDim: 2048,
            pleConvKernelSize: 4,
            pleConvDilation: 3,
            ngramSize: 3,
            headsPerNgram: 8,
            ngramVocabSizeBase: 10_000_000,
            ngramSeed: 1234,
            ngramEosTokenID: 248_044,
            ngramTableSizes: [
                10_000_019, 10_000_079, 10_000_103, 10_000_121,
                10_000_139, 10_000_141, 10_000_169, 10_000_189,
                10_000_223, 10_000_229, 10_000_247, 10_000_253,
                10_000_261, 10_000_271, 10_000_303, 10_000_339,
            ],
            ngramMultipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            indexerNumHeads: 4,
            indexerKVHeads: 1,
            indexerHeadDim: 128,
            indexerBudget: 2048,
            indexerCompressRatio: 4,
            gdnOutputGateActivation: "sigmoid",
            rmsNormEps: 1e-6)
    )

    /// Registry keyed by `manifest.arch.family` for auto-detection at load.
    public static let knownArchitectures: [ModelFamily: ArchConfig] = [
        .gemma4: .gemma4_26B_A4B,
        .qwen36: .qwen36_35B_A3B,
        .inkling2: .inkling2Mini,
        .qwen4: .qwen4_35B_A3B,
    ]

    public static let largestMaxPositionEmbeddings =
        knownArchitectures.values.map(\.maxPositionEmbeddings).max() ?? 0

    /// The baseline of the model installed at `directoryURL`, from its
    /// manifest's family (absent means Gemma 4).
    public static func forModelDirectory(_ directoryURL: URL) throws -> ArchConfig {
        let family = try ManifestReader.peekFamily(directoryURL: directoryURL)
        guard let config = knownArchitectures[family] else {
            throw ModelError.indexCorrupt(detail: "no baseline for family \(family.rawValue)")
        }
        return config
    }

    /// Resident INT4 GEMV shapes this architecture issues during decode, for
    /// pipeline specialization. Constant-folding the loop bounds measurably
    /// raises achieved bandwidth on the narrower projections.
    public var decodeInt4GEMVShapes: [(m: Int, n: Int)] {
        var shapes: [(m: Int, n: Int)] = []
        if attnOutputGate {
            shapes.append((m: 2 * numHeads * fullHeadDim, n: hiddenSize))
        } else {
            shapes.append((m: numHeads * fullHeadDim, n: hiddenSize))
        }
        shapes.append((m: numFullKVHeads * fullHeadDim, n: hiddenSize))
        shapes.append((m: hiddenSize, n: numHeads * fullHeadDim))
        if hasLinearAttentionLayers {
            let la = linearAttention
            shapes.append((m: la.qkvDim, n: hiddenSize))
            shapes.append((m: la.valueDim, n: hiddenSize))
            shapes.append((m: hiddenSize, n: la.valueDim))
        }
        shapes.append((m: intermediateSize, n: hiddenSize))
        shapes.append((m: hiddenSize, n: intermediateSize))
        return shapes
    }

    /// Resident INT8 GEMV shapes issued during decode (router and, when the
    /// architecture has one, the shared-expert scalar gate).
    public var decodeInt8GEMVShapes: [(m: Int, n: Int)] {
        var shapes: [(m: Int, n: Int)] = [(m: numExperts, n: hiddenSize)]
        if sharedExpertGated { shapes.append((m: 1, n: hiddenSize)) }
        return shapes
    }

    /// Token ids the sampler may produce: the real vocabulary, without the
    /// LM head's padding rows (Inkling 2 pads 200 058 to 201 024).
    public var samplingVocabSize: Int { inkling?.unpaddedVocabSize ?? vocabSize }

    /// Layer kind helpers over the mask encoding.
    public func layerIsFull(_ layer: Int) -> Bool { fullAttentionLayerMask[layer] == 1 }
    public func layerIsLinear(_ layer: Int) -> Bool { fullAttentionLayerMask[layer] == 2 }
    public var hasLinearAttentionLayers: Bool { fullAttentionLayerMask.contains(2) }
}

/// Failure modes for the validation gates in `Model.load`.
public enum ModelError: Error, CustomStringConvertible, Equatable {
    case partialInstall(path: String)
    case notAGTurboDirectory
    case unsupportedVersion(major: Int, minor: Int)
    case unknownFlag(name: String)
    case archMismatch(field: String, expected: String, actual: String)
    case expertStrideNotPageAligned(stride: UInt64, pageSize: Int)
    case missingFile(name: String)
    case checksumMismatch(file: String)
    case tensorNotFound(name: String)
    case tensorSizeMismatch(name: String, expected: UInt64, actual: UInt64)
    case residentBufferWrapFailed
    case indexCorrupt(detail: String)
    case posixFailed(call: String, errno: Int32)
    case trustedReceiptInvalid(detail: String)
    /// The installed model's family has no forward runner yet.
    case unsupportedFamily(family: String, detail: String)
    case contextExceedsModel(requested: Int, maximum: Int)
    case kvAllocationFailed(layer: Int, bytes: Int)

    public var description: String {
        switch self {
        case .partialInstall(let p):
            return "model.gturbo directory at \(p) is missing manifest.json"
        case .notAGTurboDirectory:
            return "manifest.json magic does not equal \"GTURBO\""
        case .unsupportedVersion(let maj, let min):
            return "manifest version \(maj).\(min) is not supported (need 1.x)"
        case .unknownFlag(let n):
            return "manifest.flags contains unknown key \"\(n)\""
        case .archMismatch(let field, let exp, let act):
            return "manifest.arch.\(field) = \(act); expected \(exp)"
        case .expertStrideNotPageAligned(let s, let p):
            return "expertStride \(s) is not a multiple of page size \(p)"
        case .missingFile(let n):
            return "model.gturbo is missing required file \(n)"
        case .checksumMismatch(let f):
            return "SHA-256 of \(f) does not match manifest.files[\(f)].sha256"
        case .tensorNotFound(let n):
            return "no IndexEntry named \(n) in model_weights.bin"
        case .tensorSizeMismatch(let n, let e, let a):
            return "tensor \(n) size \(a) does not match expected \(e)"
        case .residentBufferWrapFailed:
            return "MTLDevice.makeBuffer(bytesNoCopy:...) returned nil"
        case .indexCorrupt(let d):
            return "resident index is corrupt: \(d)"
        case .posixFailed(let c, let e):
            return "\(c) failed with errno \(e)"
        case .trustedReceiptInvalid(let detail):
            return "trusted install receipt invalid: \(detail)"
        case .unsupportedFamily(let family, let detail):
            return "model family \(family) cannot run yet: \(detail)"
        case .contextExceedsModel(let requested, let maximum):
            return "maxContext \(requested) exceeds the model's maximum position \(maximum)"
        case .kvAllocationFailed(let layer, let bytes):
            return "KV cache allocation of \(bytes) bytes for layer \(layer) failed"
        }
    }
}

/// View into a tensor that lives inside one of the loader's resident or
/// streamed `MTLBuffer`s. No `MTLBuffer` is allocated per tensor — the
/// `buffer` reference is shared across many `TensorView` instances and
/// addressed by byte offsets.
public struct TensorView: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let offset: UInt64
    public let length: UInt64
    public let scaleOffset: UInt64
    public let scaleLength: UInt64
    public let biasOffset: UInt64
    public let biasLength: UInt64
    public let shape: (UInt32, UInt32, UInt32, UInt32)
    /// Dtype byte. 0 = U32, 1 = BF16, 2 = FP16, 3 = FP32.
    public let dtype: UInt8

    public init(buffer: MTLBuffer,
                offset: UInt64, length: UInt64,
                scaleOffset: UInt64, scaleLength: UInt64,
                biasOffset: UInt64, biasLength: UInt64,
                shape: (UInt32, UInt32, UInt32, UInt32),
                dtype: UInt8) {
        self.buffer = buffer
        self.offset = offset
        self.length = length
        self.scaleOffset = scaleOffset
        self.scaleLength = scaleLength
        self.biasOffset = biasOffset
        self.biasLength = biasLength
        self.shape = shape
        self.dtype = dtype
    }
}
