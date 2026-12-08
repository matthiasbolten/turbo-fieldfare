import Foundation

/// Qwen4 MoE (`model_type == "qwen4_moe"`) facts that have no slot in the
/// shared `ArchInfo` fields. Mirrored into `manifest.json -> arch.qwen4` with
/// these exact key names; the runtime decodes them as `Qwen4Config`.
///
/// See docs/QWEN4_PLAN.md (section 2.3) for the arithmetic these describe.
struct Qwen4ArchInfo: Sendable, Equatable {
    /// Residual streams of the hyper-connections and the rank of their mix.
    let hcCount: Int
    let hcLowrank: Int
    /// 0-based decoder layer whose input receives the PLE n-gram features
    /// (`ple_layer_ids` in the config is 1-based).
    let pleLayer: Int
    let pleEmbedDim: Int
    let pleConvKernelSize: Int
    /// The PLE depthwise conv is dilated by the n-gram size.
    let pleConvDilation: Int
    let ngramSize: Int
    let headsPerNgram: Int
    let ngramVocabSizeBase: Int
    let ngramSeed: Int
    /// Token whose occurrence starts a new n-gram segment (the text config's
    /// first EOS, `<|endoftext|>` for the production model).
    let ngramEosTokenID: Int
    /// Rows of each n-gram table: one prime per head, tables of 2-grams first.
    let ngramTableSizes: [Int]
    /// Hash multipliers, one per n-gram position (signed 64-bit values).
    let ngramMultipliers: [Int64]
    let indexerNumHeads: Int
    let indexerKVHeads: Int
    let indexerHeadDim: Int
    let indexerBudget: Int
    let indexerCompressRatio: Int
    /// Activation of the gated-DeltaNet output gate (`output_gate_type`).
    let gdnOutputGateActivation: String
    let rmsNormEps: Double

    /// Tables the PLE layer reads: `(ngramSize - 1) * headsPerNgram`.
    var ngramTableCount: Int { (ngramSize - 1) * headsPerNgram }
    /// Columns of one table row.
    var ngramTableDim: Int { pleEmbedDim / ngramTableCount }

    var manifestDictionary: [String: Any] {
        [
            "hcCount": hcCount,
            "hcLowrank": hcLowrank,
            "pleLayer": pleLayer,
            "pleEmbedDim": pleEmbedDim,
            "pleConvKernelSize": pleConvKernelSize,
            "pleConvDilation": pleConvDilation,
            "ngramSize": ngramSize,
            "headsPerNgram": headsPerNgram,
            "ngramVocabSizeBase": ngramVocabSizeBase,
            "ngramSeed": ngramSeed,
            "ngramEosTokenID": ngramEosTokenID,
            "ngramTableSizes": ngramTableSizes,
            "ngramMultipliers": ngramMultipliers,
            "indexerNumHeads": indexerNumHeads,
            "indexerKVHeads": indexerKVHeads,
            "indexerHeadDim": indexerHeadDim,
            "indexerBudget": indexerBudget,
            "indexerCompressRatio": indexerCompressRatio,
            "gdnOutputGateActivation": gdnOutputGateActivation,
            "rmsNormEps": rmsNormEps,
        ]
    }
}

/// N-gram hash constants of the Qwen4 PLE layer, as in Transformers'
/// `Qwen4MoeTextNGramEmbedding` (checked bit-exactly in Phase 0 against
/// `Scripts/qwen4/ngram_hash.py` and the original checkpoint).
enum Qwen4NGram {
    static let splitmixGamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    static let layerPrime: UInt64 = 10_007

    static func splitmix64(_ value: UInt64) -> UInt64 {
        var v = value &+ splitmixGamma
        v = (v ^ (v >> 30)) &* 0xBF58_476D_1CE4_E5B9
        v = (v ^ (v >> 27)) &* 0x94D0_49BB_1331_11EB
        return v ^ (v >> 31)
    }

    /// `2 * (splitmix64(base + gamma * (i + 1)) mod half) + 1` with
    /// `half = ((2^63 - 1) / vocab) / 2` and `base = seed + 10007 * pleIndex`.
    static func multipliers(vocabSize: Int, ngramSize: Int,
                            pleLayerIndex: Int = 0, seed: Int) -> [Int64] {
        let half = max(1, (UInt64(Int64.max) / UInt64(max(vocabSize, 1))) / 2)
        let base = UInt64(bitPattern: Int64(seed)) &+ layerPrime &* UInt64(pleLayerIndex)
        return (0..<ngramSize).map { i in
            let mixed = splitmix64(base &+ splitmixGamma &* UInt64(i + 1))
            return Int64(2 * (mixed % half) + 1)
        }
    }

    /// Table k has the (global k + 1)-th prime after `base - 1` as row count;
    /// global k counts the tables of earlier PLE layers.
    static func tableSizes(base: Int, tables: Int, pleLayerIndex: Int = 0) -> [Int] {
        var sizes: [Int] = []
        var p = base - 1
        for t in 0..<(pleLayerIndex * tables + tables) {
            p += 1
            while !isPrime(p) { p += 1 }
            if t >= pleLayerIndex * tables { sizes.append(p) }
        }
        return sizes
    }

    static func isPrime(_ v: Int) -> Bool {
        if v < 2 { return false }
        if v % 2 == 0 { return v == 2 }
        var d = 3
        while d * d <= v {
            if v % d == 0 { return false }
            d += 2
        }
        return true
    }
}

// MARK: - Qwen4 MoE (`model_type == "qwen4_moe"`)

extension ArchInfo {
    static func loadQwen4(configPath: String,
                          tc: [String: Any]) throws -> ArchInfo {
        func fail(_ detail: String) -> RepackError {
            RepackError.configJsonInvalid(path: configPath, detail: detail)
        }
        func i(_ k: String, in dict: [String: Any]? = nil) throws -> Int {
            let source = dict ?? tc
            guard let n = (source[k] as? Int) ?? (source[k] as? NSNumber)?.intValue else {
                throw fail("missing \(k)")
            }
            return n
        }
        func d(_ k: String, in dict: [String: Any]? = nil) throws -> Double {
            let source = dict ?? tc
            guard let n = (source[k] as? Double) ?? (source[k] as? NSNumber)?.doubleValue else {
                throw fail("missing \(k)")
            }
            return n
        }

        guard let layerTypes = tc["layer_types"] as? [String] else {
            throw fail("missing layer_types")
        }
        var mask: [UInt8] = []
        mask.reserveCapacity(layerTypes.count)
        for t in layerTypes {
            switch t {
            case "linear_attention": mask.append(2)
            // The checkpoint names its indexed attention layers "full_attention".
            case "full_attention", "indexed_attention": mask.append(1)
            default: throw fail("unknown layer_types entry \"\(t)\"")
            }
        }
        let numLayers = try i("num_hidden_layers")
        guard mask.count == numLayers else {
            throw fail("layer_types has \(mask.count) entries for \(numLayers) layers")
        }
        if let bias = tc["attention_bias"] as? Bool, bias {
            throw fail("attention biases are not supported")
        }
        let rope = (tc["rope_parameters"] as? [String: Any]) ?? [:]
        let theta = try d("rope_theta", in: rope)
        let prf = try d("partial_rotary_factor", in: rope)
        let headDim = try i("head_dim")
        let hidden = try i("hidden_size")
        let vocab = try i("vocab_size")

        guard let pleIDs = tc["ple_layer_ids"] as? [Int], pleIDs.count == 1,
              let pleID = pleIDs.first, (1...numLayers).contains(pleID) else {
            throw fail("ple_layer_ids must name exactly one layer (1-based)")
        }
        let eos: Int
        if let list = tc["eos_token_id"] as? [Int], let first = list.first {
            eos = first
        } else {
            eos = try i("eos_token_id")
        }
        let ngramSize = try i("ngram_size")
        let headsPerNgram = try i("heads_per_ngram")
        let pleEmbedDim = try i("ple_embed_dim")
        let tables = (ngramSize - 1) * headsPerNgram
        guard ngramSize >= 2, headsPerNgram >= 1, pleEmbedDim % tables == 0 else {
            throw fail("ple_embed_dim \(pleEmbedDim) does not split into \(tables) n-gram heads")
        }
        let base = try i("ngram_vocab_size_base")
        // `seed` is absent from the production config; the reference default is 1234.
        let seed = (tc["seed"] as? Int) ?? 1234
        let gateActivation = (tc["output_gate_type"] as? String)
            ?? (tc["hidden_act"] as? String) ?? "silu"

        let qwen4 = Qwen4ArchInfo(
            hcCount: try i("hc_count"),
            hcLowrank: try i("hc_lowrank"),
            pleLayer: pleID - 1,
            pleEmbedDim: pleEmbedDim,
            pleConvKernelSize: (tc["ple_conv_kernel_size"] as? Int) ?? 4,
            pleConvDilation: ngramSize,
            ngramSize: ngramSize,
            headsPerNgram: headsPerNgram,
            ngramVocabSizeBase: base,
            ngramSeed: seed,
            ngramEosTokenID: eos,
            ngramTableSizes: Qwen4NGram.tableSizes(base: base, tables: tables),
            ngramMultipliers: Qwen4NGram.multipliers(vocabSize: vocab, ngramSize: ngramSize,
                                                     seed: seed),
            indexerNumHeads: try i("indexer_n_heads"),
            indexerKVHeads: try i("indexer_kv_heads"),
            indexerHeadDim: try i("indexer_head_dim"),
            indexerBudget: try i("indexer_budget"),
            indexerCompressRatio: try i("indexer_compress_ratio"),
            gdnOutputGateActivation: gateActivation,
            rmsNormEps: try d("rms_norm_eps"))

        let arch = ArchInfo(
            hiddenSize: hidden,
            intermediateSize: try i("shared_expert_intermediate_size"),
            moeIntermediateSize: try i("moe_intermediate_size"),
            numHeads: try i("num_attention_heads"),
            numKVHeads: try i("num_key_value_heads"),
            numFullKVHeads: try i("num_key_value_heads"),
            headDim: headDim,
            fullHeadDim: headDim,
            vocabSize: vocab,
            slidingWindow: 0,
            finalLogitSoftcap: 0.0,
            ropeTheta: theta,
            fullRopeTheta: theta,
            partialRotaryFactor: prf,
            numLayers: numLayers,
            numExperts: try i("num_experts"),
            topKExperts: try i("num_experts_per_tok"),
            tieWordEmbeddings: (tc["tie_word_embeddings"] as? Bool) ?? false,
            attentionKEqV: false,
            fullAttentionLayerMask: mask,
            hiddenActivation: (tc["hidden_act"] as? String) ?? "silu",
            family: .qwen4,
            // q_proj always emits [query ; gate] per head.
            attnOutputGate: true,
            attentionScale: 1.0 / Double(headDim).squareRoot(),
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: true,
            ropeNeoxSubdim: true,
            linearNumKHeads: try i("linear_num_key_heads"),
            linearNumVHeads: try i("linear_num_value_heads"),
            linearKeyHeadDim: try i("linear_key_head_dim"),
            linearValueHeadDim: try i("linear_value_head_dim"),
            linearConvKernelSize: try i("linear_conv_kernel_dim"),
            qwen4: qwen4)
        try crossCheckProductionQwen4(arch, configPath: configPath)
        return arch
    }

    /// Pinned Qwen4-35B-A3B baseline (mirrors the runtime's
    /// `ArchConfig.qwen4_35B_A3B`). A config with the production shape
    /// (hidden 2048, 40 layers) must agree on every field; toy/synthetic
    /// configs are exempt.
    static let productionQwen4: ArchInfo = {
        var mask = [UInt8](repeating: 2, count: 40)
        for i in stride(from: 3, to: 40, by: 4) { mask[i] = 1 }
        return ArchInfo(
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
            fullAttentionLayerMask: mask,
            hiddenActivation: "silu",
            family: .qwen4,
            attnOutputGate: true,
            attentionScale: 0.0625,
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: true,
            ropeNeoxSubdim: true,
            linearNumKHeads: 16,
            linearNumVHeads: 32,
            linearKeyHeadDim: 128,
            linearValueHeadDim: 128,
            linearConvKernelSize: 4,
            qwen4: Qwen4ArchInfo(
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
                rmsNormEps: 1e-6))
    }()

    private static func crossCheckProductionQwen4(_ a: ArchInfo,
                                                  configPath: String) throws {
        guard a.hiddenSize == 2048, a.numLayers == 40 else { return }
        guard a == productionQwen4 else {
            throw RepackError.configJsonInvalid(
                path: configPath,
                detail: "qwen4_moe config does not match the pinned "
                    + "Qwen4-35B-A3B architecture baseline")
        }
    }
}
