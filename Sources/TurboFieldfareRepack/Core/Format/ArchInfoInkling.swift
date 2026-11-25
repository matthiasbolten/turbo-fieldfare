import Foundation

// MARK: - Inkling 2 (`model_type == "inkling2_loop"`)

extension ArchInfo {
    /// Activation tag recorded for Inkling's softcapped SwiGLU experts.
    static let inklingHiddenActivation = "silu_softcapped"

    static func loadInkling2(configPath: String,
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
        func d(_ k: String) throws -> Double {
            guard let n = (tc[k] as? Double) ?? (tc[k] as? NSNumber)?.doubleValue else {
                throw fail("missing \(k)")
            }
            return n
        }
        func b(_ k: String, default value: Bool? = nil) throws -> Bool {
            if let v = tc[k] as? Bool { return v }
            if let value { return value }
            throw fail("missing \(k)")
        }

        // Features the runtime does not implement are rejected up front.
        if let shared = (tc["n_shared_experts"] as? Int), shared != 0 {
            throw fail("n_shared_experts \(shared) is not supported")
        }
        if try b("q_bias", default: false) || b("o_bias", default: false) {
            throw fail("attention q/o biases are not supported")
        }
        guard let loop = tc["loop_config"] as? [String: Any] else {
            throw fail("missing loop_config")
        }
        if (loop["is_varloop"] as? Bool) == true {
            throw fail("variable loop counts (is_varloop) are not supported")
        }

        let numLayers = try i("num_hidden_layers")
        guard let localIDs = tc["local_layer_ids"] as? [Int] else {
            throw fail("missing local_layer_ids")
        }
        guard localIDs.allSatisfy({ (0..<numLayers).contains($0) }) else {
            throw fail("local_layer_ids out of range")
        }
        let local = Set(localIDs)
        let mask = (0..<numLayers).map { UInt8(local.contains($0) ? 0 : 1) }

        let coreStart = try i("core_start", in: loop)
        let coreEnd = try i("core_end", in: loop)
        let passes = try i("num_passes", in: loop)
        guard 0 <= coreStart, coreStart < coreEnd, coreEnd <= numLayers, passes >= 1 else {
            throw fail("loop_config core [\(coreStart), \(coreEnd)) x \(passes) is invalid")
        }

        let headDim = try i("head_dim")
        let swaHeadDim = try i("swa_head_dim")
        let inkling = InklingArchInfo(
            unpaddedVocabSize: try i("unpadded_vocab_size"),
            fullNumHeads: try i("num_attention_heads"),
            dRel: try i("d_rel"),
            relExtent: try i("rel_extent"),
            logScalingNFloor: try i("log_scaling_n_floor"),
            logScalingAlpha: try d("log_scaling_alpha"),
            rmsNormEps: try d("rms_norm_eps"),
            qkL2ClipThreshold: try d("qk_l2_clip_threshold"),
            relL2ClipThreshold: try d("rel_l2_clip_threshold"),
            valueNormNoGamma: try b("use_value_norm_no_gamma"),
            sconvKernelSize: try i("sconv_kernel_size"),
            attnResBlockSize: try i("n_layers_per_attn_res_block"),
            attnResNormalizeValues: try b("attn_res_normalize_values"),
            mlpGateSoftcap: try d("mlp_gate_softcap"),
            mlpUpSoftcap: try d("mlp_up_softcap"),
            routeScale: try d("route_scale"),
            routerGateBias: try b("use_gate_bias"),
            loopCoreStart: coreStart,
            loopCoreEnd: coreEnd,
            loopNumPasses: passes,
            loopGateRank: try i("gate_rank", in: loop))

        let arch = ArchInfo(
            hiddenSize: try i("hidden_size"),
            intermediateSize: 0,
            moeIntermediateSize: try i("intermediate_size"),
            numHeads: try i("swa_num_attention_heads"),
            numKVHeads: try i("swa_num_key_value_heads"),
            numFullKVHeads: try i("num_key_value_heads"),
            headDim: swaHeadDim,
            fullHeadDim: headDim,
            vocabSize: try i("vocab_size"),
            slidingWindow: try i("sliding_window_size"),
            finalLogitSoftcap: try d("final_logit_softcapping"),
            ropeTheta: 0,
            fullRopeTheta: 0,
            partialRotaryFactor: 0,
            numLayers: numLayers,
            numExperts: try i("n_routed_experts"),
            topKExperts: try i("num_experts_per_tok"),
            tieWordEmbeddings: try b("tie_word_embeddings", default: false),
            attentionKEqV: false,
            fullAttentionLayerMask: mask,
            hiddenActivation: inklingHiddenActivation,
            family: .inkling2,
            attnOutputGate: true,
            attentionScale: 1.0 / Double(headDim).squareRoot(),
            embeddingScaledBySqrtHidden: false,
            routerScaled: false,
            ffnSandwichNorms: false,
            sharedExpertGated: false,
            ropeNeoxSubdim: false,
            linearNumKHeads: 0,
            linearNumVHeads: 0,
            linearKeyHeadDim: 0,
            linearValueHeadDim: 0,
            linearConvKernelSize: 0,
            inkling: inkling)
        try crossCheckProductionInkling2(arch, configPath: configPath)
        return arch
    }

    /// Pinned Inkling 2 Mini baseline (mirrors the runtime's
    /// `ArchConfig.inkling2Mini`). A config with the production shape
    /// (hidden 2304, 24 layers) must agree on every field; toy/synthetic
    /// configs are exempt.
    static let productionInkling2 = ArchInfo(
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
        hiddenActivation: inklingHiddenActivation,
        family: .inkling2,
        attnOutputGate: true,
        attentionScale: 1.0 / Double(128).squareRoot(),
        embeddingScaledBySqrtHidden: false,
        routerScaled: false,
        ffnSandwichNorms: false,
        sharedExpertGated: false,
        ropeNeoxSubdim: false,
        linearNumKHeads: 0,
        linearNumVHeads: 0,
        linearKeyHeadDim: 0,
        linearValueHeadDim: 0,
        linearConvKernelSize: 0,
        inkling: InklingArchInfo(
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
            loopGateRank: 64))

    private static func crossCheckProductionInkling2(_ a: ArchInfo,
                                                     configPath: String) throws {
        guard a.hiddenSize == 2304, a.numLayers == 24 else { return }
        guard a == productionInkling2 else {
            throw RepackError.configJsonInvalid(
                path: configPath,
                detail: "inkling2_loop config does not match the pinned "
                    + "Inkling 2 Mini architecture baseline")
        }
    }
}
