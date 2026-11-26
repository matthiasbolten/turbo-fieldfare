import Foundation

// MARK: - Inkling 2 variant

extension SyntheticSnapshot {

    /// Tiny `inkling2_loop`-shaped architecture in mlx-lm's tensor naming
    /// (`model.language_model.*`, bare `lm_head.*`). Layers 0, 1 and 3 are
    /// sliding-window, layer 2 is global; the core `1..<3` runs twice. Routed
    /// experts are NVFP4 in layers 0-2 and MXFP8 in layer 3, as in the real
    /// checkpoint's split.
    struct InklingArch {
        let hidden = 128
        let intermediate = 64        // per-expert FFN width
        let numHeads = 2
        let numKVHeads = 1
        let headDim = 64
        let vocab = 256
        let unpaddedVocab = 250
        let numLayers = 4
        let localLayerIDs = [0, 1, 3]
        let numExperts = 2
        let topK = 2
        let groupSize = 64
        let dRel = 8
        let relExtent = 32
        let slidingWindow = 32
        let sconvKernel = 4
        let gateRank = 16
        let coreStart = 1
        let coreEnd = 3
        let passes = 2
        let mxfp8Layers: Set<Int> = [3]

        var kvDim: Int { numKVHeads * headDim }
        var qDim: Int { numHeads * headDim }
        func isLocal(_ layer: Int) -> Bool { localLayerIDs.contains(layer) }
        func isCore(_ layer: Int) -> Bool { (coreStart..<coreEnd).contains(layer) }
    }

    /// `text_config` for the toy architecture, with every key the installer
    /// reads. `mutate` lets tests corrupt individual fields.
    static func inklingTextConfig(_ arch: InklingArch = InklingArch()) -> [String: Any] {
        [
            "model_type": "inkling2_loop_text",
            "hidden_size": arch.hidden,
            "num_hidden_layers": arch.numLayers,
            "vocab_size": arch.vocab,
            "unpadded_vocab_size": arch.unpaddedVocab,
            "num_attention_heads": arch.numHeads,
            "num_key_value_heads": arch.numKVHeads,
            "head_dim": arch.headDim,
            "swa_num_attention_heads": arch.numHeads,
            "swa_num_key_value_heads": arch.numKVHeads,
            "swa_head_dim": arch.headDim,
            "sliding_window_size": arch.slidingWindow,
            "d_rel": arch.dRel,
            "rel_extent": arch.relExtent,
            "q_bias": false,
            "o_bias": false,
            "log_scaling_n_floor": 64,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "use_value_norm_no_gamma": true,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": arch.localLayerIDs,
            "sconv_kernel_size": arch.sconvKernel,
            "final_logit_softcapping": 30.0,
            "n_layers_per_attn_res_block": 2,
            "attn_res_normalize_values": true,
            "n_routed_experts": arch.numExperts,
            "num_experts_per_tok": arch.topK,
            "n_shared_experts": 0,
            "intermediate_size": arch.intermediate,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": true,
            "loop_config": [
                "core_start": arch.coreStart,
                "core_end": arch.coreEnd,
                "num_passes": arch.passes,
                "gate_rank": arch.gateRank,
                "is_varloop": false,
            ],
        ]
    }

    static func buildInkling(at dir: String,
                             seed: UInt64 = 0x1A4C_1167_2A11_0F00,
                             omitGlobalScaleInLayer: Int? = nil) throws -> Snapshot {
        try? FileManager.default.removeItem(atPath: dir)
        try FileManager.default.createDirectory(atPath: dir,
                                                withIntermediateDirectories: true)
        let arch = InklingArch()
        var rng = SplitMix64(seed: seed)
        var tensors: [(String, String, [Int], [UInt8])] = []
        let root = "model.language_model"

        func quantized(_ name: String, rows: Int, columns: Int) {
            appendQuantizedWeight(name: name, outerShape: [rows], innerLogical: columns,
                                  bits: 4, groupSize: arch.groupSize,
                                  into: &tensors, rng: &rng)
        }
        func bf16(_ name: String, _ shape: [Int]) {
            appendUnquantizedBF16(name: name, shape: shape, into: &tensors, rng: &rng)
        }
        func f32(_ name: String, _ shape: [Int]) {
            appendRaw(name: name, dtype: "F32", shape: shape, elementBytes: 4,
                      into: &tensors, rng: &rng)
        }

        quantized("\(root).embed_tokens", rows: arch.vocab, columns: arch.hidden)
        bf16("\(root).embed_norm.weight", [arch.hidden])

        for layer in 0..<arch.numLayers {
            let p = "\(root).layers.\(layer)"
            let local = arch.isLocal(layer)
            if local {
                bf16("\(p).input_layernorm.weight", [arch.hidden])
            } else {
                for n in ["q", "k", "v"] { bf16("\(p).\(n)_input_layernorm.weight", [arch.hidden]) }
            }
            if layer > 0 {
                f32("\(p).attention_input.query", local ? [arch.hidden] : [3, arch.hidden])
            }
            if arch.isCore(layer) {
                for gate in ["q", "k", "v", "mlp"] {
                    bf16("\(p).\(gate)_message_gate.down_proj.weight", [arch.gateRank, 2 * arch.hidden])
                    f32("\(p).\(gate)_message_gate.forget_gate_proj.weight", [arch.hidden, arch.gateRank])
                    f32("\(p).\(gate)_message_gate.message_gate_proj.weight", [arch.hidden, arch.gateRank])
                }
            }
            let a = "\(p).self_attn"
            quantized("\(a).q_proj", rows: arch.qDim, columns: arch.hidden)
            quantized("\(a).k_proj", rows: arch.kvDim, columns: arch.hidden)
            quantized("\(a).v_proj", rows: arch.kvDim, columns: arch.hidden)
            quantized("\(a).r_proj", rows: arch.numHeads * arch.dRel, columns: arch.hidden)
            quantized("\(a).gate_proj", rows: arch.qDim, columns: arch.hidden)
            quantized("\(a).sink_proj", rows: arch.numHeads, columns: arch.hidden)
            quantized("\(a).o_proj", rows: arch.hidden, columns: arch.qDim)
            bf16("\(a).q_l2_clip.scale", [arch.numHeads, arch.headDim])
            bf16("\(a).rel_l2_clip.scale", [arch.numHeads, arch.dRel])
            bf16("\(a).rel_logits_proj.proj",
                 [arch.dRel, local ? arch.slidingWindow : arch.relExtent])
            for conv in ["k_sconv", "v_sconv"] {
                if local {
                    bf16("\(a).\(conv).conv1d.weight", [arch.kvDim, arch.sconvKernel, 1])
                } else {
                    bf16("\(a).\(conv).static_weight", [arch.sconvKernel, arch.kvDim])
                    quantized("\(a).\(conv).weight_proj",
                              rows: arch.numKVHeads * arch.sconvKernel, columns: arch.hidden)
                }
            }
            bf16("\(p).post_attention_convolution.conv1d.weight", [arch.hidden, arch.sconvKernel, 1])
            f32("\(p).mlp_input.query", [arch.hidden])
            bf16("\(p).post_attention_layernorm.weight", [arch.hidden])
            f32("\(p).mlp.gate.weight", [arch.numExperts, arch.hidden])
            f32("\(p).mlp.gate.e_score_correction_bias", [arch.numExperts])
            appendMicroscaledExperts(
                prefix: "\(p).mlp.experts", arch: arch,
                mxfp8: arch.mxfp8Layers.contains(layer),
                includeGlobalScale: omitGlobalScaleInLayer != layer,
                into: &tensors, rng: &rng)
            bf16("\(p).post_mlp_convolution.conv1d.weight", [arch.hidden, arch.sconvKernel, 1])
        }
        // Vision tower: present in the checkpoint between text tensors, never
        // installed (and never downloaded).
        bf16("model.vision_tower.embeddings.patch_embedding.weight", [arch.hidden, arch.hidden])
        bf16("model.vision_tower.layers.0.ln_1.weight", [arch.hidden])
        f32("\(root).final_input.query", [arch.hidden])
        f32("\(root).message_input.query", [arch.coreEnd - arch.coreStart, 4, arch.hidden])
        bf16("\(root).norm.weight", [arch.hidden])
        quantized("lm_head", rows: arch.vocab, columns: arch.hidden)


        let shardName = "model-00001-of-00001.safetensors"
        let shardPath = (dir as NSString).appendingPathComponent(shardName)
        try writeShard(path: shardPath, tensors: tensors)

        let quant: [String: Any] = ["bits": 4, "group_size": arch.groupSize, "mode": "affine"]
        let config: [String: Any] = [
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 200006,
            "quantization": quant,
            "quantization_config": quant,
            "text_config": inklingTextConfig(arch),
            "vision_config": ["model_type": "inkling2_vision", "hidden_size": arch.hidden],
        ]
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: (dir as NSString).appendingPathComponent("config.json")))

        var weightMap: [String: String] = [:]
        for (name, _, _, _) in tensors { weightMap[name] = shardName }
        let index: [String: Any] = ["metadata": ["format": "mlx"], "weight_map": weightMap]
        try JSONSerialization.data(withJSONObject: index, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath:
                (dir as NSString).appendingPathComponent("model.safetensors.index.json")))
        return Snapshot(shardPath: shardPath)
    }

    /// Stacked `[E, rows, packed]` expert tensors. NVFP4: U32 words hold 8
    /// E2M1 values, one U8 E4M3 scale per 16, plus `[E]` F32 global scales.
    /// MXFP8: U32 words hold 4 E4M3 values, one U8 E8M0 scale per 32.
    static func appendMicroscaledExperts(prefix: String,
                                         arch: InklingArch,
                                         mxfp8: Bool,
                                         includeGlobalScale: Bool,
                                         into tensors: inout [(String, String, [Int], [UInt8])],
                                         rng: inout SplitMix64) {
        let valuesPerWord = mxfp8 ? 4 : 8
        let group = mxfp8 ? 32 : 16
        let projections: [(String, Int, Int)] = [
            ("gate_up_proj", 2 * arch.intermediate, arch.hidden),
            ("down_proj", arch.hidden, arch.intermediate),
        ]
        for (name, rows, columns) in projections {
            let base = "\(prefix).\(name)"
            appendRaw(name: base + ".weight", dtype: "U32",
                      shape: [arch.numExperts, rows, columns / valuesPerWord],
                      elementBytes: 4, into: &tensors, rng: &rng)
            appendRaw(name: base + ".scales", dtype: "U8",
                      shape: [arch.numExperts, rows, columns / group],
                      elementBytes: 1, into: &tensors, rng: &rng)
            if !mxfp8 && includeGlobalScale {
                appendRaw(name: base + ".global_scale", dtype: "F32",
                          shape: [arch.numExperts], elementBytes: 4,
                          into: &tensors, rng: &rng)
            }
        }
    }

    static func appendRaw(name: String, dtype: String, shape: [Int], elementBytes: Int,
                          into tensors: inout [(String, String, [Int], [UInt8])],
                          rng: inout SplitMix64) {
        var bytes = [UInt8](repeating: 0, count: shape.reduce(1, *) * elementBytes)
        for i in 0..<bytes.count { bytes[i] = UInt8(rng.next() & 0xFF) }
        tensors.append((name, dtype, shape, bytes))
    }
}
