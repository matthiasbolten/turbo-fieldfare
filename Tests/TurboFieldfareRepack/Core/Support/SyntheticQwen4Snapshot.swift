import Foundation

// MARK: - Qwen4 variant

extension SyntheticSnapshot {

    /// Tiny `qwen4_moe`-shaped architecture in the MLX pack's tensor naming
    /// (`model.*`, bare `lm_head.*`). Layers 0-2 are gated-DeltaNet, layer 3
    /// is indexed attention; the PLE n-gram tables sit on layer 1
    /// (`ple_layer_ids: [2]`, 1-based). Four tables of 64 columns, with the
    /// primes after 101 as row counts.
    struct Qwen4Arch {
        let hidden = 128
        let vocab = 256
        let numLayers = 4
        let layerTypes = ["linear_attention", "linear_attention",
                          "linear_attention", "full_attention"]
        let numHeads = 2
        let numKVHeads = 1
        let headDim = 64
        let linearNumKHeads = 2
        let linearNumVHeads = 4
        let linearKeyHeadDim = 32
        let linearValueHeadDim = 32
        let linearConvKernelSize = 4
        let numExperts = 4
        let topK = 2
        let moeIntermediate = 64
        let sharedIntermediate = 64
        let groupSize = 64
        let hcCount = 4
        let hcLowrank = 64
        let pleLayer = 1
        let pleEmbedDim = 256
        let ngramSize = 3
        let headsPerNgram = 2
        let ngramVocabSizeBase = 101
        let tableSizes = [101, 103, 107, 109]
        let indexerHeads = 2
        let indexerKVHeads = 1
        let indexerHeadDim = 64

        var streams: Int { hcCount * hidden }
        var tableCount: Int { (ngramSize - 1) * headsPerNgram }
        var tableDim: Int { pleEmbedDim / tableCount }
        var qkvDim: Int {
            2 * linearNumKHeads * linearKeyHeadDim + linearNumVHeads * linearValueHeadDim
        }
        var valueDim: Int { linearNumVHeads * linearValueHeadDim }
    }

    static func qwen4TextConfig(_ arch: Qwen4Arch = Qwen4Arch()) -> [String: Any] {
        [
            "model_type": "qwen4_moe_text",
            "hidden_size": arch.hidden,
            "num_hidden_layers": arch.numLayers,
            "layer_types": arch.layerTypes,
            "vocab_size": arch.vocab,
            "num_attention_heads": arch.numHeads,
            "num_key_value_heads": arch.numKVHeads,
            "head_dim": arch.headDim,
            "linear_num_key_heads": arch.linearNumKHeads,
            "linear_num_value_heads": arch.linearNumVHeads,
            "linear_key_head_dim": arch.linearKeyHeadDim,
            "linear_value_head_dim": arch.linearValueHeadDim,
            "linear_conv_kernel_dim": arch.linearConvKernelSize,
            "num_experts": arch.numExperts,
            "num_experts_per_tok": arch.topK,
            "moe_intermediate_size": arch.moeIntermediate,
            "shared_expert_intermediate_size": arch.sharedIntermediate,
            "hc_count": arch.hcCount,
            "hc_lowrank": arch.hcLowrank,
            "ple_layer_ids": [arch.pleLayer + 1],
            "ple_embed_dim": arch.pleEmbedDim,
            "ple_conv_kernel_size": 4,
            "ngram_size": arch.ngramSize,
            "heads_per_ngram": arch.headsPerNgram,
            "ngram_vocab_size_base": arch.ngramVocabSizeBase,
            "indexer_n_heads": arch.indexerHeads,
            "indexer_kv_heads": arch.indexerKVHeads,
            "indexer_head_dim": arch.indexerHeadDim,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "output_gate_type": "sigmoid",
            "eos_token_id": 1,
            "attention_bias": false,
            "rope_parameters": [
                "rope_theta": 10_000_000.0,
                "rope_type": "default",
                "partial_rotary_factor": 0.25,
            ],
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
        ]
    }

    /// `omitPLETable` drops one n-gram table; `pleTableRows` overrides the
    /// row count of table 0 (to test the prime check); `pleTableBits` sets
    /// the width of every table, with the matching config overrides.
    static func buildQwen4(at dir: String,
                           seed: UInt64 = 0x0A4E_4000_5EED_0001,
                           omitPLETable: Int? = nil,
                           pleTableRows: Int? = nil,
                           pleTableBits: Int = 4) throws -> Snapshot {
        try? FileManager.default.removeItem(atPath: dir)
        try FileManager.default.createDirectory(atPath: dir,
                                                withIntermediateDirectories: true)
        let arch = Qwen4Arch()
        var rng = SplitMix64(seed: seed)
        var tensors: [(String, String, [Int], [UInt8])] = []

        func quantized(_ name: String, _ outer: [Int], _ columns: Int, bits: Int = 4) {
            appendQuantizedWeight(name: name, outerShape: outer, innerLogical: columns,
                                  bits: bits, groupSize: arch.groupSize,
                                  into: &tensors, rng: &rng)
        }
        func bf16(_ name: String, _ shape: [Int]) {
            appendUnquantizedBF16(name: name, shape: shape, into: &tensors, rng: &rng)
        }
        func hyperConnection(_ p: String, inject: Bool) {
            bf16("\(p).hc_norm.weight", [arch.streams])
            quantized("\(p).input_mix_weight_down",
                      [arch.hcLowrank + (inject ? arch.hcCount : 0)], arch.streams)
            quantized("\(p).input_mix_weight_up", [arch.streams], arch.hcLowrank)
        }

        quantized("model.embed_tokens", [arch.vocab], arch.hidden)
        for layer in 0..<arch.numLayers {
            let p = "model.layers.\(layer)"
            hyperConnection("\(p).attn_hyper_connection", inject: true)
            if layer == arch.pleLayer {
                for k in 0..<arch.tableCount where k != omitPLETable {
                    let rows = k == 0 ? (pleTableRows ?? arch.tableSizes[k]) : arch.tableSizes[k]
                    quantized("\(p).ple.ple_embedding.ngram_embedding.\(k)", [rows], arch.tableDim,
                              bits: pleTableBits)
                }
                bf16("\(p).ple.conv1d.weight", [arch.streams, 4, 1])
                quantized("\(p).ple.key_proj", [arch.streams], arch.pleEmbedDim)
                quantized("\(p).ple.value_proj", [arch.hidden], arch.pleEmbedDim)
                for n in ["norm_conv", "norm_key", "norm_query"] {
                    bf16("\(p).ple.\(n).weight", [arch.streams])
                }
            }
            if arch.layerTypes[layer] == "full_attention" {
                let a = "\(p).self_attn"
                quantized("\(a).q_proj", [2 * arch.numHeads * arch.headDim], arch.hidden)
                quantized("\(a).k_proj", [arch.numKVHeads * arch.headDim], arch.hidden)
                quantized("\(a).v_proj", [arch.numKVHeads * arch.headDim], arch.hidden)
                quantized("\(a).o_proj", [arch.hidden], arch.numHeads * arch.headDim)
                bf16("\(a).q_norm.weight", [arch.headDim])
                bf16("\(a).k_norm.weight", [arch.headDim])
                quantized("\(a).indexer.index_qk_proj",
                          [(arch.indexerHeads + arch.indexerKVHeads) * arch.indexerHeadDim],
                          arch.hidden)
                bf16("\(a).indexer.q_layernorm.weight", [arch.indexerHeadDim])
                bf16("\(a).indexer.k_layernorm.weight", [arch.indexerHeadDim])
            } else {
                let a = "\(p).linear_attn"
                quantized("\(a).in_proj_qkv", [arch.qkvDim], arch.hidden)
                quantized("\(a).in_proj_z", [arch.valueDim], arch.hidden)
                quantized("\(a).in_proj_a", [arch.linearNumVHeads], arch.hidden)
                quantized("\(a).in_proj_b", [arch.linearNumVHeads], arch.hidden)
                bf16("\(a).conv1d.weight", [arch.qkvDim, arch.linearConvKernelSize, 1])
                bf16("\(a).A_log", [arch.linearNumVHeads])
                bf16("\(a).dt_bias", [arch.linearNumVHeads])
                bf16("\(a).norm.weight", [arch.linearValueHeadDim])
                quantized("\(a).out_proj", [arch.hidden], arch.valueDim)
            }
            hyperConnection("\(p).mlp_hyper_connection", inject: true)
            // BF16 router, 4-bit shared expert and its gate.
            bf16("\(p).mlp.gate.weight", [arch.numExperts, arch.hidden])
            quantized("\(p).mlp.shared_expert_gate", [1], arch.hidden)
            quantized("\(p).mlp.shared_expert.gate_proj", [arch.sharedIntermediate], arch.hidden)
            quantized("\(p).mlp.shared_expert.up_proj", [arch.sharedIntermediate], arch.hidden)
            quantized("\(p).mlp.shared_expert.down_proj", [arch.hidden], arch.sharedIntermediate)
            quantized("\(p).mlp.switch_mlp.gate_proj",
                      [arch.numExperts, arch.moeIntermediate], arch.hidden)
            quantized("\(p).mlp.switch_mlp.up_proj",
                      [arch.numExperts, arch.moeIntermediate], arch.hidden)
            quantized("\(p).mlp.switch_mlp.down_proj",
                      [arch.numExperts, arch.hidden], arch.moeIntermediate)
        }
        hyperConnection("model.hyper_connection_mixer", inject: false)
        quantized("lm_head", [arch.vocab], arch.hidden)
        // Vision tower: in the checkpoint, never installed.
        bf16("vision_tower.blocks.0.norm1.weight", [arch.hidden])

        let shardName = "model-00001-of-00001.safetensors"
        let shardPath = (dir as NSString).appendingPathComponent(shardName)
        try writeShard(path: shardPath, tensors: tensors)

        var quant: [String: Any] = ["bits": 4, "group_size": arch.groupSize, "mode": "affine"]
        if pleTableBits != 4 {
            for k in 0..<arch.tableCount {
                quant["model.layers.\(arch.pleLayer).ple.ple_embedding.ngram_embedding.\(k)"] =
                    ["bits": pleTableBits, "group_size": arch.groupSize]
            }
        }
        let config: [String: Any] = [
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "eos_token_id": [2, 1],
            "quantization": quant,
            "quantization_config": quant,
            "text_config": qwen4TextConfig(arch),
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
}
