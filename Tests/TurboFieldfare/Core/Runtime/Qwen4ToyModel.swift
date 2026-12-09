import Foundation
@testable import TurboFieldfare
@testable import TurboFieldfareRepackCore

/// A tiny Qwen4 checkpoint in mlx-lm's pack naming (`model.*`, bare
/// `lm_head.*`), repacked into a `.gturbo` by the production planner, plus
/// the values the GPU reads (4-bit tensors dequantized, BF16 rounded) for
/// the CPU reference. It has every mechanism of the real model:
/// hyper-connections, PLE tables in `ple.bin`, sigmoid-gated GDN, gated
/// attention, BF16 router, gated shared expert and streamed routed experts
/// at top-8, at sizes the decode kernels accept.
struct Qwen4Toy {
    static let hidden = 128, streams = 4, rank = 64
    static let vocab = 256, layers = 4, experts = 16, topK = 8
    static let moeIntermediate = 128, sharedIntermediate = 128
    static let heads = 4, kvHeads = 2, headDim = 64
    static let linearKHeads = 2, linearVHeads = 4, linearHeadDim = 32
    static let pleLayer = 1, pleEmbedDim = 256
    static let tableSizes = [101, 103, 107, 109]
    static let layerTypes = ["linear_attention", "linear_attention", "full_attention", "full_attention"]
    static let budget = 64

    /// Values by resident name (row-major `[out, in]` for projections).
    var weights: [String: [Float]] = [:]
    /// `[layer][expert]` gate, up, down (dequantized).
    var expertWeights: [[(gate: [Float], up: [Float], down: [Float])]] = []
    /// `[table][row * tableDim]` (dequantized).
    var tables: [[Float]] = []
    var root: URL
    var model: URL { root.appendingPathComponent("toy.gturbo", isDirectory: true) }
    /// The architecture as the installer wrote it.
    var arch: ArchConfig!

    static func arch(qwen4: Qwen4Config) -> ArchConfig {
        ArchConfig(
            hiddenSize: hidden, intermediateSize: sharedIntermediate, moeIntermediateSize: moeIntermediate,
            numHeads: heads, numKVHeads: kvHeads, numFullKVHeads: kvHeads,
            headDim: headDim, fullHeadDim: headDim, vocabSize: vocab, slidingWindow: 0,
            finalLogitSoftcap: 0, ropeTheta: 10_000_000, fullRopeTheta: 10_000_000,
            partialRotaryFactor: 0.25, numLayers: layers, numExperts: experts, topKExperts: topK,
            tieWordEmbeddings: false, attentionKEqV: false,
            fullAttentionLayerMask: layerTypes.map { $0 == "full_attention" ? 1 : 2 },
            hiddenActivation: "silu", family: .qwen4, attnOutputGate: true,
            attentionScale: 1 / Double(headDim).squareRoot(), embeddingScaledBySqrtHidden: false,
            routerScaled: false, ffnSandwichNorms: false, sharedExpertGated: true, ropeNeoxSubdim: true,
            linearAttention: LinearAttentionConfig(numKHeads: linearKHeads, numVHeads: linearVHeads,
                                                   keyHeadDim: linearHeadDim, valueHeadDim: linearHeadDim,
                                                   convKernelSize: 4),
            qwen4: qwen4)
    }

    // MARK: - Build

    static func build(seed: UInt64) throws -> Qwen4Toy {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-toy-\(UUID().uuidString)", isDirectory: true)
        var toy = Qwen4Toy(root: root)
        let snapshot = root.appendingPathComponent("snapshot", isDirectory: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)

        var rng = SeededRandom(seed: seed)
        let D = hidden, S = streams, R = rank, hc = S * D
        let qDim = heads * headDim, kvDim = kvHeads * headDim
        let qkvDim = 2 * linearKHeads * linearHeadDim + linearVHeads * linearHeadDim
        let valueDim = linearVHeads * linearHeadDim
        let tableDim = pleEmbedDim / tableSizes.count
        var tensors: [(String, String, [Int], [UInt8])] = []
        func le16(_ values: [UInt16]) -> [UInt8] { values.flatMap { [UInt8($0 & 0xFF), UInt8($0 >> 8)] } }
        func resident(_ name: String) -> String {
            name == "lm_head" ? "language_model.lm_head.weight" : "language_model." + name
        }

        /// MLX affine 4-bit `[outer..., rows, cols]`; returns the dequantized
        /// matrix per outer index.
        @discardableResult
        func q4(_ name: String, outer: Int = 1, rows: Int, cols: Int, scale: Float? = nil) -> [[Float]] {
            let s = scale ?? 1 / Float(cols).squareRoot()
            var packed: [UInt8] = [], scales: [UInt16] = [], biases: [UInt16] = []
            var matrices: [[Float]] = []
            for _ in 0..<outer {
                var m: [Float] = []
                for _ in 0..<rows {
                    let row = (0..<cols).map { _ in Float.random(in: -s...s, using: &rng) }
                    let qr = Quantization.quantizeInt4Affine(row)
                    m += Quantization.dequantizeInt4Affine(qr, n: cols)
                    packed += qr.packed; scales += qr.scales; biases += qr.biases
                }
                matrices.append(m)
            }
            let lead = outer == 1 ? [rows] : [outer, rows]
            tensors.append((name + ".weight", "U32", lead + [cols / 8], packed))
            tensors.append((name + ".scales", "BF16", lead + [cols / 64], le16(scales)))
            tensors.append((name + ".biases", "BF16", lead + [cols / 64], le16(biases)))
            if outer == 1 { toy.weights[name == "lm_head" ? resident(name) : resident(name + ".weight")] = matrices[0] }
            return matrices
        }
        func bf16(_ name: String, _ shape: [Int], _ range: ClosedRange<Float>) {
            let bits = (0..<shape.reduce(1, *)).map { _ in
                Quantization.bf16Bits(Float.random(in: range, using: &rng))
            }
            toy.weights[resident(name)] = bits.map(Quantization.bf16ToFloat)
            tensors.append((name, "BF16", shape, le16(bits)))
        }
        func norm(_ name: String, _ count: Int) { bf16(name, [count], 0.8...1.2) }
        func hyper(_ p: String, inject: Bool) {
            norm(p + ".hc_norm.weight", hc)
            q4(p + ".input_mix_weight_down", rows: R + (inject ? S : 0), cols: hc, scale: 0.2)
            q4(p + ".input_mix_weight_up", rows: hc, cols: R, scale: 0.3)
        }

        q4("model.embed_tokens", rows: vocab, cols: D, scale: 1)
        for L in 0..<layers {
            let p = "model.layers.\(L)"
            hyper(p + ".attn_hyper_connection", inject: true)
            if L == pleLayer {
                for (k, rows) in tableSizes.enumerated() {
                    let m = q4("\(p).ple.ple_embedding.ngram_embedding.\(k)", rows: rows, cols: tableDim, scale: 1)
                    toy.tables.append(m[0])
                }
                bf16(p + ".ple.conv1d.weight", [hc, 4, 1], -0.5...0.5)
                q4(p + ".ple.key_proj", rows: hc, cols: pleEmbedDim)
                q4(p + ".ple.value_proj", rows: D, cols: pleEmbedDim)
                for n in ["norm_conv", "norm_key", "norm_query"] { norm(p + ".ple.\(n).weight", hc) }
            }
            if layerTypes[L] == "full_attention" {
                let a = p + ".self_attn"
                q4(a + ".q_proj", rows: 2 * qDim, cols: D)
                q4(a + ".k_proj", rows: kvDim, cols: D)
                q4(a + ".v_proj", rows: kvDim, cols: D)
                q4(a + ".o_proj", rows: D, cols: qDim)
                norm(a + ".q_norm.weight", headDim)
                norm(a + ".k_norm.weight", headDim)
                q4(a + ".indexer.index_qk_proj", rows: 3 * 64, cols: D)
                norm(a + ".indexer.q_layernorm.weight", 64)
                norm(a + ".indexer.k_layernorm.weight", 64)
            } else {
                let a = p + ".linear_attn"
                q4(a + ".in_proj_qkv", rows: qkvDim, cols: D)
                q4(a + ".in_proj_z", rows: valueDim, cols: D)
                q4(a + ".in_proj_a", rows: linearVHeads, cols: D)
                q4(a + ".in_proj_b", rows: linearVHeads, cols: D)
                bf16(a + ".conv1d.weight", [qkvDim, 4, 1], -0.5...0.5)
                bf16(a + ".A_log", [linearVHeads], -1...1)
                bf16(a + ".dt_bias", [linearVHeads], -0.5...0.5)
                bf16(a + ".norm.weight", [linearHeadDim], 0.5...1.5)
                q4(a + ".out_proj", rows: D, cols: valueDim)
            }
            hyper(p + ".mlp_hyper_connection", inject: true)
            bf16(p + ".mlp.gate.weight", [experts, D], -0.6...0.6)
            q4(p + ".mlp.shared_expert_gate", rows: 1, cols: D)
            q4(p + ".mlp.shared_expert.gate_proj", rows: sharedIntermediate, cols: D)
            q4(p + ".mlp.shared_expert.up_proj", rows: sharedIntermediate, cols: D)
            q4(p + ".mlp.shared_expert.down_proj", rows: D, cols: sharedIntermediate)
            let g = q4(p + ".mlp.switch_mlp.gate_proj", outer: experts, rows: moeIntermediate, cols: D)
            let u = q4(p + ".mlp.switch_mlp.up_proj", outer: experts, rows: moeIntermediate, cols: D)
            let dn = q4(p + ".mlp.switch_mlp.down_proj", outer: experts, rows: D, cols: moeIntermediate)
            toy.expertWeights.append((0..<experts).map { (g[$0], u[$0], dn[$0]) })
        }
        hyper("model.hyper_connection_mixer", inject: false)
        q4("lm_head", rows: vocab, cols: D)

        try writeSnapshot(tensors: tensors, to: snapshot)
        try repack(snapshot: snapshot, into: toy.model)

        let manifest = try JSONSerialization.jsonObject(
            with: Data(contentsOf: toy.model.appendingPathComponent("manifest.json"))) as! [String: Any]
        let arch = manifest["arch"] as! [String: Any]
        let q4cfg = try JSONDecoder().decode(
            Qwen4Config.self, from: JSONSerialization.data(withJSONObject: arch["qwen4"]!))
        toy.arch = Self.arch(qwen4: q4cfg)
        return toy
    }

    private static func writeSnapshot(tensors: [(String, String, [Int], [UInt8])], to dir: URL) throws {
        var header: [String: Any] = ["__metadata__": ["format": "mlx"]]
        var offset = 0
        for (name, dtype, shape, bytes) in tensors {
            header[name] = ["dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes.count]]
            offset += bytes.count
        }
        var headerData = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while headerData.count % 8 != 0 { headerData.append(0x20) }
        var file = Data()
        withUnsafeBytes(of: UInt64(headerData.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(headerData)
        for (_, _, _, bytes) in tensors { file.append(contentsOf: bytes) }
        let shard = "model-00001-of-00001.safetensors"
        try file.write(to: dir.appendingPathComponent(shard))

        let quant: [String: Any] = ["bits": 4, "group_size": 64, "mode": "affine"]
        let textConfig: [String: Any] = [
            "model_type": "qwen4_moe_text", "hidden_size": hidden, "num_hidden_layers": layers,
            "layer_types": layerTypes, "vocab_size": vocab, "num_attention_heads": heads,
            "num_key_value_heads": kvHeads, "head_dim": headDim,
            "linear_num_key_heads": linearKHeads, "linear_num_value_heads": linearVHeads,
            "linear_key_head_dim": linearHeadDim, "linear_value_head_dim": linearHeadDim,
            "linear_conv_kernel_dim": 4, "num_experts": experts, "num_experts_per_tok": topK,
            "moe_intermediate_size": moeIntermediate, "shared_expert_intermediate_size": sharedIntermediate,
            "hc_count": streams, "hc_lowrank": rank, "ple_layer_ids": [pleLayer + 1],
            "ple_embed_dim": pleEmbedDim, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2,
            "ngram_vocab_size_base": 101, "indexer_n_heads": 2, "indexer_kv_heads": 1,
            "indexer_head_dim": 64, "indexer_budget": budget, "indexer_compress_ratio": 4,
            "output_gate_type": "sigmoid", "eos_token_id": 1, "attention_bias": false,
            "rope_parameters": ["rope_theta": 10_000_000.0, "rope_type": "default",
                                "partial_rotary_factor": 0.25],
            "tie_word_embeddings": false, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        ]
        let config: [String: Any] = [
            "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
            "eos_token_id": [2, 1], "quantization": quant, "quantization_config": quant,
            "text_config": textConfig,
        ]
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("config.json"))
        let index: [String: Any] = ["metadata": ["format": "mlx"],
                                    "weight_map": Dictionary(uniqueKeysWithValues: tensors.map { ($0.0, shard) })]
        try JSONSerialization.data(withJSONObject: index, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("model.safetensors.index.json"))
    }

    /// The installer's planning and copy steps, fed from the local shard.
    private static func repack(snapshot: URL, into output: URL) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: output.appendingPathComponent("packed_experts"),
                               withIntermediateDirectories: true)
        let shardPath = snapshot.appendingPathComponent("model-00001-of-00001.safetensors").path
        let shard = try Data(contentsOf: URL(fileURLWithPath: shardPath))
        let headerLength = Int(shard.prefix(8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) })
        let header = try Safetensors.parseHeaderBytes(path: shardPath, fileSize: UInt64(shard.count),
                                                      headerBytes: shard.subdata(in: 8..<(8 + headerLength)))
        let plan = try RepackPlanner.plan(
            meta: try IndexLoader.load(snapshotDir: snapshot.path),
            arch: try ArchInfo.load(configPath: snapshot.appendingPathComponent("config.json").path),
            shardHeaders: [header], outputDir: output.path)

        var files: [String: Data] = [:]
        var resident = Data(count: Int(plan.resident.totalSize))
        let index = try ResidentWriter.encodeIndex(plan: plan.resident)
        resident.replaceSubrange(0..<index.count, with: index)
        files[plan.resident.path] = resident
        for layer in plan.layers { files[layer.path] = Data(count: Int(layer.fileSize)) }
        if let ple = plan.ple { files[ple.path] = Data(count: Int(ple.fileSize)) }
        let copies = try RangeCopyPlanner.plan(repackPlan: plan, rangeChunkBytes: 1 << 20).scalarCopies
        for copy in copies {
            let source = shard.subdata(in: Int(copy.sourceOffset)..<Int(copy.sourceOffset + copy.size))
            let start = Int(copy.destinationOffset)
            files[copy.destinationPath]!.replaceSubrange(start..<(start + source.count), with: source)
        }
        for (path, data) in files { try data.write(to: URL(fileURLWithPath: path)) }
        let layoutURL = output.appendingPathComponent("packed_experts/layout.json")
        try GTurboJSON.encodeLayout(plan: plan, expertStride: plan.maxExpertStride).write(to: layoutURL)

        var entries: [(relativePath: String, info: GTurboJSON.FileEntry)] = []
        for path in files.keys.sorted() + [layoutURL.path] {
            let relative = String(path.dropFirst(output.path.count + 1))
            let size = try fm.attributesOfItem(atPath: path)[.size] as! NSNumber
            entries.append((relative, .init(size: size.uint64Value, sha256: try Sha256Stream.hashFile(path: path))))
        }
        let manifest = try GTurboJSON.encodeManifest(
            plan: plan, modelID: "qwen4-toy", sourceSnapshotHash: "sha256:0", files: entries,
            expertsPerLayer: experts, numLayers: layers, expertStride: plan.maxExpertStride,
            bitWidths: .init(embedding: 4, attention: 4, router: 16, sharedExpert: 4, routedExpert: 4))
        try manifest.write(to: output.appendingPathComponent("manifest.json"))
    }
}
