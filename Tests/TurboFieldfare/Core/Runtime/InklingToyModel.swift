import Darwin
import Foundation
@testable import TurboFieldfare
@testable import TurboFieldfareRepackCore

/// A tiny Inkling 2 checkpoint in mlx-lm's naming, repacked into a `.gturbo`
/// by the production planner, plus the dequantized weights for the CPU
/// reference. The shape exercises every Inkling mechanism: a global layer
/// with dynamic convs and log-scaled temperature, a looped core with message
/// gates, block attention residuals, a sliding window small enough to wrap
/// its ring buffer, and NVFP4 plus MXFP8 experts. As in the production model
/// the core spans two attention-residual blocks, so later passes carry a
/// recorded block into the message bank; and with 12 experts at top-4 a
/// prefill chunk needs more distinct experts than one fetch batch holds.
enum InklingToy {
    static let d = 128, numLayers = 8, heads = 2, kvHeads = 1, headDim = 64
    static let dRel = 8, window = 4, relExtent = 6, convKernel = 4, blockSize = 2
    static let coreStart = 2, coreEnd = 6, passes = 2
    static let experts = 12, topK = 4, intermediate = 64, gateRank = 16
    static let vocab = 256, unpaddedVocab = 250
    static let globalLayers: Set<Int> = [3], mxfp8Layers: Set<Int> = [7]
    static let logFloor = 4, logAlpha = 0.1, eps = 1e-6
    static let qkThreshold = 22.627416997969522, relThreshold = 8.0

    struct Matrix {
        let rows: Int
        let cols: Int
        let values: [Float]   // row-major, dequantized
    }

    final class Weights {
        var matrices: [String: Matrix] = [:]
        var vectors: [String: [Float]] = [:]
        /// [layer][expert] -> (gate_up [2F x D], down [D x F])
        var experts: [[(gateUp: Matrix, down: Matrix)]] = []
    }

    static var arch: ArchConfig {
        ArchConfig(
            hiddenSize: d, intermediateSize: 0, moeIntermediateSize: intermediate,
            numHeads: heads, numKVHeads: kvHeads, numFullKVHeads: kvHeads,
            headDim: headDim, fullHeadDim: headDim, vocabSize: vocab,
            slidingWindow: window, finalLogitSoftcap: 30, ropeTheta: 0, fullRopeTheta: 0,
            partialRotaryFactor: 0, numLayers: numLayers, numExperts: experts, topKExperts: topK,
            tieWordEmbeddings: false, attentionKEqV: false,
            fullAttentionLayerMask: (0..<numLayers).map { globalLayers.contains($0) ? 1 : 0 },
            hiddenActivation: "silu_softcapped", family: .inkling2, attnOutputGate: true,
            attentionScale: 1 / Double(headDim).squareRoot(), embeddingScaledBySqrtHidden: false,
            routerScaled: false, ffnSandwichNorms: false, sharedExpertGated: false,
            ropeNeoxSubdim: false, linearAttention: .none,
            inkling: InklingConfig(
                unpaddedVocabSize: unpaddedVocab, fullNumHeads: heads, dRel: dRel,
                relExtent: relExtent, logScalingNFloor: logFloor, logScalingAlpha: logAlpha,
                rmsNormEps: eps, qkL2ClipThreshold: qkThreshold, relL2ClipThreshold: relThreshold,
                valueNormNoGamma: true, sconvKernelSize: convKernel, attnResBlockSize: blockSize,
                attnResNormalizeValues: true, mlpGateSoftcap: 4, mlpUpSoftcap: 25, routeScale: 8,
                routerGateBias: true, loopCoreStart: coreStart, loopCoreEnd: coreEnd,
                loopNumPasses: passes, loopGateRank: gateRank))
    }

    // MARK: - Build

    /// Writes snapshot and `.gturbo` under a fresh temporary root.
    /// `storeAsBF16` writes those FP32 tensors as BF16 instead (a checkpoint
    /// converted with other dtypes than the kernels read).
    /// `storeShort` writes only the first element of those FP32 tensors.
    static func build(seed: UInt64 = 0x1A4C_7011,
                      storeAsBF16: Set<String> = [],
                      storeShort: Set<String> = []) throws -> (root: URL, model: URL, weights: Weights) {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling-toy-\(UUID().uuidString)", isDirectory: true)
        let snapshot = root.appendingPathComponent("snapshot", isDirectory: true)
        let model = root.appendingPathComponent("toy.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)

        var rng = SeededRandom(seed: seed)
        let weights = Weights()
        var tensors: [(String, String, [Int], [UInt8])] = []
        let root_ = "model.language_model."

        func bf16(_ name: String, _ key: String, _ shape: [Int], _ range: ClosedRange<Float>) {
            let values = (0..<shape.reduce(1, *)).map { _ in bf16Trunc(Float.random(in: range, using: &rng)) }
            weights.vectors[key] = values
            tensors.append((name, "BF16", shape, bytesBF16(values)))
        }
        func f32(_ name: String, _ key: String, _ shape: [Int], _ range: ClosedRange<Float>) {
            let values = (0..<shape.reduce(1, *)).map { _ in Float.random(in: range, using: &rng) }
            weights.vectors[key] = values
            if storeShort.contains(where: name.hasSuffix) {
                tensors.append((name, "F32", [1], [values[0]].withUnsafeBytes { [UInt8]($0) }))
                return
            }
            if storeAsBF16.contains(where: name.hasSuffix) {
                tensors.append((name, "BF16", shape, bytesBF16(values)))
                return
            }
            tensors.append((name, "F32", shape, values.withUnsafeBytes { [UInt8]($0) }))
        }
        /// MLX affine 4-bit, group 64: q * s + b with BF16 s, b.
        func affine(_ name: String, _ key: String, rows: Int, cols: Int, scale: ClosedRange<Float>) {
            var values = [Float](repeating: 0, count: rows * cols)
            var packed = [UInt8](repeating: 0, count: rows * cols / 2)
            var scales: [Float] = [], biases: [Float] = []
            for r in 0..<rows {
                for g in 0..<(cols / 64) {
                    let s = bf16Trunc(Float.random(in: scale, using: &rng))
                    let b = bf16Trunc(-7.5 * s)
                    scales.append(s); biases.append(b)
                    for i in 0..<64 {
                        let c = g * 64 + i
                        let q = UInt8.random(in: 0...15, using: &rng)
                        values[r * cols + c] = Float(q) * s + b
                        packed[(r * cols + c) / 2] |= c % 2 == 0 ? q : q << 4
                    }
                }
            }
            weights.matrices[key] = Matrix(rows: rows, cols: cols, values: values)
            tensors.append((name + ".weight", "U32", [rows, cols / 8], packed))
            tensors.append((name + ".scales", "BF16", [rows, cols / 64], bytesBF16(scales)))
            tensors.append((name + ".biases", "BF16", [rows, cols / 64], bytesBF16(biases)))
        }

        affine(root_ + "embed_tokens", "embed", rows: vocab, cols: d, scale: 0.05...0.15)
        bf16(root_ + "embed_norm.weight", "embed_norm", [d], 0.8...1.2)

        weights.experts = Array(repeating: [], count: numLayers)
        for L in 0..<numLayers {
            let p = root_ + "layers.\(L)."
            let k = "layers.\(L)."
            let global = globalLayers.contains(L)
            if global {
                for n in ["q", "k", "v"] {
                    bf16(p + "\(n)_input_layernorm.weight", k + "\(n)_input_layernorm", [d], 0.8...1.2)
                }
            } else {
                bf16(p + "input_layernorm.weight", k + "input_layernorm", [d], 0.8...1.2)
            }
            if L > 0 {
                f32(p + "attention_input.query", k + "attention_input", global ? [3, d] : [d], -0.3...0.3)
            }
            if (coreStart..<coreEnd).contains(L) {
                for g in ["q", "k", "v", "mlp"] {
                    bf16(p + "\(g)_message_gate.down_proj.weight", k + "\(g)_gate.down", [gateRank, 2 * d], -0.15...0.15)
                    f32(p + "\(g)_message_gate.forget_gate_proj.weight", k + "\(g)_gate.forget", [d, gateRank], -0.3...0.3)
                    f32(p + "\(g)_message_gate.message_gate_proj.weight", k + "\(g)_gate.message", [d, gateRank], -0.3...0.3)
                }
            }
            let a = p + "self_attn.", ak = k + "attn."
            let qDim = heads * headDim, kvDim = kvHeads * headDim
            affine(a + "q_proj", ak + "q", rows: qDim, cols: d, scale: 0.01...0.03)
            affine(a + "k_proj", ak + "k", rows: kvDim, cols: d, scale: 0.01...0.03)
            affine(a + "v_proj", ak + "v", rows: kvDim, cols: d, scale: 0.01...0.03)
            affine(a + "r_proj", ak + "r", rows: heads * dRel, cols: d, scale: 0.01...0.03)
            affine(a + "gate_proj", ak + "gate", rows: qDim, cols: d, scale: 0.01...0.03)
            affine(a + "sink_proj", ak + "sink", rows: heads, cols: d, scale: 0.01...0.03)
            affine(a + "o_proj", ak + "o", rows: d, cols: qDim, scale: 0.01...0.03)
            bf16(a + "q_l2_clip.scale", ak + "q_clip", [heads, headDim], 0.8...1.2)
            bf16(a + "rel_l2_clip.scale", ak + "rel_clip", [heads, dRel], 0.8...1.2)
            bf16(a + "rel_logits_proj.proj", ak + "rel_proj", [dRel, global ? relExtent : window], -0.5...0.5)
            for c in ["k_sconv", "v_sconv"] {
                if global {
                    bf16(a + c + ".static_weight", ak + c + ".static", [convKernel, kvDim], -0.4...0.4)
                    affine(a + c + ".weight_proj", ak + c + ".proj", rows: kvHeads * convKernel, cols: d,
                           scale: 0.005...0.01)
                } else {
                    bf16(a + c + ".conv1d.weight", ak + c, [kvDim, convKernel, 1], -0.4...0.4)
                }
            }
            bf16(p + "post_attention_convolution.conv1d.weight", k + "post_attn_conv", [d, convKernel, 1], -0.4...0.4)
            f32(p + "mlp_input.query", k + "mlp_input", [d], -0.3...0.3)
            bf16(p + "post_attention_layernorm.weight", k + "post_attention_layernorm", [d], 0.8...1.2)
            f32(p + "mlp.gate.weight", k + "router", [experts, d], -1.2...1.2)
            f32(p + "mlp.gate.e_score_correction_bias", k + "router_bias", [experts], -0.05...0.05)
            appendExperts(prefix: p + "mlp.experts.", layer: L, mxfp8: mxfp8Layers.contains(L),
                          weights: weights, tensors: &tensors, rng: &rng)
            bf16(p + "post_mlp_convolution.conv1d.weight", k + "post_mlp_conv", [d, convKernel, 1], -0.4...0.4)
        }
        f32(root_ + "final_input.query", "final_input", [d], -0.3...0.3)
        f32(root_ + "message_input.query", "message_input", [coreEnd - coreStart, 4, d], -0.3...0.3)
        bf16(root_ + "norm.weight", "norm", [d], 0.8...1.2)
        affine("lm_head", "lm_head", rows: vocab, cols: d, scale: 0.02...0.05)

        try writeSnapshot(tensors: tensors, to: snapshot)
        try repack(snapshot: snapshot, into: model)
        return (root, model, weights)
    }

    private static func appendExperts(prefix: String, layer: Int, mxfp8: Bool, weights: Weights,
                                      tensors: inout [(String, String, [Int], [UInt8])],
                                      rng: inout SeededRandom) {
        var perExpert = [(gateUp: Matrix, down: Matrix)]()
        var stacked: [String: (weights: [UInt8], scales: [UInt8], globals: [Float])] = [:]
        for _ in 0..<experts {
            var pair: [Matrix] = []
            for (name, rows, cols) in [("gate_up_proj", 2 * intermediate, d), ("down_proj", d, intermediate)] {
                var values = [Float](repeating: 0, count: rows * cols)
                var entry = stacked[name] ?? ([], [], [])
                if mxfp8 {
                    var w = [UInt8](repeating: 0, count: rows * cols)
                    var s = [UInt8](repeating: 0, count: rows * cols / 32)
                    for i in 0..<s.count { s[i] = UInt8.random(in: 121...123, using: &rng) }
                    for i in 0..<w.count {
                        // E4M3 with exponent field <= 7 (|v| < 2), no NaN codes.
                        w[i] = (UInt8.random(in: 0...255, using: &rng) & 0x80) | UInt8.random(in: 0...0x3F, using: &rng)
                        values[i] = e4m3(w[i]) * e8m0(s[i / 32])
                    }
                    entry.weights += w; entry.scales += s
                } else {
                    var w = [UInt8](repeating: 0, count: rows * cols / 2)
                    var s = [UInt8](repeating: 0, count: rows * cols / 16)
                    for i in 0..<s.count { s[i] = UInt8.random(in: 0x28...0x37, using: &rng) }
                    let global = Float.random(in: 30...80, using: &rng)
                    for i in 0..<(rows * cols) {
                        let q = UInt8.random(in: 0...15, using: &rng)
                        w[i / 2] |= i % 2 == 0 ? q : q << 4
                        values[i] = e2m1(q) * e4m3(s[i / 16]) * global / (448 * 6)
                    }
                    entry.weights += w; entry.scales += s; entry.globals.append(global)
                }
                stacked[name] = entry
                pair.append(Matrix(rows: rows, cols: cols, values: values))
            }
            perExpert.append((pair[0], pair[1]))
        }
        weights.experts[layer] = perExpert
        for (name, rows, cols) in [("gate_up_proj", 2 * intermediate, d), ("down_proj", d, intermediate)] {
            let entry = stacked[name]!
            let valuesPerWord = mxfp8 ? 4 : 8, group = mxfp8 ? 32 : 16
            tensors.append((prefix + name + ".weight", "U32", [experts, rows, cols / valuesPerWord], entry.weights))
            tensors.append((prefix + name + ".scales", "U8", [experts, rows, cols / group], entry.scales))
            if !mxfp8 {
                tensors.append((prefix + name + ".global_scale", "F32", [experts],
                                entry.globals.withUnsafeBytes { [UInt8]($0) }))
            }
        }
    }

    // MARK: - Snapshot and local repack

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
            "hidden_size": d, "num_hidden_layers": numLayers, "vocab_size": vocab,
            "unpadded_vocab_size": unpaddedVocab, "num_attention_heads": heads,
            "num_key_value_heads": kvHeads, "head_dim": headDim,
            "swa_num_attention_heads": heads, "swa_num_key_value_heads": kvHeads,
            "swa_head_dim": headDim, "sliding_window_size": window, "d_rel": dRel,
            "rel_extent": relExtent, "q_bias": false, "o_bias": false,
            "log_scaling_n_floor": logFloor, "log_scaling_alpha": logAlpha, "rms_norm_eps": eps,
            "use_value_norm_no_gamma": true, "qk_l2_clip_threshold": qkThreshold,
            "rel_l2_clip_threshold": relThreshold,
            "local_layer_ids": (0..<numLayers).filter { !globalLayers.contains($0) },
            "sconv_kernel_size": convKernel, "final_logit_softcapping": 30.0,
            "n_layers_per_attn_res_block": blockSize, "attn_res_normalize_values": true,
            "n_routed_experts": experts, "num_experts_per_tok": topK, "n_shared_experts": 0,
            "intermediate_size": intermediate, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0,
            "route_scale": 8.0, "use_gate_bias": true,
            "loop_config": ["core_start": coreStart, "core_end": coreEnd, "num_passes": passes,
                            "gate_rank": gateRank, "is_varloop": false],
        ]
        let config: [String: Any] = ["model_type": "inkling2_loop", "quantization": quant,
                                     "text_config": textConfig]
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("config.json"))
        let index: [String: Any] = ["metadata": ["format": "mlx"],
                                    "weight_map": Dictionary(uniqueKeysWithValues: tensors.map { ($0.0, shard) })]
        try JSONSerialization.data(withJSONObject: index, options: [.sortedKeys])
            .write(to: dir.appendingPathComponent("model.safetensors.index.json"))
    }

    /// The remote installer's planning and copy steps, fed from a local shard.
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
        resident.replaceSubrange(0..<Int(plan.resident.indexSize),
                                 with: try ResidentWriter.encodeIndex(plan: plan.resident).paddedTo(Int(plan.resident.indexSize)))
        files[plan.resident.path] = resident
        for layer in plan.layers { files[layer.path] = Data(count: Int(layer.fileSize)) }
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
            plan: plan, modelID: "inkling-toy", sourceSnapshotHash: "sha256:0", files: entries,
            expertsPerLayer: experts, numLayers: numLayers, expertStride: plan.maxExpertStride,
            bitWidths: .init(embedding: 4, attention: 4, router: 8, sharedExpert: 8, routedExpert: 4))
        try manifest.write(to: output.appendingPathComponent("manifest.json"))
    }

    // MARK: - Numeric helpers

    static func e2m1(_ nibble: UInt8) -> Float {
        let magnitude: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        let v = magnitude[Int(nibble & 7)]
        return nibble & 8 != 0 ? -v : v
    }

    static func e4m3(_ b: UInt8) -> Float {
        let sign: Float = b & 0x80 != 0 ? -1 : 1
        let e = Int((b >> 3) & 0x0F), m = Float(b & 0x07)
        return sign * (e == 0 ? powf(2, -6) * (m / 8) : powf(2, Float(e - 7)) * (1 + m / 8))
    }

    static func e8m0(_ b: UInt8) -> Float { powf(2, Float(Int(b) - 127)) }

    static func bf16Trunc(_ x: Float) -> Float { Float(bitPattern: x.bitPattern & 0xFFFF_0000) }

    private static func bytesBF16(_ values: [Float]) -> [UInt8] {
        values.flatMap { v -> [UInt8] in
            let bits = UInt16(truncatingIfNeeded: v.bitPattern >> 16)
            return [UInt8(bits & 0xFF), UInt8(bits >> 8)]
        }
    }
}

private extension Data {
    func paddedTo(_ count: Int) -> Data {
        var copy = self
        if copy.count < count { copy.append(Data(count: count - copy.count)) }
        return copy
    }
}
