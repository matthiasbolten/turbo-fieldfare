import Darwin
import Foundation
import Testing
@testable import TurboFieldfareRepackCore

@Suite
struct InklingRepackPlannerTests {

    @Test func inklingSourceFingerprintIsKnown() {
        #expect(SupportedModelSource.named("inkling2") == .inkling2)
        #expect(SourceFingerprint.modelID(
            forIndexSha256: SupportedModelSource.inkling2.sourceIndexSHA256)
            == "inkling-2-mini-4bit")
    }

    @Test func inklingArchInfoLoadsFromSyntheticConfig() throws {
        let dir = temporaryRoot("arch")
        defer { try? FileManager.default.removeItem(atPath: dir) }
        _ = try SyntheticSnapshot.buildInkling(at: dir)

        let arch = try ArchInfo.load(configPath: (dir as NSString).appendingPathComponent("config.json"))
        #expect(arch.family == .inkling2)
        #expect(arch.hiddenSize == 128)
        #expect(arch.numLayers == 4)
        #expect(arch.fullAttentionLayerMask == [0, 0, 1, 0])
        #expect(arch.moeIntermediateSize == 64)
        #expect(arch.intermediateSize == 0)
        #expect(arch.numExperts == 2)
        #expect(arch.numHeads == 2)
        #expect(arch.numKVHeads == 1)
        #expect(arch.headDim == 64)
        #expect(arch.slidingWindow == 32)
        #expect(arch.finalLogitSoftcap == 30.0)
        #expect(arch.attentionScale == 0.125)
        #expect(arch.tieWordEmbeddings == false)
        #expect(arch.hiddenActivation == "silu_softcapped")
        let inkling = try #require(arch.inkling)
        #expect(inkling.unpaddedVocabSize == 250)
        #expect(inkling.loopCoreStart == 1)
        #expect(inkling.loopCoreEnd == 3)
        #expect(inkling.loopNumPasses == 2)
        #expect(inkling.attnResBlockSize == 2)
        #expect(inkling.qkL2ClipThreshold == 22.627416997969522)
        #expect(inkling.routerGateBias)
    }

    @Test func productionInklingConfigParsesAndCrossChecks() throws {
        let path = configPath("prod")
        defer { try? FileManager.default.removeItem(atPath: (path as NSString).deletingLastPathComponent) }
        try writeProductionConfig(to: path) { _ in }

        let arch = try ArchInfo.load(configPath: path)
        #expect(arch == ArchInfo.productionInkling2)
        #expect(arch.fullAttentionLayerMask.enumerated().filter { $0.element == 1 }.map(\.offset)
                == [5, 11, 17, 23])
    }

    @Test(arguments: ["num_attention_heads", "route_scale", "n_shared_experts", "q_bias"])
    func productionInklingConfigMismatchIsRejected(key: String) throws {
        let corrupted: [String: Any] = [
            "num_attention_heads": 16,
            "route_scale": 4.0,
            "n_shared_experts": 1,
            "q_bias": true,
        ]
        let path = configPath("prod-bad")
        defer { try? FileManager.default.removeItem(atPath: (path as NSString).deletingLastPathComponent) }
        try writeProductionConfig(to: path) { $0[key] = corrupted[key] }
        #expect(throws: RepackError.self) { try ArchInfo.load(configPath: path) }
    }

    @Test func variableLoopCountsAreRejected() throws {
        let path = configPath("varloop")
        defer { try? FileManager.default.removeItem(atPath: (path as NSString).deletingLastPathComponent) }
        try writeProductionConfig(to: path) {
            var loop = $0["loop_config"] as! [String: Any]
            loop["is_varloop"] = true
            $0["loop_config"] = loop
        }
        #expect(throws: RepackError.self) { try ArchInfo.load(configPath: path) }
    }

    @Test func planRenamesResidentsAndDropsVision() throws {
        let plan = try makePlan("residents")

        let names = plan.resident.entries.map(\.name)
        #expect(names.allSatisfy { $0.hasPrefix("language_model.") })
        #expect(names.first == "language_model.model.embed_tokens.weight")
        #expect(names.last == "language_model.lm_head.weight")
        #expect(names.dropLast().last == "language_model.model.norm.weight")
        #expect(names.contains("language_model.model.message_input.query"))
        #expect(names.contains("language_model.model.final_input.query"))
        #expect(!names.contains { $0.contains(".mlp.experts.") })
        #expect(plan.excludedMultimodalTensorNames == [
            "model.vision_tower.embeddings.patch_embedding.weight",
            "model.vision_tower.layers.0.ln_1.weight",
        ])

        // Layer 2 (global, looped core) follows the decoder dataflow order.
        let layer2 = names.filter { $0.contains(".layers.2.") }
            .map { String($0.dropFirst("language_model.model.layers.2.".count)) }
        #expect(Array(layer2.prefix(5)) == [
            "q_input_layernorm.weight",
            "k_input_layernorm.weight",
            "v_input_layernorm.weight",
            "attention_input.query",
            "q_message_gate.down_proj.weight",
        ])
        #expect(layer2.firstIndex(of: "self_attn.q_proj.weight")!
                < layer2.firstIndex(of: "self_attn.k_sconv.weight_proj.weight")!)
        #expect(layer2.suffix(4) == [
            "post_attention_layernorm.weight",
            "mlp.gate.weight",
            "mlp.gate.e_score_correction_bias",
            "post_mlp_convolution.conv1d.weight",
        ])

        // Quantized projections keep BF16 scale/bias companions; FP32
        // routers and queries stay unquantized.
        let q = try #require(plan.resident.entries.first { $0.name.hasSuffix("layers.0.self_attn.q_proj.weight") })
        #expect(q.quantSpec?.bits == 4)
        #expect(q.sourceScales != nil && q.sourceBiases != nil)
        let router = try #require(plan.resident.entries.first { $0.name.hasSuffix("layers.0.mlp.gate.weight") })
        #expect(router.quantSpec == nil)
        #expect(router.dtype == 3)
    }

    @Test func planDerivesMicroscaledExpertFormatsPerLayer() throws {
        let plan = try makePlan("experts")
        let arch = SyntheticSnapshot.InklingArch()

        #expect(plan.layers.map(\.quant.mode) == ["nvfp4", "nvfp4", "nvfp4", "mxfp8"])
        #expect(!plan.hasUniformExpertLayers)
        #expect(plan.maxExpertStride == plan.layers[3].expertStride)

        let nvfp4 = plan.layers[0]
        #expect(nvfp4.quant == .nvfp4)
        #expect(nvfp4.subTensors.map { "\($0.role).\($0.component)" } == [
            "gate_up.weights", "gate_up.scales", "gate_up.global_scale",
            "down.weights", "down.scales", "down.global_scale",
        ])
        let gateUp = nvfp4.subTensors[0]
        #expect(gateUp.logicalShape == [UInt64(2 * arch.intermediate), UInt64(arch.hidden)])
        #expect(gateUp.bitsForWeights == 4)
        #expect(gateUp.sizeInExpertBlob == UInt64(2 * arch.intermediate * arch.hidden / 2))
        let scales = nvfp4.subTensors[1]
        #expect(scales.dtype == 4)
        #expect(scales.sizeInExpertBlob == UInt64(2 * arch.intermediate * arch.hidden / 16))
        let global = nvfp4.subTensors[2]
        #expect(global.dtype == 3)
        #expect(global.sizeInExpertBlob == 4)
        #expect(global.sourceOffsetPerExpert == 4)

        let mxfp8 = plan.layers[3]
        #expect(mxfp8.quant == .mxfp8)
        #expect(mxfp8.subTensors.map { "\($0.role).\($0.component)" } == [
            "gate_up.weights", "gate_up.scales", "down.weights", "down.scales",
        ])
        #expect(mxfp8.subTensors[0].bitsForWeights == 8)
        #expect(mxfp8.subTensors[0].sizeInExpertBlob == UInt64(2 * arch.intermediate * arch.hidden))

        for layer in plan.layers {
            #expect(layer.expertStride % Layout.pageBytes == 0)
            for slice in layer.subTensors {
                #expect(slice.offsetInExpertBlob % RepackPlanner.microscaledSliceAlignment == 0)
                #expect(slice.offsetInExpertBlob + slice.sizeInExpertBlob <= layer.expertStride)
            }
        }
    }

    @Test func layoutRecordsPerLayerStrideAndQuant() throws {
        let plan = try makePlan("layout")
        let data = try GTurboJSON.encodeLayout(plan: plan, expertStride: plan.maxExpertStride)
        let root = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        #expect((root["expertStride"] as? NSNumber)?.uint64Value == plan.maxExpertStride)
        let layers = root["layers"] as! [[String: Any]]
        for (index, layer) in layers.enumerated() {
            #expect((layer["expertStride"] as? NSNumber)?.uint64Value == plan.layers[index].expertStride)
            let quant = layer["quant"] as! [String: Any]
            #expect(quant["mode"] as? String == plan.layers[index].quant.mode)
            #expect(quant["bits"] as? Int == plan.layers[index].quant.bits)
            #expect(quant["groupSize"] as? Int == plan.layers[index].quant.groupSize)
            let tensors = ((layer["experts"] as! [[String: Any]])[0]["tensors"]) as! [String: [String: Any]]
            #expect(tensors["gate_up_scales"]?["dtype"] as? String == "U8")
            if index < 3 {
                #expect(tensors["gate_up_global_scale"]?["dtype"] as? String == "F32")
            } else {
                #expect(tensors["gate_up_global_scale"] == nil)
            }
        }
    }

    @Test func gemmaLayoutHasNoPerLayerFields() throws {
        let snapshotDir = temporaryRoot("gemma-layout")
        let outputDir = temporaryRoot("gemma-layout-out")
        defer {
            try? FileManager.default.removeItem(atPath: snapshotDir)
            try? FileManager.default.removeItem(atPath: outputDir)
        }
        let snapshot = try SyntheticSnapshot.build(at: snapshotDir)
        let plan = try RepackPlanner.plan(
            meta: try IndexLoader.load(snapshotDir: snapshotDir),
            arch: try ArchInfo.load(configPath: (snapshotDir as NSString).appendingPathComponent("config.json")),
            shardHeaders: [try parseHeader(path: snapshot.shardPath)],
            outputDir: outputDir)
        #expect(plan.hasUniformExpertLayers)
        let data = try GTurboJSON.encodeLayout(plan: plan, expertStride: plan.maxExpertStride)
        let root = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        for layer in root["layers"] as! [[String: Any]] {
            #expect(layer["expertStride"] == nil)
            #expect(layer["quant"] == nil)
        }
    }

    @Test func nvfp4ShapedExpertsWithoutGlobalScaleAreRejected() throws {
        #expect(throws: RepackError.self) {
            _ = try makePlan("no-global", omitGlobalScaleInLayer: 1)
        }
    }

    @Test func manifestRecordsInklingFamilyAndQuantSchemes() throws {
        let plan = try makePlan("manifest")
        let data = try GTurboJSON.encodeManifest(
            plan: plan, modelID: "unknown/snapshot", sourceSnapshotHash: "sha256:0",
            files: [], expertsPerLayer: 2, numLayers: 4,
            expertStride: plan.maxExpertStride,
            bitWidths: GTurboJSON.QuantBitWidths(
                embedding: 4, attention: 4, router: 8, sharedExpert: 8, routedExpert: 4))
        let manifest = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let arch = manifest["arch"] as! [String: Any]
        #expect(arch["family"] as? String == "inkling2")
        let inkling = arch["inkling"] as! [String: Any]
        #expect(inkling["loopNumPasses"] as? Int == 2)
        #expect(inkling["qkL2ClipThreshold"] as? Double == 22.627416997969522)
        let quant = manifest["quant"] as! [String: [String: Any]]
        #expect(quant["router"]?["scheme"] as? String == "none")
        #expect(quant["router"]?["weightBits"] as? Int == 32)
        #expect(quant["sharedExpert"]?["scheme"] as? String == "none")
        #expect(quant["routedExpert"]?["scheme"] as? String == "per-layer")
        #expect(quant["attention"]?["scheme"] as? String == "affine")
    }

    // MARK: - Helpers

    private func makePlan(_ tag: String, omitGlobalScaleInLayer: Int? = nil) throws -> RepackPlan {
        let snapshotDir = temporaryRoot(tag)
        let outputDir = temporaryRoot(tag + "-out")
        defer {
            try? FileManager.default.removeItem(atPath: snapshotDir)
            try? FileManager.default.removeItem(atPath: outputDir)
        }
        let snapshot = try SyntheticSnapshot.buildInkling(
            at: snapshotDir, omitGlobalScaleInLayer: omitGlobalScaleInLayer)
        return try RepackPlanner.plan(
            meta: try IndexLoader.load(snapshotDir: snapshotDir),
            arch: try ArchInfo.load(configPath: (snapshotDir as NSString).appendingPathComponent("config.json")),
            shardHeaders: [try parseHeader(path: snapshot.shardPath)],
            outputDir: outputDir)
    }

    private func configPath(_ tag: String) -> String {
        (temporaryRoot(tag) as NSString).appendingPathComponent("config.json")
    }

    /// Text config of `thinkingmachines/Inkling-2-Mini` as published.
    private func writeProductionConfig(to path: String,
                                       mutate: (inout [String: Any]) -> Void) throws {
        var tc: [String: Any] = [
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201_024,
            "unpadded_vocab_size": 200_058,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "d_rel": 16,
            "rel_extent": 1024,
            "q_bias": false,
            "o_bias": false,
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "use_value_norm_no_gamma": true,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": (0..<24).filter { ![5, 11, 17, 23].contains($0) },
            "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0,
            "swa_head_dim": 128,
            "swa_num_attention_heads": 24,
            "swa_num_key_value_heads": 8,
            "sliding_window_size": 1024,
            "n_layers_per_attn_res_block": 6,
            "attn_res_normalize_values": true,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "n_shared_experts": 0,
            "intermediate_size": 1152,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "use_gate_bias": true,
            "loop_config": ["core_start": 6, "core_end": 18, "num_passes": 3,
                            "gate_rank": 64, "is_varloop": false],
        ]
        mutate(&tc)
        let config: [String: Any] = [
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "quantization": ["bits": 4, "group_size": 64, "mode": "affine"],
            "text_config": tc,
        ]
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: path))
    }

    private func temporaryRoot(_ tag: String) -> String {
        let path = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("turbofieldfare-inkling-plan-\(tag)-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
        return path
    }

    private func parseHeader(path: String) throws -> Safetensors.Header {
        let fd = try Posix.openRead(path)
        defer { close(fd) }
        var headerSize: UInt64 = 0
        try withUnsafeMutableBytes(of: &headerSize) {
            try Posix.preadAll(fd: fd, path: path, buf: $0.baseAddress!, count: 8, offset: 0)
        }
        headerSize = UInt64(littleEndian: headerSize)
        var headerData = Data(count: Int(headerSize))
        try headerData.withUnsafeMutableBytes {
            try Posix.preadAll(fd: fd, path: path, buf: $0.baseAddress!, count: $0.count, offset: 8)
        }
        return try Safetensors.parseHeaderBytes(
            path: path,
            fileSize: try Posix.fileSize(fd: fd, path: path),
            headerBytes: headerData)
    }
}
