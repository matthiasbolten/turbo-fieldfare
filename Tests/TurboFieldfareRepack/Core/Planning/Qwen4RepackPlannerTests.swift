import Darwin
import Foundation
import Testing
@testable import TurboFieldfareRepackCore

@Suite
struct Qwen4RepackPlannerTests {

    @Test func qwen4SourceFingerprintIsKnown() {
        #expect(SupportedModelSource.named("qwen4") == .qwen4)
        #expect(SupportedModelSource.qwen4.sourceIndexSHA256
                == "189aef351de2337359ca5f46db86de309162ced960caa1d306a557ce14d20ac2")
        #expect(SourceFingerprint.modelID(
            forIndexSha256: SupportedModelSource.qwen4.sourceIndexSHA256)
            == "qwen4-35b-a3b-4bit")
    }

    @Test func ngramConstantsMatchThePhase0Golden() {
        #expect(Qwen4NGram.multipliers(vocabSize: 248_320, ngramSize: 3, seed: 1234)
                == [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071])
        let sizes = Qwen4NGram.tableSizes(base: 10_000_000, tables: 16)
        #expect(sizes.first == 10_000_019)
        #expect(sizes.last == 10_000_339)
        #expect(sizes == ArchInfo.productionQwen4.qwen4?.ngramTableSizes)
        #expect(Qwen4NGram.tableSizes(base: 101, tables: 4) == [101, 103, 107, 109])
    }

    @Test func qwen4ArchInfoLoadsFromSyntheticConfig() throws {
        let dir = temporaryRoot("arch")
        defer { try? FileManager.default.removeItem(atPath: dir) }
        _ = try SyntheticSnapshot.buildQwen4(at: dir)

        let arch = try ArchInfo.load(configPath: (dir as NSString).appendingPathComponent("config.json"))
        #expect(arch.family == .qwen4)
        #expect(arch.hiddenSize == 128)
        #expect(arch.fullAttentionLayerMask == [2, 2, 2, 1])
        #expect(arch.attnOutputGate)
        #expect(arch.sharedExpertGated)
        #expect(arch.attentionScale == 0.125)
        let q = try #require(arch.qwen4)
        #expect(q.pleLayer == 1)
        #expect(q.ngramTableCount == 4)
        #expect(q.ngramTableDim == 64)
        #expect(q.ngramTableSizes == [101, 103, 107, 109])
        #expect(q.ngramSeed == 1234)
        #expect(q.ngramEosTokenID == 1)
        #expect(q.pleConvDilation == 3)
        #expect(q.gdnOutputGateActivation == "sigmoid")
    }

    @Test func productionQwen4ConfigParsesAndCrossChecks() throws {
        let path = configPath("prod")
        defer { try? FileManager.default.removeItem(atPath: (path as NSString).deletingLastPathComponent) }
        try writeProductionConfig(to: path) { _ in }
        #expect(try ArchInfo.load(configPath: path) == ArchInfo.productionQwen4)
    }

    @Test(arguments: ["hc_lowrank", "heads_per_ngram", "indexer_budget", "output_gate_type"])
    func productionQwen4ConfigMismatchIsRejected(key: String) throws {
        let corrupted: [String: Any] = [
            "hc_lowrank": 128, "heads_per_ngram": 4,
            "indexer_budget": 1024, "output_gate_type": "silu",
        ]
        let path = configPath("prod-\(key)")
        defer { try? FileManager.default.removeItem(atPath: (path as NSString).deletingLastPathComponent) }
        try writeProductionConfig(to: path) { $0[key] = corrupted[key] }
        #expect(throws: RepackError.self) { try ArchInfo.load(configPath: path) }
    }

    @Test(arguments: [[Int](), [1, 2], [0], [41]])
    func pleLayerIDsMustNameOneLayer(ids: [Int]) throws {
        let path = configPath("ple-ids")
        defer { try? FileManager.default.removeItem(atPath: (path as NSString).deletingLastPathComponent) }
        try writeProductionConfig(to: path) { $0["ple_layer_ids"] = ids }
        #expect(throws: RepackError.self) { try ArchInfo.load(configPath: path) }
    }

    @Test func planRenamesResidentsAndKeepsPLETablesOut() throws {
        let plan = try makePlan("residents")
        let names = plan.resident.entries.map(\.name)
        #expect(names.allSatisfy { $0.hasPrefix("language_model.") })
        #expect(names.first == "language_model.model.embed_tokens.weight")
        #expect(names.last == "language_model.lm_head.weight")
        #expect(names.contains("language_model.model.hyper_connection_mixer.hc_norm.weight"))
        #expect(!names.contains { $0.contains(".ngram_embedding.") })
        #expect(!names.contains { $0.contains(".switch_mlp.") })
        #expect(plan.excludedMultimodalTensorNames == ["vision_tower.blocks.0.norm1.weight"])

        // Layer 1 starts with the PLE block, then the attention hyper-connection.
        let layer1 = names.filter { $0.contains(".layers.1.") }
            .map { String($0.dropFirst("language_model.model.layers.1.".count)) }
        #expect(Array(layer1.prefix(7)) == [
            "ple.key_proj.weight",
            "ple.value_proj.weight",
            "ple.norm_key.weight",
            "ple.norm_query.weight",
            "ple.norm_conv.weight",
            "ple.conv1d.weight",
            "attn_hyper_connection.hc_norm.weight",
        ])
        let layer3 = names.filter { $0.contains(".layers.3.") }
            .map { String($0.dropFirst("language_model.model.layers.3.".count)) }
        #expect(layer3.firstIndex(of: "self_attn.indexer.index_qk_proj.weight")!
                < layer3.firstIndex(of: "self_attn.q_proj.weight")!)

        // The router stays BF16; projections keep their affine companions.
        let router = try #require(plan.resident.entries.first { $0.name.hasSuffix("layers.0.mlp.gate.weight") })
        #expect(router.quantSpec == nil)
        #expect(router.dtype == 1)
        let down = try #require(plan.resident.entries.first {
            $0.name.hasSuffix("layers.0.attn_hyper_connection.input_mix_weight_down.weight")
        })
        #expect(down.quantSpec?.bits == 4)
        #expect(down.sourceScales != nil && down.sourceBiases != nil)
    }

    @Test func planPlacesPLETablesInPageAlignedRegions() throws {
        let plan = try makePlan("ple")
        let arch = SyntheticSnapshot.Qwen4Arch()
        let ple = try #require(plan.ple)
        #expect(ple.layer == 1)
        #expect(ple.tables.map(\.table) == [0, 1, 2, 3])
        #expect(ple.tables.map(\.rows) == arch.tableSizes)
        var end: UInt64 = 0
        for t in ple.tables {
            let rows = UInt64(t.rows)
            #expect(t.columns == 64 && t.bits == 4 && t.groupSize == 64)
            #expect(t.weightsSize == rows * 32)     // 64 4-bit values
            #expect(t.scalesSize == rows * 2)      // one BF16 per group
            #expect(t.biasesSize == rows * 2)
            for offset in [t.weightsOffset, t.scalesOffset, t.biasesOffset] {
                #expect(offset % 16_384 == 0)
            }
            #expect(t.weightsOffset >= end)
            #expect(t.scalesOffset >= t.weightsOffset + t.weightsSize)
            #expect(t.biasesOffset >= t.scalesOffset + t.scalesSize)
            end = t.biasesOffset + t.biasesSize
        }
        #expect(ple.fileSize >= end && ple.fileSize % 16_384 == 0)
        #expect(plan.payloadFiles.map(\.relativePath).last == "ple.bin")
        #expect(plan.payloadBytes == plan.payloadFiles.reduce(0) { $0 + $1.size })
    }

    @Test func expertsUseTheSwitchMLPLayout() throws {
        let plan = try makePlan("experts")
        #expect(plan.layers.count == 4)
        for layer in plan.layers {
            #expect(layer.expertsPerLayer == 4)
            #expect(Set(layer.subTensors.map(\.role)) == ["gate", "up", "down"])
        }
        #expect(plan.hasUniformExpertLayers)
    }

    @Test func missingPLETableIsRejected() throws {
        #expect(throws: RepackError.self) { _ = try makePlan("missing", omitPLETable: 2) }
    }

    @Test func pleTableWithWrongRowCountIsRejected() throws {
        #expect(throws: RepackError.self) { _ = try makePlan("rows", pleTableRows: 100) }
    }

    /// The runtime reads 4-bit tables only; refuse others before the download.
    @Test func pleTablesOfAnotherWidthAreRejected() throws {
        #expect { _ = try makePlan("bits", pleTableBits: 8) } throws: {
            if case RepackError.configurationInvalid(let detail) = $0 { detail.contains("8-bit") } else { false }
        }
    }

    @Test func manifestRecordsQwen4BlockPLEAndBF16Router() throws {
        let plan = try makePlan("manifest")
        let data = try GTurboJSON.encodeManifest(
            plan: plan, modelID: "unknown/snapshot", sourceSnapshotHash: "sha256:0",
            files: [], expertsPerLayer: 4, numLayers: 4,
            expertStride: plan.maxExpertStride,
            bitWidths: GTurboJSON.QuantBitWidths(
                embedding: 4, attention: 4, router: 16, sharedExpert: 4, routedExpert: 4))
        let manifest = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        let arch = manifest["arch"] as! [String: Any]
        #expect(arch["family"] as? String == "qwen4")
        let q = arch["qwen4"] as! [String: Any]
        #expect(q["pleLayer"] as? Int == 1)
        #expect(q["ngramTableSizes"] as? [Int] == [101, 103, 107, 109])
        #expect(q["hcCount"] as? Int == 4)
        let quant = manifest["quant"] as! [String: [String: Any]]
        #expect(quant["router"]?["scheme"] as? String == "none")
        #expect(quant["router"]?["weightBits"] as? Int == 16)
        #expect(quant["routedExpert"]?["scheme"] as? String == "affine")
        let ple = manifest["ple"] as! [String: Any]
        #expect(ple["file"] as? String == "ple.bin")
        #expect(ple["layer"] as? Int == 1)
        #expect((ple["size"] as? NSNumber)?.uint64Value == plan.ple?.fileSize)
        let tables = ple["tables"] as! [[String: Any]]
        #expect(tables.count == 4)
        #expect(tables[3]["rows"] as? Int == 109)
    }

    // MARK: - Helpers

    private func makePlan(_ tag: String, omitPLETable: Int? = nil,
                          pleTableRows: Int? = nil, pleTableBits: Int = 4) throws -> RepackPlan {
        let snapshotDir = temporaryRoot(tag)
        let outputDir = temporaryRoot(tag + "-out")
        defer {
            try? FileManager.default.removeItem(atPath: snapshotDir)
            try? FileManager.default.removeItem(atPath: outputDir)
        }
        let snapshot = try SyntheticSnapshot.buildQwen4(
            at: snapshotDir, omitPLETable: omitPLETable, pleTableRows: pleTableRows,
            pleTableBits: pleTableBits)
        return try RepackPlanner.plan(
            meta: try IndexLoader.load(snapshotDir: snapshotDir),
            arch: try ArchInfo.load(configPath: (snapshotDir as NSString).appendingPathComponent("config.json")),
            shardHeaders: [try parseHeader(path: snapshot.shardPath)],
            outputDir: outputDir)
    }

    private func configPath(_ tag: String) -> String {
        (temporaryRoot(tag) as NSString).appendingPathComponent("config.json")
    }

    /// Text config of `mlx-community/Qwen4-35B-A3B-4bit-text` as published
    /// (keys the installer reads, plus the MTP block it ignores).
    private func writeProductionConfig(to path: String,
                                       mutate: (inout [String: Any]) -> Void) throws {
        var tc: [String: Any] = [
            "model_type": "qwen4_moe_text",
            "attention_bias": false,
            "eos_token_id": 248_044,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "layer_types": (0..<40).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" },
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "moe_intermediate_size": 512,
            "mtp": ["hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1],
            "mtp_num_hidden_layers": 1,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10_000_000,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-6,
            "rope_parameters": ["mrope_interleaved": true, "mrope_section": [11, 11, 10],
                                "partial_rotary_factor": 0.25, "rope_theta": 10_000_000,
                                "rope_type": "default"],
            "shared_expert_intermediate_size": 512,
            "tie_word_embeddings": false,
            "vocab_size": 248_320,
        ]
        mutate(&tc)
        let config: [String: Any] = [
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "eos_token_id": [248_046, 248_044],
            "quantization": ["bits": 4, "group_size": 64, "mode": "affine"],
            "text_config": tc,
        ]
        try JSONSerialization.data(withJSONObject: config, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: path))
    }

    private func temporaryRoot(_ tag: String) -> String {
        let path = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("turbofieldfare-qwen4-plan-\(tag)-\(UUID().uuidString)")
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
