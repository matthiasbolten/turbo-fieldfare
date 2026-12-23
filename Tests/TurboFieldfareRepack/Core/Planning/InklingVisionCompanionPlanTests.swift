import Foundation
import Testing
import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

/// The Inkling 2 image pack plan, from shard headers shaped like the pinned
/// checkpoint's: 422 BF16 tensors, 636,512,256 bytes.
@Suite struct InklingVisionCompanionPlanTests {
    static func towerTensors(dropping: String? = nil,
                             dtype: (String) -> SourceTensor.Dtype = { _ in .bf16 }) -> [SourceTensor] {
        var shapes: [(String, [UInt64])] = [
            ("embeddings.class_embedding", [1_024]),
            ("embeddings.cls_position_embedding", [1_024]),
            ("embeddings.patch_embedding.weight", [1_024, 1_200]),
            ("embeddings.position_embedding.weight", [1_024, 1_024]),
            ("pre_layernorm.weight", [1_024]), ("pre_layernorm.bias", [1_024]),
            ("merger.linear_1.weight", [4_096, 4_096]), ("merger.linear_2.weight", [2_304, 4_096]),
        ]
        for layer in 0..<23 {
            let p = "layers.\(layer)."
            shapes += [
                (p + "lambda_1", [1_024]), (p + "lambda_2", [1_024]),
                (p + "layernorm_before.weight", [1_024]), (p + "layernorm_before.bias", [1_024]),
                (p + "layernorm_after.weight", [1_024]), (p + "layernorm_after.bias", [1_024]),
                (p + "mlp.fc1.weight", [4_096, 1_024]), (p + "mlp.fc1.bias", [4_096]),
                (p + "mlp.fc2.weight", [1_024, 4_096]), (p + "mlp.fc2.bias", [1_024]),
            ]
            for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                shapes += [(p + "self_attn.\(proj).weight", [1_024, 1_024]),
                           (p + "self_attn.\(proj).bias", [1_024])]
            }
        }
        var offset: UInt64 = 1_000
        // Reverse alphabetical, so the plan has to sort them itself.
        return shapes.sorted { $0.0 > $1.0 }.compactMap { local, shape in
            let name = "model.vision_tower." + local
            guard name != dropping else { return nil }
            let d = dtype(name)
            let size = shape.reduce(1, *) * UInt64(d.elementBytes)
            defer { offset += size }
            return SourceTensor(name: name, shardPath: "model-00004-of-00004.safetensors",
                                dtype: d, shape: shape, absoluteOffset: offset, sizeBytes: size)
        }
    }

    static func plan(_ tensors: [SourceTensor]) throws -> VisionPackPlan {
        let text = SourceTensor(name: "model.language_model.norm.weight", shardPath: "s",
                                dtype: .bf16, shape: [2_304], absoluteOffset: 0, sizeBytes: 4_608)
        let meta = IndexLoader.SourceMetadata(
            indexPath: "index", configPath: "config", indexSha256Hex: "",
            weightMap: [:], baseBits: 4, baseGroupSize: 64, baseMode: "affine",
            bitsOverrides: [:], shardFilenames: [])
        let header = Safetensors.Header(path: "shard", payloadBaseOffset: 0,
                                        tensors: tensors + [text])
        return try RepackPlanner.planVisionCompanion(meta: meta, shardHeaders: [header],
                                                     kind: .inkling2)
    }

    @Test func ordersTheTowerByExecution() throws {
        let plan = try Self.plan(Self.towerTensors())
        #expect(plan.entries.count == 422)
        #expect(plan.sourcePayloadBytes == 636_512_256)
        let names = plan.entries.map { String($0.source.name.dropFirst("model.vision_tower.".count)) }
        #expect(names.prefix(6) == ["embeddings.class_embedding", "embeddings.cls_position_embedding",
                                    "embeddings.patch_embedding.weight",
                                    "embeddings.position_embedding.weight",
                                    "pre_layernorm.bias", "pre_layernorm.weight"])
        // Layer 2 before layer 10: numeric, not lexical.
        let layerOrder = names.compactMap { name -> Int? in
            guard name.hasPrefix("layers.") else { return nil }
            return Int(name.split(separator: ".")[1])
        }
        #expect(layerOrder == layerOrder.sorted())
        #expect(names.suffix(2) == ["merger.linear_1.weight", "merger.linear_2.weight"])
        for (index, entry) in plan.entries.enumerated() {
            #expect(entry.executionPosition == index)
            #expect(entry.fileOffset % GTurboVisionFormatV1.alignmentBytes == 0)
            #expect(entry.quantSpec == nil)
        }
        #expect(plan.weightsFileSize == plan.entries.last!.fileOffset + plan.entries.last!.source.sizeBytes)
    }

    @Test func rejectsAMissingTensor() {
        #expect(throws: RepackError.self) {
            _ = try Self.plan(Self.towerTensors(dropping: "model.vision_tower.layers.7.lambda_2"))
        }
    }

    @Test func rejectsANonBF16Tensor() {
        // Same count and same bytes, only the dtype differs.
        let tensors = Self.towerTensors(dtype: { $0.hasSuffix("layers.3.mlp.fc1.bias") ? .fp16 : .bf16 })
        #expect(throws: RepackError.self) { _ = try Self.plan(tensors) }
    }

    @Test func processorConfigIsCanonicalAndChecked() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling-processor-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let vision: [String: Any] = [
            "model_type": "inkling2_vision", "text_hidden_size": 2_304, "temporal_patch_size": 2,
            "native_patch_size": 20, "adapter_merge_size": 2, "projection_hidden_dim": 4_096,
            "projector_bias": false, "hidden_size": 1_024, "num_hidden_layers": 23,
            "num_attention_heads": 16, "mlp_ratio": 4.0, "posemb_grid_size": 32,
            "layer_norm_eps": 1e-5,
        ]
        func write(_ vision: [String: Any]) throws -> String {
            let path = dir.appendingPathComponent("config-\(UUID().uuidString).json").path
            try JSONSerialization.data(withJSONObject: ["vision_config": vision, "model_type": "x"])
                .write(to: URL(fileURLWithPath: path))
            return path
        }
        let first = try InklingVisionProcessorConfig.data(sourceConfigPath: try write(vision))
        let second = try InklingVisionProcessorConfig.data(sourceConfigPath: try write(vision))
        #expect(first == second)
        let parsed = try #require(try JSONSerialization.jsonObject(with: first) as? [String: Any])
        #expect(parsed["image_token_id"] as? Int == 200_054)
        #expect(parsed["patch_size"] as? Int == 20)
        var changed = vision
        changed["num_hidden_layers"] = 24
        #expect(throws: RepackError.self) {
            _ = try InklingVisionProcessorConfig.data(sourceConfigPath: try write(changed))
        }
        changed = vision
        changed["projector_bias"] = 0   // a number is not the boolean false
        #expect(throws: RepackError.self) {
            _ = try InklingVisionProcessorConfig.data(sourceConfigPath: try write(changed))
        }
    }

    @Test func familyComesFromTheTextManifest() {
        #expect(VisionCompanionKind.forTextFamily(nil) == .gemma4)
        #expect(VisionCompanionKind.forTextFamily("gemma4") == .gemma4)
        #expect(VisionCompanionKind.forTextFamily("inkling2") == .inkling2)
        #expect(VisionCompanionKind.forTextFamily("qwen36") == .qwen36)
        #expect(VisionCompanionKind.forTextFamily("qwen4") == .qwen4)
        #expect(VisionCompanionKind.forTextFamily("unknown") == nil)
        #expect(VisionCompanionKind.inkling2.artifactKind == "inkling2_vision_companion")
        #expect(VisionCompanionKind.gemma4.artifactKind == "gemma4_vision_companion")
    }
}

/// A local build must not destroy an interrupted download's state. Needs the
/// local checkpoint and text model; skipped without them.
@Suite(.enabled(if: FileManager.default.fileExists(atPath: "scratch/inkling2-mlx/config.json")
                && FileManager.default.fileExists(atPath: "scratch/inkling2.gturbo/manifest.json")))
struct InklingVisionLocalBuildTests {
    @Test func refusesToReplaceAnInterruptedDownload() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling-local-build-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let output = dir.appendingPathComponent("inkling2.vision.gturbo").path
        let partial = output + ".partial"
        let checkpoint = output + ".resume.json"
        try FileManager.default.createDirectory(atPath: partial, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: URL(fileURLWithPath: checkpoint))
        #expect(throws: RepackError.self) {
            _ = try VisionPackWriter.write(options: VisionPackWriteOptions(
                inputDirectory: "scratch/inkling2-mlx", textModelDirectory: "scratch/inkling2.gturbo",
                outputDirectory: output, sourceRevision: VisionCompanionKind.inkling2.source.revision,
                overwrite: true))
        }
        // Both halves of the download state are still there, untouched.
        #expect(FileManager.default.fileExists(atPath: partial))
        #expect(try Data(contentsOf: URL(fileURLWithPath: checkpoint)) == Data("{}".utf8))
        #expect(!FileManager.default.fileExists(atPath: output))
    }
}
