import Darwin
import Foundation
import Testing
@testable import TurboFieldfareFormat
@testable import TurboFieldfareRepackCore

/// The Qwen image pack plan, from shard headers shaped like the pinned
/// checkpoints': 333 BF16 tensors, 893,142,496 bytes, between text tensors.
@Suite struct QwenVisionCompanionPlanTests {
    /// The tower's tensors with the shapes the pinned revision has (phase 0,
    /// `scratch/qwen36-vision-src/source.json`); the layout hash in the plan
    /// test below checks that they do.
    static func towerShapes(_ kind: VisionCompanionKind = .qwen36) -> [(String, [UInt64])] {
        var shapes: [(String, [UInt64])] = [
            ("patch_embed.proj.weight", kind == .qwen4 ? [1_152, 1_536] : [1_152, 2, 16, 16, 3]),
            ("patch_embed.proj.bias", [1_152]),
            ("pos_embed.weight", [2_304, 1_152]),
            ("merger.norm.weight", [1_152]), ("merger.norm.bias", [1_152]),
            ("merger.linear_fc1.weight", [4_608, 4_608]), ("merger.linear_fc1.bias", [4_608]),
            ("merger.linear_fc2.weight", [2_048, 4_608]), ("merger.linear_fc2.bias", [2_048]),
        ]
        for block in 0..<27 {
            let p = "blocks.\(block)."
            shapes += [
                (p + "norm1.weight", [1_152]), (p + "norm1.bias", [1_152]),
                (p + "norm2.weight", [1_152]), (p + "norm2.bias", [1_152]),
                (p + "attn.qkv.weight", [3_456, 1_152]), (p + "attn.qkv.bias", [3_456]),
                (p + "attn.proj.weight", [1_152, 1_152]), (p + "attn.proj.bias", [1_152]),
                (p + "mlp.linear_fc1.weight", [4_304, 1_152]), (p + "mlp.linear_fc1.bias", [4_304]),
                (p + "mlp.linear_fc2.weight", [1_152, 4_304]), (p + "mlp.linear_fc2.bias", [1_152]),
            ]
        }
        return shapes
    }

    static func towerTensors(
        kind: VisionCompanionKind = .qwen36,
        dropping: String? = nil,
        dtype: (String) -> SourceTensor.Dtype = { _ in .bf16 },
        shape: (String, [UInt64]) -> [UInt64] = { $1 }
    ) -> [SourceTensor] {
        var offset: UInt64 = 1_000
        // Reverse alphabetical, so the plan has to sort them itself.
        return towerShapes(kind).sorted { $0.0 > $1.0 }.compactMap { local, original in
            let name = kind.qwenIdentity!.pins.tensorPrefix + local
            guard name != dropping else { return nil }
            let d = dtype(name)
            let s = shape(name, original)
            let size = s.reduce(1, *) * UInt64(d.elementBytes)
            defer { offset += size + 4_096 }   // text tensors in between
            return SourceTensor(name: name, shardPath: "model-00001-of-00004.safetensors",
                                dtype: d, shape: s, absoluteOffset: offset, sizeBytes: size)
        }
    }

    static func plan(_ tensors: [SourceTensor],
                     kind: VisionCompanionKind = .qwen36) throws -> VisionPackPlan {
        let text = SourceTensor(name: "language_model.model.norm.weight", shardPath: "s",
                                dtype: .bf16, shape: [2_048], absoluteOffset: 0, sizeBytes: 4_096)
        let meta = IndexLoader.SourceMetadata(
            indexPath: "index", configPath: "config", indexSha256Hex: "",
            weightMap: [:], baseBits: 4, baseGroupSize: 64, baseMode: "affine",
            bitsOverrides: [:], shardFilenames: [])
        let header = Safetensors.Header(path: "shard", payloadBaseOffset: 0,
                                        tensors: tensors + [text])
        return try RepackPlanner.planVisionCompanion(meta: meta, shardHeaders: [header],
                                                     kind: kind)
    }

    @Test(arguments: [VisionCompanionKind.qwen36, .qwen4])
    func ordersTheTowerByExecution(kind: VisionCompanionKind) throws {
        let identity = try #require(kind.qwenIdentity)
        let tensors = Self.towerTensors(kind: kind)
        #expect(QwenVisionPackIdentity.layoutSHA256(of: tensors) == identity.layoutSHA256)
        let plan = try Self.plan(tensors, kind: kind)
        #expect(plan.entries.count == 333)
        #expect(plan.sourcePayloadBytes == 893_142_496)
        #expect(plan.weightsFileSize == identity.pins.weightsBytes)
        let names = plan.entries.map { String($0.source.name.dropFirst(identity.pins.tensorPrefix.count)) }
        #expect(names.prefix(3) == ["patch_embed.proj.bias", "patch_embed.proj.weight",
                                    "pos_embed.weight"])
        // Block 2 before block 10: numeric, not lexical.
        let blockOrder = names.compactMap { name -> Int? in
            guard name.hasPrefix("blocks.") else { return nil }
            return Int(name.split(separator: ".")[1])
        }
        #expect(blockOrder.count == 27 * 12)
        #expect(blockOrder == blockOrder.sorted())
        #expect(names.suffix(6).allSatisfy { $0.hasPrefix("merger.") })
        for (index, entry) in plan.entries.enumerated() {
            #expect(entry.executionPosition == index)
            #expect(entry.fileOffset % GTurboVisionFormatV1.alignmentBytes == 0)
            #expect(entry.quantSpec == nil)
        }
        // The regions the verifier pins are the ones this plan writes.
        #expect(QwenVisionPackIdentity.regionsSHA256(of: QwenVisionPackVerifierTests.regions(plan))
                == identity.pins.regionsSHA256)
    }

    /// One model's tower is not planned for the other: the names differ, and
    /// under the right names the weights and the source still do.
    @Test func theTwoQwenTowersAreNotInterchangeable() throws {
        #expect(throws: RepackError.self) { _ = try Self.plan(Self.towerTensors(kind: .qwen36), kind: .qwen4) }
        #expect(throws: RepackError.self) { _ = try Self.plan(Self.towerTensors(kind: .qwen4), kind: .qwen36) }
        let (a, b) = (GTurboQwenVisionPinsV1.qwen36, GTurboQwenVisionPinsV1.qwen4)
        #expect(a.artifactKind != b.artifactKind)
        #expect(a.weightsSHA256 != b.weightsSHA256)
        #expect(a.sourceIndexSHA256 != b.sourceIndexSHA256)
        #expect(a.processorSHA256 != b.processorSHA256)
        #expect(throws: RepackError.self) {
            try QwenVisionPackIdentity.qwen4.checkWeights(size: a.weightsBytes, sha256: a.weightsSHA256)
        }
    }

    @Test func rejectsAMissingTensor() {
        #expect(throws: RepackError.self) {
            _ = try Self.plan(Self.towerTensors(dropping: "vision_tower.blocks.7.norm2.bias"))
        }
    }

    @Test func rejectsANonBF16Tensor() {
        // Same count and same bytes, only the dtype differs.
        let tensors = Self.towerTensors(dtype: { $0.hasSuffix("blocks.3.mlp.linear_fc1.bias") ? .fp16 : .bf16 })
        #expect(throws: RepackError.self) { _ = try Self.plan(tensors) }
    }

    @Test func rejectsATransposedTensor() {
        // Same count, dtype and bytes: only the layout hash sees it.
        let tensors = Self.towerTensors(shape: { name, shape in
            name == "vision_tower.blocks.5.mlp.linear_fc2.weight" ? shape.reversed() : shape
        })
        #expect(tensors.reduce(0) { $0 + $1.sizeBytes } == 893_142_496)
        #expect(throws: RepackError.self) { _ = try Self.plan(tensors) }
    }

    @Test func rejectsWeightsThatAreNotThePinnedOnes() throws {
        let identity = QwenVisionPackIdentity.qwen36
        try identity.checkWeights(size: identity.pins.weightsBytes,
                                  sha256: identity.pins.weightsSHA256.uppercased())
        #expect(throws: RepackError.self) {
            try identity.checkWeights(
                size: identity.pins.weightsBytes, sha256: String(repeating: "0", count: 64))
        }
        #expect(throws: RepackError.self) {
            try identity.checkWeights(
                size: identity.pins.weightsBytes - 1, sha256: identity.pins.weightsSHA256)
        }
    }

    @Test func familyComesFromTheTextManifest() {
        #expect(VisionCompanionKind.forTextFamily("qwen36") == .qwen36)
        #expect(VisionCompanionKind.qwen36.artifactKind == "qwen36_vision_companion")
        #expect(VisionCompanionKind.qwen36.source == VisionPackSource(SupportedModelSource.qwen36))
        #expect(GTurboVisionFormatV1.supportedArtifactKinds.contains("qwen36_vision_companion"))
        #expect(VisionCompanionKind.forTextFamily("qwen4") == .qwen4)
        #expect(VisionCompanionKind.qwen4.artifactKind == "qwen4_vision_companion")
        #expect(GTurboVisionFormatV1.supportedArtifactKinds.contains("qwen4_vision_companion"))
    }

    /// Qwen4's tower comes from the multimodal conversion, not from the
    /// text-only repository its text model is installed from; that source is
    /// not offered as a text model.
    @Test func qwen4sTowerHasItsOwnSource() {
        let source = VisionCompanionKind.qwen4.source
        #expect(source.repoID == "mlx-community/Qwen4-35B-A3B-4bit")
        #expect(SupportedModelSource.qwen4.repoID == source.repoID + "-text")
        #expect(source.sourceIndexSHA256 != SupportedModelSource.qwen4.sourceIndexSHA256)
        #expect(SourceFingerprint.modelID(forIndexSha256: source.sourceIndexSHA256) == nil)
    }
}

/// `processor_config.json` from the checkpoint's `config.json` and
/// `preprocessor_config.json`.
@Suite struct QwenVisionProcessorConfigTests {
    static var vision: [String: Any] { [
        "model_type": "qwen3_5_moe", "depth": 27, "hidden_size": 1_152, "num_heads": 16,
        "intermediate_size": 4_304, "hidden_act": "gelu_pytorch_tanh", "patch_size": 16,
        "temporal_patch_size": 2, "spatial_merge_size": 2, "in_channels": 3,
        "out_hidden_size": 2_048, "num_position_embeddings": 2_304,
        "deepstack_visual_indexes": [Int](), "initializer_range": 0.02,
    ] }
    static var config: [String: Any] { [
        "model_type": "qwen3_5_moe", "image_token_id": 248_056,
        "vision_start_token_id": 248_053, "vision_end_token_id": 248_054,
        "vision_config": vision,
    ] }
    static var preprocessor: [String: Any] { [
        "size": ["shortest_edge": 65_536, "longest_edge": 16_777_216],
        "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        "do_rescale": true, "rescale_factor": 1.0 / 255.0,
        "image_processor_type": "Qwen2VLImageProcessorFast",
    ] }

    let dir: URL

    init() throws {
        dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen-processor-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    private func write(_ object: [String: Any]) throws -> String {
        let path = dir.appendingPathComponent("\(UUID().uuidString).json").path
        try JSONSerialization.data(withJSONObject: object).write(to: URL(fileURLWithPath: path))
        return path
    }

    private func data(config: [String: Any] = config,
                      preprocessor: [String: Any] = preprocessor,
                      pins: GTurboQwenVisionPinsV1 = .qwen36) throws -> Data {
        try QwenVisionProcessorConfig.data(sourceConfigPath: try write(config),
                                           preprocessorPath: try write(preprocessor), pins: pins)
    }

    private func rejects(config: [String: Any] = config,
                         preprocessor: [String: Any] = preprocessor) {
        #expect(throws: RepackError.self) {
            _ = try data(config: config, preprocessor: preprocessor)
        }
    }

    @Test func isCanonicalAndCarriesTheRuntimeValues() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        let first = try data()
        #expect(first == (try data()))
        let parsed = try #require(try JSONSerialization.jsonObject(with: first) as? [String: Any])
        #expect(parsed["processor"] as? String == "qwen36")
        #expect(parsed["image_token_id"] as? Int == 248_056)
        #expect(parsed["max_pixels"] as? Int == 1_048_576)
        #expect(parsed["min_pixels"] as? Int == 65_536)
        #expect(parsed["patch_size"] as? Int == 16)
        #expect(parsed["alpha_background_rgb"] as? [Int] == [255, 255, 255])
        // The other spelling of the pixel bounds gives the same pack file.
        var other = Self.preprocessor
        other["size"] = nil
        other["min_pixels"] = 65_536
        other["max_pixels"] = 16_777_216
        #expect(try data(preprocessor: other) == first)
        // The pack file is the canonical one the verifier compares against.
        #expect(first == QwenVisionProcessorConfig.canonicalData(for: .qwen36))
        // The frozen v1 bytes: those of the installed pack.
        #expect(first.count == 1_272)
        #expect(QwenVisionPackIdentity.sha256(first)
                == "fe1b04ec5ad5cfcba4564f05c3326108ba8c8c79ee0dd46bdb3fc43b4301fdd1")
        // And they say what the values the installer checked say.
        let frozen = try JSONSerialization.jsonObject(with: first) as? NSDictionary
        #expect(frozen == (QwenVisionProcessorConfig.canonicalObject(for: .qwen36) as NSDictionary))
        var bicubic = Self.preprocessor
        bicubic["resample"] = 3
        bicubic["processor_class"] = "Qwen3VLProcessor"
        #expect(try data(preprocessor: bicubic) == first)
    }

    /// The runtime checks packs against `GTurboQwenVisionPinsV1`; those pins
    /// must name the source the installer pins and the bytes it writes.
    @Test func runtimePinsMatchTheInstaller() throws {
        for kind in [VisionCompanionKind.qwen36, .qwen4] {
            let pins = try #require(kind.qwenIdentity).pins
            #expect(pins.repoID == kind.source.repoID)
            #expect(pins.revision == kind.source.revision)
            #expect(pins.sourceIndexSHA256 == kind.source.sourceIndexSHA256)
            #expect(pins.artifactKind == kind.artifactKind)
            let canonical = QwenVisionProcessorConfig.canonicalData(for: pins)
            #expect(UInt64(canonical.count) == pins.processorBytes)
            #expect(QwenVisionPackIdentity.sha256(canonical) == pins.processorSHA256)
        }
    }

    /// Qwen4's `config.json` names its own vision model type, and its
    /// `preprocessor_config.json` has only these keys.
    @Test func qwen4WritesItsOwnProcessorFile() throws {
        defer { try? FileManager.default.removeItem(at: dir) }
        var vision = Self.vision
        vision["model_type"] = "qwen4_moe_vision"
        var config = Self.config
        config["model_type"] = "qwen4_moe"
        config["vision_config"] = vision
        var pre = Self.preprocessor
        pre["do_rescale"] = nil
        pre["rescale_factor"] = nil
        let written = try data(config: config, preprocessor: pre, pins: .qwen4)
        #expect(written == QwenVisionProcessorConfig.canonicalData(for: .qwen4))
        let parsed = try JSONSerialization.jsonObject(with: written) as? NSDictionary
        #expect(parsed == (QwenVisionProcessorConfig.canonicalObject(for: .qwen4) as NSDictionary))
        #expect(parsed?["processor"] as? String == "qwen4")
        // Neither model's config passes for the other's.
        #expect(throws: RepackError.self) { _ = try data(config: config, preprocessor: pre, pins: .qwen36) }
        #expect(throws: RepackError.self) { _ = try data(pins: .qwen4) }
    }

    @Test func rejectsAChangedVisionConfig() {
        defer { try? FileManager.default.removeItem(at: dir) }
        for (key, value) in [("depth", 28), ("hidden_act", "gelu"),
                             ("deepstack_visual_indexes", [8]), ("rope_theta", 10_000)] as [(String, Any)] {
            var vision = Self.vision
            vision[key] = value
            var config = Self.config
            config["vision_config"] = vision
            rejects(config: config)
        }
        var config = Self.config
        config["image_token_id"] = 248_055
        rejects(config: config)
        config = Self.config
        config["vision_config"] = nil
        rejects(config: config)
    }

    @Test func rejectsAChangedPreprocessor() {
        defer { try? FileManager.default.removeItem(at: dir) }
        let changes: [(String, Any?)] = [
            ("patch_size", 14), ("merge_size", 1), ("image_mean", [0.48, 0.46, 0.41]),
            ("size", ["shortest_edge": 3_136, "longest_edge": 16_777_216]),
            ("size", nil), ("do_rescale", false), ("do_normalize", 1),
            ("rescale_factor", 1.0 / 256.0), ("temporal_patch_size", true),
            ("image_processor_type", "SiglipImageProcessor"), ("processor_class", "LlavaProcessor"),
            ("resample", 2),
        ]
        for (key, value) in changes {
            var pre = Self.preprocessor
            pre[key] = value
            rejects(preprocessor: pre)
        }
        var pre = Self.preprocessor
        pre["max_pixels"] = 1_048_576   // the second spelling must agree too
        rejects(preprocessor: pre)
    }
}

/// The verifier binds a Qwen pack to a text model of its own family and the
/// pinned weights. The weights file is sparse, so the test writes metadata
/// only.
@Suite struct QwenVisionPackVerifierTests {
    struct Fixture {
        let root: URL
        let text: URL
        let pack: URL
    }

    private func hash(_ data: Data) -> String {
        var stream = Sha256Stream()
        data.withUnsafeBytes { stream.update($0) }
        return stream.finalizeHexString()
    }

    static func regions(_ plan: VisionPackPlan) -> [GTurboVisionTensorRegionV1] {
        plan.entries.map { entry in
            GTurboVisionTensorRegionV1(
                name: entry.source.name, executionPosition: entry.executionPosition,
                offset: entry.fileOffset, size: entry.source.sizeBytes,
                shape: entry.source.shape, dtype: .bf16)
        }
    }

    private func makeFixture(textFamily: String?,
                             kind: VisionCompanionKind = .qwen36,
                             artifactKind: String? = nil,
                             weightsSHA: String? = nil,
                             weightsOnDisk: UInt64 = GTurboQwenVisionPinsV1.qwen36.weightsBytes,
                             processor: Data? = nil,
                             processorConfigSHA: String? = nil,
                             revision: String? = nil,
                             regions edit: ([GTurboVisionTensorRegionV1]) -> [GTurboVisionTensorRegionV1] = { $0 }
    ) throws -> Fixture {
        let pins = kind.qwenIdentity!.pins
        let artifactKind = artifactKind ?? pins.artifactKind
        let revision = revision ?? pins.revision
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen-vision-verify-\(UUID().uuidString)")
        let text = root.appendingPathComponent("qwen36.gturbo", isDirectory: true)
        let pack = root.appendingPathComponent("qwen36.vision.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: text, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: pack, withIntermediateDirectories: true)

        let textManifest = GTurboManifestV1(
            flags: [:], modelID: "fixture/text", sourceSnapshotHash: "text-snapshot",
            arch: GTurboManifestArchV1(
                hiddenSize: 1, ffnIntermediate: 1, moeIntermediateSize: 1,
                numHeads: 1, numKVHeads: 1, numFullKVHeads: 1,
                headDim: 1, fullHeadDim: 1, vocabSize: 1,
                slidingWindow: 1, finalLogitSoftcap: 1,
                ropeTheta: 1, fullRopeTheta: 1, partialRotaryFactor: 1,
                numLayers: 1, numExperts: 1, topKExperts: 1,
                tieWordEmbeddings: true, attentionKEqV: true,
                hiddenActivation: "gelu", fullAttentionLayerMask: [0],
                family: textFamily),
            quant: nil, files: [:], expertsPerLayer: 1,
            numLayers: 1, expertStride: 16_384,
            bitWidthOverridesHonored: nil)
        let textData = try GTurboManifestCodec.encode(textManifest)
        try textData.write(to: text.appendingPathComponent("manifest.json"))
        let textSHA = hash(textData)

        let plan = try QwenVisionCompanionPlanTests.plan(
            QwenVisionCompanionPlanTests.towerTensors(kind: kind), kind: kind)
        let weightsPath = pack.appendingPathComponent(GTurboVisionFormatV1.weightsFile).path
        let fd = open(weightsPath, O_RDWR | O_CREAT | O_TRUNC, 0o600)
        #expect(fd >= 0)
        #expect(ftruncate(fd, off_t(weightsOnDisk)) == 0)
        close(fd)
        let processor = processor ?? QwenVisionProcessorConfig.canonicalData(for: pins)
        try processor.write(to: pack.appendingPathComponent(GTurboVisionFormatV1.processorFile))
        let files = [
            GTurboVisionFormatV1.weightsFile: GTurboManifestFileV1(
                size: pins.weightsBytes, sha256: weightsSHA ?? pins.weightsSHA256),
            GTurboVisionFormatV1.processorFile: GTurboManifestFileV1(
                size: UInt64(processor.count), sha256: hash(processor)),
        ]
        let manifest = GTurboVisionManifestV1(
            artifactKind: artifactKind,
            modelID: pins.repoID, sourceRevision: revision,
            sourceIndexSha256: pins.sourceIndexSHA256,
            processorConfigSha256: processorConfigSHA ?? hash(processor),
            compatibleTextSourceSnapshotHash: "text-snapshot",
            compatibleTextManifestSha256: textSHA,
            files: files,
            tensors: edit(Self.regions(plan)))
        let manifestData = try GTurboVisionManifestCodec.encode(manifest)
        try manifestData.write(to: pack.appendingPathComponent(GTurboVisionFormatV1.manifestFile))
        let receipt = GTurboVisionReceiptV1(
            artifactKind: artifactKind,
            manifestSha256: hash(manifestData),
            companionDirectoryPath: pack.standardizedFileURL.path,
            compatibleTextManifestSha256: textSHA,
            sourceRepoID: pins.repoID, sourceRevision: revision,
            verificationTimestamp: "fixture", toolVersion: "fixture",
            files: files.merging([
                GTurboVisionFormatV1.manifestFile: GTurboManifestFileV1(
                    size: UInt64(manifestData.count), sha256: hash(manifestData))
            ]) { _, new in new })
        try GTurboVisionReceiptCodec.encode(receipt)
            .write(to: pack.appendingPathComponent(GTurboVisionFormatV1.receiptFile))
        return Fixture(root: root, text: text, pack: pack)
    }

    private func verify(_ fixture: Fixture, weights: Bool = false) throws {
        _ = try VisionPackVerifier.verify(directory: fixture.pack,
                                          textModelDirectory: fixture.text,
                                          verifyWeights: weights)
    }

    /// Each one keeps the manifest and receipt hashes consistent, so only the
    /// Qwen checks can catch it, and they run without hashing the weights.
    @Test(arguments: ["swapped-names", "empty-processor", "other-revision",
                      "processor-binding", "merged-regions", "missing-region"])
    func rejectsAPackThatDescribesThePinnedWeightsWrongly(change: String) throws {
        let fixture: Fixture
        switch change {
        case "swapped-names":
            // Two tensors of the same size and shape trade names.
            fixture = try makeFixture(textFamily: "qwen36", regions: { regions in
                regions.map { r in
                    let swap = ["vision_tower.blocks.0.norm1.bias": "vision_tower.blocks.0.norm1.weight",
                                "vision_tower.blocks.0.norm1.weight": "vision_tower.blocks.0.norm1.bias"]
                    return GTurboVisionTensorRegionV1(
                        name: swap[r.name] ?? r.name, executionPosition: r.executionPosition,
                        offset: r.offset, size: r.size, shape: r.shape, dtype: r.dtype)
                }
            })
        case "empty-processor":
            fixture = try makeFixture(textFamily: "qwen36", processor: Data("{}".utf8))
        case "merged-regions":
            // The last two regions folded into one whose name carries the
            // fingerprint's separators: the joined fingerprint text is the
            // same, so only the count and name checks can refuse it.
            fixture = try makeFixture(textFamily: "qwen36", regions: { regions in
                let a = regions[regions.count - 2], b = regions[regions.count - 1]
                let name = "\(a.name)|\(a.offset)|\(a.size)|\(a.dtype.rawValue)|"
                    + a.shape.map(String.init).joined(separator: ",")
                    + "\n\(b.executionPosition)|\(b.name)"
                let merged = GTurboVisionTensorRegionV1(
                    name: name, executionPosition: a.executionPosition,
                    offset: b.offset, size: b.size, shape: b.shape, dtype: b.dtype)
                let result = Array(regions.dropLast(2)) + [merged]
                #expect(QwenVisionPackIdentity.regionsSHA256(of: result)
                        == GTurboQwenVisionPinsV1.qwen36.regionsSHA256)
                return result
            })
        case "missing-region":
            fixture = try makeFixture(textFamily: "qwen36", regions: { Array($0.dropLast()) })
        case "other-revision":
            fixture = try makeFixture(textFamily: "qwen36", revision: String(repeating: "a", count: 40))
        default:
            fixture = try makeFixture(textFamily: "qwen36",
                                      processorConfigSHA: String(repeating: "2", count: 64))
        }
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        #expect(throws: (any Error).self) { try verify(fixture) }
    }

    @Test func hashingTheWeightsFindsWrongBytes() throws {
        // The sparse file is all zeros, not the pinned tower.
        let fixture = try makeFixture(textFamily: "qwen36")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        try verify(fixture)
        #expect(throws: RepackError.self) { try verify(fixture, weights: true) }
    }

    @Test(arguments: [VisionCompanionKind.qwen36, .qwen4])
    func acceptsTheQwenPackBesideItsTextModel(kind: VisionCompanionKind) throws {
        let fixture = try makeFixture(textFamily: kind.rawValue, kind: kind)
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        try verify(fixture)
    }

    /// The two Qwen packs have one shape, and still neither fits the other's
    /// text model, under its own kind or relabelled.
    @Test(arguments: [(VisionCompanionKind.qwen36, VisionCompanionKind.qwen4), (.qwen4, .qwen36)])
    func rejectsTheOtherQwensPack(text: VisionCompanionKind, pack: VisionCompanionKind) throws {
        for artifactKind in [pack.artifactKind, text.artifactKind] {
            let fixture = try makeFixture(textFamily: text.rawValue, kind: pack, artifactKind: artifactKind)
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            #expect(throws: RepackError.self) { try verify(fixture) }
        }
    }

    @Test(arguments: [nil, "inkling2"] as [String?])
    func rejectsTheQwenPackBesideAnotherTextModel(family: String?) throws {
        let fixture = try makeFixture(textFamily: family)
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        #expect(throws: RepackError.self) { try verify(fixture) }
    }

    @Test(arguments: [GTurboVisionFormatV1.artifactKind, GTurboVisionFormatV1.inkling2ArtifactKind])
    func rejectsAnotherFamilysPackBesideAQwenTextModel(kind: String) throws {
        let fixture = try makeFixture(textFamily: "qwen36", artifactKind: kind)
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        #expect(throws: RepackError.self) { try verify(fixture) }
    }

    @Test func rejectsWeightsOtherThanThePinnedOnes() throws {
        let fixture = try makeFixture(textFamily: "qwen36",
                                      weightsSHA: String(repeating: "1", count: 64))
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        #expect(throws: RepackError.self) { try verify(fixture) }
    }

    @Test func rejectsATruncatedWeightsFile() throws {
        let fixture = try makeFixture(textFamily: "qwen36",
                                      weightsOnDisk: GTurboQwenVisionPinsV1.qwen36.weightsBytes - 16_384)
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        #expect(throws: RepackError.self) { try verify(fixture) }
    }

    @Test func rejectsAnUnreadableManifest() throws {
        let fixture = try makeFixture(textFamily: "qwen36")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        try Data("{\"magic\":".utf8)
            .write(to: fixture.pack.appendingPathComponent(GTurboVisionFormatV1.manifestFile))
        #expect(throws: (any Error).self) { try verify(fixture) }
    }
}

/// A download whose weights are not the pinned ones starts over on the next
/// `--resume`: no completed ranges, a zero-filled weights file (copies only
/// write tensor regions, so damage in the padding would otherwise survive),
/// and no pack metadata that could look ready to activate.
@Suite struct QwenVisionRestartAfterMismatchTests {
    @Test func dropsRangesZeroesTheWeightsAndRemovesMetadata() throws {
        let parent = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen-restart-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: parent) }
        let paths = try RemoteInstallPaths(
            outputDirectory: parent.appendingPathComponent("qwen36.vision.gturbo").path)
        let partial = URL(fileURLWithPath: paths.partialDirectory)
        try FileManager.default.createDirectory(at: partial, withIntermediateDirectories: true)
        let size = 3 * 16_384
        // A damaged byte in what would be alignment padding.
        var bytes = Data(repeating: 7, count: size)
        bytes[20_000] = 0xFF
        try bytes.write(to: partial.appendingPathComponent(GTurboVisionFormatV1.weightsFile))
        for name in [GTurboVisionFormatV1.manifestFile, GTurboVisionFormatV1.receiptFile,
                     GTurboVisionFormatV1.processorFile] {
            try Data("{}".utf8).write(to: partial.appendingPathComponent(name))
        }
        var checkpoint = RemoteInstallCheckpoint(
            repoID: "r", requestedRevision: "v", resolvedCommit: String(repeating: "a", count: 40),
            sourceIndexSHA256: String(repeating: "b", count: 64),
            planFingerprint: String(repeating: "c", count: 64), totalSourceBytes: UInt64(size),
            completedRanges: [RemoteCompletedRange(
                id: "range-0", destinationDigest: String(repeating: "d", count: 64),
                sourceBytes: 16_384, destinationBytes: 16_384)])
        try checkpoint.write(to: paths.checkpointFile, parentDirectory: paths.parentDirectory)
        #expect(try RemoteInstallCheckpoint.load(from: paths.checkpointFile).completedRanges.count == 1)

        try RemoteVisionPackInstaller.restartAfterWeightsMismatch(
            paths: paths, weightsSize: UInt64(size), checkpoint: &checkpoint)

        let weights = try Data(contentsOf: partial.appendingPathComponent(GTurboVisionFormatV1.weightsFile))
        #expect(weights.count == size)
        #expect(weights.allSatisfy { $0 == 0 })
        #expect(!FileManager.default.fileExists(
            atPath: partial.appendingPathComponent(GTurboVisionFormatV1.manifestFile).path))
        #expect(!FileManager.default.fileExists(
            atPath: partial.appendingPathComponent(GTurboVisionFormatV1.receiptFile).path))
        #expect(checkpoint.completedRanges.isEmpty)
        let reloaded = try RemoteInstallCheckpoint.load(from: paths.checkpointFile)
        #expect(reloaded.completedRanges.isEmpty)
        #expect(reloaded.repoID == "r" && reloaded.planFingerprint == checkpoint.planFingerprint)
    }
}

/// Publishing swaps the output into place and removes what was there, so an
/// output that is, holds or sits inside the text model is refused.
@Suite struct VisionPackDirectoryGuardTests {
    private func root() throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("vision-guard-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("model.gturbo", isDirectory: true),
            withIntermediateDirectories: true)
        return root
    }

    @Test func asiblingOutputIsAccepted() throws {
        let root = try root()
        defer { try? FileManager.default.removeItem(at: root) }
        try VisionPackDirectoryGuard.checkSeparate(
            textModelDirectory: root.appendingPathComponent("model.gturbo").path,
            outputDirectory: root.appendingPathComponent("model.vision.gturbo").path)
    }

    @Test(arguments: ["same", "inside", "around", "symlink", "case"])
    func anoverlappingOutputIsRefused(kind: String) throws {
        let root = try root()
        defer { try? FileManager.default.removeItem(at: root) }
        let text = root.appendingPathComponent("model.gturbo", isDirectory: true)
        let output: URL
        switch kind {
        case "same":
            output = text
        case "inside":
            output = text.appendingPathComponent("pack.vision.gturbo")
        case "around":
            // The text model lies inside the output.
            let outer = root.appendingPathComponent("outer.gturbo", isDirectory: true)
            let nested = outer.appendingPathComponent("model.gturbo", isDirectory: true)
            try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
            #expect(throws: RepackError.self) {
                try VisionPackDirectoryGuard.checkSeparate(
                    textModelDirectory: nested.path, outputDirectory: outer.path)
            }
            return
        case "symlink":
            output = root.appendingPathComponent("alias.gturbo")
            try FileManager.default.createSymbolicLink(at: output, withDestinationURL: text)
        default:
            output = root.appendingPathComponent("MODEL.gturbo")
            // Only meaningful on a case-insensitive volume.
            guard FileManager.default.fileExists(atPath: output.path) else { return }
        }
        #expect(throws: RepackError.self) {
            try VisionPackDirectoryGuard.checkSeparate(
                textModelDirectory: text.path, outputDirectory: output.path)
        }
    }
}
