import Foundation
import Metal
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareRepackCore
import TurboFieldfareFormat

/// The pinned Qwen 3.6 pack metadata (`GTurboQwenVisionPinsV1`), which the
/// installer and the runtime both check, on the manifest the phase 1
/// installer wrote (`Fixtures/Qwen36/pack-manifest.json`), one change at a time.
@Suite struct QwenVisionPackPinsTests {
    static func fixture() throws -> [String: Any] {
        let dir = try #require(Bundle.module.url(forResource: "Qwen36", withExtension: nil))
        let data = try Data(contentsOf: dir.appendingPathComponent("pack-manifest.json"))
        return try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    /// The Qwen4 manifest: the same regions under Qwen4's names, source and
    /// hashes. That it is the one the installer writes follows from the pins.
    static func qwen4Fixture() throws -> [String: Any] {
        let pins = GTurboQwenVisionPinsV1.qwen4
        var object = try fixture()
        object["artifactKind"] = pins.artifactKind
        object["modelID"] = pins.repoID
        object["sourceRevision"] = pins.revision
        object["sourceIndexSha256"] = pins.sourceIndexSHA256
        object["processorConfigSha256"] = pins.processorSHA256
        object["files"] = [
            GTurboVisionFormatV1.weightsFile: ["size": pins.weightsBytes, "sha256": pins.weightsSHA256],
            GTurboVisionFormatV1.processorFile: ["size": pins.processorBytes, "sha256": pins.processorSHA256],
        ] as [String: [String: Any]]
        object["tensors"] = (object["tensors"] as! [[String: Any]]).map { tensor in
            var tensor = tensor
            tensor["name"] = "model." + (tensor["name"] as! String)
            // A linear layer over the flattened patch, not a Conv3d.
            if (tensor["name"] as! String).hasSuffix("patch_embed.proj.weight") { tensor["shape"] = [1_152, 1_536] }
            return tensor
        }
        return object
    }

    static func manifest(_ edit: (inout [String: Any]) -> Void = { _ in }) throws -> GTurboVisionManifestV1 {
        var object = try fixture()
        edit(&object)
        return try GTurboVisionManifestCodec.decode(
            try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
    }

    /// Swaps the names of two regions of equal size and shape.
    static func swapNames(_ a: String, _ b: String, in object: inout [String: Any]) {
        var tensors = object["tensors"] as! [[String: Any]]
        let i = tensors.firstIndex { $0["name"] as? String == a }!
        let j = tensors.firstIndex { $0["name"] as? String == b }!
        tensors[i]["name"] = b
        tensors[j]["name"] = a
        object["tensors"] = tensors
    }

    private func problem(_ manifest: GTurboVisionManifestV1,
                         pins: GTurboQwenVisionPinsV1 = .qwen36) -> String? {
        pins.metadataProblem(manifest, sha256: Sha256Verifier.hashData)
    }

    @Test func acceptsThePinnedManifest() throws {
        let manifest = try Self.manifest()
        #expect(manifest.tensors.count == 333)
        #expect(problem(manifest) == nil)
        #expect(problem(manifest, pins: .qwen4) == "not a Qwen4 image pack (qwen36_vision_companion)")
    }

    @Test func acceptsThePinnedQwen4Manifest() throws {
        let manifest = try GTurboVisionManifestCodec.decode(
            try JSONSerialization.data(withJSONObject: try Self.qwen4Fixture(), options: [.sortedKeys]))
        #expect(problem(manifest, pins: .qwen4) == nil)
        #expect(problem(manifest)?.contains("not a Qwen 3.6 image pack") == true)
        try QwenVisionPackIdentity.qwen4.validate(manifest: manifest)
    }

    @Test func refusesEachChangedField() throws {
        let cases: [(String, String, (inout [String: Any]) -> Void)] = [
            ("artifact kind", "not a Qwen 3.6 image pack", {
                $0["artifactKind"] = GTurboVisionFormatV1.inkling2ArtifactKind }),
            ("revision", "names another source", {
                $0["sourceRevision"] = String(repeating: "a", count: 40) }),
            ("repository", "names another source", { $0["modelID"] = "someone/Qwen3.6" }),
            ("source index", "names another source", {
                $0["sourceIndexSha256"] = String(repeating: "0", count: 64) }),
            // Same sizes and shapes, so only the region fingerprint sees it.
            ("swapped norm names", "regions differ", {
                Self.swapNames("vision_tower.blocks.0.norm1.weight",
                               "vision_tower.blocks.0.norm1.bias", in: &$0) }),
            ("swapped blocks", "regions differ", {
                Self.swapNames("vision_tower.blocks.3.attn.qkv.weight",
                               "vision_tower.blocks.4.attn.qkv.weight", in: &$0) }),
            ("dropped region", "regions differ", {
                var tensors = $0["tensors"] as! [[String: Any]]
                tensors.removeLast()
                $0["tensors"] = tensors }),
            ("weights hash", "weights differ", {
                var files = $0["files"] as! [String: [String: Any]]
                files[GTurboVisionFormatV1.weightsFile]!["sha256"] = String(repeating: "1", count: 64)
                $0["files"] = files }),
            ("processor hash", "processor_config.json is not the canonical one", {
                let other = String(repeating: "2", count: 64)
                var files = $0["files"] as! [String: [String: Any]]
                files[GTurboVisionFormatV1.processorFile]!["sha256"] = other
                $0["files"] = files
                $0["processorConfigSha256"] = other }),
        ]
        for (label, expected, edit) in cases {
            let found = problem(try Self.manifest(edit))
            #expect(found?.contains(expected) == true, "\(label): \(found ?? "accepted")")
        }
    }

    @Test func installerAndRuntimeShareThePins() throws {
        let manifest = try Self.manifest()
        try QwenVisionPackIdentity.qwen36.validate(manifest: manifest)
        let swapped = try Self.manifest {
            Self.swapNames("vision_tower.blocks.0.norm1.weight", "vision_tower.blocks.0.norm1.bias", in: &$0)
        }
        #expect(throws: RepackError.self) { try QwenVisionPackIdentity.qwen36.validate(manifest: swapped) }
    }
}

enum QwenPackOpenInputs {
    static let textModel = URL(fileURLWithPath: "scratch/qwen36.gturbo")
    static let qwen4TextModel = URL(fileURLWithPath: "scratch/qwen4.gturbo")
    static var qwen4TextModelExists: Bool {
        FileManager.default.fileExists(atPath: qwen4TextModel.path + "/manifest.json")
    }
    static var textModelExists: Bool {
        FileManager.default.fileExists(atPath: textModel.path + "/manifest.json")
    }
}

/// `QwenVisionPack.open` on synthetic companions bound to the installed Qwen
/// 3.6 text model: a sparse weights file of the pinned size, the canonical
/// processor file, the fixture manifest and a matching receipt. Needs only
/// `scratch/qwen36.gturbo/manifest.json`; skipped without it.
@Suite(.serialized, .enabled(if: QwenPackOpenInputs.textModelExists))
struct QwenVisionPackOpenTests {
    static let textModel = QwenPackOpenInputs.textModel

    /// A companion in a fresh directory; `edit` changes the manifest before
    /// the receipt is written, so the store's own checks still pass.
    func companion(processor: Data? = nil, textModel: URL = textModel,
                           pins: GTurboQwenVisionPinsV1 = .qwen36,
                           _ edit: (inout [String: Any]) -> Void = { _ in }) throws -> (parent: URL, pack: URL) {
        let parent = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen-pack-open-\(UUID().uuidString)")
        let root = parent.appendingPathComponent("qwen36.vision.gturbo")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let textData = try Data(contentsOf: textModel.appendingPathComponent("manifest.json"))
        let text = try GTurboManifestCodec.decode(textData)
        let textSHA = Sha256Verifier.hashData(textData)
        let processorData = processor ?? QwenVisionProcessorConfig.canonicalData(for: pins)
        let processorSHA = Sha256Verifier.hashData(processorData)

        var object = try pins == .qwen4
            ? QwenVisionPackPinsTests.qwen4Fixture() : QwenVisionPackPinsTests.fixture()
        object["compatibleTextSourceSnapshotHash"] = try #require(text.sourceSnapshotHash)
        object["compatibleTextManifestSha256"] = textSHA
        if processor != nil {
            var files = object["files"] as! [String: [String: Any]]
            files[GTurboVisionFormatV1.processorFile] = ["size": processorData.count, "sha256": processorSHA]
            object["files"] = files
            object["processorConfigSha256"] = processorSHA
        }
        edit(&object)
        let manifest = try GTurboVisionManifestCodec.decode(
            try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
        let manifestData = try GTurboVisionManifestCodec.encode(manifest)
        let manifestSHA = Sha256Verifier.hashData(manifestData)

        // Sparse: the store checks the size, not the bytes.
        let weightsURL = root.appendingPathComponent(GTurboVisionFormatV1.weightsFile)
        try #require(FileManager.default.createFile(atPath: weightsURL.path, contents: nil))
        let handle = try FileHandle(forWritingTo: weightsURL)
        try handle.truncate(atOffset: try #require(manifest.files[GTurboVisionFormatV1.weightsFile]).size)
        try handle.close()
        try processorData.write(to: root.appendingPathComponent(GTurboVisionFormatV1.processorFile))
        try manifestData.write(to: root.appendingPathComponent(GTurboVisionFormatV1.manifestFile))
        let receipt = GTurboVisionReceiptV1(
            artifactKind: manifest.artifactKind,
            manifestSha256: manifestSHA,
            companionDirectoryPath: root.standardizedFileURL.path,
            compatibleTextManifestSha256: textSHA,
            sourceRepoID: manifest.modelID, sourceRevision: manifest.sourceRevision,
            verificationTimestamp: "2026-12-17T00:00:00Z", toolVersion: "fixture",
            files: [
                GTurboVisionFormatV1.manifestFile: .init(size: UInt64(manifestData.count), sha256: manifestSHA),
                GTurboVisionFormatV1.weightsFile: manifest.files[GTurboVisionFormatV1.weightsFile]!,
                GTurboVisionFormatV1.processorFile: manifest.files[GTurboVisionFormatV1.processorFile]!,
            ])
        try GTurboVisionReceiptCodec.encode(receipt).write(
            to: root.appendingPathComponent(GTurboVisionFormatV1.receiptFile))
        return (parent, root)
    }

    func openError(_ pack: URL, text: URL = textModel) -> Error? {
        do {
            let ctx = try MetalContext()
            _ = try QwenVisionPack.open(textModelURL: text, context: ctx, visionPackURL: pack)
            return nil
        } catch {
            return error
        }
    }

    @Test func opensThePinnedCompanion() throws {
        let (parent, pack) = try companion()
        defer { try? FileManager.default.removeItem(at: parent) }
        let opened = try QwenVisionPack.open(textModelURL: Self.textModel, context: try MetalContext(),
                                             visionPackURL: pack)
        #expect(opened.config == .qwen36)
        #expect(try opened.tensor("pos_embed.weight").bytes == 2_304 * 1_152 * 2)
        #expect(opened.featureLayout == .qwen36)
    }

    /// Each companion passes the store's structural checks and fails only at
    /// the pins, with the matching reason.
    @Test func refusesCompanionsOffThePins() throws {
        let cases: [(String, String, Data?, (inout [String: Any]) -> Void)] = [
            ("swapped norm names", "regions differ", nil, {
                QwenVisionPackPinsTests.swapNames("vision_tower.blocks.0.norm1.weight",
                                                  "vision_tower.blocks.0.norm1.bias", in: &$0) }),
            ("other revision", "names another source", nil, {
                $0["sourceRevision"] = String(repeating: "b", count: 40) }),
            ("other processor file", "processor_config.json is not the canonical one",
             Data(#"{"processor":"qwen36"}"#.utf8), { _ in }),
        ]
        for (label, expected, processor, edit) in cases {
            let (parent, pack) = try companion(processor: processor, edit)
            defer { try? FileManager.default.removeItem(at: parent) }
            let error = openError(pack)
            guard case .invalidMetadata(let reason)? = error as? VisionPackError else {
                Issue.record("\(label): \(error.map { "\($0)" } ?? "opened")")
                continue
            }
            #expect(reason.contains(expected), "\(label): \(reason)")
        }
    }

    @Test func refusesAnotherFamilysPackAndTextModel() throws {
        // A pack of another kind is refused by kind, before the pins.
        let (parent, pack) = try companion { $0["artifactKind"] = GTurboVisionFormatV1.inkling2ArtifactKind }
        defer { try? FileManager.default.removeItem(at: parent) }
        let error = openError(pack)
        #expect(error as? VisionPackError == .wrongModelFamily(
            expected: GTurboVisionFormatV1.qwen36ArtifactKind,
            actual: GTurboVisionFormatV1.inkling2ArtifactKind), "\(String(describing: error))")
        // Another family's text model is refused before the pack is read.
        for other in ["scratch/gemma4.gturbo", "scratch/inkling2.gturbo"]
        where FileManager.default.fileExists(atPath: other + "/manifest.json") {
            let (parent, pack) = try companion()
            defer { try? FileManager.default.removeItem(at: parent) }
            let error = openError(pack, text: URL(fileURLWithPath: other))
            guard case .invalidInput(let reason)? = error as? VisionRuntimeError else {
                Issue.record("\(other): \(String(describing: error))")
                continue
            }
            #expect(reason.contains("needs a Qwen 3.6 or Qwen4 text model"), "\(other): \(reason)")
        }
    }

    @Test func foldedWeightNeedsThePacksShape() throws {
        let (parent, pack) = try companion()
        defer { try? FileManager.default.removeItem(at: parent) }
        let ctx = try MetalContext()
        let opened = try QwenVisionPack.open(textModelURL: Self.textModel, context: ctx, visionPackURL: pack)
        // Same element count, other meaning: one frame of six channels.
        var reshaped = QwenVisionConfig.qwen36
        reshaped.temporalPatchSize = 1
        reshaped.channels = 6
        let encoder = try QwenVisionEncoder(context: ctx, config: reshaped)
        #expect(throws: QwenVisionError.foreignFoldedWeight) {
            _ = try opened.foldedPatchWeight(using: encoder)
        }
    }
}

/// The same for Qwen4. Needs only `scratch/qwen4.gturbo/manifest.json`, so
/// it runs without Qwen 3.6 installed.
@Suite(.enabled(if: QwenPackOpenInputs.qwen4TextModelExists))
struct Qwen4VisionPackOpenTests {
    /// The Qwen4 companion opens beside the Qwen4 text model, under its own
    /// tensor names, and hands out Qwen4 features; bound to the same text
    /// model, the Qwen 3.6 one is refused by kind.
    @Test func opensThePinnedQwen4Companion() throws {
        let open = QwenVisionPackOpenTests()
        let text = QwenPackOpenInputs.qwen4TextModel
        let (parent, pack) = try open.companion(textModel: text, pins: .qwen4)
        defer { try? FileManager.default.removeItem(at: parent) }
        let opened = try QwenVisionPack.open(textModelURL: text, context: try MetalContext(), visionPackURL: pack)
        #expect(opened.config == .qwen4)
        #expect(opened.config != .qwen36)
        #expect(opened.featureLayout == .qwen4)
        #expect(try opened.tensor("pos_embed.weight").bytes == 2_304 * 1_152 * 2)

        let (otherParent, other) = try open.companion(textModel: text)
        defer { try? FileManager.default.removeItem(at: otherParent) }
        #expect(open.openError(other, text: text) as? VisionPackError == .wrongModelFamily(
            expected: GTurboVisionFormatV1.qwen4ArtifactKind,
            actual: GTurboVisionFormatV1.qwen36ArtifactKind))
    }
}
