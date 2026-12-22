import Foundation
import Metal
import Testing
@testable import TurboFieldfare
@testable import TurboFieldfareFormat

@Suite struct VisionWeightStoreTests {
    private let zeroSHA = String(repeating: "0", count: 64)

    @Test func companionLocationPreservesTextModelStem() throws {
        let text = URL(fileURLWithPath: "/models/custom-name.gturbo")
        #expect(try VisionPackLocation.companionURL(forTextModel: text).path
                == "/models/custom-name.vision.gturbo")
        #expect(throws: VisionPackError.self) {
            try VisionPackLocation.companionURL(
                forTextModel: URL(fileURLWithPath: "/models/custom-name"))
        }
    }

    @Test func opensTrustedBoundedCompanionWithoutHashingWeights() throws {
        let fixture = try makeFixture()
        defer { try? FileManager.default.removeItem(at: fixture.root) }

        let store = try VisionWeightStore.open(
            directoryURL: fixture.root,
            compatibleTextSourceSnapshotHash: "text-snapshot",
            compatibleTextManifestSha256: zeroSHA)
        #expect(store.manifest.modelID == "fixture/model")
        #expect(store.manifest.tensors.map(\.name) == ["vision.weight"])
        let mapped = try store.mapRegion(
            executionPosition: 0,
            device: try #require(MTLCreateSystemDefaultDevice()))
        #expect(mapped.residentSize == 2)
        #expect(mapped.mappedLength == 2)
    }

    /// The weights can shrink after the pack was checked. Mapping them then
    /// fails far below the pack's own checks, and still has to come back as
    /// the pack's failure: the server reports anything else as its own.
    @Test func aFailedMappingIsAPackFailure() throws {
        let fixture = try makeFixture()
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let store = try VisionWeightStore.open(
            directoryURL: fixture.root,
            compatibleTextSourceSnapshotHash: "text-snapshot",
            compatibleTextManifestSha256: zeroSHA)
        let weights = try FileHandle(forWritingTo: fixture.root
            .appendingPathComponent(GTurboVisionFormatV1.weightsFile))
        try weights.truncate(atOffset: 0)
        try weights.close()
        let device = try #require(MTLCreateSystemDefaultDevice())
        for map in [{ _ = try store.mapRegion(executionPosition: 0, device: device) },
                    { _ = try store.mapRegion(tensorNames: ["vision.weight"], device: device) }] {
            do {
                try map()
                Issue.record("a truncated weights file was mapped")
            } catch VisionPackError.openFailed {
            } catch {
                Issue.record("not a pack failure: \(error)")
            }
        }
    }

    @Test func openingKeepsWhatIsNotThePacksFault() {
        func opened(_ error: any Error) -> any Error {
            do { try VisionPackError.opening { throw error } } catch { return error }
            return CancellationError()
        }
        #expect(opened(VisionPackError.incompatibleTextArtifact) as? VisionPackError
                == .incompatibleTextArtifact)
        #expect(opened(CancellationError()) is CancellationError)
        for own in [ModelError.residentBufferWrapFailed,
                    .posixFailed(call: "mmap", errno: ENOMEM),
                    .posixFailed(call: "open", errno: ENFILE),
                    .posixFailed(call: "open", errno: EMFILE)] {
            #expect(opened(own) as? ModelError == own)
        }
        // How Foundation reports a read that found no free file descriptor.
        let wrapped = CocoaError(.fileReadUnknown, userInfo: [
            NSUnderlyingErrorKey: NSError(domain: NSPOSIXErrorDomain, code: Int(EMFILE))])
        #expect(opened(wrapped) is CocoaError)
        for pack in [ModelError.posixFailed(call: "open", errno: ENOENT) as any Error,
                     ModelError.indexCorrupt(detail: "short"),
                     CocoaError(.fileReadNoSuchFile),
                     VisionRuntimeError.invalidInput("text model has no source identity")] {
            guard case .openFailed? = opened(pack) as? VisionPackError else {
                Issue.record("\(pack) was not reported as the pack's")
                continue
            }
        }
    }

    /// The checks inside the pack turn what they catch into "invalid
    /// metadata", and must not do that to a full process either.
    @Test func readingAPackKeepsResourceExhaustion() {
        for code in [ENOMEM, EMFILE, ENFILE] {
            let own = ModelError.posixFailed(call: "fcntl", errno: code)
            #expect(VisionPackError.unreadable(own) as? ModelError == own)
            #expect(VisionPackError.unreadable(call: "open", errno: code, "lock") as? ModelError
                    == .posixFailed(call: "open", errno: code))
        }
        #expect(VisionPackError.unreadable(ModelError.missingFile(name: "x"), "gone")
                as? VisionPackError == .invalidMetadata("gone"))
        #expect(VisionPackError.unreadable(call: "open", errno: EACCES, "lock")
                as? VisionPackError == .invalidMetadata("lock: errno \(EACCES)"))
    }

    /// A pack whose files agree with each other can still lack a tensor the
    /// tower needs, or hold it in another size.
    @Test func inklingWeightsTheTowerCannotUseAreAPackFailure() throws {
        for error in [InklingVisionError.missingTensor("a"),
                      .wrongTensorSize("a", expected: 4, actual: 2)] {
            #expect(throws: VisionPackError.invalidMetadata("\(error)")) {
                try InklingVisionRuntime.reportingBadWeights { throw error }
            }
        }
        for error in [InklingVisionError.commandFailed("gpu"), .invalidImage("small")] {
            #expect(throws: error) {
                try InklingVisionRuntime.reportingBadWeights { throw error }
            }
        }
    }

    /// The Gemma kernels take what they are pointed at, so the pack's layout
    /// is checked when it is opened.
    @Test func gemmaWeightsTheTowerCannotUseAreAPackFailure() throws {
        func region(_ name: String, _ shape: [UInt64],
                    _ dtype: GTurboVisionDTypeV1) -> GTurboVisionTensorRegionV1 {
            GTurboVisionTensorRegionV1(name: name, executionPosition: 0, offset: 0, size: 0,
                                       shape: shape, dtype: dtype)
        }
        let good = Gemma4VisionWeightLayout.tensors().map { region($0.name, $0.shape, $0.dtype) }
        #expect(good.count == 27 * 13 + 7)
        try Gemma4VisionWeightLayout.check(good.reversed())

        let query = try #require(good.firstIndex {
            $0.name == "vision_tower.encoder.layers.3.self_attn.q_proj.linear.weight" })
        var small = good, renamed = good, retyped = good
        small[query] = region(good[query].name, [1_152, 576], .bf16)
        renamed[query] = region("vision_tower.encoder.layers.3.self_attn.other", good[query].shape, .bf16)
        retyped[query] = region(good[query].name, good[query].shape, .u32)
        for bad in [small, renamed, retyped, Array(good.dropLast()),
                    good + [region("vision_tower.extra", [1], .bf16)]] {
            #expect(throws: VisionPackError.self) { try Gemma4VisionWeightLayout.check(bad) }
        }
    }

    /// The pack the installer writes has that layout.
    @Test(.enabled(if: FileManager.default.fileExists(
        atPath: "scratch/gemma4.vision.gturbo/manifest.json")))
    func theInstalledGemmaPackHasTheLayoutTheTowerReads() throws {
        let manifest = try GTurboVisionManifestCodec.decode(Data(contentsOf: URL(
            fileURLWithPath: "scratch/gemma4.vision.gturbo/manifest.json")))
        try Gemma4VisionWeightLayout.check(manifest.tensors)
    }

    @Test func rejectsWrongTextBindingReceiptPathAndUnexpectedEntry() throws {
        let incompatible = try makeFixture()
        defer { try? FileManager.default.removeItem(at: incompatible.root) }
        #expect(throws: VisionPackError.self) {
            try VisionWeightStore.open(
                directoryURL: incompatible.root,
                compatibleTextSourceSnapshotHash: "other",
                compatibleTextManifestSha256: zeroSHA)
        }

        let wrongPath = try makeFixture(receiptDirectoryPath: "/tmp/partial")
        defer { try? FileManager.default.removeItem(at: wrongPath.root) }
        #expect(throws: VisionPackError.self) {
            try VisionWeightStore.open(
                directoryURL: wrongPath.root,
                compatibleTextSourceSnapshotHash: "text-snapshot",
                compatibleTextManifestSha256: zeroSHA)
        }

        let extra = try makeFixture()
        defer { try? FileManager.default.removeItem(at: extra.root) }
        try Data().write(to: extra.root.appendingPathComponent("extra"))
        #expect(throws: VisionPackError.self) {
            try VisionWeightStore.open(
                directoryURL: extra.root,
                compatibleTextSourceSnapshotHash: "text-snapshot",
                compatibleTextManifestSha256: zeroSHA)
        }
    }

    private func makeFixture(receiptDirectoryPath: String? = nil)
        throws -> (root: URL, manifest: GTurboVisionManifestV1) {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("vision-weight-store-\(UUID().uuidString).vision.gturbo")
        try FileManager.default.createDirectory(at: root,
                                                withIntermediateDirectories: false)

        let weights = Data(repeating: 0, count: Int(GTurboVisionFormatV1.alignmentBytes))
        let processor = Data("{}".utf8)
        let weightSHA = Sha256Verifier.hashData(weights)
        let processorSHA = Sha256Verifier.hashData(processor)
        let manifest = GTurboVisionManifestV1(
            modelID: "fixture/model", sourceRevision: "fixture-revision",
            sourceIndexSha256: zeroSHA,
            processorConfigSha256: processorSHA,
            compatibleTextSourceSnapshotHash: "text-snapshot",
            compatibleTextManifestSha256: zeroSHA,
            files: [
                GTurboVisionFormatV1.weightsFile: .init(
                    size: UInt64(weights.count), sha256: weightSHA),
                GTurboVisionFormatV1.processorFile: .init(
                    size: UInt64(processor.count), sha256: processorSHA),
            ],
            tensors: [.init(
                name: "vision.weight", executionPosition: 0,
                offset: 0, size: 2, shape: [1], dtype: .bf16)])
        let manifestData = try GTurboVisionManifestCodec.encode(manifest)
        let manifestSHA = Sha256Verifier.hashData(manifestData)
        let receipt = GTurboVisionReceiptV1(
            manifestSha256: manifestSHA,
            companionDirectoryPath: receiptDirectoryPath ?? root.standardizedFileURL.path,
            compatibleTextManifestSha256: zeroSHA,
            sourceRepoID: "fixture/model", sourceRevision: "fixture-revision",
            verificationTimestamp: "2026-08-05T00:00:00Z",
            toolVersion: "fixture",
            files: [
                GTurboVisionFormatV1.manifestFile: .init(
                    size: UInt64(manifestData.count), sha256: manifestSHA),
                GTurboVisionFormatV1.weightsFile: manifest.files[
                    GTurboVisionFormatV1.weightsFile]!,
                GTurboVisionFormatV1.processorFile: manifest.files[
                    GTurboVisionFormatV1.processorFile]!,
            ])

        try weights.write(to: root.appendingPathComponent(GTurboVisionFormatV1.weightsFile))
        try processor.write(to: root.appendingPathComponent(GTurboVisionFormatV1.processorFile))
        try manifestData.write(to: root.appendingPathComponent(GTurboVisionFormatV1.manifestFile))
        try GTurboVisionReceiptCodec.encode(receipt).write(
            to: root.appendingPathComponent(GTurboVisionFormatV1.receiptFile))
        return (root, manifest)
    }
}
