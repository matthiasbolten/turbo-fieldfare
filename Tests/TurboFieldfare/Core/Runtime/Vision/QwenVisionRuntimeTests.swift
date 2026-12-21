import CoreGraphics
import Foundation
import ImageIO
import Metal
import Testing
import UniformTypeIdentifiers
@testable import TurboFieldfare

/// `QwenVisionRuntime` on the installed pack: an image file through
/// preprocessing and the tower to features with their grid, the stored copy
/// replayed to the same features, and the pack held or dropped per residency
/// policy. Needs `scratch/qwen36.gturbo` and its image pack.
@Suite(.serialized, .enabled(if: QwenRuntimeInputs.exist))
struct QwenVisionRuntimeTests {
    /// `openVisionTower` opens Qwen 3.6's tower for its text model, and
    /// fails closed when the pack it is pointed at is missing or not a pack.
    @Test func openVisionTowerOpensQwensTower() throws {
        let context = try MetalContext()
        let tower = try openVisionTower(textModelURL: QwenRuntimeInputs.textModel, context: context)
        #expect(tower is QwenVisionRuntime)
        #expect(tower.featureLayout == .qwen36)
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("no-pack-\(UUID()).vision.gturbo")
        #expect(throws: (any Error).self) {
            _ = try openVisionTower(textModelURL: QwenRuntimeInputs.textModel, context: context,
                                    visionPackURL: missing)
        }
        let empty = FileManager.default.temporaryDirectory
            .appendingPathComponent("empty-\(UUID()).vision.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: empty) }
        #expect(throws: (any Error).self) {
            _ = try openVisionTower(textModelURL: QwenRuntimeInputs.textModel, context: context,
                                    visionPackURL: empty)
        }
    }

    @Test func encodesAFileAndReplaysItsStoredCopy() async throws {
        let context = try MetalContext()
        let runtime = try QwenVisionRuntime.open(textModelURL: QwenRuntimeInputs.textModel, context: context)
        #expect(runtime.featureLayout == .qwen36 && runtime.markerTokensPerImage == 2)
        let images = try #require(Bundle.module.url(forResource: "images", withExtension: nil))
        // EXIF orientation 6: shown upright 321×193, resized to 352×224.
        let url = images.appendingPathComponent("natural-exif-6.jpg")
        #expect(try runtime.admissionTokenCount(fileURL: url) == 77)
        let plan = try runtime.plan(fileURL: url)
        #expect(plan.tokenCount == 77)

        let features = try runtime.encode(plan, languageModel: nil, residencyPolicy: .keepReady,
                                          checkCancellation: {})
        #expect(features.layout == .qwen36 && features.tokenCount == 77 && features.hiddenSize == 2_048)
        #expect(features.grid == VisionImageGrid(rows: 7, columns: 11))
        let values = Self.floats(features)
        #expect(values.allSatisfy(\.isFinite) && values.contains { $0 != 0 })
        #expect(runtime.retainedWeightBytes == QwenRuntimeInputs.heldBytes(),
                "keepReady holds the pack and the folded weight")

        // The app stores the resized RGB; a replay takes it as it is.
        let stored = try runtime.storableImage(fileURL: url)
        #expect(stored.tokenCount == 77 && stored.modelInput.width == 352 && stored.modelInput.height == 224)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwen-runtime-\(UUID())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let png = dir.appendingPathComponent("stored.png")
        try Self.writePNG(stored.modelInput, to: png)
        let replayed = try runtime.encodeStoredImage(
            at: png, expectedDigest: stored.modelInput.digest, languageModel: nil,
            residencyPolicy: .onDemand, checkCancellation: {})
        #expect(replayed.grid == features.grid)
        #expect(Self.floats(replayed).map(\.bitPattern) == values.map(\.bitPattern))
        #expect(runtime.retainedWeightBytes == 0, "onDemand drops the pack after the image")
        #expect(throws: VisionImageError.self) {
            _ = try runtime.encodeStoredImage(at: png, expectedDigest: String(repeating: "0", count: 64),
                                              languageModel: nil, residencyPolicy: .onDemand,
                                              checkCancellation: {})
        }
        // The original file is not a model size, so it is no stored copy.
        #expect(throws: VisionImageError.self) {
            _ = try runtime.encodeStoredImage(at: url, expectedDigest: stored.modelInput.digest,
                                              languageModel: nil, residencyPolicy: .onDemand,
                                              checkCancellation: {})
        }

        // Into a prompt with the installed tokenizer.
        let tok = try await GFTokenizer.load(
            from: QwenRuntimeInputs.textModel.appendingPathComponent("tokenizer", isDirectory: true))
        let id = UUID()
        let input = try MultimodalPrompt.render(
            messages: [MultimodalMessage(role: .user, content: [.image(id: id), .text("What is this?")])],
            featuresByID: [id: features], tokenizer: tok)
        #expect(input.featureLayout == .qwen36)
        #expect(input.imageSpans[0].tokenRange == 4..<81 && input.imageSpans[0].grid == features.grid)
    }

    /// Prewarming maps the pack and folds the patch weight; releasing drops
    /// both. Under onDemand an image that fails or is cancelled early also
    /// drops what keepReady or a prewarm held.
    @Test func residencyFollowsThePolicyOnEveryExit() throws {
        struct Stop: Error {}
        let held = QwenRuntimeInputs.heldBytes()
        let runtime = try QwenVisionRuntime.open(textModelURL: QwenRuntimeInputs.textModel,
                                                 context: try MetalContext())
        #expect(runtime.retainedWeightBytes == 0)
        #expect(try runtime.prewarmWeightRegions() == held)
        runtime.releaseCachedWeightRegions()
        #expect(runtime.retainedWeightBytes == 0)

        let images = try #require(Bundle.module.url(forResource: "images", withExtension: nil))
        let url = images.appendingPathComponent("natural-square.png")
        let plan = try runtime.plan(fileURL: url)
        // A valid stored copy with a wrong digest, after keepReady: the
        // digest check itself fails, and the pack goes.
        let stored = try runtime.storableImage(fileURL: url)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwen-residency-\(UUID())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let png = dir.appendingPathComponent("stored.png")
        try Self.writePNG(stored.modelInput, to: png)
        _ = try runtime.encode(plan, languageModel: nil, residencyPolicy: .keepReady, checkCancellation: {})
        #expect(runtime.retainedWeightBytes == held)
        do {
            _ = try runtime.encodeStoredImage(at: png, expectedDigest: String(repeating: "0", count: 64),
                                              languageModel: nil, residencyPolicy: .onDemand,
                                              checkCancellation: {})
            Issue.record("a wrong digest was accepted")
        } catch {
            #expect("\(error)".contains("no longer matches"), "\(error)")
        }
        #expect(runtime.retainedWeightBytes == 0)
        // The stored copy itself replays.
        _ = try runtime.encodeStoredImage(at: png, expectedDigest: stored.modelInput.digest,
                                          languageModel: nil, residencyPolicy: .onDemand,
                                          checkCancellation: {})

        // A file that cannot be planned, through the shared entry point.
        let tower: any VisionTower = runtime
        try runtime.prewarmWeightRegions()
        #expect(throws: (any Error).self) {
            _ = try tower.encodeImage(at: dir.appendingPathComponent("missing.png"), residencyPolicy: .onDemand)
        }
        #expect(runtime.retainedWeightBytes == 0)
        try runtime.prewarmWeightRegions()
        #expect(throws: (any Error).self) {
            _ = try tower.encodeImage(at: dir.appendingPathComponent("missing.png"), residencyPolicy: .keepReady)
        }
        #expect(runtime.retainedWeightBytes == held, "keepReady keeps what it held")
        runtime.releaseCachedWeightRegions()
        // A cancellation before preprocessing, and one inside the tower, after a prewarm.
        for stopAt in [1, 6] {
            try runtime.prewarmWeightRegions()
            var calls = 0
            #expect(throws: Stop.self, "stop at check \(stopAt)") {
                _ = try runtime.encode(plan, languageModel: nil, residencyPolicy: .onDemand,
                                       checkCancellation: {
                                           calls += 1
                                           if calls == stopAt { throw Stop() }
                                       })
            }
            #expect(runtime.retainedWeightBytes == 0, "stop at check \(stopAt)")
        }
    }

    /// The tower checks for cancellation before each of its command buffers:
    /// a request cancelled while the blocks run returns no features.
    @Test func cancellationReachesTheTower() throws {
        struct Stop: Error {}
        let runtime = try QwenVisionRuntime.open(textModelURL: QwenRuntimeInputs.textModel,
                                                 context: try MetalContext())
        let images = try #require(Bundle.module.url(forResource: "images", withExtension: nil))
        let plan = try runtime.plan(fileURL: images.appendingPathComponent("natural-square.png"))
        var total = 0
        _ = try runtime.encode(plan, languageModel: nil, residencyPolicy: .keepReady,
                               checkCancellation: { total += 1 })
        // Three checks in the runtime, one per command buffer (embedding,
        // 27 blocks, merger) and one before the result.
        #expect(total == 3 + 1 + 27 + 1 + 1)
        for stopAt in [4, 20, total] {
            var calls = 0
            #expect(throws: Stop.self, "stop at check \(stopAt)") {
                _ = try runtime.encode(plan, languageModel: nil, residencyPolicy: .keepReady,
                                       checkCancellation: {
                                           calls += 1
                                           if calls == stopAt { throw Stop() }
                                       })
            }
        }
    }

    /// A file replaced between plan and encode is refused before the tower,
    /// also when only the grid changes (7×11 to 11×7, both 77 tokens).
    @Test func encodeKeepsThePlannedGrid() throws {
        let runtime = try QwenVisionRuntime.open(textModelURL: QwenRuntimeInputs.textModel,
                                                 context: try MetalContext())
        let images = try #require(Bundle.module.url(forResource: "images", withExtension: nil))
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("qwen-replaced-\(UUID())")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("image.png")
        let gray = [UInt8](repeating: 90, count: 352 * 224 * 3)
        try Self.writePNG(rgb8: gray, width: 352, height: 224, to: file)
        let plan = try runtime.plan(fileURL: file)
        #expect(plan.tokenCount == 77 && plan.grid == VisionImageGrid(rows: 7, columns: 11))

        for (label, replace) in [
            ("same count, turned", { try Self.writePNG(rgb8: gray, width: 224, height: 352, to: file) }),
            ("other count", {
                try FileManager.default.removeItem(at: file)
                try FileManager.default.copyItem(at: images.appendingPathComponent("natural-square.png"), to: file)
            }),
        ] as [(String, () throws -> Void)] {
            try replace()
            try runtime.prewarmWeightRegions()
            #expect(throws: VisionRuntimeError.self, "\(label)") {
                _ = try runtime.encode(plan, languageModel: nil, residencyPolicy: .onDemand, checkCancellation: {})
            }
            #expect(runtime.retainedWeightBytes == 0, "\(label)")
        }
        try Self.writePNG(rgb8: gray, width: 352, height: 224, to: file)
        let features = try runtime.encode(plan, languageModel: nil, residencyPolicy: .onDemand, checkCancellation: {})
        #expect(features.grid == plan.grid)
    }

    @Test func cancellationStopsBeforeTheTower() throws {
        struct Stop: Error {}
        let runtime = try QwenVisionRuntime.open(textModelURL: QwenRuntimeInputs.textModel,
                                                 context: try MetalContext())
        let images = try #require(Bundle.module.url(forResource: "images", withExtension: nil))
        let plan = try runtime.plan(fileURL: images.appendingPathComponent("natural-square.png"))
        #expect(throws: Stop.self) {
            _ = try runtime.encode(plan, languageModel: nil, residencyPolicy: .onDemand,
                                   checkCancellation: { throw Stop() })
        }
        #expect(runtime.retainedWeightBytes == 0)
    }

    static func floats(_ features: VisionFeatures) -> [Float] {
        let count = features.tokenCount * features.hiddenSize
        return Array(UnsafeBufferPointer(
            start: features.buffer.contents().bindMemory(to: Float.self, capacity: count), count: count))
    }

    static func writePNG(_ pixels: VisionModelInputPixels, to url: URL) throws {
        try writePNG(rgb8: pixels.rgb8, width: pixels.width, height: pixels.height, to: url)
    }

    static func writePNG(rgb8: [UInt8], width: Int, height: Int, to url: URL) throws {
        let data = Data(rgb8) as CFData
        let image = try #require(CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24,
            bytesPerRow: width * 3, space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: CGDataProvider(data: data)!, decode: nil, shouldInterpolate: false,
            intent: .defaultIntent))
        let destination = try #require(CGImageDestinationCreateWithURL(
            url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        try #require(CGImageDestinationFinalize(destination))
    }
}

enum QwenRuntimeInputs {
    static let textModel = URL(fileURLWithPath: "scratch/qwen36.gturbo", isDirectory: true)

    /// What a runtime holds under keepReady, from the files and not from
    /// the pack's own count: the whole weights file (896,600,320 bytes as
    /// pinned) plus the folded patch weight (1152 × 16·16·3 float32).
    static func heldBytes() -> Int {
        let weights = "scratch/qwen36.vision.gturbo/vision_weights.bin"
        guard let size = (try? FileManager.default.attributesOfItem(atPath: weights))?[.size] as? Int,
              size == 896_600_320 else {
            return -1
        }
        return size + 1_152 * 16 * 16 * 3 * 4
    }
    static var exist: Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: "scratch/qwen36.gturbo/manifest.json")
            && fm.fileExists(atPath: "scratch/qwen36.vision.gturbo/manifest.json")
    }
}
