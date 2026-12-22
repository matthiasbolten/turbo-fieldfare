import Foundation
import Metal
import TurboFieldfareFormat

/// An installed Qwen 3.6 image pack (`<model>.vision.gturbo`, artifact kind
/// `qwen36_vision_companion`), opened for the text model it is bound to.
/// Fails closed: a missing, foreign or altered pack throws, and nothing here
/// changes how the text model runs. Before mapping, the manifest must be the
/// pinned one (`GTurboQwenVisionPinsV1`: source, every region, weights entry,
/// canonical processor file), the same check the installer runs. The folded
/// patch weight is made on first use and released with the pack.
public final class QwenVisionPack: QwenVisionWeights {
    public let config: QwenVisionConfig
    public let directoryURL: URL
    private let store: VisionWeightStore
    private let region: VisionMappedWeightRegion
    private let useLease: VisionPackUseLease
    private var folded: QwenFoldedPatchWeight?
    private static let prefix = "vision_tower."

    public static func open(textModelURL: URL, context: MetalContext,
                            visionPackURL: URL? = nil) throws -> QwenVisionPack {
        let family = try ManifestReader.peekFamily(directoryURL: textModelURL)
        guard family == .qwen36 else {
            throw VisionRuntimeError.invalidInput(
                "the Qwen image pack needs a Qwen 3.6 text model, not \(family.rawValue)")
        }
        let textManifestURL = textModelURL.appendingPathComponent(GTurboVisionFormatV1.manifestFile)
        let textManifestData = try Data(contentsOf: textManifestURL)
        let textManifest = try GTurboManifestCodec.decode(textManifestData)
        guard let source = textManifest.sourceSnapshotHash, !source.isEmpty else {
            throw VisionRuntimeError.invalidInput("text model has no source identity")
        }
        let companion = try visionPackURL
            ?? VisionPackLocation.companionURL(forTextModel: textModelURL)
        guard FileManager.default.fileExists(atPath: companion.path) else {
            throw VisionPackError.packNotFound(companion.path)
        }
        guard FileManager.default.fileExists(
            atPath: companion.appendingPathComponent(GTurboVisionFormatV1.manifestFile).path) else {
            throw VisionPackError.invalidMetadata(
                "no \(GTurboVisionFormatV1.manifestFile) in \(companion.path)")
        }
        let useLease = try VisionPackUseLease.acquireShared(companionURL: companion)
        let store = try VisionWeightStore.open(
            directoryURL: companion,
            compatibleTextSourceSnapshotHash: source,
            compatibleTextManifestSha256: Sha256Verifier.hashData(textManifestData),
            artifactKind: GTurboVisionFormatV1.qwen36ArtifactKind)
        if let problem = GTurboQwenVisionPinsV1.metadataProblem(
            store.manifest, sha256: Sha256Verifier.hashData) {
            throw VisionPackError.invalidMetadata(problem)
        }
        let config = try processorConfig(data: readProcessorFile(
            companion.appendingPathComponent(GTurboVisionFormatV1.processorFile)))
        // One region for the whole tower (0.9 GB, memory-mapped).
        let region = try store.mapRegion(tensorNames: store.manifest.tensors.map(\.name),
                                         device: context.device)
        return QwenVisionPack(config: config, directoryURL: companion, store: store,
                              region: region, useLease: useLease)
    }

    private init(config: QwenVisionConfig, directoryURL: URL, store: VisionWeightStore,
                 region: VisionMappedWeightRegion, useLease: VisionPackUseLease) {
        self.config = config
        self.directoryURL = directoryURL
        self.store = store
        self.region = region
        self.useLease = useLease
    }

    /// Bytes of the mapped tower region and the folded patch weight.
    var mappedBytes: Int { region.buffer.length + (folded?.bytes ?? 0) }

    public func tensor(_ name: String) throws -> (buffer: MTLBuffer, offset: Int, bytes: Int) {
        let full = Self.prefix + name
        guard let entry = region.tensors.first(where: { $0.name == full }) else {
            throw QwenVisionError.missingTensor(name)
        }
        guard entry.dtype == .bf16 else {
            throw QwenVisionError.unsupportedConfig("\(name) is not BF16")
        }
        return (region.buffer, try region.offset(of: full), Int(entry.size))
    }

    /// The folded patch weight, made with `encoder` on first use. The
    /// encoder must have this pack's tower shape.
    public func foldedPatchWeight(using encoder: QwenVisionEncoder) throws -> QwenFoldedPatchWeight {
        guard encoder.config == config else { throw QwenVisionError.foreignFoldedWeight }
        if let folded { return folded }
        let made = try encoder.foldPatchWeight(weights: self)
        folded = made
        return made
    }

    /// The processor file's bytes, read once with a bound and required to be
    /// the canonical v1 file, so what is parsed is what was pinned.
    static func readProcessorFile(_ url: URL) throws -> Data {
        let limit = Int(GTurboQwenVisionPinsV1.processorBytes)
        let handle: FileHandle
        do { handle = try FileHandle(forReadingFrom: url) }
        catch { throw VisionPackError.unreadable(error, "cannot read \(url.lastPathComponent)") }
        defer { try? handle.close() }
        let data: Data
        do { data = try handle.read(upToCount: limit + 1) ?? Data() }
        catch { throw VisionPackError.unreadable(error, "cannot read \(url.lastPathComponent)") }
        guard data.count == limit,
              Sha256Verifier.hashData(data) == GTurboQwenVisionPinsV1.processorSHA256 else {
            throw VisionPackError.invalidMetadata(
                "\(url.lastPathComponent) is not the canonical Qwen 3.6 processor file")
        }
        return data
    }

    /// The tower shape the processor file declares. Only the supported
    /// checkpoint's shape is accepted; integers must be integral.
    static func processorConfig(data: Data) throws -> QwenVisionConfig {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              root["processor"] as? String == "qwen36",
              let vision = root["vision_config"] as? [String: Any] else {
            throw VisionPackError.invalidMetadata("processor_config.json is not a Qwen 3.6 one")
        }
        func int(_ object: [String: Any], _ key: String) -> Int? {
            guard let number = object[key] as? NSNumber,
                  CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
            return Int(exactly: number.doubleValue)
        }
        func double(_ object: [String: Any], _ key: String) -> Double? {
            guard let number = object[key] as? NSNumber,
                  CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
            return number.doubleValue
        }
        let expected = QwenVisionConfig.qwen36
        let declared: [(String, Int?, Int)] = [
            ("vision_config.hidden_size", int(vision, "hidden_size"), expected.hiddenSize),
            ("vision_config.depth", int(vision, "depth"), expected.numLayers),
            ("vision_config.num_heads", int(vision, "num_heads"), expected.numHeads),
            ("vision_config.patch_size", int(vision, "patch_size"), expected.patchSize),
            ("vision_config.temporal_patch_size", int(vision, "temporal_patch_size"),
             expected.temporalPatchSize),
            ("vision_config.spatial_merge_size", int(vision, "spatial_merge_size"), expected.mergeSize),
            ("vision_config.num_position_embeddings", int(vision, "num_position_embeddings"),
             expected.positionGridSize * expected.positionGridSize),
            ("vision_config.intermediate_size", int(vision, "intermediate_size"),
             expected.intermediateSize),
            ("vision_config.out_hidden_size", int(vision, "out_hidden_size"), expected.outHiddenSize),
            ("vision_config.in_channels", int(vision, "in_channels"), expected.channels),
            ("patch_size", int(root, "patch_size"), expected.patchSize),
            ("temporal_patch_size", int(root, "temporal_patch_size"), expected.temporalPatchSize),
            ("merge_size", int(root, "merge_size"), expected.mergeSize),
            ("num_channels", int(root, "num_channels"), expected.channels),
            ("image_token_id", int(root, "image_token_id"), 248_056),
        ]
        for (key, value, wanted) in declared where value != wanted {
            throw VisionPackError.invalidMetadata(
                "processor_config.json \(key) is \(value.map(String.init) ?? "missing or not an integer"), "
                    + "expected \(wanted)")
        }
        guard vision["hidden_act"] as? String == "gelu_pytorch_tanh",
              vision["model_type"] as? String == "qwen3_5_moe",
              (vision["deepstack_visual_indexes"] as? [Any])?.isEmpty == true,
              double(root, "layer_norm_eps") == 1e-6,
              double(root, "rope_theta") == 10_000 else {
            throw VisionPackError.invalidMetadata("processor_config.json tower constants differ")
        }
        return expected
    }
}
