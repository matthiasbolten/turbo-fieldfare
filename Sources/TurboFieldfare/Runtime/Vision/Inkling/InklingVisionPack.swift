import Foundation
import Metal
import TurboFieldfareFormat

/// An installed Inkling 2 image pack (`<model>.vision.gturbo`, artifact kind
/// `inkling2_vision_companion`), opened for the text model it is bound to.
/// Fails closed: a missing, foreign or altered pack throws, and nothing here
/// changes how the text model runs.
public final class InklingVisionPack: InklingVisionWeights {
    public let config: InklingVisionConfig
    public let directoryURL: URL
    private let store: VisionWeightStore
    private let region: VisionMappedWeightRegion
    private let useLease: VisionPackUseLease
    private static let prefix = "model.vision_tower."

    public static func open(textModelURL: URL, context: MetalContext,
                            visionPackURL: URL? = nil) throws -> InklingVisionPack {
        let family = try ManifestReader.peekFamily(directoryURL: textModelURL)
        guard family == .inkling2 else {
            throw VisionRuntimeError.invalidInput(
                "the Inkling image pack needs an Inkling 2 text model, not \(family.rawValue)")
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
            artifactKind: GTurboVisionFormatV1.inkling2ArtifactKind)
        let config = try processorConfig(
            companion.appendingPathComponent(GTurboVisionFormatV1.processorFile))
        // One region for the whole tower (0.64 GB, memory-mapped).
        let region = try store.mapRegion(tensorNames: store.manifest.tensors.map(\.name),
                                         device: context.device)
        return InklingVisionPack(config: config, directoryURL: companion, store: store,
                                 region: region, useLease: useLease)
    }

    private init(config: InklingVisionConfig, directoryURL: URL, store: VisionWeightStore,
                 region: VisionMappedWeightRegion, useLease: VisionPackUseLease) {
        self.config = config
        self.directoryURL = directoryURL
        self.store = store
        self.region = region
        self.useLease = useLease
    }

    /// Bytes of the mapped tower region.
    var mappedBytes: Int { region.buffer.length }

    public func tensor(_ name: String) throws -> (buffer: MTLBuffer, offset: Int, bytes: Int) {
        let full = Self.prefix + name
        guard let entry = region.tensors.first(where: { $0.name == full }) else {
            throw InklingVisionError.missingTensor(name)
        }
        guard entry.dtype == .bf16 else {
            throw InklingVisionError.unsupportedConfig("\(name) is not BF16")
        }
        return (region.buffer, try region.offset(of: full), Int(entry.size))
    }

    /// The tower shape the pack declares. Only the supported checkpoint's
    /// shape is accepted; the hash in the manifest has already been checked.
    static func processorConfig(_ url: URL) throws -> InklingVisionConfig {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              root["processor"] as? String == "inkling2",
              let vision = root["vision_config"] as? [String: Any] else {
            throw VisionPackError.invalidMetadata("processor_config.json is not an Inkling 2 one")
        }
        func int(_ object: [String: Any], _ key: String) -> Int? { (object[key] as? NSNumber)?.intValue }
        let expected = InklingVisionConfig.inkling2Mini
        let declared: [(String, Int?, Int)] = [
            ("hidden_size", int(vision, "hidden_size"), expected.hiddenSize),
            ("num_hidden_layers", int(vision, "num_hidden_layers"), expected.numLayers),
            ("num_attention_heads", int(vision, "num_attention_heads"), expected.numHeads),
            ("native_patch_size", int(vision, "native_patch_size"), expected.patchSize),
            ("adapter_merge_size", int(vision, "adapter_merge_size"), expected.mergeSize),
            ("posemb_grid_size", int(vision, "posemb_grid_size"), expected.positionGridSize),
            ("projection_hidden_dim", int(vision, "projection_hidden_dim"), expected.projectionHiddenSize),
            ("text_hidden_size", int(vision, "text_hidden_size"), expected.textHiddenSize),
            ("patch_size", int(root, "patch_size"), expected.patchSize),
            ("merge_size", int(root, "merge_size"), expected.mergeSize),
            ("image_token_id", int(root, "image_token_id"), 200_054),
        ]
        for (key, value, wanted) in declared where value != wanted {
            throw VisionPackError.invalidMetadata(
                "processor_config.json \(key) is \(value.map(String.init) ?? "missing"), "
                    + "expected \(wanted)")
        }
        guard (vision["mlp_ratio"] as? NSNumber)?.doubleValue == 4.0,
              (vision["layer_norm_eps"] as? NSNumber)?.doubleValue == 1e-5,
              (root["rope_theta"] as? NSNumber)?.doubleValue == 10_000 else {
            throw VisionPackError.invalidMetadata("processor_config.json tower constants differ")
        }
        return expected
    }
}
