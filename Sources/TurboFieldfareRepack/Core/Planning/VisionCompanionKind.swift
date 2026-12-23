import Foundation
import TurboFieldfareFormat

/// The pinned checkpoint an image pack's tower comes from.
public struct VisionPackSource: Sendable, Equatable {
    public let repoID: String
    public let revision: String
    public let sourceIndexSHA256: String

    init(_ source: SupportedModelSource) {
        repoID = source.repoID
        revision = source.revision
        sourceIndexSHA256 = source.sourceIndexSHA256
    }

    init(_ pins: GTurboQwenVisionPinsV1) {
        repoID = pins.repoID
        revision = pins.revision
        sourceIndexSHA256 = pins.sourceIndexSHA256
    }
}

/// The model families that have an image companion pack. The text model's
/// manifest decides which one an install builds; the pack records it as its
/// `artifactKind`, so neither family's runtime can open the other's pack.
public enum VisionCompanionKind: String, Sendable, CaseIterable {
    case gemma4
    case inkling2
    case qwen36
    case qwen4

    /// The text model's own checkpoint, except for Qwen4: its text model is
    /// installed from a text-only conversion, the tower comes from the
    /// multimodal one.
    public var source: VisionPackSource {
        switch self {
        case .gemma4: VisionPackSource(.gemma4)
        case .inkling2: VisionPackSource(.inkling2)
        case .qwen36: VisionPackSource(SupportedModelSource.qwen36)
        case .qwen4: VisionPackSource(GTurboQwenVisionPinsV1.qwen4)
        }
    }

    /// The pinned identity of a Qwen pack; nil for the other families.
    package var qwenIdentity: QwenVisionPackIdentity? {
        switch self {
        case .gemma4, .inkling2: nil
        case .qwen36: .qwen36
        case .qwen4: .qwen4
        }
    }

    package var artifactKind: String {
        switch self {
        case .gemma4: GTurboVisionFormatV1.artifactKind
        case .inkling2: GTurboVisionFormatV1.inkling2ArtifactKind
        case .qwen36: GTurboVisionFormatV1.qwen36ArtifactKind
        case .qwen4: GTurboVisionFormatV1.qwen4ArtifactKind
        }
    }

    /// The kind for a text manifest's `arch.family`; nil for a family without
    /// image support.
    package static func forTextFamily(_ family: String?) -> VisionCompanionKind? {
        switch family {
        case nil, "gemma4": .gemma4
        case "inkling2": .inkling2
        case "qwen36": .qwen36
        case "qwen4": .qwen4
        default: nil
        }
    }

    /// Reads the text model's manifest and returns its kind, or throws for a
    /// family that has no image pack.
    public static func forTextModel(directory: String) throws -> VisionCompanionKind {
        let family = try textFamily(directory: directory)
        guard let kind = forTextFamily(family) else {
            throw unsupported(directory: directory, family: family)
        }
        return kind
    }

    /// `arch.family` of the text model's manifest (nil for Gemma 4).
    package static func textFamily(directory: String) throws -> String? {
        let path = (directory as NSString).appendingPathComponent(GTurboVisionFormatV1.manifestFile)
        let data = try Posix.readBoundedData(path, maximumBytes: GTurboVisionFormatV1.metadataMaxBytes)
        return try GTurboManifestCodec.decode(data).arch.family
    }

    package static func unsupported(directory: String, family: String?) -> RepackError {
        .configurationInvalid(
            detail: "image packs exist for Gemma 4, Inkling 2, Qwen 3.6 and Qwen4 only; "
                + "\(directory) is \(family ?? "gemma4")")
    }
}

/// `processor_config.json` of an Inkling 2 image pack. The checkpoint ships
/// no processor file, so the installer writes one from the checkpoint's
/// `vision_config` and the constants of mlx-lm's `inkling2/processor.py`
/// (e2b5bbd). Canonical JSON (sorted keys), so the same source always yields
/// the same bytes and hash.
package enum InklingVisionProcessorConfig {
    package static let imageTokenID = 200_054
    package static let imageToken = "<|unused_200054|>"

    /// The fields of `vision_config` this pack pins, with the values of the
    /// supported checkpoint.
    static var expectedVisionConfig: [String: Any] { [
        "model_type": "inkling2_vision",
        "hidden_size": 1_024,
        "num_hidden_layers": 23,
        "num_attention_heads": 16,
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "posemb_grid_size": 32,
        "projection_hidden_dim": 4_096,
        "projector_bias": false,
        "text_hidden_size": 2_304,
        "mlp_ratio": 4.0,
        "layer_norm_eps": 1e-5,
    ] }

    package static func data(sourceConfigPath: String) throws -> Data {
        let raw = try Posix.readBoundedData(
            sourceConfigPath, maximumBytes: GTurboVisionFormatV1.metadataMaxBytes,
            followCallerSymlink: true)
        guard let root = try? JSONSerialization.jsonObject(with: raw) as? [String: Any],
              let vision = root["vision_config"] as? [String: Any] else {
            throw RepackError.configurationInvalid(detail: "config.json has no vision_config")
        }
        for (key, expected) in expectedVisionConfig {
            guard let value = vision[key], equal(value, expected) else {
                throw RepackError.configurationInvalid(
                    detail: "vision_config.\(key) is \(vision[key].map { "\($0)" } ?? "missing"), "
                        + "expected \(expected)")
            }
        }
        let config: [String: Any] = [
            "processor": "inkling2",
            "reference": "mlx-lm e2b5bbd mlx_lm/models/inkling2/processor.py",
            "num_channels": 3,
            "patch_size": 20,
            "merge_size": 2,
            "block_size": 40,
            "rescale_factor_denominator": 255,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "padding_value_0_255": -1,
            "alpha_background": [
                "tile_pixels": 8, "even_value": 204, "odd_value": 153,
            ] as [String: Any],
            "image_token": imageToken,
            "image_token_id": imageTokenID,
            "rope_theta": 10_000,
            "vision_config": expectedVisionConfig,
        ]
        return try JSONSerialization.data(
            withJSONObject: config,
            options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    }

    private static func equal(_ a: Any, _ b: Any) -> Bool {
        switch (a, b) {
        case let (x as String, y as String): x == y
        case let (x as NSNumber, y as NSNumber):
            // JSON booleans and numbers are both NSNumber; keep them apart.
            (CFGetTypeID(x) == CFBooleanGetTypeID()) == (CFGetTypeID(y) == CFBooleanGetTypeID())
                && x.doubleValue == y.doubleValue
        default: false
        }
    }
}
