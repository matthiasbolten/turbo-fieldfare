import Foundation
import TurboFieldfareFormat

/// What the Qwen 3.6 image pack must hold: the 333 BF16 `vision_tower.*`
/// tensors of the pinned revision, copied unchanged. The values come from the
/// tower fetched and checked in phase 0 (`Scripts/qwen36`,
/// docs/QWEN36_VISION_PLAN.md).
package enum QwenVisionPackIdentity {
    package static let tensorPrefix = "vision_tower."
    package static let tensorCount = 333
    package static let sourceBytes: UInt64 = 893_142_496
    /// SHA-256 of one line `name|dtype|d0,d1,...\n` per tensor, sorted by
    /// name: binds names, data types and shapes, and with them every size.
    package static let layoutSHA256 =
        "a8aa97ce400e4472e644c89f366ec993b51799a88c3229b02acd42ec4c980f76"
    /// `vision_weights.bin` as the planner lays it out (execution order,
    /// 16 KiB alignment, zero padding).
    package static let weightsBytes: UInt64 = 896_600_320
    package static let weightsSHA256 =
        "b563946f1feac831382a38059fbe044e4be672e79dd3d1b87d86ac698de8c2ca"
    /// SHA-256 of one line `position|name|offset|size|dtype|d0,d1,...\n` per
    /// manifest region, in manifest order: binds what each byte range of
    /// the weights means.
    package static let regionsSHA256 =
        "7161b7e199c49cda59b627ec09a65c9981f36a10d6507f1120594a953751c273"

    /// Order of the tower: patch embedding, position table, blocks by number,
    /// merger.
    package static func executionKey(_ name: String) -> String {
        let local = String(name.dropFirst(tensorPrefix.count))
        if local.hasPrefix("patch_embed.") { return "0000/\(local)" }
        if local.hasPrefix("pos_embed.") { return "0100/\(local)" }
        if local.hasPrefix("blocks."), let block = Int(local.split(separator: ".")[1]) {
            return String(format: "1000/%03d/%@", block, local)
        }
        if local.hasPrefix("merger.") { return "2000/\(local)" }
        return "9999/\(local)"
    }

    static func layoutSHA256(of tensors: [SourceTensor]) -> String {
        let lines = tensors.sorted { $0.name < $1.name }.map { tensor in
            "\(tensor.name)|\(tensor.dtype.safetensorsName)|"
                + tensor.shape.map(String.init).joined(separator: ",") + "\n"
        }.joined()
        var stream = Sha256Stream()
        Data(lines.utf8).withUnsafeBytes { stream.update($0) }
        return stream.finalizeHexString()
    }

    static func regionsSHA256(of tensors: [GTurboVisionTensorRegionV1]) -> String {
        let lines = tensors.map { t in
            "\(t.executionPosition)|\(t.name)|\(t.offset)|\(t.size)|\(t.dtype.rawValue)|"
                + t.shape.map(String.init).joined(separator: ",") + "\n"
        }.joined()
        var stream = Sha256Stream()
        Data(lines.utf8).withUnsafeBytes { stream.update($0) }
        return stream.finalizeHexString()
    }

    /// The metadata of a Qwen 3.6 pack, without reading the weights: source
    /// identity, every region, the pinned weights entry and the canonical
    /// processor file. Cheap, so it runs whether or not weights are hashed.
    package static func validate(manifest: GTurboVisionManifestV1) throws {
        let source = SupportedModelSource.qwen36
        guard manifest.modelID == source.repoID,
              manifest.sourceRevision == source.revision,
              manifest.sourceIndexSha256.lowercased() == source.sourceIndexSHA256 else {
            throw RepackError.configurationInvalid(
                detail: "Qwen 3.6 image pack names another source")
        }
        // Count and name grammar first: the fingerprint joins fields with `|`
        // and lines with `\n`, so a name holding either could stand for
        // several regions and still hash the same.
        guard manifest.tensors.count == tensorCount,
              manifest.tensors.allSatisfy({ isPlainTensorName($0.name) }),
              manifest.tensors.allSatisfy({ $0.quantization == nil }),
              regionsSHA256(of: manifest.tensors) == regionsSHA256 else {
            throw RepackError.configurationInvalid(
                detail: "Qwen 3.6 image pack regions differ from the pinned layout")
        }
        guard let weights = manifest.files[GTurboVisionFormatV1.weightsFile],
              let processor = manifest.files[GTurboVisionFormatV1.processorFile] else {
            throw RepackError.configurationInvalid(detail: "vision manifest lists no weights")
        }
        try checkWeights(size: weights.size, sha256: weights.sha256)
        let canonical = try QwenVisionProcessorConfig.canonicalData()
        guard processor.size == UInt64(canonical.count),
              processor.sha256.lowercased() == sha256(canonical) else {
            throw RepackError.configurationInvalid(
                detail: "Qwen 3.6 image pack processor_config.json is not the canonical one")
        }
    }

    /// `vision_tower.` followed by lowercase ASCII letters, digits, `_` and `.`.
    static func isPlainTensorName(_ name: String) -> Bool {
        name.hasPrefix(tensorPrefix) && name.utf8.allSatisfy { byte in
            (byte >= UInt8(ascii: "a") && byte <= UInt8(ascii: "z"))
                || (byte >= UInt8(ascii: "0") && byte <= UInt8(ascii: "9"))
                || byte == UInt8(ascii: "_") || byte == UInt8(ascii: ".")
        }
    }

    static func sha256(_ data: Data) -> String {
        var stream = Sha256Stream()
        data.withUnsafeBytes { stream.update($0) }
        return stream.finalizeHexString()
    }

    /// Refuses a weights file that is not the pinned one.
    package static func checkWeights(size: UInt64, sha256: String) throws {
        guard size == weightsBytes, sha256.lowercased() == weightsSHA256 else {
            throw RepackError.configurationInvalid(
                detail: "Qwen 3.6 image weights differ from the pinned revision "
                    + "(\(size) bytes, sha256 \(sha256))")
        }
    }
}

/// `processor_config.json` of a Qwen 3.6 image pack. The checkpoint ships
/// `preprocessor_config.json` for Transformers' `Qwen2VLImageProcessor`; the
/// installer checks it and the checkpoint's `vision_config` against the values
/// phase 0 measured with, and writes what the runtime needs in canonical JSON
/// (sorted keys), so the same source always yields the same bytes and hash.
package enum QwenVisionProcessorConfig {
    package static let sourceFile = "preprocessor_config.json"
    package static let imageTokenID = 248_056
    package static let visionStartTokenID = 248_053
    package static let visionEndTokenID = 248_054
    /// The source's own bounds; the pack lowers the maximum to 1,024 image
    /// tokens (docs/QWEN36_VISION_PLAN.md, section 6).
    static let sourceMinPixels = 65_536
    static let sourceMaxPixels = 16_777_216
    package static let maxPixels = 1_048_576

    /// `vision_config` of the pinned revision, every key.
    static var expectedVisionConfig: [String: Any] { [
        "model_type": "qwen3_5_moe",
        "depth": 27,
        "hidden_size": 1_152,
        "num_heads": 16,
        "intermediate_size": 4_304,
        "hidden_act": "gelu_pytorch_tanh",
        "patch_size": 16,
        "temporal_patch_size": 2,
        "spatial_merge_size": 2,
        "in_channels": 3,
        "out_hidden_size": 2_048,
        "num_position_embeddings": 2_304,
        "deepstack_visual_indexes": [Int](),
        "initializer_range": 0.02,
    ] }

    static var expectedTopLevel: [String: Any] { [
        "image_token_id": imageTokenID,
        "vision_start_token_id": visionStartTokenID,
        "vision_end_token_id": visionEndTokenID,
    ] }

    static var expectedPreprocessor: [String: Any] { [
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    ] }

    package static func data(sourceConfigPath: String, preprocessorPath: String) throws -> Data {
        let root = try object(at: sourceConfigPath, name: "config.json")
        guard let vision = root["vision_config"] as? [String: Any] else {
            throw RepackError.configurationInvalid(detail: "config.json has no vision_config")
        }
        guard Set(vision.keys) == Set(expectedVisionConfig.keys) else {
            throw RepackError.configurationInvalid(
                detail: "vision_config has keys \(vision.keys.sorted()), expected "
                    + "\(expectedVisionConfig.keys.sorted())")
        }
        try require(vision, expectedVisionConfig, in: "vision_config")
        try require(root, expectedTopLevel, in: "config.json")

        let pre = try object(at: preprocessorPath, name: sourceFile)
        try require(pre, expectedPreprocessor, in: sourceFile)
        // Transformers accepts the pixel bounds as `size` or as
        // `min_pixels`/`max_pixels`; whichever is there must hold the source's
        // bounds, and at least one must be.
        var bounds = 0
        if let size = pre["size"] {
            guard let size = size as? [String: Any] else {
                throw RepackError.configurationInvalid(detail: "\(sourceFile) size is not an object")
            }
            try require(size, ["shortest_edge": sourceMinPixels, "longest_edge": sourceMaxPixels],
                        in: "\(sourceFile) size")
            bounds += 1
        }
        if pre["min_pixels"] != nil || pre["max_pixels"] != nil {
            try require(pre, ["min_pixels": sourceMinPixels, "max_pixels": sourceMaxPixels],
                        in: sourceFile)
            bounds += 1
        }
        guard bounds > 0 else {
            throw RepackError.configurationInvalid(detail: "\(sourceFile) names no pixel bounds")
        }
        // Steps that must not be switched off, if the file names them.
        for key in ["do_resize", "do_rescale", "do_normalize", "do_convert_rgb"] where pre[key] != nil {
            try require(pre, [key: true], in: sourceFile)
        }
        if let factor = pre["rescale_factor"] {
            guard let value = factor as? NSNumber, !isBool(value),
                  abs(value.doubleValue - 1.0 / 255.0) < 1e-12 else {
                throw RepackError.configurationInvalid(
                    detail: "\(sourceFile) rescale_factor is \(factor), expected 1/255")
            }
        }
        // A file that names another processor or resampling describes other
        // preprocessing than the one this pack writes down.
        if let type = pre["image_processor_type"] {
            guard let type = type as? String, supportedImageProcessors.contains(type) else {
                throw RepackError.configurationInvalid(
                    detail: "\(sourceFile) image_processor_type is \(type), expected one of "
                        + "\(supportedImageProcessors.sorted())")
            }
        }
        if let type = pre["processor_class"] {
            guard let type = type as? String, type == "Qwen3VLProcessor" else {
                throw RepackError.configurationInvalid(
                    detail: "\(sourceFile) processor_class is \(type), expected Qwen3VLProcessor")
            }
        }
        if pre["resample"] != nil {
            try require(pre, ["resample": 3], in: sourceFile)   // PIL bicubic
        }
        return try canonicalData()
    }

    static let supportedImageProcessors: Set<String> = [
        "Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast",
    ]

    /// The pack's processor file. It depends on nothing but the checked
    /// source values, so the verifier can compare a pack against it.
    package static func canonicalData() throws -> Data { Data(canonicalText.utf8) }

    /// The v1 bytes, frozen: written once by Foundation's `JSONSerialization`
    /// (pretty-printed, sorted keys) and pinned here, so a Foundation that
    /// prints numbers differently (`1e-06` for `layer_norm_eps`) cannot
    /// change the bytes the verifier requires. 1,272 bytes, SHA-256
    /// `fe1b04ec5ad5cfcba4564f05c3326108ba8c8c79ee0dd46bdb3fc43b4301fdd1`.
    static let canonicalText = #"""
{
  "alpha_background_rgb" : [
    255,
    255,
    255
  ],
  "image_mean" : [
    0.5,
    0.5,
    0.5
  ],
  "image_std" : [
    0.5,
    0.5,
    0.5
  ],
  "image_token" : "<|image_pad|>",
  "image_token_id" : 248056,
  "layer_norm_eps" : 9.9999999999999995e-07,
  "max_aspect_ratio" : 200,
  "max_pixels" : 1048576,
  "merge_size" : 2,
  "min_pixels" : 65536,
  "normalize_center_0_255" : 127.5,
  "normalize_scale_0_255" : 127.5,
  "num_channels" : 3,
  "patch_size" : 16,
  "processor" : "qwen36",
  "reference" : "Transformers 5.24.1 Qwen2VLImageProcessor (torchvision) with smart_resize",
  "resample" : "bicubic_antialias_uint8",
  "resize_factor" : 32,
  "rope_theta" : 10000,
  "source_max_pixels" : 16777216,
  "temporal_patch_size" : 2,
  "vision_config" : {
    "deepstack_visual_indexes" : [

    ],
    "depth" : 27,
    "hidden_act" : "gelu_pytorch_tanh",
    "hidden_size" : 1152,
    "in_channels" : 3,
    "initializer_range" : 0.02,
    "intermediate_size" : 4304,
    "model_type" : "qwen3_5_moe",
    "num_heads" : 16,
    "num_position_embeddings" : 2304,
    "out_hidden_size" : 2048,
    "patch_size" : 16,
    "spatial_merge_size" : 2,
    "temporal_patch_size" : 2
  },
  "vision_end_token_id" : 248054,
  "vision_start_token_id" : 248053
}
"""#

    /// What `canonicalText` says, as an object: the source of the frozen
    /// bytes, kept so a test can show the two agree.
    static var canonicalObject: [String: Any] {
        [
            "processor": "qwen36",
            "reference": "Transformers 5.24.1 Qwen2VLImageProcessor (torchvision) with smart_resize",
            "num_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "resize_factor": 32,
            "min_pixels": sourceMinPixels,
            "max_pixels": maxPixels,
            "source_max_pixels": sourceMaxPixels,
            "max_aspect_ratio": 200,
            "resample": "bicubic_antialias_uint8",
            // (x - 127.5) / 127.5 in FP32 on the 0-255 bytes: torchvision's
            // fused rescale and normalize.
            "normalize_center_0_255": 127.5,
            "normalize_scale_0_255": 127.5,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "alpha_background_rgb": [255, 255, 255],
            "image_token": "<|image_pad|>",
            "image_token_id": imageTokenID,
            "vision_start_token_id": visionStartTokenID,
            "vision_end_token_id": visionEndTokenID,
            "rope_theta": 10_000,
            "layer_norm_eps": 1e-6,
            "vision_config": expectedVisionConfig,
        ]
    }

    private static func object(at path: String, name: String) throws -> [String: Any] {
        let raw = try Posix.readBoundedData(
            path, maximumBytes: GTurboVisionFormatV1.metadataMaxBytes,
            followCallerSymlink: true)
        guard let object = try? JSONSerialization.jsonObject(with: raw) as? [String: Any] else {
            throw RepackError.configurationInvalid(detail: "\(name) is not a JSON object")
        }
        return object
    }

    private static func require(_ object: [String: Any], _ expected: [String: Any],
                                in context: String) throws {
        for (key, value) in expected {
            guard let actual = object[key], equal(actual, value) else {
                throw RepackError.configurationInvalid(
                    detail: "\(context).\(key) is \(object[key].map { "\($0)" } ?? "missing"), "
                        + "expected \(value)")
            }
        }
    }

    private static func isBool(_ number: NSNumber) -> Bool {
        CFGetTypeID(number) == CFBooleanGetTypeID()
    }

    private static func equal(_ a: Any, _ b: Any) -> Bool {
        switch (a, b) {
        case let (x as String, y as String): return x == y
        case let (x as NSNumber, y as Bool):
            return isBool(x) && x.boolValue == y
        case let (x as NSNumber, y as NSNumber):
            // JSON booleans and numbers are both NSNumber; keep them apart.
            return isBool(x) == isBool(y) && x.doubleValue == y.doubleValue
        case let (x as [Any], y as [Any]):
            return x.count == y.count && zip(x, y).allSatisfy { equal($0, $1) }
        default: return false
        }
    }
}
