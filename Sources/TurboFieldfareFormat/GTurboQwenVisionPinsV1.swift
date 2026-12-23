import Foundation

/// What a Qwen image pack must say about itself: the pinned source, the 333
/// BF16 tower regions, the weights file and the canonical
/// `processor_config.json`. Qwen 3.6 and Qwen4 have towers of one design with
/// different weights and another order of the patch embedding, so each has its
/// own pins and artifact kind. The
/// installer checks these before it publishes a pack and the runtime before
/// it maps one, so both refuse the same packs. Foundation-only: callers pass
/// SHA-256.
///
/// The weights' bytes are not hashed here. The installer hashes them once;
/// later opens trust the pinned weights entry, the receipt and the file size,
/// as the Gemma and Inkling packs do.
package struct GTurboQwenVisionPinsV1: Sendable, Equatable {
    package let artifactKind: String
    /// Names the model in messages.
    package let displayName: String
    /// `processor` in `processor_config.json`.
    package let processorName: String
    /// `vision_config.model_type`.
    package let visionModelType: String
    package let repoID: String
    package let revision: String
    package let sourceIndexSHA256: String
    package let tensorPrefix: String
    /// `vision_weights.bin` as the planner lays it out (execution order,
    /// 16 KiB alignment, zero padding).
    package let weightsBytes: UInt64
    package let weightsSHA256: String
    /// SHA-256 of one line `position|name|offset|size|dtype|d0,d1,...\n` per
    /// manifest region, in manifest order: binds what each byte range of
    /// the weights means.
    package let regionsSHA256: String
    /// The frozen v1 `processor_config.json`.
    package let processorBytes: UInt64
    package let processorSHA256: String

    package static let tensorCount = 333

    package static let qwen36 = GTurboQwenVisionPinsV1(
        artifactKind: GTurboVisionFormatV1.qwen36ArtifactKind,
        displayName: "Qwen 3.6",
        processorName: "qwen36",
        visionModelType: "qwen3_5_moe",
        repoID: "mlx-community/Qwen3.6-35B-A3B-4bit",
        revision: "38740b847e4cb78f352aba30aa41c76e08e6eb46",
        sourceIndexSHA256: "0b28df60e33753a14e816d3b31577ae2c93884c58430a4a6de6ae9ea483842ea",
        tensorPrefix: "vision_tower.",
        weightsBytes: 896_600_320,
        weightsSHA256: "b563946f1feac831382a38059fbe044e4be672e79dd3d1b87d86ac698de8c2ca",
        regionsSHA256: "7161b7e199c49cda59b627ec09a65c9981f36a10d6507f1120594a953751c273",
        processorBytes: 1_272,
        processorSHA256: "fe1b04ec5ad5cfcba4564f05c3326108ba8c8c79ee0dd46bdb3fc43b4301fdd1")

    /// From `mlx-community/Qwen4-35B-A3B-4bit`, the multimodal conversion;
    /// the text model comes from its `-text` sibling, whose text tensors have
    /// the same names and shapes (docs/QWEN4_VISION_PLAN.md).
    package static let qwen4 = GTurboQwenVisionPinsV1(
        artifactKind: GTurboVisionFormatV1.qwen4ArtifactKind,
        displayName: "Qwen4",
        processorName: "qwen4",
        visionModelType: "qwen4_moe_vision",
        repoID: "mlx-community/Qwen4-35B-A3B-4bit",
        revision: "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
        sourceIndexSHA256: "4bad7e8963ea62c61c6ac3d0d09c8368fbdb61a73e12d995fb76a29ae6b5712d",
        tensorPrefix: "model.vision_tower.",
        weightsBytes: 896_600_320,
        weightsSHA256: "96cccfb23f505bc2025a6787f2c8588ccf83e52bc47f59e43f8e71a168ceb72e",
        regionsSHA256: "5a508ae9c7c9f88f292b2884479dec2f6e3c1915cfc9b0e94a267f98174648b8",
        processorBytes: 1_276,
        processorSHA256: "529e8a1e523361828aeab81b795ac5c001d07821d54325382ac8c20ab89f82d9")

    /// The text `regionsSHA256` hashes.
    package static func regionsFingerprint(_ tensors: [GTurboVisionTensorRegionV1]) -> Data {
        Data(tensors.map { t in
            "\(t.executionPosition)|\(t.name)|\(t.offset)|\(t.size)|\(t.dtype.rawValue)|"
                + t.shape.map(String.init).joined(separator: ",") + "\n"
        }.joined().utf8)
    }

    /// `tensorPrefix` followed by lowercase ASCII letters, digits, `_` and `.`.
    package func isPlainTensorName(_ name: String) -> Bool {
        name.hasPrefix(tensorPrefix) && name.utf8.allSatisfy { byte in
            (byte >= UInt8(ascii: "a") && byte <= UInt8(ascii: "z"))
                || (byte >= UInt8(ascii: "0") && byte <= UInt8(ascii: "9"))
                || byte == UInt8(ascii: "_") || byte == UInt8(ascii: ".")
        }
    }

    /// Why `manifest` is not the pinned pack, or nil. Reads no
    /// weights; `sha256` returns lowercase hex.
    package func metadataProblem(_ manifest: GTurboVisionManifestV1,
                                 sha256: (Data) -> String) -> String? {
        guard manifest.artifactKind == artifactKind else {
            return "not a \(displayName) image pack (\(manifest.artifactKind))"
        }
        guard manifest.modelID == repoID, manifest.sourceRevision == revision,
              manifest.sourceIndexSha256.lowercased() == sourceIndexSHA256 else {
            return "\(displayName) image pack names another source"
        }
        // Count and name grammar first: the fingerprint joins fields with `|`
        // and lines with `\n`, so a name holding either could stand for
        // several regions and still hash the same.
        guard manifest.tensors.count == Self.tensorCount,
              manifest.tensors.allSatisfy({ isPlainTensorName($0.name) }),
              manifest.tensors.allSatisfy({ $0.quantization == nil }),
              sha256(Self.regionsFingerprint(manifest.tensors)) == regionsSHA256 else {
            return "\(displayName) image pack regions differ from the pinned layout"
        }
        guard let weights = manifest.files[GTurboVisionFormatV1.weightsFile],
              let processor = manifest.files[GTurboVisionFormatV1.processorFile] else {
            return "\(displayName) image pack lists no weights or processor file"
        }
        guard weights.size == weightsBytes, weights.sha256.lowercased() == weightsSHA256 else {
            return "\(displayName) image weights differ from the pinned revision "
                + "(\(weights.size) bytes, sha256 \(weights.sha256))"
        }
        guard processor.size == processorBytes,
              processor.sha256.lowercased() == processorSHA256,
              manifest.processorConfigSha256.lowercased() == processorSHA256 else {
            return "\(displayName) image pack processor_config.json is not the canonical one"
        }
        return nil
    }
}
