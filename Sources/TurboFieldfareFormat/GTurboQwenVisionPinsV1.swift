import Foundation

/// What a Qwen 3.6 image pack (`qwen36_vision_companion`) must say about
/// itself: the pinned source, the 333 BF16 `vision_tower.*` regions, the
/// weights file and the canonical `processor_config.json`. The installer
/// checks these before it publishes a pack and the runtime before it maps
/// one, so both refuse the same packs. Foundation-only: callers pass SHA-256.
///
/// The weights' bytes are not hashed here. The installer hashes them once;
/// later opens trust the pinned weights entry, the receipt and the file size,
/// as the Gemma and Inkling packs do.
package enum GTurboQwenVisionPinsV1 {
    package static let repoID = "mlx-community/Qwen3.6-35B-A3B-4bit"
    package static let revision = "38740b847e4cb78f352aba30aa41c76e08e6eb46"
    package static let sourceIndexSHA256 =
        "0b28df60e33753a14e816d3b31577ae2c93884c58430a4a6de6ae9ea483842ea"
    package static let tensorPrefix = "vision_tower."
    package static let tensorCount = 333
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
    /// The frozen v1 `processor_config.json`.
    package static let processorBytes: UInt64 = 1_272
    package static let processorSHA256 =
        "fe1b04ec5ad5cfcba4564f05c3326108ba8c8c79ee0dd46bdb3fc43b4301fdd1"

    /// The text `regionsSHA256` hashes.
    package static func regionsFingerprint(_ tensors: [GTurboVisionTensorRegionV1]) -> Data {
        Data(tensors.map { t in
            "\(t.executionPosition)|\(t.name)|\(t.offset)|\(t.size)|\(t.dtype.rawValue)|"
                + t.shape.map(String.init).joined(separator: ",") + "\n"
        }.joined().utf8)
    }

    /// `vision_tower.` followed by lowercase ASCII letters, digits, `_` and `.`.
    package static func isPlainTensorName(_ name: String) -> Bool {
        name.hasPrefix(tensorPrefix) && name.utf8.allSatisfy { byte in
            (byte >= UInt8(ascii: "a") && byte <= UInt8(ascii: "z"))
                || (byte >= UInt8(ascii: "0") && byte <= UInt8(ascii: "9"))
                || byte == UInt8(ascii: "_") || byte == UInt8(ascii: ".")
        }
    }

    /// Why `manifest` is not the pinned Qwen 3.6 pack, or nil. Reads no
    /// weights; `sha256` returns lowercase hex.
    package static func metadataProblem(_ manifest: GTurboVisionManifestV1,
                                        sha256: (Data) -> String) -> String? {
        guard manifest.artifactKind == GTurboVisionFormatV1.qwen36ArtifactKind else {
            return "not a Qwen 3.6 image pack (\(manifest.artifactKind))"
        }
        guard manifest.modelID == repoID, manifest.sourceRevision == revision,
              manifest.sourceIndexSha256.lowercased() == sourceIndexSHA256 else {
            return "Qwen 3.6 image pack names another source"
        }
        // Count and name grammar first: the fingerprint joins fields with `|`
        // and lines with `\n`, so a name holding either could stand for
        // several regions and still hash the same.
        guard manifest.tensors.count == tensorCount,
              manifest.tensors.allSatisfy({ isPlainTensorName($0.name) }),
              manifest.tensors.allSatisfy({ $0.quantization == nil }),
              sha256(regionsFingerprint(manifest.tensors)) == regionsSHA256 else {
            return "Qwen 3.6 image pack regions differ from the pinned layout"
        }
        guard let weights = manifest.files[GTurboVisionFormatV1.weightsFile],
              let processor = manifest.files[GTurboVisionFormatV1.processorFile] else {
            return "Qwen 3.6 image pack lists no weights or processor file"
        }
        guard weights.size == weightsBytes, weights.sha256.lowercased() == weightsSHA256 else {
            return "Qwen 3.6 image weights differ from the pinned revision "
                + "(\(weights.size) bytes, sha256 \(weights.sha256))"
        }
        guard processor.size == processorBytes,
              processor.sha256.lowercased() == processorSHA256,
              manifest.processorConfigSha256.lowercased() == processorSHA256 else {
            return "Qwen 3.6 image pack processor_config.json is not the canonical one"
        }
        return nil
    }
}
