import Foundation

/// A pinned upstream checkpoint the installer knows how to repack. Each value
/// fixes the repo, revision and index fingerprint so installs are exactly
/// reproducible.
public struct SupportedModelSource: Sendable, Equatable {
    /// CLI selector value (`--model <name>`).
    public let name: String
    public let displayName: String
    public let repoID: String
    public let revision: String
    public let sourceIndexSHA256: String
    /// Value recorded as `manifest.modelID` when the source fingerprint matches.
    public let modelID: String
    public let approximateDownloadBytes: UInt64
    public let installedBytes: UInt64
    public let reserveBytes: UInt64

    /// `dryRun` downloads only metadata (config, index, shard headers), plans
    /// the install, checks disk space, and returns without writing a model.
    public func installOptions(outputDirectory: URL,
                               overwrite: Bool,
                               token: String?,
                               resume: Bool = false,
                               dryRun: Bool = false)
        -> RemoteStreamingRepackOptions {
        RemoteStreamingRepackOptions(
            repoID: repoID,
            revision: revision,
            outputDir: outputDirectory.path,
            token: token,
            requireKnownSource: true,
            minFreeReserveBytes: reserveBytes,
            overwrite: overwrite,
            resume: resume,
            dryRunSpaceCheck: dryRun)
    }

    public static let gemma4 = SupportedModelSource(
        name: "gemma4",
        displayName: "Gemma 4 26B-A4B IT 4-bit",
        repoID: "mlx-community/gemma-4-26b-a4b-it-4bit",
        revision: "0d77464eeb233a2da68ebf9d7dc4edaac7db956d",
        sourceIndexSHA256:
            "bf198c9f5ea6462addca1966e5dd669c407537a876e82cf06db9084c5c850b13",
        modelID: "mlx-community/gemma-4-26b-a4b-it-4bit",
        approximateDownloadBytes: 14_200_055_868,
        installedBytes: 14_291_921_884,
        reserveBytes: 1_073_741_824)

    /// Download estimate covers the `language_model.*` tensors plus tokenizer
    /// and metadata sidecars; the vision tower is never fetched. Installed
    /// bytes add the resident index and per-expert 16 KB page rounding
    /// (the 1,769,472-byte expert blob is already page-aligned) plus
    /// layout/manifest sidecars.
    public static let qwen36 = SupportedModelSource(
        name: "qwen36",
        displayName: "Qwen3.6 35B-A3B 4-bit",
        repoID: "mlx-community/Qwen3.6-35B-A3B-4bit",
        revision: "38740b847e4cb78f352aba30aa41c76e08e6eb46",
        sourceIndexSHA256:
            "0b28df60e33753a14e816d3b31577ae2c93884c58430a4a6de6ae9ea483842ea",
        modelID: "qwen3.6-35b-a3b-4bit",
        approximateDownloadBytes: 19_508_787_456,
        installedBytes: 19_546_491_213,
        reserveBytes: 1_073_741_824)

    /// Text-only: the vision tower (`model.vision_tower.*`) is never fetched.
    /// Routed experts keep the source's NVFP4 (layers 0-19) and MXFP8
    /// (layers 20-23) formats; everything else is MLX affine 4-bit or
    /// unquantized. Sizes come from `TurboFieldfareRepack --model inkling2
    /// --dry-run` against the pinned revision: 17,003,792,384 payload bytes
    /// (261 coalesced ranges) plus index, config and tokenizer sidecars;
    /// 16,704,718,848 bytes of weight files plus a 4.4 MB layout.json and
    /// the tokenizer, manifest and receipt.
    public static let inkling2 = SupportedModelSource(
        name: "inkling2",
        displayName: "Inkling 2 Mini 4-bit",
        repoID: "mlx-community/Inkling-2-Mini-4bit",
        revision: "9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62",
        sourceIndexSHA256:
            "6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5",
        modelID: "inkling-2-mini-4bit",
        approximateDownloadBytes: 16_671_610_880,
        installedBytes: 16_735_288_369,
        reserveBytes: 1_073_741_824)

    /// Text-only pack (no vision tower, no MTP layer). Routed experts have
    /// the Qwen 3.6 format; the 16 PLE n-gram tables go to `ple.bin`. From
    /// `TurboFieldfareRepack --model qwen4 --dry-run` against the pinned
    /// revision: 31,261,491,440 payload bytes in 487 range requests, then
    /// 31,262,022,912 bytes of weight files (`ple.bin` 11,520,638,976) and a
    /// 22.5 MB layout.json. The download adds the index and the config and
    /// tokenizer sidecars (13.3 MB); the installed size adds layout, sidecars
    /// and an allowance of 16 KB for manifest and receipt (not measured).
    public static let qwen4 = SupportedModelSource(
        name: "qwen4",
        displayName: "Qwen4 35B-A3B 4-bit",
        repoID: "mlx-community/Qwen4-35B-A3B-4bit-text",
        revision: "a273992c21ffb7ce7fdfd67c360a6497d5bb364f",
        sourceIndexSHA256:
            "189aef351de2337359ca5f46db86de309162ced960caa1d306a557ce14d20ac2",
        modelID: "qwen4-35b-a3b-4bit",
        approximateDownloadBytes: 31_275_042_322,
        installedBytes: 31_297_863_231,
        reserveBytes: 1_073_741_824)

    /// Default source when no `--model` selector is given.
    public static let `default` = gemma4

    public static let all: [SupportedModelSource] = [gemma4, qwen36, inkling2, qwen4]

    public static func named(_ name: String) -> SupportedModelSource? {
        all.first { $0.name == name }
    }
}
