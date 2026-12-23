import Foundation
import TurboFieldfare
import TurboFieldfareRepackCore

public struct AppModelInstallDescriptor: Equatable, Sendable, Identifiable {
    /// Stable selector, shared with the installer's `--model <name>` values
    /// (`gemma4`, `qwen36`). Persisted as the app's model selection and used
    /// as the basename of the installed `.gturbo` directory.
    public let id: String
    public let displayName: String
    /// For the status strip, which shares its row with the live figures.
    public let shortName: String
    public let repoID: String
    public let revision: String
    public let sourceIndexSHA256: String
    public let approximateDownloadBytes: UInt64
    public let installedBytes: UInt64
    public let rangeStagingBytes: UInt64
    public let reserveBytes: UInt64

    /// `id` defaults to a filesystem-safe form of `repoID` for ad-hoc
    /// descriptors; the shipped descriptors set it explicitly.
    public init(id: String? = nil,
                displayName: String,
                shortName: String? = nil,
                repoID: String,
                revision: String,
                sourceIndexSHA256: String,
                approximateDownloadBytes: UInt64,
                installedBytes: UInt64,
                rangeStagingBytes: UInt64,
                reserveBytes: UInt64) {
        self.id = id ?? repoID.replacingOccurrences(of: "/", with: "--")
        self.displayName = displayName
        self.shortName = shortName ?? displayName
        self.repoID = repoID
        self.revision = revision
        self.sourceIndexSHA256 = sourceIndexSHA256
        self.approximateDownloadBytes = approximateDownloadBytes
        self.installedBytes = installedBytes
        self.rangeStagingBytes = rangeStagingBytes
        self.reserveBytes = reserveBytes
    }

    public var requiredFreeBytes: UInt64 {
        installedBytes + rangeStagingBytes + reserveBytes
    }

    public static let `default` = AppModelInstallDescriptor(
        id: "gemma4",
        displayName: "Gemma 4 26B-A4B IT 4-bit",
        shortName: "Gemma 4 26B",
        repoID: "mlx-community/gemma-4-26b-a4b-it-4bit",
        revision: "0d77464eeb233a2da68ebf9d7dc4edaac7db956d",
        sourceIndexSHA256: "bf198c9f5ea6462addca1966e5dd669c407537a876e82cf06db9084c5c850b13",
        approximateDownloadBytes: 14_200_055_868,
        installedBytes: 14_291_921_884,
        rangeStagingBytes: UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: 1_073_741_824)

    public static let visionCompanion = AppModelInstallDescriptor(
        displayName: "Gemma 4 Image Support",
        repoID: "mlx-community/gemma-4-26b-a4b-it-4bit",
        revision: "0d77464eeb233a2da68ebf9d7dc4edaac7db956d",
        sourceIndexSHA256: "bf198c9f5ea6462addca1966e5dd669c407537a876e82cf06db9084c5c850b13",
        approximateDownloadBytes: 1_539_478_890,
        installedBytes: 1_144_373_248 + 4_194_304,
        rangeStagingBytes: UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: 1_073_741_824)

    /// The Inkling 2 image pack: the tower's BF16 tensors of the pinned
    /// checkpoint, kept as they are.
    public static let inklingVisionCompanion = AppModelInstallDescriptor(
        displayName: "Inkling 2 Image Support",
        repoID: "mlx-community/Inkling-2-Mini-4bit",
        revision: "9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62",
        sourceIndexSHA256: "6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5",
        approximateDownloadBytes: 640_385_024,
        installedBytes: 640_385_024 + 4_194_304,
        rangeStagingBytes: UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: 1_073_741_824)

    /// The Qwen 3.6 image pack: the 333 BF16 tower tensors of the pinned
    /// checkpoint, kept as they are. The tower lies between text
    /// tensors in shard 1, so the coalesced ranges fetch 1,137,999,008 bytes
    /// (measured install, 17.12.); 4 MiB more covers the metadata.
    public static let qwenVisionCompanion = AppModelInstallDescriptor(
        displayName: "Qwen3.6 Image Support",
        repoID: "mlx-community/Qwen3.6-35B-A3B-4bit",
        revision: "38740b847e4cb78f352aba30aa41c76e08e6eb46",
        sourceIndexSHA256: "0b28df60e33753a14e816d3b31577ae2c93884c58430a4a6de6ae9ea483842ea",
        approximateDownloadBytes: 1_137_999_008 + 4_194_304,
        installedBytes: 896_600_320 + 4_194_304,
        rangeStagingBytes: UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: 1_073_741_824)

    /// The Qwen4 image pack: the 333 BF16 tower tensors of the multimodal
    /// conversion, kept as they are. The text model comes from the `-text`
    /// repository, which has no tower. The tower lies between text tensors in
    /// two shards; the coalesced ranges of the pinned headers fetch
    /// 1,058,708,448 bytes in 27 requests (computed, not a measured install),
    /// and 4 MiB more covers the metadata.
    public static let qwen4VisionCompanion = AppModelInstallDescriptor(
        displayName: "Qwen4 Image Support",
        repoID: "mlx-community/Qwen4-35B-A3B-4bit",
        revision: "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
        sourceIndexSHA256: "4bad7e8963ea62c61c6ac3d0d09c8368fbdb61a73e12d995fb76a29ae6b5712d",
        approximateDownloadBytes: 1_058_708_448 + 4_194_304,
        installedBytes: 896_600_320 + 4_194_304,
        rangeStagingBytes: UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: 1_073_741_824)

    /// The image pack of a family, if it has one.
    public static func visionCompanion(for family: ModelFamily) -> AppModelInstallDescriptor? {
        switch family {
        case .gemma4: return .visionCompanion
        case .inkling2: return .inklingVisionCompanion
        case .qwen36: return .qwenVisionCompanion
        case .qwen4: return .qwen4VisionCompanion
        }
    }

    public static let qwen36 = AppModelInstallDescriptor(
        id: "qwen36",
        displayName: "Qwen3.6 35B-A3B 4-bit",
        shortName: "Qwen3.6 35B",
        repoID: "mlx-community/Qwen3.6-35B-A3B-4bit",
        revision: "38740b847e4cb78f352aba30aa41c76e08e6eb46",
        sourceIndexSHA256: "0b28df60e33753a14e816d3b31577ae2c93884c58430a4a6de6ae9ea483842ea",
        approximateDownloadBytes: 19_508_787_456,
        installedBytes: 19_546_491_213,
        rangeStagingBytes: UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: 1_073_741_824)

    /// Text-only Inkling 2 Mini (the vision tower is not installed).
    public static let inkling2 = AppModelInstallDescriptor(
        id: "inkling2",
        displayName: "Inkling 2 Mini 4-bit",
        shortName: "Inkling 2 Mini",
        repoID: "mlx-community/Inkling-2-Mini-4bit",
        revision: "9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62",
        sourceIndexSHA256: "6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5",
        approximateDownloadBytes: 16_671_610_880,
        installedBytes: 16_735_288_369,
        rangeStagingBytes: UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: 1_073_741_824)

    /// Text-only Qwen4-35B-A3B.
    public static let qwen4 = AppModelInstallDescriptor(
        id: "qwen4",
        displayName: "Qwen4 35B-A3B 4-bit",
        shortName: "Qwen4 35B",
        repoID: "mlx-community/Qwen4-35B-A3B-4bit-text",
        revision: "a273992c21ffb7ce7fdfd67c360a6497d5bb364f",
        sourceIndexSHA256: "189aef351de2337359ca5f46db86de309162ced960caa1d306a557ce14d20ac2",
        approximateDownloadBytes: 31_275_042_322,
        installedBytes: 31_297_863_231,
        rangeStagingBytes: UInt64(RemoteChunkPolicy.defaultBytes),
        reserveBytes: 1_073_741_824)

    /// The shipped descriptor for a model family, if one exists.
    public static func descriptor(for family: ModelFamily) -> AppModelInstallDescriptor? {
        switch family {
        case .gemma4: return .default
        case .qwen36: return .qwen36
        case .inkling2: return .inkling2
        case .qwen4: return .qwen4
        }
    }

    /// The family this descriptor installs; nil for an ad-hoc descriptor.
    var family: ModelFamily? {
        ArchConfig.knownArchitectures.keys.first { Self.descriptor(for: $0) == self }
    }

    /// Every model the app can install and select, in picker order.
    public static let all: [AppModelInstallDescriptor] = [.default, .qwen36, .inkling2, .qwen4]

    /// Which of `models` a directory holds (by its manifest), or is meant for
    /// (by its name) when nothing is installed there.
    static func descriptor(
        at directory: URL, in models: [AppModelInstallDescriptor]
    ) -> AppModelInstallDescriptor? {
        if let family = try? ManifestReader.peekFamily(directoryURL: directory) {
            return descriptor(for: family).flatMap { held in models.first { $0 == held } }
        }
        return models.first { $0.installDirectoryName == directory.lastPathComponent }
    }

    /// The shipped descriptor with the given selector, if any.
    public static func descriptor(id: String) -> AppModelInstallDescriptor? {
        all.first { $0.id == id }
    }

    /// Basename of the installed `.gturbo` directory for this descriptor.
    public var installDirectoryName: String { "\(id).gturbo" }

    /// The descriptor the app products select at launch. Defaults to Gemma 4.
    /// See `AppModelSelectionStore` for the precedence of the sources.
    public static var selected: AppModelInstallDescriptor {
        AppModelSelectionStore.standard.load()
    }
}

/// Persists the app's model choice across launches.
///
/// Precedence at launch: `TURBO_FIELDFARE_MODEL=<id>` in the environment, then
/// the stored preference (`defaults write TurboFieldfare model <id>`, written
/// by the model picker), then Gemma 4. Unknown ids fall through to the next
/// source.
public struct AppModelSelectionStore: Sendable {
    public static let environmentKey = "TURBO_FIELDFARE_MODEL"
    public static let defaultsSuiteName = "TurboFieldfare"
    public static let defaultsKey = "model"

    public static let standard = AppModelSelectionStore(
        environment: { ProcessInfo.processInfo.environment },
        read: {
            usesSeparateAppData ? nil : UserDefaults(suiteName: defaultsSuiteName)?.string(forKey: defaultsKey)
        },
        write: {
            if !usesSeparateAppData { UserDefaults(suiteName: defaultsSuiteName)?.set($0, forKey: defaultsKey) }
        })

    /// An isolated app check must neither follow nor change the user's choice.
    private static var usesSeparateAppData: Bool {
        ProcessInfo.processInfo.environment["TURBO_FIELDFARE_APP_DATA_PATH"] != nil
    }

    private let environment: @Sendable () -> [String: String]
    private let read: @Sendable () -> String?
    private let write: @Sendable (String) -> Void

    public init(environment: @escaping @Sendable () -> [String: String],
                read: @escaping @Sendable () -> String?,
                write: @escaping @Sendable (String) -> Void) {
        self.environment = environment
        self.read = read
        self.write = write
    }

    public func load(
        from candidates: [AppModelInstallDescriptor] = AppModelInstallDescriptor.all
    ) -> AppModelInstallDescriptor {
        explicitChoice(from: candidates) ?? candidates.first ?? .default
    }

    /// The model named by the environment or the stored preference, if any.
    public func explicitChoice(
        from candidates: [AppModelInstallDescriptor]
    ) -> AppModelInstallDescriptor? {
        for value in [environment()[Self.environmentKey], read()] {
            if let value, let match = candidates.first(where: { $0.id == value }) {
                return match
            }
        }
        return nil
    }

    public func save(_ descriptor: AppModelInstallDescriptor) {
        write(descriptor.id)
    }
}

public struct AppModelInstallRequirement: Equatable, Sendable {
    public let probePath: String
    public let requiredBytes: UInt64
    public let availableBytes: UInt64

    public init(probePath: String = "", requiredBytes: UInt64, availableBytes: UInt64) {
        self.probePath = probePath
        self.requiredBytes = requiredBytes
        self.availableBytes = availableBytes
    }

    public var canInstall: Bool { availableBytes >= requiredBytes }

    public var shortfallBytes: UInt64 {
        requiredBytes > availableBytes ? requiredBytes - availableBytes : 0
    }
}

public enum AppModelInstallReadiness: Equatable, Sendable {
    case installed
    case checking
    case ready(AppModelInstallRequirement)
    case insufficientSpace(AppModelInstallRequirement)
    case failed(String)

    public var requirement: AppModelInstallRequirement? {
        switch self {
        case .ready(let requirement), .insufficientSpace(let requirement):
            return requirement
        case .installed, .checking, .failed:
            return nil
        }
    }
}
