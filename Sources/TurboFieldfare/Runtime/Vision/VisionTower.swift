import Foundation

/// An image planned for one model family's tower: the token count its span
/// takes, known from the headers before any pixel is decoded.
///
/// For Gemma the plan keeps the file open, so the encode reads exactly the
/// bytes the count came from. Inkling's preprocessing reads the file again;
/// a file changed in between gives a different count, which the caller's
/// span check refuses.
public struct VisionTowerPlan {
    public let fileURL: URL
    public let tokenCount: Int
    let gemma: VisionImagePlan?
    /// Qwen 3.6: the merged grid the image was planned with.
    let grid: VisionImageGrid?

    init(fileURL: URL, tokenCount: Int, gemma: VisionImagePlan? = nil, grid: VisionImageGrid? = nil) {
        self.fileURL = fileURL
        self.tokenCount = tokenCount
        self.gemma = gemma
        self.grid = grid
    }
}

/// Plans images for one family's tower. `VisionTower` plans this way, and so
/// does Gemma's preprocessor on its own, without a pack.
public protocol VisionImagePlanning {
    func towerPlan(fileURL: URL) throws -> VisionTowerPlan
}

extension Gemma4ImagePreprocessor: VisionImagePlanning {
    public func towerPlan(fileURL: URL) throws -> VisionTowerPlan {
        let plan = try plan(fileURL: fileURL)
        return VisionTowerPlan(fileURL: fileURL, tokenCount: plan.geometry.softTokenCount,
                               gemma: plan)
    }
}

/// What a stored conversation keeps of an image: the exact pixels the tower
/// read, so a replay encodes the same input whatever the source file became.
public struct VisionStorableImage: Sendable {
    public let modelInput: VisionModelInputPixels
    public let tokenCount: Int
}

/// The image path of the loaded model family, as CLI, server and app use it.
/// Gemma 4 (`VisionRuntime`), Inkling 2 (`InklingVisionRuntime`) and Qwen 3.6
/// (`QwenVisionRuntime`) each implement it; `openVisionTower` picks the one
/// the text model needs.
public protocol VisionTower: AnyObject, VisionImagePlanning {
    var featureLayout: VisionFeatureLayout { get }

    /// The token count from the headers alone, for admission. The stream is
    /// not verified, so a truncated file can pass here and fail the encode.
    func admissionTokenCount(fileURL: URL) throws -> Int

    /// The image planned for encoding.
    func plan(fileURL: URL) throws -> VisionTowerPlan

    func encode(
        _ plan: VisionTowerPlan,
        languageModel: Model?,
        residencyPolicy: VisionResidencyPolicy,
        checkCancellation: () throws -> Void
    ) throws -> VisionFeatures

    /// Encodes the copy a stored conversation kept, refusing it unless its
    /// pixels still hash to what the turn recorded.
    func encodeStoredImage(
        at fileURL: URL,
        expectedDigest: String,
        languageModel: Model?,
        residencyPolicy: VisionResidencyPolicy,
        checkCancellation: () throws -> Void
    ) throws -> VisionFeatures

    /// The pixels a stored conversation keeps for `fileURL`.
    func storableImage(fileURL: URL) throws -> VisionStorableImage

    /// Maps the tower's weights now and keeps them, as Keep Ready does.
    @discardableResult func prewarmWeightRegions() throws -> Int
    func releaseCachedWeightRegions()
    /// Bytes of tower weights held mapped between images.
    var retainedWeightBytes: Int { get }
}

extension VisionTower {
    public func towerPlan(fileURL: URL) throws -> VisionTowerPlan {
        try plan(fileURL: fileURL)
    }

    /// Plans and encodes `fileURL`. Under on-demand residency a file that
    /// cannot be planned leaves no tower weights mapped. This covers calls
    /// through the protocol (`any VisionTower`, and Qwen 3.6 and Inkling 2
    /// directly); Gemma's `VisionRuntime` has its own `encodeImage(at:)`,
    /// which concrete calls use. How each family's `encode` cleans up after a
    /// failure that comes later is its own: Qwen 3.6 releases on every exit.
    public func encodeImage(
        at fileURL: URL,
        languageModel: Model? = nil,
        residencyPolicy: VisionResidencyPolicy = .defaultPolicy,
        checkCancellation: () throws -> Void = {}
    ) throws -> VisionFeatures {
        let plan: VisionTowerPlan
        do {
            plan = try self.plan(fileURL: fileURL)
        } catch {
            if residencyPolicy == .onDemand { releaseCachedWeightRegions() }
            throw error
        }
        return try encode(plan, languageModel: languageModel,
                          residencyPolicy: residencyPolicy, checkCancellation: checkCancellation)
    }

    public var markerTokensPerImage: Int {
        VisionImageTokenBudget.markerTokensPerImage(for: featureLayout)
    }
}

/// Opens the image path for the text model's family. Families without an
/// image tower throw `VisionRuntimeError.invalidInput`; a missing or invalid
/// pack throws as the family's runtime does.
public func openVisionTower(textModelURL: URL,
                            context: MetalContext,
                            visionPackURL: URL? = nil) throws -> any VisionTower {
    switch try ManifestReader.peekFamily(directoryURL: textModelURL) {
    case .gemma4:
        return try VisionRuntime.open(textModelURL: textModelURL, context: context,
                                      visionPackURL: visionPackURL)
    case .inkling2:
        return try InklingVisionRuntime.open(textModelURL: textModelURL, context: context,
                                             visionPackURL: visionPackURL)
    case .qwen36:
        return try QwenVisionRuntime.open(textModelURL: textModelURL, context: context,
                                          visionPackURL: visionPackURL)
    case let family:
        throw VisionRuntimeError.invalidInput(
            "image input is only available for \(ModelFamily.imageInputFamilyNames), "
                + "not \(family.rawValue)")
    }
}

extension ModelFamily {
    /// Whether the family has an image tower at all; the pack may still be
    /// missing.
    public var supportsImageInput: Bool { visionFeatureLayout != nil }

    /// Whether the family has an image pack to install.
    public var hasVisionPack: Bool { supportsImageInput }

    /// The families that take images, for messages that name them.
    public static let imageInputFamilyNames = "Gemma 4, Inkling 2 and Qwen 3.6"

    /// The feature layout of the family's tower, for families that take
    /// images.
    public var visionFeatureLayout: VisionFeatureLayout? {
        switch self {
        case .gemma4: .gemma4
        case .inkling2: .inkling2
        case .qwen36: .qwen36
        case .qwen4: nil
        }
    }
}

extension VisionRuntime: VisionTower {
    public var featureLayout: VisionFeatureLayout { .gemma4 }

    public func admissionTokenCount(fileURL: URL) throws -> Int {
        try Gemma4ImagePreprocessor(device: context.device, config: config)
            .admissionGeometry(fileURL: fileURL).softTokenCount
    }

    public func plan(fileURL: URL) throws -> VisionTowerPlan {
        let plan = try Gemma4ImagePreprocessor(device: context.device, config: config)
            .plan(fileURL: fileURL)
        return VisionTowerPlan(fileURL: fileURL, tokenCount: plan.geometry.softTokenCount,
                               gemma: plan)
    }

    public func encode(
        _ plan: VisionTowerPlan,
        languageModel: Model?,
        residencyPolicy: VisionResidencyPolicy,
        checkCancellation: () throws -> Void
    ) throws -> VisionFeatures {
        if let gemma = plan.gemma {
            return try encodeImage(plan: gemma, languageModel: languageModel,
                                   residencyPolicy: residencyPolicy,
                                   checkCancellation: checkCancellation)
        }
        return try encodeImage(at: plan.fileURL, languageModel: languageModel,
                               residencyPolicy: residencyPolicy,
                               checkCancellation: checkCancellation)
    }

    public func storableImage(fileURL: URL) throws -> VisionStorableImage {
        // The CPU filter, as the app has always stored Gemma images.
        let preprocessor = Gemma4ImagePreprocessor(device: context.device)
        let output = try preprocessor.preprocess(try preprocessor.plan(fileURL: fileURL),
                                                 capturingModelInput: true)
        guard let modelInput = output.modelInput else {
            throw VisionImageError.invalidMetadata("preprocessing kept no model-input copy")
        }
        return VisionStorableImage(modelInput: modelInput,
                                   tokenCount: output.pixels.geometry.softTokenCount)
    }
}
