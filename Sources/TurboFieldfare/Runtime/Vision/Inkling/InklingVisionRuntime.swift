import Foundation
import Metal

/// The Inkling 2 image path: preprocessing, the tower from the installed
/// pack, and the expert-cache release before each encode.
///
/// The pack is checked when the runtime opens, so a missing or altered pack
/// fails the load, not the first image. Under `.onDemand` its 0.64 GB of
/// mapped weights are dropped after each image and mapped again for the
/// next; `.keepReady` holds them. The pages are clean and file-backed either
/// way.
public final class InklingVisionRuntime: VisionTower {
    public let featureLayout: VisionFeatureLayout = .inkling2

    private let context: MetalContext
    private let textModelURL: URL
    private let packURL: URL?
    private let encoder: InklingVisionEncoder
    private let preprocessor: InklingImagePreprocessor
    private var heldPack: InklingVisionPack?

    public static func open(textModelURL: URL, context: MetalContext,
                            visionPackURL: URL? = nil) throws -> InklingVisionRuntime {
        try VisionRuntime.requireSupportedDevice(context.device)
        let pack = try InklingVisionPack.open(textModelURL: textModelURL, context: context,
                                              visionPackURL: visionPackURL)
        let encoder = try InklingVisionEncoder(context: context, config: pack.config)
        return InklingVisionRuntime(context: context, textModelURL: textModelURL,
                                    packURL: visionPackURL, encoder: encoder)
    }

    private init(context: MetalContext, textModelURL: URL, packURL: URL?,
                 encoder: InklingVisionEncoder) {
        self.context = context
        self.textModelURL = textModelURL
        self.packURL = packURL
        self.encoder = encoder
        let resize = ProcessInfo.processInfo.environment["TURBO_FIELDFARE_VISION_CPU_RESIZE"] == "1"
            ? nil : try? VisionResize(context: context)
        self.preprocessor = InklingImagePreprocessor(device: context.device, gpuResize: resize)
    }

    public func admissionTokenCount(fileURL: URL) throws -> Int {
        try preprocessor.geometry(fileURL: fileURL).tokenCount
    }

    public func plan(fileURL: URL) throws -> VisionTowerPlan {
        VisionTowerPlan(fileURL: fileURL,
                        tokenCount: try preprocessor.geometry(fileURL: fileURL).tokenCount)
    }

    public func encode(
        _ plan: VisionTowerPlan,
        languageModel: Model?,
        residencyPolicy: VisionResidencyPolicy,
        checkCancellation: () throws -> Void
    ) throws -> VisionFeatures {
        try encode(languageModel: languageModel, residencyPolicy: residencyPolicy,
                   checkCancellation: checkCancellation) {
            try preprocessor.preprocess(fileURL: plan.fileURL)
        }
    }

    public func encodeStoredImage(
        at fileURL: URL,
        expectedDigest: String,
        languageModel: Model?,
        residencyPolicy: VisionResidencyPolicy,
        checkCancellation: () throws -> Void
    ) throws -> VisionFeatures {
        try encode(languageModel: languageModel, residencyPolicy: residencyPolicy,
                   checkCancellation: checkCancellation) {
            // The stored copy is opaque sRGB within the token limit, so it
            // passes through unchanged and must hash to what the turn recorded.
            let image = try preprocessor.preprocess(fileURL: fileURL)
            guard !image.geometry.resized, image.modelInput.digest == expectedDigest else {
                throw VisionImageError.invalidMetadata(
                    "the stored image no longer matches the turn that recorded it")
            }
            return image
        }
    }

    /// The pixels a stored conversation keeps for `fileURL`.
    public func storableImage(fileURL: URL) throws -> VisionStorableImage {
        let image = try preprocessor.preprocess(fileURL: fileURL)
        return VisionStorableImage(modelInput: image.modelInput,
                                   tokenCount: image.geometry.tokenCount)
    }

    @discardableResult
    public func prewarmWeightRegions() throws -> Int {
        _ = try pack()
        return retainedWeightBytes
    }

    public func releaseCachedWeightRegions() {
        heldPack = nil
    }

    public var retainedWeightBytes: Int { heldPack?.mappedBytes ?? 0 }

    private func pack() throws -> InklingVisionPack {
        if let heldPack { return heldPack }
        let opened = try VisionPackError.opening {
            try InklingVisionPack.open(textModelURL: textModelURL, context: context,
                                       visionPackURL: packURL)
        }
        heldPack = opened
        return opened
    }

    private func encode(
        languageModel: Model?,
        residencyPolicy: VisionResidencyPolicy,
        checkCancellation: () throws -> Void,
        preprocess: () throws -> InklingPreprocessedImage
    ) throws -> VisionFeatures {
        try checkCancellation()
        // As for Gemma: under on-demand the text model's expert cache is
        // released before the tower runs, once the GPU has finished with it.
        var gpuDrainNanoseconds: UInt64 = 0
        if languageModel != nil, residencyPolicy == .onDemand {
            gpuDrainNanoseconds = try drainGPU()
        }
        let transition = languageModel?.prepareExpertResidencyForVision(
            residencyPolicy, gpuDrainNanoseconds: gpuDrainNanoseconds)
        try checkCancellation()
        let image = try preprocess()
        try checkCancellation()
        defer { if residencyPolicy == .onDemand { heldPack = nil } }
        let weights = try pack()
        let output = try Self.reportingBadWeights {
            try encoder.encode(
                pixels: image.pixels, height: image.geometry.paddedHeight,
                width: image.geometry.paddedWidth, weights: weights)
        }
        guard output.tokenCount == image.geometry.tokenCount else {
            throw VisionRuntimeError.invalidInput(
                "the tower produced \(output.tokenCount) tokens for a "
                    + "\(image.geometry.tokenCount)-token image")
        }
        return VisionFeatures(
            buffer: output.buffer, tokenCount: output.tokenCount,
            hiddenSize: output.hiddenSize, gpuNanoseconds: output.gpuNanoseconds,
            scratchBytes: 0, attentionVariant: nil, projectorPath: nil,
            expertResidencyTransition: transition, preprocessing: nil, layout: .inkling2)
    }

    /// A tensor the tower needs and the pack lacks, or has in another size, is
    /// the pack's fault. The image and the GPU stay errors of their own.
    static func reportingBadWeights<T>(_ body: () throws -> T) throws -> T {
        do {
            return try body()
        } catch let error as InklingVisionError {
            switch error {
            case .missingTensor, .wrongTensorSize:
                throw VisionPackError.invalidMetadata("\(error)")
            case .unsupportedConfig, .invalidImage, .commandFailed:
                throw error
            }
        }
    }

    private func drainGPU() throws -> UInt64 {
        let started = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        guard let commandBuffer = context.queue.makeCommandBuffer() else {
            throw VisionRuntimeError.commandFailed("no command buffer")
        }
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let detail = metalCommandBufferFailureDetail(label: commandBuffer.label,
                                                        status: commandBuffer.status,
                                                        error: commandBuffer.error) {
            throw VisionRuntimeError.commandFailed(detail)
        }
        return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - started
    }
}
