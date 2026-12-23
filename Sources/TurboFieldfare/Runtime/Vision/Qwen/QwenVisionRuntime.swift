import Foundation
import Metal

/// The Qwen 3.6 and Qwen4 image path: preprocessing, the tower from the installed
/// pack, and the expert-cache release before each encode. Its features
/// carry each image's merged grid.
///
/// `openVisionTower` opens it for a text model of either family; the family
/// decides which pack is accepted. The pack is checked
/// when the runtime opens; under
/// `.onDemand` its 0.9 GB of mapped weights and the folded patch weight are
/// dropped after each image, `.keepReady` holds them.
public final class QwenVisionRuntime: VisionTower {
    public let featureLayout: VisionFeatureLayout

    private let context: MetalContext
    private let textModelURL: URL
    private let packURL: URL?
    private let encoder: QwenVisionEncoder
    private let preprocessor: QwenImagePreprocessor
    private var heldPack: QwenVisionPack?

    public static func open(textModelURL: URL, context: MetalContext,
                            visionPackURL: URL? = nil) throws -> QwenVisionRuntime {
        try VisionRuntime.requireSupportedDevice(context.device)
        let pack = try QwenVisionPack.open(textModelURL: textModelURL, context: context,
                                           visionPackURL: visionPackURL)
        let encoder = try QwenVisionEncoder(context: context, config: pack.config)
        return QwenVisionRuntime(context: context, textModelURL: textModelURL,
                                 packURL: visionPackURL, encoder: encoder,
                                 featureLayout: pack.featureLayout)
    }

    private init(context: MetalContext, textModelURL: URL, packURL: URL?, encoder: QwenVisionEncoder,
                 featureLayout: VisionFeatureLayout) {
        self.featureLayout = featureLayout
        self.context = context
        self.textModelURL = textModelURL
        self.packURL = packURL
        self.encoder = encoder
        let resize = ProcessInfo.processInfo.environment["TURBO_FIELDFARE_VISION_CPU_RESIZE"] == "1"
            ? nil : try? VisionResize(context: context)
        self.preprocessor = QwenImagePreprocessor(device: context.device, gpuResize: resize)
    }

    public func admissionTokenCount(fileURL: URL) throws -> Int {
        try preprocessor.geometry(fileURL: fileURL).tokenCount
    }

    public func plan(fileURL: URL) throws -> VisionTowerPlan {
        let geometry = try preprocessor.geometry(fileURL: fileURL)
        return VisionTowerPlan(fileURL: fileURL, tokenCount: geometry.tokenCount, grid: geometry.grid)
    }

    public func encode(
        _ plan: VisionTowerPlan,
        languageModel: Model?,
        residencyPolicy: VisionResidencyPolicy,
        checkCancellation: () throws -> Void
    ) throws -> VisionFeatures {
        try encode(languageModel: languageModel, residencyPolicy: residencyPolicy,
                   checkCancellation: checkCancellation) {
            // Preprocessing reads the file again. A file that no longer has
            // the planned size is refused here, before the weights are
            // touched: the prompt was laid out for the planned grid.
            let image = try preprocessor.preprocess(fileURL: plan.fileURL)
            guard image.geometry.tokenCount == plan.tokenCount,
                  plan.grid == nil || image.geometry.grid == plan.grid else {
                throw VisionRuntimeError.invalidInput(
                    "the image changed since it was planned: \(image.geometry.grid.rows)×"
                    + "\(image.geometry.grid.columns) tokens instead of \(plan.tokenCount)")
            }
            return image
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
            // The stored copy is opaque sRGB at the model size; it is taken
            // as it is and must hash to what the turn recorded.
            let image = try preprocessor.preprocessStored(fileURL: fileURL)
            guard image.modelInput.digest == expectedDigest else {
                throw VisionImageError.invalidMetadata(
                    "the stored image no longer matches the turn that recorded it")
            }
            return image
        }
    }

    public func storableImage(fileURL: URL) throws -> VisionStorableImage {
        let image = try preprocessor.preprocess(fileURL: fileURL)
        return VisionStorableImage(modelInput: image.modelInput, tokenCount: image.geometry.tokenCount)
    }

    /// Maps the pack and folds the patch weight; the runtime holds them only
    /// once both succeeded.
    @discardableResult
    public func prewarmWeightRegions() throws -> Int {
        heldPack = try preparedPack().pack
        return retainedWeightBytes
    }

    public func releaseCachedWeightRegions() {
        heldPack = nil
    }

    public var retainedWeightBytes: Int { heldPack?.mappedBytes ?? 0 }

    /// The held pack, or a newly mapped one, with its folded patch weight.
    /// Nothing is held by this call.
    private func preparedPack() throws -> (pack: QwenVisionPack, folded: QwenFoldedPatchWeight) {
        let pack = try heldPack ?? VisionPackError.opening {
            try QwenVisionPack.open(textModelURL: textModelURL, context: context,
                                    visionPackURL: packURL)
        }
        return (pack, try pack.foldedPatchWeight(using: encoder))
    }

    private func encode(
        languageModel: Model?,
        residencyPolicy: VisionResidencyPolicy,
        checkCancellation: () throws -> Void,
        preprocess: () throws -> QwenPreprocessedImage
    ) throws -> VisionFeatures {
        // Under onDemand nothing stays mapped after this image, whether it
        // succeeds, fails or is cancelled, even what an earlier keepReady
        // image or a prewarm left.
        defer { if residencyPolicy == .onDemand { heldPack = nil } }
        try checkCancellation()
        var gpuDrainNanoseconds: UInt64 = 0
        if languageModel != nil, residencyPolicy == .onDemand {
            gpuDrainNanoseconds = try drainGPU()
        }
        let transition = languageModel?.prepareExpertResidencyForVision(
            residencyPolicy, gpuDrainNanoseconds: gpuDrainNanoseconds)
        try checkCancellation()
        let image = try preprocess()
        try checkCancellation()
        let (weights, folded) = try preparedPack()
        if residencyPolicy == .keepReady { heldPack = weights }
        let output = try encoder.encode(
            pixels: image.pixels, height: image.geometry.height, width: image.geometry.width,
            weights: weights, folded: folded, checkCancellation: checkCancellation)
        let grid = image.geometry.grid
        guard output.tokenCount == grid.tokenCount else {
            throw VisionRuntimeError.invalidInput(
                "the tower produced \(output.tokenCount) tokens for a \(grid.tokenCount)-token image")
        }
        return VisionFeatures(
            buffer: output.buffer, tokenCount: output.tokenCount,
            hiddenSize: output.hiddenSize, gpuNanoseconds: output.gpuNanoseconds,
            scratchBytes: 0, attentionVariant: nil, projectorPath: nil,
            expertResidencyTransition: transition, preprocessing: nil, layout: weights.featureLayout, grid: grid)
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
