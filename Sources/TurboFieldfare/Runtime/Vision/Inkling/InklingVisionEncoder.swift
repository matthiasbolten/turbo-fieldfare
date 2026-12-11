import Foundation
import Metal

/// Shape of the Inkling 2 vision tower (`vision_config` of the checkpoint plus
/// the constants of mlx-lm's `VisionArgs`).
public struct InklingVisionConfig: Sendable, Equatable {
    public var hiddenSize: Int
    public var numLayers: Int
    public var numHeads: Int
    public var patchSize: Int
    public var mergeSize: Int
    public var positionGridSize: Int
    public var intermediateSize: Int
    public var projectionHiddenSize: Int
    public var textHiddenSize: Int
    public var channels: Int
    public var layerNormEpsilon: Float
    public var ropeTheta: Float

    public init(hiddenSize: Int, numLayers: Int, numHeads: Int, patchSize: Int,
                mergeSize: Int, positionGridSize: Int, intermediateSize: Int,
                projectionHiddenSize: Int, textHiddenSize: Int, channels: Int = 3,
                layerNormEpsilon: Float = 1e-5, ropeTheta: Float = 10_000) {
        self.hiddenSize = hiddenSize
        self.numLayers = numLayers
        self.numHeads = numHeads
        self.patchSize = patchSize
        self.mergeSize = mergeSize
        self.positionGridSize = positionGridSize
        self.intermediateSize = intermediateSize
        self.projectionHiddenSize = projectionHiddenSize
        self.textHiddenSize = textHiddenSize
        self.channels = channels
        self.layerNormEpsilon = layerNormEpsilon
        self.ropeTheta = ropeTheta
    }

    /// Inkling 2 Mini (`mlx-community/Inkling-2-Mini-4bit`).
    public static let inkling2Mini = InklingVisionConfig(
        hiddenSize: 1_024, numLayers: 23, numHeads: 16, patchSize: 20, mergeSize: 2,
        positionGridSize: 32, intermediateSize: 4_096, projectionHiddenSize: 4_096,
        textHiddenSize: 2_304)

    public var patchDimension: Int { patchSize * patchSize * channels }
    /// Pixels per image token along each side.
    public var blockSize: Int { patchSize * mergeSize }

    func validate() throws {
        guard numHeads > 0, hiddenSize == numHeads * InklingVisionKernels.headDimension else {
            throw InklingVisionError.unsupportedConfig("head dimension must be 64")
        }
        guard numLayers > 0, patchSize > 0, mergeSize > 0, positionGridSize > 0,
              intermediateSize > 0, projectionHiddenSize > 0, textHiddenSize > 0,
              channels > 0 else {
            throw InklingVisionError.unsupportedConfig("non-positive size")
        }
    }
}

public enum InklingVisionError: Error, Equatable, CustomStringConvertible {
    case unsupportedConfig(String)
    case invalidImage(String)
    case missingTensor(String)
    case wrongTensorSize(String, expected: Int, actual: Int)
    case commandFailed(String)

    public var description: String {
        switch self {
        case .unsupportedConfig(let detail): "Unsupported Inkling vision config: \(detail)"
        case .invalidImage(let detail): "Invalid image for the Inkling vision tower: \(detail)"
        case .missingTensor(let name): "Inkling vision tensor missing: \(name)"
        case .wrongTensorSize(let name, let expected, let actual):
            "Inkling vision tensor \(name) has \(actual) bytes, expected \(expected)"
        case .commandFailed(let detail): "Inkling vision tower failed: \(detail)"
        }
    }
}

/// BF16 tensors by their mlx-lm name below `model.vision_tower.`, e.g.
/// `layers.3.mlp.fc1.weight`.
public protocol InklingVisionWeights: AnyObject {
    /// The buffer holding the tensor, its offset and its size in bytes.
    func tensor(_ name: String) throws -> (buffer: MTLBuffer, offset: Int, bytes: Int)
}

public struct InklingVisionOutput: @unchecked Sendable {
    /// float32 (tokenCount, hiddenSize), one row per 2×2 block in raster order.
    public let buffer: MTLBuffer
    public let tokenCount: Int
    public let hiddenSize: Int
    public let gpuNanoseconds: UInt64
}

/// The Inkling 2 vision tower on the GPU: patch embedding with interpolated
/// position table, 23 pre-norm layers with 2-D RoPE, and the 2×2 merger.
/// The residual stream stays float32; GEMM inputs are BF16 like the weights.
/// Scratch scales with the patch count; the score matrix is never stored.
public final class InklingVisionEncoder {
    public let config: InklingVisionConfig
    private let context: MetalContext
    private let kernels: InklingVisionKernels

    public init(context: MetalContext, config: InklingVisionConfig = .inkling2Mini) throws {
        try config.validate()
        self.config = config
        self.context = context
        self.kernels = try InklingVisionKernels(context: context)
    }

    /// Image tokens for an image of `height` × `width` pixels after padding.
    public func tokenCount(height: Int, width: Int) -> Int {
        (height / config.blockSize) * (width / config.blockSize)
    }

    /// Encodes one normalised, padded image: float32 (C, H, W), H and W
    /// multiples of `blockSize`. `observe` (tests) receives the float32 states
    /// named as in the Phase 1 goldens: `embeddings`, `pre_layernorm`,
    /// `layer_<i>`, `merger`; it makes every stage wait for the GPU.
    public func encode(pixels: MTLBuffer, height: Int, width: Int,
                       weights: InklingVisionWeights,
                       observe: ((String, [Float]) -> Void)? = nil) throws -> InklingVisionOutput {
        let c = config
        guard height > 0, width > 0,
              height % c.blockSize == 0, width % c.blockSize == 0 else {
            throw InklingVisionError.invalidImage(
                "\(width)×\(height) is not a positive multiple of \(c.blockSize)")
        }
        guard pixels.length >= c.channels * height * width * 4 else {
            throw InklingVisionError.invalidImage("pixel buffer too small")
        }
        let gridH = height / c.patchSize, gridW = width / c.patchSize
        let patches = gridH * gridW
        let rows = patches + 1
        let tokens = patches / (c.mergeSize * c.mergeSize)
        let D = c.hiddenSize

        func tensor(_ name: String, _ count: Int) throws -> (MTLBuffer, Int) {
            let t = try weights.tensor(name)
            guard t.bytes == count * 2 else {
                throw InklingVisionError.wrongTensorSize(name, expected: count * 2, actual: t.bytes)
            }
            return (t.buffer, t.offset)
        }
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            guard let b = context.device.makeBuffer(length: max(bytes, 16),
                                                    options: .storageModeShared) else {
                throw InklingVisionError.commandFailed("could not allocate \(bytes) bytes")
            }
            return b
        }

        let patchBuffer = try buffer(patches * c.patchDimension * 2)
        let hidden = try buffer(rows * D * 4)
        let normed = try buffer(rows * D * 2)
        let q = try buffer(rows * D * 4), k = try buffer(rows * D * 4), v = try buffer(rows * D * 4)
        let branch = try buffer(rows * D * 4)
        let wide = max(c.intermediateSize, c.projectionHiddenSize)
        let mlp = try buffer(rows * wide * 4)
        let mlpBF16 = try buffer(rows * wide * 2)
        let output = try buffer(tokens * c.textHiddenSize * 4)

        var gpuNanoseconds: UInt64 = 0
        func run(_ name: String?, _ body: (MTLCommandBuffer) throws -> Void,
                 state: (MTLBuffer, Int, Int)? = nil) throws {
            guard let cb = context.queue.makeCommandBuffer() else {
                throw InklingVisionError.commandFailed("no command buffer")
            }
            try body(cb)
            cb.commit()
            cb.waitUntilCompleted()
            if let detail = metalCommandBufferFailureDetail(label: cb.label, status: cb.status,
                                                            error: cb.error) {
                throw InklingVisionError.commandFailed(detail)
            }
            gpuNanoseconds += UInt64(max(0, cb.gpuEndTime - cb.gpuStartTime) * 1_000_000_000)
            if let observe, let name, let state {
                let p = (state.0.contents() + state.1).bindMemory(to: Float.self,
                                                                  capacity: state.2)
                observe(name, Array(UnsafeBufferPointer(start: p, count: state.2)))
            }
        }

        // Embedding. Without `observe` the embedding and pre-norm share a buffer.
        let embed: (MTLCommandBuffer) throws -> Void = { cb in
            self.kernels.encodePatchify(cb, pixels: pixels, patches: patchBuffer,
                                        height: height, width: width, patch: c.patchSize,
                                        merge: c.mergeSize, channels: c.channels)
            self.kernels.encodeLinear(cb, input: patchBuffer,
                                      weight: try tensor("embeddings.patch_embedding.weight",
                                                         D * c.patchDimension),
                                      output: hidden, outputOffset: D * 4,
                                      m: patches, n: D, k: c.patchDimension)
            self.kernels.encodeEmbedFinish(
                cb, hidden: hidden,
                table: try tensor("embeddings.position_embedding.weight",
                                  c.positionGridSize * c.positionGridSize * D),
                cls: try tensor("embeddings.class_embedding", D),
                clsPosition: try tensor("embeddings.cls_position_embedding", D),
                gridHeight: gridH, gridWidth: gridW, merge: c.mergeSize,
                side: c.positionGridSize, width: D)
        }
        let preNorm: (MTLCommandBuffer) throws -> Void = { cb in
            self.kernels.encodeLayerNorm(cb, input: hidden,
                                         weight: try tensor("pre_layernorm.weight", D),
                                         bias: try tensor("pre_layernorm.bias", D),
                                         output: hidden, outputIsBF16: false,
                                         rows: rows, width: D, eps: c.layerNormEpsilon)
        }
        if observe != nil {
            try run("embeddings", embed, state: (hidden, 0, rows * D))
            try run("pre_layernorm", preNorm, state: (hidden, 0, rows * D))
        } else {
            try run(nil) { cb in try embed(cb); try preNorm(cb) }
        }

        for layer in 0..<c.numLayers {
            let p = "layers.\(layer)."
            try run("layer_\(layer)", { cb in
                kernels.encodeLayerNorm(cb, input: hidden,
                                        weight: try tensor(p + "layernorm_before.weight", D),
                                        bias: try tensor(p + "layernorm_before.bias", D),
                                        output: normed, outputIsBF16: true,
                                        rows: rows, width: D, eps: c.layerNormEpsilon)
                for (name, out) in [("q_proj", q), ("k_proj", k), ("v_proj", v)] {
                    kernels.encodeLinear(cb, input: normed,
                                         weight: try tensor(p + "self_attn.\(name).weight", D * D),
                                         output: out, m: rows, n: D, k: D)
                }
                kernels.encodeQKVBiasRoPE(cb, q: q, k: k, v: v,
                                          qBias: try tensor(p + "self_attn.q_proj.bias", D),
                                          kBias: try tensor(p + "self_attn.k_proj.bias", D),
                                          vBias: try tensor(p + "self_attn.v_proj.bias", D),
                                          rows: rows, heads: c.numHeads, gridWidth: gridW,
                                          merge: c.mergeSize, theta: c.ropeTheta)
                kernels.encodeAttention(cb, q: q, k: k, v: v, output: normed,
                                        rows: rows, heads: c.numHeads)
                kernels.encodeLinear(cb, input: normed,
                                     weight: try tensor(p + "self_attn.out_proj.weight", D * D),
                                     output: branch, m: rows, n: D, k: D)
                kernels.encodeScaledResidual(cb, hidden: hidden, branch: branch,
                                             bias: try tensor(p + "self_attn.out_proj.bias", D),
                                             lambda: try tensor(p + "lambda_1", D),
                                             rows: rows, width: D)
                kernels.encodeLayerNorm(cb, input: hidden,
                                        weight: try tensor(p + "layernorm_after.weight", D),
                                        bias: try tensor(p + "layernorm_after.bias", D),
                                        output: normed, outputIsBF16: true,
                                        rows: rows, width: D, eps: c.layerNormEpsilon)
                let I = c.intermediateSize
                kernels.encodeLinear(cb, input: normed,
                                     weight: try tensor(p + "mlp.fc1.weight", I * D),
                                     output: mlp, m: rows, n: I, k: D)
                kernels.encodeBiasGELU(cb, input: mlp, bias: try tensor(p + "mlp.fc1.bias", I),
                                       output: mlpBF16, rows: rows, width: I)
                kernels.encodeLinear(cb, input: mlpBF16,
                                     weight: try tensor(p + "mlp.fc2.weight", D * I),
                                     output: branch, m: rows, n: D, k: I)
                kernels.encodeScaledResidual(cb, hidden: hidden, branch: branch,
                                             bias: try tensor(p + "mlp.fc2.bias", D),
                                             lambda: try tensor(p + "lambda_2", D),
                                             rows: rows, width: D)
            }, state: (hidden, 0, rows * D))
        }

        // Merger: without CLS the block-ordered patches are already (tokens, 4·D).
        let mergedWidth = c.mergeSize * c.mergeSize * D
        let P = c.projectionHiddenSize
        try run("merger", { cb in
            kernels.encodeToBF16(cb, input: hidden, inputOffset: D * 4, output: normed,
                                 count: patches * D)
            kernels.encodeLinear(cb, input: normed,
                                 weight: try tensor("merger.linear_1.weight", P * mergedWidth),
                                 output: mlp, m: tokens, n: P, k: mergedWidth)
            kernels.encodeBiasGELU(cb, input: mlp, bias: nil, output: mlpBF16,
                                   rows: tokens, width: P)
            kernels.encodeLinear(cb, input: mlpBF16,
                                 weight: try tensor("merger.linear_2.weight", c.textHiddenSize * P),
                                 output: output, m: tokens, n: c.textHiddenSize, k: P)
        }, state: (output, 0, tokens * c.textHiddenSize))

        return InklingVisionOutput(buffer: output, tokenCount: tokens,
                                   hiddenSize: c.textHiddenSize, gpuNanoseconds: gpuNanoseconds)
    }
}
