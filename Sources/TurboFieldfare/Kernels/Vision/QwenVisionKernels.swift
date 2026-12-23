import Metal

/// Dispatchers for `qwen_vision.metal`, plus three functions of the Inkling
/// tower's shader, unchanged: LayerNorm with BF16 output, the BF16 linear
/// layer and the erf GELU of the merger. Those three get their own pipelines
/// here, so every Qwen dispatch can fail loudly without touching Inkling's
/// dispatchers. The head dimension is fixed at 72.
package final class QwenVisionKernels {
    package static let headDimension = 72
    /// K tile of the shared linear layer (`inkling_vision_linear_bf16_f32`).
    package static let linearTileK = 64

    private let fold: MTLComputePipelineState
    private let patchEmbed: MTLComputePipelineState
    private let addPosition: MTLComputePipelineState
    private let qkvRoPE: MTLComputePipelineState
    private let attention: MTLComputePipelineState
    private let biasResidual: MTLComputePipelineState
    private let addBias: MTLComputePipelineState
    private let biasGELUTanh: MTLComputePipelineState
    private let layerNormBF16: MTLComputePipelineState
    private let linear: MTLComputePipelineState
    private let biasGELUErf: MTLComputePipelineState

    package init(context: MetalContext) throws {
        // Safe math, as for Inkling: pow, exp, sin, cos and tanh are compared
        // against float32 references and must not change with fast-math.
        let qwen = try MetalContext.privateLibrary(
            device: context.device, module: "qwen_vision", mathMode: .safe)
        let inkling = try MetalContext.privateLibrary(
            device: context.device, module: "inkling_vision", mathMode: .safe)
        func make(_ library: MTLLibrary, _ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw MetalError.missingFunction(name)
            }
            return try context.device.makeComputePipelineState(function: function)
        }
        fold = try make(qwen, "qwen_vision_fold_patch_weight")
        patchEmbed = try make(qwen, "qwen_vision_patch_embed")
        addPosition = try make(qwen, "qwen_vision_add_position")
        qkvRoPE = try make(qwen, "qwen_vision_qkv_rope")
        attention = try make(qwen, "qwen_vision_attention")
        biasResidual = try make(qwen, "qwen_vision_bias_residual")
        addBias = try make(qwen, "qwen_vision_add_bias")
        biasGELUTanh = try make(qwen, "qwen_vision_bias_gelu_tanh")
        layerNormBF16 = try make(inkling, "inkling_vision_layernorm_bf16")
        // Only devices with Metal tensor ops compile this one.
        linear = try make(inkling, "inkling_vision_linear_bf16_f32")
        biasGELUErf = try make(inkling, "inkling_vision_bias_gelu")
    }

    /// weight (O, T, patchDim) BF16 → folded (O, patchDim) float32, the T
    /// slices added in float32.
    package func encodeFoldPatchWeight(_ cb: MTLCommandBuffer, weight: (MTLBuffer, Int),
                                       folded: MTLBuffer, outputs: Int, frames: Int,
                                       patchDim: Int, channelsFirst: Int?) throws {
        try dispatch1D(cb, fold, "fold", count: outputs * patchDim) { e in
            e.setBuffer(weight.0, offset: weight.1, index: 0)
            e.setBuffer(folded, offset: 0, index: 1)
            setUInts(e, [outputs, frames, patchDim, channelsFirst ?? 0], from: 2)
        }
    }

    /// hidden (m, d) float32 = patches · foldedᵀ + bias, the patches gathered
    /// from pixels (C, H, W) float32 at the grid cells `gather` names.
    package func encodePatchEmbed(_ cb: MTLCommandBuffer, pixels: MTLBuffer, gather: MTLBuffer,
                                  folded: MTLBuffer, bias: (MTLBuffer, Int), hidden: MTLBuffer,
                                  m: Int, d: Int, height: Int, width: Int, patch: Int,
                                  channels: Int) throws {
        guard m > 0, d > 0 else { return }
        let e = try encoder(cb, "patch embedding")
        e.setComputePipelineState(patchEmbed)
        e.setBuffer(pixels, offset: 0, index: 0)
        e.setBuffer(gather, offset: 0, index: 1)
        e.setBuffer(folded, offset: 0, index: 2)
        e.setBuffer(bias.0, offset: bias.1, index: 3)
        e.setBuffer(hidden, offset: 0, index: 4)
        setUInts(e, [m, d, height, width, patch, channels], from: 5)
        e.dispatchThreadgroups(MTLSize(width: (d + 15) / 16, height: (m + 15) / 16, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        e.endEncoding()
    }

    /// hidden (m, d) += the position table interpolated at each patch's taps.
    package func encodeAddPosition(_ cb: MTLCommandBuffer, hidden: MTLBuffer,
                                   table: (MTLBuffer, Int), tapIndex: MTLBuffer,
                                   tapWeight: MTLBuffer, m: Int, d: Int) throws {
        try dispatch1D(cb, addPosition, "position", count: m * d) { e in
            e.setBuffer(hidden, offset: 0, index: 0)
            e.setBuffer(table.0, offset: table.1, index: 1)
            e.setBuffer(tapIndex, offset: 0, index: 2)
            e.setBuffer(tapWeight, offset: 0, index: 3)
            setUInts(e, [m, d], from: 4)
        }
    }

    /// qkv (m, 3·heads·72) → q, k, v with the bias added, q and k rotated by
    /// each row's (row, column) position.
    package func encodeQKVRoPE(_ cb: MTLCommandBuffer, qkv: MTLBuffer, bias: (MTLBuffer, Int),
                               position: MTLBuffer, q: MTLBuffer, k: MTLBuffer, v: MTLBuffer,
                               m: Int, heads: Int, theta: Float) throws {
        try dispatch1D(cb, qkvRoPE, "rotary", count: m * heads * Self.headDimension / 2) { e in
            e.setBuffer(qkv, offset: 0, index: 0)
            e.setBuffer(bias.0, offset: bias.1, index: 1)
            e.setBuffer(position, offset: 0, index: 2)
            e.setBuffer(q, offset: 0, index: 3)
            e.setBuffer(k, offset: 0, index: 4)
            e.setBuffer(v, offset: 0, index: 5)
            setUInts(e, [m, heads], from: 6)
            var value = theta
            e.setBytes(&value, length: 4, index: 8)
        }
    }

    /// Bidirectional attention over float32 Q, K, V (rows, heads·72); BF16 output.
    package func encodeAttention(_ cb: MTLCommandBuffer, q: MTLBuffer, k: MTLBuffer, v: MTLBuffer,
                                 output: MTLBuffer, rows: Int, heads: Int) throws {
        guard rows > 0 else { return }
        let e = try encoder(cb, "attention")
        e.setComputePipelineState(attention)
        e.setBuffer(q, offset: 0, index: 0)
        e.setBuffer(k, offset: 0, index: 1)
        e.setBuffer(v, offset: 0, index: 2)
        e.setBuffer(output, offset: 0, index: 3)
        setUInts(e, [rows, heads], from: 4)
        var scale = 1 / Float(Self.headDimension).squareRoot()
        e.setBytes(&scale, length: 4, index: 6)
        e.dispatchThreadgroups(MTLSize(width: (rows + 31) / 32, height: heads, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        e.endEncoding()
    }

    /// hidden += branch + bias.
    package func encodeBiasResidual(_ cb: MTLCommandBuffer, hidden: MTLBuffer, branch: MTLBuffer,
                                    bias: (MTLBuffer, Int), rows: Int, width: Int) throws {
        try dispatch1D(cb, biasResidual, "residual", count: rows * width) { e in
            e.setBuffer(hidden, offset: 0, index: 0)
            e.setBuffer(branch, offset: 0, index: 1)
            e.setBuffer(bias.0, offset: bias.1, index: 2)
            setUInts(e, [rows * width, width], from: 3)
        }
    }

    /// values += bias, in place.
    package func encodeAddBias(_ cb: MTLCommandBuffer, values: MTLBuffer, bias: (MTLBuffer, Int),
                               rows: Int, width: Int) throws {
        try dispatch1D(cb, addBias, "bias", count: rows * width) { e in
            e.setBuffer(values, offset: 0, index: 0)
            e.setBuffer(bias.0, offset: bias.1, index: 1)
            setUInts(e, [rows * width, width], from: 2)
        }
    }

    /// output = BF16(gelu_tanh(input + bias)), the blocks' MLP activation.
    package func encodeBiasGELUTanh(_ cb: MTLCommandBuffer, input: MTLBuffer,
                                    bias: (MTLBuffer, Int), output: MTLBuffer,
                                    rows: Int, width: Int) throws {
        try dispatch1D(cb, biasGELUTanh, "tanh GELU", count: rows * width) { e in
            e.setBuffer(input, offset: 0, index: 0)
            e.setBuffer(bias.0, offset: bias.1, index: 1)
            e.setBuffer(output, offset: 0, index: 2)
            setUInts(e, [rows * width, width], from: 3)
        }
    }

    /// output = BF16(gelu_erf(input + bias)), the merger's activation
    /// (`inkling_vision_bias_gelu`).
    package func encodeBiasGELUErf(_ cb: MTLCommandBuffer, input: MTLBuffer,
                                   bias: (MTLBuffer, Int), output: MTLBuffer,
                                   rows: Int, width: Int) throws {
        try dispatch1D(cb, biasGELUErf, "erf GELU", count: rows * width) { e in
            e.setBuffer(input, offset: 0, index: 0)
            e.setBuffer(bias.0, offset: bias.1, index: 1)
            e.setBuffer(output, offset: 0, index: 2)
            setUInts(e, [rows * width, width, 1], from: 3)
        }
    }

    /// LayerNorm per row with weight and bias, BF16 output
    /// (`inkling_vision_layernorm_bf16`).
    package func encodeLayerNorm(_ cb: MTLCommandBuffer, input: MTLBuffer,
                                 weight: (MTLBuffer, Int), bias: (MTLBuffer, Int),
                                 output: MTLBuffer, rows: Int, width: Int, eps: Float) throws {
        guard rows > 0 else { return }
        let e = try encoder(cb, "LayerNorm")
        e.setComputePipelineState(layerNormBF16)
        e.setBuffer(input, offset: 0, index: 0)
        e.setBuffer(weight.0, offset: weight.1, index: 1)
        e.setBuffer(bias.0, offset: bias.1, index: 2)
        e.setBuffer(output, offset: 0, index: 3)
        setUInts(e, [width], from: 4)
        var epsilon = eps
        e.setBytes(&epsilon, length: 4, index: 5)
        e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e.endEncoding()
    }

    /// output (m, n) float32 = input (m, k) BF16 · weight (n, k)ᵀ BF16
    /// (`inkling_vision_linear_bf16_f32`). Where k is no multiple of
    /// `linearTileK`, the last K tile reads up to 63 values past each input
    /// row and multiplies them by zero weights, so `input` must hold one
    /// zeroed tile past its last row.
    package func encodeLinear(_ cb: MTLCommandBuffer, input: MTLBuffer, weight: (MTLBuffer, Int),
                              output: MTLBuffer, m: Int, n: Int, k: Int) throws {
        guard m > 0, n > 0, k > 0 else {
            throw QwenVisionError.commandFailed("linear layer with an empty shape")
        }
        guard input.length >= (m * k + Self.linearTileK) * 2 else {
            throw QwenVisionError.commandFailed("linear input lacks its zeroed tail")
        }
        let e = try encoder(cb, "linear")
        e.setComputePipelineState(linear)
        e.setBuffer(input, offset: 0, index: 0)
        e.setBuffer(weight.0, offset: weight.1, index: 1)
        e.setBuffer(output, offset: 0, index: 2)
        setUInts(e, [m, n, k], from: 3)
        e.dispatchThreadgroups(
            MTLSize(width: (n + 31) / 32, height: (m + 63) / 64, depth: 1),
            threadsPerThreadgroup: MTLSize(width: linear.threadExecutionWidth * 4, height: 1, depth: 1))
        e.endEncoding()
    }

    private func encoder(_ cb: MTLCommandBuffer, _ stage: String) throws -> MTLComputeCommandEncoder {
        guard let e = cb.makeComputeCommandEncoder() else {
            throw QwenVisionError.commandFailed("no compute encoder for \(stage)")
        }
        return e
    }

    private func dispatch1D(_ cb: MTLCommandBuffer, _ pipeline: MTLComputePipelineState,
                            _ stage: String, count: Int,
                            _ bind: (MTLComputeCommandEncoder) -> Void) throws {
        guard count > 0 else { return }
        let e = try encoder(cb, stage)
        e.setComputePipelineState(pipeline)
        bind(e)
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        e.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        e.endEncoding()
    }

    private func setUInts(_ e: MTLComputeCommandEncoder, _ values: [Int], from index: Int) {
        for (offset, value) in values.enumerated() {
            precondition(value >= 0 && value <= Int(UInt32.max))
            var v = UInt32(value)
            e.setBytes(&v, length: 4, index: index + offset)
        }
    }
}
