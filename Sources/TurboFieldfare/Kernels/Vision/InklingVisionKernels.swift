import Metal

/// Dispatchers for `inkling_vision.metal`. Every shape is a parameter; the
/// head dimension is fixed at 64.
package final class InklingVisionKernels {
    package static let headDimension = 64

    private let patchify: MTLComputePipelineState
    private let embedFinish: MTLComputePipelineState
    private let layerNormF32: MTLComputePipelineState
    private let layerNormBF16: MTLComputePipelineState
    private let qkvBiasRoPE: MTLComputePipelineState
    private let attention: MTLComputePipelineState
    private let scaledResidual: MTLComputePipelineState
    private let geluF32: MTLComputePipelineState
    private let biasGELU: MTLComputePipelineState
    private let toBF16: MTLComputePipelineState
    private let linear: MTLComputePipelineState

    package init(context: MetalContext) throws {
        // Safe math: the tower is compared against float32 references, and
        // exp, pow and the GELU polynomial must not change with fast-math.
        let library = try MetalContext.privateLibrary(
            device: context.device, module: "inkling_vision", mathMode: .safe)
        func make(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw MetalError.missingFunction(name)
            }
            return try context.device.makeComputePipelineState(function: function)
        }
        patchify = try make("inkling_vision_patchify")
        embedFinish = try make("inkling_vision_embed_finish")
        layerNormF32 = try make("inkling_vision_layernorm_f32")
        layerNormBF16 = try make("inkling_vision_layernorm_bf16")
        qkvBiasRoPE = try make("inkling_vision_qkv_bias_rope")
        attention = try make("inkling_vision_attention")
        scaledResidual = try make("inkling_vision_scaled_residual")
        geluF32 = try make("inkling_vision_gelu_f32")
        biasGELU = try make("inkling_vision_bias_gelu")
        toBF16 = try make("inkling_vision_to_bf16")
        // Only devices with Metal tensor ops compile this one.
        linear = try make("inkling_vision_linear_bf16_f32")
    }

    /// Pixels (C, H, W) float32 → patches (P, patch²·C) BF16 in block order.
    package func encodePatchify(_ cb: MTLCommandBuffer, pixels: MTLBuffer, patches: MTLBuffer,
                                height: Int, width: Int, patch: Int, merge: Int, channels: Int) {
        let count = (height / patch) * (width / patch) * patch * patch * channels
        dispatch1D(cb, patchify, count: count) { e in
            e.setBuffer(pixels, offset: 0, index: 0)
            e.setBuffer(patches, offset: 0, index: 1)
            setUInts(e, [height, width, patch, merge, channels], from: 2)
        }
    }

    /// `hidden` rows 1… hold the patch projection; adds the interpolated
    /// position table and writes class + class position to row 0.
    package func encodeEmbedFinish(_ cb: MTLCommandBuffer, hidden: MTLBuffer,
                                   table: (MTLBuffer, Int), cls: (MTLBuffer, Int),
                                   clsPosition: (MTLBuffer, Int),
                                   gridHeight: Int, gridWidth: Int, merge: Int,
                                   side: Int, width: Int) {
        let rows = gridHeight * gridWidth + 1
        dispatch1D(cb, embedFinish, count: rows * width) { e in
            e.setBuffer(hidden, offset: 0, index: 0)
            e.setBuffer(table.0, offset: table.1, index: 1)
            e.setBuffer(cls.0, offset: cls.1, index: 2)
            e.setBuffer(clsPosition.0, offset: clsPosition.1, index: 3)
            setUInts(e, [gridHeight, gridWidth, merge, side, width], from: 4)
        }
    }

    /// LayerNorm per row with weight and bias; float32 or BF16 output. In place
    /// is allowed for float32.
    package func encodeLayerNorm(_ cb: MTLCommandBuffer, input: MTLBuffer,
                                 weight: (MTLBuffer, Int), bias: (MTLBuffer, Int),
                                 output: MTLBuffer, outputIsBF16: Bool,
                                 rows: Int, width: Int, eps: Float) {
        guard let e = cb.makeComputeCommandEncoder() else { return }
        e.setComputePipelineState(outputIsBF16 ? layerNormBF16 : layerNormF32)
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

    /// Adds the Q, K, V biases in place and applies the 2-D RoPE to Q and K.
    package func encodeQKVBiasRoPE(_ cb: MTLCommandBuffer, q: MTLBuffer, k: MTLBuffer, v: MTLBuffer,
                                   qBias: (MTLBuffer, Int), kBias: (MTLBuffer, Int),
                                   vBias: (MTLBuffer, Int),
                                   rows: Int, heads: Int, gridWidth: Int, merge: Int,
                                   theta: Float) {
        dispatch1D(cb, qkvBiasRoPE, count: rows * heads * Self.headDimension / 2) { e in
            e.setBuffer(q, offset: 0, index: 0)
            e.setBuffer(k, offset: 0, index: 1)
            e.setBuffer(v, offset: 0, index: 2)
            e.setBuffer(qBias.0, offset: qBias.1, index: 3)
            e.setBuffer(kBias.0, offset: kBias.1, index: 4)
            e.setBuffer(vBias.0, offset: vBias.1, index: 5)
            setUInts(e, [rows, heads, gridWidth, merge], from: 6)
            var value = theta
            e.setBytes(&value, length: 4, index: 10)
        }
    }

    /// Bidirectional attention over float32 Q, K, V (rows, heads·64); BF16 output.
    package func encodeAttention(_ cb: MTLCommandBuffer, q: MTLBuffer, k: MTLBuffer, v: MTLBuffer,
                                 output: MTLBuffer, rows: Int, heads: Int) {
        guard let e = cb.makeComputeCommandEncoder() else { return }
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

    /// hidden += lambda · (branch + bias).
    package func encodeScaledResidual(_ cb: MTLCommandBuffer, hidden: MTLBuffer, branch: MTLBuffer,
                                      bias: (MTLBuffer, Int), lambda: (MTLBuffer, Int),
                                      rows: Int, width: Int) {
        dispatch1D(cb, scaledResidual, count: rows * width) { e in
            e.setBuffer(hidden, offset: 0, index: 0)
            e.setBuffer(branch, offset: 0, index: 1)
            e.setBuffer(bias.0, offset: bias.1, index: 2)
            e.setBuffer(lambda.0, offset: lambda.1, index: 3)
            setUInts(e, [rows * width, width], from: 4)
        }
    }

    /// output = BF16(gelu(input + bias)), exact (erf) GELU in float32.
    package func encodeBiasGELU(_ cb: MTLCommandBuffer, input: MTLBuffer,
                                bias: (MTLBuffer, Int)?, output: MTLBuffer,
                                rows: Int, width: Int) {
        dispatch1D(cb, biasGELU, count: rows * width) { e in
            e.setBuffer(input, offset: 0, index: 0)
            e.setBuffer(bias?.0 ?? input, offset: bias?.1 ?? 0, index: 1)
            e.setBuffer(output, offset: 0, index: 2)
            setUInts(e, [rows * width, width, bias == nil ? 0 : 1], from: 3)
        }
    }

    /// Float32 GELU, for the kernel test of the erf approximation.
    package func encodeGELU(_ cb: MTLCommandBuffer, input: MTLBuffer, output: MTLBuffer, count: Int) {
        dispatch1D(cb, geluF32, count: count) { e in
            e.setBuffer(input, offset: 0, index: 0)
            e.setBuffer(output, offset: 0, index: 1)
            setUInts(e, [count], from: 2)
        }
    }

    package func encodeToBF16(_ cb: MTLCommandBuffer, input: MTLBuffer, inputOffset: Int = 0,
                              output: MTLBuffer, count: Int) {
        dispatch1D(cb, toBF16, count: count) { e in
            e.setBuffer(input, offset: inputOffset, index: 0)
            e.setBuffer(output, offset: 0, index: 1)
            setUInts(e, [count], from: 2)
        }
    }

    /// output (m, n) float32 = input (m, k) BF16 · weight (n, k)ᵀ BF16.
    package func encodeLinear(_ cb: MTLCommandBuffer, input: MTLBuffer, weight: (MTLBuffer, Int),
                              output: MTLBuffer, outputOffset: Int = 0, m: Int, n: Int, k: Int) {
        precondition(m > 0 && n > 0 && k > 0)
        guard let e = cb.makeComputeCommandEncoder() else { return }
        e.setComputePipelineState(linear)
        e.setBuffer(input, offset: 0, index: 0)
        e.setBuffer(weight.0, offset: weight.1, index: 1)
        e.setBuffer(output, offset: outputOffset, index: 2)
        setUInts(e, [m, n, k], from: 3)
        e.dispatchThreadgroups(
            MTLSize(width: (n + 31) / 32, height: (m + 63) / 64, depth: 1),
            threadsPerThreadgroup: MTLSize(width: linear.threadExecutionWidth * 4, height: 1, depth: 1))
        e.endEncoding()
    }

    private func dispatch1D(_ cb: MTLCommandBuffer, _ pipeline: MTLComputePipelineState,
                            count: Int, _ bind: (MTLComputeCommandEncoder) -> Void) {
        guard count > 0, let e = cb.makeComputeCommandEncoder() else { return }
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
