import Foundation
import Metal

/// Byte offsets of one Inkling expert's sub-tensors inside its blob, from
/// `layout.json` (`gate_up`, `gate_up_scales`, `gate_up_global_scale`, ...).
/// Mirrors `InklingExpertOffsets` in `inkling.metal`.
struct InklingExpertOffsets: Equatable {
    var gateUpWeights: UInt32
    var gateUpScales: UInt32
    var gateUpGlobalScale: UInt32
    var downWeights: UInt32
    var downScales: UInt32
    var downGlobalScale: UInt32
}

private struct InklingExpertParams {
    var d: UInt32
    var f: UInt32
    var topK: UInt32
    var gateSoftcap: Float
    var upSoftcap: Float
}

private struct InklingGroupedParams {
    var d: UInt32
    var f: UInt32
    var k: UInt32
    var count: UInt32
    var gateSoftcap: Float
    var upSoftcap: Float
}

private struct InklingAttentionParams {
    var numQHeads: UInt32
    var numKVHeads: UInt32
    var headDim: UInt32
    var capacity: UInt32
    var p0: UInt32
    var window: UInt32
    var r: UInt32
    var scale: Float
}

private struct InklingGateStrides {
    var h: UInt32
    var m: UInt32
    var out: UInt32
}

/// Kernels for Inkling 2 (`inkling.metal`). Most work on `rows` consecutive
/// tokens (decode passes one); strides and offsets are in elements unless a
/// parameter name says bytes (`…Offset` parameters are bytes). Each call
/// opens and ends its own compute encoder. See the shader header for the
/// numerics.
final class InklingKernels {
    static let maxSlots = 8
    static let maxHeadDim = 256
    static let maxRouterExperts = 256
    static let maxDepthSources = 8
    static let maxDepthQueries = 4
    static let maxConvKernel = 8
    static let maxAttentionSplits = 8

    private let gateUpNVFP4, gateUpMXFP8, downNVFP4, downMXFP8: MTLComputePipelineState
    private let groupedGateUpNVFP4, groupedGateUpMXFP8: MTLComputePipelineState
    private let groupedDownNVFP4, groupedDownMXFP8, moeReduce: MTLComputePipelineState
    private let routerLogits, routerSelect: MTLComputePipelineState
    private let rmsNormToHalf, rmsNorm, embedNorm: MTLComputePipelineState
    private let l2Clip, kvStore: MTLComputePipelineState
    private let convStatic, convStaticF32, convDynamic: MTLComputePipelineState
    private let depthScores, depthApply, messageDown, messageApply: MTLComputePipelineState
    private let device: MTLDevice
    private var depthScratch: MTLBuffer?
    private var sharedIsConcurrent = false
    private var barrierHold = 0
    private let relativeBias, attention, attentionPartial, attentionCombine: MTLComputePipelineState
    private var attentionScratch: MTLBuffer?
    private let maskPadded, addF32, toHalf: MTLComputePipelineState

    /// Dispatches skipped because Metal returned no compute encoder. The
    /// runner compares it across a step and fails the step if it grew.
    private(set) var missingEncoders = 0

    /// One serial compute encoder shared by every dispatch encoded into its
    /// command buffer until `endSharedEncoder()`; a serial encoder runs the
    /// dispatches in order, as separate encoders would.
    private var shared: (commandBuffer: ObjectIdentifier, encoder: MTLComputeCommandEncoder)?

    /// A concurrent shared encoder places a memory barrier after every
    /// encode call, so dependent calls stay ordered, except inside
    /// `concurrently`, whose calls may overlap and are followed by one
    /// barrier.
    func beginSharedEncoder(_ commandBuffer: MTLCommandBuffer, concurrent: Bool = false) {
        precondition(shared == nil, "a shared encoder is already open")
        let encoder = concurrent
            ? commandBuffer.makeComputeCommandEncoder(dispatchType: .concurrent)
            : commandBuffer.makeComputeCommandEncoder()
        guard let encoder else {
            missingEncoders &+= 1
            return
        }
        shared = (ObjectIdentifier(commandBuffer), encoder)
        sharedIsConcurrent = concurrent
    }

    func endSharedEncoder() {
        precondition(barrierHold == 0, "endSharedEncoder inside concurrently")
        shared?.encoder.endEncoding()
        shared = nil
        sharedIsConcurrent = false
    }

    /// Encode calls in `body` write disjoint memory and read nothing another
    /// of them writes, so they may run at the same time on a concurrent
    /// shared encoder. Nesting is allowed; the outermost call ends with a
    /// barrier.
    func concurrently(_ body: () -> Void) {
        barrierHold += 1
        body()
        barrierHold -= 1
        if barrierHold == 0, sharedIsConcurrent, let encoder = shared?.encoder {
            encoder.memoryBarrier(scope: .buffers)
        }
    }

    /// For a dispatch encoded on the shared encoder outside these kernels
    /// (the INT4 GEMV): the same barrier rule as the kernels' own calls.
    func didEncode(on encoder: MTLComputeCommandEncoder) {
        guard shared?.encoder === encoder else { return }
        if sharedIsConcurrent, barrierHold == 0 { encoder.memoryBarrier(scope: .buffers) }
    }

    /// Between two dependent dispatches of one encode call.
    private func internalBarrier(_ encoder: MTLComputeCommandEncoder) {
        if sharedIsConcurrent, shared?.encoder === encoder { encoder.memoryBarrier(scope: .buffers) }
    }

    /// The open shared encoder of `commandBuffer`, if any.
    func sharedEncoder(for commandBuffer: MTLCommandBuffer) -> MTLComputeCommandEncoder? {
        guard let shared, shared.commandBuffer == ObjectIdentifier(commandBuffer) else { return nil }
        return shared.encoder
    }

    private func finish(_ encoder: MTLComputeCommandEncoder) {
        if shared?.encoder !== encoder {
            encoder.endEncoding()
        } else if sharedIsConcurrent, barrierHold == 0 {
            encoder.memoryBarrier(scope: .buffers)
        }
    }

    private func makeEncoder(_ commandBuffer: MTLCommandBuffer) -> MTLComputeCommandEncoder? {
        if let encoder = sharedEncoder(for: commandBuffer) { return encoder }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            missingEncoders &+= 1
            return nil
        }
        return encoder
    }

    init(context: MetalContext) throws {
        gateUpNVFP4 = try context.pipeline("inkling_expert_gate_up_nvfp4")
        gateUpMXFP8 = try context.pipeline("inkling_expert_gate_up_mxfp8")
        downNVFP4 = try context.pipeline("inkling_expert_down_nvfp4")
        downMXFP8 = try context.pipeline("inkling_expert_down_mxfp8")
        groupedGateUpNVFP4 = try context.pipeline("inkling_expert_gate_up_grouped_nvfp4_l16")
        groupedGateUpMXFP8 = try context.pipeline("inkling_expert_gate_up_grouped_mxfp8")
        groupedDownNVFP4 = try context.pipeline("inkling_expert_down_grouped_nvfp4_quad")
        groupedDownMXFP8 = try context.pipeline("inkling_expert_down_grouped_mxfp8")
        moeReduce = try context.pipeline("inkling_moe_reduce")
        routerLogits = try context.pipeline("inkling_router_logits")
        routerSelect = try context.pipeline("inkling_router_select")
        rmsNormToHalf = try context.pipeline("inkling_rms_norm_f32_to_half")
        rmsNorm = try context.pipeline("inkling_rms_norm_f32")
        embedNorm = try context.pipeline("inkling_rms_norm_half_to_f32")
        l2Clip = try context.pipeline("inkling_l2_clip_heads")
        kvStore = try context.pipeline("inkling_kv_store")
        convStatic = try context.pipeline("inkling_short_conv_static")
        convStaticF32 = try context.pipeline("inkling_short_conv_static_f32")
        convDynamic = try context.pipeline("inkling_short_conv_dynamic")
        depthScores = try context.pipeline("inkling_depth_scores")
        depthApply = try context.pipeline("inkling_depth_apply")
        device = context.device
        messageDown = try context.pipeline("inkling_message_gate_down")
        messageApply = try context.pipeline("inkling_message_gate_apply")
        relativeBias = try context.pipeline("inkling_relative_bias")
        attention = try context.pipeline("inkling_attention")
        attentionPartial = try context.pipeline("inkling_attention_partial")
        attentionCombine = try context.pipeline("inkling_attention_combine")
        maskPadded = try context.pipeline("inkling_mask_padded_logits")
        addF32 = try context.pipeline("inkling_add_f32")
        toHalf = try context.pipeline("inkling_f32_to_half")
    }

    // MARK: - Routed experts (one token)

    /// Gate/up projection plus softcapped SwiGLU for `slots.count` routed
    /// experts of one token: `acts[slot * F + f]` (FP16).
    func encodeExpertGateUp(commandBuffer: MTLCommandBuffer,
                            format: ExpertQuantFormat,
                            slots: [(buffer: MTLBuffer, offset: Int)],
                            offsets: InklingExpertOffsets,
                            x: MTLBuffer, acts: MTLBuffer,
                            d: Int, f: Int,
                            gateSoftcap: Float, upSoftcap: Float) {
        guard let encoder = makeEncoder(commandBuffer) else { return }
        encoder.setComputePipelineState(format.mode == .nvfp4 ? gateUpNVFP4 : gateUpMXFP8)
        bindSlots(encoder, slots: slots, format: format)
        var off = offsets
        var params = InklingExpertParams(d: UInt32(d), f: UInt32(f), topK: UInt32(slots.count),
                                         gateSoftcap: gateSoftcap, upSoftcap: upSoftcap)
        encoder.setBytes(&off, length: MemoryLayout<InklingExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: 0, index: 2)
        encoder.setBuffer(acts, offset: 0, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<InklingExpertParams>.stride, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: (slots.count * f + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        finish(encoder)
    }

    /// Down projection of every slot's activations, weighted by the routing
    /// weights (FP32) and summed: `out[d]` (FP32).
    func encodeExpertDown(commandBuffer: MTLCommandBuffer,
                          format: ExpertQuantFormat,
                          slots: [(buffer: MTLBuffer, offset: Int)],
                          offsets: InklingExpertOffsets,
                          acts: MTLBuffer, weights: MTLBuffer, out: MTLBuffer,
                          d: Int, f: Int) {
        guard let encoder = makeEncoder(commandBuffer) else { return }
        encoder.setComputePipelineState(format.mode == .nvfp4 ? downNVFP4 : downMXFP8)
        bindSlots(encoder, slots: slots, format: format)
        var off = offsets
        var params = InklingExpertParams(d: UInt32(d), f: UInt32(f), topK: UInt32(slots.count),
                                         gateSoftcap: 0, upSoftcap: 0)
        encoder.setBytes(&off, length: MemoryLayout<InklingExpertOffsets>.stride, index: 1)
        encoder.setBuffer(acts, offset: 0, index: 2)
        encoder.setBuffer(weights, offset: 0, index: 3)
        encoder.setBuffer(out, offset: 0, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<InklingExpertParams>.stride, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: d, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32 * Self.maxSlots,
                                                                    height: 1, depth: 1))
        finish(encoder)
    }

    // MARK: - Routed experts (chunk, grouped by expert)

    /// Gate/up for `count` assignments `(g, slot)` (UInt32 pairs at
    /// `assignments` + `assignmentsOffset` bytes), `g = t * k + j` being token
    /// t's j-th expert: `acts[g * F + f]`.
    func encodeExpertGroupedGateUp(commandBuffer: MTLCommandBuffer,
                                   format: ExpertQuantFormat,
                                   slots: [(buffer: MTLBuffer, offset: Int)],
                                   offsets: InklingExpertOffsets,
                                   x: MTLBuffer, acts: MTLBuffer,
                                   assignments: MTLBuffer, assignmentsOffset: Int, count: Int,
                                   d: Int, f: Int, k: Int,
                                   gateSoftcap: Float, upSoftcap: Float) {
        guard count > 0, let encoder = makeEncoder(commandBuffer) else { return }
        encoder.setComputePipelineState(format.mode == .nvfp4 ? groupedGateUpNVFP4 : groupedGateUpMXFP8)
        bindSlots(encoder, slots: slots, format: format)
        var off = offsets
        var params = InklingGroupedParams(d: UInt32(d), f: UInt32(f), k: UInt32(k), count: UInt32(count),
                                          gateSoftcap: gateSoftcap, upSoftcap: upSoftcap)
        encoder.setBytes(&off, length: MemoryLayout<InklingExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: 0, index: 2)
        encoder.setBuffer(acts, offset: 0, index: 3)
        encoder.setBuffer(assignments, offset: assignmentsOffset, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<InklingGroupedParams>.stride, index: 5)
        // Gate/up pairs per threadgroup of eight SIMD groups: NVFP4 gives each
        // weight row 16 lanes (one pair per SIMD group), MXFP8 a SIMD group.
        let pairsPerThreadgroup = 8
        encoder.dispatchThreadgroups(MTLSize(width: (count * f + pairsPerThreadgroup - 1) / pairsPerThreadgroup,
                                             height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        finish(encoder)
    }

    /// Down projection for the same assignments: `partial[g * D + d]` =
    /// `weights[g]` times the expert's row d over `acts[g]`.
    func encodeExpertGroupedDown(commandBuffer: MTLCommandBuffer,
                                 format: ExpertQuantFormat,
                                 slots: [(buffer: MTLBuffer, offset: Int)],
                                 offsets: InklingExpertOffsets,
                                 acts: MTLBuffer, weights: MTLBuffer, partial: MTLBuffer,
                                 assignments: MTLBuffer, assignmentsOffset: Int, count: Int,
                                 d: Int, f: Int, k: Int) {
        guard count > 0, let encoder = makeEncoder(commandBuffer) else { return }
        encoder.setComputePipelineState(format.mode == .nvfp4 ? groupedDownNVFP4 : groupedDownMXFP8)
        bindSlots(encoder, slots: slots, format: format)
        var off = offsets
        var params = InklingGroupedParams(d: UInt32(d), f: UInt32(f), k: UInt32(k), count: UInt32(count),
                                          gateSoftcap: 0, upSoftcap: 0)
        encoder.setBytes(&off, length: MemoryLayout<InklingExpertOffsets>.stride, index: 1)
        encoder.setBuffer(acts, offset: 0, index: 2)
        encoder.setBuffer(weights, offset: 0, index: 3)
        encoder.setBuffer(partial, offset: 0, index: 4)
        encoder.setBuffer(assignments, offset: assignmentsOffset, index: 5)
        encoder.setBytes(&params, length: MemoryLayout<InklingGroupedParams>.stride, index: 6)
        // NVFP4: four rows per SIMD group (eight lanes per row); MXFP8: one.
        let rowsPerThreadgroup = format.mode == .nvfp4 ? 32 : 8
        encoder.dispatchThreadgroups(MTLSize(width: (count * d + rowsPerThreadgroup - 1) / rowsPerThreadgroup,
                                             height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        finish(encoder)
    }

    /// `out[t, :] = sum_j partial[t * k + j, :]` for `rows` tokens.
    func encodeMoEReduce(commandBuffer: MTLCommandBuffer, partial: MTLBuffer, out: MTLBuffer,
                         d: Int, k: Int, rows: Int) {
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var dim = UInt32(d), kk = UInt32(k), r = UInt32(rows)
        encoder.setComputePipelineState(moeReduce)
        encoder.setBuffer(partial, offset: 0, index: 0)
        encoder.setBuffer(out, offset: 0, index: 1)
        encoder.setBytes(&dim, length: 4, index: 2)
        encoder.setBytes(&kk, length: 4, index: 3)
        encoder.setBytes(&r, length: 4, index: 4)
        dispatch1D(encoder, moeReduce, rows * d)
        finish(encoder)
    }

    /// Binds the slot pointer table (`InklingRoutedBlobs`) by value, so each
    /// dispatch keeps its own table even when many share a command buffer.
    private func bindSlots(_ encoder: MTLComputeCommandEncoder,
                           slots: [(buffer: MTLBuffer, offset: Int)],
                           format: ExpertQuantFormat) {
        precondition(format.mode != .affine, "affine experts use the MoE kernels")
        precondition(!slots.isEmpty && slots.count <= Self.maxSlots)
        var table = [UInt64](repeating: 0, count: Self.maxSlots)
        for index in 0..<Self.maxSlots {
            let slot = slots[min(index, slots.count - 1)]
            table[index] = slot.buffer.gpuAddress + UInt64(slot.offset)
        }
        for slot in slots { encoder.useResource(slot.buffer, usage: .read) }
        encoder.setBytes(&table, length: table.count * MemoryLayout<UInt64>.stride, index: 0)
    }

    // MARK: - Router

    /// Per token: `indices[t * K + k]` (UInt32) and `weights[t * K + k]`
    /// (FP32) of the top-`k` experts for `x` (FP16 `[rows, D]`) under the
    /// FP32 router `w` `[E, D]` and bias `[E]`.
    func encodeRouter(commandBuffer: MTLCommandBuffer,
                      w: MTLBuffer, wOffset: Int,
                      bias: MTLBuffer, biasOffset: Int,
                      x: MTLBuffer, logits: MTLBuffer,
                      indices: MTLBuffer, weights: MTLBuffer,
                      experts: Int, d: Int, topK: Int, routeScale: Float, rows: Int = 1) {
        precondition(experts <= Self.maxRouterExperts && topK <= Self.maxSlots && d % 4 == 0)
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var e = UInt32(experts), dim = UInt32(d), k = UInt32(topK), scale = routeScale, r = UInt32(rows)
        encoder.setComputePipelineState(routerLogits)
        encoder.setBuffer(w, offset: wOffset, index: 0)
        encoder.setBuffer(x, offset: 0, index: 1)
        encoder.setBuffer(logits, offset: 0, index: 2)
        encoder.setBytes(&e, length: 4, index: 3)
        encoder.setBytes(&dim, length: 4, index: 4)
        encoder.setBytes(&r, length: 4, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: (rows * experts + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        internalBarrier(encoder)
        encoder.setComputePipelineState(routerSelect)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBuffer(bias, offset: biasOffset, index: 1)
        encoder.setBuffer(indices, offset: 0, index: 2)
        encoder.setBuffer(weights, offset: 0, index: 3)
        encoder.setBytes(&e, length: 4, index: 4)
        encoder.setBytes(&k, length: 4, index: 5)
        encoder.setBytes(&scale, length: 4, index: 6)
        encoder.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        finish(encoder)
    }

    // MARK: - Norms and clipping

    /// `rows` rows of `d` FP32 values (row r at `x` + `xOffset` + r *
    /// `xStride` elements) to contiguous FP16 rows, RMS-normalized, times the
    /// BF16 `gamma` when given.
    func encodeRMSNormToHalf(commandBuffer: MTLCommandBuffer,
                             x: MTLBuffer, xOffset: Int = 0, xStride: Int? = nil,
                             gamma: (buffer: MTLBuffer, offset: Int)?,
                             out: MTLBuffer, d: Int, rows: Int = 1, eps: Float) {
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var dim = UInt32(d), epsilon = eps, hasGamma: UInt32 = gamma == nil ? 0 : 1
        var stride = UInt32(xStride ?? d)
        encoder.setComputePipelineState(rmsNormToHalf)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(gamma?.buffer ?? x, offset: gamma?.offset ?? 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&dim, length: 4, index: 3)
        encoder.setBytes(&epsilon, length: 4, index: 4)
        encoder.setBytes(&hasGamma, length: 4, index: 5)
        encoder.setBytes(&stride, length: 4, index: 6)
        encoder.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        finish(encoder)
    }

    /// Unweighted RMS norm, FP32 to contiguous FP32 rows at `out` + `outOffset`.
    func encodeRMSNorm(commandBuffer: MTLCommandBuffer, x: MTLBuffer, xOffset: Int = 0,
                       xStride: Int? = nil, out: MTLBuffer, outOffset: Int = 0,
                       d: Int, rows: Int = 1, eps: Float) {
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var dim = UInt32(d), epsilon = eps, stride = UInt32(xStride ?? d)
        encoder.setComputePipelineState(rmsNorm)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(out, offset: outOffset, index: 1)
        encoder.setBytes(&dim, length: 4, index: 2)
        encoder.setBytes(&epsilon, length: 4, index: 3)
        encoder.setBytes(&stride, length: 4, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        finish(encoder)
    }

    /// FP16 rows to FP32, RMS-normalized with a BF16 weight (`embed_norm`).
    func encodeRMSNormHalfToFloat(commandBuffer: MTLCommandBuffer, x: MTLBuffer,
                                  gamma: (buffer: MTLBuffer, offset: Int),
                                  out: MTLBuffer, d: Int, rows: Int = 1, eps: Float) {
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var dim = UInt32(d), epsilon = eps
        encoder.setComputePipelineState(embedNorm)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(gamma.buffer, offset: gamma.offset, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&dim, length: 4, index: 3)
        encoder.setBytes(&epsilon, length: 4, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        finish(encoder)
    }

    /// Per-head L2 clip of FP16 `x` `[rows, heads, dim]` into FP32 `out`, with
    /// an optional BF16 `[heads, dim]` scale and one temperature per row.
    func encodeL2Clip(commandBuffer: MTLCommandBuffer,
                      x: MTLBuffer, scale: (buffer: MTLBuffer, offset: Int)?,
                      out: MTLBuffer, heads: Int, dim: Int,
                      threshold: Float, taus: [Float]) {
        precondition(dim <= Self.maxHeadDim && !taus.isEmpty)
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var d = UInt32(dim), hasScale: UInt32 = scale == nil ? 0 : 1, thr = threshold
        var perRow = UInt32(heads), t = taus
        encoder.setComputePipelineState(l2Clip)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(scale?.buffer ?? x, offset: scale?.offset ?? 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&d, length: 4, index: 3)
        encoder.setBytes(&hasScale, length: 4, index: 4)
        encoder.setBytes(&thr, length: 4, index: 5)
        encoder.setBytes(&t, length: t.count * 4, index: 6)
        encoder.setBytes(&perRow, length: 4, index: 7)
        encoder.dispatchThreadgroups(MTLSize(width: heads * taus.count, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        finish(encoder)
    }

    /// Writes `rows` tokens' FP32 keys (L2-clipped) and values (normalized)
    /// to cache slots `(p0 + r) % capacity` of every KV head.
    func encodeKVStore(commandBuffer: MTLCommandBuffer,
                       k: MTLBuffer, v: MTLBuffer,
                       kCache: MTLBuffer, vCache: MTLBuffer,
                       kvHeads: Int, dim: Int, capacity: Int, p0: Int, rows: Int = 1,
                       threshold: Float, eps: Float) {
        precondition(dim <= Self.maxHeadDim && rows <= capacity)
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var d = UInt32(dim), cap = UInt32(capacity), start = UInt32(p0), thr = threshold, e = eps
        var heads = UInt32(kvHeads)
        encoder.setComputePipelineState(kvStore)
        encoder.setBuffer(k, offset: 0, index: 0)
        encoder.setBuffer(v, offset: 0, index: 1)
        encoder.setBuffer(kCache, offset: 0, index: 2)
        encoder.setBuffer(vCache, offset: 0, index: 3)
        encoder.setBytes(&d, length: 4, index: 4)
        encoder.setBytes(&cap, length: 4, index: 5)
        encoder.setBytes(&start, length: 4, index: 6)
        encoder.setBytes(&thr, length: 4, index: 7)
        encoder.setBytes(&e, length: 4, index: 8)
        encoder.setBytes(&heads, length: 4, index: 9)
        encoder.dispatchThreadgroups(MTLSize(width: kvHeads, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        finish(encoder)
    }

    // MARK: - Short convolutions

    /// Static depthwise conv over `rows` consecutive rows of FP16 (or FP32
    /// with `inputIsFloat`) input; `w` is BF16 `[C, K]`; `state` the FP32
    /// `[K - 1, C]` history, advanced in place.
    func encodeShortConvStatic(commandBuffer: MTLCommandBuffer,
                               x: MTLBuffer, inputIsFloat: Bool,
                               w: MTLBuffer, wOffset: Int,
                               state: MTLBuffer, stateOffset: Int = 0,
                               out: MTLBuffer, channels: Int, kernel: Int, rows: Int = 1) {
        precondition(kernel <= Self.maxConvKernel)
        guard let encoder = makeEncoder(commandBuffer) else { return }
        let pso = inputIsFloat ? convStaticF32 : convStatic
        var c = UInt32(channels), k = UInt32(kernel), r = UInt32(rows)
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(w, offset: wOffset, index: 1)
        encoder.setBuffer(state, offset: stateOffset, index: 2)
        encoder.setBuffer(out, offset: 0, index: 3)
        encoder.setBytes(&c, length: 4, index: 4)
        encoder.setBytes(&k, length: 4, index: 5)
        encoder.setBytes(&r, length: 4, index: 6)
        dispatch1D(encoder, pso, channels)
        finish(encoder)
    }

    /// Dynamic conv of global layers: lag weights `staticW[lag, c]` (BF16
    /// `[K, C]`) plus `dyn[t, h * K + lag]` (FP16, per KV head and row).
    func encodeShortConvDynamic(commandBuffer: MTLCommandBuffer,
                                x: MTLBuffer,
                                staticW: MTLBuffer, staticWOffset: Int,
                                dyn: MTLBuffer,
                                state: MTLBuffer, stateOffset: Int = 0,
                                out: MTLBuffer, channels: Int, kernel: Int, heads: Int,
                                rows: Int = 1) {
        precondition(channels % heads == 0 && kernel <= Self.maxConvKernel)
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var c = UInt32(channels), k = UInt32(kernel), h = UInt32(heads), r = UInt32(rows)
        encoder.setComputePipelineState(convDynamic)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(staticW, offset: staticWOffset, index: 1)
        encoder.setBuffer(dyn, offset: 0, index: 2)
        encoder.setBuffer(state, offset: stateOffset, index: 3)
        encoder.setBuffer(out, offset: 0, index: 4)
        encoder.setBytes(&c, length: 4, index: 5)
        encoder.setBytes(&k, length: 4, index: 6)
        encoder.setBytes(&h, length: 4, index: 7)
        encoder.setBytes(&r, length: 4, index: 8)
        dispatch1D(encoder, convDynamic, channels)
        finish(encoder)
    }

    // MARK: - Depth attention and message gates

    /// Per row r: `out[r]` (Q rows of D at `out` + `outOffset` + r *
    /// `outStride`) = softmax over the `count` sources (source i of row r at
    /// `sources` + `sourcesOffset` + i * `sourceStride` + r * D) of
    /// `src . queries[q]` times `D^-0.5`.
    func encodeDepthAttention(commandBuffer: MTLCommandBuffer,
                              sources: MTLBuffer, sourcesOffset: Int = 0, count: Int,
                              sourceStride: Int? = nil,
                              queries: MTLBuffer, queriesOffset: Int, queryCount: Int,
                              out: MTLBuffer, outOffset: Int = 0, outStride: Int? = nil,
                              d: Int, rows: Int = 1) {
        precondition(count >= 1 && count <= Self.maxDepthSources)
        precondition(queryCount >= 1 && queryCount <= Self.maxDepthQueries)
        // Scores [rows, 32] between the two dispatches; command buffers on
        // the queue are ordered by the buffer's hazard tracking.
        let scratchBytes = rows * 32 * MemoryLayout<Float>.stride
        if (depthScratch?.length ?? 0) < scratchBytes {
            depthScratch = device.makeBuffer(length: scratchBytes, options: .storageModePrivate)
        }
        guard let scratch = depthScratch else { missingEncoders &+= 1; return }
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var n = UInt32(count), q = UInt32(queryCount), dim = UInt32(d), rowCount = UInt32(rows)
        var sStride = UInt32(sourceStride ?? d), oStride = UInt32(outStride ?? queryCount * d)
        encoder.setComputePipelineState(depthScores)
        encoder.setBuffer(sources, offset: sourcesOffset, index: 0)
        encoder.setBuffer(queries, offset: queriesOffset, index: 1)
        encoder.setBuffer(scratch, offset: 0, index: 2)
        encoder.setBytes(&q, length: 4, index: 3)
        encoder.setBytes(&dim, length: 4, index: 4)
        encoder.setBytes(&sStride, length: 4, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: count * queryCount, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        internalBarrier(encoder)
        encoder.setComputePipelineState(depthApply)
        encoder.setBuffer(sources, offset: sourcesOffset, index: 0)
        encoder.setBuffer(scratch, offset: 0, index: 1)
        encoder.setBuffer(out, offset: outOffset, index: 2)
        encoder.setBytes(&n, length: 4, index: 3)
        encoder.setBytes(&q, length: 4, index: 4)
        encoder.setBytes(&dim, length: 4, index: 5)
        encoder.setBytes(&sStride, length: 4, index: 6)
        encoder.setBytes(&oStride, length: 4, index: 7)
        encoder.setBytes(&rowCount, length: 4, index: 8)
        encoder.dispatchThreads(MTLSize(width: d, height: rows, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        finish(encoder)
    }

    /// Per row: `out = (1 - tanh(Wf s)) * h + tanh(Wm s) * m` with
    /// `s = down([rms(h); rms(m)])`. Rows of h, m and out are strided (in
    /// elements); `states` is FP32 scratch of `rows * rank`.
    /// Which half of a message gate to encode: `.down` writes `states`,
    /// `.apply` reads them; a caller splitting the two orders them itself.
    enum MessageGateParts { case down, apply, both }

    func encodeMessageGate(commandBuffer: MTLCommandBuffer,
                           h: MTLBuffer, hOffset: Int = 0, hStride: Int? = nil,
                           m: MTLBuffer, mOffset: Int = 0, mStride: Int? = nil,
                           down: (buffer: MTLBuffer, offset: Int),
                           forget: (buffer: MTLBuffer, offset: Int),
                           message: (buffer: MTLBuffer, offset: Int),
                           states: MTLBuffer, statesOffset: Int = 0,
                           out: MTLBuffer, outOffset: Int = 0, outStride: Int? = nil,
                           d: Int, rank: Int, rows: Int = 1, eps: Float,
                           parts: MessageGateParts = .both) {
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var dim = UInt32(d), r = UInt32(rank), e = eps, rowCount = UInt32(rows)
        var strides = InklingGateStrides(h: UInt32(hStride ?? d), m: UInt32(mStride ?? d),
                                         out: UInt32(outStride ?? d))
        if parts != .apply {
            encoder.setComputePipelineState(messageDown)
            encoder.setBuffer(h, offset: hOffset, index: 0)
            encoder.setBuffer(m, offset: mOffset, index: 1)
            encoder.setBuffer(down.buffer, offset: down.offset, index: 2)
            encoder.setBuffer(states, offset: statesOffset, index: 3)
            encoder.setBytes(&dim, length: 4, index: 4)
            encoder.setBytes(&r, length: 4, index: 5)
            encoder.setBytes(&e, length: 4, index: 6)
            encoder.setBytes(&strides, length: MemoryLayout<InklingGateStrides>.stride, index: 7)
            encoder.dispatchThreadgroups(MTLSize(width: rank, height: rows, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        if parts == .both { internalBarrier(encoder) }
        if parts != .down {
            encoder.setComputePipelineState(messageApply)
            encoder.setBuffer(h, offset: hOffset, index: 0)
            encoder.setBuffer(m, offset: mOffset, index: 1)
            encoder.setBuffer(states, offset: statesOffset, index: 2)
            encoder.setBuffer(forget.buffer, offset: forget.offset, index: 3)
            encoder.setBuffer(message.buffer, offset: message.offset, index: 4)
            encoder.setBuffer(out, offset: outOffset, index: 5)
            encoder.setBytes(&dim, length: 4, index: 6)
            encoder.setBytes(&r, length: 4, index: 7)
            encoder.setBytes(&strides, length: MemoryLayout<InklingGateStrides>.stride, index: 8)
            encoder.setBytes(&rowCount, length: 4, index: 9)
            dispatch1D(encoder, messageApply, rows * d * 32)   // one simdgroup per element
        }
        finish(encoder)
    }

    // MARK: - Attention

    /// `bias[h, r]` (FP32) = `rel[h, :]` (FP32 `[H, dRel]`, H counting every
    /// row's heads) times the BF16 `[dRel, R]` projection.
    func encodeRelativeBias(commandBuffer: MTLCommandBuffer,
                            rel: MTLBuffer, proj: MTLBuffer, projOffset: Int,
                            bias: MTLBuffer, heads: Int, dRel: Int, buckets: Int) {
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var h = UInt32(heads), dr = UInt32(dRel), r = UInt32(buckets)
        encoder.setComputePipelineState(relativeBias)
        encoder.setBuffer(rel, offset: 0, index: 0)
        encoder.setBuffer(proj, offset: projOffset, index: 1)
        encoder.setBuffer(bias, offset: 0, index: 2)
        encoder.setBytes(&h, length: 4, index: 3)
        encoder.setBytes(&dr, length: 4, index: 4)
        encoder.setBytes(&r, length: 4, index: 5)
        dispatch1D(encoder, relativeBias, heads * buckets)
        finish(encoder)
    }

    /// Attention of FP32 queries `[rows, Hq, Dh]` at positions `p0 + r` over
    /// the FP16 cache (which must already hold every row's key), with
    /// distance bias, sink logits and the sigmoid output gate. `window == 0`
    /// for global layers. Writes FP16 `[rows, Hq * Dh]` for `o_proj`.
    func encodeAttention(commandBuffer: MTLCommandBuffer,
                         q: MTLBuffer, kCache: MTLBuffer, vCache: MTLBuffer,
                         bias: MTLBuffer, sinks: MTLBuffer, gate: MTLBuffer,
                         out: MTLBuffer,
                         qHeads: Int, kvHeads: Int, headDim: Int,
                         capacity: Int, p0: Int, rows: Int = 1, window: Int,
                         buckets: Int, scale: Float) {
        precondition(headDim % 32 == 0 && headDim <= Self.maxHeadDim && qHeads % kvHeads == 0)
        // Every row's visible keys must still be in the cache.
        let lastPosition = p0 + rows - 1
        let span = window > 0 ? min(lastPosition + 1, window + rows - 1) : lastPosition + 1
        precondition(span <= capacity, "cache capacity \(capacity) below the attended span \(span)")
        var params = InklingAttentionParams(
            numQHeads: UInt32(qHeads), numKVHeads: UInt32(kvHeads), headDim: UInt32(headDim),
            capacity: UInt32(capacity), p0: UInt32(p0), window: UInt32(window),
            r: UInt32(buckets), scale: scale)
        // A decode row over many keys splits them across threadgroups
        // (about 128 keys each, at most 8 splits per head).
        let keys = window > 0 ? min(p0 + 1, window) : p0 + 1
        let splits = rows == 1 ? min(Self.maxAttentionSplits, keys / 128) : 1
        if splits >= 2 {
            let scratchBytes = qHeads * splits * (headDim + 2) * MemoryLayout<Float>.stride
            if (attentionScratch?.length ?? 0) < scratchBytes {
                attentionScratch = device.makeBuffer(
                    length: qHeads * Self.maxAttentionSplits * (Self.maxHeadDim + 2) * MemoryLayout<Float>.stride,
                    options: .storageModePrivate)
            }
            guard let scratch = attentionScratch else { missingEncoders &+= 1; return }
            guard let encoder = makeEncoder(commandBuffer) else { return }
            var splitCount = UInt32(splits), dim = UInt32(headDim)
            encoder.setComputePipelineState(attentionPartial)
            encoder.setBuffer(q, offset: 0, index: 0)
            encoder.setBuffer(kCache, offset: 0, index: 1)
            encoder.setBuffer(vCache, offset: 0, index: 2)
            encoder.setBuffer(bias, offset: 0, index: 3)
            encoder.setBuffer(scratch, offset: 0, index: 4)
            encoder.setBytes(&params, length: MemoryLayout<InklingAttentionParams>.stride, index: 5)
            encoder.setBytes(&splitCount, length: 4, index: 6)
            let width = min(attentionPartial.maxTotalThreadsPerThreadgroup, 512)
            encoder.dispatchThreadgroups(MTLSize(width: qHeads, height: splits, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
            internalBarrier(encoder)
            encoder.setComputePipelineState(attentionCombine)
            encoder.setBuffer(scratch, offset: 0, index: 0)
            encoder.setBuffer(sinks, offset: 0, index: 1)
            encoder.setBuffer(gate, offset: 0, index: 2)
            encoder.setBuffer(out, offset: 0, index: 3)
            encoder.setBytes(&dim, length: 4, index: 4)
            encoder.setBytes(&splitCount, length: 4, index: 5)
            encoder.dispatchThreadgroups(MTLSize(width: qHeads, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: headDim, height: 1, depth: 1))
            finish(encoder)
            return
        }
        guard let encoder = makeEncoder(commandBuffer) else { return }
        encoder.setComputePipelineState(attention)
        encoder.setBuffer(q, offset: 0, index: 0)
        encoder.setBuffer(kCache, offset: 0, index: 1)
        encoder.setBuffer(vCache, offset: 0, index: 2)
        encoder.setBuffer(bias, offset: 0, index: 3)
        encoder.setBuffer(sinks, offset: 0, index: 4)
        encoder.setBuffer(gate, offset: 0, index: 5)
        encoder.setBuffer(out, offset: 0, index: 6)
        encoder.setBytes(&params, length: MemoryLayout<InklingAttentionParams>.stride, index: 7)
        // 16 simdgroups split the keys (kInklingAttentionMaxSimdgroups).
        let width = min(attention.maxTotalThreadsPerThreadgroup, 512)
        encoder.dispatchThreadgroups(MTLSize(width: qHeads, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        finish(encoder)
    }

    // MARK: - Helpers for the layer graph

    /// Sets FP16 logits `unpadded ..< vocab` (embedding padding rows) to -inf.
    func encodeMaskPaddedLogits(commandBuffer: MTLCommandBuffer, logits: MTLBuffer,
                                unpadded: Int, vocab: Int) {
        guard vocab > unpadded, let encoder = makeEncoder(commandBuffer) else { return }
        var u = UInt32(unpadded), v = UInt32(vocab)
        encoder.setComputePipelineState(maskPadded)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBytes(&u, length: 4, index: 1)
        encoder.setBytes(&v, length: 4, index: 2)
        dispatch1D(encoder, maskPadded, vocab - unpadded)
        finish(encoder)
    }

    /// `out = a + b` over `count` FP32 values; `out` may be `a`.
    func encodeAdd(commandBuffer: MTLCommandBuffer, a: MTLBuffer, b: MTLBuffer,
                   out: MTLBuffer, count: Int) {
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var n = UInt32(count)
        encoder.setComputePipelineState(addF32)
        encoder.setBuffer(a, offset: 0, index: 0)
        encoder.setBuffer(b, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&n, length: 4, index: 3)
        dispatch1D(encoder, addF32, count)
        finish(encoder)
    }

    /// FP32 to FP16 for GEMV inputs.
    func encodeToHalf(commandBuffer: MTLCommandBuffer, x: MTLBuffer, out: MTLBuffer, count: Int) {
        guard let encoder = makeEncoder(commandBuffer) else { return }
        var n = UInt32(count)
        encoder.setComputePipelineState(toHalf)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(out, offset: 0, index: 1)
        encoder.setBytes(&n, length: 4, index: 2)
        dispatch1D(encoder, toHalf, count)
        finish(encoder)
    }

    private func dispatch1D(_ encoder: MTLComputeCommandEncoder,
                            _ pipeline: MTLComputePipelineState, _ threads: Int) {
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }
}
