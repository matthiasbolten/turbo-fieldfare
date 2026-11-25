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

/// Mirrors `InklingExpertParams` in `inkling.metal`.
private struct InklingExpertParams {
    var d: UInt32
    var f: UInt32
    var topK: UInt32
    var gateSoftcap: Float
    var upSoftcap: Float
}

/// Mirrors `InklingAttentionParams` in `inkling.metal`.
private struct InklingAttentionParams {
    var numQHeads: UInt32
    var numKVHeads: UInt32
    var headDim: UInt32
    var capacity: UInt32
    var position: UInt32
    var numKeys: UInt32
    var r: UInt32
    var scale: Float
}

/// Decode-path kernels for Inkling 2 (`inkling.metal`). Each `encode…` call
/// opens and ends its own compute encoder; buffers are bound at offset 0
/// unless an offset parameter says otherwise. See the shader header for the
/// numerics of every kernel.
final class InklingKernels {
    static let maxSlots = 8
    static let maxHeadDim = 256
    static let maxRouterExperts = 256
    static let maxDepthSources = 8
    static let maxDepthQueries = 4

    private let gateUpNVFP4: MTLComputePipelineState
    private let gateUpMXFP8: MTLComputePipelineState
    private let downNVFP4: MTLComputePipelineState
    private let downMXFP8: MTLComputePipelineState
    private let routerLogits: MTLComputePipelineState
    private let routerSelect: MTLComputePipelineState
    private let rmsNormToHalf: MTLComputePipelineState
    private let rmsNorm: MTLComputePipelineState
    private let l2Clip: MTLComputePipelineState
    private let kvStore: MTLComputePipelineState
    private let convStatic: MTLComputePipelineState
    private let convStaticF32: MTLComputePipelineState
    private let convDynamic: MTLComputePipelineState
    private let depthAttention: MTLComputePipelineState
    private let messageDown: MTLComputePipelineState
    private let messageApply: MTLComputePipelineState
    private let relativeBias: MTLComputePipelineState
    private let attentionDecode: MTLComputePipelineState
    private let maskPadded: MTLComputePipelineState
    private let addF32: MTLComputePipelineState
    private let toHalf: MTLComputePipelineState
    private let embedNorm: MTLComputePipelineState

    init(context: MetalContext) throws {
        gateUpNVFP4 = try context.pipeline("inkling_expert_gate_up_nvfp4")
        gateUpMXFP8 = try context.pipeline("inkling_expert_gate_up_mxfp8")
        downNVFP4 = try context.pipeline("inkling_expert_down_nvfp4")
        downMXFP8 = try context.pipeline("inkling_expert_down_mxfp8")
        routerLogits = try context.pipeline("inkling_router_logits")
        routerSelect = try context.pipeline("inkling_router_select")
        rmsNormToHalf = try context.pipeline("inkling_rms_norm_f32_to_half")
        rmsNorm = try context.pipeline("inkling_rms_norm_f32")
        l2Clip = try context.pipeline("inkling_l2_clip_heads")
        kvStore = try context.pipeline("inkling_kv_store")
        convStatic = try context.pipeline("inkling_short_conv_static")
        convStaticF32 = try context.pipeline("inkling_short_conv_static_f32")
        convDynamic = try context.pipeline("inkling_short_conv_dynamic")
        depthAttention = try context.pipeline("inkling_depth_attention")
        messageDown = try context.pipeline("inkling_message_gate_down")
        messageApply = try context.pipeline("inkling_message_gate_apply")
        relativeBias = try context.pipeline("inkling_relative_bias")
        attentionDecode = try context.pipeline("inkling_attention_decode")
        maskPadded = try context.pipeline("inkling_mask_padded_logits")
        addF32 = try context.pipeline("inkling_add_f32")
        toHalf = try context.pipeline("inkling_f32_to_half")
        embedNorm = try context.pipeline("inkling_rms_norm_half_to_f32")
    }

    // MARK: - Routed experts

    /// Gate/up projection plus softcapped SwiGLU for `slots.count` routed
    /// experts: `acts[slot * F + f]` (FP16). Expert `slot` lives at
    /// `slots[slot]` (buffer, byte offset of the blob).
    func encodeExpertGateUp(commandBuffer: MTLCommandBuffer,
                            format: ExpertQuantFormat,
                            slots: [(buffer: MTLBuffer, offset: Int)],
                            offsets: InklingExpertOffsets,
                            x: MTLBuffer, acts: MTLBuffer,
                            d: Int, f: Int,
                            gateSoftcap: Float, upSoftcap: Float) {
        let pso = try! pipeline(gateUpFor: format)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(pso)
        bindSlots(encoder, slots: slots)
        var off = offsets
        var params = InklingExpertParams(d: UInt32(d), f: UInt32(f), topK: UInt32(slots.count),
                                         gateSoftcap: gateSoftcap, upSoftcap: upSoftcap)
        encoder.setBytes(&off, length: MemoryLayout<InklingExpertOffsets>.stride, index: 1)
        encoder.setBuffer(x, offset: 0, index: 2)
        encoder.setBuffer(acts, offset: 0, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<InklingExpertParams>.stride, index: 4)
        let rows = slots.count * f
        encoder.dispatchThreadgroups(MTLSize(width: (rows + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Down projection of every slot's activations, weighted by the routing
    /// weights (FP32) and summed: `out[d]` (FP32).
    func encodeExpertDown(commandBuffer: MTLCommandBuffer,
                          format: ExpertQuantFormat,
                          slots: [(buffer: MTLBuffer, offset: Int)],
                          offsets: InklingExpertOffsets,
                          acts: MTLBuffer, weights: MTLBuffer, out: MTLBuffer,
                          d: Int, f: Int) {
        let pso = try! pipeline(downFor: format)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        encoder.setComputePipelineState(pso)
        bindSlots(encoder, slots: slots)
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
        encoder.endEncoding()
    }

    private func pipeline(gateUpFor format: ExpertQuantFormat) throws -> MTLComputePipelineState {
        switch format.mode {
        case .nvfp4: return gateUpNVFP4
        case .mxfp8: return gateUpMXFP8
        case .affine: throw ModelError.unsupportedFamily(family: "inkling2",
                                                         detail: "affine experts use the MoE kernels")
        }
    }

    private func pipeline(downFor format: ExpertQuantFormat) throws -> MTLComputePipelineState {
        switch format.mode {
        case .nvfp4: return downNVFP4
        case .mxfp8: return downMXFP8
        case .affine: throw ModelError.unsupportedFamily(family: "inkling2",
                                                         detail: "affine experts use the MoE kernels")
        }
    }

    /// Binds the slot pointer table (`InklingRoutedBlobs`) by value, so each
    /// dispatch keeps its own table even when many share a command buffer.
    private func bindSlots(_ encoder: MTLComputeCommandEncoder,
                           slots: [(buffer: MTLBuffer, offset: Int)]) {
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

    /// `indices[k]` (UInt32) and `weights[k]` (FP32) of the top-`k` experts
    /// for `x` (FP16) under the FP32 router `w` `[E, D]` and bias `[E]`.
    func encodeRouter(commandBuffer: MTLCommandBuffer,
                      w: MTLBuffer, wOffset: Int,
                      bias: MTLBuffer, biasOffset: Int,
                      x: MTLBuffer, logits: MTLBuffer,
                      indices: MTLBuffer, weights: MTLBuffer,
                      experts: Int, d: Int, topK: Int, routeScale: Float) {
        precondition(experts <= Self.maxRouterExperts && topK <= Self.maxSlots && d % 4 == 0)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var e = UInt32(experts), dim = UInt32(d), k = UInt32(topK), scale = routeScale
        encoder.setComputePipelineState(routerLogits)
        encoder.setBuffer(w, offset: wOffset, index: 0)
        encoder.setBuffer(x, offset: 0, index: 1)
        encoder.setBuffer(logits, offset: 0, index: 2)
        encoder.setBytes(&e, length: 4, index: 3)
        encoder.setBytes(&dim, length: 4, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: (experts + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.setComputePipelineState(routerSelect)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBuffer(bias, offset: biasOffset, index: 1)
        encoder.setBuffer(indices, offset: 0, index: 2)
        encoder.setBuffer(weights, offset: 0, index: 3)
        encoder.setBytes(&e, length: 4, index: 4)
        encoder.setBytes(&k, length: 4, index: 5)
        encoder.setBytes(&scale, length: 4, index: 6)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
    }

    // MARK: - Norms and clipping

    /// `rows` rows of `d` FP32 values to FP16, RMS-normalized, times the BF16
    /// `gamma` when given.
    func encodeRMSNormToHalf(commandBuffer: MTLCommandBuffer,
                             x: MTLBuffer, xOffset: Int = 0,
                             gamma: (buffer: MTLBuffer, offset: Int)?,
                             out: MTLBuffer, d: Int, rows: Int = 1, eps: Float) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var dim = UInt32(d), epsilon = eps, hasGamma: UInt32 = gamma == nil ? 0 : 1
        encoder.setComputePipelineState(rmsNormToHalf)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(gamma?.buffer ?? x, offset: gamma?.offset ?? 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&dim, length: 4, index: 3)
        encoder.setBytes(&epsilon, length: 4, index: 4)
        encoder.setBytes(&hasGamma, length: 4, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Unweighted RMS norm, FP32 to FP32 (block states, message bank).
    func encodeRMSNorm(commandBuffer: MTLCommandBuffer, x: MTLBuffer, xOffset: Int = 0,
                       out: MTLBuffer, outOffset: Int = 0,
                       d: Int, rows: Int = 1, eps: Float) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var dim = UInt32(d), epsilon = eps
        encoder.setComputePipelineState(rmsNorm)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(out, offset: outOffset, index: 1)
        encoder.setBytes(&dim, length: 4, index: 2)
        encoder.setBytes(&epsilon, length: 4, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Per-head L2 clip of FP16 `x` `[heads, dim]` into FP32 `out`, with an
    /// optional BF16 `[heads, dim]` scale and a temperature `tau`.
    func encodeL2Clip(commandBuffer: MTLCommandBuffer,
                      x: MTLBuffer, scale: (buffer: MTLBuffer, offset: Int)?,
                      out: MTLBuffer, heads: Int, dim: Int,
                      threshold: Float, tau: Float = 1) {
        precondition(dim <= Self.maxHeadDim)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var d = UInt32(dim), hasScale: UInt32 = scale == nil ? 0 : 1, thr = threshold, t = tau
        encoder.setComputePipelineState(l2Clip)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(scale?.buffer ?? x, offset: scale?.offset ?? 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&d, length: 4, index: 3)
        encoder.setBytes(&hasScale, length: 4, index: 4)
        encoder.setBytes(&thr, length: 4, index: 5)
        encoder.setBytes(&t, length: 4, index: 6)
        encoder.dispatchThreadgroups(MTLSize(width: heads, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// Writes one token's FP32 keys (L2-clipped) and values (RMS-normalized)
    /// to cache row `slot` of every KV head.
    func encodeKVStore(commandBuffer: MTLCommandBuffer,
                       k: MTLBuffer, v: MTLBuffer,
                       kCache: MTLBuffer, vCache: MTLBuffer,
                       kvHeads: Int, dim: Int, capacity: Int, slot: Int,
                       threshold: Float, eps: Float) {
        precondition(dim <= Self.maxHeadDim && slot < capacity)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var d = UInt32(dim), cap = UInt32(capacity), s = UInt32(slot), thr = threshold, e = eps
        encoder.setComputePipelineState(kvStore)
        encoder.setBuffer(k, offset: 0, index: 0)
        encoder.setBuffer(v, offset: 0, index: 1)
        encoder.setBuffer(kCache, offset: 0, index: 2)
        encoder.setBuffer(vCache, offset: 0, index: 3)
        encoder.setBytes(&d, length: 4, index: 4)
        encoder.setBytes(&cap, length: 4, index: 5)
        encoder.setBytes(&s, length: 4, index: 6)
        encoder.setBytes(&thr, length: 4, index: 7)
        encoder.setBytes(&e, length: 4, index: 8)
        encoder.dispatchThreadgroups(MTLSize(width: kvHeads, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
    }

    // MARK: - Short convolutions

    /// Static depthwise conv of one row. `x` is FP16 (projection output) or
    /// FP32 (`inputIsFloat`); `w` the BF16 `[C, K]` weights; `state` the FP32
    /// `[K - 1, C]` history, shifted in place.
    func encodeShortConvStatic(commandBuffer: MTLCommandBuffer,
                               x: MTLBuffer, inputIsFloat: Bool,
                               w: MTLBuffer, wOffset: Int,
                               state: MTLBuffer, stateOffset: Int = 0,
                               out: MTLBuffer, channels: Int, kernel: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        let pso = inputIsFloat ? convStaticF32 : convStatic
        var c = UInt32(channels), k = UInt32(kernel)
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(w, offset: wOffset, index: 1)
        encoder.setBuffer(state, offset: stateOffset, index: 2)
        encoder.setBuffer(out, offset: 0, index: 3)
        encoder.setBytes(&c, length: 4, index: 4)
        encoder.setBytes(&k, length: 4, index: 5)
        dispatch1D(encoder, pso, channels)
        encoder.endEncoding()
    }

    /// Dynamic conv of global layers: lag weights `staticW[lag, c]`
    /// (BF16 `[K, C]`) plus `dyn[h * K + lag]` (FP16, per KV head).
    func encodeShortConvDynamic(commandBuffer: MTLCommandBuffer,
                                x: MTLBuffer,
                                staticW: MTLBuffer, staticWOffset: Int,
                                dyn: MTLBuffer,
                                state: MTLBuffer, stateOffset: Int = 0,
                                out: MTLBuffer, channels: Int, kernel: Int, heads: Int) {
        precondition(channels % heads == 0)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var c = UInt32(channels), k = UInt32(kernel), h = UInt32(heads)
        encoder.setComputePipelineState(convDynamic)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(staticW, offset: staticWOffset, index: 1)
        encoder.setBuffer(dyn, offset: 0, index: 2)
        encoder.setBuffer(state, offset: stateOffset, index: 3)
        encoder.setBuffer(out, offset: 0, index: 4)
        encoder.setBytes(&c, length: 4, index: 5)
        encoder.setBytes(&k, length: 4, index: 6)
        encoder.setBytes(&h, length: 4, index: 7)
        dispatch1D(encoder, convDynamic, channels)
        encoder.endEncoding()
    }

    // MARK: - Depth attention and message gates

    /// `out[q, :]` (FP32 `[Q, D]`) = softmax over the `sources` (FP32
    /// `[N, D]`, contiguous) of `src . queries[q]` times `D^-0.5`.
    func encodeDepthAttention(commandBuffer: MTLCommandBuffer,
                              sources: MTLBuffer, sourcesOffset: Int = 0, count: Int,
                              queries: MTLBuffer, queriesOffset: Int, queryCount: Int,
                              out: MTLBuffer, outOffset: Int = 0, d: Int) {
        precondition(count >= 1 && count <= Self.maxDepthSources)
        precondition(queryCount >= 1 && queryCount <= Self.maxDepthQueries)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var n = UInt32(count), q = UInt32(queryCount), dim = UInt32(d)
        encoder.setComputePipelineState(depthAttention)
        encoder.setBuffer(sources, offset: sourcesOffset, index: 0)
        encoder.setBuffer(queries, offset: queriesOffset, index: 1)
        encoder.setBuffer(out, offset: outOffset, index: 2)
        encoder.setBytes(&n, length: 4, index: 3)
        encoder.setBytes(&q, length: 4, index: 4)
        encoder.setBytes(&dim, length: 4, index: 5)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// `out = (1 - tanh(Wf s)) * h + tanh(Wm s) * m` with
    /// `s = down([rms(h); rms(m)])`. `states` is FP32 scratch of `rank`.
    func encodeMessageGate(commandBuffer: MTLCommandBuffer,
                           h: MTLBuffer, hOffset: Int = 0, m: MTLBuffer, mOffset: Int = 0,
                           down: (buffer: MTLBuffer, offset: Int),
                           forget: (buffer: MTLBuffer, offset: Int),
                           message: (buffer: MTLBuffer, offset: Int),
                           states: MTLBuffer, out: MTLBuffer, outOffset: Int = 0,
                           d: Int, rank: Int, eps: Float) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var dim = UInt32(d), r = UInt32(rank), e = eps
        encoder.setComputePipelineState(messageDown)
        encoder.setBuffer(h, offset: hOffset, index: 0)
        encoder.setBuffer(m, offset: mOffset, index: 1)
        encoder.setBuffer(down.buffer, offset: down.offset, index: 2)
        encoder.setBuffer(states, offset: 0, index: 3)
        encoder.setBytes(&dim, length: 4, index: 4)
        encoder.setBytes(&r, length: 4, index: 5)
        encoder.setBytes(&e, length: 4, index: 6)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
        encoder.setComputePipelineState(messageApply)
        encoder.setBuffer(h, offset: hOffset, index: 0)
        encoder.setBuffer(m, offset: mOffset, index: 1)
        encoder.setBuffer(states, offset: 0, index: 2)
        encoder.setBuffer(forget.buffer, offset: forget.offset, index: 3)
        encoder.setBuffer(message.buffer, offset: message.offset, index: 4)
        encoder.setBuffer(out, offset: outOffset, index: 5)
        encoder.setBytes(&dim, length: 4, index: 6)
        encoder.setBytes(&r, length: 4, index: 7)
        dispatch1D(encoder, messageApply, d)
        encoder.endEncoding()
    }

    // MARK: - Attention

    /// `bias[h, r]` (FP32) = `rel[h, :]` (FP32 `[H, dRel]`) times the BF16
    /// `[dRel, R]` projection.
    func encodeRelativeBias(commandBuffer: MTLCommandBuffer,
                            rel: MTLBuffer, proj: MTLBuffer, projOffset: Int,
                            bias: MTLBuffer, heads: Int, dRel: Int, buckets: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var h = UInt32(heads), dr = UInt32(dRel), r = UInt32(buckets)
        encoder.setComputePipelineState(relativeBias)
        encoder.setBuffer(rel, offset: 0, index: 0)
        encoder.setBuffer(proj, offset: projOffset, index: 1)
        encoder.setBuffer(bias, offset: 0, index: 2)
        encoder.setBytes(&h, length: 4, index: 3)
        encoder.setBytes(&dr, length: 4, index: 4)
        encoder.setBytes(&r, length: 4, index: 5)
        dispatch1D(encoder, relativeBias, heads * buckets)
        encoder.endEncoding()
    }

    /// Single-token attention of FP32 queries `[Hq, Dh]` over the FP16 cache
    /// rows at distances `0 ..< numKeys`, with distance bias, sink logits and
    /// the sigmoid output gate. Writes FP16 `[Hq * Dh]` for `o_proj`.
    func encodeAttentionDecode(commandBuffer: MTLCommandBuffer,
                               q: MTLBuffer, kCache: MTLBuffer, vCache: MTLBuffer,
                               bias: MTLBuffer, sinks: MTLBuffer, gate: MTLBuffer,
                               out: MTLBuffer,
                               qHeads: Int, kvHeads: Int, headDim: Int,
                               capacity: Int, position: Int, numKeys: Int,
                               buckets: Int, scale: Float) {
        precondition(headDim % 32 == 0 && headDim <= Self.maxHeadDim)
        precondition(qHeads % kvHeads == 0 && numKeys >= 1 && numKeys <= capacity
                     && numKeys <= position + 1)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var params = InklingAttentionParams(
            numQHeads: UInt32(qHeads), numKVHeads: UInt32(kvHeads), headDim: UInt32(headDim),
            capacity: UInt32(capacity), position: UInt32(position), numKeys: UInt32(numKeys),
            r: UInt32(buckets), scale: scale)
        encoder.setComputePipelineState(attentionDecode)
        encoder.setBuffer(q, offset: 0, index: 0)
        encoder.setBuffer(kCache, offset: 0, index: 1)
        encoder.setBuffer(vCache, offset: 0, index: 2)
        encoder.setBuffer(bias, offset: 0, index: 3)
        encoder.setBuffer(sinks, offset: 0, index: 4)
        encoder.setBuffer(gate, offset: 0, index: 5)
        encoder.setBuffer(out, offset: 0, index: 6)
        encoder.setBytes(&params, length: MemoryLayout<InklingAttentionParams>.stride, index: 7)
        encoder.dispatchThreadgroups(MTLSize(width: qHeads, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    // MARK: - Helpers for the layer graph

    /// Sets FP16 logits `unpadded ..< vocab` (embedding padding rows) to -inf.
    func encodeMaskPaddedLogits(commandBuffer: MTLCommandBuffer, logits: MTLBuffer,
                                unpadded: Int, vocab: Int) {
        guard vocab > unpadded, let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var u = UInt32(unpadded), v = UInt32(vocab)
        encoder.setComputePipelineState(maskPadded)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBytes(&u, length: 4, index: 1)
        encoder.setBytes(&v, length: 4, index: 2)
        dispatch1D(encoder, maskPadded, vocab - unpadded)
        encoder.endEncoding()
    }

    /// `out = a + b` over `count` FP32 values; `out` may be `a`.
    func encodeAdd(commandBuffer: MTLCommandBuffer, a: MTLBuffer, b: MTLBuffer,
                   out: MTLBuffer, count: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var n = UInt32(count)
        encoder.setComputePipelineState(addF32)
        encoder.setBuffer(a, offset: 0, index: 0)
        encoder.setBuffer(b, offset: 0, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&n, length: 4, index: 3)
        dispatch1D(encoder, addF32, count)
        encoder.endEncoding()
    }

    /// FP16 row to FP32, RMS-normalized with a BF16 weight (`embed_norm`).
    func encodeRMSNormHalfToFloat(commandBuffer: MTLCommandBuffer, x: MTLBuffer,
                                  gamma: (buffer: MTLBuffer, offset: Int),
                                  out: MTLBuffer, d: Int, eps: Float) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var dim = UInt32(d), epsilon = eps
        encoder.setComputePipelineState(embedNorm)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(gamma.buffer, offset: gamma.offset, index: 1)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.setBytes(&dim, length: 4, index: 3)
        encoder.setBytes(&epsilon, length: 4, index: 4)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        encoder.endEncoding()
    }

    /// FP32 to FP16 for GEMV inputs.
    func encodeToHalf(commandBuffer: MTLCommandBuffer, x: MTLBuffer, out: MTLBuffer, count: Int) {
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { return }
        var n = UInt32(count)
        encoder.setComputePipelineState(toHalf)
        encoder.setBuffer(x, offset: 0, index: 0)
        encoder.setBuffer(out, offset: 0, index: 1)
        encoder.setBytes(&n, length: 4, index: 2)
        dispatch1D(encoder, toHalf, count)
        encoder.endEncoding()
    }

    private func dispatch1D(_ encoder: MTLComputeCommandEncoder,
                            _ pipeline: MTLComputePipelineState, _ threads: Int) {
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }
}
