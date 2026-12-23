import Foundation
import Metal

/// Kernels for the blocks Qwen4-35B-A3B adds to the Qwen 3.6 backbone
/// (`qwen4.metal`; numerics in its header). Every call encodes onto the
/// caller's compute encoder and works on `rows` consecutive tokens, so decode
/// and prefill share them. Offsets are bytes, sizes are elements. On a
/// concurrent encoder the caller places the barriers between dependent calls.
final class Qwen4Kernels {
    static let maxTopK = 8
    static let maxConvKernel = 8
    static let maxConvState = 32
    static let maxIndexerHeads = 8
    static let maxIndexerDim = 256
    static let selectThreads = 1024

    private let groupNormF32, groupNormHalf: MTLComputePipelineState
    private let hcExpand, hcActivate, hcMix, hcInject: MTLComputePipelineState
    private let router, routerTopK: MTLComputePipelineState
    private let pleDequant, pleGate, pleConv: MTLComputePipelineState
    private let indexerQuery, indexerBlockKeys, indexerScores, indexerSelect: MTLComputePipelineState
    private let gatherKV: MTLComputePipelineState

    init(context: MetalContext) throws {
        groupNormF32 = try context.pipeline("qwen4_group_rms_norm_f32")
        groupNormHalf = try context.pipeline("qwen4_group_rms_norm_half")
        hcExpand = try context.pipeline("qwen4_hc_expand")
        hcActivate = try context.pipeline("qwen4_hc_activate")
        hcMix = try context.pipeline("qwen4_hc_mix")
        hcInject = try context.pipeline("qwen4_hc_inject")
        router = try context.pipeline("qwen4_router_bf16")
        routerTopK = try context.pipeline("qwen4_router_topk")
        pleDequant = try context.pipeline("qwen4_ple_dequant")
        pleGate = try context.pipeline("qwen4_ple_gate")
        pleConv = try context.pipeline("qwen4_ple_conv")
        indexerQuery = try context.pipeline("qwen4_indexer_query")
        indexerBlockKeys = try context.pipeline("qwen4_indexer_block_keys")
        indexerScores = try context.pipeline("qwen4_indexer_scores")
        indexerSelect = try context.pipeline("qwen4_indexer_select")
        gatherKV = try context.pipeline("qwen4_gather_kv")
    }

    private static func u32(_ encoder: MTLComputeCommandEncoder, _ value: Int, _ index: Int) {
        var v = UInt32(value)
        encoder.setBytes(&v, length: 4, index: index)
    }

    private static func f32(_ encoder: MTLComputeCommandEncoder, _ value: Float, _ index: Int) {
        var v = value
        encoder.setBytes(&v, length: 4, index: index)
    }

    private static func linear(_ encoder: MTLComputeCommandEncoder, _ count: Int, width: Int = 256) {
        guard count > 0 else { return }
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(width, count), height: 1, depth: 1))
    }

    // MARK: - Norms

    /// Grouped RMSNorm to FP16: `groups` groups of `d` per row with a BF16
    /// weight of `groups * d` (stored `1 + w`). `x` is FP32 when `floatInput`,
    /// else FP16; rows start every `xStride` elements (default `groups * d`).
    func encodeGroupRMSNorm(encoder: MTLComputeCommandEncoder,
                            x: MTLBuffer, xOffset: Int = 0, floatInput: Bool, xStride: Int? = nil,
                            weight: MTLBuffer, weightOffset: Int,
                            out: MTLBuffer, outOffset: Int = 0,
                            d: Int, groups: Int = 1, rows: Int = 1, eps: Float) {
        guard rows > 0 else { return }
        encoder.setComputePipelineState(floatInput ? groupNormF32 : groupNormHalf)
        encoder.setBuffer(x, offset: xOffset, index: 0)
        encoder.setBuffer(weight, offset: weightOffset, index: 1)
        encoder.setBuffer(out, offset: outOffset, index: 2)
        Self.u32(encoder, d, 3)
        Self.u32(encoder, groups, 4)
        Self.f32(encoder, eps, 5)
        Self.u32(encoder, xStride ?? groups * d, 6)
        encoder.dispatchThreadgroups(MTLSize(width: groups, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    // MARK: - Hyper-connections

    /// `H[r, s, :] = e[r, :]` for each of `streams` streams (FP16 to FP32).
    func encodeHCExpand(encoder: MTLComputeCommandEncoder, embeddings: MTLBuffer, embeddingsOffset: Int = 0,
                        h: MTLBuffer, d: Int, streams: Int, rows: Int = 1) {
        encoder.setComputePipelineState(hcExpand)
        encoder.setBuffer(embeddings, offset: embeddingsOffset, index: 0)
        encoder.setBuffer(h, offset: 0, index: 1)
        Self.u32(encoder, d, 2)
        Self.u32(encoder, streams, 3)
        Self.u32(encoder, rows, 4)
        Self.linear(encoder, rows * streams * d)
    }

    /// `down` holds `[rows, rank + injectCount]` FP16 logits of the
    /// hyper-connection down projection: `a = silu(x / streams)` (FP16,
    /// `[rows, rank]`) and `inject = 2 sigmoid(x / streams)` (FP32,
    /// `[rows, injectCount]`). The final mixer passes `injectCount` 0.
    func encodeHCActivate(encoder: MTLComputeCommandEncoder, down: MTLBuffer,
                          a: MTLBuffer, inject: MTLBuffer?,
                          rank: Int, streams: Int, injectCount: Int, rows: Int = 1) {
        encoder.setComputePipelineState(hcActivate)
        encoder.setBuffer(down, offset: 0, index: 0)
        encoder.setBuffer(a, offset: 0, index: 1)
        encoder.setBuffer(inject ?? a, offset: 0, index: 2)
        Self.u32(encoder, rank, 3)
        Self.u32(encoder, streams, 4)
        Self.u32(encoder, injectCount, 5)
        Self.u32(encoder, rows, 6)
        Self.linear(encoder, rows * (rank + injectCount))
    }

    /// Block input `x[r] = mean_s sigmoid(up[r, s]) * hn[r, s]` (FP16).
    func encodeHCMix(encoder: MTLComputeCommandEncoder, up: MTLBuffer, hn: MTLBuffer,
                     out: MTLBuffer, outOffset: Int = 0, d: Int, streams: Int, rows: Int = 1) {
        encoder.setComputePipelineState(hcMix)
        encoder.setBuffer(up, offset: 0, index: 0)
        encoder.setBuffer(hn, offset: 0, index: 1)
        encoder.setBuffer(out, offset: outOffset, index: 2)
        Self.u32(encoder, d, 3)
        Self.u32(encoder, streams, 4)
        Self.u32(encoder, rows, 5)
        Self.linear(encoder, rows * d)
    }

    /// `H[r, s] += inject[r, s] * y[r]` with the block output `y` (FP16).
    func encodeHCInject(encoder: MTLComputeCommandEncoder, h: MTLBuffer, inject: MTLBuffer,
                        y: MTLBuffer, yOffset: Int = 0, d: Int, streams: Int, rows: Int = 1) {
        encoder.setComputePipelineState(hcInject)
        encoder.setBuffer(h, offset: 0, index: 0)
        encoder.setBuffer(inject, offset: 0, index: 1)
        encoder.setBuffer(y, offset: yOffset, index: 2)
        Self.u32(encoder, d, 3)
        Self.u32(encoder, streams, 4)
        Self.u32(encoder, rows, 5)
        Self.linear(encoder, rows * streams * d)
    }

    // MARK: - Router

    /// FP32 logits `[rows, experts]` from a BF16 router `[experts, d]`.
    func encodeRouterLogits(encoder: MTLComputeCommandEncoder,
                            weight: MTLBuffer, weightOffset: Int,
                            x: MTLBuffer, xOffset: Int = 0, logits: MTLBuffer,
                            experts: Int, d: Int, rows: Int = 1) {
        encoder.setComputePipelineState(router)
        encoder.setBuffer(weight, offset: weightOffset, index: 0)
        encoder.setBuffer(x, offset: xOffset, index: 1)
        encoder.setBuffer(logits, offset: 0, index: 2)
        Self.u32(encoder, experts, 3)
        Self.u32(encoder, d, 4)
        encoder.dispatchThreadgroups(MTLSize(width: (experts + 7) / 8, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Top-`k` experts per row (UInt32 indices) with FP16 weights that sum to
    /// one over the selected experts.
    func encodeRouterTopK(encoder: MTLComputeCommandEncoder, logits: MTLBuffer,
                          indices: MTLBuffer, weights: MTLBuffer,
                          experts: Int, k: Int, rows: Int = 1) {
        precondition(k >= 1 && k <= Self.maxTopK && k <= experts)
        encoder.setComputePipelineState(routerTopK)
        encoder.setBuffer(logits, offset: 0, index: 0)
        encoder.setBuffer(indices, offset: 0, index: 1)
        encoder.setBuffer(weights, offset: 0, index: 2)
        Self.u32(encoder, experts, 3)
        Self.u32(encoder, k, 4)
        Self.u32(encoder, rows, 5)
        Self.linear(encoder, rows, width: 64)
    }

    // MARK: - PLE

    /// Staged table rows (one record of `channels / 2` nibble bytes, then
    /// `channels / groupSize` BF16 scales and as many biases, per table and
    /// row) to FP16 `[rows, tables * channels]`.
    func encodePLEDequant(encoder: MTLComputeCommandEncoder, staged: MTLBuffer, stagedOffset: Int = 0,
                          out: MTLBuffer, channels: Int, groupSize: Int, tables: Int, rows: Int = 1) {
        precondition(channels % groupSize == 0 && channels % 2 == 0)
        encoder.setComputePipelineState(pleDequant)
        encoder.setBuffer(staged, offset: stagedOffset, index: 0)
        encoder.setBuffer(out, offset: 0, index: 1)
        Self.u32(encoder, channels, 2)
        Self.u32(encoder, groupSize, 3)
        Self.u32(encoder, tables, 4)
        Self.u32(encoder, rows, 5)
        Self.linear(encoder, rows * tables * channels)
    }

    /// Bytes of one staged table row.
    static func pleRecordBytes(channels: Int, groupSize: Int) -> Int {
        channels / 2 + 4 * (channels / groupSize)
    }

    /// `G[r, s] = sigmoid(g) * v[r]` (FP32 `[rows, streams * d]`) from the
    /// normed keys `kn` and normed residual `qn` (both FP16 `[rows, streams * d]`).
    func encodePLEGate(encoder: MTLComputeCommandEncoder, kn: MTLBuffer, qn: MTLBuffer,
                       v: MTLBuffer, g: MTLBuffer, d: Int, streams: Int, rows: Int = 1) {
        encoder.setComputePipelineState(pleGate)
        encoder.setBuffer(kn, offset: 0, index: 0)
        encoder.setBuffer(qn, offset: 0, index: 1)
        encoder.setBuffer(v, offset: 0, index: 2)
        encoder.setBuffer(g, offset: 0, index: 3)
        Self.u32(encoder, d, 4)
        Self.u32(encoder, streams, 5)
        encoder.dispatchThreadgroups(MTLSize(width: streams, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// `H += G + silu(conv(gn))` with the depthwise dilated conv over the
    /// rows in order; `state` (FP32 `[(kernel - 1) * dilation, channels]`,
    /// oldest first) carries the inputs across calls.
    func encodePLEConv(encoder: MTLComputeCommandEncoder, gn: MTLBuffer, g: MTLBuffer,
                       weight: MTLBuffer, weightOffset: Int, state: MTLBuffer, h: MTLBuffer,
                       channels: Int, kernel: Int, dilation: Int, rows: Int = 1) {
        precondition(kernel >= 1 && kernel <= Self.maxConvKernel)
        precondition((kernel - 1) * dilation <= Self.maxConvState)
        encoder.setComputePipelineState(pleConv)
        encoder.setBuffer(gn, offset: 0, index: 0)
        encoder.setBuffer(g, offset: 0, index: 1)
        encoder.setBuffer(weight, offset: weightOffset, index: 2)
        encoder.setBuffer(state, offset: 0, index: 3)
        encoder.setBuffer(h, offset: 0, index: 4)
        Self.u32(encoder, channels, 5)
        Self.u32(encoder, kernel, 6)
        Self.u32(encoder, dilation, 7)
        Self.u32(encoder, rows, 8)
        Self.linear(encoder, channels, width: 128)
    }

    // MARK: - QSA indexer

    /// Normed, rotated FP32 queries `[rows, heads, headDim]` from the FP16
    /// `index_qk_proj` output `[rows, heads + 1, headDim]`; the raw key of
    /// position `p0 + r` goes to `rawKeys[(p0 + r) * headDim]`.
    func encodeIndexerQuery(encoder: MTLComputeCommandEncoder, qk: MTLBuffer,
                            qNorm: MTLBuffer, qNormOffset: Int,
                            q: MTLBuffer, rawKeys: MTLBuffer,
                            heads: Int, headDim: Int, rotaryDim: Int, p0: Int,
                            rowPositions: MTLBuffer,
                            theta: Float, eps: Float, rows: Int = 1) {
        precondition(rowPositions.length >= 3 * rows * MemoryLayout<UInt32>.stride)
        precondition(heads <= Self.maxIndexerHeads && headDim <= Self.maxIndexerDim)
        precondition(rotaryDim % 2 == 0 && rotaryDim <= headDim)
        encoder.setComputePipelineState(indexerQuery)
        encoder.setBuffer(qk, offset: 0, index: 0)
        encoder.setBuffer(qNorm, offset: qNormOffset, index: 1)
        encoder.setBuffer(q, offset: 0, index: 2)
        encoder.setBuffer(rawKeys, offset: 0, index: 3)
        Self.u32(encoder, heads, 4)
        Self.u32(encoder, headDim, 5)
        Self.u32(encoder, rotaryDim, 6)
        Self.u32(encoder, p0, 7)
        Self.f32(encoder, theta, 8)
        Self.f32(encoder, eps, 9)
        encoder.setBuffer(rowPositions, offset: 0, index: 10)
        encoder.dispatchThreadgroups(MTLSize(width: heads + 1, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// Block keys `[block, headDim]` (FP16) for blocks `[firstBlock,
    /// firstBlock + count)`, each pooled from `ratio` raw keys and rotated at
    /// the (t, h, w) position of its first token (three `UInt32` per block
    /// in `blockPositions`, from block 0).
    func encodeIndexerBlockKeys(encoder: MTLComputeCommandEncoder, rawKeys: MTLBuffer,
                                kNorm: MTLBuffer, kNormOffset: Int, blockKeys: MTLBuffer,
                                headDim: Int, ratio: Int, firstBlock: Int, count: Int,
                                blockPositions: MTLBuffer,
                                rotaryDim: Int, theta: Float, eps: Float) {
        guard count > 0 else { return }
        precondition(blockPositions.length >= 3 * (firstBlock + count) * MemoryLayout<UInt32>.stride)
        precondition(headDim <= Self.maxIndexerDim)
        encoder.setComputePipelineState(indexerBlockKeys)
        encoder.setBuffer(rawKeys, offset: 0, index: 0)
        encoder.setBuffer(kNorm, offset: kNormOffset, index: 1)
        encoder.setBuffer(blockKeys, offset: 0, index: 2)
        Self.u32(encoder, headDim, 3)
        Self.u32(encoder, ratio, 4)
        Self.u32(encoder, firstBlock, 5)
        Self.u32(encoder, rotaryDim, 6)
        Self.f32(encoder, theta, 7)
        Self.f32(encoder, eps, 8)
        encoder.setBuffer(blockPositions, offset: 0, index: 9)
        encoder.dispatchThreadgroups(MTLSize(width: count, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }

    /// FP32 scores of the first `blocks` block keys for one query row of `q`.
    func encodeIndexerScores(encoder: MTLComputeCommandEncoder, q: MTLBuffer, qOffset: Int = 0,
                             blockKeys: MTLBuffer, scores: MTLBuffer,
                             heads: Int, headDim: Int, blocks: Int) {
        guard blocks > 0 else { return }
        encoder.setComputePipelineState(indexerScores)
        encoder.setBuffer(q, offset: qOffset, index: 0)
        encoder.setBuffer(blockKeys, offset: 0, index: 1)
        encoder.setBuffer(scores, offset: 0, index: 2)
        Self.u32(encoder, heads, 3)
        Self.u32(encoder, headDim, 4)
        Self.u32(encoder, blocks, 5)
        encoder.dispatchThreadgroups(MTLSize(width: (blocks + 7) / 8, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    /// Number of tokens `encodeIndexerSelect` writes for `visible` tokens.
    static func selectedTokenCount(visible: Int, ratio: Int, topK: Int) -> Int {
        let blocks = visible / ratio
        return min(blocks, topK) * ratio + (visible - blocks * ratio)
    }

    /// Ascending-block token list (UInt32) of the `topK` best complete blocks
    /// plus the incomplete tail; `selectedTokenCount` entries.
    func encodeIndexerSelect(encoder: MTLComputeCommandEncoder, scores: MTLBuffer,
                             tokens: MTLBuffer, tokensOffset: Int = 0,
                             visible: Int, ratio: Int, topK: Int) {
        guard visible > 0 else { return }
        encoder.setComputePipelineState(indexerSelect)
        encoder.setBuffer(scores, offset: 0, index: 0)
        encoder.setBuffer(tokens, offset: tokensOffset, index: 1)
        Self.u32(encoder, visible / ratio, 2)
        Self.u32(encoder, topK, 3)
        Self.u32(encoder, ratio, 4)
        Self.u32(encoder, visible, 5)
        // The kernel splits the blocks over however many threads it gets.
        let threads = min(Self.selectThreads, indexerSelect.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    /// Compact FP16 K/V rows of `width` values for the `count` tokens in
    /// `tokens`, ready for dense attention over `count` positions.
    func encodeGatherKV(encoder: MTLComputeCommandEncoder,
                        kCache: MTLBuffer, kCacheOffset: Int = 0,
                        vCache: MTLBuffer, vCacheOffset: Int = 0,
                        tokens: MTLBuffer, tokensOffset: Int = 0, kOut: MTLBuffer, vOut: MTLBuffer,
                        width: Int, count: Int) {
        encoder.setComputePipelineState(gatherKV)
        encoder.setBuffer(kCache, offset: kCacheOffset, index: 0)
        encoder.setBuffer(vCache, offset: vCacheOffset, index: 1)
        encoder.setBuffer(tokens, offset: tokensOffset, index: 2)
        encoder.setBuffer(kOut, offset: 0, index: 3)
        encoder.setBuffer(vOut, offset: 0, index: 4)
        Self.u32(encoder, width, 5)
        Self.u32(encoder, count, 6)
        Self.linear(encoder, count * width)
    }
}
