#include <metal_stdlib>
using namespace metal;

// ============================================================================
// qwen4.metal — kernels for the blocks Qwen4-35B-A3B adds to the Qwen 3.6
// backbone (docs/QWEN4_PLAN.md, section 2.3). Every kernel works on `rows`
// consecutive tokens; decode passes one, prefill a chunk.
//
// Numerics follow Transformers' modeling_qwen4_moe.py. The pack stores every
// RMSNorm weight as 1 + w, so the kernels multiply by the stored weight. The
// hyper-connection residual H (hc streams of D values) is FP32; GEMV inputs
// and outputs are FP16.
//
//   Grouped RMSNorm   per group of D: x * rsqrt(mean(x^2) + eps) * w
//   Hyper-connection  a = silu(down(Hn)[0..R) / S)        -> up GEMV input
//                     inj = 2 sigmoid(down(Hn)[R..R+S) / S)
//                     x = mean_s(sigmoid(up(a))_s * Hn_s)  -> block input
//                     H_s += inj_s * block(x)
//   Router            logits = W_bf16 x; softmax, top-k, renormalized
//                     (= softmax over the top-k logits)
//   PLE               E = dequant(16 n-gram rows); K = norm(key(E)),
//                     V = value(E), Q = norm(H)
//                     g_s = <K_s, Q_s> / sqrt(D), g = sign(g) sqrt(max(|g|, 1e-6))
//                     G_s = sigmoid(g_s) V
//                     H += G + silu(conv_dilated(norm(G)))
//   Indexer           q = rope(norm(q_h)); block key = rope(norm(mean of 4
//                     raw keys), block start); score_b = sum_h relu(q_h.k_b)
//                     / sqrt(hd); top blocks + incomplete tail
// ============================================================================

constant constexpr uint kQwen4MaxConvKernel = 8;
constant constexpr uint kQwen4MaxConvState = 32;
constant constexpr uint kQwen4MaxTopK = 8;
constant constexpr uint kQwen4MaxIndexerHeads = 8;
constant constexpr uint kQwen4MaxIndexerDim = 256;

static inline float qwen4_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static inline float qwen4_silu(float x) { return x * qwen4_sigmoid(x); }

// Sum over the threadgroup; every thread gets the total.
static inline float qwen4_tg_sum(float v, threadgroup float* scratch,
                                 uint sg, uint sgs, uint lane) {
    v = simd_sum(v);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < sgs; ++i) total += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// RoPE NeoX pairing on the first `rotary_dim` values (Qwen partial RoPE,
// frequency divisor rotary_dim), as `apply_neox_pair` in rope.metal.
static inline float2 qwen4_rope_pair(float x0, float x1, uint pair, uint rotary_dim,
                                     float position, float theta) {
    const float exponent = -float(2u * pair) / float(rotary_dim);
    const float angle = position * pow(theta, exponent);
    const float c = cos(angle), s = sin(angle);
    return float2(x0 * c - x1 * s, x0 * s + x1 * c);
}

// Which of a token's (t, h, w) positions frequency pair `pair` rotates by:
// interleaved MRoPE, as `prefill_rope_mrope_neox_subdim_block`. A text token
// has the same value in all three.
static inline uint qwen4_mrope_axis(uint pair) {
    const uint residue = pair % 3u;
    return residue == 1u ? 1u : (residue == 2u ? 2u : 0u);
}

// ---------------------------------------------------------------------------
// Grouped RMSNorm: out[r, g*D + i] = x * rsqrt(mean_group(x^2) + eps) * w[g*D + i].
// One threadgroup per (group, row). x rows start at r * x_stride (elements).
// ---------------------------------------------------------------------------
template <typename T>
static inline void qwen4_group_rms_norm_body(
    device const T* x, device const bfloat* w, device half* out,
    uint D, uint groups, float eps, uint x_stride, uint2 tg,
    uint tid, uint tgs, uint sg, uint sgs, uint lane, threadgroup float* scratch) {
    const uint g = tg.x, r = tg.y;
    device const T* xr = x + r * x_stride + g * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += tgs) { const float v = float(xr[i]); ss += v * v; }
    const float inv = rsqrt(qwen4_tg_sum(ss, scratch, sg, sgs, lane) / float(D) + eps);
    device half* o = out + (r * groups + g) * D;
    for (uint i = tid; i < D; i += tgs) o[i] = half(float(xr[i]) * inv * float(w[g * D + i]));
}

#define QWEN4_GROUP_NORM_KERNEL(NAME, T)                                        \
kernel void NAME(                                                               \
    device const T* x [[buffer(0)]],                                            \
    device const bfloat* w [[buffer(1)]],                                       \
    device half* out [[buffer(2)]],                                             \
    constant uint& D [[buffer(3)]],                                             \
    constant uint& groups [[buffer(4)]],                                        \
    constant float& eps [[buffer(5)]],                                          \
    constant uint& x_stride [[buffer(6)]],                                      \
    uint2 tg [[threadgroup_position_in_grid]],                                  \
    uint2 tid2 [[thread_position_in_threadgroup]],                              \
    uint2 tgs2 [[threads_per_threadgroup]],                                     \
    uint sg [[simdgroup_index_in_threadgroup]],                                 \
    uint sgs [[simdgroups_per_threadgroup]],                                    \
    uint lane [[thread_index_in_simdgroup]]) {                                  \
    threadgroup float scratch[32];                                              \
    qwen4_group_rms_norm_body<T>(x, w, out, D, groups, eps, x_stride, tg,       \
                                 tid2.x, tgs2.x, sg, sgs, lane, scratch);       \
}

QWEN4_GROUP_NORM_KERNEL(qwen4_group_rms_norm_f32, float)
QWEN4_GROUP_NORM_KERNEL(qwen4_group_rms_norm_half, half)

// ---------------------------------------------------------------------------
// Hyper-connections
// ---------------------------------------------------------------------------

// H[r, s*D + i] = e[r, i] for every stream s.
kernel void qwen4_hc_expand(
    device const half* e [[buffer(0)]],
    device float* H [[buffer(1)]],
    constant uint& D [[buffer(2)]],
    constant uint& S [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= rows * S * D) return;
    const uint i = gid % D, r = gid / (S * D);
    H[gid] = float(e[r * D + i]);
}

// down[r] holds R low-rank logits, then `inj_count` inject logits (S, or 0
// for the final mixer): a = silu(x / S), inj = 2 sigmoid(x / S).
kernel void qwen4_hc_activate(
    device const half* down [[buffer(0)]],
    device half* a [[buffer(1)]],
    device float* inj [[buffer(2)]],
    constant uint& R [[buffer(3)]],
    constant uint& S [[buffer(4)]],
    constant uint& inj_count [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    const uint width = R + inj_count;
    if (gid >= rows * width) return;
    const uint r = gid / width, j = gid % width;
    const float v = float(down[gid]) / float(S);
    if (j < R) {
        a[r * R + j] = half(qwen4_silu(v));
    } else {
        inj[r * inj_count + (j - R)] = 2.0f * qwen4_sigmoid(v);
    }
}

// x[r, i] = mean_s sigmoid(up[r, s*D + i]) * Hn[r, s*D + i].
kernel void qwen4_hc_mix(
    device const half* up [[buffer(0)]],
    device const half* Hn [[buffer(1)]],
    device half* x [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant uint& S [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= rows * D) return;
    const uint r = gid / D, i = gid % D;
    float acc = 0.0f;
    for (uint s = 0; s < S; ++s) {
        const uint at = r * S * D + s * D + i;
        acc += qwen4_sigmoid(float(up[at])) * float(Hn[at]);
    }
    x[gid] = half(acc / float(S));
}

// H[r, s*D + i] += inj[r, s] * y[r, i].
kernel void qwen4_hc_inject(
    device float* H [[buffer(0)]],
    device const float* inj [[buffer(1)]],
    device const half* y [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant uint& S [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= rows * S * D) return;
    const uint r = gid / (S * D), s = (gid / D) % S, i = gid % D;
    H[gid] += inj[r * S + s] * float(y[r * D + i]);
}

// ---------------------------------------------------------------------------
// Router: logits[r, e] = W[e] . x[r] with BF16 W [E, D]. One SIMD group per
// (expert, row); 8 experts per threadgroup.
// ---------------------------------------------------------------------------
kernel void qwen4_router_bf16(
    device const bfloat* W [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant uint& E [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint e = tg.x * 8u + sg, r = tg.y;
    if (e >= E) return;
    device const bfloat* we = W + e * D;
    device const half* xr = x + r * D;
    float acc = 0.0f;
    for (uint i = lane; i < D; i += 32u) acc = fma(float(we[i]), float(xr[i]), acc);
    acc = simd_sum(acc);
    if (lane == 0) logits[r * E + e] = acc;
}

// Top-k (k <= 8) of each row's logits, weights softmax-normalized over the
// selected ones (softmax, top-k, renormalize). Lower index wins ties. One
// thread per row; indices and weights as router_topk_select_k8 writes them.
kernel void qwen4_router_topk(
    device const float* logits [[buffer(0)]],
    device uint* indices [[buffer(1)]],
    device half* weights [[buffer(2)]],
    constant uint& E [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint r [[thread_position_in_grid]]) {
    if (r >= rows) return;
    device const float* l = logits + r * E;
    uint idx[kQwen4MaxTopK];
    float val[kQwen4MaxTopK];
    for (uint i = 0; i < K; ++i) { idx[i] = 0u; val[i] = -INFINITY; }
    for (uint e = 0; e < E; ++e) {
        const float v = l[e];
        if (!(v > val[K - 1])) continue;
        uint pos = K - 1;
        while (pos > 0 && v > val[pos - 1]) { val[pos] = val[pos - 1]; idx[pos] = idx[pos - 1]; --pos; }
        val[pos] = v;
        idx[pos] = e;
    }
    float sum = 0.0f, ex[kQwen4MaxTopK];
    for (uint i = 0; i < K; ++i) { ex[i] = exp(val[i] - val[0]); sum += ex[i]; }
    for (uint i = 0; i < K; ++i) {
        indices[r * K + i] = idx[i];
        weights[r * K + i] = half(ex[i] / sum);
    }
}

// ---------------------------------------------------------------------------
// PLE
// ---------------------------------------------------------------------------

// Staged n-gram rows -> E[r, t*C + c]. Each staged record is one table row:
// C/2 bytes of 4-bit values (low nibble first), then C/G BF16 scales, then
// C/G BF16 biases (ple.bin's three regions, read back to back). Value =
// scale * q + bias (MLX affine).
kernel void qwen4_ple_dequant(
    device const uchar* staged [[buffer(0)]],
    device half* E [[buffer(1)]],
    constant uint& C [[buffer(2)]],
    constant uint& G [[buffer(3)]],
    constant uint& tables [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= rows * tables * C) return;
    const uint c = gid % C, rec = gid / C;
    const uint groups = C / G;
    const uint record = C / 2 + 4 * groups;
    device const uchar* p = staged + rec * record;
    const uchar byte = p[c / 2];
    const uint q = (c & 1u) ? (byte >> 4) : (byte & 0x0Fu);
    device const bfloat* sb = (device const bfloat*)(p + C / 2);
    const float scale = float(sb[c / G]);
    const float bias = float(sb[groups + c / G]);
    E[gid] = half(scale * float(q) + bias);
}

// G[r, s*D + i] = sigmoid(g_s) * V[r, i], g_s from <Kn_s, Qn_s> / sqrt(D)
// with a signed square root. One threadgroup per (stream, row).
kernel void qwen4_ple_gate(
    device const half* Kn [[buffer(0)]],
    device const half* Qn [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device float* G [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& S [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgs2 [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint tid = tid2.x, tgs = tgs2.x;
    threadgroup float scratch[32];
    const uint s = tg.x, r = tg.y;
    const uint base = (r * S + s) * D;
    float dot = 0.0f;
    for (uint i = tid; i < D; i += tgs) dot = fma(float(Kn[base + i]), float(Qn[base + i]), dot);
    float g = qwen4_tg_sum(dot, scratch, sg, sgs, lane) / sqrt(float(D));
    g = sign(g) * sqrt(max(fabs(g), 1e-6f));
    const float gate = qwen4_sigmoid(g);
    for (uint i = tid; i < D; i += tgs) G[base + i] = gate * float(V[r * D + i]);
}

// H[r, c] += G[r, c] + silu(sum_j w[c, j] * x[t - (K-1-j) * dil, c]) with
// x = Gn (the normed gated values) and a state of the last (K-1)*dil inputs
// per channel, oldest first ([L, C], FP32, zero at the sequence start).
// One thread per channel walks the rows in order and leaves the state at
// the last row.
kernel void qwen4_ple_conv(
    device const half* Gn [[buffer(0)]],
    device const float* G [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device float* state [[buffer(3)]],
    device float* H [[buffer(4)]],
    constant uint& C [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& dil [[buffer(7)]],
    constant uint& rows [[buffer(8)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= C) return;
    const uint L = (K - 1) * dil;
    float hist[kQwen4MaxConvState];
    for (uint i = 0; i < L; ++i) hist[i] = state[i * C + c];
    float wc[kQwen4MaxConvKernel];
    for (uint j = 0; j < K; ++j) wc[j] = float(w[c * K + j]);
    for (uint r = 0; r < rows; ++r) {
        const float cur = float(Gn[r * C + c]);
        float acc = wc[K - 1] * cur;
        for (uint j = 0; j + 1 < K; ++j) acc = fma(wc[j], hist[L - (K - 1 - j) * dil], acc);
        H[r * C + c] += G[r * C + c] + qwen4_silu(acc);
        for (uint i = 0; i + 1 < L; ++i) hist[i] = hist[i + 1];
        if (L > 0) hist[L - 1] = cur;
    }
    for (uint i = 0; i < L; ++i) state[i * C + c] = hist[i];
}

// ---------------------------------------------------------------------------
// QSA indexer
// ---------------------------------------------------------------------------

// qk[r] = [Hq query heads | 1 raw key] of hd values (index_qk_proj output).
// Queries: RMSNorm with w_q, RoPE at position p0 + r on the first
// rotary_dim values -> q[r, h, :] (FP32). The raw key goes to
// raw_keys[(p0 + r) * hd]. One threadgroup per (head, row); head Hq copies
// the key.
kernel void qwen4_indexer_query(
    device const half* qk [[buffer(0)]],
    device const bfloat* w_q [[buffer(1)]],
    device float* q [[buffer(2)]],
    device half* raw_keys [[buffer(3)]],
    constant uint& Hq [[buffer(4)]],
    constant uint& hd [[buffer(5)]],
    constant uint& rotary_dim [[buffer(6)]],
    constant uint& p0 [[buffer(7)]],
    constant float& theta [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    device const uint* row_positions [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgs2 [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint tid = tid2.x, tgs = tgs2.x;
    threadgroup float scratch[32];
    threadgroup float normed[kQwen4MaxIndexerDim];
    const uint h = tg.x, r = tg.y;
    device const half* src = qk + (r * (Hq + 1) + h) * hd;
    if (h == Hq) {
        for (uint i = tid; i < hd; i += tgs) raw_keys[(p0 + r) * hd + i] = src[i];
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += tgs) { const float v = float(src[i]); ss += v * v; }
    const float inv = rsqrt(qwen4_tg_sum(ss, scratch, sg, sgs, lane) / float(hd) + eps);
    for (uint i = tid; i < hd; i += tgs) normed[i] = float(src[i]) * inv * float(w_q[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* out = q + (r * Hq + h) * hd;
    const uint half_rot = rotary_dim / 2u;
    for (uint i = tid; i < hd; i += tgs) {
        if (i < half_rot) {
            const float2 v = qwen4_rope_pair(normed[i], normed[i + half_rot], i, rotary_dim,
                                             float(row_positions[3u * r + qwen4_mrope_axis(i)]), theta);
            out[i] = v.x;
            out[i + half_rot] = v.y;
        } else if (i >= rotary_dim) {
            out[i] = normed[i];
        }
    }
}

// Block keys for blocks [b0, b0 + count): mean of the block's `ratio` raw
// keys (FP32 mean, rounded to FP16 like the reference's cast back), RMSNorm
// with w_k, RoPE at the (t, h, w) position of the block's first token
// (`block_positions`, three per block from block 0). One threadgroup per
// block.
kernel void qwen4_indexer_block_keys(
    device const half* raw_keys [[buffer(0)]],
    device const bfloat* w_k [[buffer(1)]],
    device half* block_keys [[buffer(2)]],
    constant uint& hd [[buffer(3)]],
    constant uint& ratio [[buffer(4)]],
    constant uint& b0 [[buffer(5)]],
    constant uint& rotary_dim [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    device const uint* block_positions [[buffer(9)]],
    uint tgi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    threadgroup float normed[kQwen4MaxIndexerDim];
    const uint b = b0 + tgi;
    const uint start = b * ratio;
    float ss = 0.0f;
    for (uint i = tid; i < hd; i += tgs) {
        float m = 0.0f;
        for (uint t = 0; t < ratio; ++t) m += float(raw_keys[(start + t) * hd + i]);
        m = float(half(m / float(ratio)));
        normed[i] = m;
        ss += m * m;
    }
    const float inv = rsqrt(qwen4_tg_sum(ss, scratch, sg, sgs, lane) / float(hd) + eps);
    for (uint i = tid; i < hd; i += tgs) normed[i] = normed[i] * inv * float(w_k[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half* out = block_keys + b * hd;
    const uint half_rot = rotary_dim / 2u;
    for (uint i = tid; i < hd; i += tgs) {
        if (i < half_rot) {
            const float2 v = qwen4_rope_pair(normed[i], normed[i + half_rot], i, rotary_dim,
                                             float(block_positions[3u * b + qwen4_mrope_axis(i)]), theta);
            out[i] = half(v.x);
            out[i + half_rot] = half(v.y);
        } else if (i >= rotary_dim) {
            out[i] = half(normed[i]);
        }
    }
}

// scores[b] = sum_h relu(q_h . k_b) / sqrt(hd) for one query row. One SIMD
// group per block, 8 blocks per threadgroup.
kernel void qwen4_indexer_scores(
    device const float* q [[buffer(0)]],
    device const half* block_keys [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& Hq [[buffer(3)]],
    constant uint& hd [[buffer(4)]],
    constant uint& blocks [[buffer(5)]],
    uint tgi [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint b = tgi * 8u + sg;
    if (b >= blocks) return;
    device const half* k = block_keys + b * hd;
    float total = 0.0f;
    for (uint h = 0; h < Hq; ++h) {
        float dot = 0.0f;
        for (uint i = lane; i < hd; i += 32u) dot = fma(q[h * hd + i], float(k[i]), dot);
        total += max(simd_sum(dot), 0.0f);
    }
    if (lane == 0) scores[b] = total / sqrt(float(hd));
}

// Token list for one query: the `topk` best of `blocks` complete blocks
// (all of them if there are no more), each expanded to its `ratio` tokens in
// ascending block order, then the incomplete tail [blocks*ratio, visible).
// The selection threshold is found by bisection on the scores' order-
// preserving bit patterns; among equal scores the lower block wins. One
// threadgroup of 1024 threads. tokens holds min(blocks, topk)*ratio + tail
// entries.
static inline uint qwen4_order_key(float v) {
    const uint u = as_type<uint>(v == 0.0f ? 0.0f : v);  // -0 ties with +0
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void qwen4_indexer_select(
    device const float* scores [[buffer(0)]],
    device uint* tokens [[buffer(1)]],
    constant uint& blocks [[buffer(2)]],
    constant uint& topk [[buffer(3)]],
    constant uint& ratio [[buffer(4)]],
    constant uint& visible [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    threadgroup uint sel_scan[1024];
    const bool all = blocks <= topk;
    // Largest key t with count(key >= t) >= topk.
    uint lo = 0u, hi = 0xFFFFFFFFu;
    if (!all) {
        while (lo < hi) {
            const uint mid = lo + ((hi - lo) >> 1) + 1u;  // in (lo, hi], no overflow
            float count = 0.0f;
            for (uint b = tid; b < blocks; b += tgs) count += qwen4_order_key(scores[b]) >= mid ? 1.0f : 0.0f;
            if (qwen4_tg_sum(count, scratch, sg, sgs, lane) >= float(topk)) lo = mid; else hi = mid - 1u;
        }
    }
    const uint threshold = lo;
    // Blocks strictly above the threshold are taken; ties fill the rest in
    // block order.
    float above = 0.0f;
    if (!all) for (uint b = tid; b < blocks; b += tgs) above += qwen4_order_key(scores[b]) > threshold ? 1.0f : 0.0f;
    const uint ties_allowed = all ? 0u : topk - uint(qwen4_tg_sum(above, scratch, sg, sgs, lane));

    // Each thread owns a contiguous range of blocks; scan counts in order.
    const uint per = (blocks + tgs - 1u) / tgs;
    const uint first = min(blocks, tid * per), last = min(blocks, first + per);
    uint mine = 0u, my_ties = 0u;
    for (uint b = first; b < last; ++b) {
        const uint key = qwen4_order_key(scores[b]);
        if (all || key > threshold) ++mine;
        else if (key == threshold) ++my_ties;
    }
    // Exclusive prefix sum of ties to apply the ties_allowed budget in order.
    sel_scan[tid] = my_ties;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ties_before = 0u, taken_before = 0u;
    for (uint i = 0; i < tid; ++i) ties_before += sel_scan[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint my_tie_take = ties_before >= ties_allowed ? 0u : min(my_ties, ties_allowed - ties_before);
    sel_scan[tid] = mine + my_tie_take;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < tid; ++i) taken_before += sel_scan[i];
    uint out = taken_before * ratio;
    uint ties_seen = ties_before;
    for (uint b = first; b < last; ++b) {
        const uint key = qwen4_order_key(scores[b]);
        bool take = all || key > threshold;
        if (!take && key == threshold) { take = ties_seen < ties_allowed; ++ties_seen; }
        if (!take) continue;
        for (uint t = 0; t < ratio; ++t) tokens[out++] = b * ratio + t;
    }
    // The tail goes after every block's tokens.
    const uint selected = all ? blocks : topk;
    const uint tail_start = blocks * ratio;
    for (uint t = tail_start + tid; t < visible; t += tgs) tokens[selected * ratio + (t - tail_start)] = t;
}

// Compact K/V of the selected tokens: out[j] = cache[tokens[j]] for one
// layer's [positions, kvHeads * hd] FP16 cache. One thread per value.
kernel void qwen4_gather_kv(
    device const half* k_cache [[buffer(0)]],
    device const half* v_cache [[buffer(1)]],
    device const uint* tokens [[buffer(2)]],
    device half* k_out [[buffer(3)]],
    device half* v_out [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& count [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= count * width) return;
    const uint j = gid / width, i = gid % width;
    const uint src = tokens[j] * width + i;
    k_out[gid] = k_cache[src];
    v_out[gid] = v_cache[src];
}
