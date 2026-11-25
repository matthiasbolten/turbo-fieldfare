#include <metal_stdlib>
using namespace metal;

// ============================================================================
// inkling.metal — decode-path kernels for Inkling 2 (looped transformer).
//
// Numerics follow mlx-lm's Inkling 2 implementation (PR #2086) and MLX's
// microscaling formats. Hidden states, residuals and conv/message/depth
// states are FP32; GEMV inputs and the KV cache are FP16.
//
//   Routed experts   NVFP4: E2M1 weights (low nibble first), E4M3 scale per
//                    16, FP32 global scale per expert applied as
//                    row_dot * global / (448 * 6).
//                    MXFP8: E4M3 weights, E8M0 scale per 32.
//                    gate_up rows interleave gate (even) and up (odd).
//   SwiGLU           tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25
//   Router           sigmoid(x W^T); top-k by score + bias (lower index wins
//                    ties); weight = score / (sum + 1e-20) * route_scale
//   Short conv       static:  (sum_j w[c,j] * win[j] + x) / sqrt(K + 1),
//                             win[K-1] = current row
//                    dynamic: (sum_lag (s[lag,c] + d[h,lag]) * win[K-1-lag]
//                             + x) / sqrt(2K + 1)
//   L2 clip          y = x*scale * min(thr / (|x*scale| + 1e-6), 1) * tau
//   Attention        softmax over [q.k * scale + bias(dist), sink] without a
//                    sink value; output * sigmoid(gate)
//   Depth attention  softmax_i(src_i . q * D^-0.5) weighted sum of src_i
//   Message gate     s = down([rms(h); rms(m)]);
//                    (1 - tanh(Wf s)) * h + tanh(Wm s) * m
// ============================================================================

constant constexpr uint kInklingMaxSlots = 8;
constant constexpr float kInklingNVFP4GlobalDivisor = 448.0f * 6.0f;
constant float kInklingE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

static inline float inkling_e2m1(uint nibble) {
    const float v = kInklingE2M1[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

// MLX fp8_e4m3 -> half: the 7 magnitude bits land in the half's exponent and
// mantissa; scaling by 2^8 rebiases 7 -> 15. 0x7F/0xFF decode to NaN.
static inline float inkling_e4m3(uint b) {
    const uint v = b & 0x7Fu;
    const ushort u = ushort((v << 7) | (((v + 1u) >> 7) << 14) | ((b & 0x80u) << 8));
    return float(as_type<half>(u)) * 256.0f;
}

static inline float inkling_e8m0(uint b) {
    if (b == 0u) return as_type<float>(0x00400000u);   // 2^-127
    if (b == 0xFFu) return as_type<float>(0x7FC00000u);
    return as_type<float>(b << 23);
}

static inline float inkling_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Metal's tanh returns NaN for large arguments; tanh is saturated (to FP32
// precision) beyond |x| = 20, so clamping is exact.
static inline float inkling_tanh(float x) {
    return tanh(clamp(x, -20.0f, 20.0f));
}

// ----------------------------------------------------------------------------
// Microscaled row dot products. One SIMD group per row; each lane walks
// 8-byte chunks of the row (NVFP4: 16 values = one scale group; MXFP8: 8
// values, four chunks per scale group). Chunk offsets are 8-byte aligned: the
// installer aligns every expert sub-tensor to 64 bytes and rows are a
// multiple of 8 bytes.
// ----------------------------------------------------------------------------

static inline float inkling_nvfp4_row(device const uint8_t* W,
                                      device const uint8_t* S,
                                      device const half* x,
                                      uint row, uint N, uint lane) {
    const uint row_bytes = N / 2u;
    const uint chunks = N / 16u;
    device const uint2* w = (device const uint2*)(W + row * row_bytes);
    device const uint8_t* s = S + row * chunks;
    float acc = 0.0f;
    for (uint c = lane; c < chunks; c += 32u) {
        const uint2 words = w[c];
        device const half4* xv = (device const half4*)(x + c * 16u);
        float dot = 0.0f;
        for (uint q = 0; q < 4u; ++q) {
            const uint word = (q < 2u) ? words.x : words.y;
            const uint shift = (q & 1u) * 16u;
            const half4 xs = xv[q];
            dot = fma(inkling_e2m1(word >> shift), float(xs.x), dot);
            dot = fma(inkling_e2m1(word >> (shift + 4u)), float(xs.y), dot);
            dot = fma(inkling_e2m1(word >> (shift + 8u)), float(xs.z), dot);
            dot = fma(inkling_e2m1(word >> (shift + 12u)), float(xs.w), dot);
        }
        acc = fma(inkling_e4m3(s[c]), dot, acc);
    }
    return simd_sum(acc);
}

static inline float inkling_mxfp8_row(device const uint8_t* W,
                                      device const uint8_t* S,
                                      device const half* x,
                                      uint row, uint N, uint lane) {
    const uint chunks = N / 8u;
    device const uint2* w = (device const uint2*)(W + row * N);
    device const uint8_t* s = S + row * (N / 32u);
    float acc = 0.0f;
    for (uint c = lane; c < chunks; c += 32u) {
        const uint2 words = w[c];
        device const half4* xv = (device const half4*)(x + c * 8u);
        const half4 xa = xv[0];
        const half4 xb = xv[1];
        float dot = 0.0f;
        dot = fma(inkling_e4m3(words.x & 0xFFu), float(xa.x), dot);
        dot = fma(inkling_e4m3((words.x >> 8) & 0xFFu), float(xa.y), dot);
        dot = fma(inkling_e4m3((words.x >> 16) & 0xFFu), float(xa.z), dot);
        dot = fma(inkling_e4m3(words.x >> 24), float(xa.w), dot);
        dot = fma(inkling_e4m3(words.y & 0xFFu), float(xb.x), dot);
        dot = fma(inkling_e4m3((words.y >> 8) & 0xFFu), float(xb.y), dot);
        dot = fma(inkling_e4m3((words.y >> 16) & 0xFFu), float(xb.z), dot);
        dot = fma(inkling_e4m3(words.y >> 24), float(xb.w), dot);
        acc = fma(inkling_e8m0(s[c >> 2]), dot, acc);
    }
    return simd_sum(acc);
}

struct InklingExpertOffsets {
    uint gate_up_w;
    uint gate_up_s;
    uint gate_up_g;   // NVFP4 global scale (unused for MXFP8)
    uint down_w;
    uint down_s;
    uint down_g;
};

struct InklingRoutedBlobs {
    device const uint8_t* blob[kInklingMaxSlots];
};

struct InklingExpertParams {
    uint D;          // hidden size (gate_up input, down output)
    uint F;          // expert intermediate size
    uint top_k;      // populated slots
    float gate_softcap;
    float up_softcap;
};

template <bool NVFP4>
static inline float inkling_expert_row(device const uint8_t* base,
                                       uint w_off, uint s_off, uint g_off,
                                       device const half* x,
                                       uint row, uint N, uint lane) {
    if (NVFP4) {
        const float dot = inkling_nvfp4_row(base + w_off, base + s_off, x, row, N, lane);
        const float global = *(device const float*)(base + g_off);
        return dot * (global / kInklingNVFP4GlobalDivisor);
    }
    return inkling_mxfp8_row(base + w_off, base + s_off, x, row, N, lane);
}

// acts[slot * F + f] = softcapped SwiGLU of gate row 2f and up row 2f + 1.
template <bool NVFP4>
static inline void inkling_expert_gate_up_body(device const InklingRoutedBlobs& routed,
                                               constant InklingExpertOffsets& off,
                                               device const half* x,
                                               device half* acts,
                                               constant InklingExpertParams& p,
                                               uint rowg, uint lane) {
    if (rowg >= p.top_k * p.F) return;
    const uint slot = rowg / p.F;
    const uint f = rowg % p.F;
    device const uint8_t* base = routed.blob[slot];
    const float g = inkling_expert_row<NVFP4>(base, off.gate_up_w, off.gate_up_s, off.gate_up_g,
                                              x, 2u * f, p.D, lane);
    const float u = inkling_expert_row<NVFP4>(base, off.gate_up_w, off.gate_up_s, off.gate_up_g,
                                              x, 2u * f + 1u, p.D, lane);
    if (lane == 0) {
        const float gc = inkling_tanh(g / p.gate_softcap) * p.gate_softcap;
        const float uc = inkling_tanh(u / p.up_softcap) * p.up_softcap;
        acts[slot * p.F + f] = half(gc * inkling_sigmoid(g) * uc);
    }
}

kernel void inkling_expert_gate_up_nvfp4(
    device const InklingRoutedBlobs& routed [[buffer(0)]],
    constant InklingExpertOffsets& off [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    constant InklingExpertParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    inkling_expert_gate_up_body<true>(routed, off, x, acts, p, tg * sgs + sg, lane);
}

kernel void inkling_expert_gate_up_mxfp8(
    device const InklingRoutedBlobs& routed [[buffer(0)]],
    constant InklingExpertOffsets& off [[buffer(1)]],
    device const half* x [[buffer(2)]],
    device half* acts [[buffer(3)]],
    constant InklingExpertParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    inkling_expert_gate_up_body<false>(routed, off, x, acts, p, tg * sgs + sg, lane);
}

// out[d] = sum_slot weight[slot] * down_row_d(acts[slot]). One threadgroup
// per output row, one SIMD group per slot.
template <bool NVFP4>
static inline void inkling_expert_down_body(device const InklingRoutedBlobs& routed,
                                            constant InklingExpertOffsets& off,
                                            device const half* acts,
                                            device const float* weights,
                                            device float* out,
                                            constant InklingExpertParams& p,
                                            uint d, uint slot, uint lane,
                                            threadgroup float* partial) {
    float value = 0.0f;
    if (slot < p.top_k) {
        value = inkling_expert_row<NVFP4>(routed.blob[slot], off.down_w, off.down_s, off.down_g,
                                          acts + slot * p.F, d, p.F, lane);
    }
    if (lane == 0) partial[slot] = slot < p.top_k ? weights[slot] * value : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && lane == 0) {
        float acc = 0.0f;
        for (uint i = 0; i < p.top_k; ++i) acc += partial[i];
        out[d] = acc;
    }
}

kernel void inkling_expert_down_nvfp4(
    device const InklingRoutedBlobs& routed [[buffer(0)]],
    constant InklingExpertOffsets& off [[buffer(1)]],
    device const half* acts [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant InklingExpertParams& p [[buffer(5)]],
    uint d [[threadgroup_position_in_grid]],
    uint slot [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[kInklingMaxSlots];
    inkling_expert_down_body<true>(routed, off, acts, weights, out, p, d, slot, lane, partial);
}

kernel void inkling_expert_down_mxfp8(
    device const InklingRoutedBlobs& routed [[buffer(0)]],
    constant InklingExpertOffsets& off [[buffer(1)]],
    device const half* acts [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant InklingExpertParams& p [[buffer(5)]],
    uint d [[threadgroup_position_in_grid]],
    uint slot [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[kInklingMaxSlots];
    inkling_expert_down_body<false>(routed, off, acts, weights, out, p, d, slot, lane, partial);
}

// ----------------------------------------------------------------------------
// Router
// ----------------------------------------------------------------------------

// logits[e] = dot(W[e, :], x). W is FP32 [E, D]; one SIMD group per expert.
kernel void inkling_router_logits(
    device const float* W [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant uint& E [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint e = tg * sgs + sg;
    if (e >= E) return;
    device const float4* w = (device const float4*)(W + e * D);
    device const half4* xv = (device const half4*)x;
    float acc = 0.0f;
    for (uint i = lane; i < D / 4u; i += 32u) {
        acc += dot(w[i], float4(xv[i]));
    }
    acc = simd_sum(acc);
    if (lane == 0) logits[e] = acc;
}

// Single SIMD group. E <= 256, K <= 8.
kernel void inkling_router_select(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* indices [[buffer(2)]],
    device float* weights [[buffer(3)]],
    constant uint& E [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant float& route_scale [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = 8;   // 256 / 32
    float score[R];
    float biased[R];
    for (uint i = 0; i < R; ++i) {
        const uint e = lane + 32u * i;
        score[i] = 0.0f;
        biased[i] = -INFINITY;
        if (e < E) {
            const float x = logits[e];
            const float y = 1.0f / (1.0f + precise::exp(abs(x)));
            score[i] = x < 0.0f ? y : 1.0f - y;
            biased[i] = score[i] + bias[e];
        }
    }
    float w[kInklingMaxSlots];
    for (uint k = 0; k < K; ++k) {
        float best = -INFINITY;
        uint best_e = E;
        for (uint i = 0; i < R; ++i) {
            const uint e = lane + 32u * i;
            if (biased[i] > best || (biased[i] == best && e < best_e)) {
                best = biased[i];
                best_e = e;
            }
        }
        const float top = simd_max(best);
        const uint winner = simd_min(best == top ? best_e : E);
        float s = 0.0f;
        for (uint i = 0; i < R; ++i) {
            if (lane + 32u * i == winner) {
                s = score[i];
                biased[i] = -INFINITY;
            }
        }
        w[k] = simd_sum(s);
        if (lane == 0) indices[k] = winner;
    }
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) total += w[k];
    if (lane == 0) {
        for (uint k = 0; k < K; ++k) weights[k] = w[k] / (total + 1e-20f) * route_scale;
    }
}

// ----------------------------------------------------------------------------
// Norms and clipping
// ----------------------------------------------------------------------------

static inline float inkling_tg_sum(float v, threadgroup float* scratch,
                                   uint sg, uint sgs, uint lane) {
    v = simd_sum(v);
    if (lane == 0) scratch[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < sgs; ++i) total += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// out = x * rsqrt(mean(x^2) + eps) * (gamma or 1), one threadgroup per row.
// `has_gamma == 0` gives the unweighted norm (block states, values).
kernel void inkling_rms_norm_f32_to_half(
    device const float* x [[buffer(0)]],
    device const bfloat* gamma [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& has_gamma [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    device const float* xr = x + row * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += tgs) ss += xr[i] * xr[i];
    const float inv = rsqrt(inkling_tg_sum(ss, scratch, sg, sgs, lane) / float(D) + eps);
    for (uint i = tid; i < D; i += tgs) {
        const float g = has_gamma != 0 ? float(gamma[i]) : 1.0f;
        out[row * D + i] = half(xr[i] * inv * g);
    }
}

kernel void inkling_rms_norm_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& D [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    device const float* xr = x + row * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += tgs) ss += xr[i] * xr[i];
    const float inv = rsqrt(inkling_tg_sum(ss, scratch, sg, sgs, lane) / float(D) + eps);
    for (uint i = tid; i < D; i += tgs) out[row * D + i] = xr[i] * inv;
}

// Per-head L2 clip with an optional BF16 [heads, dim] scale and a
// temperature applied after clipping (queries / relative features of global
// layers). One SIMD group per head; dim <= 256.
kernel void inkling_l2_clip_heads(
    device const half* x [[buffer(0)]],
    device const bfloat* scale [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& has_scale [[buffer(4)]],
    constant float& threshold [[buffer(5)]],
    constant float& tau [[buffer(6)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float v[8];
    float ss = 0.0f;
    for (uint j = 0; j < 8u; ++j) {
        const uint i = lane + 32u * j;
        v[j] = 0.0f;
        if (i < dim) {
            const float s = has_scale != 0 ? float(scale[head * dim + i]) : 1.0f;
            v[j] = float(x[head * dim + i]) * s;
            ss += v[j] * v[j];
        }
    }
    const float norm = sqrt(simd_sum(ss));
    const float factor = min(threshold / (norm + 1e-6f), 1.0f) * tau;
    for (uint j = 0; j < 8u; ++j) {
        const uint i = lane + 32u * j;
        if (i < dim) out[head * dim + i] = v[j] * factor;
    }
}

// Writes one token into the KV cache: keys L2-clipped (no scale), values
// RMS-normalized without gamma. One SIMD group per KV head; dim <= 256.
kernel void inkling_kv_store(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device half* k_cache [[buffer(2)]],
    device half* v_cache [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& capacity [[buffer(5)]],
    constant uint& slot [[buffer(6)]],
    constant float& threshold [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float kv[8], vv[8];
    float kss = 0.0f, vss = 0.0f;
    for (uint j = 0; j < 8u; ++j) {
        const uint i = lane + 32u * j;
        kv[j] = 0.0f; vv[j] = 0.0f;
        if (i < dim) {
            kv[j] = k[head * dim + i];
            vv[j] = v[head * dim + i];
            kss += kv[j] * kv[j];
            vss += vv[j] * vv[j];
        }
    }
    const float kf = min(threshold / (sqrt(simd_sum(kss)) + 1e-6f), 1.0f);
    const float vf = rsqrt(simd_sum(vss) / float(dim) + eps);
    device half* kd = k_cache + (head * capacity + slot) * dim;
    device half* vd = v_cache + (head * capacity + slot) * dim;
    for (uint j = 0; j < 8u; ++j) {
        const uint i = lane + 32u * j;
        if (i < dim) {
            kd[i] = half(kv[j] * kf);
            vd[i] = half(vv[j] * vf);
        }
    }
}

// ----------------------------------------------------------------------------
// Short convolutions (decode). `state` holds the K - 1 previous input rows,
// oldest first ([K - 1, C], FP32) and is shifted in place.
// ----------------------------------------------------------------------------

kernel void inkling_short_conv_static(
    device const half* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],        // [C, K]
    device float* state [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& C [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= C) return;
    const float cur = float(x[c]);
    float acc = 0.0f;
    for (uint j = 0; j + 1u < K; ++j) acc = fma(float(w[c * K + j]), state[j * C + c], acc);
    acc = fma(float(w[c * K + K - 1u]), cur, acc);
    out[c] = (acc + cur) * rsqrt(float(K + 1u));
    for (uint j = 0; j + 2u < K; ++j) state[j * C + c] = state[(j + 1u) * C + c];
    if (K > 1u) state[(K - 2u) * C + c] = cur;
}

// Same for an FP32 input row (post-attention / post-MLP convolutions).
kernel void inkling_short_conv_static_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* state [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& C [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= C) return;
    const float cur = x[c];
    float acc = 0.0f;
    for (uint j = 0; j + 1u < K; ++j) acc = fma(float(w[c * K + j]), state[j * C + c], acc);
    acc = fma(float(w[c * K + K - 1u]), cur, acc);
    out[c] = (acc + cur) * rsqrt(float(K + 1u));
    for (uint j = 0; j + 2u < K; ++j) state[j * C + c] = state[(j + 1u) * C + c];
    if (K > 1u) state[(K - 2u) * C + c] = cur;
}

// Dynamic conv of global layers: per KV head h the lag weights are
// static_w[lag, c] + dyn[h * K + lag], lag 0 = current row.
kernel void inkling_short_conv_dynamic(
    device const half* x [[buffer(0)]],
    device const bfloat* static_w [[buffer(1)]],   // [K, C]
    device const half* dyn [[buffer(2)]],          // [H * K]
    device float* state [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& C [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& H [[buffer(7)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= C) return;
    const uint h = c / (C / H);
    const float cur = float(x[c]);
    float acc = (float(static_w[c]) + float(dyn[h * K])) * cur;
    for (uint lag = 1; lag < K; ++lag) {
        const float wlag = float(static_w[lag * C + c]) + float(dyn[h * K + lag]);
        acc = fma(wlag, state[(K - 1u - lag) * C + c], acc);
    }
    out[c] = (acc + cur) * rsqrt(float(2u * K + 1u));
    for (uint j = 0; j + 2u < K; ++j) state[j * C + c] = state[(j + 1u) * C + c];
    if (K > 1u) state[(K - 2u) * C + c] = cur;
}

// ----------------------------------------------------------------------------
// Depth attention: Q learned queries attend over N sources (the recorded
// block states and the current partial state). One threadgroup; N <= 8,
// Q <= 4. `sources` points at N rows of D floats (contiguous).
// ----------------------------------------------------------------------------

kernel void inkling_depth_attention(
    device const float* sources [[buffer(0)]],
    device const float* queries [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& Q [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    threadgroup float weights[8 * 4];
    const float scale = rsqrt(float(D));
    for (uint i = 0; i < N; ++i) {
        for (uint j = 0; j < Q; ++j) {
            float acc = 0.0f;
            for (uint d = tid; d < D; d += tgs) acc += sources[i * D + d] * queries[j * D + d];
            const float total = inkling_tg_sum(acc, scratch, sg, sgs, lane);
            if (tid == 0) weights[i * 4u + j] = total * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint j = 0; j < Q; ++j) {
            float m = -INFINITY;
            for (uint i = 0; i < N; ++i) m = max(m, weights[i * 4u + j]);
            float z = 0.0f;
            for (uint i = 0; i < N; ++i) {
                weights[i * 4u + j] = exp(weights[i * 4u + j] - m);
                z += weights[i * 4u + j];
            }
            for (uint i = 0; i < N; ++i) weights[i * 4u + j] /= z;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < D; d += tgs) {
        for (uint j = 0; j < Q; ++j) {
            float o = 0.0f;
            for (uint i = 0; i < N; ++i) o += weights[i * 4u + j] * sources[i * D + d];
            out[j * D + d] = o;
        }
    }
}

// ----------------------------------------------------------------------------
// Loop message gate (two dispatches).
//   1. states[r] = down[r, :] . [rms(h); rms(m)]      (BF16 down, rank rows)
//   2. y = (1 - tanh(Wf[d] . s)) * h + tanh(Wm[d] . s) * m   (FP32 [D, rank])
// ----------------------------------------------------------------------------

kernel void inkling_message_gate_down(
    device const float* h [[buffer(0)]],
    device const float* m [[buffer(1)]],
    device const bfloat* down [[buffer(2)]],       // [rank, 2D]
    device float* states [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& rank [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    float hs = 0.0f, ms = 0.0f;
    for (uint i = tid; i < D; i += tgs) { hs += h[i] * h[i]; ms += m[i] * m[i]; }
    const float hinv = rsqrt(inkling_tg_sum(hs, scratch, sg, sgs, lane) / float(D) + eps);
    const float minv = rsqrt(inkling_tg_sum(ms, scratch, sg, sgs, lane) / float(D) + eps);
    for (uint r = sg; r < rank; r += sgs) {
        device const bfloat* row = down + r * 2u * D;
        float acc = 0.0f;
        for (uint i = lane; i < D; i += 32u) {
            // The reference feeds BF16 activations to the BF16 projection.
            acc += float(row[i]) * float(bfloat(h[i] * hinv));
            acc += float(row[D + i]) * float(bfloat(m[i] * minv));
        }
        acc = simd_sum(acc);
        if (lane == 0) states[r] = float(bfloat(acc));
    }
}

kernel void inkling_message_gate_apply(
    device const float* h [[buffer(0)]],
    device const float* m [[buffer(1)]],
    device const float* states [[buffer(2)]],
    device const float* forget_w [[buffer(3)]],    // [D, rank]
    device const float* message_w [[buffer(4)]],   // [D, rank]
    device float* out [[buffer(5)]],
    constant uint& D [[buffer(6)]],
    constant uint& rank [[buffer(7)]],
    uint d [[thread_position_in_grid]]) {
    if (d >= D) return;
    float f = 0.0f, g = 0.0f;
    for (uint r = 0; r < rank; ++r) {
        f = fma(forget_w[d * rank + r], states[r], f);
        g = fma(message_w[d * rank + r], states[r], g);
    }
    out[d] = (1.0f - inkling_tanh(f)) * h[d] + inkling_tanh(g) * m[d];
}

// ----------------------------------------------------------------------------
// Relative-position attention, decode (one query token).
// ----------------------------------------------------------------------------

// bias[h, r] = rel[h, :] . proj[:, r] for the R distance buckets.
kernel void inkling_relative_bias(
    device const float* rel [[buffer(0)]],         // [H, dRel]
    device const bfloat* proj [[buffer(1)]],       // [dRel, R]
    device float* bias [[buffer(2)]],              // [H, R]
    constant uint& H [[buffer(3)]],
    constant uint& dRel [[buffer(4)]],
    constant uint& R [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= H * R) return;
    const uint h = gid / R;
    const uint r = gid % R;
    float acc = 0.0f;
    for (uint i = 0; i < dRel; ++i) acc = fma(rel[h * dRel + i], float(proj[i * R + r]), acc);
    bias[gid] = acc;
}

struct InklingAttentionParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;     // multiple of 32, <= 256
    uint capacity;     // cache rows per KV head (ring size for sliding layers)
    uint position;     // query position
    uint num_keys;     // keys at distances 0 ..< num_keys
    uint R;            // bias buckets
    float scale;
};

// One threadgroup per query head with at most 8 SIMD groups, which split the
// keys and merge their online-softmax partials. Key at distance j sits at
// position - j, slot (position - j) % capacity. The sink logit joins the
// softmax without a value.
constant constexpr uint kInklingAttentionMaxSimdgroups = 8;

kernel void inkling_attention_decode(
    device const float* q [[buffer(0)]],           // [Hq, Dh]
    device const half* k_cache [[buffer(1)]],      // [Hkv, capacity, Dh]
    device const half* v_cache [[buffer(2)]],
    device const float* bias [[buffer(3)]],        // [Hq, R]
    device const half* sinks [[buffer(4)]],        // [Hq]
    device const half* gate [[buffer(5)]],         // [Hq * Dh]
    device half* out [[buffer(6)]],                // [Hq * Dh]
    constant InklingAttentionParams& p [[buffer(7)]],
    uint head [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_max[kInklingAttentionMaxSimdgroups];
    threadgroup float tg_sum[kInklingAttentionMaxSimdgroups];
    threadgroup float tg_acc[kInklingAttentionMaxSimdgroups * 256];

    const uint Dh = p.head_dim;
    const uint per_lane = Dh / 32u;
    const uint kv_head = head / (p.num_q_heads / p.num_kv_heads);
    float qv[8], acc[8];
    for (uint e = 0; e < per_lane; ++e) {
        qv[e] = q[head * Dh + lane + 32u * e];
        acc[e] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    device const half* kh = k_cache + kv_head * p.capacity * Dh;
    device const half* vh = v_cache + kv_head * p.capacity * Dh;
    for (uint j = sg; j < p.num_keys; j += sgs) {
        const uint slot = (p.position - j) % p.capacity;
        float dotv = 0.0f;
        for (uint e = 0; e < per_lane; ++e) dotv += qv[e] * float(kh[slot * Dh + lane + 32u * e]);
        float s = simd_sum(dotv) * p.scale;
        if (j < p.R) s += bias[head * p.R + j];
        const float m_new = max(m, s);
        const float factor = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        const float w = exp(s - m_new);
        for (uint e = 0; e < per_lane; ++e) {
            acc[e] = acc[e] * factor + w * float(vh[slot * Dh + lane + 32u * e]);
        }
        l = l * factor + w;
        m = m_new;
    }
    if (lane == 0) { tg_max[sg] = m; tg_sum[sg] = l; }
    for (uint e = 0; e < per_lane; ++e) tg_acc[sg * Dh + lane + 32u * e] = acc[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;

    const float sink = float(sinks[head]);
    float M = sink;
    for (uint i = 0; i < sgs; ++i) M = max(M, tg_max[i]);
    float L = exp(sink - M);
    float scales[kInklingAttentionMaxSimdgroups];
    for (uint i = 0; i < sgs; ++i) {
        scales[i] = (tg_max[i] == -INFINITY) ? 0.0f : exp(tg_max[i] - M);
        L += tg_sum[i] * scales[i];
    }
    for (uint e = 0; e < per_lane; ++e) {
        const uint idx = lane + 32u * e;
        float o = 0.0f;
        for (uint i = 0; i < sgs; ++i) o += tg_acc[i * Dh + idx] * scales[i];
        o /= L;
        const float g = float(gate[head * Dh + idx]);
        out[head * Dh + idx] = half(o * inkling_sigmoid(g));
    }
}

// ----------------------------------------------------------------------------
// Small helpers for the layer graph.
// ----------------------------------------------------------------------------

// Logits of the padded vocabulary rows (>= unpadded) can never be sampled.
kernel void inkling_mask_padded_logits(
    device half* logits [[buffer(0)]],
    constant uint& unpadded [[buffer(1)]],
    constant uint& vocab [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    const uint index = unpadded + i;
    if (index < vocab) logits[index] = -INFINITY;
}

// out = a + b (FP32). `out` may alias `a`.
kernel void inkling_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = a[i] + b[i];
}

kernel void inkling_f32_to_half(
    device const float* x [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = half(x[i]);
}

// Embedding norm: FP16 lookup row to FP32 hidden state, RMS-normalized with
// the BF16 `embed_norm` weight. One threadgroup.
kernel void inkling_rms_norm_half_to_f32(
    device const half* x [[buffer(0)]],
    device const bfloat* gamma [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    float ss = 0.0f;
    for (uint i = tid; i < D; i += tgs) ss += float(x[i]) * float(x[i]);
    const float inv = rsqrt(inkling_tg_sum(ss, scratch, sg, sgs, lane) / float(D) + eps);
    for (uint i = tid; i < D; i += tgs) out[i] = float(x[i]) * inv * float(gamma[i]);
}
