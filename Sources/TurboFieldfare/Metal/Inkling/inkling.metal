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
// Router (rows = tokens)
// ----------------------------------------------------------------------------

// logits[t, e] = dot(W[e, :], x[t, :]). W is FP32 [E, D]; one SIMD group per
// (token, expert).
kernel void inkling_router_logits(
    device const float* W [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant uint& E [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint index = tg * sgs + sg;
    if (index >= rows * E) return;
    const uint t = index / E;
    const uint e = index % E;
    device const float4* w = (device const float4*)(W + e * D);
    device const half4* xv = (device const half4*)(x + t * D);
    float acc = 0.0f;
    for (uint i = lane; i < D / 4u; i += 32u) {
        acc += dot(w[i], float4(xv[i]));
    }
    acc = simd_sum(acc);
    if (lane == 0) logits[index] = acc;
}

// One SIMD group per token. E <= 256, K <= 8.
kernel void inkling_router_select(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* indices [[buffer(2)]],
    device float* weights [[buffer(3)]],
    constant uint& E [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant float& route_scale [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = 8;   // 256 / 32
    device const float* row = logits + t * E;
    float score[R];
    float biased[R];
    for (uint i = 0; i < R; ++i) {
        const uint e = lane + 32u * i;
        score[i] = 0.0f;
        biased[i] = -INFINITY;
        if (e < E) {
            const float x = row[e];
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
        if (lane == 0) indices[t * K + k] = winner;
    }
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) total += w[k];
    if (lane == 0) {
        for (uint k = 0; k < K; ++k) weights[t * K + k] = w[k] / (total + 1e-20f) * route_scale;
    }
}

// ----------------------------------------------------------------------------
// Norms and clipping (rows = tokens; x rows may be strided)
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

// out[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * (gamma or 1), one threadgroup
// per row; x row r starts at r * x_stride, out rows are contiguous.
kernel void inkling_rms_norm_f32_to_half(
    device const float* x [[buffer(0)]],
    device const bfloat* gamma [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& has_gamma [[buffer(5)]],
    constant uint& x_stride [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    device const float* xr = x + row * x_stride;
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
    constant uint& x_stride [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    device const float* xr = x + row * x_stride;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += tgs) ss += xr[i] * xr[i];
    const float inv = rsqrt(inkling_tg_sum(ss, scratch, sg, sgs, lane) / float(D) + eps);
    for (uint i = tid; i < D; i += tgs) out[row * D + i] = xr[i] * inv;
}

// Per-head L2 clip with an optional BF16 [heads, dim] scale and a per-token
// temperature taus[head / heads_per_row] applied after clipping. One SIMD
// group per (token, head); dim <= 256.
kernel void inkling_l2_clip_heads(
    device const half* x [[buffer(0)]],
    device const bfloat* scale [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant uint& has_scale [[buffer(4)]],
    constant float& threshold [[buffer(5)]],
    device const float* taus [[buffer(6)]],
    constant uint& heads_per_row [[buffer(7)]],
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint h = head % heads_per_row;
    float v[8];
    float ss = 0.0f;
    for (uint j = 0; j < 8u; ++j) {
        const uint i = lane + 32u * j;
        v[j] = 0.0f;
        if (i < dim) {
            const float s = has_scale != 0 ? float(scale[h * dim + i]) : 1.0f;
            v[j] = float(x[head * dim + i]) * s;
            ss += v[j] * v[j];
        }
    }
    const float norm = sqrt(simd_sum(ss));
    const float factor = min(threshold / (norm + 1e-6f), 1.0f) * taus[head / heads_per_row];
    for (uint j = 0; j < 8u; ++j) {
        const uint i = lane + 32u * j;
        if (i < dim) out[head * dim + i] = v[j] * factor;
    }
}

// Writes token rows into the KV cache: keys L2-clipped (no scale), values
// RMS-normalized without gamma. Grid (KV head, row); row r lands in slot
// (p0 + r) % capacity. dim <= 256.
kernel void inkling_kv_store(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device half* k_cache [[buffer(2)]],
    device half* v_cache [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& capacity [[buffer(5)]],
    constant uint& p0 [[buffer(6)]],
    constant float& threshold [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant uint& kv_heads [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint head = tg.x;
    const uint row = tg.y;
    const uint slot = (p0 + row) % capacity;
    device const float* kr = k + (row * kv_heads + head) * dim;
    device const float* vr = v + (row * kv_heads + head) * dim;
    float kv[8], vv[8];
    float kss = 0.0f, vss = 0.0f;
    for (uint j = 0; j < 8u; ++j) {
        const uint i = lane + 32u * j;
        kv[j] = 0.0f; vv[j] = 0.0f;
        if (i < dim) {
            kv[j] = kr[i];
            vv[j] = vr[i];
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
// Short convolutions over `rows` consecutive tokens. `state` holds the K - 1
// input rows before the first one, oldest first ([K - 1, C], FP32); it ends
// holding the last K - 1 inputs. One thread per channel walks the rows.
// K <= 8.
// ----------------------------------------------------------------------------

template <typename In>
static inline void inkling_short_conv_static_rows(device const In* x,
                                                  device const bfloat* w,
                                                  device float* state,
                                                  device float* out,
                                                  uint C, uint K, uint rows, uint c) {
    float hist[8];
    for (uint j = 0; j + 1u < K; ++j) hist[j] = state[j * C + c];
    const float norm = rsqrt(float(K + 1u));
    for (uint t = 0; t < rows; ++t) {
        const float cur = float(x[t * C + c]);
        float acc = 0.0f;
        for (uint j = 0; j + 1u < K; ++j) acc = fma(float(w[c * K + j]), hist[j], acc);
        acc = fma(float(w[c * K + K - 1u]), cur, acc);
        out[t * C + c] = (acc + cur) * norm;
        for (uint j = 0; j + 2u < K; ++j) hist[j] = hist[j + 1u];
        if (K > 1u) hist[K - 2u] = cur;
    }
    for (uint j = 0; j + 1u < K; ++j) state[j * C + c] = hist[j];
}

kernel void inkling_short_conv_static(
    device const half* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],        // [C, K]
    device float* state [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& C [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= C) return;
    inkling_short_conv_static_rows<half>(x, w, state, out, C, K, rows, c);
}

kernel void inkling_short_conv_static_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* state [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& C [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= C) return;
    inkling_short_conv_static_rows<float>(x, w, state, out, C, K, rows, c);
}

// Dynamic conv of global layers: per KV head h the lag weights are
// static_w[lag, c] + dyn[t, h * K + lag], lag 0 = current row.
kernel void inkling_short_conv_dynamic(
    device const half* x [[buffer(0)]],
    device const bfloat* static_w [[buffer(1)]],   // [K, C]
    device const half* dyn [[buffer(2)]],          // [rows, H * K]
    device float* state [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& C [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& H [[buffer(7)]],
    constant uint& rows [[buffer(8)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= C) return;
    const uint h = c / (C / H);
    float hist[8];
    for (uint j = 0; j + 1u < K; ++j) hist[j] = state[j * C + c];
    const float norm = rsqrt(float(2u * K + 1u));
    for (uint t = 0; t < rows; ++t) {
        device const half* d = dyn + t * H * K + h * K;
        const float cur = float(x[t * C + c]);
        float acc = (float(static_w[c]) + float(d[0])) * cur;
        for (uint lag = 1; lag < K; ++lag) {
            acc = fma(float(static_w[lag * C + c]) + float(d[lag]), hist[K - 1u - lag], acc);
        }
        out[t * C + c] = (acc + cur) * norm;
        for (uint j = 0; j + 2u < K; ++j) hist[j] = hist[j + 1u];
        if (K > 1u) hist[K - 2u] = cur;
    }
    for (uint j = 0; j + 1u < K; ++j) state[j * C + c] = hist[j];
}

// ----------------------------------------------------------------------------
// Depth attention: per token row, Q learned queries attend over N sources
// (recorded block states and the current partial state). Source i of row r
// sits at sources + i * source_stride + r * D; output row r at
// out + r * out_stride (Q rows of D). N <= 8, Q <= 4. Two dispatches spread
// the work over many threadgroups:
//   1. scores[row, i * 4 + j] = src_i . q_j / sqrt(D), one threadgroup each
//   2. softmax over i per query and the weighted sum, one thread per (d, row)
// ----------------------------------------------------------------------------

kernel void inkling_depth_scores(
    device const float* sources [[buffer(0)]],
    device const float* queries [[buffer(1)]],
    device float* scores [[buffer(2)]],            // [rows, 32]
    constant uint& Q [[buffer(3)]],
    constant uint& D [[buffer(4)]],
    constant uint& source_stride [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],  // (i * Q + j, row)
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgs2 [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    const uint i = group.x / Q, j = group.x % Q, row = group.y;
    const uint tid = tid2.x, tgs = tgs2.x;
    device const float* s = sources + i * source_stride + row * D;
    device const float* q = queries + j * D;
    float acc = 0.0f;
    for (uint d = tid; d < D; d += tgs) acc += s[d] * q[d];
    const float total = inkling_tg_sum(acc, scratch, sg, sgs, lane);
    if (tid == 0) scores[row * 32u + i * 4u + j] = total * rsqrt(float(D));
}

kernel void inkling_depth_apply(
    device const float* sources [[buffer(0)]],
    device const float* scores [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    constant uint& Q [[buffer(4)]],
    constant uint& D [[buffer(5)]],
    constant uint& source_stride [[buffer(6)]],
    constant uint& out_stride [[buffer(7)]],
    constant uint& rows [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]) {       // (d, row)
    const uint d = gid.x, row = gid.y;
    if (d >= D || row >= rows) return;
    device const float* sc = scores + row * 32u;
    device const float* src = sources + row * D + d;
    device float* o = out + row * out_stride + d;
    for (uint j = 0; j < Q; ++j) {
        float m = -INFINITY;
        for (uint i = 0; i < N; ++i) m = max(m, sc[i * 4u + j]);
        float z = 0.0f, acc = 0.0f;
        for (uint i = 0; i < N; ++i) {
            const float w = exp(sc[i * 4u + j] - m);
            z += w;
            acc += w * src[i * source_stride];
        }
        o[j * D] = acc / z;
    }
}

// ----------------------------------------------------------------------------
// Loop message gate (two dispatches), per token row; h, m and out rows are
// strided.
//   1. states[r] = down[r, :] . [rms(h); rms(m)]      (BF16 down, rank rows)
//      One threadgroup per (rank row, token row); each recomputes the norms.
//   2. y = (1 - tanh(Wf[d] . s)) * h + tanh(Wm[d] . s) * m   (FP32 [D, rank])
//      One simdgroup per output element, so the weight rows load coalesced.
// ----------------------------------------------------------------------------

struct InklingGateStrides {
    uint h;
    uint m;
    uint out;
};

kernel void inkling_message_gate_down(
    device const float* h [[buffer(0)]],
    device const float* m [[buffer(1)]],
    device const bfloat* down [[buffer(2)]],       // [rank, 2D]
    device float* states [[buffer(3)]],            // [rows, rank]
    constant uint& D [[buffer(4)]],
    constant uint& rank [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant InklingGateStrides& strides [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],   // (rank row, token row)
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tgs2 [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    const uint r = group.x, row = group.y, tid = tid2.x, tgs = tgs2.x;
    device const float* hr = h + row * strides.h;
    device const float* mr = m + row * strides.m;
    float hs = 0.0f, ms = 0.0f;
    for (uint i = tid; i < D; i += tgs) { hs += hr[i] * hr[i]; ms += mr[i] * mr[i]; }
    const float hinv = rsqrt(inkling_tg_sum(hs, scratch, sg, sgs, lane) / float(D) + eps);
    const float minv = rsqrt(inkling_tg_sum(ms, scratch, sg, sgs, lane) / float(D) + eps);
    device const bfloat* w = down + r * 2u * D;
    float acc = 0.0f;
    for (uint i = tid; i < D; i += tgs) {
        // The reference feeds BF16 activations to the BF16 projection.
        acc += float(w[i]) * float(bfloat(hr[i] * hinv));
        acc += float(w[D + i]) * float(bfloat(mr[i] * minv));
    }
    acc = inkling_tg_sum(acc, scratch, sg, sgs, lane);
    if (tid == 0) states[row * rank + r] = float(bfloat(acc));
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
    constant InklingGateStrides& strides [[buffer(8)]],
    constant uint& rows [[buffer(9)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint element = gid / 32u;            // one simdgroup per (row, d)
    if (element >= rows * D) return;
    const uint row = element / D;
    const uint d = element % D;
    device const float* s = states + row * rank;
    float f = 0.0f, g = 0.0f;
    for (uint r = lane; r < rank; r += 32u) {
        f = fma(forget_w[d * rank + r], s[r], f);
        g = fma(message_w[d * rank + r], s[r], g);
    }
    f = simd_sum(f);
    g = simd_sum(g);
    if (lane == 0) {
        out[row * strides.out + d] = (1.0f - inkling_tanh(f)) * h[row * strides.h + d]
            + inkling_tanh(g) * m[row * strides.m + d];
    }
}

// ----------------------------------------------------------------------------
// Relative-position attention for token rows at positions p0 + row.
// ----------------------------------------------------------------------------

// bias[h, r] = rel[h, :] . proj[:, r] for the R distance buckets (h runs over
// rows * heads).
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
    uint capacity;     // cache rows per KV head
    uint p0;           // position of row 0
    uint window;       // 0 = global; else keys at distances < window
    uint R;            // bias buckets
    float scale;
};

// Grid (query head, row), at most 8 SIMD groups per threadgroup, which split
// the keys and merge their online-softmax partials. The query at position p
// sees distances 0 ..< min(p + 1, window or p + 1); the key at distance j
// sits in slot (p - j) % capacity. The sink logit joins the softmax without
// a value. The cache must already hold every row's key.
constant constexpr uint kInklingAttentionMaxSimdgroups = 16;

kernel void inkling_attention(
    device const float* q [[buffer(0)]],           // [rows, Hq, Dh]
    device const half* k_cache [[buffer(1)]],      // [Hkv, capacity, Dh]
    device const half* v_cache [[buffer(2)]],
    device const float* bias [[buffer(3)]],        // [rows, Hq, R]
    device const half* sinks [[buffer(4)]],        // [rows, Hq]
    device const half* gate [[buffer(5)]],         // [rows, Hq * Dh]
    device half* out [[buffer(6)]],                // [rows, Hq * Dh]
    constant InklingAttentionParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_max[kInklingAttentionMaxSimdgroups];
    threadgroup float tg_sum[kInklingAttentionMaxSimdgroups];
    threadgroup float tg_acc[kInklingAttentionMaxSimdgroups * 256];

    const uint head = tg.x;
    const uint row = tg.y;
    const uint position = p.p0 + row;
    const uint num_keys = p.window > 0u ? min(position + 1u, p.window) : position + 1u;
    const uint Dh = p.head_dim;
    const uint per_lane = Dh / 32u;
    const uint hq = row * p.num_q_heads + head;
    const uint kv_head = head / (p.num_q_heads / p.num_kv_heads);
    float qv[8], acc[8];
    for (uint e = 0; e < per_lane; ++e) {
        qv[e] = q[hq * Dh + lane + 32u * e];
        acc[e] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    device const half* kh = k_cache + kv_head * p.capacity * Dh;
    device const half* vh = v_cache + kv_head * p.capacity * Dh;
    for (uint j = sg; j < num_keys; j += sgs) {
        const uint slot = (position - j) % p.capacity;
        float dotv = 0.0f;
        for (uint e = 0; e < per_lane; ++e) dotv += qv[e] * float(kh[slot * Dh + lane + 32u * e]);
        float s = simd_sum(dotv) * p.scale;
        if (j < p.R) s += bias[hq * p.R + j];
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

    const float sink = float(sinks[hq]);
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
        const float g = float(gate[hq * Dh + idx]);
        out[hq * Dh + idx] = half(o * inkling_sigmoid(g));
    }
}

// Split-key decode attention (one token row): threadgroup (head, split)
// covers keys [split * chunk, (split + 1) * chunk) and writes its unnormalized
// partial (max, sum, acc[Dh]) to partials[(head * splits + split) * (Dh + 2)];
// inkling_attention_combine merges the splits with the sink and the gate.
kernel void inkling_attention_partial(
    device const float* q [[buffer(0)]],           // [Hq, Dh]
    device const half* k_cache [[buffer(1)]],      // [Hkv, capacity, Dh]
    device const half* v_cache [[buffer(2)]],
    device const float* bias [[buffer(3)]],        // [Hq, R]
    device float* partials [[buffer(4)]],
    constant InklingAttentionParams& p [[buffer(5)]],
    constant uint& splits [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],     // (head, split)
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg_max[kInklingAttentionMaxSimdgroups];
    threadgroup float tg_sum[kInklingAttentionMaxSimdgroups];
    threadgroup float tg_acc[kInklingAttentionMaxSimdgroups * 256];

    const uint head = tg.x;
    const uint split = tg.y;
    const uint position = p.p0;
    const uint num_keys = p.window > 0u ? min(position + 1u, p.window) : position + 1u;
    const uint chunk = (num_keys + splits - 1u) / splits;
    const uint first = split * chunk;
    const uint last = min(first + chunk, num_keys);
    const uint Dh = p.head_dim;
    const uint per_lane = Dh / 32u;
    const uint hq = head;
    const uint kv_head = head / (p.num_q_heads / p.num_kv_heads);
    float qv[8], acc[8];
    for (uint e = 0; e < per_lane; ++e) {
        qv[e] = q[hq * Dh + lane + 32u * e];
        acc[e] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    device const half* kh = k_cache + kv_head * p.capacity * Dh;
    device const half* vh = v_cache + kv_head * p.capacity * Dh;
    for (uint j = first + sg; j < last; j += sgs) {
        const uint slot = (position - j) % p.capacity;
        float dotv = 0.0f;
        for (uint e = 0; e < per_lane; ++e) dotv += qv[e] * float(kh[slot * Dh + lane + 32u * e]);
        float s = simd_sum(dotv) * p.scale;
        if (j < p.R) s += bias[hq * p.R + j];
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

    float M = -INFINITY;
    for (uint i = 0; i < sgs; ++i) M = max(M, tg_max[i]);
    float L = 0.0f;
    float scales[kInklingAttentionMaxSimdgroups];
    for (uint i = 0; i < sgs; ++i) {
        scales[i] = (tg_max[i] == -INFINITY) ? 0.0f : exp(tg_max[i] - M);
        L += tg_sum[i] * scales[i];
    }
    device float* part = partials + (hq * splits + split) * (Dh + 2u);
    if (lane == 0) { part[0] = M; part[1] = L; }
    for (uint e = 0; e < per_lane; ++e) {
        const uint idx = lane + 32u * e;
        float o = 0.0f;
        for (uint i = 0; i < sgs; ++i) o += tg_acc[i * Dh + idx] * scales[i];
        part[2u + idx] = o;
    }
}

// One threadgroup per head, one thread per head dimension.
kernel void inkling_attention_combine(
    device const float* partials [[buffer(0)]],
    device const half* sinks [[buffer(1)]],        // [Hq]
    device const half* gate [[buffer(2)]],         // [Hq * Dh]
    device half* out [[buffer(3)]],                // [Hq * Dh]
    constant uint& Dh [[buffer(4)]],
    constant uint& splits [[buffer(5)]],
    uint hq [[threadgroup_position_in_grid]],
    uint d [[thread_position_in_threadgroup]]) {
    if (d >= Dh) return;
    device const float* part = partials + hq * splits * (Dh + 2u);
    const float sink = float(sinks[hq]);
    float M = sink;
    for (uint s = 0; s < splits; ++s) M = max(M, part[s * (Dh + 2u)]);
    float L = exp(sink - M);
    float o = 0.0f;
    for (uint s = 0; s < splits; ++s) {
        device const float* ps = part + s * (Dh + 2u);
        const float scale = (ps[0] == -INFINITY) ? 0.0f : exp(ps[0] - M);
        L += ps[1] * scale;
        o += ps[2u + d] * scale;
    }
    o /= L;
    out[hq * Dh + d] = half(o * inkling_sigmoid(float(gate[hq * Dh + d])));
}

// ----------------------------------------------------------------------------
// Grouped routed experts for a chunk. Assignment g = t * K + k is token t's
// k-th expert; each dispatch covers the assignments whose expert is in the
// current slot table (assign[a] = (g, slot)). acts are [T * K, F],
// partial [T * K, D] (already times the routing weight).
// ----------------------------------------------------------------------------

struct InklingGroupedParams {
    uint D;
    uint F;
    uint K;          // experts per token
    uint count;      // assignments in this dispatch
    float gate_softcap;
    float up_softcap;
};

template <bool NVFP4>
static inline void inkling_grouped_gate_up_body(device const InklingRoutedBlobs& routed,
                                                constant InklingExpertOffsets& off,
                                                device const half* x,
                                                device half* acts,
                                                device const uint2* assign,
                                                constant InklingGroupedParams& p,
                                                uint rowg, uint lane) {
    if (rowg >= p.count * p.F) return;
    const uint2 a = assign[rowg / p.F];
    const uint f = rowg % p.F;
    device const uint8_t* base = routed.blob[a.y];
    device const half* xr = x + (a.x / p.K) * p.D;
    const float g = inkling_expert_row<NVFP4>(base, off.gate_up_w, off.gate_up_s, off.gate_up_g,
                                              xr, 2u * f, p.D, lane);
    const float u = inkling_expert_row<NVFP4>(base, off.gate_up_w, off.gate_up_s, off.gate_up_g,
                                              xr, 2u * f + 1u, p.D, lane);
    if (lane == 0) {
        const float gc = inkling_tanh(g / p.gate_softcap) * p.gate_softcap;
        const float uc = inkling_tanh(u / p.up_softcap) * p.up_softcap;
        acts[a.x * p.F + f] = half(gc * inkling_sigmoid(g) * uc);
    }
}

template <bool NVFP4>
static inline void inkling_grouped_down_body(device const InklingRoutedBlobs& routed,
                                             constant InklingExpertOffsets& off,
                                             device const half* acts,
                                             device const float* weights,
                                             device float* partial,
                                             device const uint2* assign,
                                             constant InklingGroupedParams& p,
                                             uint rowg, uint lane) {
    if (rowg >= p.count * p.D) return;
    const uint2 a = assign[rowg / p.D];
    const uint d = rowg % p.D;
    const float value = inkling_expert_row<NVFP4>(routed.blob[a.y], off.down_w, off.down_s, off.down_g,
                                                  acts + a.x * p.F, d, p.F, lane);
    if (lane == 0) partial[a.x * p.D + d] = weights[a.x] * value;
}

// NVFP4 down rows are short (F / 2 bytes, 576 at F = 1152), so one SIMD group
// per row leaves most lanes idle in the last pass. Here eight lanes share a
// row and a SIMD group covers four rows: every lane walks the same number of
// 8-byte chunks and the reduction takes three shuffles. Rows past the end
// still take part in the shuffles and write nothing.
constant constexpr uint kInklingDownLanesPerRow = 8;

static inline void inkling_grouped_down_nvfp4_quad(device const InklingRoutedBlobs& routed,
                                                   constant InklingExpertOffsets& off,
                                                   device const half* acts,
                                                   device const float* weights,
                                                   device float* partial,
                                                   device const uint2* assign,
                                                   constant InklingGroupedParams& p,
                                                   uint sgid, uint lane) {
    const uint row = sgid * (32u / kInklingDownLanesPerRow) + lane / kInklingDownLanesPerRow;
    const uint sub = lane % kInklingDownLanesPerRow;
    const bool valid = row < p.count * p.D;
    float acc = 0.0f;
    uint2 a = uint2(0u);
    uint d = 0u;
    device const uint8_t* base = routed.blob[0];
    if (valid) {
        a = assign[row / p.D];
        d = row % p.D;
        base = routed.blob[a.y];
        const uint N = p.F;
        const uint chunks = N / 16u;
        device const uint2* w = (device const uint2*)(base + off.down_w + d * (N / 2u));
        device const uint8_t* s = base + off.down_s + d * chunks;
        device const half* x = acts + a.x * p.F;
        for (uint c = sub; c < chunks; c += kInklingDownLanesPerRow) {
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
    }
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (valid && sub == 0u) {
        const float global = *(device const float*)(base + off.down_g);
        partial[a.x * p.D + d] = weights[a.x] * (acc * (global / kInklingNVFP4GlobalDivisor));
    }
}

kernel void inkling_expert_down_grouped_nvfp4_quad(
    device const InklingRoutedBlobs& routed [[buffer(0)]],
    constant InklingExpertOffsets& off [[buffer(1)]],
    device const half* acts [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device float* partial [[buffer(4)]],
    device const uint2* assign [[buffer(5)]],
    constant InklingGroupedParams& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    inkling_grouped_down_nvfp4_quad(routed, off, acts, weights, partial, assign, p, tg * sgs + sg, lane);
}

// NVFP4 gate/up with LANES lanes per weight row: a SIMD group covers
// 32 / LANES consecutive rows, i.e. (32 / LANES) / 2 gate/up pairs (gate rows
// are even). After the in-group reduction the gate lane fetches its up value
// from the next row group.
template <uint LANES>
static inline void inkling_grouped_gate_up_nvfp4_lanes(device const InklingRoutedBlobs& routed,
                                                       constant InklingExpertOffsets& off,
                                                       device const half* x,
                                                       device half* acts,
                                                       device const uint2* assign,
                                                       constant InklingGroupedParams& p,
                                                       uint sgid, uint lane) {
    const uint rowFlat = sgid * (32u / LANES) + lane / LANES;
    const uint sub = lane % LANES;
    const uint rowsPerAssign = 2u * p.F;
    const bool valid = rowFlat < p.count * rowsPerAssign;
    float acc = 0.0f;
    uint2 a = uint2(0u);
    uint row = 0u;
    device const uint8_t* base = routed.blob[0];
    if (valid) {
        a = assign[rowFlat / rowsPerAssign];
        row = rowFlat % rowsPerAssign;
        base = routed.blob[a.y];
        const uint N = p.D;
        const uint chunks = N / 16u;
        device const uint2* w = (device const uint2*)(base + off.gate_up_w + row * (N / 2u));
        device const uint8_t* s = base + off.gate_up_s + row * chunks;
        device const half* xr = x + (a.x / p.K) * p.D;
        for (uint c = sub; c < chunks; c += LANES) {
            const uint2 words = w[c];
            device const half4* xv = (device const half4*)(xr + c * 16u);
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
    }
    for (uint m = LANES / 2u; m > 0u; m >>= 1u) acc += simd_shuffle_xor(acc, ushort(m));
    const float upRaw = simd_shuffle_down(acc, ushort(LANES));
    if (valid && sub == 0u && (row & 1u) == 0u) {
        const float global = *(device const float*)(base + off.gate_up_g) / kInklingNVFP4GlobalDivisor;
        const float g = acc * global, u = upRaw * global;
        const float gc = inkling_tanh(g / p.gate_softcap) * p.gate_softcap;
        const float uc = inkling_tanh(u / p.up_softcap) * p.up_softcap;
        acts[a.x * p.F + row / 2u] = half(gc * inkling_sigmoid(g) * uc);
    }
}

#define INKLING_GATE_UP_LANES_KERNEL(LANES)                                                \
kernel void inkling_expert_gate_up_grouped_nvfp4_l##LANES(                                 \
    device const InklingRoutedBlobs& routed [[buffer(0)]],                                 \
    constant InklingExpertOffsets& off [[buffer(1)]],                                      \
    device const half* x [[buffer(2)]],                                                    \
    device half* acts [[buffer(3)]],                                                       \
    device const uint2* assign [[buffer(4)]],                                              \
    constant InklingGroupedParams& p [[buffer(5)]],                                        \
    uint tg [[threadgroup_position_in_grid]],                                              \
    uint sg [[simdgroup_index_in_threadgroup]],                                            \
    uint sgs [[simdgroups_per_threadgroup]],                                               \
    uint lane [[thread_index_in_simdgroup]]) {                                             \
    inkling_grouped_gate_up_nvfp4_lanes<LANES>(routed, off, x, acts, assign, p, tg * sgs + sg, lane); \
}
INKLING_GATE_UP_LANES_KERNEL(16)

#define INKLING_GROUPED_KERNELS(SUFFIX, NV)                                              \
kernel void inkling_expert_gate_up_grouped_##SUFFIX(                                     \
    device const InklingRoutedBlobs& routed [[buffer(0)]],                               \
    constant InklingExpertOffsets& off [[buffer(1)]],                                    \
    device const half* x [[buffer(2)]],                                                  \
    device half* acts [[buffer(3)]],                                                     \
    device const uint2* assign [[buffer(4)]],                                            \
    constant InklingGroupedParams& p [[buffer(5)]],                                      \
    uint tg [[threadgroup_position_in_grid]],                                            \
    uint sg [[simdgroup_index_in_threadgroup]],                                          \
    uint sgs [[simdgroups_per_threadgroup]],                                             \
    uint lane [[thread_index_in_simdgroup]]) {                                           \
    inkling_grouped_gate_up_body<NV>(routed, off, x, acts, assign, p, tg * sgs + sg, lane); \
}                                                                                        \
kernel void inkling_expert_down_grouped_##SUFFIX(                                        \
    device const InklingRoutedBlobs& routed [[buffer(0)]],                               \
    constant InklingExpertOffsets& off [[buffer(1)]],                                    \
    device const half* acts [[buffer(2)]],                                               \
    device const float* weights [[buffer(3)]],                                           \
    device float* partial [[buffer(4)]],                                                 \
    device const uint2* assign [[buffer(5)]],                                            \
    constant InklingGroupedParams& p [[buffer(6)]],                                      \
    uint tg [[threadgroup_position_in_grid]],                                            \
    uint sg [[simdgroup_index_in_threadgroup]],                                          \
    uint sgs [[simdgroups_per_threadgroup]],                                             \
    uint lane [[thread_index_in_simdgroup]]) {                                           \
    inkling_grouped_down_body<NV>(routed, off, acts, weights, partial, assign, p,        \
                                  tg * sgs + sg, lane);                                  \
}

// NVFP4 uses the gate/up and down kernels above, shaped for its short rows.
INKLING_GROUPED_KERNELS(mxfp8, false)

// out[t, d] = sum_k partial[t * K + k, d]
kernel void inkling_moe_reduce(
    device const float* partial [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& D [[buffer(2)]],
    constant uint& K [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= rows * D) return;
    const uint t = gid / D;
    const uint d = gid % D;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) acc += partial[(t * K + k) * D + d];
    out[gid] = acc;
}

// ----------------------------------------------------------------------------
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

// Embedding norm: FP16 lookup rows to FP32 hidden states, RMS-normalized
// with the BF16 `embed_norm` weight. One threadgroup per row.
kernel void inkling_rms_norm_half_to_f32(
    device const half* x [[buffer(0)]],
    device const bfloat* gamma [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& D [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[32];
    device const half* xr = x + row * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += tgs) ss += float(xr[i]) * float(xr[i]);
    const float inv = rsqrt(inkling_tg_sum(ss, scratch, sg, sgs, lane) / float(D) + eps);
    for (uint i = tid; i < D; i += tgs) out[row * D + i] = float(xr[i]) * inv * float(gamma[i]);
}
