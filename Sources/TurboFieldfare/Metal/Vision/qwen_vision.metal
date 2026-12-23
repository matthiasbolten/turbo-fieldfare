// Qwen 3.6 vision tower (Transformers 5.24.1 `Qwen3VLVisionModel`, the
// checkpoint's `vision_config`). The residual stream and every elementwise
// step run in float32; the patch embedding takes float32 pixels and float32
// folded weights; every other linear layer takes BF16 inputs, as the weights
// are (docs/QWEN36_VISION_PLAN.md, phase 0). LayerNorm, the BF16 linear layer
// and the erf GELU of the merger are the Inkling tower's kernels.
//
// Geometry comes from tables the host computes: which grid cell each patch
// of the sequence reads, the four position-table taps it adds, and the row
// and column its rotary embedding turns with. Shapes are parameters so the
// toy tower in the tests and the real one share every kernel; the head
// dimension is fixed at 72.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kQwenHeadDim = 72;
constant constexpr uint kQwenRotaryPairs = kQwenHeadDim / 2;       // 36: i pairs with i + 36
constant constexpr uint kQwenRotaryFrequencies = kQwenRotaryPairs / 2;  // 18 per axis
constant constexpr uint kQwenAttentionTile = 32;
constant constexpr uint kQwenGemmTile = 16;

// weight BF16 → folded (O, py·px·C) float32. The weight is (O, T, py, px, C),
// or (O, C, T, py, px) when `channelsFirst` (C, else 0) is set. The T temporal
// slices added in float32, in order. A still image repeats its frame, so the
// Conv3d over T equal frames is one Conv2d with the summed slices.
kernel void qwen_vision_fold_patch_weight(
    device const bfloat* weight [[buffer(0)]],
    device float* folded        [[buffer(1)]],
    constant uint& outputs      [[buffer(2)]],
    constant uint& frames       [[buffer(3)]],
    constant uint& patchDim     [[buffer(4)]],
    constant uint& channelsFirst [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= outputs * patchDim) return;
    const uint o = index / patchDim, k = index % patchDim;
    float sum = 0.0f;
    for (uint t = 0; t < frames; ++t) {
        uint at = t * patchDim + k;
        if (channelsFirst > 0) {
            at = (k % channelsFirst * frames + t) * (patchDim / channelsFirst) + k / channelsFirst;
        }
        sum += float(weight[o * frames * patchDim + at]);
    }
    folded[index] = sum;
}

// hidden (M, D) float32 = patches · foldedᵀ + bias, the patches read straight
// from the pixels (C, H, W) float32: row n of the sequence is the patch at
// grid cell gather[n] = (row, col), its values in (py, px, c) order, which is
// the order of the folded weight. 16×16 output tiles, K in steps of 16.
kernel void qwen_vision_patch_embed(
    device const float* pixels   [[buffer(0)]],
    device const uint2* gather   [[buffer(1)]],
    device const float* folded   [[buffer(2)]],
    device const bfloat* bias    [[buffer(3)]],
    device float* hidden         [[buffer(4)]],
    constant uint& M             [[buffer(5)]],
    constant uint& D             [[buffer(6)]],
    constant uint& height        [[buffer(7)]],
    constant uint& width         [[buffer(8)]],
    constant uint& patch         [[buffer(9)]],
    constant uint& channels      [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
    constexpr uint T = kQwenGemmTile;
    threadgroup float aTile[T][T + 1];
    threadgroup float bTile[T][T + 1];
    const uint K = patch * patch * channels;
    const uint m = group.y * T + tid.y;
    const uint n = group.x * T + tid.x;
    const uint bRow = group.x * T + tid.y;
    uint2 cell = uint2(0, 0);
    if (m < M) cell = gather[m];
    float acc = 0.0f;
    for (uint k0 = 0; k0 < K; k0 += T) {
        const uint ka = k0 + tid.x;
        float a = 0.0f;
        if (m < M && ka < K) {
            const uint c = ka % channels;
            const uint px = ka / channels % patch;
            const uint py = ka / channels / patch;
            const uint y = cell.x * patch + py, x = cell.y * patch + px;
            a = pixels[(c * height + y) * width + x];
        }
        aTile[tid.y][tid.x] = a;
        bTile[tid.y][tid.x] = (bRow < D && ka < K) ? folded[bRow * K + ka] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < T; ++kk) {
            acc = fma(aTile[tid.y][kk], bTile[tid.x][kk], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m < M && n < D) hidden[m * D + n] = acc + float(bias[n]);
}

// hidden (M, D) += Σ weight · table[index] over the four taps of each patch,
// in tap order (row floor/col floor, floor/ceil, ceil/floor, ceil/ceil).
kernel void qwen_vision_add_position(
    device float* hidden          [[buffer(0)]],
    device const bfloat* table    [[buffer(1)]],
    device const uint4* tapIndex  [[buffer(2)]],
    device const float4* tapWeight [[buffer(3)]],
    constant uint& M              [[buffer(4)]],
    constant uint& D              [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= M * D) return;
    const uint row = index / D, e = index % D;
    const uint4 i = tapIndex[row];
    const float4 w = tapWeight[row];
    float sum = float(table[i.x * D + e]) * w.x;
    sum += float(table[i.y * D + e]) * w.y;
    sum += float(table[i.z * D + e]) * w.z;
    sum += float(table[i.w * D + e]) * w.w;
    hidden[index] += sum;
}

// qkv (M, 3·D) float32 without bias → q, k, v (M, D) float32 with the bias
// added; q and k rotated. Rotate-half pairs: element i of a head turns with
// element i + 36. Pairs 0–17 turn with the patch row, 18–35 with its column,
// both with θ^(−2j/36), j = pair mod 18; positions start at zero.
kernel void qwen_vision_qkv_rope(
    device const float* qkv       [[buffer(0)]],
    device const bfloat* bias     [[buffer(1)]],
    device const float2* position [[buffer(2)]],
    device float* q               [[buffer(3)]],
    device float* k               [[buffer(4)]],
    device float* v               [[buffer(5)]],
    constant uint& M              [[buffer(6)]],
    constant uint& heads          [[buffer(7)]],
    constant float& theta         [[buffer(8)]],
    uint index [[thread_position_in_grid]]) {
    constexpr uint P = kQwenRotaryPairs;
    if (index >= M * heads * P) return;
    const uint pair = index % P;
    const uint head = index / P % heads;
    const uint row = index / P / heads;
    const uint D = heads * kQwenHeadDim;
    const uint e0 = head * kQwenHeadDim + pair, e1 = e0 + P;
    const uint in = row * 3 * D, out = row * D;

    const float2 rc = position[row];
    const float pos = pair < kQwenRotaryFrequencies ? rc.x : rc.y;
    const uint j = pair % kQwenRotaryFrequencies;
    const float invFreq = 1.0f / precise::pow(theta, float(2 * j) / float(P));
    const float angle = pos * invFreq;
    const float c = precise::cos(angle), s = precise::sin(angle);

    const float q0 = qkv[in + e0] + float(bias[e0]);
    const float q1 = qkv[in + e1] + float(bias[e1]);
    q[out + e0] = q0 * c - q1 * s;
    q[out + e1] = q1 * c + q0 * s;
    const float k0 = qkv[in + D + e0] + float(bias[D + e0]);
    const float k1 = qkv[in + D + e1] + float(bias[D + e1]);
    k[out + e0] = k0 * c - k1 * s;
    k[out + e1] = k1 * c + k0 * s;
    v[out + e0] = qkv[in + 2 * D + e0] + float(bias[2 * D + e0]);
    v[out + e1] = qkv[in + 2 * D + e1] + float(bias[2 * D + e1]);
}

// Full bidirectional attention within one image, online softmax: the
// Inkling kernel with a head of 72. One threadgroup of 32 threads per
// (query tile, head); each thread owns one query.
kernel void qwen_vision_attention(
    device const float* q    [[buffer(0)]],
    device const float* k    [[buffer(1)]],
    device const float* v    [[buffer(2)]],
    device bfloat* output    [[buffer(3)]],
    constant uint& rows      [[buffer(4)]],
    constant uint& heads     [[buffer(5)]],
    constant float& scale    [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]]) {
    const uint tid = tid2.x;
    constexpr uint D = kQwenHeadDim;
    constexpr uint T = kQwenAttentionTile;
    threadgroup float kTile[T * D];
    threadgroup float vTile[T * D];
    const uint head = group.y;
    const uint query = group.x * T + tid;
    const uint width = heads * D;
    const bool active = query < rows;

    float qv[D];
    float acc[D];
    for (uint d = 0; d < D; ++d) {
        qv[d] = active ? q[query * width + head * D + d] * scale : 0.0f;
        acc[d] = 0.0f;
    }
    float runningMax = -INFINITY;
    float runningSum = 0.0f;

    for (uint start = 0; start < rows; start += T) {
        for (uint i = tid; i < T * D; i += T) {
            const uint key = start + i / D;
            const uint d = i % D;
            const bool valid = key < rows;
            kTile[i] = valid ? k[key * width + head * D + d] : 0.0f;
            vTile[i] = valid ? v[key * width + head * D + d] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint count = min(T, rows - start);
        float scores[T];
        float tileMax = -INFINITY;
        for (uint j = 0; j < count; ++j) {
            float dot = 0.0f;
            for (uint d = 0; d < D; ++d) dot = fma(qv[d], kTile[j * D + d], dot);
            scores[j] = dot;
            tileMax = max(tileMax, dot);
        }
        const float newMax = max(runningMax, tileMax);
        const float correction = precise::exp(runningMax - newMax);
        runningSum *= correction;
        for (uint d = 0; d < D; ++d) acc[d] *= correction;
        for (uint j = 0; j < count; ++j) {
            const float p = precise::exp(scores[j] - newMax);
            runningSum += p;
            for (uint d = 0; d < D; ++d) acc[d] = fma(p, vTile[j * D + d], acc[d]);
        }
        runningMax = newMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) return;
    const float inverse = 1.0f / runningSum;
    for (uint d = 0; d < D; ++d) {
        output[query * width + head * D + d] = bfloat(acc[d] * inverse);
    }
}

// hidden += branch + bias: the residual, unscaled.
kernel void qwen_vision_bias_residual(
    device float* hidden          [[buffer(0)]],
    device const float* branch    [[buffer(1)]],
    device const bfloat* bias     [[buffer(2)]],
    constant uint& count          [[buffer(3)]],
    constant uint& width          [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    hidden[index] += branch[index] + float(bias[index % width]);
}

// values += bias, in place.
kernel void qwen_vision_add_bias(
    device float* values          [[buffer(0)]],
    device const bfloat* bias     [[buffer(1)]],
    constant uint& count          [[buffer(2)]],
    constant uint& width          [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    values[index] += float(bias[index % width]);
}

// PyTorch's gelu(approximate='tanh'), as `gelu_pytorch_tanh`.
inline float qwen_gelu_tanh(float x) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + precise::tanh(inner));
}

// output = BF16(gelu_tanh(input + bias)).
kernel void qwen_vision_bias_gelu_tanh(
    device const float* input   [[buffer(0)]],
    device const bfloat* bias   [[buffer(1)]],
    device bfloat* output       [[buffer(2)]],
    constant uint& count        [[buffer(3)]],
    constant uint& width        [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    output[index] = bfloat(qwen_gelu_tanh(input[index] + float(bias[index % width])));
}
