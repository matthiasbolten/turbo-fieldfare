// Inkling 2 vision tower (mlx-lm PR #2086, e2b5bbd). The residual stream and
// every elementwise step run in float32; only the GEMM inputs are BF16, as the
// weights are. Shapes are parameters so the toy tower in the tests and the
// real one share every kernel; the head dimension is fixed at 64.
#include <metal_stdlib>
using namespace metal;

constant constexpr uint kInklingHeadDim = 64;
constant constexpr uint kInklingAttentionTile = 32;

// Patch i of the block-ordered sequence → its (row, col) in the patch grid:
// 2×2 blocks in raster order, then the four patches of each block.
inline uint2 inkling_grid_position(uint i, uint gridW, uint merge) {
    const uint blocksW = gridW / merge;
    const uint row = i / (merge * merge * blocksW) * merge + i / merge % merge;
    const uint col = i / (merge * merge) % blocksW * merge + i % merge;
    return uint2(row, col);
}

// Pixels (C, H, W) float32 → patches (P, p·p·C) BF16, values in row, column,
// channel order. The cast to BF16 is the reference's own.
kernel void inkling_vision_patchify(
    device const float* pixels [[buffer(0)]],
    device bfloat* patches     [[buffer(1)]],
    constant uint& height      [[buffer(2)]],
    constant uint& width       [[buffer(3)]],
    constant uint& patch       [[buffer(4)]],
    constant uint& merge       [[buffer(5)]],
    constant uint& channels    [[buffer(6)]],
    uint index [[thread_position_in_grid]]) {
    const uint gridH = height / patch, gridW = width / patch;
    const uint patchDim = patch * patch * channels;
    if (index >= gridH * gridW * patchDim) return;
    const uint i = index / patchDim;
    const uint e = index % patchDim;
    const uint c = e % channels;
    const uint px = e / channels % patch;
    const uint py = e / channels / patch;
    const uint2 rc = inkling_grid_position(i, gridW, merge);
    const uint y = rc.x * patch + py, x = rc.y * patch + px;
    patches[index] = bfloat(pixels[(c * height + y) * width + x]);
}

// Half-pixel centres, taps clamped to the table: (index, weight) for k = 0, 1.
inline float2 inkling_bilinear_tap(uint index, uint size, uint side, uint k) {
    const float src = (float(index) + 0.5f) * float(side) / float(size) - 0.5f;
    const float tap = floor(src) + float(k);
    const float weight = max(1.0f - abs(src - tap), 0.0f);
    const float clamped = clamp(tap, 0.0f, float(side - 1));
    return float2(clamped, weight);
}

// hidden rows 1… already hold the patch projection; adds the interpolated
// position table. Row 0 becomes class + class position.
kernel void inkling_vision_embed_finish(
    device float* hidden            [[buffer(0)]],
    device const bfloat* table      [[buffer(1)]],
    device const bfloat* cls        [[buffer(2)]],
    device const bfloat* clsPos     [[buffer(3)]],
    constant uint& gridH            [[buffer(4)]],
    constant uint& gridW            [[buffer(5)]],
    constant uint& merge            [[buffer(6)]],
    constant uint& side             [[buffer(7)]],
    constant uint& width            [[buffer(8)]],
    uint index [[thread_position_in_grid]]) {
    const uint rows = gridH * gridW + 1;
    if (index >= rows * width) return;
    const uint row = index / width;
    const uint e = index % width;
    if (row == 0) {
        hidden[e] = float(cls[e]) + float(clsPos[e]);
        return;
    }
    const uint2 rc = inkling_grid_position(row - 1, gridW, merge);
    float sum = 0.0f;
    for (uint a = 0; a < 2; ++a) {
        const float2 r = inkling_bilinear_tap(rc.x, gridH, side, a);
        for (uint b = 0; b < 2; ++b) {
            const float2 c = inkling_bilinear_tap(rc.y, gridW, side, b);
            const uint entry = uint(r.x) * side + uint(c.x);
            sum += float(table[entry * width + e]) * (r.y * c.y);
        }
    }
    hidden[index] += sum;
}

// One threadgroup per row; two passes over the row for mean and variance.
template <typename Out>
inline void inkling_layernorm_impl(
    device const float* input, device const bfloat* weight, device const bfloat* bias,
    device Out* output, uint width, float eps, uint row, uint tid, uint threads,
    threadgroup float* partial) {
    device const float* x = input + row * width;
    float sum = 0.0f;
    for (uint e = tid; e < width; e += threads) sum += x[e];
    partial[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = partial[0] / float(width);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float squares = 0.0f;
    for (uint e = tid; e < width; e += threads) {
        const float d = x[e] - mean;
        squares += d * d;
    }
    partial[tid] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float scale = rsqrt(partial[0] / float(width) + eps);
    // Every thread has read its elements; in-place output is safe from here.
    threadgroup_barrier(mem_flags::mem_device);
    device Out* y = output + row * width;
    for (uint e = tid; e < width; e += threads) {
        y[e] = Out((x[e] - mean) * scale * float(weight[e]) + float(bias[e]));
    }
}

kernel void inkling_vision_layernorm_f32(
    device const float* input   [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device const bfloat* bias   [[buffer(2)]],
    device float* output        [[buffer(3)]],
    constant uint& width        [[buffer(4)]],
    constant float& eps         [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[256];
    inkling_layernorm_impl(input, weight, bias, output, width, eps, row, tid, threads, partial);
}

kernel void inkling_vision_layernorm_bf16(
    device const float* input   [[buffer(0)]],
    device const bfloat* weight [[buffer(1)]],
    device const bfloat* bias   [[buffer(2)]],
    device bfloat* output       [[buffer(3)]],
    constant uint& width        [[buffer(4)]],
    constant float& eps         [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    threadgroup float partial[256];
    inkling_layernorm_impl(input, weight, bias, output, width, eps, row, tid, threads, partial);
}

// Adds the Q, K and V biases and rotates Q and K: the first half of a head
// turns with the column, the second with the row, adjacent values form a
// pair. CLS (row 0) sits at (0, 0); patches start at (1, 1).
kernel void inkling_vision_qkv_bias_rope(
    device float* q                [[buffer(0)]],
    device float* k                [[buffer(1)]],
    device float* v                [[buffer(2)]],
    device const bfloat* qBias     [[buffer(3)]],
    device const bfloat* kBias     [[buffer(4)]],
    device const bfloat* vBias     [[buffer(5)]],
    constant uint& rows            [[buffer(6)]],
    constant uint& heads           [[buffer(7)]],
    constant uint& gridW           [[buffer(8)]],
    constant uint& merge           [[buffer(9)]],
    constant float& theta          [[buffer(10)]],
    uint index [[thread_position_in_grid]]) {
    constexpr uint pairs = kInklingHeadDim / 2;
    if (index >= rows * heads * pairs) return;
    const uint pair = index % pairs;
    const uint row = index / pairs / heads;
    const uint width = heads * kInklingHeadDim;
    const uint e = (index / pairs) % heads * kInklingHeadDim + 2 * pair;
    const uint base = row * width + e;

    float position = 0.0f;
    if (row > 0) {
        const uint2 rc = inkling_grid_position(row - 1, gridW, merge);
        position = float(pair < pairs / 2 ? rc.y + 1 : rc.x + 1);
    }
    constexpr uint quarter = kInklingHeadDim / 4;
    const uint frequency = pair % quarter;
    const float invFreq = 1.0f / precise::pow(theta, float(2 * frequency) / float(2 * quarter));
    const float angle = position * invFreq;
    const float c = precise::cos(angle), s = precise::sin(angle);

    const float q0 = q[base] + float(qBias[e]), q1 = q[base + 1] + float(qBias[e + 1]);
    q[base] = q0 * c - q1 * s;
    q[base + 1] = q1 * c + q0 * s;
    const float k0 = k[base] + float(kBias[e]), k1 = k[base + 1] + float(kBias[e + 1]);
    k[base] = k0 * c - k1 * s;
    k[base + 1] = k1 * c + k0 * s;
    v[base] += float(vBias[e]);
    v[base + 1] += float(vBias[e + 1]);
}

// Full bidirectional attention, online softmax. One threadgroup of 32 threads
// per (query tile, head); each thread owns one query, the group shares each
// tile of 32 keys and values. Never materialises the score matrix.
kernel void inkling_vision_attention(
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
    constexpr uint D = kInklingHeadDim;
    constexpr uint T = kInklingAttentionTile;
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

// hidden += lambda · (branch + bias), per channel.
kernel void inkling_vision_scaled_residual(
    device float* hidden          [[buffer(0)]],
    device const float* branch    [[buffer(1)]],
    device const bfloat* bias     [[buffer(2)]],
    device const bfloat* lambda   [[buffer(3)]],
    constant uint& count          [[buffer(4)]],
    constant uint& width          [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    const uint e = index % width;
    hidden[index] += float(lambda[e]) * (branch[index] + float(bias[e]));
}

// erf for float32 after N. Juffa (max. error below 1 ulp on each branch);
// Metal's standard library has none. Checked against Double erf in the tests.
inline float inkling_erf(float a) {
    const float t = abs(a);
    const float s = a * a;
    float r;
    if (t > 0.927734375f) {
        r = fma(-1.72853470e-5f, t, 3.83197126e-4f);
        const float u = fma(-3.88396438e-3f, t, 2.42546219e-2f);
        r = fma(r, s, u);
        r = fma(r, t, -1.06777877e-1f);
        r = fma(r, t, -6.34846687e-1f);
        r = fma(r, t, -1.28717512e-1f);
        r = fma(r, t, -t);
        r = 1.0f - precise::exp(r);
        r = copysign(r, a);
    } else {
        r = -5.96761703e-4f;
        r = fma(r, s, 4.99119423e-3f);
        r = fma(r, s, -2.67681349e-2f);
        r = fma(r, s, 1.12819925e-1f);
        r = fma(r, s, -3.76125336e-1f);
        r = fma(r, s, 1.28379166e-1f);
        r = fma(r, a, a);
    }
    return r;
}

inline float inkling_gelu(float x) {
    return 0.5f * x * (1.0f + inkling_erf(x * 0.70710678118654752f));
}

kernel void inkling_vision_gelu_f32(
    device const float* input [[buffer(0)]],
    device float* output      [[buffer(1)]],
    constant uint& count      [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    output[index] = inkling_gelu(input[index]);
}

// output = BF16(gelu(input + bias)); a zero `hasBias` skips the bias.
kernel void inkling_vision_bias_gelu(
    device const float* input   [[buffer(0)]],
    device const bfloat* bias   [[buffer(1)]],
    device bfloat* output       [[buffer(2)]],
    constant uint& count        [[buffer(3)]],
    constant uint& width        [[buffer(4)]],
    constant uint& hasBias      [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    const float b = hasBias != 0 ? float(bias[index % width]) : 0.0f;
    output[index] = bfloat(inkling_gelu(input[index] + b));
}

kernel void inkling_vision_to_bf16(
    device const float* input [[buffer(0)]],
    device bfloat* output     [[buffer(1)]],
    constant uint& count      [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    output[index] = bfloat(input[index]);
}

#if defined(__HAVE_TENSOR__)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// output (M, N) float32 = activations (M, K) BF16 · weights (N, K)ᵀ BF16,
// accumulated in float32. The tiling is the Gemma tower's `mpp_vision_linear_bf16`;
// only the store keeps float32 instead of rounding to BF16.
kernel void inkling_vision_linear_bf16_f32(
    device bfloat* activations     [[buffer(0)]],
    device const bfloat* weights   [[buffer(1)]],
    device float* output           [[buffer(2)]],
    constant uint& M               [[buffer(3)]],
    constant uint& N               [[buffer(4)]],
    constant uint& K               [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid3 [[thread_position_in_threadgroup]],
    uint3 threads3 [[threads_per_threadgroup]]) {
    constexpr int tileM = 64;
    constexpr int tileN = 32;
    constexpr int tileK = 64;
    constexpr auto descriptor = matmul2d_descriptor(
        tileM, tileN, tileK, false, true, false);
    matmul2d<descriptor, execution_simdgroups<4>> operation;

    using device_bfloat_tensor = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
    using threadgroup_bfloat_tensor = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>;
    threadgroup bfloat weightTile[tileN * tileK];
    threadgroup_bfloat_tensor tileB(
        weightTile,
        dextents<int32_t, 2>(tileK, tileN),
        array<int32_t, 2>({1, tileK}));
    // The extent is the K that remains; MPP clips loads to it.
    device_bfloat_tensor firstA(
        activations,
        dextents<int32_t, 2>(min(int32_t(tileK), int32_t(K)), M),
        array<int32_t, 2>({1, int32_t(K)}));
    auto firstTileA = firstA.slice(0, int32_t(tgid.y) * tileM);
    auto accumulator = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    auto groupProduct = operation.get_destination_cooperative_tensor<
        decltype(firstTileA), decltype(tileB), float>();
    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        accumulator[element] = 0.0f;
    }

    const uint lid = lid3.x;
    const uint threads = threads3.x;
    for (uint group = 0; group < (K + tileK - 1u) / tileK; ++group) {
        for (int element = 0; element < groupProduct.get_capacity(); ++element) {
            groupProduct[element] = 0.0f;
        }
        for (uint linear = lid; linear < uint(tileN * tileK); linear += threads) {
            const uint localN = linear / uint(tileK);
            const uint localK = linear % uint(tileK);
            const uint globalN = tgid.x * uint(tileN) + localN;
            const uint globalK = group * uint(tileK) + localK;
            weightTile[linear] = globalN < N && globalK < K
                ? weights[globalN * K + globalK] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device_bfloat_tensor groupA(
            activations + group * uint(tileK),
            dextents<int32_t, 2>(
                min(int32_t(tileK), int32_t(K) - int32_t(group) * int32_t(tileK)), M),
            array<int32_t, 2>({1, int32_t(K)}));
        auto tileA = groupA.slice(0, int32_t(tgid.y) * tileM);
        operation.run(tileA, tileB, groupProduct);
        for (int element = 0; element < accumulator.get_capacity(); ++element) {
            accumulator[element] += groupProduct[element];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int element = 0; element < accumulator.get_capacity(); ++element) {
        if (!accumulator.is_valid_element(element)) continue;
        const auto position = accumulator.get_multidimensional_index(element);
        const uint globalN = tgid.x * uint(tileN) + uint(position[0]);
        const uint globalM = tgid.y * uint(tileM) + uint(position[1]);
        if (globalM < M && globalN < N) {
            output[globalM * N + globalN] = accumulator[element];
        }
    }
}
#endif
