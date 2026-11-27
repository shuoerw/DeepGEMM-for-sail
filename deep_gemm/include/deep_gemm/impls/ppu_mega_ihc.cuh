#pragma once

#include <hggc_bf16.h>
#include <hggc_runtime.h>
#include <cstdint>

namespace deep_gemm::ihc {

constexpr int kHidden = 4096;
constexpr int kStreams = 4;
constexpr int kGates = 2 * kStreams;
constexpr int kThreads = 128;
constexpr int kColumnsPerBlock = 512;
constexpr int kBlocksPerRow = kHidden / kColumnsPerBlock;
constexpr int kNormThreads = 512;
constexpr int kNormElements = kHidden / kNormThreads;
constexpr int kFeatures = kStreams * kHidden;
constexpr int kSplitSize = 512;
constexpr int kSplits = kFeatures / kSplitSize;
constexpr int kQuantGroup = 128;
constexpr int kMmaRows = 16;

enum class Phase { PostOE, GateMix, GateMixNorm, Mega, MmaDirectProject, MmaFinish, MmaFused };

struct Args {
    const __ppu_bfloat16* residual;
    const __ppu_bfloat16* previous_branch;
    const float* previous_post;
    const __ppu_bfloat16* oe[kStreams];
    const bool* oe_mask;
    const float* mixes;
    const float* scale;
    const float* base;
    __ppu_bfloat16* output;
    float* post;
    float pre_eps;
    float post_scale;
    const __ppu_bfloat16* norm_weight;
    __ppu_bfloat16* raw_output;
    float norm_eps;
    const float* fn;
    __ppu_bfloat16* new_residual;
    float* partials;
    int* completion;
    float gate_norm_eps;
    uint8_t* fp8_output;
    float* fp8_scales;
    int64_t fp8_scale_stride;
    const uint32_t* packed_fn;
};

} // namespace deep_gemm::ihc

#ifndef DG_IHC_ARGS_ONLY
#include <cutlass/barrier.h>

namespace deep_gemm::ihc {

__device__ __forceinline__ float sigmoid_gate(Args args, int row, int gate) {
    const float logit = fmaf(args.mixes[row * kGates + gate], args.scale[gate / kStreams], args.base[gate]);
    return 1.f / (1.f + expf(-logit));
}

__device__ void post_oe(Args args) {
    const int row = blockIdx.x / (kStreams * kBlocksPerRow);
    const int stream = blockIdx.x / kBlocksPerRow % kStreams;
    const int col_begin = (blockIdx.x % kBlocksPerRow) * kColumnsPerBlock + threadIdx.x;
    const int64_t row_offset = int64_t(row) * kHidden;
    const int64_t stream_offset = (int64_t(row) * kStreams + stream) * kHidden;
    const float previous_post = args.previous_post ? args.previous_post[row * kStreams + stream] : 0.f;
    const auto* oe = args.oe[stream];
    const bool mask_oe = args.oe_mask && args.oe_mask[row];

    #pragma unroll
    for (int i = 0; i < kColumnsPerBlock / kThreads; ++i) {
        const int col = col_begin + i * kThreads;
        __ppu_bfloat16 value = args.residual[stream_offset + col];
        if (args.previous_branch)
            value = __float2bfloat16_rn(fmaf(
                __bfloat162float(args.previous_branch[row_offset + col]), previous_post,
                __bfloat162float(value)));
        // Post and OE each round to BF16 at their own boundary. EKK adds
        // positive zero to a targeted but masked stream.
        if (oe)
            value = __float2bfloat16_rn(
                __bfloat162float(value) + (mask_oe ? 0.f : __bfloat162float(oe[row_offset + col])));
        args.output[stream_offset + col] = value;
    }
}

__device__ void gate_mix(Args args) {
    const int row = blockIdx.x / kBlocksPerRow;
    const int tile = blockIdx.x % kBlocksPerRow;
    const int col_begin = tile * kColumnsPerBlock + threadIdx.x;
    const int64_t row_offset = int64_t(row) * kHidden;
    const auto* residual = args.residual + row_offset * kStreams;
    __shared__ float pre[kStreams];

    const int gate = threadIdx.x;
    if (gate < kGates && (gate < kStreams || tile == 0)) {
        const float sigmoid = sigmoid_gate(args, row, gate);
        if (gate < kStreams)
            pre[gate] = sigmoid + args.pre_eps;
        else
            args.post[row * kStreams + gate - kStreams] = sigmoid * args.post_scale;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < kColumnsPerBlock / kThreads; ++i) {
        const int col = col_begin + i * kThreads;
        float mixed = __bfloat162float(residual[col]) * pre[0];
        #pragma unroll
        for (int stream = 1; stream < kStreams; ++stream)
            mixed = fmaf(__bfloat162float(residual[stream * kHidden + col]), pre[stream], mixed);
        args.output[row_offset + col] = __float2bfloat16_rn(mixed);
    }
}

struct alignas(16) Bf16x8 {
    __ppu_bfloat16 values[kNormElements];
};

template<bool Aligned = false>
__device__ __forceinline__ Bf16x8 load_bf16x8(const __ppu_bfloat16* ptr) {
    if (Aligned || reinterpret_cast<uintptr_t>(ptr) % alignof(Bf16x8) == 0)
        return *reinterpret_cast<const Bf16x8*>(ptr);
    Bf16x8 vector;
    #pragma unroll
    for (int i = 0; i < kNormElements; ++i)
        vector.values[i] = ptr[i];
    return vector;
}

template<bool Aligned = false>
__device__ __forceinline__ void store_bf16x8(__ppu_bfloat16* ptr, const Bf16x8& vector) {
    if (Aligned || reinterpret_cast<uintptr_t>(ptr) % alignof(Bf16x8) == 0) {
        *reinterpret_cast<Bf16x8*>(ptr) = vector;
    } else {
        #pragma unroll
        for (int i = 0; i < kNormElements; ++i)
            ptr[i] = vector.values[i];
    }
}

__device__ __forceinline__ void store_normalized(
        Args args, int row, int column, const Bf16x8& normalized) {
    const int64_t offset = int64_t(row) * kHidden + column;
    store_bf16x8(args.output + offset, normalized);
    if (!args.fp8_output)
        return;

    // Each half warp owns 128 consecutive rounded BF16 values.
    constexpr int kLanes = kQuantGroup / kNormElements;
    float values[kNormElements];
    float maximum = 0.f;
    #pragma unroll
    for (int i = 0; i < kNormElements; ++i) {
        values[i] = __bfloat162float(normalized.values[i]);
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
    #pragma unroll
    for (int shift = kLanes / 2; shift > 0; shift /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, shift, kLanes));

    // Match EKK's quant_row_fp8 with pow2=False, including its zero group.
    const float gain = maximum == 0.f ? 1.f : 448.f / maximum;
    if (column % kQuantGroup == 0)
        args.fp8_scales[row + (column / kQuantGroup) * args.fp8_scale_stride] = 1.f / gain;
    uint2 packed;
    packed.x = __hg_fp8x4_e4m3(make_float4(
        values[0] * gain, values[1] * gain, values[2] * gain, values[3] * gain)).__x;
    packed.y = __hg_fp8x4_e4m3(make_float4(
        values[4] * gain, values[5] * gain, values[6] * gain, values[7] * gain)).__x;
    *reinterpret_cast<uint2*>(args.fp8_output + offset) = packed;
}

template<int Width>
__device__ __forceinline__ float reduce_high_first(float value) {
    #pragma unroll
    for (int offset = Width / 2; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffffu, value, offset, Width);
    return value;
}

__device__ void gate_mix_norm(Args args) {
    constexpr int kWarpSize = 32;
    constexpr int kWarps = kNormThreads / kWarpSize;
    const int row = blockIdx.x;
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    const int column = threadIdx.x * kNormElements;
    const int64_t row_offset = int64_t(row) * kHidden;
    const auto* residual = args.residual + row_offset * kStreams + column;
    __shared__ float warp_sums[kWarps];
    __shared__ float inv_rms;

    // Make the four pre-gates available to each warp without a block barrier.
    const float gate = lane < kStreams ? sigmoid_gate(args, row, lane) + args.pre_eps : 0.f;
    float pre[kStreams];
    #pragma unroll
    for (int stream = 0; stream < kStreams; ++stream)
        pre[stream] = __shfl_sync(0xffffffffu, gate, stream);
    if (threadIdx.x >= kStreams && threadIdx.x < kGates)
        args.post[row * kStreams + lane - kStreams] = sigmoid_gate(args, row, lane) * args.post_scale;

    Bf16x8 input[kStreams];
    #pragma unroll
    for (int stream = 0; stream < kStreams; ++stream)
        input[stream] = load_bf16x8(residual + stream * kHidden);

    Bf16x8 rounded;
    float sqr_sum = 0.f;
    #pragma unroll
    for (int i = 0; i < kNormElements; ++i) {
        float mixed = __bfloat162float(input[0].values[i]) * pre[0];
        #pragma unroll
        for (int stream = 1; stream < kStreams; ++stream)
            mixed = fmaf(__bfloat162float(input[stream].values[i]), pre[stream], mixed);
        rounded.values[i] = __float2bfloat16_rn(mixed);
        const float value = __bfloat162float(rounded.values[i]);
        sqr_sum = fmaf(value, value, sqr_sum);
    }
    if (args.raw_output)
        store_bf16x8(args.raw_output + row_offset + column, rounded);

    // Match the H4096 EKK reduction: eight adjacent values per thread, then
    // descending shuffle distances within each warp and across warp sums.
    const float warp_sum = reduce_high_first<kWarpSize>(sqr_sum);
    if (lane == 0)
        warp_sums[warp] = warp_sum;
    __syncthreads();
    if (warp == 0) {
        const float sum = reduce_high_first<kWarps>(lane < kWarps ? warp_sums[lane] : 0.f);
        if (lane == 0)
            inv_rms = rsqrtf(sum / kHidden + args.norm_eps);
    }
    __syncthreads();

    const Bf16x8 weight = load_bf16x8(args.norm_weight + column);
    Bf16x8 normalized;
    #pragma unroll
    for (int i = 0; i < kNormElements; ++i) {
        const float value = __bfloat162float(rounded.values[i]) * inv_rms;
        normalized.values[i] = __float2bfloat16_rn(value * __bfloat162float(weight.values[i]));
    }
    store_normalized(args, row, column, normalized);
}

__device__ __forceinline__ float round_tf32(float value) {
    auto bits = __float_as_uint(value);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits = (bits + 0x1000u) & ~0x1fffu;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float update_residual(
        Args args, int row, int stream, int col, int feature) {
    const int64_t row_offset = int64_t(row) * kHidden;
    const int64_t feature_offset = int64_t(row) * kFeatures;
    const float post = args.previous_post ? args.previous_post[row * kStreams + stream] : 0.f;
    const auto* oe = args.oe[stream];
    const bool mask_oe = args.oe_mask && args.oe_mask[row];
    __ppu_bfloat16 rounded = args.residual[feature_offset + feature];
    if (args.previous_branch)
        rounded = __float2bfloat16_rn(fmaf(
            __bfloat162float(args.previous_branch[row_offset + col]), post,
            __bfloat162float(rounded)));
    if (oe)
        rounded = __float2bfloat16_rn(
            __bfloat162float(rounded) + (mask_oe ? 0.f : __bfloat162float(oe[row_offset + col])));
    args.new_residual[feature_offset + feature] = rounded;
    return __bfloat162float(rounded);
}

__device__ void project_split(Args args, int row, int split, float* warp_partials) {
    constexpr int kWarps = kThreads / 32;
    const int thread = threadIdx.x;
    const int stream = split / (kHidden / kSplitSize);
    float partial[kGates + 1] = {};

    #pragma unroll
    for (int i = 0; i < kSplitSize / kThreads; ++i) {
        const int feature = split * kSplitSize + i * kThreads + thread;
        const int col = feature % kHidden;
        const float value = update_residual(args, row, stream, col, feature);
        #pragma unroll
        for (int gate = 0; gate < kGates; ++gate)
            partial[gate] = fmaf(value, round_tf32(args.fn[gate * kFeatures + feature]), partial[gate]);
        partial[kGates] = fmaf(value, value, partial[kGates]);
    }

    #pragma unroll
    for (int gate = 0; gate <= kGates; ++gate) {
        const float sum = reduce_high_first<32>(partial[gate]);
        if (thread % 32 == 0)
            warp_partials[gate * kWarps + thread / 32] = sum;
    }
    __syncthreads();
    if (thread <= kGates) {
        float sum = 0.f;
        #pragma unroll
        for (int warp = 0; warp < kWarps; ++warp)
            sum += warp_partials[thread * kWarps + warp];
        args.partials[(int64_t(row) * kSplits + split) * (kGates + 1) + thread] = sum;
    }
}

template<int Splits, int Threads = kThreads, bool StagePartials = false, bool Aligned = false>
__device__ void finish_mega(Args args, int row) {
    constexpr int kPositions = kNormThreads / Threads;
    constexpr int kWarps = Threads / 32;
    const int thread = threadIdx.x;
    const int lane = thread % 32;
    const int warp = thread / 32;
    const int64_t row_offset = int64_t(row) * kHidden;
    const auto* residual = args.new_residual + row_offset * kStreams;
    __shared__ float coefficients[kGates + 1];
    __shared__ float pre[kStreams];
    __shared__ float warp_sums[kNormThreads / 32];
    __shared__ float inv_rms;

    const float* partials = args.partials + int64_t(row) * Splits * (kGates + 1);
    __shared__ float cached[StagePartials ? Splits * (kGates + 1) : 1];
    if constexpr (StagePartials) {
        // Fetch consecutive coefficients together, then sum each gate in split order.
        for (int i = thread; i < Splits * (kGates + 1); i += Threads)
            cached[i] = partials[i];
        __syncthreads();
        partials = cached;
    }
    if (thread <= kGates) {
        float sum = 0.f;
        #pragma unroll
        for (int split = 0; split < Splits; ++split)
            sum += partials[split * (kGates + 1) + thread];
        coefficients[thread] = sum;
    }
    __syncthreads();
    if (thread < kGates) {
        const float rms = rsqrtf(coefficients[kGates] / kFeatures + args.gate_norm_eps);
        const float logit = fmaf(coefficients[thread] * rms, args.scale[thread / kStreams], args.base[thread]);
        const float sigmoid = 1.f / (1.f + expf(-logit));
        if (thread < kStreams)
            pre[thread] = sigmoid + args.pre_eps;
        else
            args.post[row * kStreams + thread - kStreams] = sigmoid * args.post_scale;
    }
    __syncthreads();

    Bf16x8 rounded[kPositions];
    #pragma unroll
    for (int tile = 0; tile < kPositions; ++tile) {
        const int column = (tile * Threads + thread) * kNormElements;
        Bf16x8 input[kStreams];
        #pragma unroll
        for (int stream = 0; stream < kStreams; ++stream)
            input[stream] = load_bf16x8<Aligned>(residual + stream * kHidden + column);
        float sqr_sum = 0.f;
        #pragma unroll
        for (int i = 0; i < kNormElements; ++i) {
            float mixed = __bfloat162float(input[0].values[i]) * pre[0];
            #pragma unroll
            for (int stream = 1; stream < kStreams; ++stream)
                mixed = fmaf(__bfloat162float(input[stream].values[i]), pre[stream], mixed);
            rounded[tile].values[i] = __float2bfloat16_rn(mixed);
            const float value = __bfloat162float(rounded[tile].values[i]);
            sqr_sum = fmaf(value, value, sqr_sum);
        }
        if (args.raw_output)
            store_bf16x8(args.raw_output + row_offset + column, rounded[tile]);
        if (args.norm_weight) {
            const float warp_sum = reduce_high_first<32>(sqr_sum);
            if (lane == 0)
                warp_sums[tile * kWarps + warp] = warp_sum;
        }
    }
    if (args.norm_weight) {
        __syncthreads();
        if (warp == 0) {
            constexpr int kNormWarps = kNormThreads / 32;
            const float sum = reduce_high_first<kNormWarps>(lane < kNormWarps ? warp_sums[lane] : 0.f);
            if (lane == 0)
                inv_rms = rsqrtf(sum / kHidden + args.norm_eps);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int tile = 0; tile < kPositions; ++tile) {
        const int column = (tile * Threads + thread) * kNormElements;
        if (args.norm_weight) {
            const Bf16x8 weight = load_bf16x8<Aligned>(args.norm_weight + column);
            #pragma unroll
            for (int i = 0; i < kNormElements; ++i) {
                const float value = __bfloat162float(rounded[tile].values[i]) * inv_rms;
                rounded[tile].values[i] = __float2bfloat16_rn(value * __bfloat162float(weight.values[i]));
            }
        }
        store_normalized(args, row, column, rounded[tile]);
    }
}

__device__ void mega(Args args) {
    const int split = blockIdx.x % kSplits;
    const int row = blockIdx.x / kSplits;
    const int thread = threadIdx.x;
    __shared__ float warp_partials[(kGates + 1) * (kThreads / 32)];
    __shared__ bool last;
    project_split(args, row, split, warp_partials);

    // Publish the scratch writes with the same release/acquire barrier used by
    // Mega mHC. A separate ticket elects a single consumer after publication.
    // Earlier blocks exit, so forward progress does not require concurrent residency.
    cutlass::Barrier::arrive_inc(args.completion, thread, 2 * row, 1);
    if (thread == 0)
        last = atomicAdd(args.completion + 2 * row + 1, 1) == kSplits - 1;
    __syncthreads();
    if (!last)
        return;
    cutlass::Barrier::wait_eq(args.completion, thread, 2 * row, kSplits);
    finish_mega<kSplits>(args, row);

    __syncthreads();
    if (thread == 0) {
        atomicExch(args.completion + 2 * row, 0);
        atomicExch(args.completion + 2 * row + 1, 0);
    }
}

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
__device__ __forceinline__ void mma_m16n8(
        float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "ppu.tc02.mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Each group of 128 threads stages one K split and computes its gate and RMS partials.
template<int SplitSize, int Teams = 1>
__device__ void project_direct(Args args, int first_row, int split) {
    constexpr int Warps = kThreads / 32;
    constexpr int WarpFeatures = SplitSize / Warps;
    constexpr int Splits = kFeatures / SplitSize;
    const int team = threadIdx.x / kThreads;
    const int thread = threadIdx.x % kThreads;
    const int warp = thread / 32;
    const int lane = thread % 32;
    const int frac = lane % 4;
    const int row0 = first_row + lane / 4;
    const int row1 = row0 + 8;
    const int base = split * SplitSize + warp * WarpFeatures;
    const int stream = base / kHidden;
    constexpr int vectors_per_split = SplitSize / kNormElements;
    __shared__ Bf16x8 updated[Teams][kMmaRows][vectors_per_split];
    __shared__ float team_partials[Teams][Warps][kMmaRows][kGates + 1];
    auto& tile = updated[team];
    auto& warp_partials = team_partials[team];
    const int split_base = split * SplitSize;
    const auto* oe = args.oe[stream];

    // Write each updated BF16 vector once. Reuse it on chip as the MMA
    // operand and for the sum of squares, with the original rounding points.
    #pragma unroll
    for (int i = thread; i < kMmaRows * vectors_per_split; i += kThreads) {
        const int row = first_row + i / vectors_per_split;
        const int vector = i % vectors_per_split;
        const int offset = vector * kNormElements;
        const int64_t residual_offset = int64_t(row) * kFeatures + split_base + offset;
        const int64_t branch_offset = int64_t(row) * kHidden + split_base % kHidden + offset;
        auto value = load_bf16x8<(Teams == 2)>(args.residual + residual_offset);
        if (args.previous_branch) {
            const auto previous = load_bf16x8<(Teams == 2)>(args.previous_branch + branch_offset);
            const float post = args.previous_post[row * kStreams + stream];
            #pragma unroll
            for (int j = 0; j < kNormElements; ++j)
                value.values[j] = __float2bfloat16_rn(fmaf(__bfloat162float(previous.values[j]),
                                                          post, __bfloat162float(value.values[j])));
        }
        if (oe) {
            const bool masked = args.oe_mask && args.oe_mask[row];
            const auto contribution = load_bf16x8<(Teams == 2)>(oe + branch_offset);
            #pragma unroll
            for (int j = 0; j < kNormElements; ++j)
                value.values[j] = __float2bfloat16_rn(__bfloat162float(value.values[j]) +
                    (masked ? 0.f : __bfloat162float(contribution.values[j])));
        }
        store_bf16x8<(Teams == 2)>(args.new_residual + residual_offset, value);
        tile[row - first_row][vector] = value;
    }
    __syncthreads();
    const auto* matrix_weights = reinterpret_cast<const uint2*>(args.packed_fn) + (base / 8) * 32 + lane;
    float out0[4] = {}, out1[4] = {};
    float sq0 = 0.f, sq1 = 0.f;
    #pragma unroll
    for (int i = 0; i < WarpFeatures; i += 8) {
        const auto weights = matrix_weights[(i / 8) * 32];
        const int vector = (warp * WarpFeatures + i) / kNormElements;
        const auto* low = tile[row0 - first_row][vector].values;
        const auto* high = tile[row1 - first_row][vector].values;
        const auto a0 = __float_as_uint(__bfloat162float(low[frac]));
        const auto a1 = __float_as_uint(__bfloat162float(high[frac]));
        const auto a2 = __float_as_uint(__bfloat162float(low[frac + 4]));
        const auto a3 = __float_as_uint(__bfloat162float(high[frac + 4]));
        if ((i / 8) % 2 == 0)
            mma_m16n8(out0, a0, a1, a2, a3, weights.x, weights.y);
        else
            mma_m16n8(out1, a0, a1, a2, a3, weights.x, weights.y);
        const auto f0 = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(low)[frac]);
        const auto f1 = __bfloat1622float2(reinterpret_cast<const __ppu_bfloat162*>(high)[frac]);
        sq0 = fmaf(f0.x, f0.x, sq0);
        sq1 = fmaf(f1.x, f1.x, sq1);
        sq0 = fmaf(f0.y, f0.y, sq0);
        sq1 = fmaf(f1.y, f1.y, sq1);
    }

    const int row = lane / 4;
    warp_partials[warp][row][2 * frac] = out0[0] + out1[0];
    warp_partials[warp][row][2 * frac + 1] = out0[1] + out1[1];
    warp_partials[warp][row + 8][2 * frac] = out0[2] + out1[2];
    warp_partials[warp][row + 8][2 * frac + 1] = out0[3] + out1[3];
    sq0 = reduce_high_first<4>(sq0);
    sq1 = reduce_high_first<4>(sq1);
    if (frac == 0) {
        warp_partials[warp][row][kGates] = sq0;
        warp_partials[warp][row + 8][kGates] = sq1;
    }
    __syncthreads();

    for (int i = thread; i < kMmaRows * (kGates + 1); i += kThreads) {
        const int r = i / (kGates + 1);
        const int c = i % (kGates + 1);
        float sum = 0.f;
        #pragma unroll
        for (int w = 0; w < Warps; ++w)
            sum += warp_partials[w][r][c];
        args.partials[(int64_t(first_row + r) * Splits + split) * (kGates + 1) + c] = sum;
    }
}

#endif

template<int SplitSize>
__device__ void mma_direct_project(Args args) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    constexpr int Splits = kFeatures / SplitSize;
    project_direct<SplitSize>(args, (blockIdx.x / Splits) * kMmaRows, blockIdx.x % Splits);
#endif
}

template<int SplitSize>
__device__ void mma_finish(Args args) {
    finish_mega<kFeatures / SplitSize, kNormThreads, true>(args, blockIdx.x);
}

template<int SplitSize>
__device__ void mma_fused(Args args) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    constexpr int teams = 2;
    constexpr int splits = kFeatures / SplitSize;
    constexpr int producers = splits / teams;
    static_assert(producers >= kMmaRows && splits % teams == 0);
    const int local = blockIdx.x % producers;
    const int tile = blockIdx.x / producers;
    const int first_row = tile * kMmaRows;
    project_direct<SplitSize, teams>(args, first_row, local * teams + threadIdx.x / kThreads);

    // The cooperative launch guarantees residency for every contributor.
    // Only this tile's producers have to publish before its rows can finish.
    int* counters = args.completion + 2 * tile;
    cutlass::Barrier::arrive_inc(counters, threadIdx.x, 0, 1);
    if (local >= kMmaRows)
        return;
    cutlass::Barrier::wait_eq(counters, threadIdx.x, 0, producers);
    finish_mega<splits, teams * kThreads, true, true>(args, first_row + local);
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(counters + 1, 1) == kMmaRows - 1) {
        atomicExch(counters, 0);
        atomicExch(counters + 1, 0);
    }
#endif
}

} // namespace deep_gemm::ihc
#endif
