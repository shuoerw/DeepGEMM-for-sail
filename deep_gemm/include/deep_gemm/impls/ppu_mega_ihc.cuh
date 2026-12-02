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
constexpr int kProjectionSplit = 1024;
constexpr int kProjectionSplits = kFeatures / kProjectionSplit;
constexpr int kQuantGroup = 128;
constexpr int kMmaRows = 16;
constexpr int kProjectionThreads = 256;
constexpr int kStreamedRows = 4;
constexpr int kStreamedVectors = 8;
constexpr int kStreamedStages = 2;

constexpr int row_projection_tile(int tokens) {
    return tokens == 128 ? 2 : 1;
}

struct alignas(16) Bf16x8 {
    __ppu_bfloat16 values[kNormElements];
};

enum class Phase { PostOE, GateMix, GateMixNorm, MmaTile, MmaFused, MmaRow, MmaRowStreamed };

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
    int tokens;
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
        // A masked OE stream still adds positive zero after the post rounds to BF16.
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

    // Cap the gain at the largest finite BF16 value.
    const float gain = maximum == 0.f ? 1.f : fminf(448.f / maximum, 0x1.fep127f);
    if (column % kQuantGroup == 0)
        args.fp8_scales[row + (column / kQuantGroup) * args.fp8_scale_stride] = gain == 0x1.fep127f ? 2.950260155626326e-39f : 1.f / gain;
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

    // Reduce eight adjacent values per lane, then sum lanes and warps high-first.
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

template<int Threads, bool Aligned = false, int Groups = 1>
__device__ void finish_row(const Args& args, int row, const __ppu_bfloat16* residual, const float* partials) {
    constexpr int kPositions = kNormThreads / Threads;
    constexpr int kWarps = Threads / 32;
    const int thread = threadIdx.x % Threads;
    const int group = threadIdx.x / Threads;
    const int lane = thread % 32;
    const int warp = thread / 32;
    const int64_t row_offset = int64_t(row) * kHidden;
    __shared__ float pre_storage[Groups][kStreams];
    __shared__ float sum_storage[Groups][kNormThreads / 32];
    __shared__ float norm_storage[Groups];
    auto* pre = pre_storage[group];
    auto* warp_sums = sum_storage[group];
    auto& inv_rms = norm_storage[group];
    if (warp == 0) {
        float sum = 0.f;
        if (lane <= kGates) {
            #pragma unroll
            for (int split = 0; split < kProjectionSplits; ++split)
                sum += partials[split * (kGates + 1) + lane];
        }
        float squares = __shfl_sync(0xffffffffu, sum, kGates);
        if (lane < kGates) {
            float rms = rsqrtf(squares / kFeatures + args.gate_norm_eps);
            float logit = fmaf(sum * rms, args.scale[lane / kStreams], args.base[lane]);
            float gate = 1.f / (1.f + expf(-logit));
            if (lane < kStreams) pre[lane] = gate + args.pre_eps;
            else args.post[row * kStreams + lane - kStreams] = gate * args.post_scale;
        }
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

template<int Threads, bool Aligned = false>
__device__ void finish_mega(Args args, int row) {
    constexpr int partial_count = kProjectionSplits * (kGates + 1);
    __shared__ float partials[partial_count];
    for (int i = threadIdx.x; i < partial_count; i += Threads)
        partials[i] = args.partials[int64_t(row) * partial_count + i];
    __syncthreads();
    finish_row<Threads, Aligned>(args, row, args.new_residual + int64_t(row) * kFeatures, partials);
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

__device__ __forceinline__ uint32_t tf32_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    return (bits & 0x7f800000u) == 0x7f800000u ? bits : (bits + 0x1000u) & ~0x1fffu;
}

// Each lane consumes columns k and k+4 of two token rows for an m16n8k8 MMA.
struct alignas(16) ProjectionRowFragment {
    __ppu_bfloat162 pairs[4];
};

__device__ __forceinline__ void apply_branch(Bf16x8& residual, const Bf16x8& branch, float gate) {
    #pragma unroll
    for (int i = 0; i < kNormElements; ++i)
        residual.values[i] = __float2bfloat16_rn(fmaf(
            __bfloat162float(branch.values[i]), gate, __bfloat162float(residual.values[i])));
}

__device__ __forceinline__ void apply_oe(Bf16x8& residual, const Bf16x8& oe, bool masked) {
    #pragma unroll
    for (int i = 0; i < kNormElements; ++i)
        residual.values[i] = __float2bfloat16_rn(
            __bfloat162float(residual.values[i]) + (masked ? 0.f : __bfloat162float(oe.values[i])));
}

__device__ __forceinline__ ProjectionRowFragment projection_fragment(const Bf16x8& value) {
    ProjectionRowFragment fragment;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        fragment.pairs[i] = __halves2bfloat162(value.values[i], value.values[i + 4]);
    return fragment;
}

template<bool Aligned>
__device__ __forceinline__ Bf16x8 update_residual(const Args& args, int row, int stream, int column, const __ppu_bfloat16* oe) {
    const int64_t residual_offset = (int64_t(row) * kStreams + stream) * kHidden + column;
    const int64_t branch_offset = int64_t(row) * kHidden + column;
    auto value = load_bf16x8<Aligned>(args.residual + residual_offset);
    if (args.previous_branch) {
        const auto previous = load_bf16x8<Aligned>(args.previous_branch + branch_offset);
        const float post = args.previous_post[row * kStreams + stream];
        apply_branch(value, previous, post);
    }
    if (oe) {
        const bool masked = args.oe_mask && args.oe_mask[row];
        const auto contribution = load_bf16x8<Aligned>(oe + branch_offset);
        apply_oe(value, contribution, masked);
    }
    store_bf16x8<Aligned>(args.new_residual + residual_offset, value);
    return value;
}

template<bool Aligned>
__device__ void project_exact(Args args, int first_row, int split) {
    constexpr int vectors_per_split = kProjectionSplit / kNormElements;
    const int thread = threadIdx.x;
    const int split_base = split * kProjectionSplit;
    const int stream = split_base / kHidden;
    const auto* oe = args.oe[stream];
    __shared__ ProjectionRowFragment tile[kMmaRows][vectors_per_split + 1];
    __shared__ uint2 matrix[vectors_per_split][32];
    const auto* weights = reinterpret_cast<const uint2*>(args.packed_fn);
    for (int i = thread; i < vectors_per_split * 32; i += blockDim.x) {
        uint2 w;
        if (weights) {
            w = weights[split_base / 8 * 32 + i];
        } else {
            const int lane = i % 32;
            const auto* fn = args.fn + (lane / 4) * kFeatures + split_base + (i / 32) * 8 + lane % 4;
            w = make_uint2(tf32_bits(fn[0]), tf32_bits(fn[4]));
        }
        matrix[i / 32][i % 32] = w;
    }
    #pragma unroll
    for (int i = thread; i < kMmaRows * vectors_per_split; i += blockDim.x) {
        const int tile_row = i / vectors_per_split;
        const int row = first_row + tile_row;
        const int vector = i % vectors_per_split;
        if (row >= args.tokens) {
            tile[tile_row][vector] = {};
            continue;
        }
        const int offset = vector * kNormElements;
        const auto value = update_residual<Aligned>(args, row, stream, split_base % kHidden + offset, oe);
        tile[tile_row][vector] = projection_fragment(value);
    }

    __syncthreads();
    if (thread >= 32)
        return;
    const int frac = thread % 4;
    const int row = thread / 4;
    // The native projection uses one dependent MMA chain per 1024 features.
    float dot[4] = {};
    float sq0 = 0.f, sq1 = 0.f;
    #pragma unroll 16
    for (int i = 0; i < vectors_per_split; ++i) {
        const auto lo = __bfloat1622float2(tile[row][i].pairs[frac]);
        const auto hi = __bfloat1622float2(tile[row + 8][i].pairs[frac]);
        const uint2 w = matrix[i][thread];
        mma_m16n8(dot, __float_as_uint(lo.x), __float_as_uint(hi.x),
                  __float_as_uint(lo.y), __float_as_uint(hi.y), w.x, w.y);
        sq0 += fmaf(lo.x, lo.x, lo.y * lo.y);
        sq1 += fmaf(hi.x, hi.x, hi.y * hi.y);
    }
    #pragma unroll
    for (int shift = 1; shift <= 2; shift *= 2) {
        sq0 += __shfl_xor_sync(0xffffffffu, sq0, shift);
        sq1 += __shfl_xor_sync(0xffffffffu, sq1, shift);
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int output_row = first_row + row + half * 8;
        if (output_row < args.tokens) {
            float* partial = args.partials + (int64_t(output_row) * kProjectionSplits + split) * (kGates + 1);
            partial[2 * frac] = dot[2 * half];
            partial[2 * frac + 1] = dot[2 * half + 1];
            if (frac == 0)
                partial[kGates] = half == 0 ? sq0 : sq1;
        }
    }
}

#endif

template<int Tokens>
__device__ __forceinline__ void mma_row(const Args& args) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    constexpr int Rows = row_projection_tile(Tokens);
    static_assert(Tokens % Rows == 0);
    static_assert(Tokens == 32 || Tokens == 128);
    static_assert(kNormThreads == 32 * kProjectionSplits);
    constexpr int vectors = kFeatures / kNormElements;
    constexpr int split_vectors = kProjectionSplit / kNormElements;
    extern __shared__ __align__(16) unsigned char storage[];
    auto* values = reinterpret_cast<Bf16x8*>(storage);
    __shared__ float projected[Rows][kProjectionSplits][kGates + 1];
    const int first = blockIdx.x * Rows;
    for (int index = threadIdx.x; index < Rows * vectors; index += blockDim.x) {
        const int sample = index / vectors;
        const int row = first + sample;
        if (row >= args.tokens) {
            values[index] = {};
            continue;
        }
        const int feature = (index % vectors) * kNormElements;
        const int stream = feature / kHidden;
        values[index] = update_residual<true>(args, row, stream, feature % kHidden, args.oe[stream]);
    }
    __syncthreads();
    const int split = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    // Duplicate the owned rows in unused MMA lanes; each warp accumulates one complete K split.
    const int sample = (lane / 4) % Rows;
    const int frac = lane % 4;
    const auto* weight = reinterpret_cast<const uint2*>(args.packed_fn) + split * split_vectors * 32 + lane;
    float dot[4] = {};
    float squares = 0.f;
    #pragma unroll 16
    for (int k = 0; k < split_vectors; ++k) {
        const auto& v = values[sample * vectors + split * split_vectors + k];
        const float lo = __bfloat162float(v.values[frac]);
        const float hi = __bfloat162float(v.values[frac + 4]);
        const uint2 w = weight[k * 32];
        mma_m16n8(dot, __float_as_uint(lo), __float_as_uint(lo), __float_as_uint(hi),
                  __float_as_uint(hi), w.x, w.y);
        squares += fmaf(lo, lo, hi * hi);
    }
    #pragma unroll
    for (int shift = 1; shift <= 2; shift *= 2)
        squares += __shfl_xor_sync(0xffffffffu, squares, shift);
    if (lane < 4 * Rows) {
        projected[sample][split][2 * frac] = dot[0];
        projected[sample][split][2 * frac + 1] = dot[1];
        if (frac == 0)
            projected[sample][split][kGates] = squares;
    }
    __syncthreads();
    const int row = threadIdx.x / (kNormThreads / Rows);
    finish_row<kNormThreads / Rows, true, Rows>(args, first + row,
        reinterpret_cast<const __ppu_bfloat16*>(values + row * vectors), &projected[row][0][0]);

#endif
}

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
struct ResidualSegment {
    const __ppu_bfloat16* residual;
    const __ppu_bfloat16* previous;
    const __ppu_bfloat16* oe;
    __ppu_bfloat16* output;
    float gate;
    bool masked;
};

struct ProjectionInputs {
    Bf16x8 residual;
    Bf16x8 previous;
    Bf16x8 oe;
};

__device__ __forceinline__ ProjectionInputs prefetch_inputs(const ResidualSegment& segment, int column) {
    ProjectionInputs inputs{};
    inputs.residual = load_bf16x8<true>(segment.residual + column);
    if (segment.previous)
        inputs.previous = load_bf16x8<true>(segment.previous + column);
    if (segment.oe)
        inputs.oe = load_bf16x8<true>(segment.oe + column);
    return inputs;
}

__device__ __forceinline__ ProjectionRowFragment update_fragment(
        const ResidualSegment& segment, int column, ProjectionInputs inputs) {
    if (segment.previous)
        apply_branch(inputs.residual, inputs.previous, segment.gate);
    if (segment.oe)
        apply_oe(inputs.residual, inputs.oe, segment.masked);
    store_bf16x8<true>(segment.output + column, inputs.residual);
    return projection_fragment(inputs.residual);
}
#endif

__device__ __forceinline__ void mma_row_streamed(const Args& args) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    constexpr int kRows = kStreamedRows;
    constexpr int kChunk = kStreamedVectors;
    constexpr int kSplitVectors = kProjectionSplit / kNormElements;
    static_assert(kRows * kChunk == 32 && kNormThreads == 32 * kProjectionSplits);
    extern __shared__ __align__(16) unsigned char storage[];
    __shared__ float partials[kRows][kProjectionSplits][kGates + 1];
    const int first = blockIdx.x * kRows;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int pair = lane % 4;
    const int mma_row = (lane / 4) % kRows;
    auto* tile = reinterpret_cast<ProjectionRowFragment*>(storage) + warp * kRows * kChunk;
    const auto* weights = reinterpret_cast<const uint2*>(args.packed_fn) + warp * kSplitVectors * 32 + lane;

    const int row = first + lane / kChunk;
    const int feature = warp * kProjectionSplit + (lane % kChunk) * kNormElements;
    const int64_t residual_offset = int64_t(row) * kFeatures + feature;
    const int64_t branch_offset = int64_t(row) * kHidden + feature % kHidden;
    const int stream = warp / (kHidden / kProjectionSplit);
    const ResidualSegment segment{
        args.residual + residual_offset,
        args.previous_branch ? args.previous_branch + branch_offset : nullptr,
        args.oe[stream] ? args.oe[stream] + branch_offset : nullptr,
        args.new_residual + residual_offset,
        args.previous_post ? args.previous_post[row * kStreams + stream] : 0.f,
        args.oe_mask && args.oe_mask[row]
    };
    float dot[4] = {};
    float squares = 0.f;
    auto inputs = prefetch_inputs(segment, 0);
    // One warp owns a K split. Its next inputs are loaded while the current shared tile feeds MMA.
    #pragma unroll 2
    for (int start = 0; start < kSplitVectors; start += kChunk) {
        const int stage = (start / kChunk) % kStreamedStages;
        auto* current = tile + stage * kProjectionSplits * kRows * kChunk;
        current[lane] = update_fragment(segment, start * kNormElements, inputs);
        __syncwarp();
        if (start + kChunk < kSplitVectors)
            inputs = prefetch_inputs(segment, (start + kChunk) * kNormElements);
        #pragma unroll
        for (int k = 0; k < kChunk; ++k) {
            const float2 x = __bfloat1622float2(current[mma_row * kChunk + k].pairs[pair]);
            const uint2 weight = weights[(start + k) * 32];
            mma_m16n8(dot, __float_as_uint(x.x), __float_as_uint(x.x),
                      __float_as_uint(x.y), __float_as_uint(x.y), weight.x, weight.y);
            squares += fmaf(x.x, x.x, x.y * x.y);
        }
    }
    #pragma unroll
    for (int shift = 1; shift <= 2; shift *= 2)
        squares += __shfl_xor_sync(0xffffffffu, squares, shift);
    if (lane / 4 < kRows) {
        auto* partial = partials[mma_row][warp];
        partial[2 * pair] = dot[0];
        partial[2 * pair + 1] = dot[1];
        if (pair == 0)
            partial[kGates] = squares;
    }
    __syncthreads();
    const int output_row = threadIdx.x / (kNormThreads / kRows);
    finish_row<kNormThreads / kRows, true, kRows>(
        args, first + output_row, args.new_residual + int64_t(first + output_row) * kFeatures,
        &partials[output_row][0][0]);
#endif
}

__device__ void mma_tile(Args args) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    const int first_row = blockIdx.x * kMmaRows;
    for (int split = 0; split < kProjectionSplits; ++split) {
        project_exact<false>(args, first_row, split);
        __syncthreads();
    }
    for (int row = first_row; row < first_row + min(kMmaRows, args.tokens - first_row); ++row) {
        finish_mega<kProjectionThreads>(args, row);
        __syncthreads();
    }
#endif
}

template<bool Aligned>
__device__ void mma_fused(Args args) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    static_assert(kProjectionSplits == kMmaRows);
    const int split = blockIdx.x % kProjectionSplits;
    const int tile_stride = gridDim.x / kProjectionSplits;
    const int tiles = 1 + (args.tokens - 1) / kMmaRows;
    // Each resident team owns every split of a tile and advances to a disjoint counter.
    for (int tile = blockIdx.x / kProjectionSplits; tile < tiles; tile += tile_stride) {
        const int first_row = tile * kMmaRows;
        project_exact<Aligned>(args, first_row, split);
        int* counter = args.completion + 2 * tile;
        cutlass::Barrier::arrive_inc(counter, threadIdx.x, 0, 1);
        cutlass::Barrier::wait_lt(counter, threadIdx.x, 0, kProjectionSplits);
        if (first_row + split < args.tokens)
            finish_mega<kProjectionThreads, Aligned>(args, first_row + split);
        __syncthreads();
        // The second group of arrivals wraps the counter only after all consumers passed the wait.
        if (threadIdx.x == 0)
            atomicInc(reinterpret_cast<unsigned*>(counter), 2 * kProjectionSplits - 1);
    }
#endif
}

} // namespace deep_gemm::ihc
#endif
