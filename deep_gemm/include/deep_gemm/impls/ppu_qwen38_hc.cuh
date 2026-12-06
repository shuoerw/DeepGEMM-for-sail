#pragma once

#include <hggc_runtime.h>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/layout/qwen38_hc.cuh>
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/cute_free/mainloop/mainloop.cuh>

// SDK 2.3 moved cooperative groups under sail and renamed the BF16 intrinsics.
#if __has_include(<sail/cooperative_groups.h>)
#include <sail/cooperative_groups.h>
namespace deep_gemm::qwen38_hc {
using sail::cooperative_groups::this_grid;
__device__ __forceinline__ float2 to_float2(__ppu_bfloat162 x) {
    return __hg_bfloat1622float2(x);
}
__device__ __forceinline__ __ppu_bfloat162 to_bfloat162(float x, float y) {
    return __hg_floats2bfloat162_rn(x, y);
}
} // namespace deep_gemm::qwen38_hc
#else
#include <cooperative_groups.h>
namespace deep_gemm::qwen38_hc {
using cooperative_groups::this_grid;
__device__ __forceinline__ float2 to_float2(__ppu_bfloat162 x) {
    return __bfloat1622float2(x);
}
__device__ __forceinline__ __ppu_bfloat162 to_bfloat162(float x, float y) {
    return __floats2bfloat162_rn(x, y);
}
} // namespace deep_gemm::qwen38_hc
#endif

namespace deep_gemm::qwen38_hc {

using BF = cutlass::bfloat16_t;
using Acc = float[WarpM / 16][WarpN / 16][8];
// Present four disjoint row ranges of W_up as one N tile to the MMA
// pipeline. The caller can pass the checkpoint's ordinary [4*H, Rank] weight.
struct UpLoad {
    static __device__ __forceinline__ void load(BF* dst, const BF* src, int rows, int ld, int n, int k) {
        constexpr int slice = N / Streams;
        #pragma unroll
        for (int b = 0; b < Streams; ++b)
            copy::AiuG2SAtom<BF, slice, K>::load(dst + b * slice * K, src, rows, ld, b * H + n / Streams, k);
    }
};

template <class LoadB>
using Gemm = mainloop::Mainloop<BF, copy::AiuG2SAtom<BF, M, K>, LoadB,
    copy::TsmS2RAtom<BF, M, K, false>, copy::TsmS2RAtom<BF, N, K, true>,
    mma::Bf16MmaAtom, M, N, K, WarpM, WarpN, K, Stages, true, false>;

__device__ __forceinline__ float sigmoid(float x) { return __ppu_sgmdf(x); }

__device__ __forceinline__ void coordinates(int m, int n, int j, int reg, int& row, int& col) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    row = m + (warp / (N / WarpN)) * WarpM + (j / (WarpN / 16)) * 16 + lane / 4 + (reg / 2 % 2) * 8;
    col = n + (warp % (N / WarpN)) * WarpN + j % (WarpN / 16) * 16 + lane % 4 * 2 + reg / 4 * 8 + reg % 2;
}

template <class Op>
__device__ __forceinline__ void gemm_tile(const typename Op::Params& p, char* smem, int m, int n, Acc& acc) {
    const int warp = threadIdx.x / 32;
    Op::run(p, smem, warp, warp / (N / WarpN), warp % (N / WarpN), 0, m, n, acc);
}

template <int Vec>
struct alignas(sizeof(BF) * Vec) Pack {
    BF v[Vec];
};

// Each group reduces one token/stream. Keep the BF16 combined values in
// registers until the RMS scale is available, then write the normalized row.
template <int Group>
__device__ __forceinline__ void combine_norm(const BF* x, const BF* residual, const BF* prev,
        const BF* weight, BF* combined, BF* norm, int rows, int norm_stride, float eps) {
    constexpr int Vec = 8, Groups = Threads / Group, Warps = Group / 32;
    constexpr int Packs = (H / Vec + Group - 1) / Group;
    static_assert(Threads % Group == 0 && Group % 32 == 0 && Warps <= 32 && H % Vec == 0);
    __shared__ float sums[Groups][Warps];
    const int group = threadIdx.x / Group, lane = threadIdx.x % Group;
    for (int first = blockIdx.x * Groups; first < rows * Streams; first += gridDim.x * Groups) {
        const int task = first + group, row = task / Streams, stream = task % Streams;
        const bool valid = task < rows * Streams;
        const int64_t base = int64_t(task) * H;
        const float scale = valid ? 2.f * sigmoid(float(prev[task])) : 0.f;
        Pack<Vec> values[Packs];
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < Packs; ++i) {
            const int d = (lane + i * Group) * Vec;
            if (valid && d < H) {
                auto block = *reinterpret_cast<const Pack<Vec>*>(x + int64_t(row) * H + d);
                auto res = *reinterpret_cast<const Pack<Vec>*>(residual + base + d);
                #pragma unroll
                for (int j = 0; j < Vec; ++j) {
                    values[i].v[j] = BF(fmaf(float(block.v[j]), scale, float(res.v[j])));
                    const float val = float(values[i].v[j]);
                    sum = fmaf(val, val, sum);
                }
                *reinterpret_cast<Pack<Vec>*>(combined + base + d) = values[i];
            }
        }
        sum = math::warp_reduce_sum<32>(sum);
        if (lane % 32 == 0) sums[group][lane / 32] = sum;
        __syncthreads();
        sum = lane % 32 < Warps ? sums[group][lane % 32] : 0.f;
        sum = math::warp_reduce_sum<32>(sum);
        __syncthreads();
        const float inv = rsqrtf(sum / H + eps);
        #pragma unroll
        for (int i = 0; i < Packs; ++i) {
            const int d = (lane + i * Group) * Vec;
            if (valid && d < H) {
                auto w = *reinterpret_cast<const Pack<Vec>*>(weight + stream * norm_stride + d);
                Pack<Vec> y;
                #pragma unroll
                for (int j = 0; j < Vec; ++j)
                    y.v[j] = BF(float(values[i].v[j]) * inv * (1.f + float(w.v[j])));
                *reinterpret_cast<Pack<Vec>*>(norm + base + d) = y;
            }
        }
    }
}

__device__ __forceinline__ void finish_up(char* smem, const BF* act, const BF* up,
        const BF* norm, BF* mixed, int rows) {
    const int panels = (rows + M - 1) / M;
    // Group the four gates for a column inside the same CTA. Reuse the
    // retired MMA pipeline storage, so the gate tensor never goes to HBM.
    constexpr int slice = N / Streams;
    static_assert(M * N * sizeof(BF) <= Stages * (M + N) * K * sizeof(BF));
    for (int task = blockIdx.x; task < panels * (H / slice); task += gridDim.x) {
        const int m = task % panels * M, n = task / panels * slice;
        using Up = Gemm<UpLoad>;
        Up::Params p{act, up, rows, Width, Rank, Rank, Rank};
        Acc acc{};
        gemm_tile<Up>(p, smem, m, n * Streams, acc);
        auto gates = reinterpret_cast<BF*>(smem);
        #pragma unroll
        for (int j = 0; j < (WarpM / 16) * (WarpN / 16); ++j) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int row, col;
                coordinates(0, 0, j, r, row, col);
                gates[row * N + col] = BF(acc[j / (WarpN / 16)][j % (WarpN / 16)][r]);
            }
        }
        __syncthreads();
        constexpr int Vec = 4;
        static_assert(slice % Vec == 0);
        for (int i = threadIdx.x * Vec; i < M * slice; i += Threads * Vec) {
            const int r = i / slice, c = i % slice, row = m + r, col = n + c;
            if (row < rows) {
                float sums[Vec]{};
                #pragma unroll
                for (int b = 0; b < Streams; ++b) {
                    auto gate = *reinterpret_cast<const Pack<Vec>*>(gates + r * N + b * slice + c);
                    auto y = *reinterpret_cast<const Pack<Vec>*>(norm + int64_t(row) * Width + b * H + col);
                    #pragma unroll
                    for (int j = 0; j < Vec; ++j)
                        sums[j] = fmaf(sigmoid(float(gate.v[j])), float(y.v[j]), sums[j]);
                }
                Pack<Vec> result;
                #pragma unroll
                for (int j = 0; j < Vec; ++j) result.v[j] = BF(sums[j] * 0.25f);
                *reinterpret_cast<Pack<Vec>*>(mixed + int64_t(row) * H + col) = result;
            }
        }
        __syncthreads();
    }
}

template <int Splits, int FixedRows>
__device__ __forceinline__ void run(const BF* x, const BF* residual, const BF* prev, const BF* weight,
        const BF* down, const BF* up, BF* mixed, BF* combined, BF* norm, BF* inject,
        float* partial, BF* act, int runtime_rows, int norm_stride, float eps) {
    const int rows = FixedRows ? FixedRows : runtime_rows;
    extern __shared__ __align__(128) char smem[];
    const int panels = (rows + M - 1) / M;
    auto grid = this_grid();
    combine_norm<Splits == 10 ? 64 : 128>(x, residual, prev, weight, combined, norm, rows, norm_stride, eps);
    grid.sync();

    constexpr int split_k = Width / Splits;
    static_assert(Width % Splits == 0 && split_k % K == 0);
    constexpr int down_tiles = (Projections + N - 1) / N;
    for (int task = blockIdx.x; task < panels * down_tiles * Splits; task += gridDim.x) {
        // Adjacent CTAs use the same projection-weight tile for different row panels.
        const int m = task % panels * M, n = task / panels % down_tiles * N;
        const int split = task / (panels * down_tiles);
        using Down = Gemm<copy::AiuG2SAtom<BF, N, K>>;
        Down::Params p{norm + split * split_k, down + split * split_k, rows, Projections, split_k, Width, Width};
        Acc acc{};
        gemm_tile<Down>(p, smem, m, n, acc);
        #pragma unroll
        for (int j = 0; j < (WarpM / 16) * (WarpN / 16); ++j) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int row, col;
                coordinates(m, n, j, r, row, col);
                if (row < rows && col < Projections)
                    partial[(int64_t(row) * Splits + split) * Projections + col] = acc[j / (WarpN / 16)][j % (WarpN / 16)][r];
            }
        }
    }
    grid.sync();

    for (int task = blockIdx.x; task < rows; task += gridDim.x) {
        for (int col = threadIdx.x; col < Projections; col += Threads) {
            const float* p = partial + int64_t(task) * Splits * Projections + col;
            float sum = p[0];
            #pragma unroll
            for (int b = 1; b < Splits; ++b) sum += p[b * Projections];
            const float v = float(BF(sum));
            if (col < Rank) act[task * Rank + col] = BF(v * sigmoid(v));
            else inject[task * Streams + col - Rank] = BF(v);
        }
    }
    grid.sync();

    finish_up(smem, act, up, norm, mixed, rows);
}

} // namespace deep_gemm::qwen38_hc
