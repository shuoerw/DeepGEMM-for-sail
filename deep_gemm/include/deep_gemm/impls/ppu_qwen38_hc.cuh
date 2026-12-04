#pragma once

#include <hggc_runtime.h>
#include <cooperative_groups.h>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/layout/qwen38_hc.cuh>
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <deep_gemm/cute_free/mainloop/mainloop.cuh>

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

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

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

// One CTA owns a complete stream of a token. The two BF16 rounding points
// match separate residual injection and grouped Gemma RMSNorm.
__device__ __forceinline__ void combine_norm(const BF* x, const BF* residual, const BF* prev,
        const BF* weight, BF* combined, BF* norm, int rows, int norm_stride, float eps) {
    __shared__ float sums[Threads / 32];
    for (int task = blockIdx.x; task < rows * Streams; task += gridDim.x) {
        const int row = task / Streams, stream = task % Streams;
        const int64_t base = int64_t(task) * H;
        const float scale = 2.f * sigmoid(float(prev[task]));
        float sum = 0.f;
        constexpr int Vec = 8;
        constexpr int Packs = (H / Vec + Threads - 1) / Threads;
        struct alignas(16) Pack { BF v[Vec]; };
        Pack values[Packs];
        #pragma unroll
        for (int i = 0; i < Packs; ++i) {
            const int d = (threadIdx.x + i * Threads) * Vec;
            if (d < H) {
                Pack block = *reinterpret_cast<const Pack*>(x + int64_t(row) * H + d);
                Pack res = *reinterpret_cast<const Pack*>(residual + base + d);
                #pragma unroll
                for (int j = 0; j < Vec; ++j) {
                    values[i].v[j] = BF(fmaf(float(block.v[j]), scale, float(res.v[j])));
                    const float val = float(values[i].v[j]);
                    sum = fmaf(val, val, sum);
                }
                *reinterpret_cast<Pack*>(combined + base + d) = values[i];
            }
        }
        sum = math::warp_reduce_sum<32>(sum);
        if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.f;
            #pragma unroll
            for (int i = 0; i < Threads / 32; ++i) total += sums[i];
            sums[0] = rsqrtf(total / H + eps);
        }
        __syncthreads();
        const float inv = sums[0];
        #pragma unroll
        for (int i = 0; i < Packs; ++i) {
            const int d = (threadIdx.x + i * Threads) * Vec;
            if (d < H) {
                Pack w = *reinterpret_cast<const Pack*>(weight + stream * norm_stride + d);
                Pack y;
                #pragma unroll
                for (int j = 0; j < Vec; ++j)
                    y.v[j] = BF(float(values[i].v[j]) * inv * (1.f + float(w.v[j])));
                *reinterpret_cast<Pack*>(norm + base + d) = y;
            }
        }
        __syncthreads();
    }
}

template <int Splits>
__device__ __forceinline__ void run(const BF* x, const BF* residual, const BF* prev, const BF* weight,
        const BF* down, const BF* up, BF* mixed, BF* combined, BF* norm, BF* inject,
        float* partial, BF* act, int rows, int norm_stride, float eps) {
    extern __shared__ __align__(128) char smem[];
    const int panels = (rows + M - 1) / M;
    auto grid = cooperative_groups::this_grid();
    combine_norm(x, residual, prev, weight, combined, norm, rows, norm_stride, eps);
    grid.sync();

    constexpr int split_k = Width / Splits;
    static_assert(Width % Splits == 0 && split_k % K == 0);
    constexpr int down_tiles = (Projections + N - 1) / N;
    for (int task = blockIdx.x; task < panels * down_tiles * Splits; task += gridDim.x) {
        const int split = task % Splits, m = task / (Splits * down_tiles) * M;
        const int n = task / Splits % down_tiles * N;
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

    // Group the four gates for a column inside the same CTA. Reuse the
    // retired MMA pipeline storage, so the gate tensor never goes to HBM.
    constexpr int slice = N / Streams;
    static_assert(M * N * sizeof(BF) <= Stages * (M + N) * K * sizeof(BF));
    for (int task = blockIdx.x; task < panels * (H / slice); task += gridDim.x) {
        const int m = task / (H / slice) * M, n = task % (H / slice) * slice;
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
        for (int i = threadIdx.x; i < M * slice; i += Threads) {
            const int row = m + i / slice, col = n + i % slice;
            if (row < rows) {
                float sum = 0.f;
                #pragma unroll
                for (int b = 0; b < Streams; ++b) {
                    const float gate = float(gates[(i / slice) * N + b * slice + i % slice]);
                    sum = fmaf(sigmoid(gate), float(norm[int64_t(row) * Width + b * H + col]), sum);
                }
                mixed[int64_t(row) * H + col] = BF(sum * 0.25f);
            }
        }
        __syncthreads();
    }
}

} // namespace deep_gemm::qwen38_hc
