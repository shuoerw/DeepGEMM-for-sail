#pragma once

#include <deep_gemm/impls/qwen38_hc_norm.cuh>

namespace deep_gemm::qwen38_hc::pipeline192 {

constexpr int TileN = 128, TileK = 64, Slots = 3;
constexpr int BElements = TileN * TileK, DownPanels = (Projections + TileN - 1) / TileN;
constexpr int UpSteps = Rank / TileK;

template <int Batch> struct DownSchedule {
    static_assert(supports(Batch) && Batch == tile_batch(Batch));
    static constexpr int CopyA = Batch <= 32 ? 6 : 8, CopyB = CopyA + 1;
    static constexpr int Panel = Batch <= 48 ? Batch : (Batch == 96 ? 48 : 64);
    static constexpr int WarpRows = Panel <= 48 ? 16 : 32;
    static constexpr int Panels = Batch / Panel, ASize = Panel * TileK;
    static constexpr int Splits = split_count(Batch), Warps = (Panel / WarpRows) * (TileN / 32);
    static_assert(Slots * (ASize + BElements) * sizeof(BF) <= SharedBytes);
    static_assert(grid_for(Batch) >= Panels * DownPanels * Splits && Width / TileK / Splits >= Slots - 1);

    // Assign whole K tiles, including the remainder when the split count does not divide 160.
    static __device__ __forceinline__ int first_tile(int split) { return split * (Width / TileK) / Splits; }
};

template <int WarpRows, int WarpCols, int PanelRows> struct Product {
    static constexpr int MFrags = WarpRows / 16, NFrags = WarpCols / 16;
    static_assert(PanelRows % WarpRows == 0 && TileN % WarpCols == 0);
    using Acc = float[MFrags][NFrags][8];

    // Load the next 16-wide fragments before issuing MMA on the preceding fragments.
    static __device__ __forceinline__ void accumulate(const BF* a, const BF* b, int warp, Acc& acc) {
        const int m = warp / (TileN / WarpCols) * WarpRows;
        const int n = warp % (TileN / WarpCols) * WarpCols;
        const int abase = arch::smem_ptr_to_tsm_base(a, m * 8);
        const int bbase = arch::smem_ptr_to_tsm_base(b, n * 8);
        uint32_t af[2][MFrags][4], bf[2][NFrags][4];
#pragma unroll
        for (int step = 0; step <= TileK / 16; ++step) {
            if (step < TileK / 16) {
#pragma unroll
                for (int i = 0; i < MFrags; ++i)
                    copy::TsmS2RAtom<BF, PanelRows, TileK, false>::load(abase + i * 16 * 8, step,
                                                                    af[step % 2][i]);
#pragma unroll
                for (int j = 0; j < NFrags; ++j)
                    copy::TsmS2RAtom<BF, TileN, TileK, true>::load(bbase + j * 16 * 8, step, bf[step % 2][j]);
            }
            if (step > 0) {
                const int previous = (step - 1) % 2;
#pragma unroll
                for (int i = 0; i < MFrags; ++i) {
#pragma unroll
                    for (int j = 0; j < NFrags; ++j)
                        mma::Bf16MmaAtom::mma(acc[i][j], af[previous][i], bf[previous][j], acc[i][j]);
                }
            }
        }
    }
};
constexpr int FeaturesPerGroup = 8;
template <int Batch> struct UpSchedule {
    static constexpr int Panel = Batch == 192 ? 96 : (Batch == 128 || Batch == 256 ? 64 : Batch);
    static constexpr int WarpRows = Batch <= 64 || Batch == 128 ? 16 : 32;
    static constexpr int WarpCols = FeaturesPerGroup * Streams;
    static constexpr int Stages = Batch == 256 ? 3 : 2, LoaderA = threads_for(Batch) / 32 - 2, LoaderB = LoaderA + 1;
    static constexpr int Panels = Batch / Panel, MathWarps = (Panel / WarpRows) * (TileN / WarpCols);
    static constexpr int ASize = Panel * TileK, Tiles = Panels * (Width / TileN);
    static_assert(Stages * (ASize + BElements) * sizeof(BF) <= SharedBytes && MathWarps <= threads_for(Batch) / 32);
    static_assert(Batch % Panel == 0);
    using Gemm = Product<WarpRows, WarpCols, Panel>;
};

template <int Batch> struct NormSchedule {
    static constexpr int Group = Batch == 48 ? 256 : (Batch <= 64 ? 128 : 64);
    static constexpr int Vec = Batch == 48 ? 4 : 8;
    static constexpr int Groups = threads_for(Batch) / Group;
};

template <bool OperandA, int Batch>
__device__ __forceinline__ void prime_down(BF* smem, const BF* input, int row_offset, int start, int rows) {
    using D = DownSchedule<Batch>;
    if (threadIdx.x / 32 != (OperandA ? D::CopyA : D::CopyB))
        return;
#pragma unroll
    for (int i = 0; i < Slots - 1; ++i) {
        BF* dst = smem + i * (D::ASize + BElements) + (OperandA ? 0 : D::ASize);
        copy::AiuG2SAtom<BF, OperandA ? D::Panel : TileN, TileK>::load(dst, input, OperandA ? rows : Projections,
                                                                    Width, row_offset, start + i * TileK);
        cutlass::arch::cp_async_fence();
    }
}

template <int Batch>
__device__ __forceinline__ void down(BF* smem, const BF* y, const BF* weight, float* partial, int m, int n,
                                     int split, int warp, int lane, int rows) {
    using D = DownSchedule<Batch>;
    using Down = Product<D::WarpRows, 32, D::Panel>;
    const int start = D::first_tile(split) * TileK;
    const int steps = D::first_tile(split + 1) - D::first_tile(split);
    prime_down<true, Batch>(smem, y, m, start, rows);
    typename Down::Acc acc{};
#pragma unroll 3
    for (int step = 0; step < steps; ++step) {
        if (warp == D::CopyA || warp == D::CopyB)
            cutlass::arch::cp_async_wait<Slots - 2>();
        __syncthreads();
        const int future = step + Slots - 1;
        if (warp == D::CopyA || warp == D::CopyB) {
            if (future < steps) {
                BF* next = smem + (future % Slots) * (D::ASize + BElements);
                if (warp == D::CopyA)
                    copy::AiuG2SAtom<BF, D::Panel, TileK>::load(next, y, rows, Width, m, start + future * TileK);
                else
                    copy::AiuG2SAtom<BF, TileN, TileK>::load(next + D::ASize, weight, Projections, Width, n,
                                                             start + future * TileK);
            }
            cutlass::arch::cp_async_fence();
        }
        if (warp < D::Warps) {
            const BF* current = smem + (step % Slots) * (D::ASize + BElements);
            Down::accumulate(current, current + D::ASize, warp, acc);
        }
    }
    __syncthreads();
    if (warp < D::Warps) {
#pragma unroll
        for (int i = 0; i < Down::MFrags; ++i) {
#pragma unroll
            for (int j = 0; j < Down::NFrags; ++j) {
#pragma unroll
                for (int r = 0; r < 8; r += 2) {
                    const int row = m + (warp / 4) * D::WarpRows + i * 16 + lane / 4 + ((r / 2) % 2) * 8;
                    const int col = n + (warp % 4) * 32 + j * 16 + (lane % 4) * 2 + (r / 4) * 8;
                    if ((rows == Batch || row < rows) && col < Projections)
                        *reinterpret_cast<float2*>(partial + (row * D::Splits + split) * Pitch + col) =
                            make_float2(acc[i][j][r], acc[i][j][r + 1]);
                }
            }
        }
    }
}

// Packing keeps the four gates for a feature in the same warp.
template <int Batch, bool Packed>
__device__ __forceinline__ void up_weight(BF* slot, const BF* weights, int task, int k) {
    const int panel = task / UpSchedule<Batch>::Panels;
    if constexpr (Packed) {
        const int tile = panel * UpSteps + k;
        copy::AiuG2SAtom<BF, TileN, TileK>::load(slot, weights + tile * BElements, TileN, TileK, 0, 0);
    } else {
        // Assemble the same tile in shared memory directly from the four checkpoint streams.
#pragma unroll
        for (int i = 0; i < TileN / FeaturesPerGroup; ++i) {
            const int channel = (i % Streams) * H + panel * (TileN / Streams) + (i / Streams) * FeaturesPerGroup;
            copy::AiuG2SAtom<BF, FeaturesPerGroup, TileK>::load(slot + i * FeaturesPerGroup * TileK,
                                                               weights, Width, Rank, channel, k * TileK);
        }
    }
}

template <int Batch, int WarpRows, typename Gemm>
__device__ __forceinline__ void store_up(const typename Gemm::Acc& acc, const BF* norm, BF* mixed,
                                         int first_row, int first_col, int warp, int lane, int rows) {
    constexpr int WarpsN = TileN / (FeaturesPerGroup * Streams);
    constexpr int RowRegs = 4;
#pragma unroll
    for (int i = 0; i < Gemm::MFrags; ++i) {
#pragma unroll
        for (int r = 0; r < RowRegs; r += 2) {
            const int row = first_row + warp / WarpsN * WarpRows + i * 16
                          + lane / 4 + (r / 2 % 2) * 8;
            if constexpr (Batch <= 64) {
                if (rows != Batch && row >= rows) continue;
            }
            const int col = first_col + warp % WarpsN * FeaturesPerGroup
                          + (lane % 4) * 2;
            float sx = 0.f, sy = 0.f;
#pragma unroll
            for (int stream = 0; stream < Streams; ++stream) {
                // With eight features, the two column halves of one MMA fragment hold adjacent gates.
                const int frag = stream / 2;
                const int reg = r + (stream % 2) * 4;
                auto gates = to_float2(to_bfloat162(acc[i][frag][reg], acc[i][frag][reg + 1]));
                auto values = to_float2(*reinterpret_cast<const __ppu_bfloat162*>(
                    norm + row * Width + stream * H + col));
                sx = fmaf(sigmoid(gates.x), values.x, sx);
                sy = fmaf(sigmoid(gates.y), values.y, sy);
            }
            *reinterpret_cast<__ppu_bfloat162*>(mixed + row * H + col) = to_bfloat162(sx * .25f, sy * .25f);
        }
    }
}

// For 192 rows there are 160 up tiles on 108 resident blocks. Each block computes
// its first full tile. Adjacent pairs compute the two row halves of the remaining 52.
template <bool Tail, bool Packed>
__device__ __forceinline__ void up192_tile(BF* smem, const BF* act, const BF* weights, const BF* norm,
                                           BF* mixed, int first, int warp, int lane) {
    using Shape = UpSchedule<192>;
    constexpr int Full = Shape::Panel, Half = Full / 2, Residual = Shape::Tiles - Grid;
    constexpr int Panel = Tail ? Half : Full, WarpRows = Tail ? 16 : 32;
    constexpr int FirstK = Tail ? UpSteps : 0, Warps = (Panel / WarpRows) * (TileN / Shape::WarpCols);
    static_assert(Shape::Stages == 2 && 2 * Residual <= Grid);
    using Gemm = Product<WarpRows, Shape::WarpCols, Panel>;
    BF* const b_tiles = smem + Shape::Stages * Shape::ASize;
    const int second = Grid + first / 2;
    const int task = Tail ? second : first;
    const int row = (task % Shape::Panels) * Full + (Tail ? first % 2 * Half : 0);
    typename Gemm::Acc acc{};
#pragma unroll
    for (int k = 0; k < UpSteps; ++k) {
        const int slot = (FirstK + k) % Shape::Stages, next = 1 - slot;
        if (warp == Shape::LoaderA || warp == Shape::LoaderB)
            cutlass::arch::cp_async_wait<0>();
        __syncthreads();
        if (warp == Shape::LoaderA || warp == Shape::LoaderB) {
            BF* a = smem + next * Shape::ASize;
            BF* b = b_tiles + next * BElements;
            if (k + 1 < UpSteps) {
                if (warp == Shape::LoaderA)
                    copy::AiuG2SAtom<BF, Panel, TileK>::load(a, act, 192, Rank, row, (k + 1) * TileK);
                else
                    up_weight<192, Packed>(b, weights, task, k + 1);
            } else if (!Tail && first < 2 * Residual) {
                if (warp == Shape::LoaderA)
                    copy::AiuG2SAtom<BF, Half, TileK>::load(a, act, 192, Rank,
                                                           second % Shape::Panels * Full + first % 2 * Half, 0);
                else
                    up_weight<192, Packed>(b, weights, second, 0);
            }
            cutlass::arch::cp_async_fence();
        }
        if (warp < Warps)
            Gemm::accumulate(smem + slot * Shape::ASize, b_tiles + slot * BElements, warp, acc);
    }
    if (warp < Warps)
        store_up<192, WarpRows, Gemm>(acc, norm, mixed, row, task / Shape::Panels * (TileN / Streams), warp, lane, 192);
}

template <int Batch, bool Packed>
__device__ __forceinline__ void up(BF* smem, const BF* act, const BF* weights, const BF* norm, BF* mixed,
                                   int warp, int lane, int rows) {
    using Shape = UpSchedule<Batch>;
    using Gemm = typename Shape::Gemm;
    constexpr int Panel = Shape::Panel, Panels = Shape::Panels, Stages = Shape::Stages, ASize = Shape::ASize;
    BF* const b_tiles = smem + Stages * ASize;
    if (blockIdx.x >= Shape::Tiles)
        return;
    constexpr int Blocks = grid_for(Batch);
    const int first = blockIdx.x;
    const int count = Shape::Tiles <= Blocks ? 1 : Shape::Tiles / Blocks + (first < Shape::Tiles % Blocks);
    if (warp == Shape::LoaderA) {
#pragma unroll
        for (int k = 0; k < Stages - 1; ++k) {
            copy::AiuG2SAtom<BF, Panel, TileK>::load(smem + k * ASize, act, rows, Rank,
                                                     first % Panels * Panel, k * TileK);
            cutlass::arch::cp_async_fence();
        }
    }
    if constexpr (Batch == 192) {
        up192_tile<false, Packed>(smem, act, weights, norm, mixed, first, warp, lane);
        if (first < 2 * (Shape::Tiles - Grid))
            up192_tile<true, Packed>(smem, act, weights, norm, mixed, first, warp, lane);
        return;
    }
    // At 256 rows, eight warps issue the next tile's MMA while the other eight mix the preceding tile.
    constexpr bool Interleave = Batch == 256 && Packed;
    static_assert(!Interleave || 2 * Shape::MathWarps == threads_for(Batch) / 32);
    typename Gemm::Acc acc;
    for (int j = 0; j < count; ++j) {
        const int task = first + j * Blocks;
        const int math_warp = Interleave ? warp % Shape::MathWarps : warp;
        const bool compute = Interleave ? warp / Shape::MathWarps == j % 2 : warp < Shape::MathWarps;
        if (!Interleave || compute)
            __builtin_memset(&acc, 0, sizeof(acc));
#pragma unroll
        for (int k = 0; k < UpSteps; ++k) {
            const int pos = j * UpSteps + k, future = pos + Stages - 1;
            if (warp == Shape::LoaderA || warp == Shape::LoaderB)
                cutlass::arch::cp_async_wait<Stages - 2>();
            __syncthreads();
            if (warp == Shape::LoaderA || warp == Shape::LoaderB) {
                // Keep the ring running across output tiles, including the last two K slices of each tile.
                if (future < count * UpSteps) {
                    const int next = first + (future / UpSteps) * Blocks, slot = future % Stages;
                    if (warp == Shape::LoaderA)
                        copy::AiuG2SAtom<BF, Panel, TileK>::load(smem + slot * ASize, act, rows, Rank,
                                                                 next % Panels * Panel,
                                                                 (future % UpSteps) * TileK);
                    else
                        up_weight<Batch, Packed>(b_tiles + slot * BElements, weights, next, future % UpSteps);
                }
                cutlass::arch::cp_async_fence();
            }
            if (compute)
                Gemm::accumulate(smem + (pos % Stages) * ASize, b_tiles + (pos % Stages) * BElements, math_warp, acc);
            if constexpr (Interleave) {
                if (!compute && j > 0 && k == 2) {
                    const int previous = task - Blocks;
                    store_up<Batch, Shape::WarpRows, Gemm>(acc, norm, mixed, previous % Panels * Panel,
                        previous / Panels * (TileN / Streams), math_warp, lane, rows);
                }
            }
        }
        if (compute && (!Interleave || j + 1 == count)) {
            store_up<Batch, Shape::WarpRows, Gemm>(acc, norm, mixed, task % Panels * Panel,
                                                       task / Panels * (TileN / Streams), math_warp, lane, rows);
        }
    }
}

template <int Batch, bool Packed>
__device__ __forceinline__ void run(const BF* x, const BF* residual, const BF* prev, const BF* weight,
                                    const BF* down_weight, const BF* up_packed, BF* mixed, BF* combined,
                                    BF* norm, BF* inject, float* partial, BF* act, int active_rows, int stride, float eps) {
    const int rows = Batch <= 64 ? active_rows : Batch;
    extern __shared__ __align__(128) char raw[];
    auto* smem = reinterpret_cast<BF*>(raw);
    const int task = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    using D = DownSchedule<Batch>;
    const int m = task % D::Panels * D::Panel, n = task / D::Panels % DownPanels * TileN;
    const int split = task / (D::Panels * DownPanels);
    if (split < D::Splits)
        prime_down<false, Batch>(smem, down_weight, n, D::first_tile(split) * TileK, rows);
    const int norm_tasks = rows * Streams / NormSchedule<Batch>::Groups;
    for (int norm_task = task; norm_task < norm_tasks; norm_task += gridDim.x) {
        using Shape = NormSchedule<Batch>;
        normalize<Shape::Group, Shape::Vec, Shape::Groups>(x, residual, prev, weight, combined, norm, stride, eps, norm_task);
        if (norm_task + gridDim.x < norm_tasks)
            __syncthreads();
    }
    auto grid = this_grid();
    grid.sync();
    if (split < D::Splits)
        down<Batch>(smem, norm, down_weight, partial, m, n, split, warp, lane, rows);
    using Shape = UpSchedule<Batch>;
    if (task < Shape::Tiles && warp == Shape::LoaderB) {
#pragma unroll
        for (int k = 0; k < Shape::Stages - 1; ++k) {
            up_weight<Batch, Packed>(smem + Shape::Stages * Shape::ASize + k * BElements, up_packed, task, k);
            cutlass::arch::cp_async_fence();
        }
    }
    grid.sync();
    for (int row = task; row < rows; row += gridDim.x) {
#pragma unroll
        for (int base = 0; base < Projections; base += threads_for(Batch)) {
            const int col = base + threadIdx.x;
            if (col >= Projections) continue;
            const float* p = partial + (row * D::Splits) * Pitch + col;
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < D::Splits; k++)
                sum += p[k * Pitch];
            BF z = BF(sum);
            if (col < Rank)
                act[row * Rank + col] = BF(float(z) * sigmoid(float(z)));
            else
                inject[row * Streams + col - Rank] = z;
        }
    }
    grid.sync();
    up<Batch, Packed>(smem, act, up_packed, norm, mixed, warp, lane, rows);
}
} // namespace deep_gemm::qwen38_hc::pipeline192
