#pragma once
#include <cstdint>

namespace deep_gemm::qwen38_hc {
constexpr int H = 2560, Streams = 4, Rank = 320, Width = Streams * H;
constexpr int Projections = Rank + Streams;
constexpr int M = 64, N = 128, K = 64, WarpM = 16, WarpN = 32, Stages = 2;
constexpr int Threads = 32 * (M / WarpM) * (N / WarpN);
constexpr int SharedBytes = Stages * (M + N) * K * 2;

namespace pipeline192 {
constexpr int Grid = 108, Pitch = 352;
constexpr bool supports(int64_t rows) {
    return (rows > 0 && rows <= 64) || rows == 96 ||
           rows == 128 || rows == 192 || rows == 256;
}
// AIU bounds the tail loads. Each group of 16 decode sizes shares one compiled kernel.
constexpr int tile_batch(int rows) { return rows <= 64 ? (rows + 15) / 16 * 16 : rows; }
constexpr int threads_for(int rows) { return rows <= 32 ? 256 : Threads; }
constexpr int split_count(int rows) {
    if (rows <= 32) return 21;
    if (rows <= 64) return 26;
    if (rows <= 128) return 12;
    return rows == 256 ? 6 : 8;
}
constexpr int grid_for(int rows) { return rows <= 48 || rows == 96 ? 96 : (rows <= 64 ? 80 : Grid); }
constexpr int SharedBytes = 3 * (64 + 128) * 64 * sizeof(uint16_t);
} // namespace pipeline192
} // namespace deep_gemm::qwen38_hc
