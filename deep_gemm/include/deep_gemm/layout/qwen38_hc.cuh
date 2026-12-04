#pragma once

namespace deep_gemm::qwen38_hc {
constexpr int H = 2560, Streams = 4, Rank = 320, Width = Streams * H;
constexpr int Projections = Rank + Streams;
constexpr int M = 64, N = 128, K = 64, WarpM = 16, WarpN = 32, Stages = 2;
constexpr int Threads = 32 * (M / WarpM) * (N / WarpN);
constexpr int SharedBytes = Stages * (M + N) * K * 2;
} // namespace deep_gemm::qwen38_hc
