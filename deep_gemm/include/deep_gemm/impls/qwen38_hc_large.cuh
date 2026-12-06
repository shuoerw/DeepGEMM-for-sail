#pragma once
#include <deep_gemm/impls/qwen38_hc_norm.cuh>

namespace deep_gemm::qwen38_hc::large {

constexpr int Vec = 4;
static_assert(Rank % Vec == 0 && Streams == Vec && H % Vec == 0);

template <int Group>
__global__ void combine_norm(const BF* x, const BF* residual, const BF* previous,
                             const BF* weight, BF* combined, BF* normalized, int stride, float eps) {
    constexpr int Groups = 128 / Group;
    static_assert(Streams % Groups == 0);
    normalize<Group, 8, Groups>(x, residual, previous, weight, combined, normalized, stride, eps, blockIdx.x);
}

template <int V>
__global__ void activate(const BF* projection, BF* act, BF* inject, int rows, int stride) {
    constexpr int Packs = Projections / V;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * Packs) return;
    const int row = index / Packs, col = (index % Packs) * V;
    auto values = *reinterpret_cast<const Pack<V>*>(projection + row * stride + col);
    if (col < Rank) {
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const float value = float(values.v[i]);
            values.v[i] = BF(value * sigmoid(value));
        }
        *reinterpret_cast<Pack<V>*>(act + row * Rank + col) = values;
    } else {
        *reinterpret_cast<Pack<V>*>(inject + row * Streams + col - Rank) = values;
    }
}

template <int V, int Groups = 1>
__global__ void mix(const BF* normalized, const BF* gates, BF* mixed, int rows) {
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) * V;
    if (index >= rows * H) return;
    const int row = index / H, col = index % H;
    float sum[V]{};
#pragma unroll
    for (int stream = 0; stream < Streams; ++stream) {
        const int offset = row * Width + stream * H + col;
        const auto values = *reinterpret_cast<const Pack<V>*>(normalized + offset);
        constexpr int GroupWidth = Width / Groups;
        const int channel = stream * H + col;
        const int gate_offset = Groups == 1 ? offset :
            (channel / GroupWidth * rows + row) * GroupWidth + channel % GroupWidth;
        const auto logits = *reinterpret_cast<const Pack<V>*>(gates + gate_offset);
#pragma unroll
        for (int i = 0; i < V / 2; ++i) {
            const auto y = to_float2(reinterpret_cast<const __ppu_bfloat162*>(&values)[i]);
            const auto g = to_float2(reinterpret_cast<const __ppu_bfloat162*>(&logits)[i]);
            sum[2*i] = fmaf(y.x, sigmoid(g.x), sum[2*i]);
            sum[2*i+1] = fmaf(y.y, sigmoid(g.y), sum[2*i+1]);
        }
    }
    Pack<V> output;
#pragma unroll
    for (int i = 0; i < V / 2; ++i)
        reinterpret_cast<__ppu_bfloat162*>(&output)[i] = to_bfloat162(sum[2*i] / Streams, sum[2*i+1] / Streams);
    *reinterpret_cast<Pack<V>*>(mixed + index) = output;
}

} // namespace deep_gemm::qwen38_hc::large
