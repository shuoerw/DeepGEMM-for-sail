#pragma once
#include <deep_gemm/impls/ppu_qwen38_hc.cuh>

namespace deep_gemm::qwen38_hc {

template <int Group, int Vec, int Groups>
__device__ __forceinline__ void normalize(const BF* x, const BF* residual, const BF* previous,
                                          const BF* weight, BF* combined, BF* normalized, int stride,
                                          float eps, int task) {
    constexpr int Packs = (H + Group * Vec - 1) / (Group * Vec);
    __shared__ float sums[Groups][Group / 32];
    const int group = threadIdx.x / Group, lane = threadIdx.x % Group;
    const int stream_id = task * Groups + group;
    const int row = stream_id / Streams, stream = stream_id % Streams;
    const int base = (row * Streams + stream) * H;
    const float gate = 2.f * sigmoid(float(previous[row * Streams + stream]));
    Pack<Vec> saved[Packs];
    float lo = 0.f, hi = 0.f;
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const int k = (lane + i * Group) * Vec;
        if (k >= H) continue;
        const auto xvec = *reinterpret_cast<const Pack<Vec>*>(x + row * H + k);
        const auto rvec = *reinterpret_cast<const Pack<Vec>*>(residual + base + k);
#pragma unroll
        for (int j = 0; j < Vec / 2; ++j) {
            auto xf = to_float2(reinterpret_cast<const __ppu_bfloat162*>(&xvec)[j]);
            auto rf = to_float2(reinterpret_cast<const __ppu_bfloat162*>(&rvec)[j]);
            auto cf = to_bfloat162(fmaf(xf.x, gate, rf.x), fmaf(xf.y, gate, rf.y));
            reinterpret_cast<__ppu_bfloat162*>(&saved[i])[j] = cf;
            auto rounded = to_float2(cf);
            lo = fmaf(rounded.x, rounded.x, lo);
            hi = fmaf(rounded.y, rounded.y, hi);
        }
        *reinterpret_cast<Pack<Vec>*>(combined + base + k) = saved[i];
    }
    float sum = math::warp_reduce_sum<32>(lo + hi);
    if constexpr (Group > 32) {
        if (lane % 32 == 0)
            sums[group][lane / 32] = sum;
        __syncthreads();
        sum = 0.f;
#pragma unroll
        for (int w = 0; w < Group / 32; ++w)
            sum += sums[group][w];
    }
    const float inv = rsqrtf(sum / H + eps);
#pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const int k = (lane + i * Group) * Vec;
        if (k >= H) continue;
        auto gain = *reinterpret_cast<const Pack<Vec>*>(weight + stream * stride + k);
        Pack<Vec> output;
#pragma unroll
        for (int j = 0; j < Vec / 2; ++j) {
            auto cf = to_float2(reinterpret_cast<const __ppu_bfloat162*>(&saved[i])[j]);
            auto gf = to_float2(reinterpret_cast<const __ppu_bfloat162*>(&gain)[j]);
            reinterpret_cast<__ppu_bfloat162*>(&output)[j] =
                to_bfloat162(cf.x * inv * (1.f + gf.x), cf.y * inv * (1.f + gf.y));
        }
        *reinterpret_cast<Pack<Vec>*>(normalized + base + k) = output;
    }
}

} // namespace deep_gemm::qwen38_hc
