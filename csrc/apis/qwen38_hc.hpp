#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include <torch/extension.h>
#include <deep_gemm/layout/qwen38_hc.cuh>
#include <c10/cuda/CUDAGuard.h>
#include "../jit/compiler.hpp"
#include "../jit/device_runtime.hpp"
#include "../jit/kernel_runtime.hpp"

namespace deep_gemm::qwen38_hc {

#if !(HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API))
DECL_LAZY_HGGC_DRIVER_FUNCTION(hgOccupancyMaxActiveBlocksPerMultiprocessor);
#endif

class Runtime final : public LaunchRuntime<Runtime> {
public:
    struct Args {
        LaunchArgs launch_args;
        void *x, *residual, *prev, *weight, *down, *up;
        void *mixed, *combined, *norm, *inject, *partial, *act;
        int rows, norm_stride, splits;
        float eps;
    };

    static std::string generate_impl(const Args& a) {
        return fmt::format(R"(
#include <deep_gemm/impls/ppu_qwen38_hc.cuh>
using namespace deep_gemm::qwen38_hc;
extern "C" __global__ __launch_bounds__(Threads) void ppu_qwen38_hc(
    const BF* x, const BF* residual, const BF* prev, const BF* weight, const BF* down, const BF* up,
    BF* mixed, BF* combined, BF* norm, BF* inject, float* partial, BF* act, int rows, int norm_stride, float eps) {{
    run<{}, {}>(x, residual, prev, weight, down, up, mixed, combined, norm, inject, partial, act, rows, norm_stride, eps);
}}
)", a.splits, a.rows == 48 || a.rows == 64 || a.rows == 128 || a.rows == 256 ? a.rows : 0);
    }

    static int resident_blocks(const KernelHandle& kernel) {
        int blocks = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, Threads, SharedBytes));
#else
        DG_HGGC_DRIVER_CHECK(lazy_hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, Threads, SharedBytes));
#endif
        return blocks;
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, Args a) {
        LaunchAttrHandle attr{};
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        attr.id = hggcLaunchAttributeCooperative;
        attr.val.cooperative = 1;
#else
        attr.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
        attr.value.cooperative = 1;
#endif
        config.attrs = &attr;
        config.numAttrs = 1;
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, a.x, a.residual, a.prev, a.weight, a.down, a.up,
            a.mixed, a.combined, a.norm, a.inject, a.partial, a.act, a.rows, a.norm_stride, a.eps));
    }
};

static auto qwen38_hc(const torch::Tensor& x, const torch::Tensor& residual, const torch::Tensor& prev,
                      const torch::Tensor& weight, const torch::Tensor& down, const torch::Tensor& up, float eps) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == H, "expected PPU block output [rows, 2560]");
    const c10::cuda::CUDAGuard guard(x.device());
    const int64_t rows = x.size(0);
    TORCH_CHECK(rows <= INT_MAX / (Rank + Streams) && std::isfinite(eps) && eps > 0, "invalid rows or epsilon");
    for (const auto* t : {&x, &residual, &prev, &weight, &down, &up}) {
        TORCH_CHECK(t->device() == x.device() && t->is_contiguous() && t->scalar_type() == at::kBFloat16,
                    "expected contiguous BF16 tensors on the same PPU");
    }
    // The norm uses 16-byte packs and the AIU reads aligned matrix operands.
    for (const auto* t : {&x, &residual, &weight, &down, &up})
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "expected 16-byte aligned HC operands");
    TORCH_CHECK((residual.sizes() == at::IntArrayRef{rows, Width}) &&
                (prev.sizes() == at::IntArrayRef{rows, Streams}), "invalid HC residual or injection logits");
    TORCH_CHECK(weight.dim() == 1 && (weight.numel() == H || weight.numel() == Width), "invalid RMSNorm weights");
    // TokenSpeed can pad the packed weight after the four injection rows.
    TORCH_CHECK(down.dim() == 2 && down.size(0) >= Rank + Streams && down.size(1) == Width &&
                (up.sizes() == at::IntArrayRef{Width, Rank}), "invalid HC projection weights");

    auto mixed = torch::empty_like(x), combined = torch::empty_like(residual);
    auto norm = torch::empty_like(residual), inject = torch::empty_like(prev);
    if (rows) {
        const auto prop = device_runtime->get_prop();
        TORCH_CHECK(prop->major == 8 && prop->minor == 9 && prop->cooperativeLaunch,
                    "qwen38_hc requires a PPU0015 with cooperative launch support");
        // Fill the cooperative grid for small decode batches, and cut split-K
        // scratch traffic as the number of independent row panels grows.
        const int splits = rows <= 64 ? 20 : (rows <= 128 ? 10 : 8);
        auto partial = torch::empty({rows, splits, Projections}, x.options().dtype(at::kFloat));
        auto act = torch::empty({rows, Rank}, x.options());
        Runtime::Args args{{dim3(1), dim3(Threads), SharedBytes}, x.data_ptr(), residual.data_ptr(),
            prev.data_ptr(), weight.data_ptr(), down.data_ptr(), up.data_ptr(), mixed.data_ptr(),
            combined.data_ptr(), norm.data_ptr(), inject.data_ptr(), partial.data_ptr(), act.data_ptr(),
            int(rows), weight.numel() == H ? 0 : H, splits, eps};
        static auto compiler = LazyInit<HGCCCompiler>([]() { return std::make_shared<HGCCCompiler>(); });
        auto kernel = compiler->build("ppu_qwen38_hc", Runtime::generate(args));
        // All blocks must be resident for the in-kernel grid barriers.
        const int per_sm = std::min(3, Runtime::resident_blocks(kernel->kernel));
        TORCH_CHECK(per_sm > 0, "cooperative HC kernel cannot reside on this device");
        args.launch_args.grid_dim.x = per_sm * device_runtime->get_num_sms();
        Runtime::launch(kernel, args);
    }
    return std::make_tuple(mixed, combined, norm, inject);
}

static void register_apis(pybind11::module_& m) {
    m.def("qwen38_hc", &qwen38_hc, py::arg("block_output"), py::arg("residual"), py::arg("prev_inject"),
          py::arg("norm_weight"), py::arg("down_inject_weight"), py::arg("up_weight"), py::arg("eps"),
          "Qwen3.8 Flash HC on PPU0015. Pass BF16 down/inject weights with the 1/4 scale folded in. "
          "Returns (mixed, combined_residual, normalized_residual, next_inject_logits).");
}

} // namespace deep_gemm::qwen38_hc
