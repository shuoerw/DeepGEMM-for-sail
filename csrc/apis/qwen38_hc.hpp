#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include <torch/extension.h>
#include <deep_gemm/layout/qwen38_hc.cuh>
#include <c10/core/DeviceGuard.h>
#include "../jit/compiler.hpp"
#include "../jit/device_runtime.hpp"
#include "../jit/kernel_runtime.hpp"
#include "../jit_kernels/impls/qwen38_hc_large.hpp"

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
        bool tiled, packed;
    };

    static std::string kernel_name(const Args& a) {
        if (!a.tiled) return "ppu_qwen38_hc";
        if (a.rows < pipeline192::tile_batch(a.rows))
            return fmt::format("ppu_qwen38_hc_{}_{}_tail", a.packed ? "gate8" : "tiled", pipeline192::tile_batch(a.rows));
        if (!a.packed) return fmt::format("ppu_qwen38_hc_tiled_{}", pipeline192::tile_batch(a.rows));
        return a.rows == 192 ? "ppu_qwen38_hc_gate8" : fmt::format("ppu_qwen38_hc_gate8_{}", pipeline192::tile_batch(a.rows));
    }

    // LaunchRuntime caches one include hash per generator. The packed header also
    // includes the ordinary-weight kernel, so both wrappers use the same header.
    static std::string generate_impl(const Args& a) {
        if (a.tiled) {
            return fmt::format(R"(
#include <deep_gemm/impls/qwen38_hc_pipeline192.cuh>
using namespace deep_gemm::qwen38_hc;
extern "C" __global__ __launch_bounds__({}, 3) void {}(
    const BF* x, const BF* residual, const BF* prev, const BF* weight, const BF* down, const BF* up,
    BF* mixed, BF* combined, BF* norm, BF* inject, float* partial, BF* act, int rows, int stride, float eps) {{
    pipeline192::run<{}, {}>(x, residual, prev, weight, down, up, mixed, combined, norm, inject, partial, act, {}, stride, eps);
}}
)", pipeline192::threads_for(a.rows), kernel_name(a), pipeline192::tile_batch(a.rows), a.packed,
    a.rows == pipeline192::tile_batch(a.rows) ? std::to_string(a.rows) : "rows");
        }
        return fmt::format(R"(
#include <deep_gemm/impls/qwen38_hc_pipeline192.cuh>
using namespace deep_gemm::qwen38_hc;
extern "C" __global__ __launch_bounds__(Threads) void ppu_qwen38_hc(
    const BF* x, const BF* residual, const BF* prev, const BF* weight, const BF* down, const BF* up,
    BF* mixed, BF* combined, BF* norm, BF* inject, float* partial, BF* act, int rows, int norm_stride, float eps) {{
    run<{}, {}>(x, residual, prev, weight, down, up, mixed, combined, norm, inject, partial, act, rows, norm_stride, eps);
}}
)", a.splits, a.rows == 48 || a.rows == 64 || a.rows == 128 || a.rows == 256 ? a.rows : 0);
    }

    static int resident_blocks(const KernelHandle& kernel, int threads, int shared_bytes) {
        int blocks = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        if (shared_bytes > SharedBytes)
            DG_HGGC_RUNTIME_CHECK(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, shared_bytes));
#else
        if (shared_bytes > SharedBytes)
            DG_HGGC_DRIVER_CHECK(lazy_hgFuncSetAttribute(kernel, HG_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes));
        DG_HGGC_DRIVER_CHECK(lazy_hgOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, shared_bytes));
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
    const bool packed = up.dim() == 6;
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(1) == H, "expected PPU block output [rows, 2560]");
    const c10::DeviceGuard guard(x.device());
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
    TORCH_CHECK(down.dim() == 2 && down.size(0) >= Rank + Streams && down.size(1) == Width, "invalid HC down/inject weights");
    if (packed) {
        TORCH_CHECK(rows == 0 || pipeline192::supports(rows),
                    "packed HC supports 1 through 64, 96, 128, 192 or 256 rows");
        TORCH_CHECK((up.sizes() == at::IntArrayRef{80, 5, 4, 4, 8, 64}), "invalid packed Qwen HC up weight layout");
    } else {
        TORCH_CHECK((up.sizes() == at::IntArrayRef{Width, Rank}), "invalid HC up weights");
    }

    auto mixed = torch::empty_like(x), combined = torch::empty_like(residual);
    auto norm = torch::empty_like(residual), inject = torch::empty_like(prev);
    if (rows) {
        const auto prop = device_runtime->get_prop();
        TORCH_CHECK(prop->major == 8 && prop->minor == 9, "qwen38_hc requires a PPU0015");
        if (rows > 256) {
            run_large(x, residual, prev, weight, down, up, eps, mixed, combined, norm, inject);
            return std::make_tuple(mixed, combined, norm, inject);
        }
        TORCH_CHECK(prop->cooperativeLaunch, "small-batch qwen38_hc requires cooperative launch");
        static auto compiler = LazyInit<HGCCCompiler>([]() { return std::make_shared<HGCCCompiler>(); });
        const int sms = device_runtime->get_num_sms();
        bool tiled = pipeline192::supports(rows) && (packed || 3 * sms >= pipeline192::grid_for(rows));
        for (;;) {
            const int threads = tiled ? pipeline192::threads_for(rows) : Threads;
            const int shared_bytes = tiled ? pipeline192::SharedBytes : SharedBytes;
            const int splits = tiled ? pipeline192::split_count(rows) : (rows <= 64 ? 20 : (rows <= 128 ? 10 : 8));
            Runtime::Args args{{dim3(1), dim3(threads), shared_bytes}, x.data_ptr(), residual.data_ptr(),
                prev.data_ptr(), weight.data_ptr(), down.data_ptr(), up.data_ptr(), mixed.data_ptr(),
                combined.data_ptr(), norm.data_ptr(), inject.data_ptr(), nullptr, nullptr,
                int(rows), weight.numel() == H ? 0 : H, splits, eps, tiled, packed};
            auto kernel = compiler->build(Runtime::kernel_name(args), Runtime::generate(args));
            const int capacity = sms * std::min(3, Runtime::resident_blocks(kernel->kernel, threads, shared_bytes));
            const int grid = tiled ? pipeline192::grid_for(rows) : capacity;
            if (tiled && !packed && capacity < grid) {
                tiled = false;
                continue;
            }
            TORCH_CHECK(grid > 0 && capacity >= grid, "Qwen HC requires ", grid, " resident cooperative blocks");
            auto partial = torch::empty({rows * splits * (tiled ? pipeline192::Pitch : Projections)},
                                        x.options().dtype(at::kFloat));
            auto act = torch::empty({rows, Rank}, x.options());
            args.partial = partial.data_ptr();
            args.act = act.data_ptr();
            args.launch_args.grid_dim.x = grid;
            Runtime::launch(kernel, args);
            break;
        }
    }
    return std::make_tuple(mixed, combined, norm, inject);
}

static torch::Tensor pack_qwen38_hc_up(const torch::Tensor& up) {
    TORCH_CHECK((up.sizes() == at::IntArrayRef{Width, Rank}) && up.scalar_type() == at::kBFloat16,
                "expected BF16 up weight [10240, 320]");
    return up.reshape({Streams, 80, 4, 8, 5, 64}).permute({1, 4, 2, 0, 3, 5}).contiguous();
}

static void register_apis(pybind11::module_& m) {
    m.def("qwen38_hc", &qwen38_hc, py::arg("block_output"), py::arg("residual"), py::arg("prev_inject"),
          py::arg("norm_weight"), py::arg("down_inject_weight"), py::arg("up_weight"), py::arg("eps"),
          "Qwen3.8 Flash HC on PPU0015. Pass BF16 down/inject weights with the 1/4 scale folded in. "
          "Returns (mixed, combined_residual, normalized_residual, next_inject_logits).");
    m.def("pack_qwen38_hc_up", &pack_qwen38_hc_up, py::arg("up_weight"),
          "Pack the up weight once for qwen38_hc at the supported decode and verify sizes.");
}

} // namespace deep_gemm::qwen38_hc
