#pragma once
#include <algorithm>
#include <tuple>
#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <ATen/ops/bmm.h>
#include <ATen/ops/linear.h>
#include <torch/extension.h>
#include <deep_gemm/layout/qwen38_hc.cuh>
#include "../../jit/compiler.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "bf16_gemm.hpp"

namespace deep_gemm::qwen38_hc {

class LargeRuntime final : public LaunchRuntime<LargeRuntime> {
public:
    template <typename... T> struct Args {
        LaunchArgs launch_args;
        const char* entry;
        std::tuple<T...> parameters;
    };

    template <typename... T> static std::string generate_impl(const Args<T...>& args) {
        return fmt::format(R"(
#include <deep_gemm/impls/qwen38_hc_large.cuh>
static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&deep_gemm::qwen38_hc::large::{});
}}
)", args.entry);
    }

    template <typename... T>
    static void launch_impl(const KernelHandle& kernel, const LaunchConfigHandle& config, const Args<T...>& args) {
        std::apply([&](auto... values) {
            DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, values...));
        }, args.parameters);
    }

    template <typename... T>
    static void submit(const char* entry, int blocks, int threads, T... values) {
        Args<T...> args{{dim3(blocks), dim3(threads), 0}, entry, std::make_tuple(values...)};
        static auto compiler = LazyInit<HGCCCompiler>([]() { return std::make_shared<HGCCCompiler>(); });
        auto kernel = compiler->build("ppu_qwen38_hc_large", generate(args));
        launch(kernel, args);
    }
};

// A zero batch stride reuses the same ordinary weight for both row tiles.
inline torch::Tensor project_row_tiles(const torch::Tensor& x, const torch::Tensor& weight) {
    const auto rows = x.size(0), k = x.size(1), n = weight.size(0);
    return at::bmm(x.view({2, rows / 2, k}), weight.t().expand({2, k, n})).view({rows, n});
}

inline void run_large_serial(const torch::Tensor& x, const torch::Tensor& residual, const torch::Tensor& prev,
                      const torch::Tensor& weight, const torch::Tensor& down, const torch::Tensor& up, float eps,
                      const torch::Tensor& mixed, const torch::Tensor& combined, const torch::Tensor& norm, const torch::Tensor& inject) {
    // Bound the temporary BF16 gate matrix to 640 MiB and keep device indexing in range.
    constexpr int MaxRows = 32768;
    constexpr int AlignedProjections = (Projections + 7) / 8 * 8;
    const int projections = down.size(0) >= AlignedProjections ? AlignedProjections : Projections;
    const auto down_weight = down.narrow(0, 0, projections);
    const int stride = weight.numel() == H ? 0 : H;
    const bool compile_only = is_compile_only();
    for (int64_t first = 0; first < x.size(0); first += MaxRows) {
        const int rows = std::min<int64_t>(MaxRows, x.size(0) - first);
        auto normalized = norm.narrow(0, first, rows);
        const int group = rows < 384 ? 32 : 128;
        LargeRuntime::submit(group == 32 ? "combine_norm<32>" : "combine_norm<128>", rows * Streams * group / 128, 128,
            x[first].data_ptr(), residual[first].data_ptr(), prev[first].data_ptr(), weight.data_ptr(),
            combined[first].data_ptr(), normalized.data_ptr(), stride, eps);

        auto activation = torch::empty({rows, Rank}, x.options());
        const bool two_row_tiles = rows >= 384 && rows <= 512 && rows % 16 == 0;
        const bool use_dense = rows >= 3072 && rows <= 16384 && projections % 8 == 0;
        torch::Tensor projected;
        if (use_dense) {
            projected = torch::empty({rows, projections}, x.options());
            bf16_gemm(normalized, down_weight, projected, rows, projections, Width);
        } else if (compile_only) {
            projected = torch::empty({rows, projections}, x.options());
        } else {
            projected = two_row_tiles ? project_row_tiles(normalized, down_weight) : at::linear(normalized, down_weight);
        }
        LargeRuntime::submit("activate<4>", (rows * Projections / 4 + 255) / 256, 256,
            projected.data_ptr(), activation.data_ptr(), inject[first].data_ptr(), rows, projections);
        // Batch independent output-channel tiles. The input has zero batch stride,
        // and mix reads the group-major result directly.
        const int groups = rows <= 512 || rows > 16384 ? 1 : (rows <= 1536 ? 32 : 8);
        torch::Tensor gates;
        if (compile_only)
            gates = torch::empty({rows, Width}, x.options());
        else if (groups == 1)
            gates = two_row_tiles ? project_row_tiles(activation, up) : at::linear(activation, up);
        else
            gates = at::bmm(activation.expand({groups, rows, Rank}),
                            up.view({groups, Width / groups, Rank}).transpose(1, 2));
        const char* mix = groups == 1 ? "mix<4>" : (groups == 32 ? "mix<4, 32>" : "mix<4, 8>");
        LargeRuntime::submit(mix, (rows * H / 4 + 255) / 256, 256,
            normalized.data_ptr(), gates.data_ptr(), mixed[first].data_ptr(), rows);
    }
}

// The two row ranges have disjoint writes. Join the auxiliary stream before the caller can consume any output.
inline void run_large(const torch::Tensor& x, const torch::Tensor& residual, const torch::Tensor& prev,
                      const torch::Tensor& weight, const torch::Tensor& down, const torch::Tensor& up, float eps,
                      const torch::Tensor& mixed, const torch::Tensor& combined, const torch::Tensor& norm,
                      const torch::Tensor& inject) {
    const auto rows = x.size(0);
    // These batch sizes retain efficient BF16 GEMM tiles after the split.
    if (rows < 8192 || rows > 13312 || rows % 1024 || down.size(0) < (Projections + 7) / 8 * 8) {
        run_large_serial(x, residual, prev, weight, down, up, eps, mixed, combined, norm, inject);
        return;
    }
    const auto half = rows / 2;
    auto run_half = [&](int64_t first) {
        run_large_serial(x.narrow(0, first, half), residual.narrow(0, first, half), prev.narrow(0, first, half),
                         weight, down, up, eps, mixed.narrow(0, first, half), combined.narrow(0, first, half),
                         norm.narrow(0, first, half), inject.narrow(0, first, half));
    };
    if (is_compile_only()) {
        run_half(0);
        return;
    }

    const c10::impl::VirtualGuardImpl impl(x.device().type());
    const auto caller = impl.getStream(x.device());
    auto worker = impl.getStreamFromGlobalPool(x.device());
    if (worker == caller)
        worker = impl.getStreamFromGlobalPool(x.device());
    c10::Event ready(x.device().type()), finished(x.device().type());
    ready.record(caller);
    run_half(0);
    {
        const c10::StreamGuard guard(worker);
        ready.block(worker);
        try {
            run_half(half);
        } catch (...) {
            finished.record(worker);
            finished.block(caller);
            throw;
        }
        finished.record(worker);
    }
    finished.block(caller);
}

} // namespace deep_gemm::qwen38_hc
