#pragma once

#include <algorithm>

#include "../../jit/compiler.hpp"
#include "../../jit/kernel_runtime.hpp"
#include "../../utils/lazy_init.hpp"

#define DG_IHC_ARGS_ONLY
#include <deep_gemm/impls/ppu_mega_ihc.cuh>
#undef DG_IHC_ARGS_ONLY

namespace deep_gemm::ihc {

class Runtime final : public LaunchRuntime<Runtime> {
public:
    struct Args {
        LaunchArgs launch_args;
        ihc::Args kernel_args;
        Phase phase;
        bool vector_aligned = false;
    };

    static auto compile_key(const Args& args) {
        return std::make_tuple(args.phase, args.launch_args.block_dim.x, args.vector_aligned,
                               args.phase == Phase::MmaRow ? args.kernel_args.tokens : 0);
    }

    static std::shared_ptr<KernelRuntime> build(const Args& args) {
        static auto compiler = LazyInit<HGCCCompiler>([] { return std::make_shared<HGCCCompiler>(); });
        return compiler->build_cached<Runtime>(fmt::format("ppu_ihc_{}", device_name(args.phase)), args);
    }

    static std::string generate_impl(const Args& args) {
        const auto* op = device_name(args.phase);
        std::string specialization = args.phase == Phase::MmaFused
            ? (args.vector_aligned ? "<true>" : "<false>") : "";
        if (args.phase == Phase::MmaRow)
            specialization = fmt::format("<{}>", args.kernel_args.tokens);
        return fmt::format(R"(
#include <deep_gemm/impls/ppu_mega_ihc.cuh>
extern "C" __global__ __launch_bounds__({}) void ppu_ihc_{}(deep_gemm::ihc::Args args) {{
    deep_gemm::ihc::{}{}(args);
}}
)", args.launch_args.block_dim.x, op, op, specialization);
    }

    static void launch_impl(const KernelHandle& kernel, LaunchConfigHandle config, const Args& args) {
        LaunchAttrHandle cooperative{};
        if (args.phase == Phase::MmaFused) {
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
            cooperative.id = hggcLaunchAttributeCooperative;
            cooperative.val.cooperative = 1;
#else
            cooperative.id = HG_LAUNCH_ATTRIBUTE_COOPERATIVE;
            cooperative.value.cooperative = 1;
#endif
            config.attrs = &cooperative;
            config.numAttrs = 1;
        }
        DG_HGGC_UNIFIED_CHECK(launch_kernel(kernel, config, args.kernel_args));
    }

    static const char* device_name(Phase phase) {
        switch (phase) {
            case Phase::PostOE: return "post_oe";
            case Phase::GateMix: return "gate_mix";
            case Phase::GateMixNorm: return "gate_mix_norm";
            case Phase::MmaTile: return "mma_tile";
            case Phase::MmaRow: return "mma_row";
            case Phase::MmaRowStreamed: return "mma_row_streamed";
            case Phase::MmaFused: return "mma_fused";
        }
        DG_HOST_UNREACHABLE("Invalid iHC kernel phase");
    }
};

inline void launch(const ihc::Args& kernel_args, Phase phase, int blocks, int threads) {
    const Runtime::Args args{{dim3(blocks), dim3(threads), 0}, kernel_args, phase};
    Runtime::launch(Runtime::build(args), args);
}

inline bool launch_row_projection(const ihc::Args& kernel_args, bool vector_aligned) {
    if (!vector_aligned || !kernel_args.packed_fn)
        return false;
    const int rows = kernel_args.tokens;
    if (rows == 256) {
        constexpr int smem = kStreamedStages * kProjectionSplits * kStreamedRows * kStreamedVectors * sizeof(Bf16x8);
        const Runtime::Args args{{dim3(rows / kStreamedRows), dim3(kNormThreads), smem}, kernel_args, Phase::MmaRowStreamed};
        Runtime::launch(Runtime::build(args), args);
        return true;
    }
    if (rows != 32 && rows != 128)
        return false;
    const int rows_per_block = row_projection_tile(rows);
    const int smem = rows_per_block * kFeatures * sizeof(__ppu_bfloat16);
    const Runtime::Args args{{dim3(rows / rows_per_block), dim3(kNormThreads), smem},
                             kernel_args, Phase::MmaRow, true};
    Runtime::launch(Runtime::build(args), args);
    return true;
}

inline void launch_projection(const ihc::Args& kernel_args, bool vector_aligned) {
    const int tiles = 1 + (kernel_args.tokens - 1) / kMmaRows;
    if (device_runtime->get_prop()->cooperativeLaunch) {
        constexpr int threads = kProjectionThreads;
        Runtime::Args args{{dim3(1), dim3(threads), 0}, kernel_args, Phase::MmaFused, vector_aligned};
        const auto kernel = Runtime::build(args);
        int active_blocks_per_sm = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks_per_sm, kernel->kernel, threads, 0));
#else
        DG_HGGC_DRIVER_CHECK(lazy_hgOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks_per_sm, kernel->kernel, threads, 0));
#endif
        const int resident_tiles = active_blocks_per_sm * device_runtime->get_num_sms() / kProjectionSplits;
        if (resident_tiles > 0) {
            args.launch_args.grid_dim.x = std::min(tiles, resident_tiles) * kProjectionSplits;
            Runtime::launch(kernel, args);
            return;
        }
    }
    launch(kernel_args, Phase::MmaTile, tiles, kProjectionThreads);
}

} // namespace deep_gemm::ihc
