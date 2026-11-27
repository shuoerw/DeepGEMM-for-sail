#pragma once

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
        int split_size;
    };

    static auto compile_key(const Args& args) {
        return std::make_tuple(args.phase, args.split_size);
    }

    static std::string generate_impl(const Args& args) {
        const auto* op = device_name(args.phase);
        const auto impl = (args.phase == Phase::MmaDirectProject || args.phase == Phase::MmaFinish ||
                           args.phase == Phase::MmaFused)
            ? fmt::format("{}<{}>", op, args.split_size) : std::string(op);
        return fmt::format(R"(
#include <deep_gemm/impls/ppu_mega_ihc.cuh>
extern "C" __global__ __launch_bounds__({}) void ppu_ihc_{}(deep_gemm::ihc::Args args) {{
    deep_gemm::ihc::{}(args);
}}
)", args.launch_args.block_dim.x, op, impl);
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
            case Phase::Mega: return "mega";
            case Phase::MmaDirectProject: return "mma_direct_project";
            case Phase::MmaFused: return "mma_fused";
            case Phase::MmaFinish: return "mma_finish";
        }
        DG_HOST_UNREACHABLE("Invalid iHC kernel phase");
    }
};

inline bool launch(const ihc::Args& kernel_args, int tokens, Phase phase, int split_size = 0) {
    static auto compiler = LazyInit<HGCCCompiler>([] { return std::make_shared<HGCCCompiler>(); });
    int blocks = tokens;
    int threads = kThreads;
    switch (phase) {
        case Phase::PostOE: blocks *= kStreams * kBlocksPerRow; break;
        case Phase::GateMix: blocks *= kBlocksPerRow; break;
        case Phase::GateMixNorm: threads = kNormThreads; break;
        case Phase::Mega: blocks *= kSplits; break;
        case Phase::MmaDirectProject:
            blocks = tokens / kMmaRows * (kFeatures / split_size);
            break;
        case Phase::MmaFinish: threads = kNormThreads; break;
        case Phase::MmaFused:
            threads = 2 * kThreads;
            blocks = tokens / kMmaRows * (kFeatures / split_size / 2);
            break;
    }
    const Runtime::Args args{{dim3(blocks), dim3(threads), 0}, kernel_args, phase, split_size};
    const auto kernel = compiler->build_cached<Runtime>(
        fmt::format("ppu_ihc_{}", Runtime::device_name(phase)), args);
    if (phase == Phase::MmaFused) {
        int active_blocks = 0;
#if HGGCRT_VERSION >= 12080 && defined(DG_JIT_USE_RUNTIME_API)
        DG_HGGC_RUNTIME_CHECK(hggcOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, kernel->kernel, threads, 0));
#else
        DG_HGGC_DRIVER_CHECK(lazy_hgOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_blocks, kernel->kernel, threads, 0));
#endif
        if (blocks > int64_t(active_blocks) * device_runtime->get_num_sms())
            return false;
    }
    Runtime::launch(kernel, args);
    return true;
}

} // namespace deep_gemm::ihc
