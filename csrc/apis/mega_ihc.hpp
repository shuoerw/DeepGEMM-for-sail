#pragma once

#include <ATen/MemoryOverlap.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>
#include <torch/python.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "../jit_kernels/impls/mega_ihc.hpp"

namespace deep_gemm::mega_ihc {

using namespace ihc;

static int check_residual(const torch::Tensor& residual) {
    DG_HOST_ASSERT(residual.is_cuda() && residual.dim() == 3 &&
                   residual.size(1) == kStreams && residual.size(2) == kHidden);
    DG_HOST_ASSERT(residual.scalar_type() == torch::kBFloat16 && residual.is_contiguous());
    DG_HOST_ASSERT(residual.size(0) <= std::numeric_limits<int>::max() / (kStreams * kBlocksPerRow));
    const auto* prop = at::cuda::getDeviceProperties(residual.get_device());
    DG_HOST_ASSERT(prop->major == 8 && prop->minor == 9 &&
                   std::string(prop->name).find("M890") != std::string::npos);
    return static_cast<int>(residual.size(0));
}

static void check(const torch::Tensor& tensor, at::IntArrayRef shape,
                  torch::ScalarType dtype, const torch::Tensor& residual) {
    DG_HOST_ASSERT(tensor.sizes() == shape && tensor.scalar_type() == dtype);
    DG_HOST_ASSERT(tensor.is_contiguous() && tensor.device() == residual.device());
}

static __ppu_bfloat16* bf16_ptr(const torch::Tensor& tensor) {
    return reinterpret_cast<__ppu_bfloat16*>(tensor.data_ptr());
}

using QuantOutput = std::optional<std::pair<torch::Tensor, torch::Tensor>>;

static void set_fp8_output(Args& args, const QuantOutput& fp8,
                           const torch::Tensor& residual) {
    if (!fp8)
        return;
    const auto& [data, scales] = *fp8;
    const int64_t tokens = residual.size(0);
    const int64_t stride = (tokens + 3) / 4 * 4;
    check(data, {tokens, kHidden}, torch::kFloat8_e4m3fn, residual);
    DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(data.data_ptr()) % alignof(uint64_t) == 0);
    DG_HOST_ASSERT(scales.sizes() == at::IntArrayRef({tokens, kHidden / kQuantGroup}) &&
                   scales.scalar_type() == torch::kFloat && scales.device() == residual.device() &&
                   scales.stride(0) == 1 && scales.stride(1) == stride);
    at::assert_no_overlap(data, scales);
    args.fp8_output = static_cast<uint8_t*>(data.data_ptr());
    args.fp8_scales = scales.data_ptr<float>();
    args.fp8_scale_stride = stride;
}

static void post_oe(const torch::Tensor& residual, const torch::Tensor& output,
                    const std::vector<torch::Tensor>& oe_streams,
                    const std::optional<torch::Tensor>& previous_branch,
                    const std::optional<torch::Tensor>& previous_post,
                    const std::optional<torch::Tensor>& oe_mask) {
    const int64_t tokens = check_residual(residual);
    DG_HOST_ASSERT(!oe_streams.empty() && oe_streams.size() < kStreams);
    DG_HOST_ASSERT(previous_branch.has_value() == previous_post.has_value());
    check(output, {tokens, kStreams, kHidden}, torch::kBFloat16, residual);
    at::assert_no_overlap(output, residual);

    Args args{};
    args.residual = bf16_ptr(residual);
    args.output = bf16_ptr(output);
    if (previous_branch) {
        check(*previous_branch, {tokens, kHidden}, torch::kBFloat16, residual);
        check(*previous_post, {tokens, kStreams}, torch::kFloat, residual);
        at::assert_no_overlap(output, *previous_branch);
        at::assert_no_overlap(output, *previous_post);
        args.previous_branch = bf16_ptr(*previous_branch);
        args.previous_post = previous_post->data_ptr<float>();
    }
    for (size_t i = 0; i < oe_streams.size(); ++i) {
        const auto& stream = oe_streams[i];
        check(stream, {tokens, kHidden}, torch::kBFloat16, residual);
        at::assert_no_overlap(output, stream);
        args.oe[kStreams - oe_streams.size() + i] = bf16_ptr(stream);
    }
    if (oe_mask) {
        check(*oe_mask, {tokens}, torch::kBool, residual);
        at::assert_no_overlap(output, *oe_mask);
        args.oe_mask = oe_mask->data_ptr<bool>();
    }
    if (tokens) {
        const c10::cuda::CUDAGuard guard(residual.device());
        launch(args, static_cast<int>(tokens), Phase::PostOE);
    }
}

static void gate_mix_impl(const torch::Tensor& residual, const torch::Tensor& mixes,
                          const torch::Tensor& scale, const torch::Tensor& base,
                          const torch::Tensor& output, const torch::Tensor& post,
                          const std::optional<torch::Tensor>& norm_weight,
                          const std::optional<torch::Tensor>& raw_output,
                          float norm_eps, float pre_eps, float post_scale,
                          const QuantOutput& fp8 = std::nullopt) {
    const int64_t tokens = check_residual(residual);
    DG_HOST_ASSERT(std::isfinite(pre_eps) && std::isfinite(post_scale));
    DG_HOST_ASSERT((!raw_output && !fp8) || norm_weight);
    check(mixes, {tokens, kGates}, torch::kFloat, residual);
    check(scale, {2}, torch::kFloat, residual);
    check(base, {kGates}, torch::kFloat, residual);
    check(output, {tokens, kHidden}, torch::kBFloat16, residual);
    check(post, {tokens, kStreams}, torch::kFloat, residual);
    at::assert_no_overlap(output, post);
    for (const auto& input : {residual, mixes, scale, base}) {
        at::assert_no_overlap(output, input);
        at::assert_no_overlap(post, input);
        if (raw_output)
            at::assert_no_overlap(*raw_output, input);
    }
    if (norm_weight) {
        DG_HOST_ASSERT(std::isfinite(norm_eps) && norm_eps > 0);
        check(*norm_weight, {kHidden}, torch::kBFloat16, residual);
        at::assert_no_overlap(output, *norm_weight);
        at::assert_no_overlap(post, *norm_weight);
    }
    if (raw_output) {
        check(*raw_output, {tokens, kHidden}, torch::kBFloat16, residual);
        at::assert_no_overlap(*raw_output, output);
        at::assert_no_overlap(*raw_output, post);
        at::assert_no_overlap(*raw_output, *norm_weight);
    }
    Args args{};
    set_fp8_output(args, fp8, residual);
    if (fp8) {
        for (const auto& buffer : {fp8->first, fp8->second}) {
            for (const auto& input : {residual, mixes, scale, base, output, post, *norm_weight})
                at::assert_no_overlap(buffer, input);
            if (raw_output)
                at::assert_no_overlap(buffer, *raw_output);
        }
    }
    if (tokens == 0)
        return;

    const c10::cuda::CUDAGuard guard(residual.device());
    args.residual = bf16_ptr(residual);
    args.mixes = mixes.data_ptr<float>();
    args.scale = scale.data_ptr<float>();
    args.base = base.data_ptr<float>();
    args.output = bf16_ptr(output);
    args.post = post.data_ptr<float>();
    args.pre_eps = pre_eps;
    args.post_scale = post_scale;
    args.norm_weight = norm_weight ? bf16_ptr(*norm_weight) : nullptr;
    args.raw_output = raw_output ? bf16_ptr(*raw_output) : nullptr;
    args.norm_eps = norm_eps;
    launch(args, static_cast<int>(tokens), norm_weight ? Phase::GateMixNorm : Phase::GateMix);
}

static void gate_mix(const torch::Tensor& residual, const torch::Tensor& mixes,
                     const torch::Tensor& scale, const torch::Tensor& base,
                     const torch::Tensor& raw_output, const torch::Tensor& post,
                     float pre_eps, float post_scale) {
    gate_mix_impl(residual, mixes, scale, base, raw_output, post, std::nullopt,
                  std::nullopt, 0.f, pre_eps, post_scale);
}

static void gate_mix_norm(const torch::Tensor& residual, const torch::Tensor& mixes,
                          const torch::Tensor& scale, const torch::Tensor& base,
                          const torch::Tensor& norm_weight, const torch::Tensor& output,
                          const torch::Tensor& post, const std::optional<torch::Tensor>& raw_output,
                          float norm_eps, float pre_eps, float post_scale, const QuantOutput& fp8) {
    gate_mix_impl(residual, mixes, scale, base, output, post, norm_weight, raw_output,
                  norm_eps, pre_eps, post_scale, fp8);
}

static void mega(const torch::Tensor& residual, const torch::Tensor& fn,
                 const torch::Tensor& scale, const torch::Tensor& base,
                 const torch::Tensor& new_residual, const torch::Tensor& output,
                 const torch::Tensor& post, const torch::Tensor& completion,
                 float gate_norm_eps, float pre_eps, float post_scale, float norm_eps,
                 const std::optional<torch::Tensor>& norm_weight,
                 const std::optional<torch::Tensor>& previous_branch,
                 const std::optional<torch::Tensor>& previous_post,
                 const std::vector<torch::Tensor>& oe_streams,
                 const std::optional<torch::Tensor>& oe_mask,
                 const std::optional<torch::Tensor>& raw_output, const QuantOutput& fp8,
                 bool tiled_projection, bool split_epilogue,
                 const std::optional<torch::Tensor>& packed_weights, int mma_split_size) {
    const int64_t tokens = check_residual(residual);
    DG_HOST_ASSERT(std::isfinite(gate_norm_eps) && gate_norm_eps > 0 &&
                   std::isfinite(norm_eps) && norm_eps > 0 &&
                   std::isfinite(pre_eps) && std::isfinite(post_scale));
    DG_HOST_ASSERT(previous_branch.has_value() == previous_post.has_value());
    DG_HOST_ASSERT(oe_streams.size() < kStreams && (!oe_mask || !oe_streams.empty()));
    DG_HOST_ASSERT((!raw_output && !fp8) || norm_weight);
    check(fn, {kGates, kFeatures}, torch::kFloat, residual);
    check(scale, {2}, torch::kFloat, residual);
    check(base, {kGates}, torch::kFloat, residual);
    check(new_residual, {tokens, kStreams, kHidden}, torch::kBFloat16, residual);
    check(output, {tokens, kHidden}, torch::kBFloat16, residual);
    check(post, {tokens, kStreams}, torch::kFloat, residual);
    DG_HOST_ASSERT(completion.dim() == 2 && completion.size(0) >= tokens);
    check(completion, {completion.size(0), 2}, torch::kInt, residual);
    if (norm_weight)
        check(*norm_weight, {kHidden}, torch::kBFloat16, residual);
    if (previous_branch) {
        check(*previous_branch, {tokens, kHidden}, torch::kBFloat16, residual);
        check(*previous_post, {tokens, kStreams}, torch::kFloat, residual);
    }
    for (const auto& stream : oe_streams)
        check(stream, {tokens, kHidden}, torch::kBFloat16, residual);
    if (oe_mask)
        check(*oe_mask, {tokens}, torch::kBool, residual);
    if (raw_output)
        check(*raw_output, {tokens, kHidden}, torch::kBFloat16, residual);
    Args args{};
    set_fp8_output(args, fp8, residual);
    if (tokens == 0)
        return;

    const std::array<const torch::Tensor*, 7> outputs{
        &new_residual, &output, &post, &completion, raw_output ? &*raw_output : nullptr,
        fp8 ? &fp8->first : nullptr, fp8 ? &fp8->second : nullptr};
    if (packed_weights) {
        DG_HOST_ASSERT(tiled_projection && split_epilogue);
        check(*packed_weights, {kFeatures / 8, kGates, 4, 2}, torch::kInt, residual);
        DG_HOST_ASSERT(reinterpret_cast<uintptr_t>(packed_weights->data_ptr()) % alignof(uint64_t) == 0);
        DG_HOST_ASSERT(mma_split_size == 128 || mma_split_size == 256 || mma_split_size == 512);
    }
    const std::array<const torch::Tensor*, 9> inputs{
        &residual, &fn, &scale, &base, norm_weight ? &*norm_weight : nullptr,
        previous_branch ? &*previous_branch : nullptr,
        previous_post ? &*previous_post : nullptr, oe_mask ? &*oe_mask : nullptr,
        packed_weights ? &*packed_weights : nullptr};
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (!outputs[i])
            continue;
        for (size_t j = 0; j < i; ++j)
            if (outputs[j])
                at::assert_no_overlap(*outputs[i], *outputs[j]);
        for (const auto* input : inputs)
            if (input)
                at::assert_no_overlap(*outputs[i], *input);
        for (const auto& stream : oe_streams)
            at::assert_no_overlap(*outputs[i], stream);
    }

    const c10::cuda::CUDAGuard guard(residual.device());
    const auto aligned = [](const torch::Tensor& value) {
        return reinterpret_cast<uintptr_t>(value.data_ptr()) % alignof(uint32_t) == 0;
    };
    // The MMA kernel loads and stores adjacent BF16 pairs.
    const bool use_mma = packed_weights && tokens <= 256 && tokens % kMmaRows == 0 &&
        aligned(residual) && aligned(new_residual) &&
        (!previous_branch || aligned(*previous_branch)) &&
        std::all_of(oe_streams.begin(), oe_streams.end(), aligned);
    const int splits = use_mma ? kFeatures / mma_split_size : kSplits;
    const auto partials = torch::empty({tokens, splits, kGates + 1}, fn.options());
    args.packed_fn = use_mma ? reinterpret_cast<const uint32_t*>(packed_weights->data_ptr<int>()) : nullptr;
    args.residual = bf16_ptr(residual);
    args.fn = fn.data_ptr<float>();
    args.scale = scale.data_ptr<float>();
    args.base = base.data_ptr<float>();
    args.new_residual = bf16_ptr(new_residual);
    args.output = bf16_ptr(output);
    args.post = post.data_ptr<float>();
    args.partials = partials.data_ptr<float>();
    args.completion = completion.data_ptr<int>();
    args.gate_norm_eps = gate_norm_eps;
    args.pre_eps = pre_eps;
    args.post_scale = post_scale;
    args.norm_eps = norm_eps;
    args.norm_weight = norm_weight ? bf16_ptr(*norm_weight) : nullptr;
    args.previous_branch = previous_branch ? bf16_ptr(*previous_branch) : nullptr;
    args.previous_post = previous_post ? previous_post->data_ptr<float>() : nullptr;
    args.oe_mask = oe_mask ? oe_mask->data_ptr<bool>() : nullptr;
    args.raw_output = raw_output ? bf16_ptr(*raw_output) : nullptr;
    for (size_t i = 0; i < oe_streams.size(); ++i)
        args.oe[kStreams - oe_streams.size() + i] = bf16_ptr(oe_streams[i]);
    if (use_mma) {
        const auto vector_aligned = [](const void* ptr) {
            return reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
        };
        if (device_runtime->get_prop()->cooperativeLaunch &&
            vector_aligned(args.residual) && vector_aligned(args.new_residual) &&
            vector_aligned(args.previous_branch) && vector_aligned(args.norm_weight) &&
            std::all_of(std::begin(args.oe), std::end(args.oe), vector_aligned) &&
            launch(args, static_cast<int>(tokens), Phase::MmaFused, mma_split_size))
            return;
        launch(args, static_cast<int>(tokens), Phase::MmaDirectProject, mma_split_size);
        launch(args, static_cast<int>(tokens), Phase::MmaFinish, mma_split_size);
    } else {
        launch(args, static_cast<int>(tokens), Phase::Mega);
    }
}

static void register_apis(pybind11::module_& m) {
    m.def("ihc_post_oe", &post_oe, py::arg("residual"), py::arg("output"), py::arg("oe_streams"),
          py::arg("previous_branch") = std::nullopt, py::arg("previous_post") = std::nullopt,
          py::arg("oe_mask") = std::nullopt);
    m.def("ihc_gate_mix", &gate_mix, py::arg("residual"), py::arg("mixes"), py::arg("scale"),
          py::arg("base"), py::arg("raw_output"), py::arg("post"),
          py::arg("pre_eps") = 1e-6f, py::arg("post_scale") = 2.0f);
    m.def("ihc_gate_mix_norm", &gate_mix_norm, py::arg("residual"), py::arg("mixes"),
          py::arg("scale"), py::arg("base"), py::arg("norm_weight"), py::arg("output"),
          py::arg("post"), py::arg("raw_output") = std::nullopt, py::arg("norm_eps") = 1e-6f,
          py::arg("pre_eps") = 1e-6f, py::arg("post_scale") = 2.0f,
          py::arg("fp8") = std::nullopt);
    m.def("mega_ihc", &mega, py::arg("residual"), py::arg("fn"), py::arg("scale"), py::arg("base"),
          py::arg("new_residual"), py::arg("output"), py::arg("post"), py::arg("completion"),
          py::arg("gate_norm_eps") = 1e-6f, py::arg("pre_eps") = 1e-6f,
          py::arg("post_scale") = 2.f, py::arg("norm_eps") = 1e-6f,
          py::arg("norm_weight") = std::nullopt, py::arg("previous_branch") = std::nullopt,
          py::arg("previous_post") = std::nullopt, py::arg("oe_streams") = std::vector<torch::Tensor>{},
          py::arg("oe_mask") = std::nullopt, py::arg("raw_output") = std::nullopt,
          py::arg("fp8") = std::nullopt, py::arg("tiled_projection") = false,
          py::arg("split_epilogue") = false, py::arg("packed_weights") = std::nullopt,
          py::arg("mma_split_size") = 256);
}

} // namespace deep_gemm::mega_ihc
