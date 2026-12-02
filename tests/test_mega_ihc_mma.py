import pytest
import torch

import deep_gemm
from mega_ihc_reference import ihc_reference, requires_m890

pytestmark = requires_m890


@pytest.mark.parametrize(
    "tokens, split_size, offset, sm_budget",
    [(1, 256, 0, None), (16, 128, 0, None), (32, 256, 0, None), (64, 256, 0, None),
     (128, 512, 0, None), (128, 512, 2, None), (256, 256, 0, None),
     (513, 256, 0, None), (33, 256, 1, 1)],
)
@pytest.mark.parametrize("quantize", [False, True])
def test_packed_mma_ihc(tokens, split_size, offset, sm_budget, quantize, request):
    if sm_budget is not None:
        previous_budget = deep_gemm.get_num_sms()
        request.addfinalizer(lambda: deep_gemm.set_num_sms(previous_budget))
        deep_gemm.set_num_sms(sm_budget)
    torch.manual_seed(1298)
    device = torch.device("cuda", 0)
    x = torch.randn((tokens, 4, 4096), dtype=torch.bfloat16, device=device)
    if offset:
        x = x.new_empty(x.numel() + offset)[offset:].view_as(x).copy_(x)
    prev = torch.randn_like(x[:, 0]).contiguous()
    prev_post = torch.randn((tokens, 4), device=device).sigmoid()
    fn = torch.randn((8, 16384), device=device, dtype=torch.float32) * .025
    scale = torch.tensor([.57, .63], device=device)
    base = torch.randn(8, device=device)
    oe = (torch.randn_like(prev), torch.randn_like(prev))
    mask = torch.arange(tokens, device=device) % 3 == 0
    weight = torch.rand(4096, dtype=x.dtype, device=device) + .5
    residual = torch.empty_like(x)
    hidden = torch.empty_like(prev)
    post = torch.empty_like(prev_post)
    raw = torch.empty_like(prev)
    completion = torch.zeros((tokens, 2), dtype=torch.int32, device=device)
    packed_weights = deep_gemm.pack_ihc_tf32_weights(fn)
    if quantize:
        fp8 = (
            torch.empty_like(hidden, dtype=torch.float8_e4m3fn),
            torch.empty_strided(
                (tokens, 32), (1, (tokens + 3) // 4 * 4), dtype=torch.float32, device=device,
            ),
        )
    else:
        fp8 = None

    def run():
        deep_gemm.mega_ihc(
            x, fn, scale, base, residual, hidden, post, completion,
            previous_branch=prev, previous_post=prev_post, oe_streams=oe,
            oe_mask=mask, norm_weight=weight, raw_output=raw, tiled_projection=True,
            split_epilogue=True, packed_weights=packed_weights, fp8=fp8,
            mma_split_size=split_size,
        )

    def verify():
        x_ref, hidden_ref, post_ref, raw_ref = ihc_reference(
            x, fn, scale, base, prev, prev_post, oe, mask, weight,
        )
        torch.testing.assert_close(residual, x_ref, rtol=0, atol=0)
        torch.testing.assert_close(post, post_ref, rtol=3e-5, atol=5e-6)
        torch.testing.assert_close(hidden, hidden_ref, rtol=.016, atol=.001)
        torch.testing.assert_close(raw, raw_ref, rtol=.008, atol=.001)
        assert completion.count_nonzero().item() == 0
        if fp8 is not None:
            quant = pytest.importorskip("mimo_v3_ppu.quant").quant_row_fp8
            quantized, scales = quant(hidden)
            assert torch.equal(fp8[0].view(torch.uint8), quantized.view(torch.uint8))
            assert torch.equal(fp8[1].view(torch.int32), scales.view(torch.int32))

    run()
    verify()
    if quantize and (tokens == 32 or tokens >= 128 or sm_budget is not None):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
            run()
            torch.cuda.synchronize()
        kernels = [event for event in trace.events() if event.device_type == torch.autograd.DeviceType.CUDA]
        assert len(kernels) == 1, [event.name for event in kernels]
        if tokens in (32, 128, 256) and offset == 0 and sm_budget is None:
            expected = "ppu_ihc_mma_row_streamed" if tokens == 256 else "ppu_ihc_mma_row"
            assert kernels[0].name == expected

    if tokens >= 128 or sm_budget is not None:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
            run()
        for _ in range(4):
            prev.normal_()
            x.normal_()
            graph.replay()
            verify()
