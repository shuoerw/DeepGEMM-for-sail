import pytest
import torch

import deep_gemm


def _m890_available():
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    return (props.major, props.minor) == (8, 9) and "M890" in props.name


pytestmark = pytest.mark.skipif(not _m890_available(), reason="requires an M890 PPU")


@pytest.mark.parametrize("tokens", [0, 1, 8, 16, 1024])
def test_ihc_gate_mix(tokens):
    torch.manual_seed(2026)
    x = torch.randn(tokens, 4, 4096, device="cuda", dtype=torch.bfloat16)
    mixes = torch.randn(tokens, 8, device="cuda", dtype=torch.float32)
    scale = torch.tensor([0.31, 0.71], device=x.device)
    base = torch.randn(8, device=x.device)
    raw = x.new_empty((tokens, 4096))
    post = mixes.new_empty((tokens, 4))
    gates = torch.addcmul(base.expand_as(mixes), mixes, scale.repeat_interleave(4)).sigmoid()
    pre = (gates[:, :4] + 1e-6).unsqueeze(-1)
    mix = x[:, 0].float() * pre[:, 0]
    for stream in range(1, 4):
        mix = torch.addcmul(mix, x[:, stream].float(), pre[:, stream])

    def run():
        deep_gemm.ihc_gate_mix(x, mixes, scale, base, raw, post)

    run()
    torch.testing.assert_close(raw, mix.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(post, gates[:, 4:] * 2, rtol=0, atol=0)
    if tokens == 8:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        raw.zero_()
        post.zero_()
        graph.replay()
        torch.testing.assert_close(raw, mix.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(post, gates[:, 4:] * 2, rtol=0, atol=0)


@pytest.mark.parametrize("tokens,save_raw,offset", [(0, False, False), (8, False, False), (8, True, True)])
def test_ihc_gate_mix_norm(tokens, save_raw, offset):
    torch.manual_seed(845)
    x = torch.empty(tokens * 4 * 4096 + int(offset), device="cuda", dtype=torch.bfloat16)[int(offset):]
    x = x.view(tokens, 4, 4096).normal_()
    mixes = torch.randn(tokens, 8, device=x.device)
    scale = torch.tensor([0.31, 0.71], device=x.device)
    base = torch.randn(8, device=x.device)
    weight = torch.rand(4096, device=x.device, dtype=x.dtype) + 0.5
    raw = x.new_empty((tokens, 4096))
    post = mixes.new_empty((tokens, 4))
    deep_gemm.ihc_gate_mix(x, mixes, scale, base, raw, post)

    # Preserve the descending reduction over 16 warps of 32 threads.
    squares = raw.float().square().reshape(tokens, 16, 32, 8)
    partial = squares[..., 0].clone()
    for i in range(1, 8):
        partial += squares[..., i]
    for width in (16, 8, 4, 2, 1):
        partial = partial[..., :width] + partial[..., width:]
    partial = partial.squeeze(-1)
    for width in (8, 4, 2, 1):
        partial = partial[..., :width] + partial[..., width:]
    eps = 2e-5
    expected = (raw.float() * (partial / 4096 + eps).rsqrt() * weight.float()).bfloat16()

    output = torch.empty_like(raw)
    pre_norm = torch.empty_like(raw) if save_raw else None
    fused_post = torch.empty_like(post)
    deep_gemm.ihc_gate_mix_norm(x, mixes, scale, base, weight, output, fused_post,
                              raw_output=pre_norm, norm_eps=eps)
    torch.testing.assert_close(output.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)
    torch.testing.assert_close(fused_post.view(torch.int32), post.view(torch.int32), rtol=0, atol=0)
    if save_raw:
        torch.testing.assert_close(pre_norm.view(torch.int16), raw.view(torch.int16), rtol=0, atol=0)


@pytest.mark.parametrize("previous,streams", [(False, 1), (True, 2), (True, 3)])
def test_ihc_post_oe(previous, streams):
    torch.manual_seed(620)
    x = torch.randn(8, 4, 4096, device="cuda", dtype=torch.bfloat16)
    x[:, -1, 0] = -0.0
    oe = [torch.randn_like(x[:, 0]).contiguous() for _ in range(streams)]
    mask = torch.arange(8, device=x.device) % 3 == 0
    if previous:
        branch = torch.randn_like(x[:, 0]).contiguous()
        post = torch.randn(8, 4, device=x.device)
        expected = torch.addcmul(x.float(), branch[:, None, :].float(), post[:, :, None]).bfloat16()
    else:
        branch = post = None
        expected = x.clone()
    for i, stream in enumerate(oe, 4 - streams):
        contribution = torch.where(mask[:, None], 0.0, stream.float())
        expected[:, i] = (expected[:, i].float() + contribution).bfloat16()

    output = torch.empty_like(x)
    deep_gemm.ihc_post_oe(x, output, oe, branch, post, mask)
    torch.testing.assert_close(output.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)


def test_ihc_post_oe_rejects_overlapping_output():
    x = torch.empty(8, 4, 4096, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="memory location"):
        deep_gemm.ihc_post_oe(x, x, [x.new_empty((8, 4096))])
