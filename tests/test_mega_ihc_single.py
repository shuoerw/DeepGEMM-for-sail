import pytest
import torch

import deep_gemm


def _m890_available():
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    return (props.major, props.minor) == (8, 9) and "M890" in props.name


pytestmark = pytest.mark.skipif(not _m890_available(), reason="requires an M890P")


def _reference(residual, fn, scale, base, previous, post, oe, mask, weight):
    x = residual
    if previous is not None:
        x = torch.addcmul(x.float(), previous[:, None].float(), post[:, :, None]).bfloat16()
    if oe:
        x = x.clone()
        for stream, value in enumerate(oe, start=4 - len(oe)):
            x[:, stream] = (x[:, stream].float() + torch.where(mask[:, None], 0., value.float())).bfloat16()
    flat = x.flatten(1).float().cpu().double()
    bits = fn.cpu().view(torch.int32)
    tf32 = ((bits + 4096) & ~8191).view(torch.float32).double()
    logits = ((flat @ tf32.T) * (flat.square().mean(1, keepdim=True) + 1e-6).rsqrt()).float().cuda()
    pre = (logits[:, :4] * scale[0] + base[:4]).sigmoid() + 1e-6
    next_post = (logits[:, 4:] * scale[1] + base[4:]).sigmoid() * 2
    raw = x[:, 0].float() * pre[:, 0, None]
    for stream in range(1, 4):
        raw = torch.addcmul(raw, x[:, stream].float(), pre[:, stream, None])
    raw = raw.bfloat16()
    output = raw
    if weight is not None:
        f = raw.float()
        output = (f * (f.square().mean(1, keepdim=True) + 1e-6).rsqrt() * weight).bfloat16()
    return x, output, next_post, raw


@pytest.mark.parametrize("tokens,with_post,oe_count,with_norm", [
    (0, False, 0, False),
    (1, False, 0, False),
    (8, True, 0, True),
    (8, True, 2, True),
    (16, False, 3, True),
])
def test_mega_ihc_single(tokens, with_post, oe_count, with_norm):
    torch.manual_seed(1926)
    x = torch.randn((tokens, 4, 4096), device="cuda", dtype=torch.bfloat16)
    fn = torch.randn((8, 16384), device=x.device) * .01
    scale = torch.tensor([.35, .7], device=x.device)
    base = torch.randn(8, device=x.device) * .2
    previous = torch.randn((tokens, 4096), device=x.device, dtype=x.dtype) if with_post else None
    old_post = torch.randn((tokens, 4), device=x.device).sigmoid() if with_post else None
    oe = tuple(torch.randn((tokens, 4096), device=x.device, dtype=x.dtype) for _ in range(oe_count))
    mask = torch.arange(tokens, device=x.device) % 3 == 0 if oe else None
    weight = torch.rand(4096, dtype=x.dtype, device=x.device) + .5 if with_norm else None
    completion = torch.zeros((tokens, 2), device=x.device, dtype=torch.int32)
    residual = torch.empty_like(x)
    output = x.new_empty((tokens, 4096))
    post = scale.new_empty((tokens, 4))
    raw = torch.empty_like(output) if with_norm else None

    def run():
        deep_gemm.mega_ihc(
            x, fn, scale, base, residual, output, post, completion,
            previous_branch=previous, previous_post=old_post, oe_streams=oe,
            oe_mask=mask, norm_weight=weight, raw_output=raw,
        )

    def verify():
        expected = _reference(x, fn, scale, base, previous, old_post, oe, mask, weight)
        torch.testing.assert_close(residual.view(torch.int16), expected[0].view(torch.int16), rtol=0, atol=0)
        torch.testing.assert_close(post, expected[2], rtol=2e-5, atol=5e-6)
        torch.testing.assert_close(output, expected[1], rtol=.016, atol=.001)
        if raw is not None:
            torch.testing.assert_close(raw, expected[3], rtol=.008, atol=.001)
        assert not completion.count_nonzero().item()

    run()
    verify()
    x.normal_()
    run()
    verify()

    if tokens == 8 and oe:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
            run()
        for _ in range(4):
            x.normal_()
            graph.replay()
            verify()


def test_mega_ihc_rejects_overlapping_residual():
    x = torch.empty(1, 4, 4096, dtype=torch.bfloat16, device="cuda")
    fn = torch.empty(8, 16384, device=x.device)
    scale = torch.empty(2, device=x.device)
    base = torch.empty(8, device=x.device)
    with pytest.raises(RuntimeError, match="memory location"):
        deep_gemm.mega_ihc(
            x, fn, scale, base, x, x.new_empty((1, 4096)), scale.new_empty((1, 4)),
            torch.zeros((1, 2), dtype=torch.int32, device=x.device),
        )
