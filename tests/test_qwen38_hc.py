import pytest
import torch
import torch.nn.functional as F

import deep_gemm


def reference(x, residual, prev, weight, down, up, eps):
    rows, hidden = x.shape
    streams, rank = 4, 320
    residual = residual.reshape(rows, streams, hidden)
    gate = 2 * prev.float().sigmoid().unsqueeze(-1)
    combined = torch.addcmul(residual.float(), gate, x[:, None, :].float()).bfloat16()
    value = combined.float()
    inv = (value.square().mean(-1, keepdim=True) + eps).rsqrt()
    norm = (value * inv * (1 + weight.float().view(-1, hidden))).bfloat16()
    flat = norm.reshape(rows, streams * hidden)
    projection = F.linear(flat, down[:rank + streams])
    act = F.silu(projection[:, :rank].float()).bfloat16()
    mix_gate = F.linear(act, up).view(rows, streams, hidden).float().sigmoid()
    mixed = (norm.float() * mix_gate).mean(1).bfloat16()
    return mixed, combined.reshape_as(flat), flat, projection[:, rank:]


@pytest.mark.parametrize(
    "rows,padding,shared_norm",
    [
        (0, 0, True), (1, 0, False), (3, 0, True), (8, 4, False), (15, 0, False), (16, 0, True), (17, 0, False), (32, 4, False), (37, 28, True), (49, 0, True), (48, 0, True), (64, 28, False),
        (65, 0, False), (96, 4, True), (128, 60, True), (192, 60, False), (256, 0, False),
        (257, 1, True), (512, 4, False), (1025, 0, True), (3073, 1, False), (4096, 28, False),
        (8192, 4, True),
    ],
)
def test_qwen38_hc(rows, padding, shared_norm):
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "ZW-M890P":
        pytest.skip("requires PPU0015")
    rng = torch.Generator(device="cuda").manual_seed(93 + rows)

    def rand(*shape, scale=1.0):
        return (torch.randn(shape, device="cuda", generator=rng) * scale).bfloat16()

    x, residual, prev = rand(rows, 2560), rand(rows, 10240), rand(rows, 4)
    weight = rand(2560 if shared_norm else 10240, scale=0.1)
    down, up = rand(324 + padding, 10240, scale=0.01), rand(10240, 320, scale=0.05)
    args = (x, residual, prev, weight, down, up, 1e-6)
    outputs = deep_gemm.qwen38_hc(*args)
    packed_outputs = None
    if 0 < rows <= 64 or rows in (96, 128, 192, 256):
        packed_up = deep_gemm.pack_qwen38_hc_up(up)
        assert torch.equal(packed_up.permute(3, 0, 2, 4, 1, 5).reshape_as(up), up)
        packed_args = (*args[:5], packed_up, args[-1])
        deep_gemm.qwen38_hc(*packed_args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = deep_gemm.qwen38_hc(*args)
            packed_outputs = deep_gemm.qwen38_hc(*packed_args)
        x.mul_(0.5)
        graph.replay()
    elif rows:
        with pytest.raises(RuntimeError, match="packed HC supports"):
            deep_gemm.qwen38_hc(*args[:5], deep_gemm.pack_qwen38_hc_up(up), args[-1])
        if rows > 256:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = deep_gemm.qwen38_hc(*args)
            x.mul_(0.5)
            graph.replay()
    expected = reference(*args)
    if packed_outputs is not None:
        for actual, target in zip(packed_outputs, expected):
            torch.testing.assert_close(actual, target, atol=0.016, rtol=0.012)
    for actual, target in zip(outputs, expected):
        torch.testing.assert_close(actual, target, atol=0.016, rtol=0.012)
