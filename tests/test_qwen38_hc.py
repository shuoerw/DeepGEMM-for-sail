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
        (0, 0, True), (1, 0, False), (37, 28, True), (48, 0, True), (64, 28, False),
        (65, 0, False), (128, 60, True), (192, 60, False), (256, 0, False),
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
    if rows in (48, 64, 128, 192, 256):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = deep_gemm.qwen38_hc(*args)
        x.mul_(0.5)
        graph.replay()
    expected = reference(*args)
    for actual, target in zip(outputs, expected):
        torch.testing.assert_close(actual, target, atol=0.016, rtol=0.012)
