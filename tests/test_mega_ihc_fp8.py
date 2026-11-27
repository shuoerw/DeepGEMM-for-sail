import pytest
import torch

import deep_gemm


@pytest.mark.parametrize("backend", ["epilogue", "mega"])
@pytest.mark.parametrize("tokens", [1, 8, 13])
def test_ihc_quantized_output(backend, tokens):
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires M890P")
    quant = pytest.importorskip("mimo_v3_ppu.quant").quant_row_fp8
    torch.manual_seed(217)
    device = torch.device("cuda", 0)
    shape = (tokens, 4096)
    x = torch.randn((tokens, 4, 4096), device=device, dtype=torch.bfloat16)
    fn = torch.randn((8, 16384), device=device) * 0.01
    mixes = torch.randn((tokens, 8), device=device)
    scale = torch.tensor([0.5, 0.7], device=device)
    base = torch.randn(8, device=device)
    weight = torch.rand(4096, device=device, dtype=torch.bfloat16)
    weight[:128] = 0
    weight[128:256] *= 0.001
    weight[256:384] *= 1000
    output, control = (torch.empty(shape, device=device, dtype=x.dtype) for _ in range(2))
    post = torch.empty((tokens, 4), device=device)
    fp8 = (
        torch.empty(shape, device=device, dtype=torch.float8_e4m3fn),
        torch.empty_strided((tokens, 32), (1, (tokens + 3) // 4 * 4), device=device),
    )
    residual = torch.empty_like(x)
    completion = torch.zeros((tokens, 2), device=device, dtype=torch.int32)

    def run(dest, quantized=None):
        if backend == "epilogue":
            deep_gemm.ihc_gate_mix_norm(
                x, mixes, scale, base, weight, dest, post, fp8=quantized
            )
        else:
            deep_gemm.mega_ihc(
                x, fn, scale, base, residual, dest, post, completion,
                norm_weight=weight, fp8=quantized,
            )

    def verify():
        run(control)
        expected, scales = quant(control)
        torch.testing.assert_close(output.view(torch.int16), control.view(torch.int16), rtol=0, atol=0)
        torch.testing.assert_close(fp8[0].view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
        torch.testing.assert_close(fp8[1].view(torch.int32), scales.view(torch.int32), rtol=0, atol=0)

    run(output, fp8)
    verify()
    if tokens == 8:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(output, fp8)
        for _ in range(3):
            x.normal_()
            graph.replay()
            verify()
