import pytest
import torch

import deep_gemm
from mega_ihc_reference import requires_m890

pytestmark = requires_m890


@pytest.mark.parametrize("rows,packed,oe_count", [
    (1, False, 0), (15, True, 1), (16, False, 0), (17, True, 3),
    (32, True, 0), (32, True, 2), (64, True, 0), (128, True, 2),
    (255, True, 0), (256, True, 1), (513, True, 3),
])
def test_matches_native_ihc(rows, packed, oe_count):
    native = pytest.importorskip("mimo_v3_ppu.native").native
    ihc = native("ihc")
    norm = native("norm_rope")
    quant = native("quant")
    torch.manual_seed(20261201 + rows)
    device = torch.device("cuda")
    x = torch.randn(rows, 4, 4096, device=device, dtype=torch.bfloat16)
    branch = torch.randn_like(x[:, 0]).contiguous()
    previous = torch.randn(rows, 4, device=device).sigmoid()
    streams = [torch.randn_like(branch) for _ in range(oe_count)]
    mask = torch.arange(rows, device=device) % 3 == 0 if streams else None
    fn = torch.randn(8, 16384, device=device) * 0.02
    scale = torch.randn(2, device=device)
    base = torch.randn(8, device=device)
    weight = torch.randn_like(x[0, 0])
    # Cover the zero and saturated-gain branches of group128 quantization.
    weight[:128] = 0
    weight[128:256] = 2.0 ** -125

    reference = ihc.mhc_post_fwd(x, previous, branch)
    for index, stream in enumerate(streams, start=4 - oe_count):
        value = reference[:, index].float() + torch.where(mask[:, None], 0., stream.float())
        reference[:, index].copy_(value.bfloat16())
    mixes = ihc.mhc_pre_norm_fn_fwd(reference, fn, 1e-6, False)[0]
    pre, expected_post = ihc.mhc_pre_split_mixes_fwd(mixes, scale, base, 2., 1e-6)
    expected_raw = ihc.mhc_pre_apply_mix_fwd(reference, pre)
    expected_hidden = norm.rmsnorm_fwd(expected_raw, weight, 1e-6)[0]
    _, _, buffer = quant.quant_row_fp8(expected_hidden, False)
    expected_fp8 = buffer[:rows * 4096].view(torch.uint8).reshape(rows, 4096)
    expected_scales = buffer[rows * 4096:].view(torch.float32).reshape(32, -1).T[:rows]
    residual, hidden, raw = torch.empty_like(x), torch.empty_like(branch), torch.empty_like(branch)
    post = torch.empty_like(previous)
    completion = torch.zeros(rows, 2, device=device, dtype=torch.int32)
    fp8 = torch.empty_like(hidden, dtype=torch.float8_e4m3fn)
    scales = torch.empty_strided((rows, 32), (1, (rows + 3) // 4 * 4), device=device)
    deep_gemm.mega_ihc(
        x, fn, scale, base, residual, hidden, post, completion,
        previous_branch=branch, previous_post=previous, oe_streams=streams,
        oe_mask=mask, norm_weight=weight, raw_output=raw, fp8=(fp8, scales),
        tiled_projection=packed, split_epilogue=packed,
        packed_weights=deep_gemm.pack_ihc_tf32_weights(fn) if packed else None,
    )
    for actual, expected, dtype in (
        (residual, reference, torch.int16), (hidden, expected_hidden, torch.int16),
        (post, expected_post, torch.int32), (raw, expected_raw, torch.int16),
        (fp8, expected_fp8, torch.uint8), (scales, expected_scales, torch.int32),
    ):
        assert torch.equal(actual.view(dtype), expected.view(dtype))
    assert completion.count_nonzero().item() == 0
