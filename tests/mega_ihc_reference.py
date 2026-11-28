import pytest
import torch


def _m890_available():
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    return (props.major, props.minor) == (8, 9) and "M890" in props.name


requires_m890 = pytest.mark.skipif(not _m890_available(), reason="requires an M890P")


def ihc_reference(residual, fn, scale, base, previous, post, oe, mask, weight):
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
