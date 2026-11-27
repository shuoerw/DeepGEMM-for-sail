"""Weight layout for the MiMo V3 TF32 iHC projection."""
import torch


def pack_ihc_tf32_weights(weights: torch.Tensor) -> torch.Tensor:
    """Pack the folded [8, 16384] FP32 matrix for reuse on every forward."""
    if weights.dtype != torch.float32 or weights.shape != (8, 16384):
        raise ValueError("iHC projection weights must be FP32 [8, 16384]")
    bits = weights.contiguous().view(torch.int32)
    finite = (bits & 0x7f800000) != 0x7f800000
    tf32 = torch.where(finite, (bits + 0x1000) & ~0x1fff, bits)
    # Each warp reads one 8-feature chunk. Each lane reads two K positions
    # for its output gate as a single adjacent pair.
    return tf32.view(8, 2048, 2, 4).permute(1, 0, 3, 2).contiguous()
