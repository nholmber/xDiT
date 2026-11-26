"""MXFP6 (E2M3, E8M0 scale per 32 values) fake quantization, for quality experiments only.

MAGI2_FAKE_MXFP6_PROJ=1 rounds the attention output projection's input (the gated attention output)
and its weights through MXFP6, which is what an A6W6 consumer GEMM for linear_proj would compute
with, without writing that kernel first.
"""
import os

import torch

E2M3_MAX = 7.5


def enabled() -> bool:
    return os.environ.get("MAGI2_FAKE_MXFP6_PROJ", "0") == "1"


def fake_mxfp6(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Round x (any shape, last dim a multiple of `block`) to MXFP6 E2M3 with a power-of-two scale per
    block of `block` values along the last dim, and back to x's dtype."""
    shape, dtype = x.shape, x.dtype
    v = x.float().reshape(-1, block)
    amax = v.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    # E8M0 scale: the power of two that brings the block maximum into E2M3's range.
    scale = torch.exp2(torch.ceil(torch.log2(amax / E2M3_MAX)))
    y = v / scale
    a = y.abs()
    # E2M3: subnormal step 1/8 below 1; above, 3 mantissa bits per binade (exponents 0..2).
    e = torch.floor(torch.log2(a.clamp_min(1.0))).clamp(0, 2)
    step = torch.exp2(e - 3)
    q = (torch.round(a / step) * step).clamp(max=E2M3_MAX)
    return (torch.sign(y) * q * scale).reshape(shape).to(dtype)
