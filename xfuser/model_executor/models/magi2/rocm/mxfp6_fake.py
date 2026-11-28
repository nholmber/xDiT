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


# MX element formats: (min exponent, max exponent, mantissa bits, max value)
MX_FORMATS = {"mxfp8": (-6, 8, 3, 448.0), "mxfp6": (0, 2, 3, 7.5), "mxfp4": (0, 2, 1, 6.0)}


def fake_mx(x: torch.Tensor, fmt: str, block: int = 32) -> torch.Tensor:
    """Round x through an MX format (E4M3 / E2M3 / E2M1 elements, E8M0 power-of-two scale per block of
    `block` values along the last dim) and back to x's dtype."""
    emin, emax, mbits, vmax = MX_FORMATS[fmt]
    shape, dtype = x.shape, x.dtype
    v = x.float().reshape(-1, block)
    amax = v.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    scale = torch.exp2(torch.ceil(torch.log2(amax / vmax)))
    y = v / scale
    a = y.abs()
    e = torch.floor(torch.log2(a.clamp_min(2.0**emin))).clamp(emin, emax)
    step = torch.exp2(e - mbits)
    q = (torch.round(a / step) * step).clamp(max=vmax)
    return (torch.sign(y) * q * scale).reshape(shape).to(dtype)


def moe_formats():
    """MAGI2_FAKE_MOE_W / MAGI2_FAKE_MOE_A = mxfp8 | mxfp6 | mxfp4: the expert weights / the expert GEMM
    inputs (X and the SwiGLU output H) rounded through that format (Triton MoE backend)."""
    w = os.environ.get("MAGI2_FAKE_MOE_W", "").lower() or None
    a = os.environ.get("MAGI2_FAKE_MOE_A", "").lower() or None
    for f in (w, a):
        assert f is None or f in MX_FORMATS, f
    return w, a


def gemm_format():
    """MAGI2_FAKE_MX_GEMM = mxfp8 | mxfp6 | mxfp4: the shared-weight layers' bf16 GEMMs (QKV, split/merge,
    shared experts, linear_proj) with inputs and weights rounded through that MX format (quality experiment)."""
    f = os.environ.get("MAGI2_FAKE_MX_GEMM", "").lower() or None
    assert f is None or f in MX_FORMATS, f
    return f


def fq(x):
    """x through the MAGI2_FAKE_MX_GEMM format along its last dim (identity when unset)."""
    f = gemm_format()
    return x if f is None else fake_mx(x, f)


def fake_weights(model) -> int:
    """Round the weights of the eligible shared-weight linears in place; returns how many."""
    f = gemm_format()
    if f is None:
        return 0
    from xfuser.model_executor.models.magi2.model.magi2_preview import GroupedLinearBase

    n = 0
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, GroupedLinearBase) and m.num_experts == 1 and m.in_features % 32 == 0 \
                    and min(m.in_features, m.out_features) >= 768:
                m.weight.data = fake_mx(m.weight.data.view(-1, m.in_features), f).view_as(m.weight.data)
                n += 1
    return n
