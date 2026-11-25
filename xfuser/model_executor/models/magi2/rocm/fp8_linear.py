"""MAGI-2's grouped linears with FP8 block-scale GEMMs (MAGI2_FP8_GEMM=1).

xDiT's FP8 path (xfuser/model_executor/layers/fp8_linear.py: 128x128 weight blocks, 1x128 activation
blocks, AITER gemm_a8w8_blockscale) applied per expert/modality slice of CustomGroupedLinear's
weight, quantized once on first use. Only bf16 weights with N and K >= 256 are converted (the
24-wide attention gate and the fp32 adapters stay as they are).
"""
import os
from typing import Optional

import torch
import torch.nn.functional as F


def enabled() -> bool:
    return os.environ.get("MAGI2_FP8_GEMM", "0") == "1"


def _quantized(module, weight: torch.Tensor):
    cache = module.__dict__.get("_fp8_slices")
    if cache is None:
        from xfuser.model_executor.layers.fp8_linear import quantize_weight_to_fp8_blockscale_plain

        with torch.no_grad():
            cache = [quantize_weight_to_fp8_blockscale_plain(w.contiguous()) for w in weight]
        module.__dict__["_fp8_slices"] = cache
    return cache


def eligible(weight: torch.Tensor) -> bool:
    return weight.dtype == torch.bfloat16 and weight.shape[-2] >= 256 and weight.shape[-1] >= 256


def linear(module, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], m_splits, gather_ids) -> torch.Tensor:
    """FP8 version of CustomGroupedLinear.forward: weight [E, N, K], bias [E, N] or None."""
    from xfuser.model_executor.layers.fp8_linear import _fp8_blockscale_gemm

    slices = _quantized(module, weight)
    if gather_ids is not None:
        x = x.index_select(0, gather_ids)
    if m_splits is None:
        w_q, w_s = slices[0]
        out = _fp8_blockscale_gemm(x.reshape(-1, x.shape[-1]).contiguous(), w_q, w_s).view(*x.shape[:-1], -1)
        return out if bias is None else out + bias[0]
    outs = []
    for i, chunk in enumerate(torch.split(x, m_splits, dim=0)):
        if chunk.shape[0] == 0:
            outs.append(chunk.new_empty(0, weight.shape[1]))
            continue
        w_q, w_s = slices[i]
        o = _fp8_blockscale_gemm(chunk.contiguous(), w_q, w_s)
        outs.append(o if bias is None else o + bias[i])
    return torch.cat(outs, dim=0)
