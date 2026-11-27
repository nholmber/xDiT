"""MAGI-2 multi-head MoE on AITER fused_moe (MAGI2_MOE_BACKEND=aiter).

Each (token, head) row of d_head=256 is routed to top-k of its head's experts; flattening the
expert id to ``head * num_experts + expert`` turns the multi-head MoE into a standard MoE over
H * E experts, which AITER's 2-stage fused_moe runs. SwiGLU7 is gpt-oss's clamped SwiGLU
(alpha 1.702, limit 7, +1 on the linear half), AITER's ActivationType.Swiglu.

The expert weights are converted once to AITER's layout (gate|up stacked as [E, 2I, D], down as
[E, D, I], both shuffled) and the original parameters are released.
"""
import os

import torch

SWIGLU_LIMIT = 7.0


def backend() -> str:
    return os.environ.get("MAGI2_MOE_BACKEND", "triton").lower()


def prepare(moe) -> None:
    if getattr(moe, "_aiter_w1", None) is not None:
        return
    from aiter.ops.shuffle import shuffle_weight

    with torch.no_grad():
        w1 = torch.cat([moe.W_gate.transpose(1, 2), moe.W_up.transpose(1, 2)], dim=1).contiguous()
        moe._aiter_w1 = shuffle_weight(w1, (16, 16))
        del w1
        moe._aiter_w2 = shuffle_weight(moe.W_down.transpose(1, 2).contiguous(), (16, 16))
        # The Triton path is not used again by this module; drop its copies of the weights.
        for name in ("W_gate", "W_up", "W_down"):
            getattr(moe, name).data = torch.empty(0, dtype=moe._aiter_w1.dtype, device=moe._aiter_w1.device)
    torch.cuda.empty_cache()


def flydsl_mh_moe(moe, x_heads: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
    """The fused one-stage FlyDSL kernel (rocm/flydsl_mhmoe.py) on the same weight layout."""
    from .flydsl_mhmoe import fused_mhmoe

    prepare(moe)
    S, H, D = x_heads.shape
    K = topk_indices.shape[-1]
    head_base = torch.arange(H, device=x_heads.device, dtype=topk_indices.dtype).view(H, 1, 1) * moe.num_experts
    topk_ids = (topk_indices + head_base).permute(1, 0, 2).reshape(S * H, K).to(torch.int32)
    topk_w = topk_probs.permute(1, 0, 2).reshape(S * H, K).float().contiguous()
    out = fused_mhmoe(x_heads.reshape(S * H, D).contiguous(), moe._aiter_w1, moe._aiter_w2, topk_w, topk_ids,
                      swiglu_limit=SWIGLU_LIMIT, BM=64, TILE_I=128, sub=2)
    return out.view(S, H, D)


def _flat_routes(moe, x_heads, topk_probs, topk_indices):
    """(topk_ids int32 [S*H, K] flattened head*expert ids, topk_w fp32 [S*H, K]); already flat when the fused
    router (MAGI2_ROUTER=fused) produced them."""
    if topk_indices.dim() == 2:
        return topk_indices, topk_probs
    S, H, _ = x_heads.shape
    K = topk_indices.shape[-1]
    head_base = torch.arange(H, device=x_heads.device, dtype=topk_indices.dtype).view(H, 1, 1) * moe.num_experts
    topk_ids = (topk_indices + head_base).permute(1, 0, 2).reshape(S * H, K).to(torch.int32)
    topk_w = topk_probs.permute(1, 0, 2).reshape(S * H, K).float().contiguous()
    return topk_ids, topk_w


def flydsl2_mh_moe(moe, x_heads: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
    """The hill-climbed fused FlyDSL kernel (rocm/flydsl_mhmoe_v2.py) on the same weight layout."""
    from .flydsl_mhmoe_v2 import moe as fused_v2

    prepare(moe)
    S, H, D = x_heads.shape
    topk_ids, topk_w = _flat_routes(moe, x_heads, topk_probs, topk_indices)
    out = torch.empty(S * H, D, device=x_heads.device, dtype=x_heads.dtype)
    fused_v2(x_heads.reshape(S * H, D).contiguous(), (moe._aiter_w1, moe._aiter_w2), topk_w, topk_ids, out,
             swiglu_limit=SWIGLU_LIMIT)
    return out.view(S, H, D)


def flydsl_mx8_mh_moe(moe, x_heads: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
    """The fused MXFP8 FlyDSL kernel (rocm/flydsl_mhmoe_mx8.py): weights quantized once at first use."""
    from . import flydsl_mhmoe_mx8 as mx8

    if getattr(moe, "_mx8", None) is None:
        with torch.no_grad():
            moe._mx8 = mx8.prepare(moe.W_gate, moe.W_up, moe.W_down)
    S, H, D = x_heads.shape
    topk_ids, topk_w = _flat_routes(moe, x_heads, topk_probs, topk_indices)
    out = torch.empty(S * H, D, device=x_heads.device, dtype=x_heads.dtype)
    mx8.moe(x_heads.reshape(S * H, D).contiguous(), moe._mx8, topk_w, topk_ids, out, swiglu_limit=SWIGLU_LIMIT)
    return out.view(S, H, D)


def aiter_mh_moe(moe, x_heads: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
    """x_heads [S, H, D]; topk_probs / topk_indices [H, S, K] (per-head expert ids). Returns [S, H, D]."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    prepare(moe)
    S, H, D = x_heads.shape
    K = topk_indices.shape[-1]
    head_base = torch.arange(H, device=x_heads.device, dtype=topk_indices.dtype).view(H, 1, 1) * moe.num_experts
    topk_ids = (topk_indices + head_base).permute(1, 0, 2).reshape(S * H, K).to(torch.int32)
    topk_w = topk_probs.permute(1, 0, 2).reshape(S * H, K).float()
    out = fused_moe(
        x_heads.reshape(S * H, D),
        moe._aiter_w1,
        moe._aiter_w2,
        topk_w,
        topk_ids,
        activation=ActivationType.Swiglu,
        quant_type=QuantType.No,
        swiglu_limit=SWIGLU_LIMIT,
    )
    return out.view(S, H, D)
