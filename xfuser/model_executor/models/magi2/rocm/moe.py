"""MAGI-2 multi-head MoE: the fused FlyDSL kernels (MXFP6, MXFP8 or bf16 experts, per --gemm_quantization) and their weight prep.

Each (token, head) row of d_head=256 is routed to top-k of its head's experts; flattening the
expert id to ``head * num_experts + expert`` turns the multi-head MoE into a standard MoE over
H * E experts, which AITER's 2-stage fused_moe runs. SwiGLU7 is gpt-oss's clamped SwiGLU
(alpha 1.702, limit 7, +1 on the linear half), AITER's ActivationType.Swiglu.

The expert weights are converted once to AITER's layout (gate|up stacked as [E, 2I, D], down as
[E, D, I], both shuffled) and the original parameters are released.
"""

import torch

SWIGLU_LIMIT = 7.0


def backend() -> str:
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().moe_backend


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


MX8_CHUNK = 64  # experts quantized at a time: bounds the fp32 temporaries of quant_mx8


def _mx_kernel(fmt: str):
    if fmt == "mx6":
        from . import flydsl_mhmoe_mx6 as kernel
    else:
        from . import flydsl_mhmoe_mx8 as kernel
    return kernel


def prepare_mx8(moe, fmt: str = "mx8") -> None:
    """The MX kernel's weights (flydsl_mhmoe_mx8 / _mx6 prepare, expert-major, so built MX8_CHUNK experts at a
    time and concatenated), then the bf16 parameters are released: the MX path does not read them again."""
    if getattr(moe, "_mx8", None) is not None:
        return
    mx8 = _mx_kernel(fmt)

    E = moe.W_gate.shape[0]
    with torch.no_grad():
        parts = [mx8.prepare(moe.W_gate[e:e + MX8_CHUNK], moe.W_up[e:e + MX8_CHUNK], moe.W_down[e:e + MX8_CHUNK])
                 for e in range(0, E, MX8_CHUNK)]
        moe._mx8 = tuple(torch.cat([p[i] for p in parts]) for i in range(4))
        del parts
        for name in ("W_gate", "W_up", "W_down"):
            w = getattr(moe, name)
            w.data = torch.empty(0, dtype=w.dtype, device=w.device)
    torch.cuda.empty_cache()


def _flat_routes(moe, x_heads, topk_probs, topk_indices):
    """(topk_ids int32 [S*H, K] flattened head*expert ids, topk_w fp32 [S*H, K]); already flat when the fused
    router produced them."""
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


def prepare_mx6(moe) -> None:
    prepare_mx8(moe, "mx6")


def flydsl_mx8_mh_moe(moe, x_heads: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor,
                      fmt: str = "mx8") -> torch.Tensor:
    """The fused MX FlyDSL kernel (rocm/flydsl_mhmoe_mx8.py, or _mx6.py) on prepare_mx8's weights (built at load)."""
    mx8 = _mx_kernel(fmt)
    prepare_mx8(moe, fmt)
    S, H, D = x_heads.shape
    topk_ids, topk_w = _flat_routes(moe, x_heads, topk_probs, topk_indices)
    out = torch.empty(S * H, D, device=x_heads.device, dtype=x_heads.dtype)
    mx8.moe(x_heads.reshape(S * H, D).contiguous(), moe._mx8, topk_w, topk_ids, out, swiglu_limit=SWIGLU_LIMIT)
    return out.view(S, H, D)


def flydsl_mx6_mh_moe(moe, x_heads: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
    """The fused MXFP6 (W6A6 E2M3) FlyDSL kernel, rocm/flydsl_mhmoe_mx6.py."""
    return flydsl_mx8_mh_moe(moe, x_heads, topk_probs, topk_indices, fmt="mx6")
