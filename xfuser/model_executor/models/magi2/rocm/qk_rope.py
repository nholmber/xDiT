"""Fused attention prologue / epilogue for MAGI-2 (on with the ROCm kernels).

Prologue, one kernel instead of split, three clones, two per-modality RMSNorms, three index_selects
and the eager rotate-half RoPE: from the packed QKV projection [T, 3*H*D] in modality-grouped
(permuted) order, write natural-order
    q = rope(rmsnorm(q) * (w_q[modality] + 1)),  k likewise,  v copied,
each [T, H, D] bf16, computed in fp32 and rounded once (as the reference, whose norm outputs fp32).

Epilogue: out_perm[p] = out[perm[p]] * sigmoid(g[p]) in bf16, [T, H*D] in permuted order.
"""

import torch
import triton
import triton.language as tl


def enabled() -> bool:
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().fused_kernels


@triton.jit
def _qk_norm_rope_kernel(
    qin_ptr, kin_ptr, vin_ptr, inv_perm_ptr, modality_ptr, wq_ptr, wk_ptr, cos_ptr, sin_ptr,
    q_ptr, k_ptr, v_ptr,
    T, stride_q, stride_kv, stride_cs, eps, weight_bias,
    H: tl.constexpr, D: tl.constexpr, RO_HALF: tl.constexpr, HALF_P2: tl.constexpr, BLOCK_T: tl.constexpr,
    DO_Q: tl.constexpr, DO_KV: tl.constexpr, PEERS: tl.constexpr,
):
    # RoPE rotates the first 2*RO_HALF dims as rotate-half (x1 = [0, RO_HALF), x2 = [RO_HALF,
    # 2*RO_HALF)); dims [2*RO_HALF, D) pass through. RMS is over all D dims.
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = t < T
    m2 = tmask[:, None]
    src = tl.load(inv_perm_ptr + t, mask=tmask, other=0).to(tl.int64)
    mod = tl.load(modality_ptr + t, mask=tmask, other=0).to(tl.int64)
    d = tl.arange(0, D)
    lo = tl.arange(0, HALF_P2)
    lom = m2 & (lo[None, :] < RO_HALF)
    row_q = src[:, None] * stride_q + h * D
    row_kv = src[:, None] * stride_kv + h * D
    t64 = t[:, None].to(tl.int64)
    cos = tl.load(cos_ptr + t64 * stride_cs + lo[None, :], mask=lom, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + t64 * stride_cs + lo[None, :], mask=lom, other=0.0).to(tl.float32)
    HP: tl.constexpr = H // PEERS
    out_row = ((h // HP) * T + t64) * (HP * D) + (h % HP) * D  # peer-major [PEERS, T, HP, D]
    tail = (d >= 2 * RO_HALF)[None, :] & m2

    for which in tl.static_range(2):
      if (which == 0 and DO_Q) or (which == 1 and DO_KV):
        src_ptr = qin_ptr if which == 0 else kin_ptr
        base = row_q if which == 0 else row_kv
        w_ptr = wq_ptr if which == 0 else wk_ptr
        dst = q_ptr if which == 0 else k_ptr
        full = tl.load(src_ptr + base + d[None, :], mask=m2, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(full * full, axis=1) / D + eps)[:, None]
        w_full = tl.load(w_ptr + mod[:, None] * D + d[None, :], mask=m2, other=0.0) + weight_bias
        tl.store(dst + out_row + d[None, :], (full * r * w_full).to(dst.dtype.element_ty), mask=tail)
        x1 = tl.load(src_ptr + base + lo[None, :], mask=lom, other=0.0).to(tl.float32)
        x2 = tl.load(src_ptr + base + RO_HALF + lo[None, :], mask=lom, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + mod[:, None] * D + lo[None, :], mask=lom, other=0.0) + weight_bias
        w2 = tl.load(w_ptr + mod[:, None] * D + RO_HALF + lo[None, :], mask=lom, other=0.0) + weight_bias
        n1 = x1 * r * w1
        n2 = x2 * r * w2
        tl.store(dst + out_row + lo[None, :], (n1 * cos - n2 * sin).to(dst.dtype.element_ty), mask=lom)
        tl.store(dst + out_row + RO_HALF + lo[None, :], (n2 * cos + n1 * sin).to(dst.dtype.element_ty), mask=lom)

    if DO_KV:
        vv = tl.load(vin_ptr + row_kv + d[None, :], mask=m2, other=0.0)
        tl.store(v_ptr + out_row + d[None, :], vv, mask=m2)


def _launch(q_src, k_src, v_src, stride_q, stride_kv, T, inv_perm, modality, q_norm, k_norm, cos, sin, heads,
            head_dim, do_q, do_kv, out_q, out_k, out_v, peers=1):
    ro_half = cos.shape[-1]
    assert 2 * ro_half <= head_dim, "RoPE wider than the head"
    assert q_norm.weight_bias == k_norm.weight_bias and q_norm.eps == k_norm.eps
    wq = q_norm.weight.detach().float().view(-1, head_dim).contiguous()
    wk = k_norm.weight.detach().float().view(-1, head_dim).contiguous()
    if wq.shape[0] == 1:
        modality = torch.zeros_like(modality)
    cos = cos.reshape(T, ro_half)
    sin = sin.reshape(T, ro_half)
    assert cos.stride(1) == 1 and sin.stride(1) == 1 and cos.stride(0) == sin.stride(0)
    BLOCK_T = 32
    _qk_norm_rope_kernel[(triton.cdiv(T, BLOCK_T), heads)](
        q_src, k_src, v_src, inv_perm, modality, wq, wk, cos, sin, out_q, out_k, out_v,
        T, stride_q, stride_kv, cos.stride(0), float(q_norm.eps), float(q_norm.weight_bias),
        H=heads, D=head_dim, RO_HALF=ro_half, HALF_P2=triton.next_power_of_2(ro_half), BLOCK_T=BLOCK_T,
        DO_Q=do_q, DO_KV=do_kv, PEERS=peers, num_warps=4,
    )


def qk_norm_rope(qkv, inv_perm, modality, q_norm, k_norm, cos, sin, heads, head_dim):
    """qkv [T, 3*H*D] (permuted order); inv_perm [T]; modality [T] (natural order); cos/sin [T, R]
    (natural order, R <= D/2 rotated pairs). Returns q, k, v [T, H, D] bf16 in natural order."""
    T = qkv.shape[0]
    assert qkv.stride(1) == 1
    out = [torch.empty(T, heads, head_dim, device=qkv.device, dtype=torch.bfloat16) for _ in range(3)]
    hd = heads * head_dim
    _launch(qkv, qkv[:, hd:], qkv[:, 2 * hd:], qkv.stride(0), qkv.stride(0), T, inv_perm, modality, q_norm, k_norm,
            cos, sin, heads, head_dim, True, True, *out)
    return out


def kv_norm_rope(kv, inv_perm, modality, q_norm, k_norm, cos, sin, heads, head_dim, peers=1):
    """kv [T, 2*H*D] (permuted order) -> k (normed, RoPE'd), v bf16, natural token order, as
    [peers, T, H/peers, D] (peers=1: [T, H, D]); peer-major is the Ulysses exchange's send layout."""
    T = kv.shape[0]
    shape = (T, heads, head_dim) if peers == 1 else (peers, T, heads // peers, head_dim)
    k = torch.empty(shape, device=kv.device, dtype=torch.bfloat16)
    v = torch.empty_like(k)
    hd = heads * head_dim
    _launch(kv, kv, kv[:, hd:], kv.stride(0), kv.stride(0), T, inv_perm, modality, q_norm, k_norm, cos, sin, heads,
            head_dim, False, True, k, k, v, peers)
    return k, v


def q_norm_rope(q_in, inv_perm, modality, q_norm, k_norm, cos, sin, heads, head_dim, peers=1):
    """q_in [T, H*D] (permuted order) -> q (normed, RoPE'd) bf16, natural token order, [T, H, D] or
    peer-major [peers, T, H/peers, D]."""
    T = q_in.shape[0]
    shape = (T, heads, head_dim) if peers == 1 else (peers, T, heads // peers, head_dim)
    q = torch.empty(shape, device=q_in.device, dtype=torch.bfloat16)
    _launch(q_in, q_in, q_in, q_in.stride(0), q_in.stride(0), T, inv_perm, modality, q_norm, k_norm, cos, sin, heads,
            head_dim, True, False, q, q, q, peers)
    return q


@triton.jit
def _gate_permute_kernel(o_ptr, g_ptr, perm_ptr, y_ptr, T, stride_g,
                         H: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr, PEERS: tl.constexpr):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    p = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    pm = p < T
    src = tl.load(perm_ptr + p, mask=pm, other=0).to(tl.int64)
    d = tl.arange(0, D)
    HP: tl.constexpr = H // PEERS
    o_row = ((h // HP) * T + src) * (HP * D) + (h % HP) * D  # peer-major [PEERS, T, HP, D]
    o = tl.load(o_ptr + o_row[:, None] + d[None, :], mask=pm[:, None], other=0.0)
    g = tl.load(g_ptr + p.to(tl.int64) * stride_g + h, mask=pm, other=0.0)
    s = tl.sigmoid(g.to(tl.float32)).to(g.dtype)
    y = o * s[:, None]
    tl.store(y_ptr + p[:, None].to(tl.int64) * (H * D) + h * D + d[None, :], y.to(tl.bfloat16), mask=pm[:, None])


def gate_permute(out, g, perm, peers=1):
    """out natural token order, [T, H, D] (peers=1) or the Ulysses outbox's peer-major
    [peers, T, H/peers, D]; g [T, H] permuted order -> [T, H*D] bf16 permuted, gated."""
    if peers == 1:
        T, H, D = out.shape
    else:
        _, T, hp, D = out.shape
        H = hp * peers
    out = out.contiguous()
    y = torch.empty(T, H * D, device=out.device, dtype=torch.bfloat16)
    BLOCK_T = 32
    _gate_permute_kernel[(triton.cdiv(T, BLOCK_T), H)](out, g, perm, y, T, g.stride(0), H=H, D=D, BLOCK_T=BLOCK_T,
                                                         PEERS=peers, num_warps=4)
    return y
