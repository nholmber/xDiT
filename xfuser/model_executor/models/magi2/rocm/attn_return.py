"""FP8 Ulysses return of the attention output (--use_fp8_comms).

The attention rank folds the sink into its output and quantizes it to FP8 (E4M3, an FP32 scale per
token and head, i.e. per 128 values) straight into the send buffer, laid out per destination rank:

    block p (rows [p*T, (p+1)*T) of the attention output, the rows rank p owns):
        codes  [T, h, D]  fp8      T*h*D bytes
        scales [T, h]     fp32     T*h*4 bytes

so each destination gets one contiguous copy of 1.94x fewer bytes than the bf16 rows. The token owner
dequantizes in the gate/permute pass it already runs before linear_proj.

Triton for now (as the bf16 gate/permute); a FlyDSL port goes with the rest of the prologue/epilogue.
"""

import torch
import triton
import triton.language as tl

FP8_MAX = 448.0


def enabled() -> bool:
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get().fp8_return and options.get().sdma


def block_bytes(T: int, h: int, D: int) -> int:
    return T * h * (D + 4)


@triton.jit
def _fold_quant_kernel(o_ptr, lse_ptr, lse_sink_ptr, codes_ptr, scales_ptr, N, T, stride_lse_h, stride_lse_n,
                       H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, SINK: tl.constexpr):
    pid = tl.program_id(0)
    hh = tl.program_id(1)
    n = pid * BLOCK + tl.arange(0, BLOCK)
    m = n < N
    d = tl.arange(0, D)
    n64 = n.to(tl.int64)
    o = tl.load(o_ptr + (n64 * H + hh)[:, None] * D + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
    if SINK:
        lse = tl.load(lse_ptr + hh * stride_lse_h + n64 * stride_lse_n, mask=m, other=0.0)
        ls = tl.load(lse_sink_ptr + hh)
        o = o * tl.sigmoid(lse - ls)[:, None]
    amax = tl.max(tl.abs(o), axis=1)
    scale = tl.maximum(amax / 448.0, 1e-30)
    q = (o / scale[:, None]).to(tl.float8e4nv)
    p = n64 // T
    t = n64 % T
    TH = T.to(tl.int64) * H
    blk = p * TH * (D + 4)  # byte offset of destination block p
    tl.store(codes_ptr + (blk + (t * H + hh) * D)[:, None] + d[None, :], q, mask=m[:, None])
    tl.store(scales_ptr + (blk + TH * D) // 4 + t * H + hh, scale, mask=m)


def fold_quant(o: torch.Tensor, lse: torch.Tensor, lse_sink, peers: int, out: torch.Tensor = None) -> torch.Tensor:
    """o [P*T, h, D] bf16 (unfolded attention output), lse [h, P*T] fp32, lse_sink [h] fp32 or None ->
    uint8 send buffer [P * block_bytes(T, h, D)]."""
    N, h, D = o.shape
    T = N // peers
    nbytes = peers * block_bytes(T, h, D)
    if out is None:
        out = torch.empty(nbytes, dtype=torch.uint8, device=o.device)
    o = o.contiguous()
    BLOCK = 32
    _fold_quant_kernel[(triton.cdiv(N, BLOCK), h)](
        o, lse, lse_sink if lse_sink is not None else lse, out.view(torch.float8_e4m3fn), out.view(torch.float32),
        N, T, lse.stride(0), lse.stride(1), H=h, D=D, BLOCK=BLOCK, SINK=lse_sink is not None, num_warps=4)
    return out


@triton.jit
def _gate_permute_fp8_kernel(codes_ptr, scales_ptr, g_ptr, perm_ptr, y_ptr, T, stride_g,
                             H: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr, PEERS: tl.constexpr):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    p = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    pm = p < T
    src = tl.load(perm_ptr + p, mask=pm, other=0).to(tl.int64)
    d = tl.arange(0, D)
    HP: tl.constexpr = H // PEERS
    peer = h // HP
    hh = h % HP
    TH = T.to(tl.int64) * HP
    blk = peer * TH * (D + 4)
    q = tl.load(codes_ptr + (blk + (src * HP + hh) * D)[:, None] + d[None, :], mask=pm[:, None], other=0.0)
    sc = tl.load(scales_ptr + (blk + TH * D) // 4 + src * HP + hh, mask=pm, other=0.0)
    g = tl.load(g_ptr + p.to(tl.int64) * stride_g + h, mask=pm, other=0.0)
    s = tl.sigmoid(g.to(tl.float32)).to(g.dtype).to(tl.float32)
    o = (q.to(tl.float32) * sc[:, None]).to(tl.bfloat16).to(tl.float32)
    y = o * s[:, None]
    tl.store(y_ptr + p[:, None].to(tl.int64) * (H * D) + h * D + d[None, :], y.to(tl.bfloat16), mask=pm[:, None])


def gate_permute_fp8(box: torch.Tensor, g: torch.Tensor, perm: torch.Tensor, peers: int, T: int, H: int, D: int):
    """box: uint8 outbox, P blocks (block p from rank p: its heads for this rank's T tokens) ->
    [T, H*D] bf16 in permuted (modality) order, gated by sigmoid(g) (g [T, H], permuted order)."""
    y = torch.empty(T, H * D, device=box.device, dtype=torch.bfloat16)
    BLOCK_T = 32
    _gate_permute_fp8_kernel[(triton.cdiv(T, BLOCK_T), H)](
        box.view(torch.float8_e4m3fn), box.view(torch.float32), g, perm, y, T, g.stride(0), H=H, D=D,
        BLOCK_T=BLOCK_T, PEERS=peers, num_warps=4)
    return y
