"""MAGI-2 multi-head MoE router as one FlyDSL kernel (MAGI2_ROUTER=fused). Base version for a hill climb.

Replaces, per MoE layer, the fp32 einsum (incl. the x.float() copy), AITER biased_grouped_topk once per
head, and the permute/reshape/head-offset copies that build the MoE kernels' inputs:

    logits[s, h, e] = sum_d x[s, h, d] * gate[h, e, d]          fp32 (x bf16, gate fp32)
    score           = sigmoid(logits)
    chosen          = top-K experts by score + bias[h, e]       (aux-free bias: selection only)
    weight_k        = score_k / sum_k score_k * route_scale     (route_norm)
    topk_ids[s*H + h, k] = chosen_k + h * E                     flattened head*expert id, int32
    topk_w  [s*H + h, k] = weight_k                             fp32

which is exactly what rocm/flydsl_mhmoe_mx8.py / flydsl_mhmoe_v2.py (and AITER fused_moe) take. Semantics are
flash_mh_moe/route.py::compute_topk_probs_and_indices(score_func="sigmoid", expert_bias, route_norm) times
route_scale (and AITER biased_grouped_topk(..., 1, 1, True, route_scale)).

Base design (correct, simple; the climb's starting point): one workgroup per R=32 rows (tokens) of one head,
256 threads, thread t owns expert e = t (E = 256). X rows are staged in LDS as fp32; each thread streams its
gate row in 32-wide K chunks and accumulates R logits with fp32 FMAs (x read as LDS broadcasts). Scores and
biased scores go to LDS; then each wave selects top-K for 8 rows by K rounds of wave argmax (ties -> lower
expert index, as torch.topk on equal values is not guaranteed anyway).
"""
import functools

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from xfuser.model_executor.models.magi2.rocm import a6w6_linear as _a6w6

R = 32  # rows (tokens) per workgroup
LOG2E = 1.4426950408889634


@functools.cache
def compile_router(*, H, E, D, K):
    _a6w6._kernels()
    from aiter.ops.flydsl.kernels.mxfp4_gemm_common import lds_typed_ptr
    from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

    assert E == 256 and D % 32 == 0 and K <= 64
    XB, SB = R * D * 4, R * E * 4
    lds_bytes = XB + 2 * SB

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=f"magi2_router_h{H}_e{E}_d{D}_k{K}", known_block_size=[256, 1, 1])
    def kernel(x: fx.Int64, gate: fx.Int64, bias: fx.Int64, ids: fx.Int64, w: fx.Int64, S: fx.Int32,
               scale: fx.Float32):
        lds = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr))
        lf = lds_typed_ptr(lds, T.f32)
        t = fx.Int32(gpu.thread_id("x"))
        lane = t % fx.Int32(64)
        wave = t // fx.Int32(64)
        s0 = fx.Int32(gpu.block_id("x")) * fx.Int32(R)
        h = fx.Int32(gpu.block_id("y"))
        nrow = fx.Int64(S) * H
        xb = ptr_buf_tensor(x, fx.BFloat16, unit_elems=8, num_records_bytes=nrow * (D * 2))
        gb = ptr_buf_tensor(gate, fx.Float32, unit_elems=4, num_records_bytes=fx.Int64(H * E * D * 4))
        bb = ptr_buf_tensor(bias, fx.Float32, num_records_bytes=fx.Int64(H * E * 4))
        ib = ptr_buf_tensor(ids, fx.Int32, num_records_bytes=nrow * (K * 4))
        wb = ptr_buf_tensor(w, fx.Float32, num_records_bytes=nrow * (K * 4))

        # ---- X rows [R, D] (bf16) -> LDS fp32. Rows past S read token S-1 (results never written).
        units = R * D // 8
        for i in range_constexpr((units + 255) // 256):
            u = t + fx.Int32(i * 256)
            r = u // fx.Int32(D // 8)
            c8 = u % fx.Int32(D // 8)
            srow = s0 + r
            srow = (srow < S).select(srow, S - fx.Int32(1))
            v = buf_copy_load(xb, (srow * fx.Int32(H) + h) * fx.Int32(D // 8) + c8, fx.BFloat16, 8).to(fx.Float32)
            for j in range_constexpr(8):
                lf[r * fx.Int32(D) + c8 * fx.Int32(8) + fx.Int32(j)] = fx.Float32(v[j])
        gpu.barrier()

        # ---- logits for expert e = t over the R rows
        e = t
        acc = [fx.Float32(0.0) for _ in range(R)]
        grow = (h * fx.Int32(E) + e) * fx.Int32(D // 4)
        for dc in range_constexpr(D // 32):
            g = []
            for q in range_constexpr(8):
                gv = buf_copy_load(gb, grow + fx.Int32(dc * 8 + q), fx.Float32, 4)
                g += [gv[i] for i in range(4)]
            for r in range_constexpr(R):
                a = acc[r]
                for j in range_constexpr(32):
                    a = fx.fma(lf[fx.Int32(r * D + dc * 32 + j)], fx.Float32(g[j]), a)
                acc[r] = a
        be = fx.Float32(bb[h * fx.Int32(E) + e])
        for r in range_constexpr(R):
            sc = fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(acc[r] * fx.Float32(-LOG2E)))
            lf[fx.Int32(XB // 4 + r * E) + e] = sc
            lf[fx.Int32((XB + SB) // 4 + r * E) + e] = sc + be
        gpu.barrier()

        # ---- top-K per row: wave w takes rows 8w .. 8w+7; lane l holds experts l + 64 j
        NEG = fx.Float32(-3.0e38)
        for rr in range_constexpr(R // 4):
            r = wave * fx.Int32(R // 4) + fx.Int32(rr)
            vals = [lf[fx.Int32((XB + SB) // 4) + r * fx.Int32(E) + lane + fx.Int32(64 * j)] for j in range(4)]
            vals = [fx.Float32(v) for v in vals]
            sel_e, sel_s = [], []
            for k in range_constexpr(K):
                bv, bi = vals[0], lane
                for j in range_constexpr(1, 4):
                    take = vals[j] > bv
                    bv = take.select(vals[j], bv)
                    bi = take.select(lane + fx.Int32(64 * j), bi)
                for off in (32, 16, 8, 4, 2, 1):
                    ov = bv.shuffle_xor(off, 64)
                    oi = fx.Float32(bi.bitcast(fx.Float32)).shuffle_xor(off, 64).bitcast(fx.Int32)
                    take = (ov > bv) | ((ov == bv) & (oi < bi))
                    bv = take.select(ov, bv)
                    bi = take.select(oi, bi)
                for j in range_constexpr(4):
                    vals[j] = (bi == lane + fx.Int32(64 * j)).select(NEG, vals[j])
                sel_e.append(bi)
                sel_s.append(fx.Float32(lf[fx.Int32(XB // 4) + r * fx.Int32(E) + bi]))
            tot = sel_s[0]
            for k in range_constexpr(1, K):
                tot = tot + sel_s[k]
            inv = scale / (tot + fx.Float32(1e-12))
            srow = s0 + r
            ok = srow < S
            m = (srow * fx.Int32(H) + h) * fx.Int32(K)
            # lane k writes entry k (lanes >= K and rows past S write a sink: the out-of-range index)
            mine_e = sel_e[0]
            mine_s = sel_s[0]
            for k in range_constexpr(1, K):
                mine_e = (lane == fx.Int32(k)).select(sel_e[k], mine_e)
                mine_s = (lane == fx.Int32(k)).select(sel_s[k], mine_s)
            dst = (ok & (lane < fx.Int32(K))).select(m + lane, fx.Int32(0x3FFFFFFF))
            ib[dst] = mine_e + h * fx.Int32(E)
            wb[dst] = mine_s * inv

    @flyc.jit
    def launch(x: fx.Int64, gate: fx.Int64, bias: fx.Int64, ids: fx.Int64, w: fx.Int64, S: fx.Int32,
               scale: fx.Float32, stream: fx.Stream):
        kernel(x, gate, bias, ids, w, S, scale).launch(grid=((S + R - 1) // R, H, 1), block=(256, 1, 1),
                                                       stream=stream)

    return launch


def route(x_heads: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor, top_k: int, route_scale: float):
    """x_heads [S, H, D] bf16 (contiguous); gate [H*E, D] or [H, E, D] fp32; bias [H, E] fp32 ->
    (topk_ids int32 [S*H, K] flattened head*expert ids, topk_w fp32 [S*H, K])."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    S, H, D = x_heads.shape
    gate = gate.reshape(H, -1, D).float().contiguous()
    E = gate.shape[1]
    bias = bias.reshape(H, E).float().contiguous()
    x_heads = x_heads.contiguous()
    ids = torch.empty(S * H, top_k, device=x_heads.device, dtype=torch.int32)
    w = torch.empty(S * H, top_k, device=x_heads.device, dtype=torch.float32)
    k = compile_router(H=H, E=E, D=D, K=top_k)
    _run_compiled(k, x_heads.data_ptr(), gate.data_ptr(), bias.data_ptr(), ids.data_ptr(), w.data_ptr(), S,
                  float(route_scale), fx.Stream(torch.cuda.current_stream()))
    return ids, w


def reference(x_heads, gate, bias, top_k, route_scale):
    """The current path (fp32 einsum + compute_topk_probs_and_indices + scale), in the flattened layout."""
    from xfuser.model_executor.models.magi2.flash_mh_moe import compute_topk_probs_and_indices

    S, H, D = x_heads.shape
    g = gate.reshape(H, -1, D).float()
    E = g.shape[1]
    logits = torch.einsum("shd,hed->hse", x_heads.float(), g)
    p, i = compute_topk_probs_and_indices(router_logits=logits, top_k=top_k, score_func="sigmoid",
                                          expert_bias=bias.reshape(H, E), route_norm=True)
    p = p * route_scale
    ids = (i + torch.arange(H, device=i.device).view(H, 1, 1) * E).permute(1, 0, 2).reshape(S * H, top_k).int()
    w = p.permute(1, 0, 2).reshape(S * H, top_k).float().contiguous()
    return ids, w, logits
