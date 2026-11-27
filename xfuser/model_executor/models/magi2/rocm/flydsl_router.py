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
from flydsl._mlir.dialects import llvm as _llvm

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec


R = 32  # rows (tokens) per workgroup
RG = 64  # rows per workgroup (RG // R top-K passes over one GEMM)
PF = 1  # K slices of operands in flight
GROUP = 8  # top-K rows per wave processed in lockstep
LOG2E = 1.4426950408889634


@functools.cache
def _dpp(v, ctrl):
    """Full-row DPP move (every lane reached): undef old + bound_ctrl, so LLVM fuses it into the consumer."""
    dt = v.dtype
    old = _llvm.mlir_undef(dt.ir_type)
    return dt(rocdl.update_dpp(dt.ir_type, old, v.ir_value(), ctrl, 0xF, 0xF, True))


def _okey(v):
    """Order-preserving signed int32 of an fp32 (no -0.0 or NaN reach it: score + bias)."""
    b = v.bitcast(fx.Int32)
    return (b < fx.Int32(0)).select(b ^ fx.Int32(0x7FFFFFFF), b)


def _dpp_keep(v, ctrl, rmask):
    """DPP move with a partial row mask: rows not written keep v."""
    dt = v.dtype
    ident = fx.Int32(-(2 ** 31))  # identity of signed max: rows not written fold to v
    return dt(rocdl.update_dpp(dt.ir_type, ident.ir_value(), v.ir_value(), ctrl, rmask, 0xF, False))


@functools.cache
def compile_router(*, H, E, D, K):
    from aiter.ops.flydsl.kernels.mxfp4_gemm_common import lds_typed_ptr
    from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

    assert E == 256 and D % 32 == 0 and K <= 64
    XB, SB = 0, R * E * 4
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
        s0 = fx.Int32(gpu.block_id("x")) * fx.Int32(RG)
        h = fx.Int32(gpu.block_id("y"))
        nrow = fx.Int64(S) * H
        xb = ptr_buf_tensor(x, fx.BFloat16, unit_elems=8, num_records_bytes=nrow * (D * 2))
        gb = ptr_buf_tensor(gate, fx.Float32, unit_elems=4, num_records_bytes=fx.Int64(H * E * D * 4))
        bb = ptr_buf_tensor(bias, fx.Float32, num_records_bytes=fx.Int64(H * E * 4))
        ib = ptr_buf_tensor(ids, fx.Int32, num_records_bytes=nrow * (K * 4))
        wb = ptr_buf_tensor(w, fx.Float32, num_records_bytes=nrow * (K * 4))

        # ---- logits on MFMA: wave w owns experts 64w..64w+63 (4 N tiles of 16) x R rows (MT tiles of 16).
        # x is exact bf16 (A operand straight from global); each fp32 gate element is split exactly into
        # bf16 hi + mid + lo (B operands), so every product is exact and accumulated in fp32.
        MT = RG // 16
        NT = 4
        l16 = lane % fx.Int32(16)
        kg = lane // fx.Int32(16)
        # ---- stage X [RG, D] bf16 once per WG into LDS (aliases the score buffers; dead before scores are
        # written). Row r, 16-byte chunk c lives at chunk c ^ (r & 15) of row r (bank-conflict-free A reads).
        CPR = D // 8  # 16-byte chunks per row
        for i in range_constexpr(RG * CPR // 256):
            u = t + fx.Int32(i * 256)
            xr = u // fx.Int32(CPR)
            xc = u % fx.Int32(CPR)
            srow = s0 + xr
            srow = (srow < S).select(srow, S - fx.Int32(1))
            xv = buf_copy_load(xb, (srow * fx.Int32(H) + h) * fx.Int32(CPR) + xc, fx.BFloat16, 8).bitcast(fx.Float32)
            xo = (xr * fx.Int32(CPR) + (xc ^ (xr & fx.Int32(15)))) * fx.Int32(4)
            for j in range_constexpr(4):
                lf[xo + fx.Int32(j)] = fx.Float32(xv[j])
        gpu.barrier()
        xrow = []
        for mt in range_constexpr(MT):
            xr = fx.Int32(mt * 16) + l16
            xrow.append((xr * fx.Int32(CPR), xr & fx.Int32(15)))
        grow = []
        for nt in range_constexpr(NT):
            e_n = wave * fx.Int32(64) + fx.Int32(nt * 16) + l16
            grow.append((h * fx.Int32(E) + e_n) * fx.Int32(D // 4) + kg * fx.Int32(2))
        bes = [fx.Float32(bb[h * fx.Int32(E) + wave * fx.Int32(64) + fx.Int32(nt * 16) + l16]) for nt in range(NT)]
        MASK = fx.Int32(-65536)
        acc = [[Vec.filled(4, 0.0, fx.Float32) for _ in range(NT)] for _ in range(MT)]
        ND = D // 32

        def issue(dc):
            av = []
            for mt in range_constexpr(MT):
                xo = (xrow[mt][0] + ((kg + fx.Int32(dc * 4)) ^ xrow[mt][1])) * fx.Int32(4)
                av.append(Vec.from_elements([fx.Float32(lf[xo + fx.Int32(j)]) for j in range(4)], fx.Float32).bitcast(fx.BFloat16))
            gg = []
            for nt in range_constexpr(NT):
                g0 = buf_copy_load(gb, grow[nt] + fx.Int32(dc * 8), fx.Float32, 4)
                g1 = buf_copy_load(gb, grow[nt] + fx.Int32(dc * 8 + 1), fx.Float32, 4)
                gg.append((g0, g1))
            return av, gg

        inflight = [issue(dc) for dc in range(min(PF, ND))]
        rocdl.sched_barrier(0)
        for dc in range_constexpr(ND):
            av, gg = inflight.pop(0)
            inflight += [issue(x) for x in range(dc + PF, min(dc + PF + 1, ND))]
            rocdl.sched_barrier(0)
            for nt in range_constexpr(NT):
                g0, g1 = gg[nt]
                g8 = g0.shuffle(g1, [0, 1, 2, 3, 4, 5, 6, 7])
                hi = (g8.bitcast(fx.Int32) & MASK).bitcast(fx.Float32)
                r1 = g8 - hi
                mid = (r1.bitcast(fx.Int32) & MASK).bitcast(fx.Float32)
                lo = r1 - mid
                parts = [lo.to(fx.BFloat16), mid.to(fx.BFloat16), hi.to(fx.BFloat16)]
                for mt in range_constexpr(MT):
                    c = acc[mt][nt]
                    for p in parts:
                        c = Vec(rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [av[mt], p, c]))
                    acc[mt][nt] = c
        for half in range_constexpr(RG // R):
            s0h = s0 + fx.Int32(half * R)
            gpu.barrier()
            for nt in range_constexpr(NT):
                e_n = wave * fx.Int32(64) + fx.Int32(nt * 16) + l16
                be = bes[nt]
                for mm in range_constexpr(R // 16):
                    mt = half * (R // 16) + mm
                    c = acc[mt][nt]
                    for v in range_constexpr(4):
                        r = fx.Int32(mm * 16 + v) + kg * fx.Int32(4)
                        sc = fx.Float32(rocdl.rcp(T.f32, fx.Float32(1.0) + fx.math.exp2(fx.Float32(c[v]) * fx.Float32(-LOG2E))))
                        lf[fx.Int32(XB // 4) + r * fx.Int32(E) + e_n] = sc
                        lf[fx.Int32((XB + SB) // 4) + r * fx.Int32(E) + e_n] = sc + be
            gpu.barrier()

            # ---- top-K per row: wave w takes rows 8w .. 8w+7, all 8 in lockstep; lane l holds experts 4l .. 4l+3.
            # Score key = order-preserving int32 bits of the biased score. Each lane sorts its 4 entries once
            # (stable, so ties keep the lower expert first). Each of K rounds: wave max of the lane heads
            # (DPP row butterfly fused into v_max, row_bcast15/31, readlane 63); ballot of heads equal to it,
            # its lowest lane holds the lowest such expert (lane-contiguous experts); that lane pops its head.
            G = GROUP
            for g0 in range_constexpr(R // 4 // G):
                rs = [wave * fx.Int32(R // 4) + fx.Int32(g0 * G + q) for q in range(G)]
                # lane l holds experts 4l .. 4l+3, so among equal scores the lower lane has the lower expert
                his, es = [], []
                for q in range_constexpr(G):
                    hs, ee = [], []
                    for j in range_constexpr(4):
                        v = fx.Float32(lf[fx.Int32((XB + SB) // 4) + rs[q] * fx.Int32(E) + lane * fx.Int32(4) + fx.Int32(j)])
                        hs.append(_okey(v))
                        ee.append(lane * fx.Int32(4) + fx.Int32(j))
                    # odd-even transposition sort, strict compare: stable, so equal scores keep the lower expert first
                    for a, b in ((0, 1), (2, 3), (1, 2), (0, 1), (2, 3), (1, 2)):
                        t = hs[b] > hs[a]
                        hs[a], hs[b] = t.select(hs[b], hs[a]), t.select(hs[a], hs[b])
                        ee[a], ee[b] = t.select(ee[b], ee[a]), t.select(ee[a], ee[b])
                    his.append(hs)
                    es.append(ee)
                IMIN = fx.Int32(-(2 ** 31))
                sel_e = [[] for _ in range(G)]
                for k in range_constexpr(K):
                    # wave max of the head's score bits: row butterfly in DPP, row_bcast15/31, read lane 63
                    ms = [his[q][0] for q in range(G)]
                    for ci in range_constexpr(4):
                        ctrl = (0xB1, 0x4E, 0x141, 0x128)[ci]
                        for q in range_constexpr(G):
                            o = _dpp(ms[q], ctrl)
                            ms[q] = (o > ms[q]).select(o, ms[q])
                    for ci in range_constexpr(2):
                        ctrl, rmask = ((0x142, 0xA), (0x143, 0xC))[ci]
                        for q in range_constexpr(G):
                            o = _dpp_keep(ms[q], ctrl, rmask)
                            ms[q] = (o > ms[q]).select(o, ms[q])
                    for q in range_constexpr(G):
                        m = fx.Int32(rocdl.readlane(T.i32, ms[q].ir_value(), fx.Int32(63).ir_value()))
                        # lowest lane whose head has that score holds the lowest such expert
                        bal = fx.Int64(rocdl.ballot(T.i64, (his[q][0] == m).ir_value()))
                        wl = fx.Int32(fx.Int64(_llvm.intr_cttz(bal.ir_value(), True)))
                        ew = fx.Int32(rocdl.readlane(T.i32, es[q][0].ir_value(), wl.ir_value()))
                        if k + 1 < K:
                            win = lane == wl
                            h_, e_ = his[q], es[q]
                            his[q] = [win.select(h_[1], h_[0]), win.select(h_[2], h_[1]), win.select(h_[3], h_[2]),
                                      win.select(IMIN, h_[3])]
                            es[q] = [win.select(e_[1], e_[0]), win.select(e_[2], e_[1]), win.select(e_[3], e_[2]),
                                     e_[3]]
                        sel_e[q].append(ew)
                for q in range_constexpr(G):
                    r = rs[q]
                    se = sel_e[q]
                    ss = [fx.Float32(lf[fx.Int32(XB // 4) + r * fx.Int32(E) + se[k]]) for k in range(K)]
                    tot = ss[0]
                    for k in range_constexpr(1, K):
                        tot = tot + ss[k]
                    inv = scale / (tot + fx.Float32(1e-12))
                    srow = s0h + r
                    ok = srow < S
                    m = (srow * fx.Int32(H) + h) * fx.Int32(K)
                    mine_e = se[0]
                    mine_s = ss[0]
                    for k in range_constexpr(1, K):
                        mine_e = (lane == fx.Int32(k)).select(se[k], mine_e)
                        mine_s = (lane == fx.Int32(k)).select(ss[k], mine_s)
                    dst = (ok & (lane < fx.Int32(K))).select(m + lane, fx.Int32(0x3FFFFFFF))
                    ib[dst] = mine_e + h * fx.Int32(E)
                    wb[dst] = mine_s * inv

    @flyc.jit
    def launch(x: fx.Int64, gate: fx.Int64, bias: fx.Int64, ids: fx.Int64, w: fx.Int64, S: fx.Int32,
               scale: fx.Float32, stream: fx.Stream):
        kernel(x, gate, bias, ids, w, S, scale).launch(grid=((S + RG - 1) // RG, H, 1), block=(256, 1, 1),
                                                       stream=stream)

    return launch


def route(x_heads: torch.Tensor, gate: torch.Tensor, bias: torch.Tensor, top_k: int, route_scale: float,
          ids: torch.Tensor = None, w: torch.Tensor = None):
    """x_heads [S, H, D] bf16 (contiguous); gate [H*E, D] or [H, E, D] fp32; bias [H, E] fp32 ->
    (topk_ids int32 [S*H, K] flattened head*expert ids, topk_w fp32 [S*H, K]), each row's K entries in
    descending biased-score order. ids / w: optional contiguous output buffers to write into."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    S, H, D = x_heads.shape
    gate = gate.reshape(H, -1, D).float().contiguous()
    E = gate.shape[1]
    bias = bias.reshape(H, E).float().contiguous()
    x_heads = x_heads.contiguous()
    if ids is None:
        ids = torch.empty(S * H, top_k, device=x_heads.device, dtype=torch.int32)
    if w is None:
        w = torch.empty(S * H, top_k, device=x_heads.device, dtype=torch.float32)
    k = compile_router(H=H, E=E, D=D, K=top_k)
    _run_compiled(k, x_heads.data_ptr(), gate.data_ptr(), bias.data_ptr(), ids.data_ptr(), w.data_ptr(), S,
                  float(route_scale), fx.Stream(torch.cuda.current_stream()))
    return ids, w


def precompile(S, H, E, D, K):
    """Compile what route() launches for this problem, launching nothing (COMPILE_ONLY)."""
    import os

    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        flyc.compile(compile_router(H=H, E=E, D=D, K=K), 0, 0, 0, 0, 0, int(S), 4.9, fx.Stream(None))
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old
