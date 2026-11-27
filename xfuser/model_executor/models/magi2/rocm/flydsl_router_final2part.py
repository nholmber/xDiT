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
RGB = 128  # rows per big workgroup (RG // R top-K passes over one GEMM)
RGS = 64  # rows per tail-tier workgroup
NCU = 256  # big WGs fill whole rounds of NCU


def _nbig(S, H):
    """big (RGB-row) workgroups per head: whole rounds of NCU, the rest of the rows go to RGS-row WGs"""
    return (H * ((S + RGB - 1) // RGB) // NCU) * NCU // H
GA = 3  # gate N tiles in flight
APF = 0  # X K slices in flight
GROUP = 8  # top-K rows per wave processed in lockstep (the output packing needs 8)
LOG2E = 1.4426950408889634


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


def _fmax(a, b):
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith
    return fx.Float32(arith.maxnumf(a.ir_value(), b.ir_value(), fastmath=ir.Attribute.parse("#arith.fastmath<nnan>")))


def _fmin(a, b):
    from flydsl._mlir import ir
    from flydsl._mlir.dialects import arith
    return fx.Float32(arith.minnumf(a.ir_value(), b.ir_value(), fastmath=ir.Attribute.parse("#arith.fastmath<nnan>")))


def _dpp_keepf(v, ctrl, rmask):
    """DPP move with a partial row mask (fp32): rows not written read -inf, the identity of max."""
    old = fx.Float32(float("-inf"))
    return fx.Float32(rocdl.update_dpp(T.f32, old.ir_value(), v.ir_value(), ctrl, rmask, 0xF, False))


def _I1():
    from flydsl._mlir import ir
    return ir.IntegerType.get_signless(1)


@functools.cache
def compile_router(*, H, E, D, K):
    from aiter.ops.flydsl.kernels.mxfp4_gemm_common import lds_typed_ptr
    from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

    assert E == 256 and D % 32 == 0 and K <= 8 and GROUP == 8 and R // 4 == GROUP
    XB, SB = 0, R * E * 4
    lds_bytes = XB + 2 * SB + E * 4

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=f"magi2_router_h{H}_e{E}_d{D}_k{K}", known_block_size=[256, 1, 1])
    def kernel(x: fx.Int64, gate: fx.Int64, bias: fx.Int64, ids: fx.Int64, w: fx.Int64, S: fx.Int32,
               scale: fx.Float32, F: fx.Int32):
        lds = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr))
        lf = lds_typed_ptr(lds, T.f32)
        li = lds_typed_ptr(lds, T.i32)
        t = fx.Int32(gpu.thread_id("x"))
        lane = t % fx.Int32(64)
        wave = t // fx.Int32(64)
        bid = fx.Int32(gpu.block_id("x"))
        nbig = F * fx.Int32(H)

        def body(RG, s0, h):
            nrow = fx.Int64(S) * H
            xb = ptr_buf_tensor(x, fx.BFloat16, unit_elems=8, num_records_bytes=nrow * (D * 2))
            gb = ptr_buf_tensor(gate, fx.Float32, unit_elems=4, num_records_bytes=fx.Int64(H * E * D * 4))
            bb = ptr_buf_tensor(bias, fx.Float32, num_records_bytes=fx.Int64(H * E * 4))
            ib = ptr_buf_tensor(ids, fx.Int32, num_records_bytes=nrow * (K * 4))
            wb = ptr_buf_tensor(w, fx.Float32, num_records_bytes=nrow * (K * 4))

            # ---- logits on MFMA: wave w owns experts 64w..64w+63 (4 N tiles of 16) x R rows (MT tiles of 16).
            # x is exact bf16 (A operand straight from global); each fp32 gate element is split into bf16
            # hi = RNE(g) + mid = RNE(g - hi) (B operands, about 2^-16 relative error per product), accumulated in fp32.
            MT = RG // 16
            NT = 4
            l16 = lane % fx.Int32(16)
            kg = lane // fx.Int32(16)
            grow = []
            for nt in range_constexpr(NT):
                e_n = wave * fx.Int32(64) + fx.Int32(nt * 16) + l16
                grow.append((h * fx.Int32(E) + e_n) * fx.Int32(D // 4) + kg * fx.Int32(2))

            def issue_g1(i):
                dc, nt = i // NT, i % NT
                g0 = buf_copy_load(gb, grow[nt] + fx.Int32(dc * 8), fx.Float32, 4)
                g1 = buf_copy_load(gb, grow[nt] + fx.Int32(dc * 8 + 1), fx.Float32, 4)
                return (g0, g1)

            ND = D // 32
            NTOT = ND * NT
            # first GA gate tiles in flight before the X staging waits: their latency overlaps X's
            gq = [issue_g1(i) for i in range(min(GA, NTOT))]
            rocdl.sched_barrier(0)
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
            # bias of the 4 experts 4*lane .. 4*lane+3 this lane holds in top-K (added there, not stored in LDS)
            MASK = fx.Int32(-65536)
            acc = [[Vec.filled(4, 0.0, fx.Float32) for _ in range(NT)] for _ in range(MT)]

            def issue_a(dc):
                av = []
                for mt in range_constexpr(MT):
                    xo = (xrow[mt][0] + ((kg + fx.Int32(dc * 4)) ^ xrow[mt][1])) * fx.Int32(4)
                    av.append(Vec.from_elements([fx.Float32(lf[xo + fx.Int32(j)]) for j in range(4)], fx.Float32).bitcast(fx.BFloat16))
                return av

            aq = [issue_a(dc) for dc in range(min(APF, ND))]

            def next_a1(dc):
                a = aq.pop(0)
                aq.extend([issue_a(x) for x in range(dc + APF, min(dc + APF + 1, ND))])
                return a

            next_a = issue_a if APF == 0 else next_a1
            rocdl.sched_barrier(0)
            for dc in range_constexpr(ND):
                av = next_a(dc)
                for nt in range_constexpr(NT):
                    i = dc * NT + nt
                    g0, g1 = gq.pop(0)
                    gq.extend([issue_g1(x) for x in range(i + GA, min(i + GA + 1, NTOT))])
                    rocdl.sched_barrier(0)
                    g8 = g0.shuffle(g1, [0, 1, 2, 3, 4, 5, 6, 7])
                    def cvp(a, b):
                        # two f32 -> packed bf16, round to nearest even (v_cvt_pk_bf16_f32)
                        return Vec.from_elements([a, b], fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)[0]

                    hp, mp = [], []
                    for i in range_constexpr(4):
                        g0f, g1f = fx.Float32(g8[2 * i]), fx.Float32(g8[2 * i + 1])
                        hw = fx.Int32(cvp(g0f, g1f))
                        r0 = g0f - (hw << fx.Int32(16)).bitcast(fx.Float32)
                        r1 = g1f - (hw & MASK).bitcast(fx.Float32)
                        hp.append(hw)
                        mp.append(fx.Int32(cvp(r0, r1)))

                    def pk(v):
                        return Vec.from_elements(v, fx.Int32).bitcast(fx.BFloat16)

                    parts = [pk(mp), pk(hp)]
                    for mt in range_constexpr(MT):
                        c = acc[mt][nt]
                        for p in parts:
                            c = Vec(rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [av[mt], p, c]))
                        acc[mt][nt] = c
            # bias loaded after the GEMM: not live (or spilled) across it
            bls = [fx.Float32(bb[h * fx.Int32(E) + lane * fx.Int32(4) + fx.Int32(j)]) for j in range(4)]
            def write_scores(half, SO):
                for nt in range_constexpr(NT):
                    e_n = wave * fx.Int32(64) + fx.Int32(nt * 16) + l16
                    for mm in range_constexpr(R // 16):
                        mt = half * (R // 16) + mm
                        c = acc[mt][nt]
                        for v in range_constexpr(4):
                            r = fx.Int32(mm * 16 + v) + kg * fx.Int32(4)
                            sc = fx.Float32(rocdl.rcp(T.f32, fx.Float32(1.0) + fx.Float32(rocdl.exp2(T.f32, (fx.Float32(c[v]) * fx.Float32(-LOG2E)).ir_value()))))
                            lf[fx.Int32(SO) + r * fx.Int32(E) + e_n] = sc

            def topk(items):
                NI = len(items)
                # ---- top-K per row: wave w takes rows 8w .. 8w+7, all 8 in lockstep; lane l holds experts 4l .. 4l+3.
                # Score key = order-preserving int32 bits of the biased score. Each lane sorts its 4 entries once
                # (stable, so ties keep the lower expert first). Each of K rounds: wave max of the lane heads
                # (DPP row butterfly fused into v_max, row_bcast15/31, readlane 63); ballot of heads equal to it,
                # its lowest lane holds the lowest such expert (lane-contiguous experts); that lane pops its head.
                G = GROUP * NI
                for g0 in range_constexpr(1):
                    rs = [fx.Int32(items[q // GROUP][1]) + (wave * fx.Int32(R // 4) + fx.Int32(q % GROUP)) * fx.Int32(E) for q in range(G)]
                    # lane l holds experts 4l .. 4l+3, so among equal scores the lower lane has the lower expert
                    his = []
                    for q in range_constexpr(G):
                        hs = []
                        for j in range_constexpr(4):
                            v = fx.Float32(lf[rs[q] + lane * fx.Int32(4) + fx.Int32(j)]) + bls[j]
                            hs.append(v)  # fp32 compare: score + bias is never NaN or -0.0
                        # the 4 expert indices packed one per byte (position p in byte p), permuted along with the keys
                        # 5-comparator network on the values only; which expert sits at a sorted position is found
                        # at the end from the stable rank (ties -> lower expert first)
                        for si in range_constexpr(5):
                            a, b = ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2))[si]
                            hs[a], hs[b] = _fmax(hs[a], hs[b]), _fmin(hs[a], hs[b])
                        his.append(hs)
                    IMIN = fx.Float32(float("-inf"))
                    # this head's bias in LDS (every wave writes the same values; it reads only its own writes' values)
                    BO = fx.Int32(2 * SB // 4)
                    for j in range_constexpr(4):
                        lf[BO + lane * fx.Int32(4) + fx.Int32(j)] = bls[j]
                    sel_e = [[] for _ in range(G)]
                    combs = [fx.Int32(0) for _ in range(NI)]
                    for k in range_constexpr(K):
                        # wave max of the head's score bits: row butterfly in DPP, row_bcast15/31, read lane 63
                        ms = [his[q][0] for q in range(G)]
                        for ci in range_constexpr(4):
                            ctrl = (0xB1, 0x4E, 0x141, 0x128)[ci]
                            for q in range_constexpr(G):
                                o = _dpp(ms[q], ctrl)
                                ms[q] = _fmax(o, ms[q])
                        for ci in range_constexpr(2):
                            ctrl, rmask = ((0x142, 0xA), (0x143, 0xC))[ci]
                            for q in range_constexpr(G):
                                o = _dpp_keepf(ms[q], ctrl, rmask)
                                ms[q] = _fmax(o, ms[q])
                        for q in range_constexpr(G):
                            m = fx.Float32(rocdl.readlane(T.f32, ms[q].ir_value(), fx.Int32(63).ir_value()))
                            # lowest lane whose head has that score holds the lowest such expert
                            bal = fx.Int64(rocdl.ballot(T.i64, (his[q][0] == m).ir_value()))
                            wl64 = fx.Int64(_llvm.intr_cttz(bal.ir_value(), True))
                            wl = fx.Int32(wl64)
                            if k + 1 < K:
                                # lowest set bit of the ballot as a lane mask (scalar), no VALU compare
                                low = fx.Int64(1) << wl64
                                win = fx.Boolean(_llvm.call_intrinsic(_I1(), "llvm.amdgcn.inverse.ballot.i64",
                                                                      [low.ir_value()], [], []))
                                h_ = his[q]
                                his[q] = [win.select(h_[1], h_[0]), win.select(h_[2], h_[1]), win.select(h_[3], h_[2]),
                                          win.select(IMIN, h_[3])]
                            if k % 4 == 0:
                                sel_e[q] = wl
                            else:
                                sel_e[q] = sel_e[q] | (wl << fx.Int32(8 * (k % 4)))
                            if k % 4 == 3 or k == K - 1:
                                # winning lanes (< 64) packed 4 per scalar word, word j of row q to lane 8q+4j
                                combs[q // GROUP] = fx.Int32(_llvm.call_intrinsic(T.i32, "llvm.amdgcn.writelane",
                                    [sel_e[q].ir_value(), fx.Int32((q % GROUP) * 8 + 4 * (k // 4)).ir_value(),
                                     combs[q // GROUP].ir_value()], [], []))
                    for it in range_constexpr(NI):
                        half, SO = items[it]
                        # all G=8 rows' outputs in one register: lane 8q+k holds row q's k-th expert (k < K <= 8)
                        comb = combs[it]
                        qL = lane >> fx.Int32(3)
                        kL = lane & fx.Int32(7)
                        comb = (_dpp(comb, 0x00) >> ((kL & fx.Int32(3)) * fx.Int32(8))) & fx.Int32(255)
                        # c = earlier picks of this row from the same lane = sorted position of this pick in that lane
                        cnt = fx.Int32(0)
                        for sh in range_constexpr(1, K):
                            nb = _dpp(comb, 0x110 + sh)
                            cnt = cnt + ((kL >= fx.Int32(sh)) & (nb == comb)).select(fx.Int32(1), fx.Int32(0))
                        rL = wave * fx.Int32(R // 4) + qL
                        # lane comb's 4 experts: biased keys exactly as in the selection, stable descending rank of each
                        sv = [fx.Float32(lf[fx.Int32(SO) + rL * fx.Int32(E) + comb * fx.Int32(4) + fx.Int32(j)]) for j in range(4)]
                        bv = [fx.Float32(lf[BO + comb * fx.Int32(4) + fx.Int32(j)]) for j in range(4)]
                        kv = [sv[j] + bv[j] for j in range(4)]
                        rk = [fx.Int32(0) for _ in range(4)]
                        for (i_, j_) in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
                            ge = kv[i_] >= kv[j_]
                            rk[j_] = rk[j_] + ge.select(fx.Int32(1), fx.Int32(0))
                            rk[i_] = rk[i_] + ge.select(fx.Int32(0), fx.Int32(1))
                        m1, m2, m3 = rk[1] == cnt, rk[2] == cnt, rk[3] == cnt
                        jx = m1.select(fx.Int32(1), m2.select(fx.Int32(2), m3.select(fx.Int32(3), fx.Int32(0))))
                        mine_s = m1.select(sv[1], m2.select(sv[2], m3.select(sv[3], sv[0])))
                        comb = comb * fx.Int32(4) + jx
                        # each row's sum of its K scores: butterfly inside each 8-lane group
                        z = (kL < fx.Int32(K)).select(mine_s, fx.Float32(0.0))
                        for ci in range_constexpr(3):
                            z = z + _dpp(z, (0xB1, 0x4E, 0x141)[ci])
                        inv = scale * fx.Float32(rocdl.rcp(T.f32, z + fx.Float32(1e-12)))
                        srowL = s0 + fx.Int32(half * R) + rL
                        ok = (srowL < S) & (kL < fx.Int32(K))
                        dst = ok.select((srowL * fx.Int32(H) + h) * fx.Int32(K) + kL, fx.Int32(0x3FFFFFFF))
                        ib[dst] = comb + h * fx.Int32(E)
                        wb[dst] = mine_s * inv
            # double-buffered scores: two halves' top-K in lockstep (16 rows per wave), sorted expert bytes after them
            NH = RG // R
            for hp in range_constexpr(NH // 2):
                gpu.barrier()
                write_scores(2 * hp, XB // 4)
                write_scores(2 * hp + 1, XB // 4 + SB // 4)
                gpu.barrier()
                topk([(2 * hp, XB // 4), (2 * hp + 1, XB // 4 + SB // 4)])



        ns = (S - F * fx.Int32(RGB) + fx.Int32(RGS - 1)) // fx.Int32(RGS)
        nsm = ns * fx.Int32(H)
        if bid >= nsm:
            bb_ = bid - nsm
            body(RGB, (bb_ % F) * fx.Int32(RGB), bb_ // F)
        else:
            body(RGS, F * fx.Int32(RGB) + (bid % ns) * fx.Int32(RGS), bid // ns)

    @flyc.jit
    def launch(x: fx.Int64, gate: fx.Int64, bias: fx.Int64, ids: fx.Int64, w: fx.Int64, S: fx.Int32,
               scale: fx.Float32, F: fx.Int32, stream: fx.Stream):
        kernel(x, gate, bias, ids, w, S, scale, F).launch(
            grid=(F * H + H * ((S - F * RGB + RGS - 1) // RGS), 1, 1), block=(256, 1, 1),
                                                       stream=stream)

    launch.compile_hints["llvm_options"] = {"slp-threshold": 100000}
    launch.compile_hints["waves_per_eu"] = 2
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
                  float(route_scale), _nbig(S, H), fx.Stream(torch.cuda.current_stream()))
    return ids, w


def precompile(S, H, E, D, K):
    """Compile what route() launches for this problem, launching nothing (COMPILE_ONLY)."""
    import os

    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        flyc.compile(compile_router(H=H, E=E, D=D, K=K), 0, 0, 0, 0, 0, int(S), 4.9, _nbig(int(S), H), fx.Stream(None))
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old
