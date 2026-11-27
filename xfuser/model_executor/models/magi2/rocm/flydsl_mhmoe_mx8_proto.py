"""MAGI-2 multi-head MoE in MXFP8, one fused FlyDSL kernel (MAGI2_MOE_BACKEND=flydsl_mx8). Prototype.

Same structure as flydsl_mhmoe_v2.py (one workgroup per BM-row block of one flattened head*expert
expert, rows in AITER moe_sorting order), on gfx950's scaled MFMA (v_mfma_scale_f32_16x16x128_f8f6f4):

    X  [BM, D]  MXFP8 (fp8 E4M3 + one E8M0 scale per 32 values), quantized before the kernel, gathered to LDS
    for each 128-wide chunk c of the expert dim (I = 1280):
        G, U = X @ W1[c]                 scaled MFMA, K = D = 256 in two 128-steps
        H    = swiglu7(G, U)             f32 registers
        H    -> MXFP8 in registers       per row and 32 columns: block amax over 16 lanes, E8M0 scale
                                          2^ceil(log2(amax / 448)) (as rocm/mxfp6_fake.fake_mx), fp8 to LDS
        Y   += H @ W2[c]                 scaled MFMA, K = 128
    out[token] += routing_weight * Y     bf16 atomic scatter (the v2 epilogue)

Operand layout of the 16x16x128 fp8 MFMA (pinned in tests/test_mfma_scale_fp8.py): lane l, g = l // 16,
holds row l % 16 and K bytes [16g, 16g+16) and [64+16g, 64+16g+16) of the 128-K step; its scale operand is
the E8M0 of (row l % 16, K block g). Weights are row-major fp8 [E, N, K] with E8M0 scales [E, N, K/32]
(no preshuffle yet), so a lane's B fragment is two 16 B global loads.

Prototype for correctness and as the base of a hill climb: no load pipelining, plain LDS layouts.
"""
import functools

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import Float8E4M3FN, const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.act import situ_params
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.utils import _global_i32_at
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import lds_typed_ptr, lds_vec_load
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, buf_copy_load, ptr_buf_tensor
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw

from xfuser.model_executor.models.magi2.rocm.flydsl_mhmoe_v2_r2 import _atomic_bf16_epilog_batched, _swiglu4s

FP8_MAX = 448.0


def _mx8_exponent(amax):
    """E8M0 exponent byte (bias 127) of 2^ceil(log2(amax / 448)), exact on the f32 bits; 127 for 0."""
    x = amax * fx.Float32(1.0 / FP8_MAX)
    bits = x.bitcast(fx.Int32)
    e = (bits >> 23) & fx.Int32(0xFF)
    e = ((bits & fx.Int32(0x7FFFFF)) != fx.Int32(0)).select(e + fx.Int32(1), e)
    e = (amax == fx.Float32(0.0)).select(fx.Int32(127), e)
    return (e < fx.Int32(1)).select(fx.Int32(1), e)


def _body(lds_i32, arg_xq, arg_xs, arg_w1q, arg_w1s, arg_w2q, arg_w2s, arg_eids, arg_mind, arg_sweights, arg_out,
          bx, lane, wave, i32_ntok, situ, *, BM, D, INTER, NE, TILE_I):
    m_repeat = BM // 16
    KS1 = D // 128  # stage-1 K steps
    n1_per_wave = TILE_I // 4  # gate (and up) columns of a chunk per wave
    num_acc_1 = n1_per_wave // 16
    ny_per_wave = D // 4
    num_acc_y = ny_per_wave // 16
    n_chunks = INTER // TILE_I
    assert n1_per_wave == 32, "H scale blocks are one wave's 32 columns"

    g = lane // fx.Int32(16)
    r16 = lane % fx.Int32(16)
    e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, bx)))
    m_row = bx * fx.Int32(BM)
    tx = fx.Int32(gpu.thread_id("x"))

    # LDS (bytes): X [BM, D] fp8 | X scales [BM, D/32] | H [BM, TILE_I] fp8 | H scales [BM, TILE_I/32]
    XS_OFF = BM * D
    H_OFF = XS_OFF + BM * (D // 32)
    HS_OFF = H_OFF + BM * TILE_I
    SCRATCH = HS_OFF + BM * (TILE_I // 32)  # 64 B of write sink for predicated-off lanes
    ldsw = lds_typed_ptr(lds_i32, T.i32)
    ldsb = lds_typed_ptr(lds_i32, T.i8)

    ntok = fx.Int64(i32_ntok)
    xq = ptr_buf_tensor(arg_xq, fx.Int32, unit_elems=4, num_records_bytes=ntok * D)
    xs = ptr_buf_tensor(arg_xs, fx.Int32, num_records_bytes=ntok * (D // 32))
    w1 = ptr_buf_tensor(arg_w1q, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(NE * 2 * INTER * D))
    w1s = ptr_buf_tensor(arg_w1s, fx.Int32, num_records_bytes=fx.Int64(NE * 2 * INTER * (D // 32)))
    w2 = ptr_buf_tensor(arg_w2q, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(NE * D * INTER))
    w2s = ptr_buf_tensor(arg_w2s, fx.Int32, num_records_bytes=fx.Int64(NE * D * (INTER // 32)))

    def token(row_local):
        return fx.Int32(_global_i32_at(arg_mind, m_row + row_local)) & fx.Int32(0x00FFFFFF)

    # ---- X (and its scales) -> LDS. Padding rows (token >= ntok) load row 0; never stored out.
    PIECES = D // 16
    n_x = BM * PIECES // 256
    toks = []
    for i in range_constexpr(n_x):
        c = tx + fx.Int32(i * 256)
        t = token(c // fx.Int32(PIECES))
        toks.append((t < i32_ntok).select(t, fx.Int32(0)))
    for i in range_constexpr(n_x):
        c = tx + fx.Int32(i * 256)
        row, piece = c // fx.Int32(PIECES), c % fx.Int32(PIECES)
        v = buf_copy_load(xq, toks[i] * fx.Int32(PIECES) + piece, fx.Int32, 4)
        base = (row * fx.Int32(D) + piece * fx.Int32(16)) // fx.Int32(4)
        for j in range_constexpr(4):
            ldsw[base + fx.Int32(j)] = fx.Int32(v[j])
    SW = D // 128  # X scale words per row
    # (predicated by address: threads past the scale words write the scratch word after Hs)
    xs_ok = tx < fx.Int32(BM * SW)
    row = xs_ok.select(tx, fx.Int32(0)) // fx.Int32(SW)
    t = token(row)
    t = (t < i32_ntok).select(t, fx.Int32(0))
    xs_val = fx.Int32(xs[t * fx.Int32(SW) + tx % fx.Int32(SW)])
    ldsw[xs_ok.select(fx.Int32(XS_OFF // 4) + tx, fx.Int32(SCRATCH // 4))] = xs_val

    def lds_frag(byte_off):
        lo = Vec(lds_vec_load(lds_i32, byte_off, Vec.make_type(4, fx.Int32), fx.Int32, align=16))
        hi = Vec(lds_vec_load(lds_i32, byte_off + fx.Int32(64), Vec.make_type(4, fx.Int32), fx.Int32, align=16))
        f = fx.make_rmem_tensor(8, fx.Int32)
        f.store(Vec.from_elements([lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32))
        return f

    def glob_frag(buf, unit16):
        lo = buf_copy_load(buf, unit16, fx.Int32, 4)
        hi = buf_copy_load(buf, unit16 + fx.Int32(4), fx.Int32, 4)
        f = fx.make_rmem_tensor(8, fx.Int32)
        f.store(Vec.from_elements([lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32))
        return f

    shift = g * fx.Int32(8)
    atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, Float8E4M3FN, Float8E4M3FN, opsel_a=0, opsel_b=0))
    zero4 = fx.full(4, 0.0, fx.Float32)
    acc_y = [[fx.make_rmem_tensor(4, fx.Float32) for _ in range(num_acc_y)] for _ in range(m_repeat)]
    for mi in range_constexpr(m_repeat):
        for ni in range_constexpr(num_acc_y):
            acc_y[mi][ni].store(zero4)
    acc_g = [[fx.make_rmem_tensor(4, fx.Float32) for _ in range(num_acc_1)] for _ in range(m_repeat)]
    acc_u = [[fx.make_rmem_tensor(4, fx.Float32) for _ in range(num_acc_1)] for _ in range(m_repeat)]
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()

    e64 = e * fx.Int32(2 * INTER)
    for c in range_constexpr(n_chunks):
        # ---- stage 1: G, U for this wave's 32 gate / 32 up columns of chunk c
        for mi in range_constexpr(m_repeat):
            for ni in range_constexpr(num_acc_1):
                acc_g[mi][ni].store(zero4)
                acc_u[mi][ni].store(zero4)
        gate_row = [fx.Int32(c * TILE_I + ni * 16) + wave * fx.Int32(n1_per_wave) + r16 for ni in range(num_acc_1)]
        for ks in range_constexpr(KS1):
            bg, bu, sg, su = [], [], [], []
            for ni in range_constexpr(num_acc_1):
                rg = e64 + gate_row[ni]
                ru = rg + fx.Int32(INTER)
                koff = fx.Int32(ks * 8) + g  # 16 B units: (ks*128 + 16g) / 16
                bg.append(glob_frag(w1, rg * fx.Int32(D // 16) + koff))
                bu.append(glob_frag(w1, ru * fx.Int32(D // 16) + koff))
                sg.append(fx.Int32(w1s[rg * fx.Int32(SW) + fx.Int32(ks)]) >> shift)
                su.append(fx.Int32(w1s[ru * fx.Int32(SW) + fx.Int32(ks)]) >> shift)
            for mi in range_constexpr(m_repeat):
                row = fx.Int32(mi * 16) + r16
                a = lds_frag(row * fx.Int32(D) + fx.Int32(ks * 128) + g * fx.Int32(16))
                sa = fx.Int32(ldsw[fx.Int32(XS_OFF // 4) + row * fx.Int32(SW) + fx.Int32(ks)]) >> shift
                for ni in range_constexpr(num_acc_1):
                    fx.gemm(atom, acc_g[mi][ni], a, bg[ni], acc_g[mi][ni], scale_a=sa, scale_b=sg[ni])
                    fx.gemm(atom, acc_u[mi][ni], a, bu[ni], acc_u[mi][ni], scale_a=sa, scale_b=su[ni])
        # ---- H = swiglu7(G, U) -> MXFP8 in LDS. Lane (g, r16) holds rows 16mi+4g+i, columns
        # 32*wave + 16ni + r16: a 32-column scale block is one wave's two tiles across its 16 lanes.
        gpu.barrier()  # the previous chunk's stage 2 has read H
        for mi in range_constexpr(m_repeat):
            hs = [_swiglu4s(fx.Vector(fx.memref_load_vec(acc_g[mi][ni])),
                            fx.Vector(fx.memref_load_vec(acc_u[mi][ni])), situ.neg_clamp_limit)
                  for ni in range_constexpr(num_acc_1)]
            for i in range_constexpr(4):
                amax = hs[0][i].maximumf(-hs[0][i]).maximumf(hs[1][i].maximumf(-hs[1][i]))
                for off in (1, 2, 4, 8):
                    amax = amax.maximumf(amax.shuffle_xor(off, 64))
                ex = _mx8_exponent(amax)
                inv = ((fx.Int32(254) - ex) << 23).bitcast(fx.Float32)  # 2^(127 - ex)
                row = fx.Int32(mi * 16) + g * fx.Int32(4) + fx.Int32(i)
                for ni in range_constexpr(num_acc_1):
                    q = fx.Int32(rocdl.cvt_pk_fp8_f32(T.i32, hs[ni][i] * inv, hs[ni][i] * inv, fx.Int32(0), False))
                    col = wave * fx.Int32(n1_per_wave) + fx.Int32(ni * 16) + r16
                    ldsb[fx.Int32(H_OFF) + row * fx.Int32(TILE_I) + col] = fx.Int8(_raw(q & fx.Int32(0xFF)))
                hs_addr = (r16 == fx.Int32(0)).select(fx.Int32(HS_OFF) + row * fx.Int32(TILE_I // 32) + wave,
                                                      fx.Int32(SCRATCH) + lane)
                ldsb[hs_addr] = fx.Int8(_raw(ex))
        gpu.barrier()
        # ---- stage 2: Y += H @ W2[c] for this wave's 64 output columns (K = 128, one step)
        bys, sbs = [], []
        for ni in range_constexpr(num_acc_y):
            n = e * fx.Int32(D) + wave * fx.Int32(ny_per_wave) + fx.Int32(ni * 16) + r16
            bys.append(glob_frag(w2, n * fx.Int32(INTER // 16) + fx.Int32(c * 8) + g))
            sbs.append(fx.Int32(w2s[n * fx.Int32(INTER // 128) + fx.Int32(c)]) >> shift)
        for mi in range_constexpr(m_repeat):
            row = fx.Int32(mi * 16) + r16
            a = lds_frag(fx.Int32(H_OFF) + row * fx.Int32(TILE_I) + g * fx.Int32(16))
            sa = fx.Int32(ldsw[fx.Int32(HS_OFF // 4) + row]) >> shift
            for ni in range_constexpr(num_acc_y):
                fx.gemm(atom, acc_y[mi][ni], a, bys[ni], acc_y[mi][ni], scale_a=sa, scale_b=sbs[ni])

    gpu.barrier()
    accm = [[acc_y[i][j].load().ir_value() for j in range(num_acc_y)] for i in range(m_repeat)]
    _atomic_bf16_epilog_batched(lds_i32, accm, arg_out, arg_mind, arg_sweights, m_row, fx.Int32(0), wave, lane,
                                i32_ntok, BM, D, D, False)


@functools.cache
def compile_mx8(*, BM, D, INTER, NE, TILE_I):
    assert D % 128 == 0 and INTER % TILE_I == 0 and TILE_I == 128 and BM % 16 == 0
    lds_bytes = max(BM * D + BM * (D // 32) + BM * TILE_I + BM * (TILE_I // 32) + 64, BM * D * 4)

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=f"magi2_mhmoe_mx8_bm{BM}_d{D}_i{INTER}_ne{NE}", known_block_size=[256, 1, 1])
    def kernel(arg_xq: fx.Int64, arg_xs: fx.Int64, arg_w1q: fx.Int64, arg_w1s: fx.Int64, arg_w2q: fx.Int64,
               arg_w2s: fx.Int64, arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_mind: fx.Int64,
               arg_sweights: fx.Int64, i32_ntok: fx.Int32, f32_limit: fx.Float32, arg_out: fx.Int64):
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        lds_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        lane = tx % 64
        wave = rocdl.readfirstlane(T.i32, tx // 64)
        bound = _global_i32_at(arg_cumsum, fx.Int32(0)) // fx.Int32(BM)
        if bx < bound:
            one = fx.Float32(1.0)
            situ = situ_params(one, one, one, one, f32_limit)
            _body(lds_i32, arg_xq, arg_xs, arg_w1q, arg_w1s, arg_w2q, arg_w2s, arg_eids, arg_mind, arg_sweights,
                  arg_out, bx, lane, wave, i32_ntok, situ, BM=BM, D=D, INTER=INTER, NE=NE, TILE_I=TILE_I)

    @flyc.jit
    def launch(arg_xq: fx.Int64, arg_xs: fx.Int64, arg_w1q: fx.Int64, arg_w1s: fx.Int64, arg_w2q: fx.Int64,
               arg_w2s: fx.Int64, arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_mind: fx.Int64,
               arg_sweights: fx.Int64, i32_ntok: fx.Int32, i32_grid: fx.Int32, f32_limit: fx.Float32,
               arg_out: fx.Int64, stream: fx.Stream):
        kernel(arg_xq, arg_xs, arg_w1q, arg_w1s, arg_w2q, arg_w2s, arg_eids, arg_cumsum, arg_mind, arg_sweights,
               i32_ntok, f32_limit, arg_out).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(256, 1, 1),
                                                    stream=stream)

    return launch


CONFIG = dict(BM=64, TILE_I=128)


def quant_mx8(x: torch.Tensor):
    """x [..., K] -> (fp8 E4M3 [..., K], E8M0 exponent bytes uint8 [..., K/32]): per block of 32 along K,
    scale 2^ceil(log2(amax / 448)) (rocm/mxfp6_fake.fake_mx's convention), values rounded to nearest."""
    shape = x.shape
    v = x.float().reshape(-1, 32)
    amax = v.abs().amax(1, keepdim=True)
    ex = torch.ceil(torch.log2(amax.clamp_min(1e-30) / FP8_MAX)).clamp(-126, 127)
    ex = torch.where(amax == 0, torch.zeros_like(ex), ex)
    q = (v / torch.exp2(ex)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).reshape(shape)
    return q, (ex + 127).to(torch.uint8).reshape(*shape[:-1], shape[-1] // 32)


def prepare(W_gate: torch.Tensor, W_up: torch.Tensor, W_down: torch.Tensor):
    """W_gate/W_up [E, D, I], W_down [E, I, D] bf16 -> w1 [E, 2I, D] (gate rows, up rows) and w2 [E, D, I],
    each as (fp8, E8M0 scale bytes) blocked along K."""
    w1 = torch.cat([W_gate.transpose(1, 2), W_up.transpose(1, 2)], 1).contiguous()
    w2 = W_down.transpose(1, 2).contiguous()
    return quant_mx8(w1) + quant_mx8(w2)


def moe(rows: torch.Tensor, prepared, topk_weight: torch.Tensor, topk_ids: torch.Tensor, out: torch.Tensor,
        swiglu_limit: float = 7.0) -> None:
    """rows [M, D] bf16; prepared = prepare(...); topk [M, K] (flattened head*expert ids). out [M, D] bf16."""
    from aiter.fused_moe import moe_sorting
    from flydsl.runtime.device import get_rocm_arch  # noqa: F401

    w1q, w1s, w2q, w2s = prepared
    M, D = rows.shape
    E, two_i, _ = w1q.shape
    INTER = two_i // 2
    xq, xs = quant_mx8(rows)
    sorted_ids, sorted_weights, sorted_experts, cumsum, _ = moe_sorting(
        topk_ids, topk_weight, E, D, rows.dtype, CONFIG["BM"])
    out.zero_()
    grid = int(sorted_experts.numel())
    launch = compile_mx8(D=D, INTER=INTER, NE=E, **CONFIG)
    _run_compiled(launch, xq.data_ptr(), xs.data_ptr(), w1q.data_ptr(), w1s.data_ptr(), w2q.data_ptr(),
                  w2s.data_ptr(), sorted_experts.data_ptr(), cumsum.data_ptr(), sorted_ids.data_ptr(),
                  sorted_weights.data_ptr(), int(M), grid, float(swiglu_limit), out.data_ptr(),
                  torch.cuda.current_stream())
