"""MAGI-2 multi-head MoE as one fused FlyDSL kernel (MAGI2_MOE_BACKEND=flydsl).

One workgroup per BM-row block of one (flattened head*expert) expert, the rows in AITER
moe_sorting order:
    X  [BM, D]   gathered once into LDS (D = 256, the MoE head dim)
    for each 128-wide chunk c of the expert dim (I = 1280):
        G, U = X @ W1[c]            MFMA 16x16x32 bf16, gate/up accumulators in registers
        H    = swiglu7(G, U) -> bf16 written to LDS in the A-operand layout
        Y   += H @ W2[c]            second MFMA, Y [BM, D] accumulated in registers
    out[token] += routing_weight * Y   (bf16 atomic scatter)
so the [rows*topk, I] intermediate of a 2-stage MoE never reaches HBM.

Built from AITER's a16wmix MoE pieces (aiter/ops/flydsl/kernels/moe_2stage_a16wmix): the A
gather/LDS loader, the bf16 preshuffled-weight B loader, the bf16 MFMA helper, the gpt-oss
swiglu activation and the atomic bf16 epilogue. Weights are the shuffle_weight(16,16) layouts
rocm/moe.py prepares: w1 [E, 2I, D] (gate rows then up rows), w2 [E, D, I].
"""
import functools

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.act import gate_up_act, situ_params
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.gemm2 import _atomic_bf16_epilog
from aiter.ops.flydsl.kernels.moe_2stage_a16wmix.utils import (
    _global_i32_at,
    _mma_bf16,
    make_a_loader,
    make_b_loader,
)
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import lds_typed_ptr
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw


def _fused_body(lds_raw_ptr, arg_x, arg_w1, arg_w2, arg_eids, arg_mind, arg_sweights, arg_out,
                bx_i32, lane, wave, i32_ntok, situ, *, BM, D, INTER, NE, TILE_I, rocm_arch, PIPELINE=True, SUB=1):
    _is_gfx942 = str(rocm_arch).startswith("gfx942")
    m_repeat = BM // 16
    A_BYTES = BM * D * 2
    H_BYTES = BM * TILE_I * 2
    SUB_I = TILE_I // SUB  # stage 1 runs a chunk as SUB sub-chunks (fewer live accumulators)
    n1_per_wave = SUB_I // 4  # gate (and up) columns of a sub-chunk per wave
    num_acc_1 = n1_per_wave // 16
    ny_per_wave = D // 4  # output columns per wave
    num_acc_y = ny_per_wave // 16
    k_unroll_1 = (D * 2) // 64  # K micro-steps over the resident X tile
    k_unroll_2 = (TILE_I * 2) // 64  # K micro-steps over one H chunk
    n_chunks = INTER // TILE_I

    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, bx_i32)))
    m_row = bx_i32 * fx.Int32(BM)

    b1 = make_b_loader(arg_w1, arg_w1, N_OUT=2 * INTER, K=D, NE=NE, e=e, lane_div_16=lane_div_16,
                       lane_mod_16=lane_mod_16, TILE_K=D, w_dtype="bf16", b_cache_mod=2, rocm_arch=rocm_arch)
    b2 = make_b_loader(arg_w2, arg_w2, N_OUT=D, K=INTER, NE=NE, e=e, lane_div_16=lane_div_16,
                       lane_mod_16=lane_mod_16, TILE_K=TILE_I, w_dtype="bf16", b_cache_mod=2, rocm_arch=rocm_arch)

    c_k_div4 = (D * 2) // 4

    def _x_row_dwords(row_local):
        fused = fx.Int32(_global_i32_at(arg_mind, m_row + row_local))
        return (fused & 0x00FFFFFF) * fx.Int32(c_k_div4)

    num_i32 = (A_BYTES + H_BYTES) // 4
    x_loader = make_a_loader(
        lds_raw_ptr, num_i32=num_i32, BM=BM, TILE_K=D, KH_TILE_BYTES=D * 2, k_blocks16=(D * 2) // 16,
        lane_div_16=lane_div_16, lane_mod_16=lane_mod_16, swizzle=False, a_ptr=arg_x,
        a_num_bytes=fx.Int64(i32_ntok) * fx.Int64(c_k_div4) * 4, a_load_threads=256,
        row_base_dwords=_x_row_dwords, dma_cache_mod=2, dma_via_vgpr=_is_gfx942,
    )
    h_loader = make_a_loader(
        lds_raw_ptr, num_i32=num_i32, BM=BM, TILE_K=TILE_I, KH_TILE_BYTES=TILE_I * 2,
        k_blocks16=(TILE_I * 2) // 16, lane_div_16=lane_div_16, lane_mod_16=lane_mod_16, swizzle=False,
        a_ptr=arg_x, a_num_bytes=fx.Int64(16), a_load_threads=256,
        row_base_dwords=lambda row_local: row_local * fx.Int32(0), dma_cache_mod=2, dma_via_vgpr=_is_gfx942,
        k_grp_base_bytes=fx.Int32(A_BYTES), A_SLOT_BYTES=0,
    )
    lds_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
    lds_h_bf16 = lds_typed_ptr(lds_i32, T.bf16)

    if const_expr(_is_gfx942):
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
    else:
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
    _mma = functools.partial(_mma_bf16, mma_atom, _is_gfx942)

    acc_layout = fx.make_layout(4, 1)
    zero4 = fx.full(4, 0.0, fx.Float32)
    acc_y = [[fx.make_rmem_tensor(acc_layout, fx.Float32) for _ in range(num_acc_y)] for _ in range(m_repeat)]
    for mi in range_constexpr(m_repeat):
        for ni in range_constexpr(num_acc_y):
            acc_y[mi][ni].store(zero4)
    acc_g = [[fx.make_rmem_tensor(acc_layout, fx.Float32) for _ in range(num_acc_1)] for _ in range(m_repeat)]
    acc_u = [[fx.make_rmem_tensor(acc_layout, fx.Float32) for _ in range(num_acc_1)] for _ in range(m_repeat)]

    # X tile -> LDS once.
    x_loader.store_tile(fx.Int32(0))
    rocdl.s_waitcnt(lgkmcnt=0)
    gpu.barrier()

    wave_n1 = wave * fx.Int32(n1_per_wave)
    wave_ny = wave * fx.Int32(ny_per_wave)
    cols_y = [b2.col(fx.Int32(0), wave_ny, fx.Int32(ni * 16)) for ni in range_constexpr(num_acc_y)]

    # W1 is read in K halves (128 of D=256) so a prefetched unit is 64 VGPRs.
    KH = D // 2
    k_unroll_h = (KH * 2) // 64
    b1h = make_b_loader(arg_w1, arg_w1, N_OUT=2 * INTER, K=D, NE=NE, e=e, lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16, TILE_K=KH, w_dtype="bf16", b_cache_mod=2, rocm_arch=rocm_arch)
    pair_cols = [[[b1h.col_pair(fx.Int32(c * TILE_I + sb * SUB_I), wave_n1, fx.Int32(ni * 16), shift=fx.Int32(INTER))
                   for ni in range_constexpr(num_acc_1)] for sb in range(SUB)] for c in range(n_chunks)]

    # Load units in compute order: per chunk, per sub-chunk the two W1 K halves, then W2.
    units = [x for c in range(n_chunks) for x in [(c, sb, u) for sb in range(SUB) for u in range(2)] + [(c, None, 2)]]

    def issue(unit):
        c, sb, u = unit
        if u < 2:
            base = fx.Int32(u * KH)
            return ([b1h.load_raw(base, p[0]) for p in pair_cols[c][sb]],
                    [b1h.load_raw(base, p[1]) for p in pair_cols[c][sb]])
        return [b2.load_raw(fx.Int32(c * TILE_I), col) for col in cols_y]

    def stage1_half(u, raw):
        g_raw, u_raw = raw
        for kl in range_constexpr(k_unroll_h):
            gbs = [b1h.upconvert(g_raw[ni], kl, None) for ni in range_constexpr(num_acc_1)]
            ubs = [b1h.upconvert(u_raw[ni], kl, None) for ni in range_constexpr(num_acc_1)]
            for mi in range_constexpr(m_repeat):
                a8 = x_loader.load(mi, u * k_unroll_h + kl)
                for ni in range_constexpr(num_acc_1):
                    _mma(acc_g[mi][ni], a8, gbs[ni])
                    _mma(acc_u[mi][ni], a8, ubs[ni])

    def write_h(sb):
        if const_expr(sb == 0):
            gpu.barrier()  # the previous chunk's stage 2 has finished reading H
        for mi in range_constexpr(m_repeat):
            for ii in range_constexpr(4):
                row = fx.Int32(mi * 16) + lane_div_16 * fx.Int32(4) + fx.Int32(ii)
                for ni in range_constexpr(num_acc_1):
                    g = fx.Float32(fx.Vector(fx.memref_load_vec(acc_g[mi][ni]))[ii])
                    u = fx.Float32(fx.Vector(fx.memref_load_vec(acc_u[mi][ni]))[ii])
                    h = gate_up_act("swiglu", [g], [u], situ)[0]
                    col = fx.Int32(sb * SUB_I) + wave_n1 + fx.Int32(ni * 16) + lane_mod_16
                    lds_h_bf16[fx.Int32(A_BYTES // 2) + row * fx.Int32(TILE_I) + col] = h.to(fx.BFloat16)
        if const_expr(sb == SUB - 1):
            gpu.barrier()

    def stage2(y_raw):
        for ku in range_constexpr(k_unroll_2):
            bbs = [b2.upconvert(y_raw[ni], ku, None) for ni in range_constexpr(num_acc_y)]
            for mi in range_constexpr(m_repeat):
                a8 = h_loader.load(mi, ku)
                for ni in range_constexpr(num_acc_y):
                    _mma(acc_y[mi][ni], a8, bbs[ni])

    inflight = issue(units[0])
    for k in range_constexpr(len(units)):
        c, sb, u = units[k]
        cur = inflight
        if const_expr(PIPELINE and k + 1 < len(units)):
            inflight = issue(units[k + 1])  # one unit ahead, overlapping this unit's MFMAs
        if const_expr(u == 0):
            for mi in range_constexpr(m_repeat):
                for ni in range_constexpr(num_acc_1):
                    acc_g[mi][ni].store(zero4)
                    acc_u[mi][ni].store(zero4)
        if const_expr(u < 2):
            stage1_half(u, cur)
            if const_expr(u == 1):
                write_h(sb)
        else:
            stage2(cur)
        if const_expr(not PIPELINE and k + 1 < len(units)):
            inflight = issue(units[k + 1])

    gpu.barrier()
    accm_v = [[acc_y[i][j].load().ir_value() for j in range(num_acc_y)] for i in range(m_repeat)]
    _atomic_bf16_epilog(lds_i32, accm_v, arg_out, arg_mind, arg_sweights, m_row, fx.Int32(0), wave, lane,
                        i32_ntok, BM, D, D, _is_gfx942)


@functools.cache
def compile_fused_mhmoe(*, BM, D, INTER, NE, TILE_I, rocm_arch, XCD_REMAP=True, PIPELINE=True, SUB=1):
    assert D % 256 == 0 and INTER % TILE_I == 0 and TILE_I % 128 == 0 and BM % 16 == 0
    lds_bytes = max(BM * D * 2 + BM * TILE_I * 2, BM * D * 4)

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_bytes, 16]

    @flyc.kernel(name=f"magi2_mhmoe_fused_bm{BM}_d{D}_i{INTER}_ne{NE}_ti{TILE_I}_x{int(XCD_REMAP)}_p{int(PIPELINE)}_s{SUB}", known_block_size=[256, 1, 1])
    def kernel(arg_x: fx.Int64, arg_w1: fx.Int64, arg_w2: fx.Int64, arg_eids: fx.Int64, arg_cumsum: fx.Int64,
               arg_mind: fx.Int64, arg_sweights: fx.Int64, i32_ntok: fx.Int32, i32_grid_total: fx.Int32,
               f32_limit: fx.Float32, arg_out: fx.Int64):
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        tx = fx.Int32(gpu.thread_id("x"))
        bx = fx.Int32(gpu.block_id("x"))
        lane = tx % 64
        wave = rocdl.readfirstlane(T.i32, tx // 64)
        bound = _global_i32_at(arg_cumsum, fx.Int32(0)) // fx.Int32(BM)
        if const_expr(XCD_REMAP):
            per_xcd = (fx.Int32(i32_grid_total) + fx.Int32(7)) // fx.Int32(8)
            bx = (bx % fx.Int32(8)) * per_xcd + bx // fx.Int32(8)
        if bx < bound:
            one = fx.Float32(1.0)
            situ = situ_params(one, one, one, one, f32_limit)
            _fused_body(lds_raw_ptr, arg_x, arg_w1, arg_w2, arg_eids, arg_mind, arg_sweights, arg_out, bx, lane,
                        wave, i32_ntok, situ, BM=BM, D=D, INTER=INTER, NE=NE, TILE_I=TILE_I, rocm_arch=rocm_arch,
                        PIPELINE=PIPELINE, SUB=SUB)

    @flyc.jit
    def launch(arg_x: fx.Int64, arg_w1: fx.Int64, arg_w2: fx.Int64, arg_eids: fx.Int64, arg_cumsum: fx.Int64,
               arg_mind: fx.Int64, arg_sweights: fx.Int64, i32_ntok: fx.Int32, i32_grid: fx.Int32,
               f32_limit: fx.Float32, arg_out: fx.Int64, stream: fx.Stream):
        kernel(arg_x, arg_w1, arg_w2, arg_eids, arg_cumsum, arg_mind, arg_sweights, i32_ntok, i32_grid,
               f32_limit, arg_out).launch(grid=(fx.Int64(i32_grid), 1, 1), block=(256, 1, 1), stream=stream)

    return launch


def fused_mhmoe(rows: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, topk_weight: torch.Tensor,
                topk_ids: torch.Tensor, *, swiglu_limit: float = 7.0, BM: int = 64, TILE_I: int = 128,
                xcd_remap: bool = True, pipeline: bool = True, sub: int = 1) -> torch.Tensor:
    """rows [M, D] bf16; w1 [E, 2I, D], w2 [E, D, I] shuffle_weight(16,16) bf16; topk [M, K]. -> [M, D] bf16."""
    from aiter.fused_moe import moe_sorting
    from flydsl.runtime.device import get_rocm_arch

    M, D = rows.shape
    E, two_i, _ = w1.shape
    INTER = two_i // 2
    sorted_ids, sorted_weights, sorted_experts, cumsum, _ = moe_sorting(
        topk_ids, topk_weight, E, D, rows.dtype, BM
    )
    out = torch.zeros_like(rows)
    # The XCD remap is a bijection on a grid that is a multiple of 8; extra blocks exit on the bound.
    grid = (int(sorted_experts.numel()) + 7) // 8 * 8
    launch = compile_fused_mhmoe(BM=BM, D=D, INTER=INTER, NE=E, TILE_I=TILE_I, rocm_arch=str(get_rocm_arch()),
                                 XCD_REMAP=xcd_remap, PIPELINE=pipeline, SUB=sub)
    _run_compiled(
        launch, rows.data_ptr(), w1.data_ptr(), w2.data_ptr(), sorted_experts.data_ptr(), cumsum.data_ptr(),
        sorted_ids.data_ptr(), sorted_weights.data_ptr(), int(M), grid, float(swiglu_limit),
        out.data_ptr(), torch.cuda.current_stream(),
    )
    return out
