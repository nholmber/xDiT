"""linear_proj as an SDMA consumer GEMM (MAGI2_PROJ_CONSUMER=1; needs MAGI2_A6W6_PROJ=1 and the early-KV
SDMA Ulysses attention), the Wan post-attention pattern.

Token owner r sends, with its Q, a small aux block to every attention rank q: the gate logits of q's
heads for r's tokens, g_r[:, q*h:(q+1)*h] in permuted (modality) order, and r's permutation perm_r.
Attention rank q then, in one FlyDSL pass over its output (all P*T tokens, its h heads), folds the
sink in, gates, permutes rows to each owner's modality order and stores MXFP6 A per destination r
in the consumer GEMM's slice-packed layout without guard tiles ("compact": row block stride K1 = h
tiles, checked bit for bit against the padded layout in tests/test_compact_slices.py). Each block goes
to r's return inbox at slice q with one SDMA copy for the codes and one for the scales; their flag
words are the consumer GEMM's flags (word q of the return channel). Owner r runs the A6W6 host GEMM
as a consumer of that inbox (k_wait = P, own slice read in place from its local send buffer) and gets
linear_proj's output in permuted order, as the bf16 path does. No receiver-side pass.

Wire bytes per (token, head): 96 codes + 3 scale bytes (MXFP6) vs 256 bf16 / 132 FP8 return.
"""
import os

import torch

from xfuser.model_executor.models.magi2.rocm import a6w6_linear as _a6w6

TILE_BYTES, SCALE_TILE_BYTES, PADK = 24576, 1024, 2
WAVES = 4
_compiled = {}


def enabled() -> bool:
    return os.environ.get("MAGI2_PROJ_CONSUMER", "0") == "1" and _a6w6.enabled()


class Layout:
    """Byte layout of the return inbox (shared) and of the local send buffer (same layout):
    codes of slices 0..P-1, slack, scales of slices 0..P-1, slack. Slice s = rank s's heads."""

    def __init__(self, P: int, T: int, h: int, D: int = 128):
        assert D == 128
        self.P, self.T, self.h, self.D = P, T, h, D
        self.MB = (T + 255) // 256
        self.K1 = h
        self.Bc = self.MB * h * TILE_BYTES
        self.Bs = self.MB * h * SCALE_TILE_BYTES
        slack_c, slack_s = 2 * (h + PADK) * TILE_BYTES, 2 * (h + PADK) * SCALE_TILE_BYTES
        self.Soff = P * self.Bc + slack_c
        self.nbytes = self.Soff + P * self.Bs + slack_s
        self.aux_bytes = (T * h * 2 + T * 4 + 255) // 256 * 256  # g [T, h] bf16, perm [T] int32

    def key(self):
        return (self.P, self.T, self.h)


def pack_aux(g: torch.Tensor, perm: torch.Tensor, L: Layout, out: torch.Tensor = None) -> torch.Tensor:
    """g [T, H] (permuted order), perm [T] int64 -> uint8 [P, aux_bytes]: block q = (g[:, q's heads],
    perm as int32), what attention rank q needs from this owner."""
    P, T, h = L.P, L.T, L.h
    if out is None:
        out = torch.empty(P, L.aux_bytes, dtype=torch.uint8, device=g.device)
    out[:, : T * h * 2].view(torch.bfloat16).view(P, T, h).copy_(g.view(T, P, h).transpose(0, 1))
    out[:, T * h * 2 : T * h * 2 + T * 4].view(torch.int32).copy_(perm.to(torch.int32).expand(P, T))
    return out


def _build_sender(P: int, h: int, D: int):
    _a6w6._kernels()
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    from aiter.ops.flydsl.kernels import mxfp6_a_store as ms
    from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

    class StoreCompact(ms.StoreAMxfp6):
        """StoreAMxfp6 with the row block stride K / 128 tiles (no PADK guard tiles)."""

        def __init__(self, packed, scales, c_rows, c_cols, lane_id):
            self.lane_id = lane_id
            self.qpos = lane_id % 4
            self.sign1 = ((self.qpos % 2) == 1).select(fx.Float32(-1.0), fx.Float32(1.0))
            self.sign2 = (self.qpos >= 2).select(fx.Float32(-1.0), fx.Float32(1.0))
            self.c_rows = c_rows
            self.nk_pad = c_cols // ms.K_TILE
            tiles = (fx.Int64(c_rows) + (ms.TILE_ROWS - 1)) // ms.TILE_ROWS * fx.Int64(self.nk_pad)
            self.packed_bytes = tiles * ms.PACKED_TILE_BYTES
            self.scale_bytes = tiles * ms.SCALE_TILE_BYTES
            self.words4 = ptr_buf_tensor(packed, fx.Int32, unit_elems=4, unit_stride=1,
                                         num_records_bytes=self.packed_bytes)
            self.words2 = ptr_buf_tensor(packed, fx.Int32, unit_elems=2, unit_stride=1,
                                         num_records_bytes=self.packed_bytes)
            self.bytes = ptr_buf_tensor(scales, fx.Int8, num_records_bytes=self.scale_bytes)

    COLS = h * D
    LOG2E = 1.4426950408889634

    def sigmoid(x):
        return fx.Float32(1.0) / (fx.Float32(1.0) + fx.math.exp2(x * fx.Float32(-LOG2E)))

    @flyc.kernel(name=f"magi2_fold_gate_permute_mxfp6_p{P}_h{h}", known_block_size=[WAVES * 64, 1, 1])
    def kernel(o: fx.Int64, lse: fx.Int64, lse_sink: fx.Int64, aux: fx.Int64, out: fx.Int64,
               T: fx.Int32, lse_sh: fx.Int32, lse_sn: fx.Int32, aux_bytes: fx.Int32,
               bc: fx.Int64, soff: fx.Int64, bs: fx.Int64):
        lane = fx.thread_idx.x % 64
        wave = fx.thread_idx.x // 64
        idx = fx.Int32(fx.block_idx.x) * WAVES + fx.Int32(wave)
        rows = T * P
        live = idx < rows
        idx = live.select(idx, fx.Int32(0))
        r = idx // T
        p = idx % T
        head_raw = lane // 16
        lane_ok = head_raw < h
        head = lane_ok.select(head_raw, fx.Int32(0))
        aux_r = aux + fx.Int64(r) * fx.Int64(aux_bytes)
        permb = ptr_buf_tensor(aux_r + fx.Int64(T) * (h * 2), fx.Int32, num_records_bytes=fx.Int64(T) * 4)
        gb = ptr_buf_tensor(aux_r, fx.BFloat16, num_records_bytes=fx.Int64(T) * (h * 2))
        n = r * T + permb[p]
        ob = ptr_buf_tensor(o, fx.BFloat16, unit_elems=8, num_records_bytes=fx.Int64(rows) * (COLS * 2))
        lb = ptr_buf_tensor(lse, fx.Float32, num_records_bytes=fx.Int64(lse_sh) * (h * 4))
        sb = ptr_buf_tensor(lse_sink, fx.Float32, num_records_bytes=fx.Int64(h * 4))
        ov = buf_copy_load(ob, (n * h + head) * (D // 8) + lane % 16, fx.BFloat16, 8).to(fx.Float32)
        lv = lb[head * lse_sh + n * lse_sn]
        w = sigmoid(lv - sb[head])
        s = sigmoid(fx.Float32(gb[p * h + head].to(fx.Float32))).to(fx.BFloat16).to(fx.Float32)
        of = fx.Vector.from_elements([ov[k] * w for k in range(8)], fx.Float32).to(fx.BFloat16).to(fx.Float32)
        y = fx.Vector.from_elements([of[k] * s for k in range(8)], fx.Float32).to(fx.BFloat16).to(fx.Float32)
        store = StoreCompact(out + fx.Int64(r) * bc, out + soff + fx.Int64(r) * bs, T, COLS, lane)
        ok = live & lane_ok
        store.store_row([y[k] for k in range_constexpr(8)], ok.select(p, T), lane * 8)

    @flyc.jit
    def launch(o: fx.Int64, lse: fx.Int64, lse_sink: fx.Int64, aux: fx.Int64, out: fx.Int64, T: fx.Int32,
               lse_sh: fx.Int32, lse_sn: fx.Int32, aux_bytes: fx.Int32, bc: fx.Int64, soff: fx.Int64,
               bs: fx.Int64, stream: fx.Stream):
        kernel(o, lse, lse_sink, aux, out, T, lse_sh, lse_sn, aux_bytes, bc, soff, bs).launch(
            grid=((T * P + WAVES - 1) // WAVES, 1, 1), block=(WAVES * 64, 1, 1), stream=stream)

    return launch


def fold_gate_quant(o, lse, lse_sink, aux_box, L: Layout, out: torch.Tensor):
    """o [P*T, h, D] bf16 (unfolded attention output), lse [h, P*T] fp32, lse_sink [h] fp32,
    aux_box uint8 [P, aux_bytes] (block r from owner r) -> MXFP6 A blocks per destination into
    `out` (uint8, Layout)."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    key = ("send", L.P, L.h, L.D)
    k = _compiled.get(key)
    if k is None:
        k = _compiled[key] = _build_sender(L.P, L.h, L.D)
    assert o.is_contiguous() and lse_sink is not None and aux_box.is_contiguous()
    _run_compiled(k, o.data_ptr(), lse.data_ptr(), lse_sink.data_ptr(), aux_box.data_ptr(), out.data_ptr(), L.T,
                  lse.stride(0), lse.stride(1), L.aux_bytes, L.Bc, L.Soff, L.Bs,
                  fx.Stream(torch.cuda.current_stream()))
    return out


def _consumer_kernel(L: Layout, wait_all: bool):
    key = ("gemm", L.P, L.MB, L.h, wait_all)
    k = _compiled.get(key)
    if k is None:
        from aiter.jit.utils.chip_info import get_cu_num

        host, _ = _a6w6._kernels()
        k = _compiled[key] = host.compile_a6w6_host_4w(
            K=L.P * L.h * L.D, num_cu=get_cu_num(), a_tile_strides=(L.K1, L.MB * L.K1), a_slice_tiles=L.K1,
            k_wait=L.P, k_wait_all=wait_all, a_self_delta=True)
    return k


def consumer_gemm(lin: "_a6w6.A6W6Linear", inbox: torch.Tensor, local: torch.Tensor, L: Layout, flags_ptr: int,
                  target: int, me: int, out: torch.Tensor = None) -> torch.Tensor:
    """linear_proj over the return inbox (uint8, Layout), own slice from `local`, waiting for flag
    word s >= target at flags_ptr + 4 s for every other slice s. [T, N] bf16."""
    import flydsl.expr as fx

    wait_all = os.environ.get("MAGI2_PROJ_CONSUMER_WAIT_ALL", "1") == "1"
    k = _consumer_kernel(L, wait_all)
    if out is None:
        out = torch.empty(L.T, lin.N, dtype=torch.bfloat16, device=inbox.device)
    lin._run(k, inbox[: L.Soff], lin.b.view(-1), out.view(-1), inbox[L.Soff:], lin.b_scale.view(-1), lin.ones,
             lin.dummy, lin.dummy, lin.dummy, flags_ptr, target, me, local.data_ptr() - inbox.data_ptr(), L.T, lin.N,
             fx.Stream(torch.cuda.current_stream()))
    return out
