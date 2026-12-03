"""MAGI-2's two all-to-all round trips on xDiT's SDMA Ulysses exchange (xfuser/core/distributed/sdma).

Both have the exchange's shape: send head block p of every token to rank p, compute on the whole
sequence for those heads, send each rank its rows back.

- Ulysses attention (--ulysses_a2a sdma): Q/K/V [T_local, H, d] over the context-parallel group;
  the computation is MAGI-2's varlen attention with sink tokens.
- Expert-parallel MoE (--ulysses_a2a sdma): the MoE input [S, H_moe, 256] over the expert-parallel
  group; the computation is routing plus the multi-head MoE for this rank's heads. This is exactly
  ep_dispatch / ep_undispatch: rank p's rows land at rows [p*S, (p+1)*S).

The exchanges are round trips, so their buffers are reused safely across calls (see ulysses.py).
"""
from typing import Callable

import torch
import torch.distributed as dist


def _o():
    from xfuser.model_executor.models.magi2.rocm import options

    return options.get()


def ulysses_enabled() -> bool:
    return _o().sdma


def ep_enabled() -> bool:
    return _o().sdma


def _rccl() -> bool:
    return False


def head_round_trip(
    x: torch.Tensor,
    compute: Callable[[torch.Tensor, int, int], torch.Tensor],
    group: dist.ProcessGroup,
    head_groups: int = 1,
    extra: tuple = (),
    concurrent: bool = False,
) -> torch.Tensor:
    """[s, H, d] rows of this rank (and `extra` tensors alike) -> compute on [P*s, h, d] per head
    group -> [s, H, d]. `compute(*tensors, head_offset, heads)` gets each tensor's head-group slice
    of the whole sequence and returns its [P*s, h, d] output."""
    from xfuser.core.distributed.sdma import ulysses

    world = dist.get_world_size(group)
    tensors = [t.unsqueeze(0).transpose(1, 2) for t in (x, *extra)]  # [1, H, s, d] views
    sizes = ulysses.split_heads(x.shape[1] // world, head_groups)
    state = {"g": 0}

    def attend(*views):
        gi = state["g"]
        state["g"] += 1
        offset = sum(sizes[:gi])
        # The inboxes are bshd, [1, P*s, h, d]: the transpose back is contiguous.
        rows = [v.transpose(1, 2)[0] for v in views]
        return compute(*rows, offset, sizes[gi]).unsqueeze(0).transpose(1, 2)

    out = ulysses.attention(tensors, attend, group, head_groups=head_groups, concurrent=concurrent, rccl=_rccl())
    return out[0]


def attention(q, k, v, group, attend_rows, head_groups=None):
    """Ulysses attention: q/k/v [T_local, H, d] -> [T_local, H, d]. `attend_rows(q, k, v, offset, heads)`
    attends over the whole sequence for heads [offset, offset+heads) of this rank's head block."""
    return head_round_trip(q, attend_rows, group, head_groups or 1, extra=(k, v))


def overlap_enabled() -> bool:
    return _o().sdma


def moe_send(x_heads: torch.Tensor, group: dist.ProcessGroup):
    """Start the expert-parallel dispatch of x_heads [S, H_moe, d]: the copies run on the SDMA
    engines while the stream goes on (e.g. with the shared experts). Returns a handle for
    `moe_finish`, which must follow on the same stream before another exchange on `group`."""
    from xfuser.core.distributed.sdma import ulysses

    world = dist.get_world_size(group)
    x = x_heads.unsqueeze(0).transpose(1, 2)  # [1, H, S, d]
    ex = ulysses.Exchange.make(world, 1, x.shape[3], x.dtype, [x.shape[2]], [x.shape[1] // world], [(0, 0)], 1)
    ulysses.begin(group, ex, _rccl())
    ulysses.send(group, 0, ulysses.pack_group([ulysses.pieces_from_heads(x, world, 0, ex.sizes[0][0])]))
    return group


def moe_finish(group: dist.ProcessGroup, compute_rows) -> torch.Tensor:
    """Wait for the dispatch, run `compute_rows` on [P*S, H_moe/P, d] and return [S, H_moe, d]."""
    from xfuser.core.distributed.sdma import ulysses

    out = ulysses.finish(group, lambda v: compute_rows(v.transpose(1, 2)[0]).unsqueeze(0).transpose(1, 2))
    return out[0]


def moe_finish_overlapped(group: dist.ProcessGroup, compute_rows, between):
    """`moe_finish` that runs `between()` after pushing this rank's MoE outputs and before waiting
    for the peers' outputs, so it overlaps the return transfer. Returns ([S, H_moe, d], between())."""
    from xfuser.core.distributed.sdma import transport, ulysses

    state = ulysses._state(group)
    c = state.open
    if c is None or c.rccl or c.exchange.groups != 1:
        out = moe_finish(group, compute_rows)
        return out, between()
    state.open = None
    g = transport.group_for(group)
    ex = c.exchange
    P, r, b, d = g.world, g.rank, ex.batch, ex.head_dim
    inbox, outbox, elt = ulysses._buffers(g, ex)
    stream = torch.cuda.current_stream()
    c.call.wait(0, stream)
    h, s = ex.sizes[0][0], ex.rows[0]
    x = ulysses._inbox(inbox, ex.inbox_offsets[0][0], b, ex.inbox_rows(0), h, d, ex.dtype)  # [b, P*s, h, d]
    out = compute_rows(x[0]).unsqueeze(0)
    if out.dtype != ex.dtype:
        out = out.to(ex.dtype)
    out = out.contiguous()
    route = g.route((ex, "out", 0), lambda: ulysses._out_copies(g, ex, 0, outbox, elt), ulysses.MAX_HEAD_GROUPS)
    c.call.send(route, out, stream)
    ulysses._outbox(outbox, ex, 0, elt)[r].copy_(out.view(b, P, s, h, d)[:, r])
    state.held = [out]
    extra = between()
    result = torch.empty(b, s, P, ex.heads[0], d, dtype=ex.dtype, device=inbox.local.device)
    c.call.wait(ulysses.MAX_HEAD_GROUPS, stream)
    result[:, :, :, 0:h].copy_(ulysses._outbox(outbox, ex, 0, elt).permute(1, 2, 0, 3, 4))
    if c.call.end(stream):  # the stream waited for the engines to read the sources: no need to hold them
        state.held = []
    return result.view(b, s, P * ex.heads[0], d)[0], extra


def moe(x_heads, group, compute_rows):
    """Expert-parallel MoE round trip: x_heads [S, H_moe, d] -> [S, H_moe, d]. `compute_rows(x)` gets
    this rank's heads for every rank's tokens, [P*S, H_moe/P, d], and returns the MoE output alike."""
    return head_round_trip(x_heads, lambda x, offset, heads: compute_rows(x), group, 1)


def early_kv_enabled() -> bool:
    return _o().sdma and _o().early_kv


def attention_kv_first(kv_fn, q_fn, group: dist.ProcessGroup, attend_rows) -> torch.Tensor:
    """Ulysses attention that sends K and V as soon as `kv_fn()` has produced them and computes Q
    (`q_fn()`) while they are in flight. k, v, q are [T, H, d]; returns [T, H, d]. The exchange carries
    (K, V, Q) in that order; all three have T rows and H heads, so the output assembly is unchanged."""
    from xfuser.core.distributed.sdma import ulysses

    world = dist.get_world_size(group)
    k, v = kv_fn()
    T, H, d = k.shape
    h = H // world
    ex = ulysses.Exchange.make(world, 1, d, k.dtype, [T, T, T], [h, h, h], [(0, 0)] * 3, 1)
    ulysses.begin(group, ex, _rccl())

    def pieces(x):
        return ulysses.pieces_from_heads(x.unsqueeze(0).transpose(1, 2), world, 0, h)

    ulysses.send(group, 0, ulysses.pack_group([pieces(k), pieces(v)]), tensors=(0, 1))
    q = q_fn()
    ulysses.send(group, 0, ulysses.pack_group([pieces(q)]), tensors=(2,))

    def attend(kv, vv, qv):
        rows = [t.transpose(1, 2)[0] for t in (qv, kv, vv)]
        return attend_rows(*rows, 0, h).unsqueeze(0).transpose(1, 2)

    return ulysses.finish(group, attend)[0]


def attention_kv_first_peer_major(kv_fn, q_fn, group: dist.ProcessGroup, attend_rows):
    """attention_kv_first without the exchange's layout copies: kv_fn / q_fn produce K, V, Q already in
    the send layout, peer-major [P, T, h, d] (head p*h + i at [p, :, i]), which are sent as they are, and
    the result is the outbox itself, peer-major [P, T, h, d], valid until the next exchange on `group`.
    Returns (out, peers): peers is P for the outbox layout, 1 when RCCL ran it ([T, H, d])."""
    from xfuser.core.distributed.sdma import transport, ulysses

    world = dist.get_world_size(group)
    k, v = kv_fn()
    _, T, h, d = k.shape
    ex = ulysses.Exchange.make(world, 1, d, k.dtype, [T, T, T], [h, h, h], [(0, 0)] * 3, 1)
    ulysses.begin(group, ex, _rccl())
    ulysses.send(group, 0, k.view(-1), tensors=(0,))
    ulysses.send(group, 0, v.view(-1), tensors=(1,))
    q = q_fn()
    ulysses.send(group, 0, q.view(-1), tensors=(2,))

    state = ulysses._state(group)
    c = state.open
    if c.rccl:
        def attend(kv, vv, qv):
            rows = [t.transpose(1, 2)[0] for t in (qv, kv, vv)]
            return attend_rows(*rows, 0, h).unsqueeze(0).transpose(1, 2)

        return ulysses.finish(group, attend)[0], 1
    state.open = None
    g = transport.group_for(group)
    P, r, b = g.world, g.rank, ex.batch
    inbox, outbox, elt = ulysses._buffers(g, ex)
    stream = torch.cuda.current_stream()
    c.call.wait(0, stream)
    offs = ex.inbox_offsets[0]
    kr, vr, qr = (ulysses._inbox(inbox, offs[t], b, ex.inbox_rows(t), h, d, ex.dtype)[0] for t in range(3))
    out = attend_rows(qr, kr, vr, 0, h).unsqueeze(0)
    if out.dtype != ex.dtype:
        out = out.to(ex.dtype)
    out = out.contiguous()
    route = g.route((ex, "out", 0), lambda: ulysses._out_copies(g, ex, 0, outbox, elt), ulysses.MAX_HEAD_GROUPS)
    c.call.send(route, out, stream)
    ulysses._outbox(outbox, ex, 0, elt)[r].copy_(out.view(b, P, T, h, d)[:, r])
    state.held = [out]
    c.call.wait(ulysses.MAX_HEAD_GROUPS, stream)
    if c.call.end(stream):  # the stream waited for the engines to read the sources: no need to hold them
        state.held = []
    return ulysses._outbox(outbox, ex, 0, elt)[:, 0], P


def attention_kv_first_packed_return(kv_fn, q_fn, group: dist.ProcessGroup, attend_pack, block_bytes: int):
    """attention_kv_first_peer_major whose return trip carries what `attend_pack(q, k, v)` packs: a uint8
    send buffer of P blocks of `block_bytes`, block p for rank p (e.g. the FP8 output and its scales).
    Each block goes to its rank's outbox as one copy; returns this rank's outbox, uint8 [P, block_bytes]
    (block p from rank p), valid until the next exchange on `group`. Not over RCCL."""
    from xfuser.core.distributed.sdma import transport, ulysses

    world = dist.get_world_size(group)
    k, v = kv_fn()
    _, T, h, d = k.shape
    ex = ulysses.Exchange.make(world, 1, d, k.dtype, [T, T, T], [h, h, h], [(0, 0)] * 3, 1)
    if _rccl():
        raise RuntimeError("the packed attention return needs the SDMA transport")
    ulysses.begin(group, ex)
    state = ulysses._state(group)
    c = state.open
    if c.rccl:
        state.open = None
        raise RuntimeError("the packed attention return needs the SDMA transport (graph capture?)")
    ulysses.send(group, 0, k.view(-1), tensors=(0,))
    ulysses.send(group, 0, v.view(-1), tensors=(1,))
    q = q_fn()
    ulysses.send(group, 0, q.view(-1), tensors=(2,))
    state.open = None
    g = transport.group_for(group)
    P, r = g.world, g.rank
    inbox, outbox, elt = ulysses._buffers(g, ex)
    assert P * block_bytes <= outbox.nbytes, (P, block_bytes, outbox.nbytes)
    stream = torch.cuda.current_stream()
    c.call.wait(0, stream)
    offs = ex.inbox_offsets[0]
    kr, vr, qr = (ulysses._inbox(inbox, offs[t], 1, ex.inbox_rows(t), h, d, ex.dtype)[0] for t in range(3))
    packed = attend_pack(qr, kr, vr)
    B = block_bytes

    def copies():
        return [[(p * B, outbox, r * B, B)] for p in g.peers]

    route = g.route((ex, "out_packed", B), copies, ulysses.MAX_HEAD_GROUPS)
    c.call.send(route, packed, stream)
    box = outbox.local[: P * B].view(P, B)
    box[r].copy_(packed.view(P, B)[r])
    state.held = [packed]
    c.call.wait(ulysses.MAX_HEAD_GROUPS, stream)
    if c.call.end(stream):  # the stream waited for the engines to read the sources: no need to hold them
        state.held = []
    return box




def moe_send_peer_major(buf: torch.Tensor, group: dist.ProcessGroup, head_dim: int) -> None:
    """Start the EP dispatch of a send buffer already in the exchange layout, [P, S, h*d] (rank p's
    heads in buf[p]): it is sent as it is, no packing copy."""
    from xfuser.core.distributed.sdma import ulysses

    world = dist.get_world_size(group)
    P, S, hd = buf.shape
    d = head_dim
    ex = ulysses.Exchange.make(world, 1, d, buf.dtype, [S], [hd // d], [(0, 0)], 1)
    ulysses.begin(group, ex, _rccl())
    ulysses.send(group, 0, buf.view(-1))


def moe_finish_peer_major(group: dist.ProcessGroup, compute_rows, between):
    """moe_finish_overlapped returning the outbox itself, peer-major [P, S, h*d] (rank p's heads in
    out[p]), valid until the next exchange on `group`; (out, between()). RCCL: out is [S, P*h*d]."""
    from xfuser.core.distributed.sdma import transport, ulysses

    state = ulysses._state(group)
    c = state.open
    if c is None or c.rccl or c.exchange.groups != 1:
        out, extra = moe_finish_overlapped(group, compute_rows, between)
        return out.reshape(out.shape[0], -1), extra
    state.open = None
    g = transport.group_for(group)
    ex = c.exchange
    P, r, b, d = g.world, g.rank, ex.batch, ex.head_dim
    inbox, outbox, elt = ulysses._buffers(g, ex)
    stream = torch.cuda.current_stream()
    c.call.wait(0, stream)
    h, s = ex.sizes[0][0], ex.rows[0]
    x = ulysses._inbox(inbox, ex.inbox_offsets[0][0], b, ex.inbox_rows(0), h, d, ex.dtype)
    out = compute_rows(x[0]).unsqueeze(0)
    if out.dtype != ex.dtype:
        out = out.to(ex.dtype)
    out = out.contiguous()
    route = g.route((ex, "out", 0), lambda: ulysses._out_copies(g, ex, 0, outbox, elt), ulysses.MAX_HEAD_GROUPS)
    c.call.send(route, out, stream)
    ulysses._outbox(outbox, ex, 0, elt)[r].copy_(out.view(b, P, s, h, d)[:, r])
    state.held = [out]
    extra = between()
    c.call.wait(ulysses.MAX_HEAD_GROUPS, stream)
    if c.call.end(stream):  # the stream waited for the engines to read the sources: no need to hold them
        state.held = []
    return ulysses._outbox(outbox, ex, 0, elt)[:, 0].reshape(P, s, h * d), extra
