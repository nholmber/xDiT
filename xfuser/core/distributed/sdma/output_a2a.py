"""Ulysses output all-to-all on the SDMA engines (XDIT_SDMA_OUTPUT_A2A=1).

The attention output goes back to the ranks that own its rows with ``all_to_all_single`` semantics: rank r's block
p of the flattened input lands as block r of rank p's output. Each rank pushes its blocks into the peers' inboxes
with the transport's copies (one engine per peer, no compute units), raises one signal behind them, and waits for
every peer's signal on the compute stream (the wait runs in order with compute, so no kernel sits resident beside a
persistent one such as the pre-attention monokernel). Then the inbox is copied into the output.

Inbox regions alternate by call parity. A rank pushes call n + 1 only after its wait for call n, which every peer
passed after pushing call n, issued after it copied call n - 1 out of the region call n + 1 reuses. For the same
reason the staging region of a call's input is free again by the call after next: by then every peer has received
it.
"""

import torch
import torch.distributed as dist

from xfuser.core.distributed.sdma import transport

_calls = {}
_held = {}


def sdma_all_to_all_single(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    g = transport.group_for(group)
    W, r = g.world, g.rank
    flat = x.contiguous().view(-1).view(torch.uint8)
    nbytes = flat.numel()
    if nbytes % W:
        raise ValueError(f"all-to-all of {nbytes} bytes over {W} ranks")
    blk = nbytes // W
    key = tuple(dist.get_process_group_ranks(group))
    n = _calls.get(key, 0)
    _calls[key] = n + 1
    par = n % 2
    inbox = g.buffer(f"output_a2a_inbox_{nbytes}", 2 * nbytes)  # [parity][source rank][block]
    route = g.route(
        ("output_a2a", nbytes, par),
        lambda: [[(p * blk, inbox, par * nbytes + r * blk, blk)] for p in g.peers],
        par,
    )
    # Send from a copy the transport holds: under torch.compile the input is a graph buffer that Inductor reuses in
    # place as soon as this op returns, while this rank's copies to the peers may still be reading it.
    stage = g.buffer(f"output_a2a_stage_{nbytes}", 2 * nbytes).local[par * nbytes : (par + 1) * nbytes]
    stage.copy_(flat)
    stream = torch.cuda.current_stream()
    call = g.begin()
    call.send(route, stage, stream)
    out = torch.empty_like(flat)
    call.wait(par, stream)
    call.end()
    region = inbox.local[par * nbytes : (par + 1) * nbytes]
    out.copy_(region)
    out[r * blk : (r + 1) * blk].copy_(flat[r * blk : (r + 1) * blk])  # this rank's own block, never sent
    return out.view(x.dtype).view(x.shape)


@torch.library.custom_op(
    "xfuser::sdma_output_all_to_all",
    mutates_args=(),
    tags=(torch.Tag.cudagraph_unsafe,) if hasattr(torch.Tag, "cudagraph_unsafe") else (),
)
def sdma_output_all_to_all(x: torch.Tensor) -> torch.Tensor:
    from yunchang.globals import PROCESS_GROUP

    return sdma_all_to_all_single(x, PROCESS_GROUP.ULYSSES_PG)


@sdma_output_all_to_all.register_fake
def _(x):
    return torch.empty_like(x)


def attention_and_output_exchange(attend, heads_local: int, rows: int, head_dim: int, groups: int, group) -> torch.Tensor:
    """XDIT_SDMA_OUTPUT_A2A=2: the attention in head groups, each group's output pushed to its owners on the SDMA
    engines while the next group attends; returns what the output all-to-all would ([1, rows, W * heads_local, d]:
    head src * heads_local + h of row t is source rank src's head h for this rank's row t).

    ``attend(h0, h1)`` returns the attention output of local heads [h0, h1) as a contiguous [1, W * rows, h1 - h0, d]
    BF16 tensor. Inbox [parity][group][source rank][rows][group heads][d], signals par * groups + g; the parity
    argument is the one in the module docstring (a call's pushes follow its predecessor's waits).
    """
    g = transport.group_for(group)
    W, r = g.world, g.rank
    bounds = []
    per = -(-heads_local // groups)
    for h0 in range(0, heads_local, per):
        bounds.append((h0, min(h0 + per, heads_local)))
    G = len(bounds)
    elt = 2  # bf16
    blk = [rows * (h1 - h0) * head_dim * elt for h0, h1 in bounds]  # bytes per (group, peer)
    region = W * sum(blk)  # one parity
    key = ("attn_out",) + tuple(dist.get_process_group_ranks(group))
    n = _calls.get(key, 0)
    _calls[key] = n + 1
    par = n % 2
    inbox = g.buffer(f"attn_out_inbox_{region}", 2 * region)
    goff = [W * sum(blk[:i]) for i in range(G)]
    out = torch.empty((1, rows, W, heads_local, head_dim), dtype=torch.bfloat16, device=inbox.local.device)
    stream = torch.cuda.current_stream()
    call = g.begin()
    held = []
    for gi, (h0, h1) in enumerate(bounds):
        o = attend(h0, h1)  # [1, W * rows, hg, d]
        held.append(o)
        b = blk[gi]
        route = g.route(
            ("attn_out", region, par, gi, h0, h1),  # the group's head range sets its copies
            lambda gi=gi, b=b: [[(p * b, inbox, par * region + goff[gi] + r * b, b)] for p in g.peers],
            par * G + gi,
        )
        call.send(route, o, stream)
        out[:, :, r, h0:h1].copy_(o.view(1, W, rows, h1 - h0, head_dim)[:, r])  # this rank's own rows
    for gi, (h0, h1) in enumerate(bounds):
        call.wait(par * G + gi, stream)
        got = inbox.local[par * region + goff[gi] : par * region + goff[gi] + W * blk[gi]]
        got = got.view(torch.bfloat16).view(W, rows, h1 - h0, head_dim)
        mask = [p for p in range(W) if p != r]
        out[0, :, mask, h0:h1] = got[mask].permute(1, 0, 2, 3)
    call.end()
    _held[key] = (_held.get(key, []) + [held])[-2:]
    return out.view(1, rows, W * heads_local, head_dim)
