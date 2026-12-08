# (C) Copyright IBM 2025, 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Refill decode loop for the Triton relay-BP decoder (``refill=True``).

Each slot keeps its own leg and iteration-in-leg counter. A slot whose leg ended (it
converged in the leg or ran the leg's iteration count) stays frozen until the next boundary
step, which runs the leg-end work for the ended slots, writes the outputs of finished shots,
loads queued shots into freed slots and starts next legs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Tuple

import numpy as np
import torch

from .kernels_refill import (
    refill_leg_tick_kernel,
    refill_move_columns_kernel,
    refill_start_kernel,
    refill_write_outputs_kernel,
)
from .utils import (
    bitpack_errors,
    sample_gamma_per_variable,
    sample_gamma_scalar,
    sample_gamma_uniform,
)

if TYPE_CHECKING:
    from .decoder import RelayBPDecoder
    from .graph import CSRGraph

_TICK_BLOCK = 256
_COL_BLOCK = 1024


@dataclass
class SlotState:
    """Per-slot leg state of a refill decode.

    Attributes:
        shot: [S] int32 shot index held by each slot, -1 when the slot is empty.
        leg: [S] int32 current leg of each slot (0 = pre-iterations, k = relay leg k).
        t_in_leg: [S] int32 iterations the slot has run in its current leg.
        next_shot: index of the next shot to load.
    """

    shot: torch.Tensor
    leg: torch.Tensor
    t_in_leg: torch.Tensor
    next_shot: int


@dataclass
class _Ctx:
    """Fixed per-decode arguments shared by the loop helpers.

    Attributes:
        dec: The decoder.
        tensors: Per-slot device tensors.
        graph: Graph of the decoder's GPU.
        log_prior_ratios: [1, V] log prior ratios.
        gpu_idx: Index of the GPU in ``dec.device_ids``.
        B: Number of slots.
        device: Device of the slot tensors.
        gamma_table: [num_sets + 1, V] per-leg gamma rows.
        syndromes: [N, C] uint8 syndromes of the decode.
        out: Result dictionary being filled.
        idle: [1] int32 running count of frozen occupied slots.
        stats: Boundary-step counters.
    """

    dec: "RelayBPDecoder"
    tensors: Dict[str, torch.Tensor]
    graph: "CSRGraph"
    log_prior_ratios: torch.Tensor
    gpu_idx: int
    B: int
    device: torch.device
    gamma_table: torch.Tensor
    syndromes: torch.Tensor
    out: Dict[str, Any]
    idle: torch.Tensor
    stats: Dict[str, float]


def _gamma_table(
    dec: "RelayBPDecoder",
    gpu_idx: int,
    device_str: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build the per-leg gamma rows.

    Args:
        dec: The decoder.
        gpu_idx: Index of the GPU in ``dec.device_ids``.
        device_str: Device of the table.
        dtype: dtype of the decoder's gamma tensor.

    Returns:
        [num_sets + 1, V] tensor: row 0 is gamma0, row k is the broadcast row the decoder
        without refill uses for relay leg k (explicit_gammas row k % K, or the draw seeded
        with seed + k - 1).
    """
    V = dec.V
    table = torch.empty(dec.num_sets + 1, V, dtype=dtype, device=device_str)
    table[0].copy_(sample_gamma_scalar(1, V, dec.gamma0, device_str)[0])
    explicit = dec.explicit_gammas_per_gpu[gpu_idx] if dec.explicit_gammas_per_gpu else None
    for k in range(1, dec.num_sets + 1):
        leg = k - 1
        if explicit is not None:
            row = explicit[(leg + 1) % int(explicit.shape[0])]
        elif dec.gamma_dist_interval_by_error_per_gpu is not None:
            intervals = dec.gamma_dist_interval_by_error_per_gpu[gpu_idx]
            row = sample_gamma_per_variable(1, V, intervals, device_str, dec.seed + leg)[0]
        else:
            g_min, g_max = dec.gamma_dist_interval
            row = sample_gamma_uniform(1, V, g_min, g_max, device_str, dec.seed + leg)[0]
        table[k].copy_(row)
    return table


def _init_state(ctx: _Ctx) -> Tuple[torch.Tensor, int]:
    """Load shots 0 .. S - 1 into slots 0 .. S - 1 as the decoder without refill starts a decode.

    Args:
        ctx: Decode context.

    Returns:
        The active list and its length.
    """
    dec, tensors, B = ctx.dec, ctx.tensors, ctx.B
    lpr = ctx.log_prior_ratios
    device = ctx.device
    if "first_iter" not in tensors:
        tensors["first_iter"] = torch.full((B,), -1, dtype=torch.int32, device=device)
    if "iter_counter" not in tensors:
        tensors["iter_counter"] = torch.zeros(B, dtype=torch.int32, device=device)
    if "active" not in tensors:
        tensors["active"] = torch.ones(B, dtype=torch.uint8, device=device)
    tensors["all_done_flag"].fill_(0)
    tensors["in_leg"].fill_(0)
    tensors["old_active_count"].fill_(-1)
    lanes = torch.arange(B, dtype=torch.int64, device=device)
    dec._reset_lanes(tensors, lanes, ctx.syndromes[:B], lpr, ctx.gamma_table[0])
    dec._launch_init_messages_with_priors_EB(
        tensors["muT"],
        tensors["nuT"],
        B,
        graph=ctx.graph,
        log_prior_ratios=lpr,
        gpu_idx=ctx.gpu_idx,
        tensors=tensors,
    )
    if B == 1:
        active_idx = torch.tensor([0], dtype=torch.int32, device=device)
        B_active = 1
        tensors["old_active_count"].fill_(1)
    else:
        active_idx, B_active = dec._compact_active_indices_on_device(tensors, B, ctx.gpu_idx)
        tensors["old_active_count"].fill_(B_active)
    dec._resolve_configs(B, tensors, ctx.graph, ctx.gpu_idx)
    tensors["in_leg"].fill_(1)
    return active_idx, B_active


def _lane_outputs(
    dec: "RelayBPDecoder",
    tensors: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Build the per-shot result entries from per-lane tensors, as the decoder without refill.

    Args:
        dec: The decoder.
        tensors: Per-lane tensors (rows are lanes).

    Returns:
        The per-shot keys of the result dictionary of ``RelayBPDecoder.decode``.
    """
    has_solution = torch.isfinite(tensors["best_weights"])
    fallback_errors = torch.where(
        has_solution.view(-1, 1),
        tensors["best_errors"],
        dec._unconverged_hard_dec(tensors),
    )
    errors = bitpack_errors(fallback_errors) if dec.bitpack_output else fallback_errors
    iters = torch.where(tensors["first_iter"] >= 0, tensors["first_iter"], tensors["iter_counter"])
    return {
        "errors": errors,
        "weights": tensors["best_weights"],
        "valid_mask": tensors["found_count"] >= dec.stop_nconv,
        "iterations": iters,
        "found_count": tensors["found_count"].to(torch.int32),
    }


_OUT_SOURCES = (
    "best_weights",
    "best_errors",
    "first_iter",
    "iter_counter",
    "found_count",
)


def _write_outputs(ctx: _Ctx, leg: torch.Tensor, rows: torch.Tensor, shots: torch.Tensor) -> None:
    """Write the outputs of the shots held by slots ``rows`` at rows ``shots`` of ``ctx.out``.

    With unconverged_correction "first_leg", a slot in leg 0 uses its live hard decision as
    the first-leg hard decision.

    Args:
        ctx: Decode context.
        leg: [S] int32 current leg per slot.
        rows: [n] int64 slot indices.
        shots: [n] int64 shot indices of the slots.
    """
    dec, tensors, out = ctx.dec, ctx.tensors, ctx.out
    first_leg = dec.unconverged_correction == "first_leg"
    hard = "first_leg_hard_dec" if first_leg else "hard_dec"
    N = int(ctx.syndromes.shape[0])
    if dec.bitpack_output:
        sub = {k: tensors[k].index_select(0, rows) for k in (*_OUT_SOURCES, hard) if k in tensors}
        if first_leg:
            sub[hard] = torch.where(
                (leg.index_select(0, rows) == 0).view(-1, 1),
                tensors["hard_dec"].index_select(0, rows),
                sub[hard],
            )
        vals = _lane_outputs(dec, sub)
    else:
        if not out:
            V = int(tensors["best_errors"].shape[1])
            err_dtype = torch.result_type(tensors["best_errors"], tensors[hard])
            out["errors"] = torch.empty((N, V), dtype=err_dtype, device=ctx.device)
            out["weights"] = torch.empty(N, dtype=tensors["best_weights"].dtype, device=ctx.device)
            out["valid_mask"] = torch.empty(N, dtype=torch.bool, device=ctx.device)
            out["iterations"] = torch.empty(N, dtype=torch.int32, device=ctx.device)
            out["found_count"] = torch.empty(N, dtype=torch.int32, device=ctx.device)
        V = int(out["errors"].shape[1])
        refill_write_outputs_kernel[(int(rows.numel()), (V + _COL_BLOCK - 1) // _COL_BLOCK)](
            rows,
            shots,
            tensors["best_errors"],
            tensors[hard],
            tensors["hard_dec"],
            leg,
            tensors["best_weights"],
            tensors["first_iter"],
            tensors["iter_counter"],
            tensors["found_count"],
            out["errors"],
            out["weights"],
            out["valid_mask"].view(torch.uint8),
            out["iterations"],
            out["found_count"],
            V,
            int(dec.stop_nconv),
            FIRST_LEG=first_leg,
            BLOCK=_COL_BLOCK,
        )
        return
    for key, val in vals.items():
        buf = out.get(key)
        if buf is None:
            buf = torch.empty((N, *val.shape[1:]), dtype=val.dtype, device=val.device)
            out[key] = buf
        buf.index_copy_(0, shots, val)


def _to_device(parts: Tuple[np.ndarray, ...], device: torch.device) -> Tuple[torch.Tensor, ...]:
    """Copy 1-D integer host arrays to the device as int64 with one copy.

    Args:
        parts: Host arrays.
        device: Target device.

    Returns:
        Device views of the parts, in order.
    """
    sizes = [int(p.size) for p in parts]
    flat_h = np.concatenate(parts).astype(np.int64, copy=False)
    flat = torch.from_numpy(flat_h).to(device, non_blocking=True)
    return tuple(torch.split(flat, sizes))


def _move_state_columns(
    t: torch.Tensor,
    rows: int,
    s_old: int,
    s_new: int,
    src: torch.Tensor,
    dst,
    count: int,
) -> None:
    """Move columns ``src`` of a ``[rows, s_old]`` flat layout to ``dst`` of ``[rows, s_new]``.

    Used to carry the state the SUM_NU layout keeps in place of muT: the per-variable mixed
    belief and nu sum, and in code mode the per-edge code with its check data.

    Args:
        t: Row-major buffer of at least ``rows * s_old`` elements.
        rows: Row count.
        s_old: Source row stride.
        s_new: Destination row stride.
        src: [n] int64 source positions.
        dst: [n] int64 destination positions, or None for positions 0 .. count - 1.
        count: Number of positions written when ``dst`` is None.
    """
    flat = t.view(-1)
    moved = flat[: rows * s_old].view(rows, s_old).index_select(1, src)
    dest = flat[: rows * s_new].view(rows, s_new)
    if dst is None:
        dest[:, :count].copy_(moved)
    else:
        dest.index_copy_(1, dst, moved)


def _move_columns(ctx: _Ctx, src: torch.Tensor, dst: torch.Tensor, stride: int) -> None:
    """Copy the slot-layout muT columns at positions ``src`` to positions ``dst``.

    Args:
        ctx: Decode context.
        src: [n] int64 device source positions, disjoint from ``dst``.
        dst: [n] int64 device destination positions.
        stride: Row stride of the message layout.
    """
    n = int(src.numel())
    if ctx.dec._sum_nu:
        # The carried message state is per variable (and, in code mode, the per-edge code).
        for t, rows in ctx.dec._sum_nu_state(ctx.tensors):
            _move_state_columns(t, rows, stride, stride, src, dst, n)
        return
    n, E = int(src.numel()), int(ctx.dec.E)
    block = 256 if n > 64 else 64
    rows = 256 // block
    refill_move_columns_kernel[((E + rows - 1) // rows, (n + block - 1) // block)](
        ctx.tensors["muT"],
        src,
        dst,
        n,
        E,
        stride,
        ROWS=rows,
        BLOCK=block,
        num_warps=4,
    )


def _start_legs(
    ctx: _Ctx,
    state: SlotState,
    rows: torch.Tensor,
    gidx: torch.Tensor,
    sid: torch.Tensor,
) -> None:
    """Start a leg in slots ``rows``; slots with ``sid >= 0`` load shot ``sid`` first.

    Every slot gets the gamma row ``gidx`` of the gamma table, leg = gidx, t_in_leg = 0,
    valid_solutions = 0 and active = 1. A next-leg start (sid = -1) gets sought_solutions =
    found_count + 1; with unconverged_correction "first_leg", a next-leg start into leg 1 copies
    the hard decision to first_leg_hard_dec. A load gets the state
    ``RelayBPDecoder._reset_lanes`` sets, and shot = sid.

    Args:
        ctx: Decode context.
        state: Slot state, updated in place.
        rows: [n] int64 device slots.
        gidx: [n] int64 device gamma-table rows.
        sid: [n] int64 device shots, -1 for a next-leg start.
    """
    t = ctx.tensors
    V, C = int(t["gamma"].shape[1]), int(t["syndrome"].shape[1])
    refill_start_kernel[(int(rows.numel()), (max(V, C) + _COL_BLOCK - 1) // _COL_BLOCK)](
        rows,
        gidx,
        sid,
        ctx.gamma_table,
        t["gamma"],
        t["lambda_"],
        t["posterior_ratios"],
        ctx.log_prior_ratios.reshape(-1),
        t["hard_dec"],
        t["best_errors"],
        t["first_leg_hard_dec"],
        t["syndrome"],
        t["check_ok"],
        ctx.syndromes,
        t["active"],
        t["first_iter"],
        t["iter_counter"],
        t["best_weights"],
        t["found_count"],
        t["valid_solutions"],
        t["sought_solutions"],
        state.leg,
        state.t_in_leg,
        state.shot,
        V,
        C,
        FIRST_LEG=ctx.dec.unconverged_correction == "first_leg",
        BLOCK=_COL_BLOCK,
    )


def _boundary_step(
    ctx: _Ctx,
    state: SlotState,
    active_idx: torch.Tensor,
    list_h: np.ndarray,
    B_active: int,
) -> Tuple[torch.Tensor, np.ndarray, int, int]:
    """Run the leg-end work for slots whose leg ended, start next legs and load queued shots.

    Ended slots with stop_nconv solutions or after the last leg are finished: their
    outputs are written at their shot's row and the slot is emptied; with unconverged_correction
    "first_leg", a slot finished in leg 0 uses its hard decision as the first-leg hard
    decision. Finished slots then take the next queued shots in ascending slot order
    (state of a new decode, leg 0); slots left without a shot stay empty. The other ended
    slots start their next leg: gamma row of the leg, sought_solutions = found_count + 1,
    valid_solutions = 0, messages reset, active = 1; a slot that ended leg 0 keeps its hard
    decision as the first-leg hard decision. The new active list holds the slots
    still in their leg followed by the starting slots in ascending order. The slots still in
    their leg keep their old order, except with slot layout and an unchanged message stride:
    then those at positions below their count stay and the others fill the freed positions
    there, both in ascending position order. Messages move with the slots. One
    device-to-host copy and at most one host-to-device copy per step.

    Args:
        ctx: Decode context.
        state: Slot state, updated in place.
        active_idx: [B_active] int32 device active list.
        list_h: [B_active] int64 host copy of the active list.
        B_active: Length of the active list.

    Returns:
        The new active list (device), its host copy, its length, and the number of
        iterations until the next boundary step (0 when the list is empty).
    """
    dec, tensors, B, device = ctx.dec, ctx.tensors, ctx.B, ctx.device
    stop = int(dec.stop_nconv)
    R = int(dec.refill_interval)
    pre_len, leg_len = int(dec.pre_iter), int(dec.set_max_iter)
    N = int(ctx.syndromes.shape[0])

    snap = torch.stack(
        [
            tensors["active"].to(torch.int32),
            state.t_in_leg,
            tensors["found_count"].to(torch.int32),
            state.leg,
            state.shot,
            ctx.idle.expand(B),
        ]
    ).cpu()  # one host sync per boundary step
    act_h, t_h, fc_h, leg_h, shot_h, idle_h = snap.numpy()
    ctx.idle.zero_()
    len_h = np.where(leg_h == 0, pre_len, leg_len)
    ended_h = (shot_h >= 0) & (act_h == 0)
    n_ended = int(np.count_nonzero(ended_h))
    finished_h = ended_h & ((fc_h >= stop) | (leg_h == dec.num_sets))
    fin_slots_h = np.flatnonzero(finished_h)
    n_fin = int(fin_slots_h.size)
    # Each slot that ended since the last step was counted once in the iteration it ended.
    ctx.stats["boundary_steps"] += 1
    ctx.stats["idle_slot_iterations"] += int(idle_h[0]) - n_ended
    ctx.stats["free_sum"] += n_fin

    if n_ended == 0:
        rem = int((len_h - t_h)[list_h].max()) if B_active > 0 else 0
        return active_idx, list_h, B_active, min(R, rem)

    n_load = min(n_fin, N - state.next_shot)
    load_slots_h = fin_slots_h[:n_load]
    load_h = np.zeros_like(ended_h)
    load_h[load_slots_h] = True
    relay_h = ended_h & ~finished_h
    relay_slots_h = np.flatnonzero(relay_h)
    n_relay = int(relay_slots_h.size)
    start_h = relay_h | load_h
    start_slots_h = np.flatnonzero(start_h)
    n_start = int(start_slots_h.size)
    ended_l = ended_h[list_h]
    keep_pos_h = np.flatnonzero(~ended_l)
    n_keep = int(keep_pos_h.size)
    n_new = n_keep + n_start
    s_new = dec._msg_stride(B, n_new)
    # New list: kept slots at positions 0 .. n_keep - 1, starting slots after them in ascending
    # order. With slot layout and an unchanged stride, kept slots at positions < n_keep stay and
    # the kept slots beyond fill the positions < n_keep of ended slots (both ascending);
    # otherwise the kept slots keep their order.
    empty = np.empty(0, dtype=np.int64)
    move_src_h = move_dst_h = empty
    compact = False
    if dec._msg_slot and n_keep > 0 and dec._msg_stride(B, B_active) == s_new:
        kept_h = list_h[:n_keep].copy()
        move_dst_h = np.flatnonzero(ended_l[:n_keep])
        move_src_h = n_keep + np.flatnonzero(~ended_l[n_keep:])
        kept_h[move_dst_h] = list_h[move_src_h]
    else:
        kept_h = list_h[keep_pos_h]
        compact = dec._msg_slot and n_keep > 0
    new_list_h = np.concatenate([kept_h, start_slots_h])
    (
        fin_rows,
        fin_shots,
        start_rows,
        start_gidx,
        start_sid,
        new_list,
        keep_pos,
        move_src,
        move_dst,
    ) = _to_device(
        (
            fin_slots_h,
            shot_h[fin_slots_h],
            np.concatenate([relay_slots_h, load_slots_h]),
            np.concatenate([leg_h[relay_slots_h] + 1, np.zeros(n_load, dtype=np.int64)]),
            np.concatenate(
                [
                    np.full(n_relay, -1, dtype=np.int64),
                    np.arange(state.next_shot, state.next_shot + n_load, dtype=np.int64),
                ]
            ),
            new_list_h,
            keep_pos_h if compact else empty,
            move_src_h,
            move_dst_h,
        ),
        device,
    )

    # The leg-end freeze (count_iteration=False) of the decoder without refill changes no
    # ended slot: ended slots are inactive and the freeze kernel skips inactive lanes.

    # Finished slots: outputs written at the shot's row; the slot is emptied.
    if n_fin > 0:
        _write_outputs(ctx, state.leg, fin_rows, fin_shots)
        state.shot.index_fill_(0, fin_rows, -1)

    # Ended slots that are not finished start their next leg; finished slots with a queued
    # shot load the shot (leg 0).
    if n_start > 0:
        _start_legs(ctx, state, start_rows, start_gidx, start_sid)
        state.next_shot += n_load

    new_idx = new_list.to(torch.int32)
    if n_new == 0:
        return new_idx, new_list_h, 0, 0
    # Messages: kept slots move as listed above, starting slots get start messages.
    if compact:
        dec._move_slot_messages(tensors, B, keep_pos, B_active, n_new)
    elif move_src.numel() > 0:
        _move_columns(ctx, move_src, move_dst, s_new)
    if n_start > 0:
        dec._launch_init_messages_with_priors_EB(
            tensors["muT"],
            tensors["nuT"],
            B,
            active_idx=new_idx[n_keep:],
            B_active=n_start,
            graph=ctx.graph,
            log_prior_ratios=ctx.log_prior_ratios,
            gpu_idx=ctx.gpu_idx,
            pos_offset=n_keep,
            list_len=n_new,
            tensors=tensors,
        )
    rem_h = np.where(start_h, np.where(load_h, pre_len, leg_len), len_h - t_h)
    return new_idx, new_list_h, n_new, min(R, int(rem_h[new_list_h].max()))


def decode_refill(
    dec: "RelayBPDecoder",
    syndromes: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Decode N syndromes with S = min(dec.refill_slots, N) slots.

    Slots 0 .. S - 1 start with shots 0 .. S - 1. BP iterations run over the active slots.
    A slot whose leg ends is frozen; every ``dec.refill_interval`` iterations, or earlier
    when every listed slot has reached its leg length, a boundary step runs the leg-end
    work for ended slots, writes the outputs of finished shots, loads queued shots into
    the freed slots and starts next legs. Stops when the queue is empty and no slot holds
    a shot. Per-shot outputs equal those of ``dec.decode`` without refill.

    ``dec.last_refill_stats`` is set to a dict of floats: ``boundary_steps`` (boundary steps
    run), ``mean_free_slots`` (mean over all boundary steps of the number of slots freed,
    that is slots whose shot finished, at the step) and ``idle_slot_iterations`` (sum over
    iterations of the occupied slots that did not iterate because their leg had ended and no boundary step had yet handled them).

    Args:
        dec: Decoder constructed with ``refill=True``.
        syndromes: [N, C] syndrome bits of any integer, bool or float dtype; converted to
            uint8 on the decoder's device. N >= 1; ``RelayBPDecoder.decode`` handles N = 0.

    Returns:
        The result dictionary of ``RelayBPDecoder.decode`` for the N shots.
    """
    dec.last_refill_stats = {}
    gpu_id = dec.device_ids[0]
    gpu_idx = 0
    device_str = f"{dec.device_type}:{gpu_id}"
    with torch.cuda.device(gpu_id):
        syndromes = syndromes.to(device_str, torch.uint8).contiguous()
        N = int(syndromes.shape[0])
        B = min(int(dec.refill_slots), N)
        tensors = dec._allocate_device_tensors(B, gpu_id)
        device = tensors["gamma"].device
        ctx = _Ctx(
            dec=dec,
            tensors=tensors,
            graph=dec.graphs[gpu_idx],
            log_prior_ratios=dec.log_prior_ratios_per_gpu[gpu_idx],
            gpu_idx=gpu_idx,
            B=B,
            device=device,
            gamma_table=_gamma_table(dec, gpu_idx, device_str, tensors["gamma"].dtype),
            syndromes=syndromes,
            out={},
            idle=torch.zeros(1, dtype=torch.int32, device=device),
            stats={"boundary_steps": 0, "idle_slot_iterations": 0, "free_sum": 0},
        )
        active_idx, B_active = _init_state(ctx)
        state = SlotState(
            shot=torch.arange(B, dtype=torch.int32, device=device),
            leg=torch.zeros(B, dtype=torch.int32, device=device),
            t_in_leg=torch.zeros(B, dtype=torch.int32, device=device),
            next_shot=B,
        )
        list_h = active_idx.cpu().numpy().astype(np.int64)
        grid = ((B + _TICK_BLOCK - 1) // _TICK_BLOCK,)
        n_iter = min(int(dec.refill_interval), int(dec.pre_iter))
        while B_active > 0:
            for _ in range(n_iter):
                dec._run_bp_iteration(
                    0,
                    tensors,
                    B,
                    active_idx,
                    B_active,
                    ctx.graph,
                    ctx.log_prior_ratios,
                    gpu_idx,
                    True,
                    force_hard=False,
                    skip_all_done_sync=True,
                    c2v_pre_launched=False,
                    prelaunch_next_c2v=False,
                )
                refill_leg_tick_kernel[grid](
                    tensors["active"],
                    state.t_in_leg,
                    state.leg,
                    state.shot,
                    ctx.idle,
                    int(dec.pre_iter),
                    int(dec.set_max_iter),
                    B,
                    BLOCK=_TICK_BLOCK,
                )
            active_idx, list_h, B_active, n_iter = _boundary_step(
                ctx, state, active_idx, list_h, B_active
            )
        out = ctx.out
        steps = ctx.stats["boundary_steps"]
        dec.last_refill_stats = {
            "boundary_steps": float(steps),
            "mean_free_slots": ctx.stats["free_sum"] / steps if steps else 0.0,
            "idle_slot_iterations": float(ctx.stats["idle_slot_iterations"]),
        }
        return out
