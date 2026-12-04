# (C) Copyright IBM 2025, 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Triton kernels for the refill decode loop (per-slot leg state)."""

import triton
import triton.language as tl


@triton.jit
def refill_leg_tick_kernel(
    active,  # [S] uint8 (in/out)
    t_in_leg,  # [S] int32 (in/out)
    leg,  # [S] int32
    shot,  # [S] int32
    idle,  # [1] int32 (in/out)
    pre_len,  # int32: iterations of leg 0
    leg_len,  # int32: iterations of legs >= 1
    S,  # int32: number of slots
    BLOCK: tl.constexpr,
):
    """Advance the iteration-in-leg counter of active slots and freeze slots whose leg ended.

    For each slot with active != 0: t_in_leg += 1; when t_in_leg reaches pre_len (leg 0)
    or leg_len (leg >= 1), active is set to 0. Slots with active == 0 are not changed.
    ``idle`` is increased by the number of slots with a shot (shot >= 0) and active == 0 after
    the update.

    Args:
        active: [S] active flag per slot.
        t_in_leg: [S] iterations run by the slot in its current leg.
        leg: [S] current leg per slot (0 = pre-iterations).
        shot: [S] shot index held by each slot, -1 when empty.
        idle: [1] running count of frozen occupied slots.
        pre_len: number of iterations of leg 0.
        leg_len: number of iterations of each relay leg.
        S: number of slots.
        BLOCK: slots per program.
    """
    offs = tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < S
    a = tl.load(active + offs, mask=m, other=0)
    on = m & (a != 0)
    t = tl.load(t_in_leg + offs, mask=on, other=0) + 1
    tl.store(t_in_leg + offs, t, mask=on)
    lg = tl.load(leg + offs, mask=on, other=0)
    length = tl.where(lg == 0, pre_len, leg_len)
    tl.store(active + offs, tl.zeros_like(a), mask=on & (t >= length))
    a2 = tl.load(active + offs, mask=m, other=1)
    sh = tl.load(shot + offs, mask=m, other=-1)
    frozen = (m & (a2 == 0) & (sh >= 0)).to(tl.int32)
    tl.atomic_add(idle, tl.sum(frozen, axis=0))


@triton.jit
def refill_move_columns_kernel(
    mu,  # [E * S] messages, slot layout (in/out)
    src,  # [n] int64 source positions
    dst,  # [n] int64 destination positions
    n,  # int32: number of positions
    E,  # int32: number of rows
    S,  # int32: row stride
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy mu[e * S + src[j]] to mu[e * S + dst[j]] for every row e < E and j < n.

    The source and destination position sets must be disjoint.

    Args:
        mu: Messages.
        src: Source positions.
        dst: Destination positions.
        n: Number of positions.
        E: Number of rows.
        S: Row stride.
        ROWS: Rows per program.
        BLOCK: Positions per program.
    """
    rows = tl.program_id(axis=0) * ROWS + tl.arange(0, ROWS)
    j = tl.program_id(axis=1) * BLOCK + tl.arange(0, BLOCK)
    mj = j < n
    ps = tl.load(src + j, mask=mj, other=0).to(tl.int32)
    pd = tl.load(dst + j, mask=mj, other=0).to(tl.int32)
    m = (rows < E)[:, None] & mj[None, :]
    base = rows[:, None] * S
    v = tl.load(mu + base + ps[None, :], mask=m)
    tl.store(mu + base + pd[None, :], v, mask=m)


@triton.jit
def refill_start_kernel(
    rows,  # [n] int64 slots
    gidx,  # [n] int64 gamma-table row (= new leg) per slot
    sid,  # [n] int64 shot loaded into the slot, -1 for a next-leg start
    gamma_table,  # [L, V]
    gamma,  # [S, V] (out)
    lam,  # [S, V] (out)
    post,  # [S, V] (out)
    prior,  # [V]
    hard,  # [S, V] uint8 (out)
    best_err,  # [S, V] uint8 (out)
    first_leg,  # [S, V] uint8 (out)
    syndrome,  # [S, C] uint8 (out)
    check_ok,  # [S, C] uint8 (out)
    syndromes,  # [N, C] uint8
    active,  # [S] uint8 (out)
    first_iter,  # [S] int32 (out)
    iter_counter,  # [S] int32 (out)
    best_weights,  # [S] (out)
    found,  # [S] int32 (in/out)
    valid,  # [S] uint8 (out)
    sought,  # [S] int32 (out)
    leg,  # [S] int32 (out)
    t_in_leg,  # [S] int32 (out)
    shot,  # [S] int32 (out)
    V,  # int32
    C,  # int32
    FIRST_LEG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Start a leg in each slot ``rows[i]``; with ``sid[i] >= 0`` load shot ``sid[i]`` first.

    Every slot: gamma row = gamma_table[gidx], leg = gidx, t_in_leg = 0, valid = 0, active = 1.
    Next-leg start (sid < 0): sought = found + 1; with FIRST_LEG and gidx = 1, first_leg row =
    hard row. Load (sid >= 0): shot = sid, syndrome row = syndromes[sid], lam and post rows =
    prior, hard, best_err, first_leg and check_ok rows = 0, first_iter = -1, iter_counter = 0,
    best_weights = inf, found = 0, sought = 1.

    The fields of a load must match those set by ``RelayBPDecoder._reset_lanes``.

    Args:
        rows: Slots.
        gidx: Gamma-table row and new leg per slot.
        sid: Shot to load per slot, -1 for none.
        gamma_table: Per-leg gamma rows.
        gamma: Per-slot gamma.
        lam: Per-slot beliefs.
        post: Per-slot posterior ratios.
        prior: Prior log-likelihood ratios.
        hard: Per-slot hard decision.
        best_err: Per-slot best error.
        first_leg: Per-slot first-leg hard decision.
        syndrome: Per-slot syndrome.
        check_ok: Per-slot check status.
        syndromes: Syndromes of the decode.
        active: Active flag.
        first_iter: Convergence iteration.
        iter_counter: Iteration counter.
        best_weights: Best solution weight.
        found: Solutions found.
        valid: Solution found in the leg.
        sought: Solutions sought.
        leg: Current leg.
        t_in_leg: Iterations in the leg.
        shot: Shot held by the slot.
        V: Number of variables.
        C: Number of checks.
        FIRST_LEG: Copy the hard row to the first_leg row at the start of leg 1.
        BLOCK: Columns per program.
    """
    i = tl.program_id(axis=0)
    c = tl.program_id(axis=1)
    slot = tl.load(rows + i)
    g = tl.load(gidx + i)
    s = tl.load(sid + i)
    offs = c * BLOCK + tl.arange(0, BLOCK)
    mv = offs < V
    vrow = slot * V + offs
    tl.store(gamma + vrow, tl.load(gamma_table + g * V + offs, mask=mv), mask=mv)
    if s >= 0:
        p = tl.load(prior + offs, mask=mv)
        tl.store(lam + vrow, p, mask=mv)
        tl.store(post + vrow, p, mask=mv)
        z = tl.zeros((BLOCK,), dtype=tl.uint8)
        tl.store(hard + vrow, z, mask=mv)
        tl.store(best_err + vrow, z, mask=mv)
        tl.store(first_leg + vrow, z, mask=mv)
        mc = offs < C
        crow = slot * C + offs
        tl.store(syndrome + crow, tl.load(syndromes + s * C + offs, mask=mc), mask=mc)
        tl.store(check_ok + crow, z, mask=mc)
    elif FIRST_LEG:
        if g == 1:
            tl.store(first_leg + vrow, tl.load(hard + vrow, mask=mv), mask=mv)
    if c == 0:
        tl.store(active + slot, 1)
        tl.store(valid + slot, 0)
        tl.store(leg + slot, g.to(tl.int32))
        tl.store(t_in_leg + slot, 0)
        if s >= 0:
            tl.store(shot + slot, s.to(tl.int32))
            tl.store(first_iter + slot, -1)
            tl.store(iter_counter + slot, 0)
            tl.store(best_weights + slot, float("inf"))
            tl.store(found + slot, 0)
            tl.store(sought + slot, 1)
        else:
            tl.store(sought + slot, tl.load(found + slot) + 1)


@triton.jit
def refill_write_outputs_kernel(
    rows,  # [n] int64 slots
    shots,  # [n] int64 output rows
    best_err,  # [S, V] uint8
    hard,  # [S, V] uint8 hard decision used without a solution
    hard_live,  # [S, V] uint8 hard decision used without a solution in leg 0 (FIRST_LEG)
    leg,  # [S] int32
    best_weights,  # [S]
    first_iter,  # [S] int32
    iter_counter,  # [S] int32
    found,  # [S] int32
    out_err,  # [N, V] (out)
    out_w,  # [N] (out)
    out_valid,  # [N] uint8 view of bool (out)
    out_iters,  # [N] int32 (out)
    out_found,  # [N] int32 (out)
    V,  # int32
    stop,  # int32 stop_nconv
    FIRST_LEG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Write the per-shot outputs of slots ``rows`` at rows ``shots``.

    out_err row = best_err row when best_weights is finite, else the hard row (the hard_live
    row for a slot in leg 0 with FIRST_LEG); out_w = best_weights; out_valid = found >= stop;
    out_iters = first_iter when >= 0, else iter_counter; out_found = found.
    The values must match those of ``pelagos.refill._lane_outputs`` (bitpacked path).

    Args:
        rows: Slots.
        shots: Output rows.
        best_err: Best error per slot.
        hard: Hard decision per slot.
        hard_live: Hard decision per slot used in leg 0 with FIRST_LEG.
        leg: Current leg per slot.
        best_weights: Best weight per slot.
        first_iter: Convergence iteration per slot.
        iter_counter: Iteration counter per slot.
        found: Solutions found per slot.
        out_err: Error output.
        out_w: Weight output.
        out_valid: Valid-mask output.
        out_iters: Iteration output.
        out_found: Found-count output.
        V: Number of variables.
        stop: Number of solutions that stops a shot.
        FIRST_LEG: Use hard_live for slots in leg 0.
        BLOCK: Columns per program.
    """
    i = tl.program_id(axis=0)
    c = tl.program_id(axis=1)
    slot = tl.load(rows + i)
    sh = tl.load(shots + i)
    w = tl.load(best_weights + slot)
    has = tl.abs(w) < float("inf")
    offs = c * BLOCK + tl.arange(0, BLOCK)
    mv = offs < V
    hard_row = hard
    if FIRST_LEG:
        if tl.load(leg + slot) == 0:
            hard_row = hard_live
    e = tl.where(
        has,
        tl.load(best_err + slot * V + offs, mask=mv),
        tl.load(hard_row + slot * V + offs, mask=mv),
    )
    tl.store(out_err + sh * V + offs, e, mask=mv)
    if c == 0:
        f = tl.load(found + slot)
        fi = tl.load(first_iter + slot)
        tl.store(out_w + sh, w)
        tl.store(out_valid + sh, (f >= stop).to(tl.uint8))
        tl.store(out_iters + sh, tl.where(fi >= 0, fi, tl.load(iter_counter + slot)))
        tl.store(out_found + sh, f)
