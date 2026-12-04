# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Refill (continuous batching): per-shot outputs equal the decoder without refill.

The reference for S slots is the decoder without refill run on consecutive chunks of S
shots (B = S), which fixes the autotuned select config and so the summation order of the
solution weights. Unsupported options raise ValueError naming the option.
"""

from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")
from scipy.sparse import csr_matrix  # noqa: E402

from pelagos.bench.equivalence import assert_bit_identical  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available (Triton requires a GPU)"
)

BEST: dict[str, Any] = {
    "v2c_kernel": "vtile",
    "tail_max_active": 64,
    "msg_layout": "slot",
    "c2v_msg": "code",
}
PLAIN: dict[str, Any] = {"pre_iter": 20, "num_sets": 12, "set_max_iter": 20, "stop_nconv": 5}
LAYOUTS: dict[str, dict[str, Any]] = {
    "lane": {"msg_layout": "lane", "c2v_msg": "full", "tail_max_active": 0,
             "v2c_kernel": "btile"},
    "slot": {"msg_layout": "slot", "c2v_msg": "full", "tail_max_active": 0,
             "v2c_kernel": "btile"},
    "best": BEST,
}  # fmt: skip


def _code(seed: int = 7) -> tuple[csr_matrix, np.ndarray]:
    rng = np.random.default_rng(seed)
    H = np.zeros((60, 180), dtype=np.uint8)
    for v in range(180):
        H[rng.choice(60, 6, replace=False), v] = 1
    return csr_matrix(H), np.full(180, 0.03)


def _syndromes(H: csr_matrix, p: np.ndarray, B: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    e = (rng.random((B, H.shape[1])) < p).astype(np.uint8)
    return torch.from_numpy(((H @ e.T) % 2).T.astype(np.uint8)).cuda()


def _decoder(**overrides: Any) -> Any:
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    kwargs: dict[str, Any] = {
        "H_csr": H,
        "error_priors": p,
        "pre_iter": 20,
        "num_sets": 4,
        "set_max_iter": 20,
        "stop_nconv": 5,
        "algo": "relay",
        "perf": "throughput",
        "seed": 3,
        "refill": True,
        **BEST,
    }
    kwargs.update(overrides)
    return RelayBPDecoder(**kwargs)


# --- option validation --------------------------------------------------------------------

CONSTRUCTOR_REJECTS = [
    ("fast_max_unconverged_pct", {"fast_max_unconverged_pct": 0.5}),
    ("gamma_draw", {"gamma_draw": "per_row"}),
    ("perf", {"perf": "default", "msg_layout": "lane", "c2v_msg": "full", "tail_max_active": 0,
              "v2c_kernel": "btile"}),
    ("algo", {"algo": "plain"}),
    ("device", {"device": [0, 0]}),
    ("normalized_min_sum_alpha", {"normalized_min_sum_alpha": 0.0}),
    ("scheduling", {"scheduling": "layered", "layered_k_iters": 2, "msg_layout": "lane",
                    "c2v_msg": "full", "tail_max_active": 0, "v2c_kernel": "btile"}),
    ("recompact_frac", {"recompact_frac": 0.5}),
    ("overlap_select", {"overlap_select": True}),
    ("pre_iter", {"pre_iter": 0}),
    ("set_max_iter", {"set_max_iter": 0}),
    ("refill_slots", {"refill_slots": 0}),
    ("refill_interval", {"refill_interval": 0}),
]  # fmt: skip


@pytest.mark.parametrize(
    ("name", "overrides"), CONSTRUCTOR_REJECTS, ids=[c[0] for c in CONSTRUCTOR_REJECTS]
)
def test_refill_rejects_option(name: str, overrides: dict[str, Any]) -> None:
    """Constructing with refill=True and an unsupported option raises ValueError naming it."""
    with pytest.raises(ValueError, match=name):
        _decoder(**overrides)


DECODE_REJECTS = [
    "init_posterior",
    "init_gamma",
    "skip_relay_legs",
    "pre_iter_override",
    "return_last_posterior",
    "prior_llr",
]


def _decode_kwargs(name: str, B: int, V: int) -> dict[str, Any]:
    dev = "cuda"
    return {
        "init_posterior": {"init_posterior": torch.zeros(B, V, device=dev)},
        "init_gamma": {"init_gamma": torch.zeros(B, V, device=dev)},
        "skip_relay_legs": {"skip_relay_legs": True},
        "pre_iter_override": {"pre_iter_override": 5},
        "return_last_posterior": {"return_last_posterior": True},
        "prior_llr": {"prior_llr": torch.zeros(B, V, device=dev)},
    }[name]


@pytest.mark.parametrize("name", DECODE_REJECTS)
def test_refill_rejects_decode_option(name: str) -> None:
    """decode with refill=True and an unsupported decode keyword raises ValueError naming it."""
    H, p = _code()
    dec = _decoder()
    syn = _syndromes(H, p, 8, seed=1)
    with pytest.raises(ValueError, match=name):
        dec.decode(syn, **_decode_kwargs(name, 8, H.shape[1]))


@pytest.mark.parametrize(
    "overrides",
    [
        {"explicit_gammas": np.full((4, 180), 0.5)},
        {"gamma_dist_interval_by_error": np.tile([[-0.2, 0.6]], (180, 1))},
        {"normalized_min_sum_alpha": 0.9},
        {},
        {"mu_dtype": "float16"},
    ],
    ids=["explicit_gammas", "interval_by_error", "constant_alpha", "BEST", "mu_float16"],
)
def test_refill_accepts_supported(overrides: dict[str, Any]) -> None:
    """Supported options construct with refill=True and the options are stored."""
    dec = _decoder(refill_slots=16, refill_interval=4, **overrides)
    assert dec.refill is True
    assert dec.refill_slots == 16
    assert dec.refill_interval == 4


def test_refill_off_defaults() -> None:
    """With refill=False the new options are stored and nothing is validated."""
    dec = _decoder(refill=False, refill_slots=0, refill_interval=0, perf="default",
                   msg_layout="lane", c2v_msg="full", tail_max_active=0,
                   v2c_kernel="btile")  # fmt: skip
    assert dec.refill is False


def test_adapter_passes_refill_options() -> None:
    """RelayDecoder forwards refill, refill_slots and refill_interval from backend_config."""
    from pelagos import RelayDecoder

    H, p = _code()
    dec = RelayDecoder(
        H,
        msl_config={"error_priors": p, "alpha": None, "gamma0": 0.1},
        relay_config={"pre_iter": 20, "num_sets": 4, "set_max_iter": 20, "stop_nconv": 5},
        data_type="float32",
        backend_config={**BEST, "refill": True, "refill_slots": 16, "refill_interval": 4},
    )
    assert (dec._dec.refill, dec._dec.refill_slots, dec._dec.refill_interval) == (True, 16, 4)


# --- equivalence: all shots start at once (S = N) ------------------------------------------


def _ref(N: int, p_val: float = 0.03, **kw: Any) -> dict[str, Any]:
    H, p = _code()
    p = np.full_like(p, p_val)
    dec = _decoder(refill=False, error_priors=p, **kw)
    return dec.decode(_syndromes(H, p, N, seed=N))


def _refill(N: int, R: int, p_val: float = 0.03, **kw: Any) -> dict[str, Any]:
    H, p = _code()
    p = np.full_like(p, p_val)
    dec = _decoder(refill=True, refill_slots=N, refill_interval=R, error_priors=p, **kw)
    return dec.decode(_syndromes(H, p, N, seed=N))


@pytest.mark.parametrize("layout", ["lane", "slot"])
@pytest.mark.parametrize("R", [1, 8, 64])
@pytest.mark.parametrize("N", [1, 37, 256])
def test_all_slots_start_identical(N: int, R: int, layout: str) -> None:
    """Refill outputs equal the decoder without refill on every key (all slots start at once)."""
    kw = {**PLAIN, **LAYOUTS[layout]}
    assert_bit_identical(_ref(N, **kw), _refill(N, R, **kw))


def test_all_slots_start_identical_best_fp16() -> None:
    """With the BEST option set and float16 messages, refill outputs equal the reference."""
    kw = {**PLAIN, **BEST, "mu_dtype": "float16"}
    assert_bit_identical(_ref(256, **kw), _refill(256, 8, **kw))


def test_all_slots_start_stop1() -> None:
    """With stop_nconv=1, refill outputs equal the reference."""
    kw = {**PLAIN, **BEST, "stop_nconv": 1}
    assert_bit_identical(_ref(256, **kw), _refill(256, 8, **kw))


def test_all_finish_in_pre_iter() -> None:
    """When every shot finishes in the pre-iterations, refill outputs equal the reference."""
    kw = {**PLAIN, **BEST, "stop_nconv": 1}
    a = _ref(128, p_val=0.001, **kw)
    assert bool((a["iterations"] <= PLAIN["pre_iter"]).all())
    assert bool(a["valid_mask"].all())
    assert_bit_identical(a, _refill(128, 8, p_val=0.001, **kw))


@pytest.mark.parametrize("R", [1, 8])
def test_unconverged_after_last_leg(R: int) -> None:
    """Shots unconverged after the last leg get the same fallback outputs as the reference."""
    kw = {**PLAIN, **BEST, "num_sets": 2, "set_max_iter": 3}
    a = _ref(256, **kw)
    assert bool((a["found_count"] < kw["stop_nconv"]).any())
    assert_bit_identical(a, _refill(256, R, **kw))


# --- equivalence: S slots decode N shots ----------------------------------------------------


def _syn(N: int, p_val: float) -> tuple[np.ndarray, torch.Tensor]:
    H, p = _code()
    p = np.full_like(p, p_val)
    return p, _syndromes(H, p, N, seed=N)


def _ref_chunks(N: int, S: int, p_val: float = 0.03, **kw: Any) -> dict[str, Any]:
    """Decode N shots without refill at B = S, chunk by chunk, outputs in shot order."""
    p, syn = _syn(N, p_val)
    dec = _decoder(refill=False, error_priors=p, **kw)
    parts = []
    for a in range(0, N, S):
        out = {k: v.clone() for k, v in dec.decode(syn[a : a + S]).items()}
        out["unconverged_indices"] = out["unconverged_indices"] + a
        parts.append(out)
    return {k: torch.cat([part[k] for part in parts]) for k in parts[0]}


def _refill_slots(N: int, S: int, R: int, p_val: float = 0.03, **kw: Any) -> dict[str, Any]:
    p, syn = _syn(N, p_val)
    dec = _decoder(refill=True, refill_slots=S, refill_interval=R, error_priors=p, **kw)
    out = dec.decode(syn)
    # Per-lane tensors are allocated for min(S, N) lanes only.
    assert set(dec._device_tensors_per_gpu[dec.device_ids[0]]) == {min(S, N)}
    return out


@pytest.mark.parametrize("layout", ["lane", "slot", "best"])
@pytest.mark.parametrize("R", [1, 8, 64])
@pytest.mark.parametrize("n_kind", ["one", "S-1", "S+1", "3S+5"])
@pytest.mark.parametrize("S", [16, 64])
def test_refill_identical(S: int, n_kind: str, R: int, layout: str) -> None:
    """Refill with S slots equals the decoder without refill at B = S on every key."""
    N = {"one": 1, "S-1": S - 1, "S+1": S + 1, "3S+5": 3 * S + 5}[n_kind]
    kw = {**PLAIN, **LAYOUTS[layout]}
    a = _ref_chunks(N, S, **kw)
    b = _refill_slots(N, S, R, **kw)
    assert int(b["errors"].shape[0]) == N
    assert_bit_identical(a, b)


def test_refill_single_slot() -> None:
    """One slot decoding five shots in turn equals five B = 1 decodes."""
    kw = {**PLAIN, **BEST}
    assert_bit_identical(_ref_chunks(5, 1, **kw), _refill_slots(5, 1, 8, **kw))


@pytest.mark.parametrize("bitpack", [False, True])
def test_refill_bitpack(bitpack: bool) -> None:
    """With and without bitpacked output, refill equals the reference."""
    kw = {**PLAIN, **BEST, "bitpack_output": bitpack}
    assert_bit_identical(_ref_chunks(53, 16, **kw), _refill_slots(53, 16, 8, **kw))


def _ulp_diff(x: torch.Tensor, y: torch.Tensor) -> int:
    """Largest distance in units in the last place between finite entries (inf must match)."""
    assert torch.equal(torch.isinf(x), torch.isinf(y))
    fin = torch.isfinite(x)
    xi = x[fin].contiguous().view(torch.int64 if x.dtype == torch.float64 else torch.int32)
    yi = y[fin].contiguous().view(torch.int64 if y.dtype == torch.float64 else torch.int32)
    return int((xi.long() - yi.long()).abs().max()) if xi.numel() else 0


def test_refill_vs_b1() -> None:
    """Each shot decoded alone equals its row of a refill decode with 8 slots.

    Weights can differ in the last bits: the select config, which sets their summation
    order, is tuned per batch size.
    """
    kw = {**PLAIN, **BEST}
    a, b = _ref_chunks(20, 1, **kw), _refill_slots(20, 8, 8, **kw)
    assert_bit_identical(a, b, keys=[k for k in sorted(a) if k != "weights"])
    assert set(a) == set(b)
    assert _ulp_diff(a["weights"], b["weights"]) <= 3


def test_refill_two_calls() -> None:
    """Two decode calls on one refill decoder give equal outputs."""
    p, syn = _syn(53, 0.03)
    dec = _decoder(refill=True, refill_slots=16, refill_interval=8, error_priors=p, **PLAIN)
    first = {k: v.clone() for k, v in dec.decode(syn).items()}
    assert_bit_identical(first, dec.decode(syn))


def test_refill_unconverged_indices() -> None:
    """unconverged_indices are the shots with fewer than stop_nconv solutions, ascending."""
    kw = {**PLAIN, **BEST, "num_sets": 2, "set_max_iter": 3}
    out = _refill_slots(53, 16, 8, **kw)
    assert_bit_identical(_ref_chunks(53, 16, **kw), out)
    expected = torch.where(out["found_count"] < kw["stop_nconv"])[0].to(torch.int32)
    assert expected.numel() > 0
    assert out["unconverged_indices"].dtype == torch.int32
    assert torch.equal(out["unconverged_indices"], expected)


@pytest.mark.parametrize(
    "overrides",
    [
        {"explicit_gammas": np.random.default_rng(2).uniform(-0.2, 0.6, (3, 180))},
        {"gamma_dist_interval_by_error": np.tile([[-0.2, 0.6]], (180, 1))},
    ],
    ids=["explicit_gammas", "interval_by_error"],
)
def test_refill_gamma_sources(overrides: dict[str, Any]) -> None:
    """With explicit gammas or per-variable gamma intervals, refill equals the reference."""
    kw = {**PLAIN, **BEST, **overrides}
    assert_bit_identical(_ref_chunks(53, 16, **kw), _refill_slots(53, 16, 8, **kw))


def test_refill_last_leg_correction() -> None:
    """With unconverged_correction="last_leg", refill equals the reference."""
    kw = {**PLAIN, **BEST, "num_sets": 2, "set_max_iter": 3, "unconverged_correction": "last_leg"}
    a, b = _ref_chunks(53, 16, **kw), _refill_slots(53, 16, 8, **kw)
    assert int((a["found_count"] < kw["stop_nconv"]).sum()) > 0
    assert_bit_identical(a, b)


@pytest.mark.parametrize("bitpack", [False, True])
def test_refill_finish_in_leg0_first_leg(bitpack: bool) -> None:
    """With num_sets=0, shots unconverged after leg 0 get the leg-0 hard decision as output."""
    kw = {**PLAIN, **BEST, "num_sets": 0, "pre_iter": 4, "bitpack_output": bitpack}
    a, b = _ref_chunks(53, 16, p_val=0.06, **kw), _refill_slots(53, 16, 8, p_val=0.06, **kw)
    assert int((a["found_count"] < kw["stop_nconv"]).sum()) > 0
    assert_bit_identical(a, b)


@pytest.mark.parametrize(
    "overrides",
    [
        {"mu_dtype": "same"},
        {"mu_dtype": "float16"},
        {"data_type": "float64"},
        {"parity": "sparse"},
        {"done_check_interval": 1},
    ],
    ids=["mu_same", "mu_float16", "float64", "parity_sparse", "done_check_1"],
)
def test_refill_message_options(overrides: dict[str, Any]) -> None:
    """With each message dtype, float64 data, sparse parity or done_check_interval=1, refill
    equals the reference at B = S."""
    kw = {**PLAIN, **BEST, **overrides}
    assert_bit_identical(_ref_chunks(53, 16, **kw), _refill_slots(53, 16, 8, **kw))


# --- statistics, edge cases and kernels ------------------------------------------------------


def test_refill_stats_keys() -> None:
    """last_refill_stats has its three keys; R = 1 with N <= S has no idle slot-iterations."""
    p, syn = _syn(8, 0.03)
    dec = _decoder(refill=True, refill_slots=8, refill_interval=1, error_priors=p, **PLAIN)
    out = dec.decode(syn)
    assert set(dec.last_refill_stats) == {
        "boundary_steps",
        "mean_free_slots",
        "idle_slot_iterations",
    }
    assert dec.last_refill_stats["boundary_steps"] > 0
    assert dec.last_refill_stats["idle_slot_iterations"] == 0
    assert "last_refill_stats" not in out


def test_refill_idle_slot_iterations() -> None:
    """With a large interval, slots that end early wait: idle slot-iterations are positive."""
    p, syn = _syn(40, 0.03)
    dec = _decoder(refill=True, refill_slots=8, refill_interval=64, error_priors=p, **PLAIN)
    dec.decode(syn)
    assert dec.last_refill_stats["idle_slot_iterations"] > 0


def test_refill_stats_reset_each_call() -> None:
    """last_refill_stats holds the statistics of the latest decode only."""
    p, syn = _syn(40, 0.03)
    dec = _decoder(refill=True, refill_slots=8, refill_interval=64, error_priors=p, **PLAIN)
    dec.decode(syn)
    dec.last_refill_stats = {"stale": 1.0}
    dec.decode(syn)
    assert "stale" not in dec.last_refill_stats


@pytest.mark.parametrize("n", [1, 20, 70, 300])
def test_move_columns_kernel(n: int) -> None:
    """refill_move_columns_kernel copies columns src to columns dst of every row."""
    import triton

    from pelagos.kernels_refill import refill_move_columns_kernel

    E, S = 37, 2 * n + 5
    g = torch.Generator().manual_seed(n)
    perm = torch.randperm(S, generator=g)
    src, dst = perm[:n].cuda(), perm[n : 2 * n].cuda()
    mu = torch.randn(E * S, device="cuda")
    expected = mu.clone().view(E, S)
    expected[:, dst] = expected[:, src]
    block = 256 if n > 64 else 64
    rows = 256 // block
    refill_move_columns_kernel[(triton.cdiv(E, rows), triton.cdiv(n, block))](
        mu, src, dst, n, E, S, ROWS=rows, BLOCK=block
    )
    assert torch.equal(mu.view(E, S), expected)


def test_refill_zero_shots() -> None:
    """decode of 0 syndromes returns the keys, dtypes and shapes of the decoder without refill."""
    H, p = _code()
    empty = torch.zeros(0, H.shape[0], dtype=torch.uint8, device="cuda")
    ref = _decoder(refill=False, **PLAIN).decode(empty)
    dec = _decoder(refill=True, **PLAIN)
    out = dec.decode(empty)
    assert all(v.shape[0] == 0 for v in out.values())
    assert_bit_identical(ref, out)
    assert dec.last_refill_stats == {}


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool, torch.float32])
def test_refill_syndrome_dtypes(dtype: Any) -> None:
    """Syndromes of int64, bool or float32 dtype give the outputs of uint8 syndromes."""
    p, syn = _syn(37, 0.03)
    kw = {"refill_slots": 16, "refill_interval": 8, "error_priors": p, **PLAIN}
    ref = _decoder(refill=False, **{**kw, "refill_slots": 37}).decode(syn)
    dec = _decoder(refill=True, **kw)
    base = {k: v.clone() for k, v in dec.decode(syn).items()}
    out = dec.decode(syn.to(dtype))
    assert_bit_identical(base, out)
    assert_bit_identical(ref, out)


def test_start_kernel_matches_reset_lanes() -> None:
    """Loading lanes through refill_start_kernel sets every per-lane tensor to the value
    _reset_lanes sets."""
    from pelagos.refill import SlotState, _Ctx, _gamma_table, _start_legs

    p, syn = _syn(8, 0.03)
    syn = syn.contiguous()
    dec = _decoder(refill=True, refill_slots=8, error_priors=p, **PLAIN)
    B, gpu_id = 8, dec.device_ids[0]
    ta = dec._allocate_device_tensors(B, gpu_id)
    for key, t in ta.items():  # fill with junk so untouched fields differ from reset values
        if t.dtype.is_floating_point:
            t.copy_(torch.randn_like(t))
        elif t.dtype != torch.bool:
            t.copy_(torch.randint(0, 3, t.shape, device=t.device).to(t.dtype))
    for key, dflt in (("first_iter", -1), ("iter_counter", 0), ("active", 1)):
        if key not in ta:
            ta[key] = torch.full((B,), dflt, dtype=torch.int32 if key != "active" else torch.uint8,
                                 device="cuda")  # fmt: skip
    tb = {k: v.clone() for k, v in ta.items()}
    lpr = dec.log_prior_ratios_per_gpu[0]
    table = _gamma_table(dec, 0, f"cuda:{gpu_id}", ta["gamma"].dtype)
    rows = torch.tensor([1, 3, 4, 6], dtype=torch.int64, device="cuda")
    sid = torch.tensor([2, 0, 5, 7], dtype=torch.int64, device="cuda")
    dec._reset_lanes(ta, rows, syn[sid], lpr, table[0])
    state = SlotState(
        shot=torch.full((B,), -1, dtype=torch.int32, device="cuda"),
        leg=torch.zeros(B, dtype=torch.int32, device="cuda"),
        t_in_leg=torch.zeros(B, dtype=torch.int32, device="cuda"),
        next_shot=0,
    )
    ctx = _Ctx(
        dec=dec, tensors=tb, graph=dec.graphs[0], log_prior_ratios=lpr, gpu_idx=0, B=B,
        device=tb["gamma"].device, gamma_table=table, syndromes=syn, out={},
        idle=torch.zeros(1, dtype=torch.int32, device="cuda"), stats={},
    )  # fmt: skip
    _start_legs(ctx, state, rows, torch.zeros(4, dtype=torch.int64, device="cuda"), sid)
    assert state.shot[rows].tolist() == sid.tolist()
    for key in ta:
        assert torch.equal(ta[key], tb[key]), key
