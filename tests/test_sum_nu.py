# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Implicit variable-to-check messages (sum_nu).

With sum_nu the v2c kernel stores the per-variable mixed belief and nu sum instead of the
per-edge muT rows, and the c2v kernel rebuilds mu from them in the same arithmetic order.
Every output must be bitwise equal to sum_nu=False under each setting that changes how the
messages are stored, initialized or moved.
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

RELAY: dict[str, Any] = {"pre_iter": 20, "num_sets": 8, "set_max_iter": 20, "stop_nconv": 3}


def _code(seed: int = 7) -> tuple[csr_matrix, np.ndarray]:
    rng = np.random.default_rng(seed)
    H = np.zeros((60, 180), dtype=np.uint8)
    for v in range(180):
        H[rng.choice(60, 6, replace=False), v] = 1
    return csr_matrix(H), np.full(180, 0.04)


def _syndromes(H: csr_matrix, p: np.ndarray, B: int, seed: int = 1) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    e = (rng.random((B, H.shape[1])) < p).astype(np.uint8)
    return torch.from_numpy(((H @ e.T) % 2).T.astype(np.uint8)).cuda()


def _decoder(**kw: Any) -> Any:
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    args = {"H_csr": H, "error_priors": p, "algo": "relay", "seed": 3, "refill": False,
            **RELAY, **kw}  # fmt: skip
    return RelayBPDecoder(**args)


def _pair(B: int = 200, decode_kw: dict[str, Any] | None = None, **kw: Any):
    """Decode the same syndromes with sum_nu on and off; return both outputs."""
    H, p = _code()
    syn = _syndromes(H, p, B)
    outs = []
    for sum_nu in (True, False):
        dec = _decoder(sum_nu=sum_nu, **kw)
        assert dec._sum_nu is sum_nu
        out = dec.decode(syn, **(decode_kw or {}))
        outs.append({k: v.clone() for k, v in out.items()})
    return outs


def _assert_some_unconverged_and_relay(out: dict[str, torch.Tensor]) -> None:
    # The fixture must exercise relay legs, so carried messages matter.
    assert (out["iterations"] > RELAY["pre_iter"]).any()


CONFIGS = {
    "default": {},
    "lane-code": {"msg_layout": "lane"},
    "slot-full": {"c2v_msg": "full"},
    "lane-full": {"msg_layout": "lane", "c2v_msg": "full"},
    "no-tail": {"tail_max_active": 0},
    "mu16": {"mu_dtype": "float16"},
    "float64": {"data_type": "float64", "c2v_msg": "full"},
    "sparse-parity": {"parity": "sparse"},
    "recompact": {"recompact_frac": 0.5},
    "overlap-select": {"overlap_select": True},
    "last-leg": {"unconverged_correction": "last_leg"},
    "check-every-iter": {"done_check_interval": 1},
    "two-gpus": {"device": [0, 0]},
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_sum_nu_bit_identical(name: str) -> None:
    """sum_nu=True equals sum_nu=False on every output key."""
    a, b = _pair(**CONFIGS[name])
    _assert_some_unconverged_and_relay(b)
    assert_bit_identical(a, b)


@pytest.mark.parametrize("layout", [{}, {"msg_layout": "lane"}, {"c2v_msg": "full"}])
@pytest.mark.parametrize("N", [53, 200])
def test_sum_nu_bit_identical_with_refill(N: int, layout: dict[str, Any]) -> None:
    """With refill (slots refilled and moved at boundary steps) the outputs are equal too."""
    a, b = _pair(B=N, refill=True, refill_slots=16, refill_interval=8, **layout)
    _assert_some_unconverged_and_relay(b)
    assert_bit_identical(a, b)


def test_sum_nu_bit_identical_with_per_shot_inputs() -> None:
    """Per-shot priors, an initial posterior and a pre-iteration override."""
    H, p = _code()
    B = 128
    rng = np.random.default_rng(5)
    prior = torch.from_numpy(
        np.log((1 - p) / p)[None, :] * rng.uniform(0.8, 1.2, (B, H.shape[1]))
    ).float().cuda()
    init = prior + torch.from_numpy(rng.normal(0, 0.5, (B, H.shape[1]))).float().cuda()
    for decode_kw in (
        {"prior_llr": prior},
        {"init_posterior": init, "return_last_posterior": True},
        {"pre_iter_override": 5},
        {"skip_relay_legs": True},
    ):
        a, b = _pair(B=B, decode_kw=decode_kw)
        assert_bit_identical(a, b)


@pytest.mark.parametrize("layout", ["lane", "slot"])
@pytest.mark.parametrize("block, btile", [(8, 16), (4, 32), (8, 32), (2, 64)])
def test_sum_nu_multi_tile_multi_warp(monkeypatch, layout: str, block: int, btile: int) -> None:
    """A c2v config that splits each check row into several tiles over 4 warps.

    In code mode the c2v kernel stores the new check data after its second pass, which
    reads the old values in every warp. These configs, whose rows (degree 18) span several
    tiles, changed the outputs before that store waited for all warps of the program.
    """
    from pelagos.decoder import RelayBPDecoder

    tuned = RelayBPDecoder._get_tuned_meta

    def pinned(self, *, kernel_name: str, **kw: Any) -> dict[str, Any]:
        if kernel_name == "c2v_min_sum_btile_kernel":
            return {"BLOCK_SIZE": block, "BTILE": btile, "num_warps": 4, "num_stages": 1}
        return tuned(self, kernel_name=kernel_name, **kw)

    monkeypatch.setattr(RelayBPDecoder, "_get_tuned_meta", pinned)
    for B in (37, 50):
        a, b = _pair(B=B, msg_layout=layout)
        assert_bit_identical(a, b)


@pytest.mark.parametrize("mu_dtype", ["same", "float16"])
def test_sum_nu_does_not_allocate_mu(mu_dtype: str) -> None:
    """With sum_nu muT is a one-element placeholder of the message dtype; without, [E, B]."""
    H, p = _code()
    syn = _syndromes(H, p, 64)
    dtype = torch.float16 if mu_dtype == "float16" else torch.float32
    for sum_nu, shape in ((True, (1,)), (False, (H.nnz, 64))):
        dec = _decoder(sum_nu=sum_nu, mu_dtype=mu_dtype)
        dec.decode(syn)
        tensors = dec._device_tensors_per_gpu[dec.device_ids[0]][64]
        assert tuple(tensors["muT"].shape) == shape
        assert tensors["muT"].dtype == dtype
        assert ("sn_lam" in tensors) is sum_nu


@pytest.mark.parametrize("refill", [False, True])
def test_sum_nu_with_an_empty_tune_cache(tmp_path, monkeypatch, refill: bool) -> None:
    """With nothing tuned yet, every kernel the decoder tunes runs on the tensors sum_nu
    allocates (muT is a placeholder), and the outputs still match sum_nu=False."""
    from pelagos import autotune

    monkeypatch.setattr(autotune, "DEFAULT_CACHE", tmp_path / "tune.json")
    kw = {"refill": True, "refill_slots": 16, "refill_interval": 8} if refill else {}
    a, b = _pair(B=100, **kw)
    torch.cuda.synchronize()
    assert_bit_identical(a, b)


def test_sum_nu_autotune_keys() -> None:
    """The c2v and v2c tune keys carry sum_nu, so each mode tunes its own configs."""
    from pelagos.decoder import RelayBPDecoder

    seen: dict[bool, list[dict[str, Any]]] = {True: [], False: []}
    tuned = RelayBPDecoder._get_tuned_meta

    def record(self, *, kernel_name: str, problem_key: dict[str, Any], **kw: Any):
        if kernel_name in ("c2v_min_sum_btile_kernel", "v2c_and_gamma_vtile_kernel"):
            seen[self._sum_nu].append(problem_key)
        return tuned(self, kernel_name=kernel_name, problem_key=problem_key, **kw)

    H, p = _code()
    syn = _syndromes(H, p, 128)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RelayBPDecoder, "_get_tuned_meta", record)
        for sum_nu in (True, False):
            _decoder(sum_nu=sum_nu).decode(syn)
    # main and tail configs of both kernels
    assert len(seen[True]) == len(seen[False]) == 4
    assert all(key.get("sum_nu") is True for key in seen[True])
    assert all("sum_nu" not in key for key in seen[False])


def test_sum_nu_two_calls() -> None:
    """A second decode on the same decoder gives the same result (state is reset)."""
    H, p = _code()
    dec = _decoder()
    syn = _syndromes(H, p, 100)
    first = {k: v.clone() for k, v in dec.decode(syn).items()}
    dec.decode(_syndromes(H, p, 100, seed=9))
    assert_bit_identical(first, dec.decode(syn))


def test_sum_nu_default_follows_v2c_kernel() -> None:
    """None (default) is on with vtile and off with btile; True with btile raises."""
    assert _decoder()._sum_nu is True
    assert _decoder(v2c_kernel="btile", c2v_msg="full")._sum_nu is False
    assert _decoder(sum_nu=False)._sum_nu is False
    with pytest.raises(ValueError, match="sum_nu"):
        _decoder(sum_nu=True, v2c_kernel="btile", c2v_msg="full")


@pytest.mark.parametrize("value, expected", [(None, True), (False, False), (True, True)])
def test_relay_decoder_passes_sum_nu(value: Any, expected: bool) -> None:
    """RelayDecoder's backend_config sets sum_nu; leaving it out keeps the default."""
    from pelagos import RelayDecoder

    H, p = _code()
    backend_config: dict[str, Any] = {"device": [0], "data_type": "float32"}
    if value is not None:
        backend_config["sum_nu"] = value
    dec = RelayDecoder(
        H, msl_config={"error_priors": p}, relay_config={"pre_iter": 20},
        backend_config=backend_config,
    )  # fmt: skip
    assert dec._dec._sum_nu is expected
