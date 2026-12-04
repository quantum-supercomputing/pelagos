# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""The variable-tiled v2c kernel gives the same outputs as the BTILE kernel with BLOCK_SIZE=1."""

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")

from pelagos.bench.equivalence import assert_bit_identical  # noqa: E402
from pelagos.kernels import (  # noqa: E402
    v2c_and_gamma_btile_kernel,
    v2c_and_gamma_vtile_kernel,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available (Triton requires a GPU)"
)

_DTYPES = {torch.float16: 0, torch.float32: 1, torch.float64: 2}


def _problem(
    dtype: torch.dtype,
    V: int = 1001,
    B: int = 97,
    n_active: int = 61,
    n_frozen: int = 10,
    prior_batched: bool = False,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    deg = rng.integers(0, 13, V)
    deg[5] = 0
    var_ptr = np.zeros(V + 1, np.int32)
    var_ptr[1:] = np.cumsum(deg)
    E = int(var_ptr[-1])
    dev = "cuda"
    f = dict(dtype=dtype, device=dev)
    active = torch.zeros(B, dtype=torch.uint8, device=dev)
    lanes = rng.choice(B, n_active, replace=False)
    active[torch.from_numpy(lanes[n_frozen:]).to(dev)] = 1
    return {
        "nuT": torch.from_numpy(rng.normal(0, 3, (E, B))).to(**f),
        "muT": torch.from_numpy(rng.normal(0, 3, (E, B))).to(**f),
        "var_ptr": torch.from_numpy(var_ptr).to(dev),
        "var_edges": torch.from_numpy(rng.permutation(E).astype(np.int32)).to(dev),
        "lam": torch.from_numpy(rng.normal(0, 1, (B, V))).to(**f),
        "log_prior": (
            torch.from_numpy(rng.normal(2, 1, (B, V))).to(**f)
            if prior_batched
            else torch.from_numpy(rng.normal(2, 1, V)).to(**f)
        ),
        "gamma": torch.from_numpy(rng.uniform(-0.24, 0.66, (B, V))).to(**f),
        "post": torch.from_numpy(rng.normal(0, 4, (B, V))).to(**f),
        "hard": torch.zeros(B, V, dtype=torch.uint8, device=dev),
        "active_idx": torch.from_numpy(np.sort(lanes).astype(np.int32)).to(dev),
        "active": active,
        "B": B,
        "V": V,
        "E": E,
        "B_active": n_active,
        "prior_batched": prior_batched,
        "dtype_enum": _DTYPES[dtype],
    }


_OUT = ("muT", "post", "lam", "hard")


def _clone(p: dict) -> dict:
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in p.items()}


def _run_btile(p: dict, btile: int = 16) -> dict:
    q = _clone(p)
    grid = (q["V"], (q["B_active"] + btile - 1) // btile)
    v2c_and_gamma_btile_kernel[grid](
        q["nuT"], q["muT"], q["var_ptr"], q["var_edges"], q["lam"], q["log_prior"],
        q["gamma"], q["post"], q["hard"], q["active_idx"], q["active"],
        q["B"], q["B_active"], q["V"], q["E"],
        dtype_enum=q["dtype_enum"], BLOCK_SIZE=1, BTILE=btile, WRITE_HARD=True,
        block_vars=q["var_ptr"][:1], block_var_ptr=q["var_ptr"][:2], block_idx=-1,
        PRIOR_BATCHED=q["prior_batched"],
    )  # fmt: skip
    torch.cuda.synchronize()
    return q


def _run_vtile(p: dict, vblock: int, btile: int) -> dict:
    q = _clone(p)
    grid = ((q["V"] + vblock - 1) // vblock, (q["B_active"] + btile - 1) // btile)
    v2c_and_gamma_vtile_kernel[grid](
        q["nuT"], q["muT"], q["var_ptr"], q["var_edges"], q["lam"], q["log_prior"], q["gamma"], q["post"], q["hard"], q["active_idx"],
        q["active"], q["B"], q["B_active"], q["V"], q["E"],
        dtype_enum=q["dtype_enum"], VBLOCK=vblock, BTILE=btile, WRITE_HARD=True,
        PRIOR_BATCHED=q["prior_batched"],
    )  # fmt: skip
    torch.cuda.synchronize()
    return q


def _assert_same(a: dict, b: dict) -> None:
    for k in _OUT:
        assert a[k].dtype == b[k].dtype
        assert torch.equal(a[k], b[k]), (k, int((a[k] != b[k]).sum()))


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("vblock", [8, 16, 32, 64])
@pytest.mark.parametrize("btile", [16, 32, 64])
def test_vtile_matches_btile_random_graph(dtype: torch.dtype, vblock: int, btile: int) -> None:
    """Outputs equal the BTILE kernel's for degrees 0–12, V not a multiple of VBLOCK."""
    p = _problem(dtype)
    _assert_same(_run_btile(p), _run_vtile(p, vblock, btile))


def test_vtile_negative_zero_sum() -> None:
    """A variable whose incoming messages are all -0.0 gives the same bits in both kernels."""
    p = _problem(torch.float32, seed=3)
    s, e = int(p["var_ptr"][7]), int(p["var_ptr"][8])
    edges = p["var_edges"][s:e].long()
    p["nuT"][edges] = -0.0
    _assert_same(_run_btile(p), _run_vtile(p, 16, 32))


def test_vtile_prior_batched() -> None:
    """Per-shot [B, V] priors give the same outputs in both kernels."""
    p = _problem(torch.float32, prior_batched=True, seed=4)
    _assert_same(_run_btile(p), _run_vtile(p, 32, 32))


def test_vtile_frozen_lanes_untouched() -> None:
    """Lanes that are inactive or outside the active list keep their buffers unchanged."""
    p = _problem(torch.float32, seed=5)
    q = _run_vtile(p, 16, 16)
    touched = torch.zeros(p["B"], dtype=torch.bool, device="cuda")
    touched[p["active_idx"].long()] = True
    touched &= p["active"].bool()
    for k in ("post", "lam", "hard"):
        assert torch.equal(q[k][~touched], p[k][~touched]), k
    assert torch.equal(q["muT"][:, ~touched], p["muT"][:, ~touched])


def _code(n_checks: int = 60, n_vars: int = 180, col_weight: int = 6, seed: int = 7):
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(seed)
    H = np.zeros((n_checks, n_vars), dtype=np.uint8)
    for v in range(n_vars):
        H[rng.choice(n_checks, col_weight, replace=False), v] = 1
    return csr_matrix(H), np.full(n_vars, 0.03)


def _syndromes(H, p, B: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    e = (rng.random((B, H.shape[1])) < p).astype(np.uint8)
    return torch.from_numpy(((H @ e.T) % 2).T.astype(np.uint8)).cuda()


def _decode(v2c_kernel: str, B: int) -> dict:
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    dec = RelayBPDecoder(
        H_csr=H, error_priors=p, pre_iter=20, num_sets=10, set_max_iter=20, stop_nconv=5,
        algo="relay", perf="throughput", seed=3, v2c_kernel=v2c_kernel,
    )  # fmt: skip
    out = dec.decode(_syndromes(H, p, B, seed=B))
    return {k: v for k, v in out.items() if isinstance(v, torch.Tensor)}


@pytest.mark.parametrize("B", [1, 37, 256])
def test_decode_identical_btile_vs_vtile(B: int) -> None:
    """Every tensor output of decode() is bitwise equal for v2c_kernel btile and vtile."""
    assert_bit_identical(_decode("btile", B), _decode("vtile", B))


def test_vtile_rejects_unknown_variant() -> None:
    """An unknown v2c_kernel value raises ValueError."""
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    with pytest.raises(ValueError, match="v2c_kernel"):
        RelayBPDecoder(H_csr=H, error_priors=p, algo="relay", perf="throughput", v2c_kernel="x")


def test_vtile_tune_cache_key_distinct(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tuning both variants stores one entry per kernel name in the autotune cache."""
    import json

    from pelagos import autotune

    monkeypatch.setattr(autotune, "DEFAULT_CACHE", tmp_path / "tune.json")
    _decode("btile", 16)
    _decode("vtile", 16)
    kernels = {v["kernel"] for v in json.loads((tmp_path / "tune.json").read_text()).values()}
    assert {"v2c_and_gamma_btile_kernel", "v2c_and_gamma_vtile_kernel"} <= kernels
