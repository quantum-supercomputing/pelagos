# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Default kernel switches: "auto" picks the fast settings in throughput mode with flood-fill.

The defaults v2c_kernel="auto", msg_layout="auto", c2v_msg="auto" and tail_max_active=None
resolve to vtile, slot, code and 64 in throughput mode with flood-fill scheduling, and to
btile, lane, full and 0 otherwise. Explicit values are kept. Outputs equal the decoder with
the previous defaults set explicitly.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")
from scipy.sparse import csr_matrix  # noqa: E402

from pelagos.bench.equivalence import assert_bit_identical  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available (Triton requires a GPU)"
)

LEGACY = {"v2c_kernel": "btile", "msg_layout": "lane", "c2v_msg": "full", "tail_max_active": 0}
RELAY = {"pre_iter": 20, "num_sets": 12, "set_max_iter": 20, "stop_nconv": 5, "seed": 3}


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


def _decoder(**kw):
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    return RelayBPDecoder(H_csr=H, error_priors=p, algo="relay", **{**RELAY, **kw})


def _settings(dec) -> tuple:
    return dec._v2c_kernel, dec._msg_slot, dec._c2v_code, dec._tail_max_active


def test_auto_is_fast_in_throughput_flood_fill() -> None:
    assert _settings(_decoder(perf="throughput")) == ("vtile", True, True, 64)


@pytest.mark.parametrize(
    "kw",
    [{"perf": "default"}, {"perf": "throughput", "scheduling": "layered", "layered_k_iters": 2}],
    ids=["perf_default", "layered"],
)
def test_auto_is_generic_elsewhere(kw: dict) -> None:
    assert _settings(_decoder(**kw)) == ("btile", False, False, 0)


def test_explicit_values_are_kept() -> None:
    assert _settings(_decoder(perf="throughput", **LEGACY)) == ("btile", False, False, 0)
    # An explicit btile kernel keeps full messages, which code messages would need vtile for.
    dec = _decoder(perf="throughput", v2c_kernel="btile")
    assert _settings(dec) == ("btile", True, False, 64)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_defaults_match_previous_defaults(dtype: str) -> None:
    H, p = _code()
    syn = _syndromes(H, p, 200, seed=5)
    new = _decoder(perf="throughput", data_type=dtype).decode(syn)
    old = _decoder(perf="throughput", data_type=dtype, **LEGACY).decode(syn)
    keys = [k for k in new if isinstance(new[k], torch.Tensor)]
    assert_bit_identical(new, old, keys=keys)


def test_adapter_backend_config_defaults() -> None:
    from pelagos import RelayDecoder

    H, p = _code()
    msl = {"error_priors": p, "gamma0": 0.1}
    relay = {"pre_iter": 20, "num_sets": 12, "set_max_iter": 20, "stop_nconv": 5}
    fast = RelayDecoder(H, msl_config=msl, relay_config=relay, data_type="float32")
    assert _settings(fast._dec) == ("vtile", True, True, 64)
    legacy = RelayDecoder(
        H, msl_config=msl, relay_config=relay, data_type="float32", backend_config=dict(LEGACY)
    )
    assert _settings(legacy._dec) == ("btile", False, False, 0)
