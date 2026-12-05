# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Removed decoder options are rejected instead of being ignored."""

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")
from scipy.sparse import csr_matrix  # noqa: E402

REMOVED_KWARGS = [
    {"perf": "throughput"},
    {"perf": "default"},
    {"scheduling": "flood-fill"},
    {"scheduling": "layered", "layered_k_iters": 2},
    {"layered_block_policy": "color"},
]


def _code() -> tuple[csr_matrix, np.ndarray]:
    rng = np.random.default_rng(7)
    H = np.zeros((20, 60), dtype=np.uint8)
    for v in range(60):
        H[rng.choice(20, 3, replace=False), v] = 1
    return csr_matrix(H), np.full(60, 0.03)


@pytest.mark.parametrize("kw", REMOVED_KWARGS, ids=lambda kw: "-".join(map(str, kw.items())))
def test_decoder_rejects_removed_kwargs(kw: dict) -> None:
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    with pytest.raises(TypeError):
        RelayBPDecoder(H_csr=H, error_priors=p, algo="relay", **kw)


@pytest.mark.parametrize("kw", REMOVED_KWARGS, ids=lambda kw: "-".join(map(str, kw.items())))
def test_adapter_rejects_removed_backend_keys(kw: dict) -> None:
    from pelagos import RelayDecoder

    H, p = _code()
    with pytest.raises(ValueError, match="were removed"):
        RelayDecoder(
            H,
            msl_config={"error_priors": p, "gamma0": 0.1},
            relay_config={"pre_iter": 5, "num_sets": 2, "set_max_iter": 5, "stop_nconv": 1},
            data_type="float32",
            backend_config=dict(kw),
        )
