# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Reading the all-done flag every N iterations leaves decoder outputs unchanged."""

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")
from scipy.sparse import csr_matrix  # noqa: E402

from pelagos.bench.equivalence import assert_bit_identical  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available (Triton requires a GPU)"
)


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


def _tensors(out: dict) -> dict:
    return {k: v for k, v in out.items() if isinstance(v, torch.Tensor)}


def _relay(n: int, B: int) -> dict:
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    dec = RelayBPDecoder(
        H_csr=H, error_priors=p, pre_iter=20, num_sets=12, set_max_iter=20, stop_nconv=5,
        algo="relay", perf="throughput", seed=3, done_check_interval=n,
    )  # fmt: skip
    return _tensors(dec.decode(_syndromes(H, p, B, seed=B)))


@pytest.mark.parametrize("n", [4, 7])
@pytest.mark.parametrize("B", [1, 37, 256])
def test_relay_identical_across_done_check_interval(n: int, B: int) -> None:
    """Plain relay outputs are bitwise equal for done_check_interval 1 and n."""
    assert_bit_identical(_relay(1, B), _relay(n, B))


def test_done_check_interval_rejects_zero() -> None:
    """done_check_interval below 1 raises ValueError."""
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    with pytest.raises(ValueError, match="done_check_interval"):
        RelayBPDecoder(
            H_csr=H, error_priors=p, algo="relay", perf="throughput", done_check_interval=0
        )


def test_done_check_interval_default_is_64() -> None:
    """RelayBPDecoder and the adapter default to done_check_interval=64."""
    from pelagos.adapter import RelayDecoder
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    dec = RelayBPDecoder(H_csr=H, error_priors=p, algo="relay", perf="throughput")
    assert dec._done_check_interval == 64
    ad = RelayDecoder(
        H,
        msl_config={"error_priors": p, "gamma0": 0.1},
        relay_config={"pre_iter": 5, "num_sets": 2, "set_max_iter": 5, "stop_nconv": 1},
        data_type="float32",
        backend_config={"perf": "throughput"},
    )
    assert ad._dec._done_check_interval == 64
