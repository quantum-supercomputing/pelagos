# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Shrinking the active list inside a leg (recompact_frac) leaves decoder outputs unchanged."""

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
    return csr_matrix(H), np.full(180, 0.04)


def _syndromes(H: csr_matrix, p: np.ndarray, B: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    e = (rng.random((B, H.shape[1])) < p).astype(np.uint8)
    return torch.from_numpy(((H @ e.T) % 2).T.astype(np.uint8)).cuda()


def _tensors(out: dict) -> dict:
    return {k: v for k, v in out.items() if isinstance(v, torch.Tensor)}


def _relay(frac: float, B: int, **kw) -> dict:
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    dec = RelayBPDecoder(
        H_csr=H, error_priors=p, pre_iter=30, num_sets=12, set_max_iter=30, stop_nconv=5,
        algo="relay", perf="throughput", seed=3, v2c_kernel="vtile", done_check_interval=2,
        recompact_frac=frac, **kw,
    )  # fmt: skip
    return _tensors(dec.decode(_syndromes(H, p, B, seed=B)))


@pytest.mark.parametrize("layout", ["lane", "slot"])
@pytest.mark.parametrize("B", [37, 256])
def test_recompact_identical(layout: str, B: int) -> None:
    """Relay outputs are bitwise equal with and without in-leg recompaction."""
    assert_bit_identical(_relay(0.0, B, msg_layout=layout), _relay(0.75, B, msg_layout=layout))


def test_recompact_identical_code_and_tail() -> None:
    """Recompaction combines with code messages and tail configs bit-identically."""
    kw = {"msg_layout": "slot", "c2v_msg": "code", "tail_max_active": 16}
    assert_bit_identical(_relay(0.0, 256, **kw), _relay(0.5, 256, **kw))


def test_recompact_frac_validation() -> None:
    """recompact_frac outside [0, 1) raises ValueError."""
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError, match="recompact_frac"):
            RelayBPDecoder(
                H_csr=H, error_priors=p, algo="relay", perf="throughput", recompact_frac=bad
            )
