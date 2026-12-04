# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Running parity, select and freeze on a second stream (overlap_select) leaves outputs unchanged."""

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


def _relay(overlap: bool, B: int, **kw) -> dict:
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    dec = RelayBPDecoder(
        H_csr=H, error_priors=p, pre_iter=30, num_sets=12, set_max_iter=30, stop_nconv=5,
        algo="relay", perf="throughput", seed=3, v2c_kernel="vtile", done_check_interval=4,
        overlap_select=overlap, normalized_min_sum_alpha=0.0, **kw,
    )  # fmt: skip
    return _tensors(dec.decode(_syndromes(H, p, B, seed=B)))


@pytest.mark.parametrize("layout", ["lane", "slot"])
@pytest.mark.parametrize("B", [1, 37, 256])
def test_overlap_identical(layout: str, B: int) -> None:
    """Relay outputs (ramped alpha) are bitwise equal with and without the overlap."""
    assert_bit_identical(_relay(False, B, msg_layout=layout), _relay(True, B, msg_layout=layout))


def test_overlap_identical_all_switches() -> None:
    """The overlap combines with tail, code messages, fp16 mu and recompaction."""
    kw = {"msg_layout": "slot", "c2v_msg": "code", "tail_max_active": 16, "recompact_frac": 0.5}
    assert_bit_identical(_relay(False, 256, **kw), _relay(True, 256, **kw))
    kw["mu_dtype"] = "float16"
    assert_bit_identical(_relay(False, 256, **kw), _relay(True, 256, **kw))


def test_overlap_validation() -> None:
    """The overlap with sparse parity or layered scheduling raises ValueError."""
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    with pytest.raises(ValueError, match="overlap_select"):
        RelayBPDecoder(
            H_csr=H, error_priors=p, algo="relay", perf="throughput", v2c_kernel="vtile",
            parity="sparse", overlap_select=True,
        )  # fmt: skip
