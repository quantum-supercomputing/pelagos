# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Messages stored by active-list slot (msg_layout="slot") give the same outputs as by lane."""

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


def _relay(layout: str, B: int, v2c: str = "btile", tail: int = 0, prior: bool = False) -> dict:
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    dec = RelayBPDecoder(
        H_csr=H, error_priors=p, pre_iter=20, num_sets=12, set_max_iter=20, stop_nconv=5,
        algo="relay", perf="throughput", seed=3, v2c_kernel=v2c, tail_max_active=tail,
        msg_layout=layout,
    )  # fmt: skip
    syn = _syndromes(H, p, B, seed=B)
    kwargs = {}
    if prior:
        rng = np.random.default_rng(11)
        llr = np.log((1 - p) / p)[None, :] * rng.uniform(0.7, 1.3, (B, H.shape[1]))
        kwargs["prior_llr"] = torch.from_numpy(llr).float().cuda()
    return _tensors(dec.decode(syn, **kwargs))


@pytest.mark.parametrize("B", [1, 37, 256])
@pytest.mark.parametrize("v2c", ["btile", "vtile"])
def test_relay_identical_lane_vs_slot(B: int, v2c: str) -> None:
    """Plain relay outputs are bitwise equal for msg_layout lane and slot."""
    assert_bit_identical(_relay("lane", B, v2c), _relay("slot", B, v2c))


def test_relay_identical_lane_vs_slot_with_tail() -> None:
    """With tail configs active, slot layout still matches lane layout."""
    assert_bit_identical(_relay("lane", 256, "vtile", 8), _relay("slot", 256, "vtile", 8))


def test_relay_identical_lane_vs_slot_per_shot_prior() -> None:
    """Per-shot [B, V] priors give bitwise equal outputs in both layouts."""
    assert_bit_identical(
        _relay("lane", 64, "vtile", prior=True), _relay("slot", 64, "vtile", prior=True)
    )


def test_msg_layout_validation() -> None:
    """Unknown layouts, and slot layout with layered scheduling, raise ValueError."""
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    with pytest.raises(ValueError, match="msg_layout"):
        RelayBPDecoder(H_csr=H, error_priors=p, algo="relay", perf="throughput", msg_layout="x")
    with pytest.raises(ValueError, match="msg_layout"):
        RelayBPDecoder(
            H_csr=H, error_priors=p, algo="relay", perf="throughput", msg_layout="slot",
            scheduling="layered", layered_k_iters=2,
        )  # fmt: skip
