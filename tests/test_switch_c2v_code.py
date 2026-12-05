# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Check-to-variable messages stored as codes (c2v_msg="code") give the same outputs as full."""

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
    H[5, :] = 0
    H[5, 17] = 1  # a degree-1 check
    return csr_matrix(H), np.full(180, 0.03)


def _syndromes(H: csr_matrix, p: np.ndarray, B: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    e = (rng.random((B, H.shape[1])) < p).astype(np.uint8)
    return torch.from_numpy(((H @ e.T) % 2).T.astype(np.uint8)).cuda()


def _tensors(out: dict) -> dict:
    return {k: v for k, v in out.items() if isinstance(v, torch.Tensor)}


def _relay(msg: str, B: int, layout: str = "slot", dtype: str = "float32", **kw) -> dict:
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    dec = RelayBPDecoder(
        H_csr=H, error_priors=p, pre_iter=20, num_sets=12, set_max_iter=20, stop_nconv=5,
        algo="relay", perf="throughput", seed=3, v2c_kernel="vtile", msg_layout=layout,
        c2v_msg=msg, data_type=dtype, **kw,
    )  # fmt: skip
    return _tensors(dec.decode(_syndromes(H, p, B, seed=B)))


@pytest.mark.parametrize("layout", ["lane", "slot"])
@pytest.mark.parametrize("B", [37, 256])
def test_code_matches_full(layout: str, B: int) -> None:
    """fp32 relay outputs are bitwise equal for c2v_msg full and code."""
    assert_bit_identical(_relay("full", B, layout), _relay("code", B, layout))


@pytest.mark.parametrize("dtype", ["float16", "float64"])
def test_code_matches_full_dtypes(dtype: str) -> None:
    """fp16 and fp64 storage give bitwise equal outputs for full and code."""
    assert_bit_identical(_relay("full", 64, dtype=dtype), _relay("code", 64, dtype=dtype))


@pytest.mark.parametrize(
    "kw",
    [
        {"normalized_min_sum_alpha": 0.8},
        {"normalized_min_sum_alpha": 0.0},
        {"offset_min_sum_beta": 0.3},
    ],
)
def test_code_matches_full_min_sum_variants(kw: dict) -> None:
    """Normalized (fixed and ramped alpha) and offset min-sum give equal outputs."""
    assert_bit_identical(_relay("full", 64, **kw), _relay("code", 64, **kw))


def test_code_matches_full_with_tail_and_interval() -> None:
    """Tail configs and done_check_interval combine with code messages bit-identically."""
    kw = {"tail_max_active": 8, "done_check_interval": 4}
    assert_bit_identical(_relay("full", 128, **kw), _relay("code", 128, **kw))


def test_c2v_msg_validation() -> None:
    """Unknown values, and code messages with the btile v2c kernel, raise ValueError."""
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    with pytest.raises(ValueError, match="c2v_msg"):
        RelayBPDecoder(H_csr=H, error_priors=p, algo="relay", perf="throughput", c2v_msg="x")
    with pytest.raises(ValueError, match="c2v_msg"):
        RelayBPDecoder(
            H_csr=H, error_priors=p, algo="relay", perf="throughput", c2v_msg="code",
            v2c_kernel="btile",
        )  # fmt: skip
