# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Batched decoding weights of the Triton relay-BP adapter.

``_decoding_weights`` returns ``errors[i] @ log_prior_ratios`` for every row, equal to the
per-row ``np.dot`` in float64 up to rounding, for any block size, on the CPU and on the GPU.
``RelayDecoder.decode_detailed_batch_from_syndromes`` reports these weights as
``decoding_quality`` for solved shots and ``inf`` for unsolved shots. No test launches a
kernel, so the CPU cases run without a GPU.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")

from pelagos.adapter import RelayDecoder, _decoding_weights  # noqa: E402

B, V, K = 37, 501, 9
RTOL = 1e-13
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _data(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return ([B, V] int8 decodings with K ones per row, [V] float64 weights)."""
    rng = np.random.default_rng(seed)
    bits = np.zeros((B, V), dtype=np.int8)
    for i in range(B):
        bits[i, rng.choice(V, size=K, replace=False)] = 1
    bits[0] = 0  # one all-zero row
    return bits, rng.uniform(0.5, 12.0, V)


def _per_row(bits: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.array([np.dot(bits[i].astype(np.float64), w) for i in range(len(bits))])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block_bytes", [1, 8 * V * 5, 8 * V * B, 1 << 30])
def test_decoding_weights_match_per_row_dot(device: str, block_bytes: int) -> None:
    """Weights equal the per-row float64 dot product within RTOL for every block size."""
    bits, w = _data()
    got = _decoding_weights(torch.from_numpy(bits).to(device), w, block_bytes=block_bytes)
    assert got.dtype == np.float64 and got.shape == (B,)
    np.testing.assert_allclose(got, _per_row(bits, w), rtol=RTOL, atol=0.0)
    assert got[0] == 0.0


def test_decoding_weights_empty_batch() -> None:
    """An empty batch gives an empty array."""
    got = _decoding_weights(torch.zeros((0, V), dtype=torch.int8), np.ones(V))
    assert got.shape == (0,)


@pytest.mark.parametrize("device", DEVICES)
def test_decode_detailed_batch_reports_weights(device: str) -> None:
    """decoding_quality is the weight for solved shots and inf for unsolved ones."""
    bits, w = _data(seed=1)
    found = np.arange(B) % 3  # 0 for every third shot
    out = {
        "errors": torch.from_numpy(bits).to(device),
        "iterations": torch.full((B,), 7, dtype=torch.int32, device=device),
        "found_count": torch.from_numpy(found.astype(np.int32)).to(device),
    }
    fake = SimpleNamespace(
        _decode_inner=lambda S: out,
        _dec=SimpleNamespace(pre_iter=7),
        log_prior_ratios=lambda: w,
    )
    res = RelayDecoder.decode_detailed_batch_from_syndromes(fake, np.zeros((B, 3), np.uint8))
    dq = np.array([r.decoding_quality for r in res])
    solved = found > 0
    assert np.all(np.isinf(dq[~solved]))
    np.testing.assert_allclose(dq[solved], _per_row(bits, w)[solved], rtol=RTOL, atol=0.0)
    np.testing.assert_array_equal(np.stack([r.decoding for r in res]), bits)
    assert [r.success for r in res] == solved.tolist()
    assert [r.found_count for r in res] == found.tolist()
