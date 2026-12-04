# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""The small-active-count kernel configs (tail_max_active) leave decoder outputs unchanged."""

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")
from scipy.sparse import csr_matrix  # noqa: E402

from pelagos.bench.equivalence import assert_bit_identical  # noqa: E402
from pelagos.kernels import c2v_min_sum_btile_kernel  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available (Triton requires a GPU)"
)


def test_c2v_btile_block_size_invariant() -> None:
    """nu is bitwise equal for every BLOCK_SIZE and BTILE on rows with up to 300 edges."""
    rng = np.random.default_rng(0)
    C, B, n_active = 40, 50, 33
    deg = rng.integers(1, 301, C)
    chk_ptr = np.zeros(C + 1, np.int32)
    chk_ptr[1:] = np.cumsum(deg)
    E = int(chk_ptr[-1])
    dev = "cuda"
    muT = torch.from_numpy(rng.normal(0, 3, (E, B))).float().to(dev)
    muT[rng.integers(0, E, 50), rng.integers(0, B, 50)] = 0.0
    syn = torch.from_numpy(rng.integers(0, 2, (B, C)).astype(np.uint8)).to(dev)
    chk_edges = torch.from_numpy(rng.permutation(E).astype(np.int32)).to(dev)
    active = torch.ones(B, dtype=torch.uint8, device=dev)
    active_idx = torch.from_numpy(np.sort(rng.choice(B, n_active, replace=False))).int().to(dev)
    dummy = torch.zeros(1, 1, device=dev)
    ref = None
    for block, btile in [(1, 64), (8, 64), (64, 16), (256, 4), (256, 16)]:
        nuT = torch.zeros(E, B, device=dev)
        grid = (C, (n_active + btile - 1) // btile)
        c2v_min_sum_btile_kernel[grid](
            muT, nuT, torch.from_numpy(chk_ptr).to(dev), chk_edges, syn, active_idx, active,
            B, n_active, C, E, 0.0, 0.0, False, False, 1, block, btile, 0, 0,
            torch.zeros(E, dtype=torch.int32, device=dev), dummy, 1, False,
        )  # fmt: skip
        torch.cuda.synchronize()
        if ref is None:
            ref = nuT
        assert torch.equal(nuT, ref), (block, btile)


def _code(seed: int = 7) -> tuple[csr_matrix, np.ndarray]:
    rng = np.random.default_rng(seed)
    H = np.zeros((60, 180), dtype=np.uint8)
    for v in range(180):
        H[rng.choice(60, 6, replace=False), v] = 1
    return csr_matrix(H), np.full(180, 0.03)


def _decode(tail: int, v2c_kernel: str, B: int = 128) -> dict:
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    rng = np.random.default_rng(B)
    e = (rng.random((B, H.shape[1])) < p).astype(np.uint8)
    syn = torch.from_numpy(((H @ e.T) % 2).T.astype(np.uint8)).cuda()
    dec = RelayBPDecoder(
        H_csr=H, error_priors=p, pre_iter=20, num_sets=12, set_max_iter=20, stop_nconv=5,
        algo="relay", perf="throughput", seed=3, v2c_kernel=v2c_kernel, tail_max_active=tail,
    )  # fmt: skip
    out = dec.decode(syn)
    return {k: v for k, v in out.items() if isinstance(v, torch.Tensor)}


@pytest.mark.parametrize("v2c_kernel", ["btile", "vtile"])
@pytest.mark.parametrize("tail", [8, 128])
def test_decode_identical_with_tail_config(v2c_kernel: str, tail: int) -> None:
    """Decoding with tail configs (always, or switching mid-decode) equals decoding without."""
    assert_bit_identical(_decode(0, v2c_kernel), _decode(tail, v2c_kernel))


def test_tail_rejects_negative() -> None:
    """A negative tail_max_active raises ValueError."""
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    with pytest.raises(ValueError, match="tail_max_active"):
        RelayBPDecoder(H_csr=H, error_priors=p, algo="relay", perf="throughput", tail_max_active=-1)


def _decoder(tail: int):
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    return RelayBPDecoder(
        H_csr=H, error_priors=p, pre_iter=10, num_sets=4, set_max_iter=10, stop_nconv=2,
        algo="relay", perf="throughput", seed=3, v2c_kernel="vtile", tail_max_active=tail,
    ), H, p  # fmt: skip


def _syn(H, p, B: int) -> torch.Tensor:
    rng = np.random.default_rng(B)
    e = (rng.random((B, H.shape[1])) < p).astype(np.uint8)
    return torch.from_numpy(((H @ e.T) % 2).T.astype(np.uint8)).cuda()


def test_tail_c2v_keeps_main_block_size() -> None:
    """The tail c2v config uses the main config's BLOCK_SIZE (same row partition)."""
    dec, H, p = _decoder(16)
    dec.decode(_syn(H, p, 128))
    assert dec._rc_c2v_tail is not None
    assert dec._rc_c2v_tail[0] == dec._rc_c2v_block


def test_tail_configs_reset_between_calls() -> None:
    """A later decode whose batch is not larger than tail_max_active uses no tail configs."""
    dec, H, p = _decoder(64)
    dec.decode(_syn(H, p, 128))
    assert dec._rc_c2v_tail is not None
    dec.decode(_syn(H, p, 48))
    assert dec._rc_c2v_tail is None and dec._rc_v2c_vt_tail is None
