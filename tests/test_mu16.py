# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Variable-to-check messages stored in fp16 (mu_dtype="float16") with fp32 arithmetic."""

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")
from scipy.sparse import csr_matrix  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available (Triton requires a GPU)"
)

BEST = {"v2c_kernel": "vtile", "msg_layout": "slot", "c2v_msg": "code"}


def _code(seed: int = 7) -> tuple[csr_matrix, np.ndarray]:
    rng = np.random.default_rng(seed)
    H = np.zeros((60, 180), dtype=np.uint8)
    for v in range(180):
        H[rng.choice(60, 6, replace=False), v] = 1
    return csr_matrix(H), np.full(180, 0.04)


def _decoder(**kw):
    from pelagos.decoder import RelayBPDecoder

    H, p = _code()
    dec = RelayBPDecoder(
        H_csr=H, error_priors=p, pre_iter=30, num_sets=12, set_max_iter=30, stop_nconv=5,
        algo="relay", seed=3, **{**BEST, **kw},
    )  # fmt: skip
    return dec, H, p


def _syndromes(H: csr_matrix, p: np.ndarray, B: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    e = (rng.random((B, H.shape[1])) < p).astype(np.uint8)
    return torch.from_numpy(((H @ e.T) % 2).T.astype(np.uint8)).cuda()


def test_mu16_buffer_is_fp16_and_outputs_match_layout() -> None:
    """The mu buffer is fp16; outputs have the fp32 run's keys, shapes and dtypes."""
    ref, H, p = _decoder()
    dec, _, _ = _decoder(mu_dtype="float16")
    syn = _syndromes(H, p, 256, seed=1)
    a, b = ref.decode(syn), dec.decode(syn)
    assert dec._allocate_device_tensors(256, dec.device_ids[0])["muT"].dtype == torch.float16
    ta = {k: v for k, v in a.items() if isinstance(v, torch.Tensor)}
    tb = {k: v for k, v in b.items() if isinstance(v, torch.Tensor)}
    assert set(ta) == set(tb)
    assert all(ta[k].shape == tb[k].shape and ta[k].dtype == tb[k].dtype for k in ta)


def test_mu16_convergence_close_to_fp32() -> None:
    """On a small noisy code, the fp16-mu convergence rate is within 3 points of fp32."""
    ref, H, p = _decoder()
    dec, _, _ = _decoder(mu_dtype="float16")
    syn = _syndromes(H, p, 512, seed=2)
    a, b = ref.decode(syn), dec.decode(syn)
    conv_a = (a["found_count"] > 0).float().mean().item()
    conv_b = (b["found_count"] > 0).float().mean().item()
    assert abs(conv_a - conv_b) <= 0.03


def test_mu16_validation() -> None:
    """Unknown values, fp16 mu without code messages, or with non-fp32 storage raise ValueError."""
    with pytest.raises(ValueError, match="mu_dtype"):
        _decoder(mu_dtype="x")
    with pytest.raises(ValueError, match="mu_dtype"):
        _decoder(mu_dtype="float16", c2v_msg="full")
    with pytest.raises(ValueError, match="mu_dtype"):
        _decoder(mu_dtype="float16", data_type="float64")


def test_mu16_messages_stay_finite() -> None:
    """With fp16 mu storage no stored message becomes inf or NaN, even when fp32 mu exceeds 65504.

    sum_nu=False, so the messages are stored in muT (with sum_nu they are rebuilt, with the
    same saturation, and test_sum_nu checks those outputs against this path).
    """
    dec, H, p = _decoder(mu_dtype="float16", sum_nu=False)
    syn = _syndromes(H, p, 512, seed=2)
    dec.decode(syn)
    mu = dec._device_tensors_per_gpu[dec.device_ids[0]][512]["muT"]
    post = dec._device_tensors_per_gpu[dec.device_ids[0]][512]["posterior_ratios"]
    assert torch.isfinite(mu).all() and torch.isfinite(post).all()
