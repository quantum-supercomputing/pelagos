"""Refill as the default execution mode (refill=None, "auto")."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
stim = pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
pytest.importorskip("beliefmatching", reason="install the 'stim' extra")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from scipy.sparse import csr_matrix  # noqa: E402

from pelagos.decoder import RelayBPDecoder  # noqa: E402
from pelagos.stim.sinter.check_matrices import CheckMatrices  # noqa: E402

_KW = dict(algo="relay", pre_iter=40, num_sets=10, set_max_iter=40, gamma0=0.125, stop_nconv=1, seed=0)


def _problem():
    [path] = (Path(__file__).parent / "testdata/bicycle_bivariate").glob(
        "*bicycle_bivariate_18_4_3_memory_X,*error_rate=0.005,*")
    circuit = stim.Circuit(gzip.decompress(path.read_bytes()).decode())
    dem = circuit.detector_error_model()
    cm = CheckMatrices.from_dem(dem)
    det = dem.compile_sampler(seed=0).sample(1500)[0].astype(np.uint8)
    return csr_matrix(cm.check_matrix, dtype=np.uint8), cm.error_priors, torch.from_numpy(det).cuda()


def _outputs(dec, syn, **kw):
    out = dec.decode(syn, **kw)
    return {k: v.cpu() for k, v in out.items() if k in ("errors", "found_count", "iterations", "weights")}


def test_default_is_auto_refill_with_aligned_slots():
    H, p, _ = _problem()
    dec = RelayBPDecoder(H_csr=H, error_priors=p, **_KW)
    assert dec.refill is True
    assert dec.refill_slots % 64 == 0 and 64 <= dec.refill_slots <= 2048
    assert dec.refill_slots * dec.E <= 2**31 - 1


def test_auto_refill_outputs_equal_refill_off():
    H, p, syn = _problem()
    auto = _outputs(RelayBPDecoder(H_csr=H, error_priors=p, refill_slots=256, **_KW), syn)
    off = _outputs(RelayBPDecoder(H_csr=H, error_priors=p, refill=False, **_KW), syn)
    # Corrections, found counts and iterations are identical. weights can differ in the last
    # float32 bits: the select kernel's tuned config depends on the batch shape and sets the
    # summation order of the weight (as documented for the select tuning in #10).
    for k in ("errors", "found_count", "iterations"):
        assert torch.equal(auto[k], off[k]), k
    torch.testing.assert_close(auto["weights"], off["weights"], rtol=1e-6, atol=0.0)


def test_auto_falls_back_for_unsupported_decode_options_and_true_raises():
    H, p, syn = _problem()
    auto = RelayBPDecoder(H_csr=H, error_priors=p, **_KW)
    off = RelayBPDecoder(H_csr=H, error_priors=p, refill=False, **_KW)
    a = _outputs(auto, syn[:64], return_last_posterior=True)
    b = _outputs(off, syn[:64], return_last_posterior=True)
    assert all(torch.equal(a[k], b[k]) for k in b)  # both run the static path here
    strict = RelayBPDecoder(H_csr=H, error_priors=p, refill=True, **_KW)
    with pytest.raises(ValueError, match="return_last_posterior"):
        strict.decode(syn[:64], return_last_posterior=True)


def test_auto_is_off_for_unsupported_constructor_options():
    H, p, _ = _problem()
    assert RelayBPDecoder(H_csr=H, error_priors=p, **{**_KW, "algo": "plain"}).refill is False
    with pytest.raises(ValueError, match="algo"):
        RelayBPDecoder(H_csr=H, error_priors=p, refill=True, **{**_KW, "algo": "plain"})


def test_explicit_refill_slots_are_kept():
    H, p, _ = _problem()
    assert RelayBPDecoder(H_csr=H, error_priors=p, refill_slots=1000, **_KW).refill_slots == 1000


def test_relay_decoder_keeps_the_refill_defaults():
    """RelayDecoder without refill options uses RelayBPDecoder's defaults (auto refill and the
    derived slot count); explicit values in backend_config are kept."""
    from pelagos import RelayDecoder

    H, p, _ = _problem()

    def adapter(**backend):
        return RelayDecoder(
            H, msl_config={"error_priors": p, "gamma0": 0.125},
            relay_config={k: v for k, v in _KW.items() if k not in ("algo", "gamma0")},
            backend_config={"device": [0], "data_type": "float32", **backend},
        )._dec  # fmt: skip

    direct = RelayBPDecoder(H_csr=H, error_priors=p, **_KW)
    dec = adapter()
    assert dec.refill is True
    assert dec.refill_slots == direct.refill_slots
    assert adapter(refill=False).refill is False
    assert adapter(refill_slots=128).refill_slots == 128
    # Auto refill falls back for an unsupported setting instead of raising.
    assert adapter(recompact_frac=0.5).refill is False
