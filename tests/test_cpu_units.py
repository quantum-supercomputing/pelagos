# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""CPU-only unit tests: input validation, priors, bit packing, DEM conversion.

These run on GitHub-hosted runners, which have no GPU. The numerical decoder
tests live in test_smoke.py and test_triton_against_rust.py and need a GPU.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")

from pelagos.utils import (  # noqa: E402
    bitpack_errors,
    bitunpack_errors,
    compute_log_prior_ratios,
    validate_csr_matrix,
    validate_error_priors,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CIRCUIT_DIR = REPO_ROOT / "tests" / "testdata" / "bicycle_bivariate"
TUTORIALS_DIR = REPO_ROOT / "tutorials"


# --- priors ------------------------------------------------------------------


def test_log_prior_ratios_match_formula():
    p = np.array([0.001, 0.01, 0.1, 0.3])
    llr = compute_log_prior_ratios(p)
    np.testing.assert_array_equal(llr, np.log((1 - p) / p))
    assert llr.dtype == np.float64


def test_log_prior_ratios_keep_float64_precision():
    """float64 priors produce float64 log-ratios, with no rounding step."""
    p = np.array([0.002, 0.003, 0.005], dtype=np.float64)
    llr = compute_log_prior_ratios(p)
    exact = np.log((1 - p) / p)
    error = np.abs(llr - exact).max()
    resolution = np.spacing(exact).max()
    # Any rounding step shows up here: a float32 round-trip is ~1e-7, eight
    # orders of magnitude above the float64 spacing of these values.
    assert error <= resolution
    assert llr.dtype == np.float64


def test_log_prior_ratios_preserve_float32_input():
    """float32 priors produce float32 log-ratios."""
    llr = compute_log_prior_ratios(np.array([0.002, 0.003], dtype=np.float32))
    assert llr.dtype == np.float32


def test_log_prior_ratios_are_finite_for_zero_prior():
    llr = compute_log_prior_ratios(np.array([0.0, 0.05]))
    assert np.all(np.isfinite(llr))
    assert llr[0] > llr[1]


def test_validate_error_priors_passes_valid_priors_through():
    p = np.array([0.001, 0.2, 0.45])
    np.testing.assert_array_equal(validate_error_priors(p), p)


def test_validate_error_priors_rejects_2d_input():
    with pytest.raises(ValueError, match="1D"):
        validate_error_priors(np.full((2, 3), 0.01))


# --- check matrix validation --------------------------------------------------


def test_validate_csr_matrix_accepts_other_sparse_formats():
    H = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    assert validate_csr_matrix(csr_matrix(H))
    assert validate_csr_matrix(csc_matrix(H))


@pytest.mark.parametrize(
    "H, message",
    [
        (np.array([[1, 0], [0, 1]]), "scipy.sparse"),
        (csr_matrix((0, 3), dtype=np.uint8), "empty"),
        (csr_matrix((2, 3), dtype=np.uint8), "zero non-zero"),
    ],
)
def test_validate_csr_matrix_rejects_bad_input(H, message):
    with pytest.raises(ValueError, match=message):
        validate_csr_matrix(H)


# --- bit packing --------------------------------------------------------------


@pytest.mark.parametrize("V", [1, 31, 32, 33, 100])
def test_bitpack_roundtrip(V):
    rng = np.random.default_rng(V)
    errors = torch.from_numpy(rng.integers(0, 2, size=(4, V), dtype=np.uint8))
    packed = bitpack_errors(errors)
    assert packed.shape == (4, (V + 31) // 32)
    assert torch.equal(bitunpack_errors(packed, V), errors)


# --- stim DEM -> check matrices ----------------------------------------------


def test_check_matrices_reproduce_sampled_syndromes_and_observables():
    stim = pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
    pytest.importorskip("beliefmatching", reason="install the 'stim' extra")
    from pelagos.stim.sinter.check_matrices import CheckMatrices

    dem = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=3,
        after_clifford_depolarization=0.001,
    ).detector_error_model(decompose_errors=False)
    cm = CheckMatrices.from_dem(dem)
    H, O = cm.check_matrix.tocsr(), cm.observables_matrix.tocsr()

    # Every mechanism has a non-zero prior, so none are pruned and columns line up with the DEM.
    assert H.shape == (dem.num_detectors, dem.num_errors)
    assert O.shape == (dem.num_observables, dem.num_errors)
    assert np.all((cm.error_priors > 0) & (cm.error_priors < 0.5))

    det, obs, err = dem.compile_sampler(seed=0).sample(200, return_errors=True)
    e = err.astype(np.uint8).T
    np.testing.assert_array_equal(((H @ e) % 2).T.astype(bool), det)
    np.testing.assert_array_equal(((O @ e) % 2).T.astype(bool), obs)


def _load_check_matrices_class():
    pytest.importorskip("beliefmatching", reason="install the 'stim' extra")
    from pelagos.stim.sinter.check_matrices import CheckMatrices

    return CheckMatrices


def test_prune_decided_errors_biases_use_their_own_matrix():
    CheckMatrices = _load_check_matrices_class()
    from scipy.sparse import csc_matrix

    # e0 -> D0, e1 (always) -> D0 D1 L0, e2 -> D1, e3 (always) -> D1 L1, e4 (never) -> D0.
    H = csc_matrix(np.array([[1, 1, 0, 0, 1], [0, 1, 1, 1, 0]], dtype=np.uint8))
    O = csc_matrix(np.array([[0, 1, 0, 0, 0], [0, 0, 0, 1, 0]], dtype=np.uint8))
    priors = np.array([0.01, 1.0, 0.01, 1.0, 0.0])

    out = CheckMatrices(H, O, priors).prune_decided_errors(threshold=0.0)

    assert out.syndrome_bias.shape == (2,) and out.observables_bias.shape == (2,)
    assert out.syndrome_bias.dtype == np.uint8 and out.observables_bias.dtype == np.uint8
    np.testing.assert_array_equal(out.syndrome_bias, [1, 0])
    np.testing.assert_array_equal(out.observables_bias, [1, 1])
    np.testing.assert_array_equal(out.error_priors, [0.01, 0.01])
    np.testing.assert_array_equal(out.check_matrix.toarray(), [[1, 0], [0, 1]])
    np.testing.assert_array_equal(out.observables_matrix.toarray(), [[0, 0], [0, 0]])


def test_prune_decided_errors_without_certain_mechanisms_has_no_bias():
    CheckMatrices = _load_check_matrices_class()
    from scipy.sparse import csc_matrix

    H = csc_matrix(np.array([[1, 0], [1, 1]], dtype=np.uint8))
    O = csc_matrix(np.array([[1, 0]], dtype=np.uint8))
    out = CheckMatrices(H, O, np.array([0.1, 0.2])).prune_decided_errors()
    assert out.syndrome_bias is None and out.observables_bias is None
    assert out.check_matrix.shape == (2, 2)


def test_from_dem_biases_reproduce_sampled_shots():
    stim = pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
    CheckMatrices = _load_check_matrices_class()

    # Qubit 0 always flips (D0, L0); qubit 1 flips with p = 0.1 (D1, L1).
    circuit = stim.Circuit(
        """
        R 0 1
        X_ERROR(1) 0
        X_ERROR(0.1) 1
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
        OBSERVABLE_INCLUDE(1) rec[-1]
        """
    )
    dem = circuit.detector_error_model()
    cm = CheckMatrices.from_dem(dem)
    np.testing.assert_array_equal(cm.syndrome_bias, [1, 0])
    np.testing.assert_array_equal(cm.observables_bias, [1, 0])

    # After removing the always-on flip, only qubit 1's mechanism remains: it is the one
    # kept column, and every sampled shot is explained by it plus the biases.
    assert cm.check_matrix.shape == (2, 1)
    np.testing.assert_array_equal(cm.check_matrix.toarray(), [[0], [1]])
    np.testing.assert_array_equal(cm.observables_matrix.toarray(), [[0], [1]])
    det, obs = circuit.compile_detector_sampler(seed=0).sample(200, separate_observables=True)
    residual_det = det.astype(np.uint8) ^ cm.syndrome_bias
    residual_obs = obs.astype(np.uint8) ^ cm.observables_bias
    np.testing.assert_array_equal(residual_det[:, 0], 0)
    np.testing.assert_array_equal(residual_obs[:, 0], 0)
    np.testing.assert_array_equal(residual_det[:, 1], residual_obs[:, 1])


def test_bundled_circuits_load():
    stim = pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
    paths = sorted(CIRCUIT_DIR.glob("*.stim.gz"))
    assert len(paths) == 24
    for path in paths:
        circuit = stim.Circuit(gzip.decompress(path.read_bytes()).decode())
        assert circuit.num_detectors > 0 and circuit.num_observables > 0, path.name


# --- tutorials ---------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(TUTORIALS_DIR.glob("*.ipynb")), ids=lambda p: p.name)
def test_tutorial_notebook_is_well_formed(path):
    """Notebooks parse, their code compiles, and no saved output is an error."""
    nb = json.loads(path.read_text())
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code_cells, "notebook has no code cells"
    for i, cell in enumerate(code_cells):
        compile("".join(cell["source"]), f"{path.name}[code cell {i}]", "exec")
        errors = [o for o in cell.get("outputs", []) if o["output_type"] == "error"]
        assert not errors, f"{path.name} code cell {i} has a saved error output"


@pytest.mark.parametrize("threshold", [0.5, 0.75, 1.0, -0.1])
def test_prune_decided_errors_rejects_threshold_outside_zero_to_half(threshold):
    # With threshold >= 0.5 the ranges [0, threshold] and [1 - threshold, 1] overlap, so a
    # mechanism could be dropped as never occurring and folded into the biases at once (#17).
    CheckMatrices = _load_check_matrices_class()
    H = csc_matrix(np.array([[1]], dtype=np.uint8))
    O = csc_matrix(np.array([[1]], dtype=np.uint8))
    with pytest.raises(ValueError, match="threshold"):
        CheckMatrices(H, O, np.array([0.5])).prune_decided_errors(threshold=threshold)


def test_from_dem_rejects_threshold_of_one_half():
    stim = pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
    CheckMatrices = _load_check_matrices_class()
    with pytest.raises(ValueError, match="threshold"):
        CheckMatrices.from_dem(stim.DetectorErrorModel("error(0.5) D0 L0"), threshold=0.5)


def test_prune_decided_errors_just_below_one_half_keeps_the_sets_disjoint():
    CheckMatrices = _load_check_matrices_class()
    # e0 is clamped to 0, e1 to 1, e2 (p = 0.5) lies strictly between the two ranges and stays.
    H = csc_matrix(np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8))
    O = csc_matrix(np.array([[0, 1, 1]], dtype=np.uint8))
    out = CheckMatrices(H, O, np.array([0.3, 0.7, 0.5])).prune_decided_errors(threshold=0.49)
    np.testing.assert_array_equal(out.error_priors, [0.5])
    np.testing.assert_array_equal(out.syndrome_bias, [1, 1])
    np.testing.assert_array_equal(out.observables_bias, [1])
    np.testing.assert_array_equal(out.check_matrix.toarray(), [[0], [1]])


def test_from_dem_combines_shared_edge_priors_as_xor():
    # Two independent hyperedges of prior 0.6 decompose onto the same edge D0 D1 L0. The edge
    # flips when exactly one of them fires: 0.6 * 0.4 + 0.4 * 0.6 = 0.48, not 0.6 + 0.6 (#16).
    stim = pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
    CheckMatrices = _load_check_matrices_class()
    dem = stim.DetectorErrorModel("""
        error(0.6) D0 D1 L0 ^ D2
        error(0.6) D0 D1 L0 ^ D3
    """)
    cm = CheckMatrices.from_dem(dem, prune_decided_errors=False)
    np.testing.assert_allclose(cm.error_priors, [0.48, 0.6, 0.6])

    det = dem.compile_sampler(seed=0).sample(100_000)[0]
    assert abs(det[:, 0].mean() - 0.48) < 0.01

    # The shared edge is no longer mistaken for an always-on mechanism.
    pruned = CheckMatrices.from_dem(dem)
    assert pruned.check_matrix.shape[1] == 3
    assert pruned.syndrome_bias is None and pruned.observables_bias is None


def test_from_dem_keeps_single_hyperedge_edge_priors_exact():
    # An edge used by one hyperedge keeps that hyperedge's prior bit for bit, so decomposed
    # DEMs whose edges are not shared get exactly the same matrices as before.
    stim = pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
    CheckMatrices = _load_check_matrices_class()
    from beliefmatching import detector_error_model_to_check_matrices

    dem = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=3,
        after_clifford_depolarization=0.01,
    ).detector_error_model(decompose_errors=True)
    m = detector_error_model_to_check_matrices(dem)
    incidence = m.hyperedge_to_edge_matrix.tocsr()
    single = np.diff(incidence.indptr) == 1
    assert single.any() and not single.all()

    priors = CheckMatrices.from_dem(dem, prune_decided_errors=False).error_priors
    np.testing.assert_array_equal(priors[single], (incidence @ m.priors)[single])
    multi = np.flatnonzero(~single)
    for row in multi:
        p = m.priors[incidence.indices[incidence.indptr[row]:incidence.indptr[row + 1]]]
        np.testing.assert_allclose(priors[row], (1 - np.prod(1 - 2 * p)) / 2, rtol=1e-12)
    assert np.all(priors[multi] < (incidence @ m.priors)[multi])


def test_kept_columns_let_sampled_dem_errors_drive_the_pruned_matrices():
    # #15: callers that sample DEM errors (stim's return_errors=True, as pelagos_benchmark.py
    # does) must restrict them to the kept columns. A pruned mechanism's error bit is then
    # constant (0 for never, 1 for always), so the kept columns reproduce the detectors up to
    # syndrome_bias and the observables up to observables_bias.
    stim = pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
    CheckMatrices = _load_check_matrices_class()
    circuit = stim.Circuit(
        """
        R 0 1 2
        X_ERROR(1) 0
        X_ERROR(0.1) 1
        X_ERROR(0.2) 2
        M 0 1 2
        DETECTOR rec[-3]
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-3]
        OBSERVABLE_INCLUDE(1) rec[-2]
        """
    )
    dem = circuit.detector_error_model()
    cm = CheckMatrices.from_dem(dem)
    assert dem.num_errors == 3 and cm.check_matrix.shape[1] == 2
    np.testing.assert_array_equal(cm.kept_columns, [1, 2])

    det, obs, err = dem.compile_sampler(seed=0).sample(500, return_errors=True)
    e = err[:, cm.kept_columns].astype(np.uint8).T
    H, O = cm.check_matrix.tocsr(), cm.observables_matrix.tocsr()
    np.testing.assert_array_equal((H @ e % 2).T, det.astype(np.uint8) ^ cm.syndrome_bias)
    np.testing.assert_array_equal((O @ e % 2).T, obs.astype(np.uint8) ^ cm.observables_bias)


def test_kept_columns_is_none_when_nothing_is_pruned():
    CheckMatrices = _load_check_matrices_class()
    H = csc_matrix(np.array([[1, 0], [1, 1]], dtype=np.uint8))
    O = csc_matrix(np.array([[1, 0]], dtype=np.uint8))
    assert CheckMatrices(H, O, np.array([0.1, 0.2])).prune_decided_errors().kept_columns is None


def test_kept_columns_compose_across_two_prunings():
    CheckMatrices = _load_check_matrices_class()
    H = csc_matrix(np.eye(4, dtype=np.uint8))
    O = csc_matrix(np.zeros((1, 4), dtype=np.uint8))
    first = CheckMatrices(H, O, np.array([0.1, 0.0, 0.2, 0.3])).prune_decided_errors()
    np.testing.assert_array_equal(first.kept_columns, [0, 2, 3])
    first.error_priors[1] = 1.0  # original column 2 now decided as always occurring
    second = first.prune_decided_errors()
    np.testing.assert_array_equal(second.kept_columns, [0, 3])
