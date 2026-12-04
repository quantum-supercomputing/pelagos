# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for pelagos.bench.workloads: loading, sampling and failure counting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

stim = pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")

from pelagos.bench.workloads import (  # noqa: E402
    load_circuit,
    load_workload,
    logical_failures,
    sample_shots,
)

_BB_DIR = Path(__file__).parent / "testdata" / "bicycle_bivariate"
CIRCUIT_18 = next(
    p
    for p in sorted(_BB_DIR.glob("*.stim.gz"))
    if "bicycle_bivariate_18_4_3_memory_X," in p.name and "error_rate=0.003," in p.name
)


def test_load_workload_shapes() -> None:
    """H rows match the circuit's detectors; priors and observables match H's columns."""
    w = load_workload("bb18_x", CIRCUIT_18)
    assert w.name == "bb18_x"
    assert w.H.shape[0] == load_circuit(CIRCUIT_18).num_detectors
    assert w.priors.shape == (w.H.shape[1],)
    assert w.obs.shape[1] == w.H.shape[1]
    assert w.H.dtype == np.uint8 and w.obs.dtype == np.uint8


def test_sample_shots_deterministic_by_seed() -> None:
    """The same seed gives the same shots; a different seed gives different shots."""
    w = load_workload("bb18_x", CIRCUIT_18)
    s1, o1 = sample_shots(w, 256, seed=5)
    s2, o2 = sample_shots(w, 256, seed=5)
    assert s1.shape == (256, w.H.shape[0]) and s1.dtype == np.uint8
    assert o1.shape == (256, w.obs.shape[0]) and o1.dtype == np.uint8
    assert (s1 == s2).all() and (o1 == o2).all()
    assert not (sample_shots(w, 256, seed=6)[0] == s1).all()


def test_logical_failures_counts_unconverged() -> None:
    """Unconverged shots fail; converged shots fail only on an observable mismatch."""
    w = load_workload("bb18_x", CIRCUIT_18)
    _, o = sample_shots(w, 4, seed=1)
    e = np.zeros((4, w.H.shape[1]), np.uint8)
    conv = np.array([True, True, False, False])
    f = logical_failures(w, e, o, conv)
    assert f.shape == (4,) and f.dtype == bool
    assert f[2] and f[3]
    ob = w.observables_bias if w.observables_bias is not None else 0
    assert (f[:2] == (o[:2] != ob).any(1)).all()


def test_shot_batches_deterministic_and_lazy() -> None:
    """Batches come from one sampler per seed: same seed, same batches; shapes per batch."""
    from pelagos.bench.workloads import shot_batches

    w = load_workload("bb18_x", CIRCUIT_18)
    a = list(shot_batches(w, 32, 3, seed=9))
    b = list(shot_batches(w, 32, 3, seed=9))
    assert len(a) == 3
    assert all(s.shape == (32, w.H.shape[0]) and o.shape == (32, w.obs.shape[0]) for s, o in a)
    assert all((sa == sb).all() and (oa == ob).all() for (sa, oa), (sb, ob) in zip(a, b))
    assert not (a[0][0] == a[1][0]).all()


def test_always_on_error_is_removed_by_the_biases(tmp_path: Path) -> None:
    """A mechanism with prior 1 is pruned; the biases make every shot consistent with H."""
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
    path = tmp_path / "always_on.stim"
    path.write_text(str(circuit))
    w = load_workload("always_on", path)
    assert w.H.shape == (2, 1) and w.obs.shape == (2, 1)
    np.testing.assert_array_equal(w.syndrome_bias, [1, 0])
    np.testing.assert_array_equal(w.observables_bias, [1, 0])

    s, o = sample_shots(w, 200, seed=4)
    # The remaining mechanism (qubit 1) explains every shot: D0 is cleared by the bias.
    np.testing.assert_array_equal(s[:, 0], 0)
    e = s[:, 1:2].copy()  # the correction that flips the one kept column when D1 fired
    conv = np.ones(len(s), dtype=bool)
    assert not logical_failures(w, e, o, conv).any()
    # Without the observable bias L0 would mismatch on every shot.
    assert logical_failures(w, np.zeros_like(e), o, conv).sum() == int(s[:, 1].sum())
