# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for pelagos.bench.equivalence: exact and statistical comparison."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")

from pelagos.bench.equivalence import (  # noqa: E402
    assert_bit_identical,
    compare_statistical,
)


def test_bit_identical_passes_and_reports_diff() -> None:
    """Equal tensors pass (NaN equals NaN); one changed element is reported by key and index."""
    a = {"x": torch.arange(10), "w": torch.tensor([1.0, float("nan")])}
    assert_bit_identical(a, {k: v.clone() for k, v in a.items()})
    b = {"x": torch.arange(10), "w": torch.tensor([1.0, float("nan")])}
    b["x"][7] = 0
    with pytest.raises(AssertionError, match=r"x.*1 .*7"):
        assert_bit_identical(a, b)


def test_bit_identical_dtype_mismatch() -> None:
    """A dtype difference fails even when values are equal."""
    with pytest.raises(AssertionError, match="dtype"):
        assert_bit_identical(
            {"x": torch.zeros(3)},
            {"x": torch.zeros(3, dtype=torch.float64)},
        )


def test_bit_identical_key_mismatch() -> None:
    """Different key sets fail unless keys restricts the comparison."""
    with pytest.raises(AssertionError, match="keys"):
        assert_bit_identical({"x": np.zeros(2)}, {"y": np.zeros(2)})
    assert_bit_identical({"x": np.zeros(2), "a": 1 + np.zeros(1)}, {"x": np.zeros(2)}, keys=["x"])


def test_statistical_identical_inputs_pass() -> None:
    """Identical outcome arrays pass with p = 1 and full agreement."""
    rng = np.random.default_rng(0)
    n = 100_000
    f = rng.random(n) < 0.01
    c = ~f
    it = rng.integers(1, 200, n)
    h = rng.integers(0, 2**62, n).astype(np.uint64)
    r = compare_statistical(f, f, c, c, it, it, h, h)
    assert r.passed and r.ler_pvalue == 1.0 and r.agreement == 1.0
    assert r.n == n


def test_statistical_detects_doubled_ler() -> None:
    """A second decoder that fails on twice as many of the same shots does not pass."""
    rng = np.random.default_rng(1)
    n = 200_000
    fa = rng.random(n) < 0.01
    fb = fa | (rng.random(n) < 0.01)
    c = np.ones(n, bool)
    it = np.full(n, 10)
    h = np.zeros(n, np.uint64)
    r = compare_statistical(fa, fb, c, c, it, it, h, h)
    assert not r.passed and r.ler_pvalue < 0.01


def test_statistical_detects_iteration_shift() -> None:
    """A 20% mean iteration shift fails the default 5% tolerance."""
    n = 10_000
    f = np.zeros(n, bool)
    c = np.ones(n, bool)
    h = np.zeros(n, np.uint64)
    r = compare_statistical(f, f, c, c, np.full(n, 10), np.full(n, 12), h, h)
    assert not r.passed and r.iter_mean_rel_shift == pytest.approx(0.2)


def test_statistical_too_few_failures_is_inconclusive() -> None:
    """With fewer failures than min_failures the comparison is inconclusive and does not pass."""
    n = 10_000
    rng = np.random.default_rng(2)
    fa = np.zeros(n, bool)
    fa[rng.choice(n, 10, replace=False)] = True
    fb = fa.copy()
    fb[rng.choice(np.where(~fa)[0], 10, replace=False)] = True
    c = np.ones(n, bool)
    it = np.full(n, 10)
    h = np.zeros(n, np.uint64)
    r = compare_statistical(fa, fb, c, c, it, it, h, h)
    assert not r.conclusive and not r.passed


def _stat_inputs(n=200, fails=60, conv=True, iters=10):
    f = np.zeros(n, bool)
    f[:fails] = True
    c = np.full(n, conv)
    it = np.full(n, iters, np.int32)
    h = np.arange(n, dtype=np.uint64)
    return f, c, it, h


def test_statistical_rejects_arrays_of_different_lengths() -> None:
    # Review of #8: an early-stopped run paired with a full one must not compare.
    fa, ca, ia, ha = _stat_inputs(200)
    fb, cb, ib, hb = _stat_inputs(150)
    with pytest.raises(ValueError, match="one length"):
        compare_statistical(fa, fb, ca, cb, ia, ib, ha, hb)


def test_statistical_no_converged_shots_on_both_sides_is_no_shift() -> None:
    f, c, it, h = _stat_inputs(conv=False)
    rep = compare_statistical(f, f, c, c, it, it, h, h)
    assert rep.iter_mean_rel_shift == 0.0 and rep.passed


def test_statistical_converged_on_one_side_only_fails() -> None:
    f, ca, it, h = _stat_inputs(conv=False)
    _, cb, _, _ = _stat_inputs(conv=True)
    assert not compare_statistical(f, f, ca, cb, it, it, h, h).passed


def test_statistical_zero_mean_uses_absolute_shift() -> None:
    f, c, _, h = _stat_inputs()
    zero = np.zeros(len(f), np.int32)
    fifty = np.full(len(f), 50, np.int32)
    rep = compare_statistical(f, f, c, c, zero, fifty, h, h)
    assert rep.iter_mean_rel_shift == 50.0 and not rep.passed
