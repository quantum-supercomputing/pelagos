# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Exact and statistical comparison of two decoders' outputs on the same shots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

QUANTILES: tuple[float, ...] = (0.5, 0.9, 0.99, 0.999)


def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def assert_bit_identical(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    keys: Sequence[str] | None = None,
) -> None:
    """Assert that two output mappings are exactly equal.

    Compares the given keys, or all keys when ``keys`` is None (the key sets must then be
    equal). Each value must match in shape, dtype and every element; NaN equals NaN.

    Args:
        a: First mapping of tensors or arrays.
        b: Second mapping of tensors or arrays.
        keys: Keys to compare, or None for all.

    Raises:
        AssertionError: Naming the key, the number of differing elements and the first
            differing index.
    """
    if keys is None:
        if set(a) != set(b):
            raise AssertionError(f"keys differ: {sorted(set(a) ^ set(b))}")
        keys = sorted(a)
    for k in keys:
        x, y = _to_numpy(a[k]), _to_numpy(b[k])
        if x.dtype != y.dtype:
            raise AssertionError(f"{k}: dtype {x.dtype} != {y.dtype}")
        if x.shape != y.shape:
            raise AssertionError(f"{k}: shape {x.shape} != {y.shape}")
        if np.issubdtype(x.dtype, np.floating) or np.issubdtype(x.dtype, np.complexfloating):
            diff = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        else:
            diff = x != y
        n_diff = int(np.count_nonzero(diff))
        if n_diff:
            first = tuple(int(i) for i in np.argwhere(diff)[0])
            idx = first[0] if len(first) == 1 else first
            raise AssertionError(f"{k}: {n_diff} elements differ, first at index {idx}")


@dataclass(frozen=True)
class EquivalenceReport:
    """Result of a statistical comparison of decoders A and B on the same shots.

    Attributes:
        n: Number of shots.
        ler_a: Failure rate of A.
        ler_b: Failure rate of B.
        ler_ci_a: Wilson 95% interval of ler_a.
        ler_ci_b: Wilson 95% interval of ler_b.
        ler_pvalue: Exact McNemar p-value on shots where exactly one decoder fails.
        conv_a: Convergence rate of A.
        conv_b: Convergence rate of B.
        conv_pvalue: Exact McNemar p-value on convergence.
        iter_quantiles_a: Iteration quantiles of A over its converged shots.
        iter_quantiles_b: Iteration quantiles of B over its converged shots.
        iter_mean_rel_shift: (mean_b - mean_a) / mean_a over converged shots.
        iter_ks_pvalue: Two-sample KS p-value on converged-shot iterations.
        agreement: Fraction of shots with equal correction hashes.
        conclusive: True when either decoder has at least min_failures failures.
        passed: True when the comparison is conclusive, both p-values exceed alpha and the
            mean iteration shift is within tolerance.
    """

    n: int
    ler_a: float
    ler_b: float
    ler_ci_a: tuple[float, float]
    ler_ci_b: tuple[float, float]
    ler_pvalue: float
    conv_a: float
    conv_b: float
    conv_pvalue: float
    iter_quantiles_a: dict[float, float]
    iter_quantiles_b: dict[float, float]
    iter_mean_rel_shift: float
    iter_ks_pvalue: float
    agreement: float
    conclusive: bool
    passed: bool


def _mcnemar(x: np.ndarray, y: np.ndarray) -> float:
    only_x = int(np.count_nonzero(x & ~y))
    only_y = int(np.count_nonzero(~x & y))
    if only_x + only_y == 0:
        return 1.0
    return float(stats.binomtest(only_x, only_x + only_y, 0.5).pvalue)


def _wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return (float(ci.low), float(ci.high))


def _quantiles(it: np.ndarray) -> dict[float, float]:
    if it.size == 0:
        return {q: float("nan") for q in QUANTILES}
    return {q: float(np.quantile(it, q)) for q in QUANTILES}


def compare_statistical(
    fail_a: np.ndarray,
    fail_b: np.ndarray,
    conv_a: np.ndarray,
    conv_b: np.ndarray,
    iters_a: np.ndarray,
    iters_b: np.ndarray,
    ehash_a: np.ndarray,
    ehash_b: np.ndarray,
    alpha: float = 0.01,
    iter_mean_rel_tol: float = 0.05,
    min_failures: int = 50,
) -> EquivalenceReport:
    """Compare two decoders' per-shot outcomes on the same shots.

    Args:
        fail_a: [n] bool logical failures of A.
        fail_b: [n] bool logical failures of B.
        conv_a: [n] bool convergence of A.
        conv_b: [n] bool convergence of B.
        iters_a: [n] iteration counts of A.
        iters_b: [n] iteration counts of B.
        ehash_a: [n] correction hashes of A.
        ehash_b: [n] correction hashes of B.
        alpha: Significance level for the LER and convergence tests.
        iter_mean_rel_tol: Maximum allowed relative shift of the mean iteration count.
        min_failures: Failures one of the decoders must reach for the comparison to be
            conclusive.

    Returns:
        The comparison report.
    """
    arrays = (fail_a, fail_b, conv_a, conv_b, iters_a, iters_b, ehash_a, ehash_b)
    lengths = {len(np.asarray(x).reshape(-1)) for x in arrays}
    if len(lengths) != 1:
        # A run stopped early (--max-seconds) has fewer shots; pairing it with a full run
        # would compare different shots or fail to broadcast.
        raise ValueError(f"compare_statistical needs arrays of one length, got lengths {sorted(lengths)}")
    fa, fb = np.asarray(fail_a, bool), np.asarray(fail_b, bool)
    ca, cb = np.asarray(conv_a, bool), np.asarray(conv_b, bool)
    n = int(fa.size)
    ita = np.asarray(iters_a, dtype=np.float64)[ca]
    itb = np.asarray(iters_b, dtype=np.float64)[cb]
    mean_a = float(ita.mean()) if ita.size else float("nan")
    mean_b = float(itb.mean()) if itb.size else float("nan")
    if ita.size == 0 and itb.size == 0:
        shift = 0.0  # neither side converged on any shot: no iteration difference to test
    elif ita.size == 0 or itb.size == 0:
        shift = float("inf")  # only one side converged on some shot
    elif mean_a == 0.0:
        shift = mean_b - mean_a  # absolute shift: a relative one is undefined at a zero mean
    else:
        shift = (mean_b - mean_a) / mean_a
    if ita.size and itb.size and not (np.array_equal(ita, itb)):
        ks_p = float(stats.ks_2samp(ita, itb).pvalue)
    else:
        ks_p = 1.0
    ler_p = _mcnemar(fa, fb)
    conv_p = _mcnemar(ca, cb)
    conclusive = max(int(fa.sum()), int(fb.sum())) >= min_failures
    passed = conclusive and ler_p > alpha and conv_p > alpha and abs(shift) <= iter_mean_rel_tol
    return EquivalenceReport(
        n=n,
        ler_a=float(fa.mean()) if n else 0.0,
        ler_b=float(fb.mean()) if n else 0.0,
        ler_ci_a=_wilson(int(fa.sum()), n),
        ler_ci_b=_wilson(int(fb.sum()), n),
        ler_pvalue=ler_p,
        conv_a=float(ca.mean()) if n else 0.0,
        conv_b=float(cb.mean()) if n else 0.0,
        conv_pvalue=conv_p,
        iter_quantiles_a=_quantiles(ita),
        iter_quantiles_b=_quantiles(itb),
        iter_mean_rel_shift=float(shift),
        iter_ks_pvalue=ks_p,
        agreement=float(np.mean(np.asarray(ehash_a) == np.asarray(ehash_b))) if n else 1.0,
        conclusive=bool(conclusive),
        passed=bool(passed),
    )
