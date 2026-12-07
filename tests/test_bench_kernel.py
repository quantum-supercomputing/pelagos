# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for pelagos.bench.kernel_bench: per-kernel timing at a chosen active-lane count."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")

from pelagos.bench.kernel_bench import bench_kernels  # noqa: E402
from pelagos.bench.workloads import load_workload  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available (Triton requires a GPU)"
)

_BB_DIR = Path(__file__).parent / "testdata" / "bicycle_bivariate"
CIRCUIT_18 = next(
    p
    for p in sorted(_BB_DIR.glob("*.stim.gz"))
    if "bicycle_bivariate_18_4_3_memory_X," in p.name and "error_rate=0.003," in p.name
)


def test_bench_kernels_reports_both_kernels() -> None:
    """Both kernels are timed; few active lanes are not much slower than a full batch."""
    w = load_workload("bb18_x", CIRCUIT_18)
    full = bench_kernels(w, B=64, B_active=64, n_rep=10)
    few = bench_kernels(w, B=64, B_active=4, n_rep=10)
    assert set(full) >= {"c2v", "v2c"} and set(few) >= {"c2v", "v2c"}
    assert all(v > 0 for v in (*full.values(), *few.values()))
    assert few["c2v"] < 3 * full["c2v"] and few["v2c"] < 3 * full["v2c"]


def test_bench_kernels_rejects_b_active_outside_one_to_b() -> None:
    # Review of #8: B_active > B indexed lanes the buffers do not have. Checked before any GPU work.
    from pelagos.bench.kernel_bench import bench_kernels

    for bad in (0, 11):
        with pytest.raises(ValueError, match="B_active"):
            bench_kernels(None, 10, bad)


def test_kernel_bench_cli_rejects_b_active_above_b(tmp_path) -> None:
    from pelagos.bench.kernel_bench import main

    with pytest.raises(SystemExit):
        main(["--circuit", str(tmp_path / "none.stim"), "--name", "x", "--B", "100", "--B-active", "10,1000"])
