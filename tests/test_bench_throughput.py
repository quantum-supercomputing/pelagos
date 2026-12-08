# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for pelagos.bench.throughput: timed decoding runs and saved outcomes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch not installed (install the 'gpu' extra)")
pytest.importorskip("stim", reason="stim not installed (install the 'stim' extra)")
pytest.importorskip("triton", reason="triton not installed (install the 'gpu' extra)")

from pelagos.bench.equivalence import assert_bit_identical  # noqa: E402
from pelagos.bench.throughput import DecoderSpec, run_benchmark  # noqa: E402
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
W18 = load_workload("bb18_x", CIRCUIT_18)
OUTPUT_KEYS = {"fail", "converged", "found_count", "iterations", "weights", "ehash"}


def test_run_benchmark_relay_fields(tmp_path: Path) -> None:
    """A relay run reports timing, iterations and cache metadata and saves per-shot outcomes."""
    r = run_benchmark(
        W18, DecoderSpec(mode="relay"), B=64, n_batches=2, seed=3, outputs_path=tmp_path / "o.npz"
    )
    assert r.n_shots == 128 and r.n_batches == 2
    assert r.warmup_s > 0 and r.wall_s > 0 and r.shots_per_s > 0
    assert r.total_lane_iterations > 0 and r.us_per_lane_iteration > 0
    assert 0.0 <= r.ler <= 1.0 and 0.0 <= r.conv_rate <= 1.0
    assert r.tune_cache and r.tune_cache_sha256 and r.gpu_name
    assert not r.budget_hit and not r.oom
    z = np.load(tmp_path / "o.npz")
    assert set(z.files) == OUTPUT_KEYS
    assert all(z[k].shape == (128,) for k in z.files)
    assert z["ehash"].dtype == np.uint64 and z["iterations"].dtype == np.int32


def test_run_benchmark_repeatable(tmp_path: Path) -> None:
    """Two runs with the same seed and batch size save bit-identical outcomes."""
    for i in (1, 2):
        run_benchmark(
            W18,
            DecoderSpec(mode="relay"),
            B=64,
            n_batches=2,
            seed=3,
            outputs_path=tmp_path / f"{i}.npz",
        )
    a, b = np.load(tmp_path / "1.npz"), np.load(tmp_path / "2.npz")
    assert_bit_identical(dict(a), dict(b))


def test_run_benchmark_budget_stops_early() -> None:
    """An exhausted time budget stops after the first timed batch and is reported."""
    r = run_benchmark(
        W18, DecoderSpec(mode="relay"), B=64, n_batches=1000, seed=3, max_seconds=1e-9
    )
    assert r.budget_hit and r.n_batches == 1 and r.n_shots == 64


def test_run_benchmark_rust_mode() -> None:
    """The Rust mode decodes on all CPU cores and reports the core count."""
    pytest.importorskip("relay_bp", reason="relay_bp not installed (install the 'rust' extra)")
    r = run_benchmark(W18, DecoderSpec(mode="rust"), B=64, n_batches=1, seed=3)
    assert r.gpu_name.startswith("cpu:") and r.shots_per_s > 0
    assert r.n_shots == 64 and not r.gpu_busy


def test_converged_means_at_least_one_solution(tmp_path: Path) -> None:
    """A shot counts as converged when it found at least one solution (found_count > 0)."""
    run_benchmark(
        W18, DecoderSpec(mode="relay"), B=64, n_batches=2, seed=3, outputs_path=tmp_path / "o.npz"
    )
    z = np.load(tmp_path / "o.npz")
    assert "found_count" in z.files
    assert (z["converged"] == (z["found_count"] > 0)).all()


def test_tune_cache_changed_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run that writes the autotune cache reports it; a run that only reads it does not."""
    from pelagos import autotune

    monkeypatch.setattr(autotune, "DEFAULT_CACHE", tmp_path / "tune.json")
    first = run_benchmark(W18, DecoderSpec(mode="relay"), B=32, n_batches=1, seed=3)
    second = run_benchmark(W18, DecoderSpec(mode="relay"), B=32, n_batches=1, seed=3)
    assert first.tune_cache_sha256 == "missing" and first.tune_cache_changed
    assert second.tune_cache_sha256 != "missing" and not second.tune_cache_changed


def test_gpu_busy_rule() -> None:
    """Unknown state, utilisation or another process count as busy; memory use alone does not."""
    from pelagos.bench.throughput import _is_busy

    assert not _is_busy(0, 5, 0)
    assert _is_busy(-1, -1, 0)
    assert _is_busy(50, 5, 0)
    assert not _is_busy(0, 4096, 0)
    assert _is_busy(0, 5, 1)


def test_own_memory_does_not_flag_busy() -> None:
    """Memory held by the benchmarking process itself is not counted as a foreign process."""
    from pelagos.bench.throughput import _gpu_state

    _, _, _, foreign_before = _gpu_state()
    if foreign_before < 0:
        pytest.skip("nvidia-smi is not available")
    if foreign_before > 0:
        pytest.skip("another process is using the GPU")
    hold = torch.empty(2**31, dtype=torch.uint8, device="cuda")
    _, _, mem_mb, foreign = _gpu_state()
    del hold
    assert mem_mb >= 2048
    assert foreign == 0


def test_kernel_switches_pass_through_and_match(tmp_path: Path) -> None:
    """Kernel switches reach the decoder and leave saved outcomes bitwise equal."""
    from pelagos.bench.throughput import RELAY_DEFAULTS, build_decoder

    generic = {"v2c_kernel": "btile", "c2v_msg": "full", "msg_layout": "lane", "tail_max_active": 0}
    for i, extra in enumerate((generic, {"tail_max_active": 16})):
        spec = DecoderSpec(mode="relay", relay_kwargs={**RELAY_DEFAULTS, **extra})
        run_benchmark(W18, spec, B=64, n_batches=2, seed=3, outputs_path=tmp_path / f"{i}.npz")
    assert_bit_identical(dict(np.load(tmp_path / "0.npz")), dict(np.load(tmp_path / "1.npz")))

    spec = DecoderSpec(mode="relay", relay_kwargs={**RELAY_DEFAULTS, "v2c_kernel": "bogus"})
    with pytest.raises(ValueError, match="v2c_kernel"):
        build_decoder(W18, spec)


def test_shots_per_call_same_outputs(tmp_path: Path) -> None:
    """shots_per_call = 2 * B decodes the same shots as single batches, in shot order.

    The warm-up call consumes two batches, so the calls cover batches 2 to 5 of the stream.
    """
    run_benchmark(
        W18, DecoderSpec(mode="relay"), B=64, n_batches=5, seed=3, outputs_path=tmp_path / "a.npz"
    )
    r = run_benchmark(
        W18,
        DecoderSpec(mode="relay"),
        B=64,
        n_batches=2,
        seed=3,
        shots_per_call=128,
        outputs_path=tmp_path / "b.npz",
    )
    assert r.n_shots == 256 and r.n_batches == 2 and r.shots_per_call == 128
    a = {k: v[64:] for k, v in np.load(tmp_path / "a.npz").items()}
    assert_bit_identical(a, dict(np.load(tmp_path / "b.npz")))


def test_shots_per_call_refill_stats(tmp_path: Path) -> None:
    """A refill run decodes each call at once, matches the chunked baseline and records stats."""
    from pelagos.bench.throughput import RELAY_DEFAULTS

    kw = {"B": 64, "seed": 3, "n_batches": 2, "shots_per_call": 128}
    r0 = run_benchmark(W18, DecoderSpec(mode="relay"), outputs_path=tmp_path / "a.npz", **kw)
    assert r0.refill_stats == []
    spec = DecoderSpec(
        mode="relay",
        relay_kwargs={
            **RELAY_DEFAULTS,
            "refill": True,
            "refill_slots": 64,
            "refill_interval": 4,
        },
    )
    r = run_benchmark(W18, spec, outputs_path=tmp_path / "b.npz", **kw)
    assert len(r.refill_stats) == 2
    assert set(r.refill_stats[0]) >= {"boundary_steps", "mean_free_slots", "idle_slot_iterations"}
    assert_bit_identical(dict(np.load(tmp_path / "a.npz")), dict(np.load(tmp_path / "b.npz")))
    with pytest.raises(ValueError, match="multiple"):
        run_benchmark(W18, DecoderSpec(mode="relay"), B=64, n_batches=1, seed=3, shots_per_call=100)


def test_run_benchmark_rejects_zero_batches() -> None:
    # Review of #8: n_batches=0 crashed in np.concatenate after the warm-up.
    from pelagos.bench.throughput import DecoderSpec, run_benchmark

    with pytest.raises(ValueError, match="n_batches"):
        run_benchmark(None, DecoderSpec(mode="relay"), B=8, n_batches=0, seed=0)


def test_throughput_cli_rejects_zero_batches(tmp_path) -> None:
    from pelagos.bench.throughput import main

    with pytest.raises(SystemExit):
        main(["--circuit", str(tmp_path / "none.stim"), "--name", "x", "--B", "8", "--n-batches", "0", "--out", str(tmp_path / "o.jsonl")])


@pytest.mark.parametrize("own_pid_listed", [True, False])
def test_gpu_state_handles_unset_visible_devices_and_pid_namespaces(monkeypatch, own_pid_listed) -> None:
    # Review of #8: device 1 with CUDA_VISIBLE_DEVICES unset raised IndexError, and in a
    # container (host PIDs) the benchmark counted its own process as foreign.
    import os
    from pelagos.bench import throughput as tp

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(tp.torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(tp.torch.cuda, "get_device_name", lambda dev: "fake")
    monkeypatch.setattr(tp.torch.cuda, "synchronize", lambda *a, **kw: None)
    seen = []

    def fake_smi(visible, *query):
        seen.append(visible)
        if "--query-compute-apps=pid" in query:
            return f"{os.getpid() if own_pid_listed else 999999}\n"
        return "0, 10\n"

    monkeypatch.setattr(tp, "_nvidia_smi", fake_smi)
    name, util, mem, foreign = tp._gpu_state()
    assert seen[0] == "1" and (util, mem) == (0, 10) and foreign == 0


_FOREIGN_PROBE = """
from pelagos.bench.throughput import _gpu_state

print(_gpu_state()[3])
"""


def test_foreign_process_is_seen_at_the_first_check() -> None:
    """A process on the GPU is counted even by a check that runs before any own allocation."""
    # Review of #23: the first check runs before the decoder is built. torch's lazy init creates
    # no context that nvidia-smi lists, so subtracting one for "our own" app hid the only listed
    # app -- the foreign one. This test is the foreign process; the child does the first check.
    import os
    import subprocess
    import sys

    from pelagos.bench.throughput import _gpu_state

    if _gpu_state()[3] < 0:
        pytest.skip("nvidia-smi is not available")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parent.parent / "src"), env.get("PYTHONPATH", "")]
    )
    hold = torch.empty(2**28, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    try:
        done = subprocess.run(
            [sys.executable, "-c", _FOREIGN_PROBE],
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
        )
    finally:
        del hold
        torch.cuda.empty_cache()
    assert done.returncode == 0, done.stderr
    assert int(done.stdout.strip().splitlines()[-1]) >= 1
