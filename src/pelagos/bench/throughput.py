# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Timed decoding runs of the Triton relay-BP decoder (and the Rust reference) on a workload."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from .workloads import Workload, load_workload, logical_failures, shot_batches

RELAY_DEFAULTS: dict[str, Any] = {
    "gamma0": 0.1,
    "pre_iter": 80,
    "num_sets": 100,
    "set_max_iter": 60,
    "gamma_dist_interval": (-0.24, 0.66),
    "stop_nconv": 5,
    "algo": "relay",
    "data_type": "float32",
    "seed": 1234,
}

# Named decoder settings for --preset. "default" is RELAY_DEFAULTS. The "paper-*" presets are
# Table I of "Scaling Pêlagos: Multi-GPU Orchestration for Relay Belief-Propagation
# Decoding" (arXiv:2611.16285), for the bundled [[144,12,12]] and [[288,12,18]] memory_choi_XZ
# circuits; they differ only in the memory-strength interval.
_PAPER: dict[str, Any] = {
    "gamma0": 0.125,
    "pre_iter": 80,
    "num_sets": 50,
    "set_max_iter": 60,
    "stop_nconv": 1,
    "algo": "relay",
    "data_type": "float32",
    "seed": 0,
}
PRESETS: dict[str, dict[str, Any]] = {
    "default": dict(RELAY_DEFAULTS),
    "paper-144": {**_PAPER, "gamma_dist_interval": (-0.24, 0.66)},
    "paper-288": {**_PAPER, "gamma_dist_interval": (-0.161, 0.815)},
}

_RUST_KEYS = (
    "gamma0",
    "pre_iter",
    "num_sets",
    "set_max_iter",
    "gamma_dist_interval",
    "stop_nconv",
    "seed",
)

DecodeFn = Callable[[np.ndarray], dict[str, np.ndarray]]


@dataclass(frozen=True)
class DecoderSpec:
    """Decoder choice and parameters for a benchmark run.

    Attributes:
        mode: "relay" (Triton relay-BP) or "rust" (Rust relay-BP on all CPU cores, needs the
            ``rust`` extra).
        relay_kwargs: RelayBPDecoder keyword arguments; "rust" uses the ones it accepts.
    """

    mode: Literal["relay", "rust"]
    relay_kwargs: dict[str, Any] = field(default_factory=lambda: dict(RELAY_DEFAULTS))


@dataclass(frozen=True)
class BenchResult:
    """Outcome of one benchmark run. Rates cover timed batches only (warm-up excluded).

    Attributes:
        workload: Workload name.
        mode: Decoder mode.
        B: Batch size.
        n_batches: Timed batches run.
        n_shots: Timed shots decoded.
        seed: Shot sampling seed.
        warmup_s: Wall time of the warm-up batch.
        wall_s: Wall time of the timed batches.
        shots_per_s: n_shots / wall_s.
        total_lane_iterations: Sum of per-shot iteration counts.
        us_per_lane_iteration: wall_s in µs / total_lane_iterations.
        ler: Fraction of timed shots that are logical failures.
        conv_rate: Fraction of timed shots that converged (at least one solution found).
        tune_cache: Autotune cache path.
        tune_cache_sha256: sha256 of the autotune cache file before the decoder was built, or
            "missing".
        tune_cache_changed: True when the run wrote the autotune cache.
        gpu_name: GPU name, or "cpu:<cores>" for the Rust mode.
        gpu_util_at_start: GPU utilisation (%) before the decoder was built.
        gpu_mem_used_mb_at_start: GPU memory used (MiB) before the decoder was built, including
            this process's own CUDA context.
        gpu_busy: True when utilisation was > 5% at start, another process used the GPU at
            start or end, or the state could not be read.
        git_free_code_hash: sha256 of the pelagos package sources (top-level modules).
        budget_hit: True when max_seconds stopped the run early.
        oom: True when the GPU ran out of memory while building or warming up.
        shots_per_call: Shots decoded per timed call (B when not set).
        refill_stats: One ``last_refill_stats`` dict per timed call; empty without refill.
    """

    workload: str
    mode: str
    B: int
    n_batches: int
    n_shots: int
    seed: int
    warmup_s: float
    wall_s: float
    shots_per_s: float
    total_lane_iterations: int
    us_per_lane_iteration: float
    ler: float
    conv_rate: float
    tune_cache: str
    tune_cache_sha256: str
    tune_cache_changed: bool
    gpu_name: str
    gpu_util_at_start: int
    gpu_mem_used_mb_at_start: int
    gpu_busy: bool
    git_free_code_hash: str
    budget_hit: bool
    oom: bool
    shots_per_call: int = 0
    refill_stats: list[dict[str, float]] = field(default_factory=list)


def _tune_cache_info() -> tuple[str, str]:
    from .. import autotune

    path = Path(autotune.DEFAULT_CACHE)
    if not path.exists():
        return str(path), "missing"
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def _code_hash() -> str:
    package_dir = Path(__file__).resolve().parent.parent
    h = hashlib.sha256()
    for p in sorted(package_dir.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _is_busy(util: int, mem_mb: int, foreign_procs: int) -> bool:
    """Return True when a GPU reading shows other work or could not be taken.

    Memory used is not a criterion: it includes this process's own allocations.

    Args:
        util: Utilisation in percent, -1 when unknown.
        mem_mb: Memory used in MiB, -1 when unknown.
        foreign_procs: Compute processes on the GPU other than this one, -1 when unknown.

    Returns:
        True for unknown readings, util > 5 or foreign_procs > 0.
    """
    if util < 0 or mem_mb < 0 or foreign_procs < 0:
        return True
    return util > 5 or foreign_procs > 0


def _nvidia_smi(visible: str, *query: str) -> str:
    return subprocess.run(
        ["nvidia-smi", f"--id={visible}", *query, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    ).stdout


def _gpu_state() -> tuple[str, int, int, int]:
    dev = torch.cuda.current_device()
    name = torch.cuda.get_device_name(dev)
    # current_device() only runs torch's lazy init, which creates no context that nvidia-smi
    # reports as a compute app. Synchronising does, and reserves no allocator memory, so the
    # "one listed app is ours" rule below also holds at the check before the decoder is built.
    torch.cuda.synchronize(dev)
    try:
        # nvidia-smi numbers GPUs physically; map the torch index through CUDA_VISIBLE_DEVICES
        # when it covers this device, else use the index itself.
        listed = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
        visible = listed[dev] if dev < len(listed) and listed[dev] else str(dev)
        out = _nvidia_smi(visible, "--query-gpu=utilization.gpu,memory.used")
        util, mem = (int(x) for x in out.strip().split(","))
        pids = [int(p) for p in _nvidia_smi(visible, "--query-compute-apps=pid").split() if p.strip().isdigit()]
        # This process holds a CUDA context (forced above), so one of the listed apps is ours.
        # In a PID namespace (containers) nvidia-smi reports host PIDs, so our own PID never
        # matches; count one listed app as ours then.
        foreign = len(pids) - 1 if os.getpid() in pids else max(len(pids) - 1, 0)
    except (OSError, subprocess.SubprocessError, ValueError):
        util, mem, foreign = -1, -1, -1
    return name, util, mem, foreign


def _ehash(errors: np.ndarray) -> np.ndarray:
    rows = np.ascontiguousarray(errors.astype(np.uint8))
    return np.array(
        [
            int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), "little")
            for r in rows
        ],
        dtype=np.uint64,
    )


def build_decoder(w: Workload, spec: DecoderSpec) -> DecodeFn:
    """Build a function that decodes a [B, C] uint8 syndrome array.

    Args:
        w: Workload.
        spec: Decoder choice and parameters.

    Returns:
        Function returning numpy "errors" [B, V] uint8, "found_count" [B] int32 (Rust:
        1 when a leg converged, else 0), "iterations" [B] and "weights" [B].
    """
    if spec.mode == "rust":
        import relay_bp

        kw = {k: spec.relay_kwargs[k] for k in _RUST_KEYS if k in spec.relay_kwargs}
        rust = relay_bp.RelayDecoderF32(w.H, error_priors=w.priors, **kw)
        # The runner needs the observables matrix; decodings do not depend on it, but pass
        # the real one rather than a placeholder of the wrong shape.
        runner = relay_bp.ObservableDecoderRunner(rust, w.obs)

        with np.errstate(divide="ignore"):
            llr = np.log((1.0 - w.priors) / w.priors)
        llr[~np.isfinite(llr)] = 0.0

        def decode_rust(s: np.ndarray) -> dict[str, np.ndarray]:
            res = runner.decode_detailed_batch(
                s, parallel=True, progress_bar=False, leave_progress_bar_on_finish=False
            )
            success = np.array([r.success for r in res], dtype=bool)
            errors = np.stack([np.asarray(r.decoding) for r in res]).astype(np.uint8)
            # Older relay-bp releases do not report decoding_quality: recompute it from
            # the priors (the Triton decoder's solution weight), inf for unsolved shots.
            if res and hasattr(res[0], "decoding_quality"):
                weights = np.array([r.decoding_quality for r in res], dtype=np.float64)
            else:
                weights = errors.astype(np.float64) @ llr
            weights[~success] = np.inf
            return {
                "errors": errors,
                "found_count": success.astype(np.int32),
                "iterations": np.array([r.iterations for r in res], dtype=np.int64),
                "weights": weights.astype(np.float32),
            }

        return decode_rust

    if spec.mode != "relay":
        raise ValueError(f"unknown mode {spec.mode!r}")
    from ..decoder import RelayBPDecoder

    dec = RelayBPDecoder(H_csr=w.H, error_priors=w.priors, **spec.relay_kwargs)
    gpu_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]] = dec.decode

    def decode_gpu(s: np.ndarray) -> dict[str, np.ndarray]:
        out = gpu_fn(torch.from_numpy(s).to("cuda", non_blocking=False))
        torch.cuda.synchronize()
        return {
            "errors": out["errors"].detach().cpu().numpy().astype(np.uint8),
            "found_count": out["found_count"].detach().cpu().numpy().astype(np.int32),
            "iterations": out["iterations"].detach().cpu().numpy(),
            "weights": out["weights"].detach().cpu().numpy().astype(np.float32),
        }

    def refill_stats() -> dict[str, float]:
        return dict(getattr(dec, "last_refill_stats", {}) or {})

    decode_gpu.refill_stats = refill_stats  # type: ignore[attr-defined]
    return decode_gpu


def run_benchmark(
    w: Workload,
    spec: DecoderSpec,
    B: int,
    n_batches: int,
    seed: int,
    outputs_path: Path | None = None,
    max_seconds: float | None = None,
    shots_per_call: int | None = None,
) -> BenchResult:
    """Decode n_batches timed batches of B shots after one warm-up batch.

    Each timed batch covers the host-to-device copy, the decode and the synchronisation.
    A shot is converged when it found at least one solution (found_count > 0). Shots are
    drawn one batch at a time.
    With shots_per_call set, a call covers shots_per_call // B consecutive batches and n_batches
    counts calls. The warm-up is one call of the same shape. Without refill a call decodes its
    batches one B-chunk after another; with refill it passes all its shots to one decode.
    Per-shot outputs are written in shot order.
    When the timed wall clock passes max_seconds the run stops after the current batch. An
    out-of-memory error while building or warming up returns a result with oom=True.

    Args:
        w: Workload.
        spec: Decoder choice and parameters.
        B: Batch size.
        n_batches: Maximum number of timed batches.
        seed: Shot sampling seed.
        outputs_path: When set, per-shot "fail", "converged", "found_count" (int32),
            "iterations" (int32), "weights" (float32) and "ehash" (uint64) are written there
            with np.savez_compressed.
        max_seconds: Wall-clock budget for the timed batches, or None.
        shots_per_call: Shots per timed call, a multiple of B, or None for one batch per call.

    Returns:
        The benchmark result.

    Raises:
        ValueError: If shots_per_call is not a positive multiple of B.
    """
    if n_batches < 1:
        # With no timed batch there is nothing to report; np.concatenate of no batches fails.
        raise ValueError(f"n_batches must be at least 1, got {n_batches}")
    if shots_per_call is not None and (shots_per_call < B or shots_per_call % B):
        raise ValueError(f"shots_per_call={shots_per_call} must be a positive multiple of B={B}")
    per_call = 1 if shots_per_call is None else shots_per_call // B
    chunked = spec.mode == "rust" or not spec.relay_kwargs.get("refill", False)
    is_gpu = spec.mode != "rust"
    if is_gpu:
        gpu_name, util, mem, foreign = _gpu_state()
        busy = _is_busy(util, mem, foreign)
    else:
        gpu_name, util, mem, busy = f"cpu:{os.cpu_count()}", -1, -1, False

    batches = shot_batches(w, B, (n_batches + 1) * per_call, seed=seed)
    cache, sha = _tune_cache_info()

    def next_call() -> tuple[list[np.ndarray], np.ndarray]:
        group = [next(batches) for _ in range(per_call)]
        return [g[0] for g in group], np.concatenate([g[1] for g in group])

    def decode_call(decode: DecodeFn, chunks: list[np.ndarray]) -> dict[str, np.ndarray]:
        if not chunked:
            return decode(chunks[0] if len(chunks) == 1 else np.concatenate(chunks))
        outs = [decode(c) for c in chunks]
        return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}

    def result(**kw: Any) -> BenchResult:
        end_busy = _gpu_state()[3] != 0 if is_gpu else False
        base: dict[str, Any] = {
            "workload": w.name,
            "mode": spec.mode,
            "B": B,
            "seed": seed,
            "tune_cache": cache,
            "tune_cache_sha256": sha,
            "tune_cache_changed": _tune_cache_info()[1] != sha,
            "gpu_name": gpu_name,
            "gpu_util_at_start": util,
            "gpu_mem_used_mb_at_start": mem,
            "gpu_busy": busy or end_busy,
            "git_free_code_hash": _code_hash(),
            "shots_per_call": per_call * B,
        }
        base.update(kw)
        return BenchResult(**base)

    try:
        decode = build_decoder(w, spec)
        t0 = time.perf_counter()
        decode_call(decode, next_call()[0])
        warmup_s = time.perf_counter() - t0
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return result(
            n_batches=0,
            n_shots=0,
            warmup_s=0.0,
            wall_s=0.0,
            shots_per_s=0.0,
            total_lane_iterations=0,
            us_per_lane_iteration=0.0,
            ler=0.0,
            conv_rate=0.0,
            budget_hit=False,
            oom=True,
        )

    fails, convs, founds, iters, weights, hashes = [], [], [], [], [], []
    stats: list[dict[str, float]] = []
    wall = 0.0
    done = 0
    budget_hit = False
    for i in range(1, n_batches + 1):
        chunks, obs_flips = next_call()
        if not chunked:
            chunks = [np.concatenate(chunks)]
        t0 = time.perf_counter()
        out = decode_call(decode, chunks)
        wall += time.perf_counter() - t0
        done += 1
        if not chunked:
            stats.append(decode.refill_stats())  # type: ignore[attr-defined]
        conv = out["found_count"] > 0
        fails.append(logical_failures(w, out["errors"], obs_flips, conv))
        convs.append(conv)
        founds.append(out["found_count"].astype(np.int32))
        iters.append(out["iterations"].astype(np.int64))
        weights.append(out["weights"])
        hashes.append(_ehash(out["errors"]))
        if max_seconds is not None and wall > max_seconds and i < n_batches:
            budget_hit = True
            break

    fail = np.concatenate(fails)
    conv = np.concatenate(convs)
    it = np.concatenate(iters)
    total_it = int(it.sum())
    if outputs_path is not None:
        Path(outputs_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            outputs_path,
            fail=fail,
            converged=conv,
            found_count=np.concatenate(founds),
            iterations=it.astype(np.int32),
            weights=np.concatenate(weights).astype(np.float32),
            ehash=np.concatenate(hashes),
        )
    n_shots = done * per_call * B
    return result(
        n_batches=done,
        n_shots=n_shots,
        warmup_s=warmup_s,
        wall_s=wall,
        shots_per_s=n_shots / wall if wall > 0 else 0.0,
        total_lane_iterations=total_it,
        us_per_lane_iteration=wall * 1e6 / total_it if total_it else 0.0,
        ler=float(fail.mean()),
        conv_rate=float(conv.mean()),
        budget_hit=budget_hit,
        oom=False,
        refill_stats=stats,
    )


def main(argv: list[str] | None = None) -> None:
    """Run one benchmark from the command line and append its result as a JSON line.

    Args:
        argv: Command-line arguments, or None for sys.argv.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--circuit", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=["relay", "rust"], default="relay")
    p.add_argument("--B", type=int, required=True)
    p.add_argument("--n-batches", type=int, required=True)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--outputs", type=Path, default=None)
    p.add_argument("--shots-per-call", type=int, default=None, help="multiple of --B")
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="default",
        help="named decoder settings (see PRESETS); --relay-kwargs is applied on top",
    )
    p.add_argument("--relay-kwargs", default="{}", help="JSON merged into the preset")
    a = p.parse_args(argv)
    if a.n_batches < 1:
        p.error(f"--n-batches must be at least 1, got {a.n_batches}")
    w = load_workload(a.name, a.circuit)
    relay_kwargs = {**PRESETS[a.preset], **json.loads(a.relay_kwargs)}
    r = run_benchmark(
        w,
        DecoderSpec(mode=a.mode, relay_kwargs=relay_kwargs),
        B=a.B,
        n_batches=a.n_batches,
        seed=a.seed,
        outputs_path=a.outputs,
        max_seconds=a.max_seconds,
        shots_per_call=a.shots_per_call,
    )
    row = {**dataclasses.asdict(r), "preset": a.preset, "relay_kwargs": relay_kwargs}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


if __name__ == "__main__":
    main()
