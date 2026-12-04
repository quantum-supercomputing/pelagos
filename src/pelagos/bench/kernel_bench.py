# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Time the c2v and v2c kernels of the Triton relay-BP decoder at a chosen active-lane count."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .throughput import RELAY_DEFAULTS
from .workloads import Workload, load_workload, sample_shots


def _median_us(fn: Any, n_rep: int) -> float:
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(n_rep):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    return float(np.median(times))


def bench_kernels(
    w: Workload,
    B: int,
    B_active: int,
    n_rep: int = 50,
    decoder_kwargs: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Median kernel times (µs) for one c2v and one v2c launch with B_active active lanes.

    A throughput-mode RelayBPDecoder decodes one batch of B shots (which resolves the tuned
    configs and fills the device buffers). The first B_active lanes are then marked active
    and each kernel is launched n_rep times on that state.

    Args:
        w: Workload.
        B: Batch size.
        B_active: Number of active lanes, at most B.
        n_rep: Timed launches per kernel.
        decoder_kwargs: RelayBPDecoder keyword arguments overriding the benchmark defaults.

    Returns:
        {"c2v": µs, "v2c": µs}.
    """
    from ..decoder import RelayBPDecoder

    kw: dict[str, Any] = {k: v for k, v in RELAY_DEFAULTS.items()}
    kw.update(decoder_kwargs or {})
    dec = RelayBPDecoder(H_csr=w.H, error_priors=w.priors, **kw)
    s, _ = sample_shots(w, B, seed=0)
    dec.decode(torch.from_numpy(s).cuda())
    torch.cuda.synchronize()
    gpu_id = dec.device_ids[0]
    tensors = dec._allocate_device_tensors(B, gpu_id)
    tensors["active"].zero_()
    tensors["active"][:B_active] = 1
    active_idx = torch.arange(B_active, device=tensors["active"].device, dtype=torch.int32)

    def c2v() -> None:
        dec._launch_c2v_btile(tensors, B, active_idx=active_idx, B_active=B_active)

    def v2c() -> None:
        dec._launch_v2c_btile(tensors, B, True, active_idx=active_idx, B_active=B_active)

    return {"c2v": _median_us(c2v, n_rep), "v2c": _median_us(v2c, n_rep)}


def main(argv: list[str] | None = None) -> None:
    """Print kernel times for each requested active-lane count as JSON lines.

    Args:
        argv: Command-line arguments, or None for sys.argv.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--circuit", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--B", type=int, required=True)
    p.add_argument("--B-active", default="")
    p.add_argument("--n-rep", type=int, default=50)
    p.add_argument("--decoder-kwargs", default="{}")
    a = p.parse_args(argv)
    w = load_workload(a.name, a.circuit)
    kwargs = json.loads(a.decoder_kwargs)
    for ba in [int(x) for x in a.B_active.split(",") if x] or [a.B]:
        r = bench_kernels(w, a.B, ba, n_rep=a.n_rep, decoder_kwargs=kwargs)
        print(json.dumps({"workload": a.name, "B": a.B, "B_active": ba, **kwargs, **r}))


if __name__ == "__main__":
    main()
