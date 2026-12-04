# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Decoding workloads built from stim circuits: matrices, shot sampling and failure counts."""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stim
from scipy.sparse import csr_matrix

from ..stim.sinter.check_matrices import CheckMatrices


def load_circuit(path: Path) -> stim.Circuit:
    """Load a stim circuit from a plain ``.stim`` or a gzipped ``.stim.gz`` file.

    Args:
        path: Circuit file.

    Returns:
        The circuit.
    """
    path = Path(path)
    if path.suffix == ".gz":
        return stim.Circuit(gzip.decompress(path.read_bytes()).decode())
    return stim.Circuit.from_file(str(path))


@dataclass(frozen=True)
class Workload:
    """Check matrix, priors and observables of one circuit's detector error model.

    Attributes:
        name: Short label used in benchmark results.
        circuit_path: Path of the stim circuit file (``.stim`` or ``.stim.gz``).
        H: [C, V] check matrix, CSR, uint8.
        priors: [V] error probabilities.
        obs: [O, V] observables matrix, CSR, uint8.
        syndrome_bias: [C] syndrome bits of pruned always-on errors, or None.
        observables_bias: [O] observable bits of pruned always-on errors, or None.
    """

    name: str
    circuit_path: Path
    H: csr_matrix
    priors: np.ndarray
    obs: csr_matrix
    syndrome_bias: np.ndarray | None
    observables_bias: np.ndarray | None


def load_workload(name: str, circuit_path: Path) -> Workload:
    """Build a workload from a stim circuit file.

    Args:
        name: Label stored in the workload.
        circuit_path: Path of the stim circuit (``.stim`` or ``.stim.gz``).

    Returns:
        The workload, from the circuit's detector error model (hyperedges kept).
    """
    circuit = load_circuit(circuit_path)
    dem = circuit.detector_error_model()
    cm = CheckMatrices.from_dem(dem)

    def _bias(x: np.ndarray | None) -> np.ndarray | None:
        return None if x is None else np.asarray(x, dtype=np.uint8).reshape(-1)

    return Workload(
        name=name,
        circuit_path=Path(circuit_path),
        H=csr_matrix(cm.check_matrix, dtype=np.uint8),
        priors=np.asarray(cm.error_priors, dtype=np.float64),
        obs=csr_matrix(cm.observables_matrix, dtype=np.uint8),
        syndrome_bias=_bias(cm.syndrome_bias),
        observables_bias=_bias(cm.observables_bias),
    )


def sample_shots(w: Workload, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample shots from the workload's circuit.

    Args:
        w: Workload.
        n: Number of shots.
        seed: Sampler seed; the same seed gives the same shots.

    Returns:
        (syndromes [n, C] uint8 with ``syndrome_bias`` applied, observable flips [n, O] uint8).
    """
    circuit = load_circuit(w.circuit_path)
    sampler = circuit.compile_detector_sampler(seed=seed)
    det, obs = sampler.sample(n, separate_observables=True)
    syndromes = det.astype(np.uint8)
    if w.syndrome_bias is not None:
        syndromes ^= w.syndrome_bias[None, :]
    return syndromes, obs.astype(np.uint8)


def shot_batches(
    w: Workload,
    B: int,
    n_batches: int,
    seed: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield n_batches batches of B shots drawn one batch at a time from one sampler.

    The same seed gives the same sequence of batches.

    Args:
        w: Workload.
        B: Shots per batch.
        n_batches: Number of batches.
        seed: Sampler seed.

    Yields:
        (syndromes [B, C] uint8 with ``syndrome_bias`` applied, observable flips [B, O] uint8).
    """
    circuit = load_circuit(w.circuit_path)
    sampler = circuit.compile_detector_sampler(seed=seed)
    for _ in range(n_batches):
        det, obs = sampler.sample(B, separate_observables=True)
        syndromes = det.astype(np.uint8)
        if w.syndrome_bias is not None:
            syndromes ^= w.syndrome_bias[None, :]
        yield syndromes, obs.astype(np.uint8)


def logical_failures(
    w: Workload,
    errors: np.ndarray,
    obs_flips: np.ndarray,
    converged: np.ndarray,
) -> np.ndarray:
    """Mark shots that are logical failures.

    A shot fails when it did not converge or when the observables predicted from its
    correction differ from the sampled observable flips.

    Args:
        w: Workload.
        errors: [n, V] corrections, uint8.
        obs_flips: [n, O] sampled observable flips.
        converged: [n] bool.

    Returns:
        [n] bool failure mask.
    """
    predicted = (w.obs @ errors.astype(np.uint8).T % 2).T.astype(np.uint8)
    if w.observables_bias is not None:
        predicted ^= w.observables_bias[None, :]
    mismatch = (predicted != obs_flips).any(axis=1)
    return np.asarray(~converged.astype(bool) | mismatch, dtype=bool)
