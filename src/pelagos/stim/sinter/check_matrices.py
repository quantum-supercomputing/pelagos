# (C) Copyright IBM 2025, 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

from __future__ import annotations

from dataclasses import dataclass

from scipy.sparse import csc_matrix
import numpy as np

# We use belief matchings utilities to extract the decoding matrices
from beliefmatching import detector_error_model_to_check_matrices


@dataclass
class CheckMatrices:
    check_matrix: csc_matrix
    observables_matrix: csc_matrix
    error_priors: np.ndarray
    syndrome_bias: np.ndarray | None = None
    observables_bias: np.ndarray | None = None
    # Indices of the columns that pruning kept, into the columns before any pruning, or None
    # when no column was pruned (the columns then line up with the input one to one).
    kept_columns: np.ndarray | None = None

    @classmethod
    def from_dem(
        cls,
        dem,
        decomposed_hyperedges: bool | None = None,
        prune_decided_errors: bool = True,
        threshold: float = 0.0,
    ) -> CheckMatrices:
        """Get decoding check matrices from dem.

        Args:
            dem: Detector error model to extract matrices from.
            decomposed_hyperedges: If errors have been decomposed we return only the remaining errors impacting observables.
                If none, we try to detect if decomposable to reduce decoding time.
            prune_decided_errors: Prune decided errors at construction time.
            threshold: A threshold magnitude to clamp probabilities of 0+threshold -> 0 and 1-threshold -> 1 for error pruning.
                Must satisfy ``0 <= threshold < 0.5`` when pruning (see ``prune_decided_errors``).

        Raises:
            ValueError: If the dem is not decomposable as requested, or if pruning with a
                ``threshold`` outside ``[0, 0.5)``.
        """
        # We use belief matchings utilities to extract the decoding matrices
        try:
            dem_matrices = detector_error_model_to_check_matrices(
                dem,
                allow_undecomposed_hyperedges=decomposed_hyperedges is not None
                and not decomposed_hyperedges,
            )
            decomposed_hyperedges = True
        except ValueError as err:
            # the dem was not CSS, try again allowing for undecomposed errors
            if decomposed_hyperedges is None:
                decomposed_hyperedges = False
                dem_matrices = detector_error_model_to_check_matrices(
                    dem, allow_undecomposed_hyperedges=True
                )
            else:
                raise ValueError("The input dem is not decomposable") from err

        if decomposed_hyperedges:
            observables_matrix = dem_matrices.edge_observables_matrix
            check_matrix = dem_matrices.edge_check_matrix
            error_priors = _edge_priors(dem_matrices.hyperedge_to_edge_matrix, dem_matrices.priors)
        else:
            observables_matrix = dem_matrices.observables_matrix
            check_matrix = dem_matrices.check_matrix
            error_priors = dem_matrices.priors

        check_matrices = cls(
            check_matrix=check_matrix,
            observables_matrix=observables_matrix,
            error_priors=error_priors.astype(np.float64),
        )
        if prune_decided_errors:
            check_matrices = check_matrices.prune_decided_errors(threshold=threshold)

        return check_matrices

    def prune_decided_errors(self, threshold: float = 0.0) -> CheckMatrices:
        """Prune decided errors from the check matrices.

        Mechanisms with prior at most ``threshold`` are dropped as never occurring, and
        mechanisms with prior at least ``1 - threshold`` are dropped as always occurring.
        The always-occurring mechanisms are recorded in ``syndrome_bias`` (detector
        parity, shape ``[num_detectors]``) and ``observables_bias`` (observable parity,
        shape ``[num_observables]``), both ``None`` when there are none. The decoder does
        not apply them: callers XOR ``syndrome_bias`` into each syndrome before decoding
        and ``observables_bias`` into each predicted observable vector after it.

        ``kept_columns`` lists the remaining columns as indices into the columns before
        pruning (``None`` when nothing is pruned). Callers that sample per-mechanism errors
        instead of syndromes (for example stim's ``return_errors=True`` on an undecomposed
        DEM) select ``errors[:, kept_columns]``: the dropped mechanisms' bits are constant, so
        the kept columns then give the syndromes and observables up to the two biases.

        Args:
            threshold: A threshold magnitude to clamp probabilities of 0+threshold -> 0 and 1-threshold -> 1 for error pruning.
                Must satisfy ``0 <= threshold < 0.5``: at 0.5 or more the two ranges overlap and a
                mechanism would be both dropped as never occurring and folded into the biases.

        Raises:
            ValueError: If ``threshold`` is outside ``[0, 0.5)``.
        """
        if not 0.0 <= threshold < 0.5:
            raise ValueError(f"threshold must satisfy 0 <= threshold < 0.5, got {threshold}")
        to_zero = np.argwhere(self.error_priors <= 0.0 + threshold).reshape(-1)
        to_one = np.argwhere(self.error_priors >= 1.0 - threshold).reshape(-1)

        if len(to_one):
            syndrome_bias = _column_parity(self.check_matrix, to_one)
            observables_bias = _column_parity(self.observables_matrix, to_one)
        else:
            syndrome_bias = None
            observables_bias = None

        prune = np.concatenate([to_zero, to_one])
        keep = np.where(np.logical_not(np.isin(np.arange(len(self.error_priors)), prune)))[0]
        check_matrix = self.check_matrix[:, keep]
        observables_matrix = self.observables_matrix[:, keep]
        error_priors = self.error_priors[keep]
        if len(prune):
            before = self.kept_columns if self.kept_columns is not None else np.arange(len(self.error_priors))
            kept_columns = before[keep]
        else:
            kept_columns = self.kept_columns

        return CheckMatrices(
            check_matrix=check_matrix,
            observables_matrix=observables_matrix,
            error_priors=error_priors,
            syndrome_bias=syndrome_bias,
            observables_bias=observables_bias,
            kept_columns=kept_columns,
        )


def _edge_priors(hyperedge_to_edge_matrix, priors: np.ndarray) -> np.ndarray:
    """Return the probability that each edge flips, from the hyperedges that decompose onto it.

    Independent hyperedges that share an edge flip it in XOR, so an edge used by hyperedges of
    priors ``p_i`` has probability ``(1 - prod(1 - 2 p_i)) / 2``. Their plain sum overstates
    it and can reach 1 or more, which made ``prune_decided_errors`` drop an uncertain edge as
    always occurring (#16). An edge used by a single hyperedge keeps that prior exactly.
    """
    incidence = hyperedge_to_edge_matrix.tocsr()
    priors = np.asarray(priors, dtype=np.float64)
    counts = np.diff(incidence.indptr)
    edge_priors = np.zeros(incidence.shape[0], dtype=np.float64)

    single = counts == 1
    edge_priors[single] = priors[incidence.indices[incidence.indptr[:-1][single]]]

    multi = counts > 1
    if multi.any():
        # One product of (1 - 2 p_i) per non-empty row. Empty rows share their start index
        # with the next row, so each segment ends exactly where its row ends.
        nonempty = counts > 0
        factors = 1.0 - 2.0 * priors[incidence.indices]
        products = np.multiply.reduceat(factors, incidence.indptr[:-1][nonempty])
        edge_priors[multi] = (1.0 - products[multi[nonempty]]) / 2.0
    return edge_priors


def _column_parity(matrix: csc_matrix, columns: np.ndarray) -> np.ndarray:
    """Return the mod-2 sum of the given columns of ``matrix`` as a 1-D uint8 array."""
    return (np.asarray(matrix[:, columns].sum(axis=1)).reshape(-1) % 2).astype(np.uint8)
