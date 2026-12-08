# (C) Copyright IBM 2025, 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Relay-BP-S decoder with Triton GPU kernels.

This module implements the Relay-BP (Relay Belief Propagation) algorithm for quantum error correction
using GPU-accelerated Triton kernels. The algorithm performs ensemble decoding with disordered memory
strengths to improve decoding performance on quantum error correction codes.

The implementation closely follows the Rust reference implementation in crates/relay_bp/src/bp/,
providing GPU acceleration while maintaining algorithmic fidelity.
"""

import contextlib
import math

import torch
import numpy as np
from scipy.sparse import csr_matrix
from typing import Dict, Optional, Tuple, Union, List, Any
import os
from dataclasses import dataclass

from .graph import CSRGraph
from . import autotune as ac
from .kernels import (
    parity_from_hard_compact_kernel,
    parity_from_hard_compact_with_zero_kernel,
    init_messages_with_priors_EB_kernel,
    init_sum_nu_state_kernel,
    c2v_min_sum_btile_kernel,
    v2c_and_gamma_btile_kernel,
    v2c_and_gamma_vtile_kernel,
    check_ok_from_par_kernel,
    reduce_all_ge_kernel,
    freeze_finished_lanes_kernel,
    unfreeze_finished_lanes_kernel,
    count_active_blocks_kernel,
    compact_active_indices_kernel,
    check_and_select_kernel,
    dtype_str_to_enum,
)
from .utils import (
    compute_log_prior_ratios,
    sample_gamma_uniform,
    sample_gamma_scalar,
    sample_gamma_per_variable,
    GAMMA_DRAW_MODES,
    validate_error_priors,
    validate_csr_matrix,
    bitpack_errors,
)
from .autotune import (
    V2C_BTILE_BLOCK_SIZE,
    build_parity_configs,
    build_init_messages_configs,
    build_c2v_btile_configs,
    build_v2c_btile_configs,
    build_v2c_vtile_configs,
    build_c2v_tail_configs,
    build_check_select_configs,
)


def _clone_bench_state(args: Tuple, meta_base: Dict[str, Any]) -> Tuple[Tuple, Dict[str, Any]]:
    """Return (args, meta_base) with every tensor replaced by a scratch clone.

    Autotuning benchmarks a kernel by launching it repeatedly on the argument
    tensors it is handed.
    """
    seen: Dict[int, torch.Tensor] = {}

    def _clone(x):
        if not isinstance(x, torch.Tensor):
            return x
        key = id(x)
        hit = seen.get(key)
        if hit is None:
            hit = x.clone()
            seen[key] = hit
        return hit

    cloned_args = tuple(_clone(a) for a in args)
    cloned_meta = {k: _clone(v) for k, v in meta_base.items()}
    return cloned_args, cloned_meta


# Values accepted by ``unconverged_correction``.
UNCONVERGED_CORRECTIONS = ("first_leg", "last_leg")


@dataclass
class PerfCfg:
    """Performance configuration for kernel tuning.

    Stores fallback kernel parameters; autotuning overrides them.
    """

    msg_dtype: str
    btile: int
    rows_per_chk: int
    rows_per_var: int
    c2v_block: int
    c2v_warps: int
    c2v_stages: int
    v2c_block: int
    v2c_warps: int
    v2c_stages: int


class RelayBPDecoder:
    """Relay-BP-S decoder with Triton GPU kernels.

    Implements the Relay-BP (Relay Belief Propagation) algorithm for quantum error correction
    using GPU-accelerated message passing. The algorithm uses ensemble decoding with disordered
    memory strengths (gamma mixing) to improve decoding performance on quantum error correction codes.

    This implementation closely follows the Rust reference in crates/relay_bp/src/bp/relay.rs
    and crates/relay_bp/src/bp/min_sum.rs, providing GPU acceleration while maintaining
    algorithmic fidelity to the original min-sum belief propagation with memory.

    Key features:
    - Batch processing for multiple syndrome samples
    - Support for both plain BP and Relay-BP algorithms
    - Configurable min-sum parameters (alpha, beta)
    - Memory strength (gamma) mixing for ensemble decoding
    - Early stopping after finding stop_nconv valid solutions
    - Optional explicit per-leg gamma matrices (K×V) for deterministic relay legs
    - unconverged_correction selects the correction for a lane with no valid solution:
      the hard decision at the end of the first leg ("first_leg", default) or of the last
      leg that ran ("last_leg")
    """

    def __init__(
        self,
        H_csr: csr_matrix,
        error_priors: np.ndarray,
        pre_iter: int = 80,
        num_sets: int = 100,
        set_max_iter: int = 60,
        gamma0: float = 0.65,
        gamma_dist_interval: Tuple[float, float] = (-0.24, 0.66),
        stop_nconv: int = 5,
        normalized_min_sum_alpha: Optional[float] = None,
        offset_min_sum_beta: Optional[float] = None,
        data_type: str = "float32",
        device: Union[str, List[int], int] = [0],
        seed: int = 1234,
        gamma_draw: str = "broadcast",
        bitpack_output: bool = False,
        algo: Optional[str] = None,  # "relay" or "plain"
        alpha_iteration_scaling_factor: Optional[float] = 1.0,
        explicit_gammas: Optional[np.ndarray] = None,
        gamma_dist_interval_by_error: Optional[np.ndarray] = None,
        unconverged_correction: str = "first_leg",
        v2c_kernel: str = "vtile",
        tail_max_active: int = 64,
        done_check_interval: int = 64,
        msg_layout: str = "slot",
        c2v_msg: str = "code",
        recompact_frac: float = 0.0,
        parity: str = "gather",
        mu_dtype: str = "same",
        sum_nu: Optional[bool] = None,
        overlap_select: bool = False,
        refill: Optional[bool] = None,
        refill_slots: Optional[int] = None,
        refill_interval: int = 8,
    ):
        """Initialize Relay-BP decoder.

        Args:
            H_csr: Check matrix (C x V) in CSR format representing the quantum code's
                   stabilizer generators. Each row is a check constraint.
            error_priors: [V] error probabilities in (0, 0.5) for each qubit
            pre_iter: T0 - iterations for first set (ordered memory phase)
            num_sets: R - number of relay legs/ensembles (disordered memory phase)
            set_max_iter: Tr - iterations per relay set
            gamma0: γ for first set (ordered memory strength, corresponds to Rust gamma0)
            gamma_dist_interval: (min, max) for disordered γ sampling in relay legs
            stop_nconv: S - number of valid solutions to collect before stopping
            normalized_min_sum_alpha: α for normalized min-sum (0 < α ≤ 1, corresponds to Rust alpha)
            offset_min_sum_beta: β for offset min-sum (mutually exclusive with α)
            data_type: "float16", "float32", or "float64" for uniform precision (storage and computation). Default: "float32".
            device: GPU device selection. Can be:
                - List[int]: Explicit device IDs, e.g. [0, 1, 2, 3] for 4 GPUs
                - int: Number of GPUs to auto-detect, e.g. 4 -> [0, 1, 2, 3]
                - str: Legacy support - "auto" or "cuda" -> [0] (single GPU)
                On ROCm builds, PyTorch uses device type "cuda" for ROCm.
            seed: RNG seed for γ sampling (corresponds to Rust seed)
            gamma_draw: how disordered-leg γ is drawn from gamma_dist_interval or
                gamma_dist_interval_by_error. "broadcast": one [1, V] row per leg from
                seed + leg, shared by every shot. "per_row": one [B, V] draw per leg
                from seed + leg, so a shot's γ depends on its row in the batch.
                Ignored when explicit_gammas is set.
            bitpack_output: whether to return packed error bits for memory efficiency
            algo: "relay" or "plain" algorithm mode
            alpha_iteration_scaling_factor: scaling factor for alpha ramp schedule
            explicit_gammas: optional np.ndarray of shape (K, V) providing per-leg, per-variable
                memory strengths γ. Relay leg l (0-based) uses row ((l + 1) % K), the row Rust
                uses for set l + 1. When provided, uniform γ sampling is disabled.
            unconverged_correction: Correction returned for a lane with no valid solution in
                any leg. "first_leg" (default, as in the Rust reference) returns the hard
                decision at the end of the pre-iter leg, or of relay leg 1 when pre_iter is 0.
                "last_leg" returns the hard decision at the end of the last leg that ran.

            v2c_kernel: Variable-to-check kernel. "vtile" (default) runs VBLOCK variables per
                program; "btile" runs one variable per program. Both give bitwise equal
                results.
            tail_max_active: When > 0, the c2v kernel and the "vtile" v2c
                kernel are tuned a second time for this many active lanes, and those configs are
                used for launches with at most this many active lanes (default 64). Results
                are bitwise equal to tail_max_active=0.
            done_check_interval: The host reads the all-lanes-done flag
                after every done_check_interval-th iteration of a leg and after its last
                iteration (default 64). Iterations after all lanes are done leave every lane
                unchanged, so results are bitwise equal for every value >= 1.
            msg_layout: Column of a lane's messages in the [E, *] message buffers. "slot"
                (default) uses the lane's position in the leg's active list with row stride
                min(B, B_active rounded up to 16); "lane" uses the lane index with row stride
                B. Both give bitwise equal results.
            c2v_msg: Storage of check-to-variable messages. "code" (default, requires
                v2c_kernel="vtile") stores one byte per edge (sign and min1/min2 choice) plus
                the two outgoing magnitudes and the parity bit per check; the v2c kernel
                rebuilds each message from them. "full" stores each message. Both give
                bitwise equal results.
            recompact_frac: When > 0, at each host read of the all-done flag
                (see done_check_interval) the active-lane list of the current leg is rebuilt if
                at most recompact_frac of its lanes are still active; with msg_layout="slot" the
                variable-to-check messages move to the new slots. Results are bitwise equal
                for every value in [0, 1).
            parity: How the per-iteration parity check is computed (with v2c_kernel="vtile").
                "gather" (default) sums each check's hard decisions. "sparse" clears a [B, C] parity buffer in c2v and flips it in v2c
                for every variable with hard decision 1. Both give bitwise equal results.
            mu_dtype: Storage of variable-to-check messages. "same" (default) uses data_type.
                "float16" (with c2v_msg="code" and data_type="float32") stores them in fp16,
                saturated to [-60000, 60000]; they are converted to fp32 when loaded and all
                arithmetic stays fp32. Results differ from "same" by the rounding and the
                saturation of those messages.
            overlap_select: Run each
                iteration's parity, select and freeze kernels on a second CUDA stream, and
                launch the next iteration's c2v kernel before they finish (except before a
                host read of the all-done flag). v2c waits for the previous freeze. Results
                are bitwise equal to overlap_select=False.
            refill: None (default) uses refill whenever the decoder settings and the
                decode() call support it and the plain batched loop otherwise; outputs are
                the same either way. True requires refill (unsupported options raise),
                False never uses it. When refill is used, decode keeps a fixed number of shots in flight and starts
                the next shot in a slot as soon as its shot finishes. Requires
                algo="relay", pre_iter >= 1, one GPU,
                gamma_draw="broadcast", a constant or absent
                normalized_min_sum_alpha, overlap_select=False and recompact_frac=0.
                decode then rejects init_posterior,
                init_gamma, skip_relay_legs, pre_iter_override, return_last_posterior and
                prior_llr. Per-shot outputs are bitwise equal to refill=False.
                Default False.
            refill_slots: Number of shots in flight with refill (>= 1). None (default) picks
                min(2048, the int32 limit 2**31 // E), rounded down to a multiple of 64 so a
                64-lane tile of a message row is two whole 128-byte lines.
            refill_interval: Iterations between slot-refill steps when refill=True (>= 1).
            sum_nu: Keep the variable-to-check messages implicit: the v2c kernel stores the
                per-variable mixed belief and nu sum in a [V, B] variable-major layout instead
                of the per-edge muT rows, and the c2v kernel rebuilds mu from them. The
                arithmetic and its order are unchanged, so results are bitwise equal; it
                removes the [E, B] muT store and turns the muT read into two lane-contiguous
                gathers. None (default) turns it on with v2c_kernel="vtile" and off with
                "btile"; True requires v2c_kernel="vtile"; False keeps the muT rows.

        Raises:
            ValueError: If unconverged_correction is not one of UNCONVERGED_CORRECTIONS, or
                v2c_kernel is not "btile" or "vtile", tail_max_active < 0, or
                done_check_interval < 1, or msg_layout is not "lane" or "slot", or c2v_msg is
                not "full" or "code", or is "code" without v2c_kernel="vtile", or
                refill=True with an unsupported option (see ``refill``).
        """
        if c2v_msg not in ("full", "code"):
            raise ValueError(f"c2v_msg must be 'full' or 'code' (got {c2v_msg!r})")
        if c2v_msg == "code" and v2c_kernel != "vtile":
            raise ValueError(
                "c2v_msg='code' (the default) requires v2c_kernel='vtile'; "
                "set c2v_msg='full' to use v2c_kernel='btile'"
            )
        self._c2v_code = c2v_msg == "code"
        if not 0.0 <= float(recompact_frac) < 1.0:
            raise ValueError(f"recompact_frac must be in [0, 1) (got {recompact_frac})")
        self._recompact_frac = float(recompact_frac)
        if parity not in ("gather", "sparse"):
            raise ValueError(f"parity must be 'gather' or 'sparse' (got {parity!r})")
        if parity == "sparse" and v2c_kernel != "vtile":
            raise ValueError("parity='sparse' requires v2c_kernel='vtile'")
        self._sparse_par = parity == "sparse"
        if mu_dtype not in ("same", "float16"):
            raise ValueError(f"mu_dtype must be 'same' or 'float16' (got {mu_dtype!r})")
        if mu_dtype == "float16" and (c2v_msg != "code" or data_type != "float32"):
            raise ValueError("mu_dtype='float16' requires c2v_msg='code' and data_type='float32'")
        self._mu16 = mu_dtype == "float16"
        if overlap_select and parity == "sparse":
            raise ValueError("overlap_select requires parity='gather'")
        self._overlap = bool(overlap_select)
        self._side_streams: Dict[int, Any] = {}
        self._ev_v2c: Dict[int, Any] = {}
        self._ev_sel: Dict[int, Any] = {}
        self._sel_pending = False
        if msg_layout not in ("lane", "slot"):
            raise ValueError(f"msg_layout must be 'lane' or 'slot' (got {msg_layout!r})")
        self._msg_slot = msg_layout == "slot"
        if int(done_check_interval) < 1:
            raise ValueError(f"done_check_interval must be >= 1 (got {done_check_interval})")
        self._done_check_interval = int(done_check_interval)
        if int(tail_max_active) < 0:
            raise ValueError(f"tail_max_active must be >= 0 (got {tail_max_active})")
        self._tail_max_active = int(tail_max_active)
        self._rc_c2v_tail: Optional[Tuple[int, int, int, int]] = None
        self._rc_v2c_vt_tail: Optional[Tuple[int, int, int, int]] = None
        if v2c_kernel not in ("btile", "vtile"):
            raise ValueError(f"v2c_kernel must be 'btile' or 'vtile' (got {v2c_kernel!r})")
        self._v2c_kernel = v2c_kernel
        if sum_nu is True and v2c_kernel != "vtile":
            raise ValueError("sum_nu=True requires v2c_kernel='vtile'")
        self._sum_nu = v2c_kernel == "vtile" if sum_nu is None else bool(sum_nu)
        if unconverged_correction not in UNCONVERGED_CORRECTIONS:
            raise ValueError(
                f"unconverged_correction must be one of {UNCONVERGED_CORRECTIONS} "
                f"(got {unconverged_correction!r})"
            )
        self.unconverged_correction = unconverged_correction
        # Validate inputs
        validate_csr_matrix(H_csr)
        error_priors = validate_error_priors(error_priors)

        if normalized_min_sum_alpha is not None and offset_min_sum_beta is not None:
            raise ValueError("Cannot specify both normalized_min_sum_alpha and offset_min_sum_beta")

        # Allow alpha==0.0 to enable the ramp schedule (Rust-like semantics)
        if normalized_min_sum_alpha is not None and not (0 <= normalized_min_sum_alpha <= 1):
            raise ValueError("normalized_min_sum_alpha must be in [0, 1]")

        if offset_min_sum_beta is not None and offset_min_sum_beta < 0:
            raise ValueError("offset_min_sum_beta must be >= 0")
        # Store parameters
        self.H_csr = H_csr
        self.error_priors = error_priors
        self.pre_iter = pre_iter
        self.num_sets = num_sets
        self.set_max_iter = set_max_iter
        self.gamma0 = gamma0
        self.gamma_dist_interval = gamma_dist_interval
        self.stop_nconv = stop_nconv
        self.normalized_min_sum_alpha = normalized_min_sum_alpha
        self.offset_min_sum_beta = offset_min_sum_beta

        # Unified dtype system: support float16, float32, float64
        _dtype_aliases = {
            "float": "float32",
            "half": "float16",
            "double": "float64",
            "fp16": "float16",
            "fp32": "float32",
            "fp64": "float64",
        }
        data_type = _dtype_aliases.get(data_type, data_type)
        if data_type not in ("float16", "float32", "float64"):
            raise ValueError(
                f"data_type must be 'float16', 'float32', or 'float64', got {data_type}"
            )

        self.dtype_str = data_type
        self.dtype = {
            "float16": torch.float16,
            "float32": torch.float32,
            "float64": torch.float64,
        }[data_type]
        # Cache enum once to avoid recomputing it on every kernel launch
        self._dtype_enum = dtype_str_to_enum(self.dtype_str)
        # Parse device specification to list of device IDs
        self.device_ids = self._parse_device_spec(device)
        self.num_gpus = len(self.device_ids)

        # Detect backend (CUDA or ROCm) - PyTorch uses "cuda" device type for both.
        has_gpu = bool(torch.cuda.is_available())
        is_rocm = getattr(torch.version, "hip", None) is not None
        is_cuda_drv = torch.version.cuda is not None
        if not has_gpu:
            raise RuntimeError(
                "GPU not available (install a GPU-enabled PyTorch build: CUDA or ROCm)"
            )
        # Track backend for logging/metrics only (device type is always "cuda" for both CUDA and ROCm)
        self._backend = "rocm" if (is_rocm and not is_cuda_drv) else "cuda"
        # Device type string for PyTorch (works for both CUDA and ROCm)
        self.device_type = "cuda"
        # Cache per-GPU device strings to avoid rebuilding on every use
        self._device_strs: Dict[int, str] = {
            gpu_id: f"{self.device_type}:{gpu_id}" for gpu_id in self.device_ids
        }

        self.seed = seed
        if gamma_draw not in GAMMA_DRAW_MODES:
            raise ValueError(f"gamma_draw must be one of {GAMMA_DRAW_MODES}; got {gamma_draw!r}")
        self.gamma_draw = gamma_draw
        self.bitpack_output = bitpack_output
        # Normalize separate axes
        algo_norm = algo
        if algo_norm not in ("relay", "plain"):
            raise ValueError(f"Unknown algo '{algo_norm}'. Use 'relay' or 'plain'.")
        self.algo = algo_norm

        self.alpha_iteration_scaling_factor = float(alpha_iteration_scaling_factor or 1.0)

        # Explicit gammas (for relay legs only). Replicate on each GPU as [K,V] fp32.
        self.explicit_gammas_per_gpu = None
        if explicit_gammas is not None:
            eg = np.asarray(explicit_gammas, dtype=np.float32)
            if eg.ndim != 2 or eg.shape[1] != int(H_csr.shape[1]):
                raise ValueError(f"explicit_gammas must have shape (K, V={int(H_csr.shape[1])})")
            # Replicate on each GPU
            self.explicit_gammas_per_gpu = []
            for gpu_id in self.device_ids:
                device_str = self._device_strs[gpu_id]
                eg_gpu = torch.from_numpy(eg).to(device_str, dtype=self.dtype)
                self.explicit_gammas_per_gpu.append(eg_gpu)

        # Per-variable gamma intervals (local gammas feature).
        # Mirrors Rust `gamma_dist_interval_by_error` behavior in crates/relay_bp/src/bp/relay.rs.
        # Stored as [V, 2] tensors (low, high) replicated per GPU.
        self.gamma_dist_interval_by_error_per_gpu = None
        if gamma_dist_interval_by_error is not None:
            gd = np.asarray(gamma_dist_interval_by_error, dtype=np.float32)
            V = int(H_csr.shape[1])
            if gd.ndim != 2 or gd.shape[0] != V or gd.shape[1] != 2:
                raise ValueError(
                    f"gamma_dist_interval_by_error must have shape (V={V}, 2), got {tuple(gd.shape)}"
                )
            if np.any(gd[:, 0] > gd[:, 1]):
                raise ValueError(
                    "gamma_dist_interval_by_error: lower bounds must be <= upper bounds"
                )
            self.gamma_dist_interval_by_error_per_gpu = []
            for gpu_id in self.device_ids:
                device_str = self._device_strs[gpu_id]
                gd_gpu = torch.from_numpy(gd).to(device_str, dtype=self.dtype)
                self.gamma_dist_interval_by_error_per_gpu.append(gd_gpu)

        # Create graph on each GPU (read-only, can be replicated).
        self.graphs = []
        for gpu_id in self.device_ids:
            device_str = self._device_strs[gpu_id]
            self.graphs.append(CSRGraph(H_csr, device_str))

        # Set graph shape info
        self.C, self.V = self.graphs[0].C, self.graphs[0].V
        self.E = self.graphs[0].E

        # Compute log prior ratios (Rust: log_prior_ratios)
        log_ratios = compute_log_prior_ratios(error_priors)
        # Replicate log_prior_ratios on each GPU
        self.log_prior_ratios_per_gpu = []
        for gpu_id in self.device_ids:
            device_str = self._device_strs[gpu_id]
            # Use unified dtype for log_prior_ratios
            log_prior = (
                torch.from_numpy(log_ratios).to(device_str, dtype=self.dtype).unsqueeze(0)
            )  # [1, V]
            self.log_prior_ratios_per_gpu.append(log_prior)

        # Precompute decoding weights for solution selection (matches Rust decoding_quality)
        # Weight = sum of log-priors for error bits, used to select best solutions
        # Rust: decoding_quality += log_prior_ratios[i] when errors[i] == 1 and is_finite(log_prior_ratios[i])
        # log_prior_ratios can be negative when error probability > 0.5
        # Use first GPU's log_prior_ratios (all are identical)
        wj = (
            self.log_prior_ratios_per_gpu[0]
            .squeeze(0)
            .to(self._device_strs[self.device_ids[0]], dtype=self.dtype)
        )  # [V]
        # Filter finite values: set non-finite to 0 (matches Rust's is_finite check)
        wj = torch.where(torch.isfinite(wj), wj, torch.zeros_like(wj))
        self.wj = wj.contiguous()
        # Cache wj on each GPU to avoid .to(...) on every selection call
        self.wj_per_gpu: Dict[int, torch.Tensor] = {}
        for gpu_id in self.device_ids:
            device_str = self._device_strs[gpu_id]
            self.wj_per_gpu[gpu_id] = self.wj.to(device_str)


        self._refill_mode = refill  # None: auto, True: required, False: off
        if refill_slots is None:
            cap = (2**31 - 1) // self.E if self.E > 0 else 2048
            refill_slots = max(64, min(2048, cap) // 64 * 64) if cap >= 64 else max(1, cap)
        self.refill_slots = int(refill_slots)
        self.refill_interval = int(refill_interval)
        self.last_refill_stats: Dict[str, float] = {}
        if refill is True:
            self._validate_refill_options()
        self.refill = refill is True or (refill is None and not self._refill_unsupported())

        # Performance configuration (fallback values, overridden by autotuning)
        self.cfg = PerfCfg(
            msg_dtype=self.dtype_str,
            btile=64,  # fallback only; tuned meta overrides
            rows_per_chk=16,  # fallback only
            rows_per_var=16,  # fallback only
            c2v_block=0,
            c2v_warps=0,
            c2v_stages=0,
            v2c_block=0,
            v2c_warps=0,
            v2c_stages=0,
        )

        # Set up RNG
        torch.manual_seed(seed)

        # Pre-allocate device tensors (will be allocated in decode)
        # Per-GPU tensor caches for multi-GPU support
        self._device_tensors_per_gpu = {gpu_id: {} for gpu_id in self.device_ids}

        # Optional logging for cached tuning usage
        self._tune_log = os.getenv("RELAY_TUNE_VERBOSE", "0") == "1"
        self._tune_logged: set[str] = set()

    def override_llr_columns(self, cols, value):
        """Override the prior log-likelihood-ratio (LLR) on specific variable cols.

        The per-variable prior LLR is ln((1-p)/p). Building from an
        error_priors probability cannot express a belief that a fault did
        fire, because priors are clipped to <= 0.5 (LLR >= 0). This method
        writes such values directly into the kernel's init-LLR tensor
        (log_prior_ratios_per_gpu) and the solution-selection weights
        (wj / wj_per_gpu), bypassing the clip. Useful for staged decoding
        schemes that set per-column priors between rounds.

        Args:
            cols: 1-D int array of variable (column) indices to override.
            value: LLR to write. Negative => biased toward firing. Either a
                scalar (same LLR on all cols) or a length-len(cols) array
                (per-column graded LLRs, e.g. confidence-graded conditioning).

        Returns:
            A restore-callable that reverts exactly these entries to their
            previous values when invoked (so callers can patch-per-shot then
            restore cheaply, no decoder rebuild).
        """
        cols = np.asarray(cols, dtype=np.int64)
        # Save all originals before writing anything: self.wj and
        # wj_per_gpu[gpu] may alias the same tensor (single-GPU case), so
        # interleaving save/write would capture already-overwritten values.
        saved_lpr = [
            (gpu_idx, lpr[0, cols].clone())
            for gpu_idx, lpr in enumerate(self.log_prior_ratios_per_gpu)
        ]
        saved_wj = {gpu_id: wj[cols].clone() for gpu_id, wj in self.wj_per_gpu.items()}
        saved_self_wj = self.wj[cols].clone()

        # value may be a scalar (broadcasts) or a length-len(cols) array
        # (per-column LLRs supplied by a caller).
        # Cast per-tensor to match device/dtype before advanced-index assign.
        for gpu_idx, lpr in enumerate(self.log_prior_ratios_per_gpu):
            lpr[0, cols] = torch.as_tensor(value, dtype=lpr.dtype, device=lpr.device)
        for gpu_id, wj in self.wj_per_gpu.items():
            wj[cols] = torch.as_tensor(value, dtype=wj.dtype, device=wj.device)
        self.wj[cols] = torch.as_tensor(value, dtype=self.wj.dtype, device=self.wj.device)

        def _restore():
            for gpu_idx, old in saved_lpr:
                self.log_prior_ratios_per_gpu[gpu_idx][0, cols] = old
            for gpu_id, old in saved_wj.items():
                self.wj_per_gpu[gpu_id][cols] = old
            self.wj[cols] = saved_self_wj

        return _restore

    @staticmethod
    def _select_bench_check_ok(tensors: Dict) -> torch.Tensor:
        """check_ok input for tuning check_and_select_kernel.

        A [B, C] uint8 tensor with all checks satisfied for lanes b with b % 64 == 0 and none
        for the others, so the benchmark includes the weight pass over V on a few lanes.
        """
        ok = torch.zeros_like(tensors["check_ok"])
        ok[::64] = 1
        return ok

    def _get_tuned_meta(
        self,
        *,
        kernel_name: str,
        problem_key: Dict[str, Any],
        build_cfgs_fn,
        kernel,
        grid,
        args: Tuple,
        meta_base: Dict[str, Any],
        number: int = 20,
        grid_fn=None,
        log_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Shared helper for cache-based autotuning.

        Wraps the common pattern:
          - try_get_saved
          - bench_and_select if missing
          - set_saved
          - optional one-time logging via self._tune_log / self._tune_logged
        """
        saved = ac.try_get_saved(kernel_name, problem_key)
        if saved is None:
            cfgs = [
                dict(c.kwargs, num_warps=c.num_warps, num_stages=c.num_stages)
                for c in build_cfgs_fn()
            ]
            # Tune on scratch clones so benchmarking is side-effect free.
            bench_args, bench_meta = _clone_bench_state(args, meta_base)
            best = ac.bench_and_select(
                kernel=kernel,
                grid=grid,
                args=bench_args,
                meta_base=bench_meta,
                configs=cfgs,
                number=number,
                grid_fn=grid_fn,
            )
            del bench_args, bench_meta
            ac.set_saved(kernel_name, problem_key, best)
            saved = best

        name = log_name or kernel_name
        if self._tune_log and name not in self._tune_logged:
            config_summary = {}
            for key in [
                "BLOCK_SIZE",
                "ROWS_PER_CHK",
                "ROWS_PER_VAR",
                "BTILE",
                "BLOCK_C",
                "BLOCK_V",
                "num_warps",
                "num_stages",
            ]:
                if key in saved:
                    config_summary[key] = saved[key]
            config_str = f" config={config_summary}" if config_summary else ""
            print(
                f"[relay-bp-triton][{name}] Using cached meta from {ac.DEFAULT_CACHE} key={problem_key}{config_str}"
            )
            self._tune_logged.add(name)

        return saved

    def _resolve_configs(self, B, tensors, graph, gpu_idx):
        """Resolve all autotuning configs once per decode call."""
        device_str = self._device_strs[self.device_ids[gpu_idx]]
        log_prior_ratios = self.log_prior_ratios_per_gpu[gpu_idx]
        alpha = self.normalized_min_sum_alpha or 0.0
        beta = self.offset_min_sum_beta or 0.0
        use_alpha = self.normalized_min_sum_alpha is not None
        use_beta = self.offset_min_sum_beta is not None

        # Full-batch active index for benchmarking
        active_idx = torch.arange(B, device=device_str, dtype=torch.int32)
        B_active = B

        self._resolve_throughput_configs(
            B,
            B_active,
            active_idx,
            tensors,
            graph,
            gpu_idx,
            device_str,
            log_prior_ratios,
            alpha,
            beta,
            use_alpha,
            use_beta,
        )

    def _resolve_throughput_configs(
        self,
        B,
        B_active,
        active_idx,
        tensors,
        graph,
        gpu_idx,
        device_str,
        log_prior_ratios,
        alpha,
        beta,
        use_alpha,
        use_beta,
    ):
        """Resolve autotuning configs for throughput (btile) mode."""
        # --- C2V btile ---
        c2v_key = {
            "B": B,
            "C": self.C,
            "E": self.E,
            "dtype": self.dtype_str,
            "sparsity_hash": graph.sparsity_hash,
        }
        if self._msg_slot:
            c2v_key["msg_layout"] = "slot"
        if self._c2v_code:
            c2v_key["c2v_msg"] = "code"
        if self._mu16:
            c2v_key["mu_dtype"] = "float16"
        if self._sum_nu:
            c2v_key["sum_nu"] = True

        def _c2v_grid_fn(cfg):
            bt = int(cfg.get("BTILE", self.cfg.btile))
            return (self.C, (B_active + bt - 1) // bt)

        saved = self._get_tuned_meta(
            kernel_name="c2v_min_sum_btile_kernel",
            problem_key=c2v_key,
            build_cfgs_fn=build_c2v_btile_configs,
            kernel=c2v_min_sum_btile_kernel,
            grid=(self.C, 1),
            args=(
                tensors["muT"],
                tensors["nuT"],
                graph.chk_ptr,
                graph.chk_edges,
                tensors["syndrome"],
                active_idx,
                tensors["active"],
            ),
            meta_base=dict(
                B=B,
                B_active=B_active,
                S=self._msg_stride(B, B_active),
                MSG_SLOT=self._msg_slot,
                **self._code_kwargs(tensors, graph, with_edge_chk=False),
                **self._c2v_sum_nu_kwargs(tensors, graph),
                C=self.C,
                E=self.E,
                alpha=alpha,
                beta=beta,
                use_alpha=use_alpha,
                use_beta=use_beta,
                dtype_enum=self._dtype_enum,
            ),
            number=20,
            grid_fn=_c2v_grid_fn,
            log_name=f"c2v_min_sum_btile_kernel[gpu={gpu_idx}]",
        )
        self._rc_c2v_btile = int(saved.get("BTILE", self.cfg.btile))
        self._rc_c2v_block = int(saved.get("BLOCK_SIZE", 64))
        self._rc_c2v_warps = int(saved.get("num_warps", 0))
        self._rc_c2v_stages = int(saved.get("num_stages", 0))

        # --- V2C btile ---
        v2c_key = {
            "B": B,
            "V": self.V,
            "E": self.E,
            "dtype": self.dtype_str,
            "WRITE_HARD": True,
            "sparsity_hash": graph.sparsity_hash,
            "BLOCK_SIZE": V2C_BTILE_BLOCK_SIZE,
        }

        def _v2c_grid_fn(cfg):
            bt = int(cfg.get("BTILE", self.cfg.btile))
            return (self.V, (B_active + bt - 1) // bt)

        if self._sum_nu:
            # sum_nu implies v2c_kernel="vtile", which never launches the btile v2c kernel
            # (its config only sizes a grid the vtile path replaces). Tuning it would write
            # the [E, B] muT rows, which sum_nu does not allocate.
            saved = {}
        else:
            saved = self._get_tuned_meta(
                kernel_name="v2c_and_gamma_btile_kernel",
                problem_key=v2c_key,
                build_cfgs_fn=build_v2c_btile_configs,
                kernel=v2c_and_gamma_btile_kernel,
                grid=(self.V, 1),
                args=(
                    tensors["nuT"],
                    tensors["muT"],
                    graph.var_ptr,
                    graph.var_edges,
                    tensors["lambda_"],
                    log_prior_ratios,
                    tensors["gamma"],
                    tensors["posterior_ratios"],
                    tensors["hard_dec"],
                    active_idx,
                    tensors["active"],
                ),
                meta_base=dict(
                    B=B,
                    B_active=B_active,
                    S=self._msg_stride(B, B_active),
                    MSG_SLOT=self._msg_slot,
                    V=self.V,
                    E=self.E,
                    WRITE_HARD=True,
                    WRITE_LAM=False,
                    dtype_enum=self._dtype_enum,
                ),
                number=20,
                grid_fn=_v2c_grid_fn,
                log_name=f"v2c_and_gamma_btile_kernel[gpu={gpu_idx}]",
            )
        self._rc_v2c_btile = int(saved.get("BTILE", self.cfg.btile))
        # Fixed, not tuned: see autotune.V2C_BTILE_BLOCK_SIZE.
        self._rc_v2c_block = V2C_BTILE_BLOCK_SIZE
        self._rc_v2c_warps = int(saved.get("num_warps", 0))
        self._rc_v2c_stages = int(saved.get("num_stages", 0))

        if self._v2c_kernel == "vtile":
            vt_key = {k: v for k, v in v2c_key.items() if k != "BLOCK_SIZE"}
            if self._msg_slot:
                vt_key["msg_layout"] = "slot"
            if self._c2v_code:
                vt_key["c2v_msg"] = "code"
            if self._mu16:
                vt_key["mu_dtype"] = "float16"
            if self._sum_nu:
                vt_key["sum_nu"] = True

            def _v2c_vt_grid_fn(cfg):
                vb = int(cfg["VBLOCK"])
                bt = int(cfg["BTILE"])
                return ((self.V + vb - 1) // vb, (B_active + bt - 1) // bt)

            vt = self._get_tuned_meta(
                kernel_name="v2c_and_gamma_vtile_kernel",
                problem_key=vt_key,
                build_cfgs_fn=build_v2c_vtile_configs,
                kernel=v2c_and_gamma_vtile_kernel,
                grid=(self.V, 1),
                args=(
                    tensors["nuT"],
                    tensors["muT"],
                    graph.var_ptr,
                    graph.var_edges,
                    tensors["lambda_"],
                    log_prior_ratios,
                    tensors["gamma"],
                    tensors["posterior_ratios"],
                    tensors["hard_dec"],
                    active_idx,
                    tensors["active"],
                ),
                meta_base=dict(
                    B=B,
                    B_active=B_active,
                    S=self._msg_stride(B, B_active),
                    MSG_SLOT=self._msg_slot,
                    **self._code_kwargs(tensors, graph, with_edge_chk=True),
                    **self._sum_nu_kwargs(tensors),
                    V=self.V,
                    E=self.E,
                    WRITE_HARD=True,
                    WRITE_LAM=False,
                    dtype_enum=self._dtype_enum,
                ),
                number=20,
                grid_fn=_v2c_vt_grid_fn,
                log_name=f"v2c_and_gamma_vtile_kernel[gpu={gpu_idx}]",
            )
            self._rc_v2c_vt = (
                int(vt["VBLOCK"]),
                int(vt["BTILE"]),
                int(vt.get("num_warps", 1)),
                int(vt.get("num_stages", 1)),
            )

        # --- Parity (shared by compact_with_zero and compact kernels) ---
        parity_key = {
            "B": B,
            "C": self.C,
            "V": self.V,
            "E": self.E,
            "ROWS_PER_CHK": self.cfg.rows_per_chk,
            "dtype": self.dtype_str,
            "sparsity_hash": graph.sparsity_hash,
        }
        parity_meta = dict(B=B, C=self.C, V=self.V, E=self.E, ROWS_PER_CHK=self.cfg.rows_per_chk)
        total = B * self.C
        parity_grid = ((total + self.cfg.rows_per_chk - 1) // self.cfg.rows_per_chk,)

        saved = self._get_tuned_meta(
            kernel_name="parity_from_hard_compact_with_zero_kernel",
            problem_key=parity_key,
            build_cfgs_fn=build_parity_configs,
            kernel=parity_from_hard_compact_with_zero_kernel,
            grid=parity_grid,
            args=(
                tensors["hard_dec"],
                graph.chk_ptr,
                graph.chk_edges,
                graph.edge_var,
                tensors["syndrome"],
                tensors["check_ok"],
                tensors["active"],
            ),
            meta_base=parity_meta,
            number=20,
            log_name=f"parity_from_hard_compact_with_zero_kernel[gpu={gpu_idx}]",
        )
        self._rc_parity_block = int(saved["BLOCK_SIZE"])
        self._rc_parity_warps = int(saved.get("num_warps", 0))
        self._rc_parity_stages = int(saved.get("num_stages", 0))

        # --- Select ---
        gpu_id = self.device_ids[gpu_idx]
        wj_gpu = self.wj_per_gpu[gpu_id]
        select_key = {
            "B": B,
            "C": self.C,
            "V": self.V,
            "dtype": self.dtype_str,
            "sparsity_hash": graph.sparsity_hash,
            "bench": "conv64",
        }

        saved = self._get_tuned_meta(
            kernel_name="check_and_select_kernel",
            problem_key=select_key,
            build_cfgs_fn=build_check_select_configs,
            kernel=check_and_select_kernel,
            grid=(B,),
            args=(
                self._select_bench_check_ok(tensors),
                tensors["posterior_ratios"],
                tensors["hard_dec"],
                wj_gpu,
                tensors["best_weights"],
                tensors["best_errors"],
                tensors["valid_solutions"],
                tensors["found_count"],
                tensors["active"],
            ),
            meta_base=dict(
                B=B,
                C=self.C,
                V=self.V,
                dtype_enum=self._dtype_enum,
                NUM_SOLS=int(self.stop_nconv),
            ),
            number=20,
            grid_fn=lambda _cfg: (B,),
            log_name=f"check_and_select_kernel[gpu={gpu_idx}]",
        )
        self._rc_select_block_c = int(saved.get("BLOCK_C", 256))
        self._rc_select_block_v = int(saved.get("BLOCK_V", 128))
        self._rc_select_warps = int(saved.get("num_warps", 1))

        self._resolve_tail_configs(
            B, B_active, active_idx, tensors, graph, gpu_idx, alpha, beta, use_alpha,
            use_beta, log_prior_ratios, c2v_key,
        )  # fmt: skip

    def _alpha_for(self, t: int) -> float:
        """Normalized min-sum alpha for iteration t of a phase (Rust schedule)."""
        if self.normalized_min_sum_alpha is None:
            return 1.0
        a = float(self.normalized_min_sum_alpha)
        if a == 0.0:
            s = float(self.alpha_iteration_scaling_factor or 1.0)
            return 1.0 - (2.0 ** (-((t + 1) / s)))
        if a < 0.0:
            return 1.0
        return a

    def _wait_select(self) -> None:
        """Make the current stream wait for the last parity/select/freeze on the side stream."""
        if self._sel_pending:
            dev = torch.cuda.current_device()
            torch.cuda.current_stream().wait_event(self._ev_sel[dev])
            self._sel_pending = False

    def _maybe_recompact(
        self, tensors: Dict, B: int, active_idx: torch.Tensor, B_active: int
    ) -> Tuple[torch.Tensor, int]:
        """Rebuild the leg's active-lane list when few of its lanes are still active.

        Keeps the lane order. With slot layout, moves each kept lane's variable-to-check
        messages from its old slot to its new slot.

        Returns:
            The active-lane list and its length (unchanged when no rebuild happens).
        """
        if self._recompact_frac <= 0.0 or B_active <= 1:
            return active_idx, B_active
        keep = tensors["active"].index_select(0, active_idx.long()) != 0
        n = int(keep.sum().item())
        if n == 0 or n > self._recompact_frac * B_active:
            return active_idx, B_active
        old_pos = torch.nonzero(keep).squeeze(1)
        new_idx = active_idx.index_select(0, old_pos).contiguous()
        if self._msg_slot:
            self._move_slot_messages(tensors, B, old_pos, B_active, n)
        return new_idx, n

    def _move_slot_messages(
        self,
        tensors: Dict,
        B: int,
        old_pos: torch.Tensor,
        n_old: int,
        n_new: int,
    ) -> None:
        """Move slot-layout variable-to-check messages to the front of a new active list.

        Reads the muT columns at positions ``old_pos`` of the layout for an active list of
        ``n_old`` lanes and writes them to positions 0 .. len(old_pos) - 1 of the layout for
        an active list of ``n_new`` lanes.

        Args:
            tensors: Device tensors dictionary.
            B: Batch size.
            old_pos: [n] int64 positions in the old active list, n <= n_new.
            n_old: Length of the old active list.
            n_new: Length of the new active list.
        """
        n = int(old_pos.numel())
        s_old = self._msg_stride(B, n_old)
        s_new = self._msg_stride(B, n_new)
        if self._sum_nu:
            from .refill import _move_state_columns

            for t, rows in self._sum_nu_state(tensors):
                _move_state_columns(t, rows, s_old, s_new, old_pos, None, n)
            return
        flat = tensors["muT"].view(-1)
        moved = flat[: self.E * s_old].view(self.E, s_old).index_select(1, old_pos)
        flat[: self.E * s_new].view(self.E, s_new)[:, :n].copy_(moved)

    def _sum_nu_state(self, tensors: Dict) -> List[Tuple[torch.Tensor, int]]:
        """The buffers holding carried message state under SUM_NU, with their row counts.

        These take the place of muT: the per-variable mixed belief and nu sum, plus the
        per-edge messages the c2v kernel rebuilds mu from (the previous check-to-variable
        message, or in code mode the code and its per-check data).
        """
        parts = [(tensors["sn_lam"], self.V), (tensors["sn_sum"], self.V)]
        if self._c2v_code:
            parts += [
                (tensors["nuc"], self.E),
                (tensors["chk_m1"], self.C),
                (tensors["chk_m2"], self.C),
                (tensors["chk_sp"], self.C),
            ]
        else:
            parts.append((tensors["nuT"], self.E))
        return parts

    def _code_kwargs(self, tensors: Dict, graph: "CSRGraph", with_edge_chk: bool) -> Dict:
        """Extra kernel arguments for c2v_msg="code", mu_dtype and parity ({} when all off).

        with_edge_chk is True for the v2c kernel and False for the c2v kernel.
        """
        kw: Dict[str, Any] = {}
        if self._mu16:
            kw["MU16"] = True
        if self._sparse_par:
            kw.update(par=tensors["par"], SPARSE_PAR=True)
            if with_edge_chk:
                kw.update(edge_chk=graph.edge_chk, C=self.C)
        if not self._c2v_code:
            return kw
        kw |= {
            "nuc": tensors["nuc"],
            "chk_m1": tensors["chk_m1"],
            "chk_m2": tensors["chk_m2"],
            "chk_sp": tensors["chk_sp"],
            "CODE": True,
        }
        if with_edge_chk:
            kw["edge_chk"] = graph.edge_chk
        return kw

    def _sum_nu_kwargs(self, tensors: Dict) -> Dict[str, Any]:
        """Extra kernel arguments of the SUM_NU layout ({} when it is off)."""
        if not self._sum_nu:
            return {}
        return {"SUM_NU": True, "sn_lam": tensors["sn_lam"], "sn_sum": tensors["sn_sum"]}

    def _c2v_sum_nu_kwargs(self, tensors: Dict, graph: "CSRGraph") -> Dict[str, Any]:
        """SUM_NU arguments of the c2v kernel: the per-edge variable and, in code mode, check."""
        kw = self._sum_nu_kwargs(tensors)
        if kw:
            kw["edge_var"] = graph.edge_var
            if self._c2v_code:
                kw["edge_chk"] = graph.edge_chk
        return kw

    def _msg_stride(self, B: int, B_active: int) -> int:
        """Row stride of the [E, *] message buffers for a leg with B_active active lanes."""
        if not self._msg_slot:
            return B
        return min(B, (B_active + 15) // 16 * 16)

    def _resolve_tail_configs(
        self,
        B: int,
        B_active: int,
        active_idx: torch.Tensor,
        tensors: Dict,
        graph: "CSRGraph",
        gpu_idx: int,
        alpha: float,
        beta: float,
        use_alpha: bool,
        use_beta: bool,
        log_prior_ratios: torch.Tensor,
        c2v_key: Dict[str, Any],
    ) -> None:
        """Tune the c2v and vtile-v2c configs used when at most tail_max_active lanes are active.

        The tail c2v config keeps the main config's BLOCK_SIZE, so every check row is split
        into the same tiles. Clears the tail configs, and tunes none, when tail_max_active is 0
        or not smaller than B_active.
        """
        self._rc_c2v_tail = None
        self._rc_v2c_vt_tail = None
        T = self._tail_max_active
        if T <= 0 or T >= B_active:
            return
        tail_idx = active_idx[:T]

        def _c2v_tail_grid(cfg):
            bt = int(cfg["BTILE"])
            return (self.C, (T + bt - 1) // bt)

        c2v = self._get_tuned_meta(
            kernel_name="c2v_min_sum_btile_kernel",
            problem_key={**c2v_key, "tail": T, "tail_block": self._rc_c2v_block},
            build_cfgs_fn=lambda: build_c2v_tail_configs(block_size=self._rc_c2v_block),
            kernel=c2v_min_sum_btile_kernel,
            grid=(self.C, 1),
            args=(
                tensors["muT"],
                tensors["nuT"],
                graph.chk_ptr,
                graph.chk_edges,
                tensors["syndrome"],
                tail_idx,
                tensors["active"],
            ),
            meta_base=dict(
                B=B,
                B_active=T,
                S=self._msg_stride(B, T),
                MSG_SLOT=self._msg_slot,
                **self._code_kwargs(tensors, graph, with_edge_chk=False),
                **self._c2v_sum_nu_kwargs(tensors, graph),
                C=self.C,
                E=self.E,
                alpha=alpha,
                beta=beta,
                use_alpha=use_alpha,
                use_beta=use_beta,
                dtype_enum=self._dtype_enum,
            ),
            number=20,
            grid_fn=_c2v_tail_grid,
            log_name=f"c2v_min_sum_btile_kernel[tail,gpu={gpu_idx}]",
        )
        self._rc_c2v_tail = (
            int(c2v["BLOCK_SIZE"]),
            int(c2v["BTILE"]),
            int(c2v.get("num_warps", 1)),
            int(c2v.get("num_stages", 1)),
        )
        if self._v2c_kernel != "vtile":
            return

        def _v2c_tail_grid(cfg):
            vb = int(cfg["VBLOCK"])
            bt = int(cfg["BTILE"])
            return ((self.V + vb - 1) // vb, (T + bt - 1) // bt)

        vt = self._get_tuned_meta(
            kernel_name="v2c_and_gamma_vtile_kernel",
            problem_key={
                "B": B,
                "V": self.V,
                "E": self.E,
                "dtype": self.dtype_str,
                "WRITE_HARD": True,
                "sparsity_hash": graph.sparsity_hash,
                "tail": T,
                **({"msg_layout": "slot"} if self._msg_slot else {}),
                **({"c2v_msg": "code"} if self._c2v_code else {}),
                **({"mu_dtype": "float16"} if self._mu16 else {}),
                **({"sum_nu": True} if self._sum_nu else {}),
            },
            build_cfgs_fn=build_v2c_vtile_configs,
            kernel=v2c_and_gamma_vtile_kernel,
            grid=(self.V, 1),
            args=(
                tensors["nuT"],
                tensors["muT"],
                graph.var_ptr,
                graph.var_edges,
                tensors["lambda_"],
                log_prior_ratios,
                tensors["gamma"],
                tensors["posterior_ratios"],
                tensors["hard_dec"],
                tail_idx,
                tensors["active"],
            ),
            meta_base=dict(
                B=B,
                B_active=T,
                S=self._msg_stride(B, T),
                MSG_SLOT=self._msg_slot,
                **self._code_kwargs(tensors, graph, with_edge_chk=True),
                **self._sum_nu_kwargs(tensors),
                V=self.V,
                E=self.E,
                WRITE_HARD=True,
                WRITE_LAM=False,
                dtype_enum=self._dtype_enum,
            ),
            number=20,
            grid_fn=_v2c_tail_grid,
            log_name=f"v2c_and_gamma_vtile_kernel[tail,gpu={gpu_idx}]",
        )
        self._rc_v2c_vt_tail = (
            int(vt["VBLOCK"]),
            int(vt["BTILE"]),
            int(vt.get("num_warps", 1)),
            int(vt.get("num_stages", 1)),
        )

    def _parse_device_spec(self, device: Union[str, List[int], int]) -> List[int]:
        """Parse device specification into list of device IDs.

        Supports:
        - List[int]: Explicit device IDs, e.g. [0, 1, 2, 3]
        - int: Number of GPUs to auto-detect, e.g. 4 → [0, 1, 2, 3]
        - str: Legacy support - "auto" or "cuda" → [0] (single GPU)

        Args:
            device: Device specification

        Returns:
            List of device IDs
        """
        if isinstance(device, int):
            # Auto-detect N GPUs
            num_gpus = device
            if num_gpus < 1:
                raise ValueError(f"Number of GPUs must be >= 1, got {num_gpus}")
            available = torch.cuda.device_count()
            if num_gpus > available:
                raise ValueError(f"Requested {num_gpus} GPUs but only {available} available")
            return list(range(num_gpus))

        elif isinstance(device, list):
            # Explicit list of device IDs
            if not device:
                raise ValueError("Device list cannot be empty")
            available = torch.cuda.device_count()
            for gpu_id in device:
                if not isinstance(gpu_id, int):
                    raise ValueError(f"Device IDs must be integers, got {type(gpu_id)}")
                if gpu_id < 0 or gpu_id >= available:
                    raise ValueError(f"Device ID {gpu_id} out of range [0, {available - 1}]")
            return device

        elif isinstance(device, str):
            # Legacy string support: "auto" or "cuda" → single GPU [0]
            dev_arg = device.strip().lower()
            if dev_arg in ("auto", "cuda", "rocm"):
                return [0]  # Single GPU
            else:
                raise ValueError(
                    f"Unsupported device string '{device}'. Use List[int], int, or 'auto'/'cuda'."
                )

        else:
            raise ValueError(
                f"Invalid device type: {type(device)}. Expected List[int], int, or str."
            )

    def _allocate_device_tensors(self, B: int, gpu_id: int):
        """Allocate device tensors for batch size B on specific GPU, resetting if reused.

        Args:
            B: Batch size
            gpu_id: GPU device ID

        Returns:
            Tensors dictionary on specified GPU
        """
        device_str = self._device_strs[gpu_id]

        # Safety: Check for integer overflow in E * B calculation
        # Triton uses int32 for pointer arithmetic, so E * B must not exceed int32 max
        # This prevents illegal memory access from overflow in kernels that compute offsets like evec * B + bs
        INT32_MAX = 2**31 - 1
        if self.E > 0 and B > 0:
            max_safe_B = INT32_MAX // self.E
            if B > max_safe_B:
                raise RuntimeError(
                    f"Batch size {B} exceeds int32 overflow limit for E={self.E}: "
                    f"E * B = {self.E * B:,} > int32 max ({INT32_MAX:,}). "
                    f"Maximum safe batch size: {max_safe_B}."
                )

        # Check if we're reusing existing tensors
        if B in self._device_tensors_per_gpu[gpu_id]:
            tensors = self._device_tensors_per_gpu[gpu_id][B]
            # Reset stateful tensors when reusing
            self._reset_reused_tensors(tensors)
            return tensors

        # Allocate new tensors on specified GPU (already zero-initialized by torch.zeros/torch.full)
        tensors = {
            # Beliefs - use unified dtype
            # lambda_: Current mixed beliefs [B,V] (updated each iteration)
            "lambda_": torch.zeros(B, self.V, dtype=self.dtype, device=device_str),
            # posterior_ratios: Posterior ratios/marginals [B,V] (matches Rust: posterior_ratios)
            "posterior_ratios": torch.zeros(B, self.V, dtype=self.dtype, device=device_str),
            "hard_dec": torch.zeros(B, self.V, dtype=torch.uint8, device=device_str),
            # Gamma: Memory strengths [B,V] (Rust equivalent: memory_strengths)
            "gamma": torch.zeros(B, self.V, dtype=self.dtype, device=device_str),
            # Syndrome and validation
            "syndrome": torch.zeros(B, self.C, dtype=torch.uint8, device=device_str),
            "check_ok": torch.zeros(B, self.C, dtype=torch.uint8, device=device_str),
            # Solution tracking
            "best_weights": torch.full((B,), float("inf"), dtype=self.dtype, device=device_str),
            "best_errors": torch.zeros(B, self.V, dtype=torch.uint8, device=device_str),
            # Hard decision at the end of the first leg. Returned for lanes with no solution.
            "first_leg_hard_dec": torch.zeros(B, self.V, dtype=torch.uint8, device=device_str),
            "found_count": torch.zeros(B, dtype=torch.int32, device=device_str),
            "valid_solutions": torch.zeros(B, dtype=torch.uint8, device=device_str),
            "sought_solutions": torch.ones(B, dtype=torch.int32, device=device_str),
            # Device-side active lane management (eliminates host-device syncs)
            "active_idx_buffer": torch.zeros(
                B, dtype=torch.int32, device=device_str
            ),  # Pre-allocated buffer for compacted indices
            "active_count": torch.zeros(
                1, dtype=torch.int32, device=device_str
            ),  # Device tensor for count (no sync needed)
            "block_counts": torch.zeros(
                (B + 255) // 256, dtype=torch.int32, device=device_str
            ),  # Per-block counts (BLOCK_SIZE=256)
            "prefix_sum": torch.zeros(
                (B + 255) // 256 + 1, dtype=torch.int32, device=device_str
            ),  # Prefix sum for compaction
            "old_active_count": torch.zeros(1, dtype=torch.int32, device=device_str),
            "count_changed_flag": torch.zeros(1, dtype=torch.uint8, device=device_str),
            "all_done_flag": torch.zeros(1, dtype=torch.uint8, device=device_str),
            "arrival_counter": torch.zeros(1, dtype=torch.int32, device=device_str),
            "in_leg": torch.zeros(1, dtype=torch.uint8, device=device_str),
        }
        # Messages - use unified dtype. With sum_nu no kernel reads or writes muT (the c2v
        # kernel rebuilds mu from sn_lam and sn_sum), so it is a one-element placeholder for
        # the kernel argument instead of an [E, B] buffer.
        mu_shape = (1,) if self._sum_nu else (self.E, B)
        tensors["muT"] = torch.zeros(
            *mu_shape, dtype=torch.float16 if self._mu16 else self.dtype, device=device_str
        )
        tensors["nuT"] = torch.zeros(self.E, B, dtype=self.dtype, device=device_str)
        if self._sum_nu:
            acc = torch.float64 if self.dtype == torch.float64 else torch.float32
            # Per (variable, lane) mixed belief (lam_mixed) and nu sum, the pair the c2v kernel
            # rebuilds mu = lam_mixed + (sum_nu - nu) from. Variable-major [V, B] so a c2v lane
            # tile reads it contiguously; the lane stride is S, as for the [E, B] messages.
            tensors["sn_lam"] = torch.zeros(self.V, B, dtype=acc, device=device_str)
            tensors["sn_sum"] = torch.zeros(self.V, B, dtype=acc, device=device_str)
        if self._sparse_par:
            tensors["par"] = torch.zeros(B, self.C, dtype=torch.int32, device=device_str)
        if self._c2v_code:
            acc = torch.float64 if self.dtype == torch.float64 else torch.float32
            tensors["nuc"] = torch.zeros(self.E, B, dtype=torch.uint8, device=device_str)
            tensors["chk_m1"] = torch.zeros(self.C, B, dtype=acc, device=device_str)
            tensors["chk_m2"] = torch.zeros(self.C, B, dtype=acc, device=device_str)
            tensors["chk_sp"] = torch.zeros(self.C, B, dtype=torch.uint8, device=device_str)


        self._device_tensors_per_gpu[gpu_id][B] = tensors

        # Report max safe batch size
        import logging

        _logger = logging.getLogger(__name__)
        if _logger.isEnabledFor(logging.INFO):
            max_safe = (2**31 - 1) // self.E if self.E > 0 else B
            _logger.info(
                "[GPU %d] Batch size %d allocated (max safe batch size: %d for E=%d)",
                gpu_id,
                B,
                max_safe,
                self.E,
            )

        return tensors


    def _reset_reused_tensors(self, tensors: Dict):
        """Reset stateful tensors when reusing from cache.

        Performance: In-place zero operations are much faster than reallocating tensors.
        Only resets what's necessary for correctness.
        """
        # Reset all message buffers to zero (will be properly initialized by init kernels)
        # These MUST be reset as they contain state from previous decode calls
        tensors["muT"].zero_()
        tensors["nuT"].zero_()
        if self._sum_nu:
            tensors["sn_lam"].zero_()
            tensors["sn_sum"].zero_()

        # Reset beliefs that are used in first iteration BEFORE being overwritten
        # posterior_ratios is used in gamma mixing in the first iteration, so must be clean
        tensors["posterior_ratios"].zero_()
        # lambda_ is immediately overwritten, but reset for safety
        tensors["lambda_"].zero_()

        # Reset solution tracking (these are NOT immediately overwritten)
        tensors["hard_dec"].zero_()
        tensors["gamma"].zero_()
        tensors["best_weights"].fill_(float("inf"))
        tensors["best_errors"].zero_()
        tensors["first_leg_hard_dec"].zero_()
        tensors["found_count"].zero_()
        tensors["valid_solutions"].zero_()
        tensors["sought_solutions"].fill_(1)
        tensors["check_ok"].zero_()

        # Note: syndrome is NOT zeroed here because it's immediately overwritten
        # with new syndrome values, avoiding redundant work.


    def _reset_lanes(
        self,
        tensors: Dict,
        lanes: torch.Tensor,
        syndromes_rows: torch.Tensor,
        log_prior_ratios: torch.Tensor,
        gamma0_row: torch.Tensor,
    ) -> None:
        """Set the per-lane state of ``lanes`` to the state a new decode starts a lane with.

        Covers syndrome, beliefs, gamma, counters and solution tracking. Messages are not
        set (see ``_launch_init_messages_with_priors_EB``).

        The fields set here must match those set by ``refill_start_kernel`` for a shot load
        (``pelagos.kernels_refill``).

        Args:
            tensors: Device tensors dictionary (``first_iter``,
                ``iter_counter`` and ``active`` allocated).
            lanes: [n] int64 lane indices.
            syndromes_rows: [n, C] uint8 syndromes of the lanes.
            log_prior_ratios: [1, V] log prior ratios.
            gamma0_row: [V] gamma of the pre-iterations.
        """
        tensors["active"].index_fill_(0, lanes, 1)
        tensors["first_iter"].index_fill_(0, lanes, -1)
        tensors["iter_counter"].index_fill_(0, lanes, 0)
        tensors["syndrome"][lanes] = syndromes_rows
        tensors["lambda_"][lanes] = log_prior_ratios
        tensors["posterior_ratios"][lanes] = log_prior_ratios
        tensors["gamma"][lanes] = gamma0_row
        for key in ("hard_dec", "best_errors", "first_leg_hard_dec", "check_ok"):
            tensors[key].index_fill_(0, lanes, 0)
        tensors["best_weights"].index_fill_(0, lanes, float("inf"))
        tensors["found_count"].index_fill_(0, lanes, 0)
        tensors["valid_solutions"].index_fill_(0, lanes, 0)
        tensors["sought_solutions"].index_fill_(0, lanes, 1)

    def _compact_active_indices_on_device(
        self, tensors: Dict, B: int, gpu_idx: int
    ) -> Tuple[torch.Tensor, int]:
        """Compact active indices on device (replaces torch.nonzero()).

        Args:
            tensors: Device tensors dictionary
            B: Batch size
            gpu_idx: GPU index (for device string if needed)

        Returns:
            Tuple of (active_idx_buffer slice, B_active count)
        """
        BLOCK_SIZE = 256
        num_blocks = (B + BLOCK_SIZE - 1) // BLOCK_SIZE

        # Phase 1: Count active per block (reuse if already computed)
        count_active_blocks_kernel[(num_blocks,)](
            tensors["active"],
            tensors["block_counts"],
            B=B,
            BLOCK_SIZE=BLOCK_SIZE,
            num_blocks=num_blocks,
        )
        # Phase 2: Compute prefix sum on device (no host sync)
        # Use torch.cumsum which is efficient on device
        torch.cumsum(tensors["block_counts"], dim=0, out=tensors["prefix_sum"][1:])
        tensors["prefix_sum"][0] = 0  # First element is 0

        # Phase 3: Compact indices using prefix sum
        # Validate grid size matches buffer size to catch bugs early
        expected_prefix_sum_size = num_blocks + 1
        if expected_prefix_sum_size != tensors["prefix_sum"].shape[0]:
            raise RuntimeError(
                f"Grid size mismatch: num_blocks={num_blocks} (expects prefix_sum size={expected_prefix_sum_size}) "
                f"but prefix_sum has {tensors['prefix_sum'].shape[0]} elements. B={B}, BLOCK_SIZE={BLOCK_SIZE}"
            )
        compact_active_indices_kernel[(num_blocks,)](
            tensors["active"],
            tensors["active_idx_buffer"],
            tensors["prefix_sum"],
            B=B,
            BLOCK_SIZE=BLOCK_SIZE,
            num_blocks=num_blocks,
        )

        # Get count from last element of prefix sum (sync only when needed)
        B_active = int(tensors["prefix_sum"][num_blocks].item())

        return tensors["active_idx_buffer"][:B_active], B_active

    def _launch_c2v_btile(
        self,
        tensors: Dict,
        B: int,
        active_idx: torch.Tensor = None,
        B_active: int = None,
        graph: "CSRGraph" = None,
        gpu_idx: int = 0,
    ):
        """Launch the C2V BTILE kernel over all checks."""
        if graph is None:
            graph = self.graphs[gpu_idx]
        device_str = f"{self.device_type}:{self.device_ids[gpu_idx]}"
        if active_idx is None:
            active_idx = torch.arange(B, device=device_str, dtype=torch.int32)
            B_active = B
        alpha = getattr(self, "_alpha_current", self.normalized_min_sum_alpha or 0.0)
        beta = self.offset_min_sum_beta or 0.0
        use_alpha = self.normalized_min_sum_alpha is not None
        use_beta = self.offset_min_sum_beta is not None

        # Use pre-resolved config (resolved once in _resolve_configs)
        btile = self._rc_c2v_btile
        c2v_block, c2v_warps, c2v_stages = (
            self._rc_c2v_block,
            self._rc_c2v_warps,
            self._rc_c2v_stages,
        )
        if self._rc_c2v_tail is not None and B_active <= self._tail_max_active:
            c2v_block, btile, c2v_warps, c2v_stages = self._rc_c2v_tail
        grid_dim1 = (B_active + btile - 1) // btile
        grid = (self.C, grid_dim1)
        c2v_min_sum_btile_kernel[grid](
            tensors["muT"],
            tensors["nuT"],
            graph.chk_ptr,
            graph.chk_edges,
            tensors["syndrome"],
            active_idx,
            tensors["active"],
            B,
            B_active,
            self.C,
            self.E,
            alpha,
            beta,
            use_alpha,
            use_beta,
            self._dtype_enum,
            c2v_block,
            btile,
            S=self._msg_stride(B, B_active),
            MSG_SLOT=self._msg_slot,
            **self._code_kwargs(tensors, graph, with_edge_chk=False),
            **self._c2v_sum_nu_kwargs(tensors, graph),
            num_warps=c2v_warps,
            num_stages=c2v_stages,
        )

    def _init_sum_nu_state(
        self,
        tensors: Dict,
        B: int,
        active_idx: Optional[torch.Tensor],
        B_active: Optional[int],
        prior_arg: torch.Tensor,
        pos_offset: int,
        list_len: Optional[int],
        prior_batched: bool,
        use_active: bool,
    ) -> None:
        """Initialize the SUM_NU state for the lanes an init step covers.

        Sets sn_lam = priors and sn_sum = 0 for those lanes, and zeroes the messages the c2v
        kernel rebuilds mu with: nuT in full-message mode, the per-edge code and the check
        magnitudes/parity in code mode (code 0 selects m1 with a positive parity sign, so
        nu = 0). Positions are 0 .. n-1 of the layout when pos_offset is 0, and
        pos_offset .. pos_offset + n - 1 otherwise.
        """
        n = B_active if use_active else B
        if use_active:
            stride = self._msg_stride(B, B_active if list_len is None else list_len)
        else:
            stride = B
        # pos_offset shifts the slot layout only (lane layout indexes by lane id).
        off = pos_offset if (use_active and self._msg_slot) else 0
        sn_lam = tensors["sn_lam"]
        sn_sum = tensors["sn_sum"]
        if off:
            sn_lam = sn_lam.view(-1)[off:]
            sn_sum = sn_sum.view(-1)[off:]
        if use_active:
            idx = active_idx
        else:
            idx = torch.zeros(1, dtype=torch.int32, device=sn_lam.device)
        total = self.V * n
        block = 1024
        init_sum_nu_state_kernel[((total + block - 1) // block,)](
            sn_lam,
            sn_sum,
            prior_arg,
            self.V,
            B,
            idx,
            n,
            use_active=use_active,
            BLOCK=block,
            PRIOR_BATCHED=prior_batched,
            S=stride,
            MSG_SLOT=self._msg_slot,
            num_warps=1,
            num_stages=1,
        )
        if not self._c2v_code:
            bufs = ((tensors["nuT"], self.E),)
        else:
            bufs = (
                (tensors["nuc"], self.E),
                (tensors["chk_m1"], self.C),
                (tensors["chk_sp"], self.C),
            )
        # Slot layout: the lanes of this init step are the contiguous positions 0 .. n-1 of the
        # (offset) layout. Lane layout: they are the lane indices active_idx[pos].
        lanes = None
        if not self._msg_slot:
            device = sn_lam.device
            lanes = (
                active_idx.to(torch.long)
                if use_active
                else torch.arange(n, device=device, dtype=torch.long)
            )
        for t, rows in bufs:
            if off == 0:
                dest = t.view(-1)[: rows * stride].view(rows, stride)
                if lanes is None:
                    dest[:, :n].zero_()
                else:
                    dest.index_fill_(1, lanes, 0)
                continue
            # Row e of the slot layout lives at off + e * stride, so with pos_offset the last
            # row's tail reaches past rows * stride while still inside the buffer (off + n <= B):
            # zero the rows before it as one 2-D view and the last row as a flat span.
            flat = t.view(-1)[off:]
            start = (rows - 1) * stride
            flat[:start].view(rows - 1, stride)[:, :n].zero_()
            flat[start : start + n].zero_()

    def _launch_init_messages_with_priors_EB(
        self,
        muT: torch.Tensor,
        nuT: torch.Tensor,
        B: int,
        active_idx: Optional[torch.Tensor] = None,
        B_active: Optional[int] = None,
        graph: "CSRGraph" = None,
        log_prior_ratios: Optional[torch.Tensor] = None,
        gpu_idx: int = 0,
        prior_batched: bool = False,
        pos_offset: int = 0,
        list_len: Optional[int] = None,
        tensors: Optional[Dict] = None,
    ) -> None:
        """Launch the initialization kernel: nu=zero, mu=priors (Rust-compatible).

        This matches Rust's initialization:
        - initialize_check_to_variable() -> nu = zero
        - initialize_variable_to_check() -> mu = log_prior_ratios

        If active_idx and B_active are provided and B_active < B, only initializes messages for active lanes,
        dramatically reducing memory traffic when B_active << B.

        Args:
            muT, nuT: [E,B] message tensors
            B: total batch size
            active_idx: Optional [B_active] compact list of active batch indices
            B_active: Optional number of active lanes (if None, uses B)
            graph: CSRGraph instance (defaults to self.graphs[gpu_idx])
            log_prior_ratios: [1, V] log prior ratios tensor (defaults to self.log_prior_ratios_per_gpu[gpu_idx])
            gpu_idx: GPU index (for device string)
            pos_offset: With slot layout, position in the active list of the first lane of
                active_idx (the lanes occupy positions pos_offset .. pos_offset + B_active - 1).
                Ignored with lane layout. Requires B_active < B when non-zero.
            list_len: Length of the active list that sets the slot-layout stride (defaults
                to B_active).
            tensors: Device tensors dictionary (required with sum_nu=True, which initializes the
                per-variable arrays instead of the [E, B] messages).
        """
        if graph is None:
            graph = self.graphs[gpu_idx]
        if log_prior_ratios is None:
            log_prior_ratios = self.log_prior_ratios_per_gpu[gpu_idx]
        device_str = self._device_strs[self.device_ids[gpu_idx]]
        if self._msg_slot and pos_offset:
            muT = muT.view(-1)[pos_offset:]
            nuT = nuT.view(-1)[pos_offset:]

        prior_arg = log_prior_ratios if prior_batched else log_prior_ratios.squeeze(0)

        # Determine if we should use active lanes only
        use_active = (
            (active_idx is not None)
            and (B_active is not None)
            and (B_active < B)
            and (B_active > 0)
        )

        if self._sum_nu:
            # The [E, B] messages are implicit: initialize the per-variable arrays the c2v
            # kernel rebuilds mu from, and zero the messages it rebuilds them with.
            if tensors is None:
                raise ValueError("sum_nu=True requires the tensors dictionary")
            self._init_sum_nu_state(
                tensors,
                B,
                active_idx,
                B_active,
                prior_arg,
                pos_offset,
                list_len,
                prior_batched,
                use_active,
            )
            return

        if use_active:
            # Active lanes path: use hardcoded config for now (will add autotuning later)
            # Note: Kernels use int64 for offset calculations, so overflow is prevented
            total = self.E * B_active
            dummy_active_idx = active_idx
            grid = ((total + 1024 - 1) // 1024,)
            num_warps = 1
            dtype_enum = self._dtype_enum
            init_messages_with_priors_EB_kernel[grid](
                muT,
                nuT,
                graph.edge_var,
                prior_arg,  # [V] shared or [B,V] per-shot prior LLRs
                self.E,
                self.V,
                B,
                dummy_active_idx,  # active_idx
                B_active,  # Number of active lanes
                use_active=use_active,  # Flag to enable active-lanes-only mode
                dtype_enum=dtype_enum,
                BLOCK=1024,
                PRIOR_BATCHED=prior_batched,
                S=self._msg_stride(B, B_active if list_len is None else list_len),
                MSG_SLOT=self._msg_slot,
                MU16=self._mu16,
                num_warps=num_warps,
                num_stages=1,
            )
        else:
            # Full initialization path: use autotuning
            # Note: Kernels use int64 for offset calculations, so overflow is prevented
            total = self.E * B
            B_active = B  # Use full batch
            # Create dummy tensor (won't be used, but Triton requires it)
            dummy_active_idx = torch.zeros(1, dtype=torch.int32, device=device_str)

            problem_key = {
                "B": B,
                "E": self.E,
                "V": self.V,
                "dtype": self.dtype_str,
                "use_active": False,  # Full path
                "sparsity_hash": graph.sparsity_hash,
            }

            def _grid_fn(cfg):
                block = int(cfg.get("BLOCK", 1024))
                return ((total + block - 1) // block,)

            dtype_enum = self._dtype_enum

            saved = self._get_tuned_meta(
                kernel_name="init_messages_with_priors_EB_kernel",
                problem_key=problem_key,
                build_cfgs_fn=build_init_messages_configs,
                kernel=init_messages_with_priors_EB_kernel,
                grid=(1,),  # Dummy grid, overridden by grid_fn
                args=(
                    muT,
                    nuT,
                    graph.edge_var,
                    prior_arg,  # [V] shared or [B,V] per-shot prior LLRs
                    self.E,
                    self.V,
                    B,
                    dummy_active_idx,  # active_idx (dummy for full path)
                    B_active,  # Number of active lanes (B for full path)
                ),
                meta_base=dict(
                    use_active=False,  # Full path
                    dtype_enum=dtype_enum,
                    PRIOR_BATCHED=prior_batched,
                    MU16=self._mu16,
                ),
                number=20,
                grid_fn=_grid_fn,
                log_name=f"init_messages_with_priors_EB_kernel[gpu={gpu_idx}]",
            )

            block = int(saved.get("BLOCK", 1024))
            grid = ((total + block - 1) // block,)
            num_warps = int(saved.get("num_warps", 1))
            num_stages = int(saved.get("num_stages", 1))

            dtype_enum = self._dtype_enum
            init_messages_with_priors_EB_kernel[grid](
                muT,
                nuT,
                graph.edge_var,
                prior_arg,  # [V] shared or [B,V] per-shot prior LLRs
                self.E,
                self.V,
                B,
                dummy_active_idx,  # active_idx (dummy for full path)
                B_active,  # Number of active lanes (B for full path)
                use_active=False,  # Full path
                dtype_enum=dtype_enum,
                BLOCK=block,
                PRIOR_BATCHED=prior_batched,
                num_warps=num_warps,
                num_stages=num_stages,
            )

    def _launch_v2c_btile(
        self,
        tensors: Dict,
        B: int,
        write_hard: bool,
        active_idx: torch.Tensor = None,
        B_active: int = None,
        graph: "CSRGraph" = None,
        log_prior_ratios: torch.Tensor = None,
        gpu_idx: int = 0,
        prior_batched: bool = False,
    ):
        """Launch the variable-to-check kernel (btile or vtile) with fused gamma mixing.

        Note: posterior_ratios is always stored (required for next iteration's gamma mixing).
        """
        if graph is None:
            graph = self.graphs[gpu_idx]
        if log_prior_ratios is None:
            log_prior_ratios = self.log_prior_ratios_per_gpu[gpu_idx]
        device_str = self._device_strs[self.device_ids[gpu_idx]]
        if active_idx is None:
            active_idx = torch.arange(B, device=device_str, dtype=torch.int32)
            B_active = B

        # Use pre-resolved config
        btile = self._rc_v2c_btile
        grid = (self.V, (B_active + btile - 1) // btile)

        if self._v2c_kernel == "vtile":
            vb, vbt, vwarps, vstages = self._rc_v2c_vt
            if self._rc_v2c_vt_tail is not None and B_active <= self._tail_max_active:
                vb, vbt, vwarps, vstages = self._rc_v2c_vt_tail
            v2c_and_gamma_vtile_kernel[((self.V + vb - 1) // vb, (B_active + vbt - 1) // vbt)](
                tensors["nuT"],
                tensors["muT"],
                graph.var_ptr,
                graph.var_edges,
                tensors["lambda_"],
                log_prior_ratios,
                tensors["gamma"],
                tensors["posterior_ratios"],
                tensors["hard_dec"],
                active_idx,
                tensors["active"],
                B=B,
                B_active=B_active,
                V=self.V,
                E=self.E,
                dtype_enum=self._dtype_enum,
                VBLOCK=vb,
                BTILE=vbt,
                WRITE_HARD=write_hard,
                WRITE_LAM=False,
                PRIOR_BATCHED=prior_batched,
                S=self._msg_stride(B, B_active),
                MSG_SLOT=self._msg_slot,
                **self._code_kwargs(tensors, graph, with_edge_chk=True),
                **self._sum_nu_kwargs(tensors),
                num_warps=vwarps,
                num_stages=vstages,
            )
            return

        v2c_and_gamma_btile_kernel[grid](
            tensors["nuT"],
            tensors["muT"],
            graph.var_ptr,
            graph.var_edges,
            tensors["lambda_"],
            log_prior_ratios,
            tensors["gamma"],
            tensors["posterior_ratios"],
            tensors["hard_dec"],
            active_idx,
            tensors["active"],
            B=B,
            B_active=B_active,
            V=self.V,
            E=self.E,
            dtype_enum=self._dtype_enum,
            BLOCK_SIZE=self._rc_v2c_block,
            BTILE=btile,
            WRITE_HARD=write_hard,
            WRITE_LAM=False,
            PRIOR_BATCHED=prior_batched,
            S=self._msg_stride(B, B_active),
            MSG_SLOT=self._msg_slot,
            num_warps=self._rc_v2c_warps,
            num_stages=self._rc_v2c_stages,
        )

    def _launch_parity_from_hard_compact_with_zero_kernel(
        self, tensors: Dict, B: int, graph: "CSRGraph" = None, gpu_idx: int = 0
    ):
        """Launch fused parity check kernel: zeros inactive lanes and checks parity for active lanes."""
        if graph is None:
            graph = self.graphs[gpu_idx]
        total = B * self.C
        grid = ((total + self.cfg.rows_per_chk - 1) // self.cfg.rows_per_chk,)

        parity_from_hard_compact_with_zero_kernel[grid](
            tensors["hard_dec"],
            graph.chk_ptr,
            graph.chk_edges,
            graph.edge_var,
            tensors["syndrome"],
            tensors["check_ok"],
            tensors["active"],
            B,
            self.C,
            self.V,
            self.E,
            BLOCK_SIZE=self._rc_parity_block,
            ROWS_PER_CHK=self.cfg.rows_per_chk,
            num_warps=self._rc_parity_warps,
            num_stages=self._rc_parity_stages,
        )

    def _launch_parity_from_hard_compact_kernel(
        self,
        tensors: Dict,
        B: int,
        active_idx: torch.Tensor,
        B_active: int,
        graph: "CSRGraph" = None,
        gpu_idx: int = 0,
    ):
        """Launch parity check kernel for active lanes only (compact version).

        Uses active_idx indirection to process only B_active lanes instead of all B.
        """
        if graph is None:
            graph = self.graphs[gpu_idx]
        total = B_active * self.C
        grid = ((total + self.cfg.rows_per_chk - 1) // self.cfg.rows_per_chk,)

        parity_from_hard_compact_kernel[grid](
            tensors["hard_dec"],
            graph.chk_ptr,
            graph.chk_edges,
            graph.edge_var,
            tensors["syndrome"],
            tensors["check_ok"],
            active_idx,
            B,
            B_active,
            self.C,
            self.V,
            self.E,
            BLOCK_SIZE=self._rc_parity_block,
            ROWS_PER_CHK=self.cfg.rows_per_chk,
            num_warps=self._rc_parity_warps,
            num_stages=self._rc_parity_stages,
        )


    def _check_parity_and_select(
        self,
        tensors: Dict,
        B: int,
        active_idx: torch.Tensor = None,
        B_active: int = None,
        *,
        force_hard: bool = False,
        graph: "CSRGraph" = None,
        gpu_idx: int = 0,
        prior_batched: bool = False,
        wj_override: Optional[torch.Tensor] = None,
    ):
        """Check parity and select best solutions fully on device (no host reductions).

        Args:
            tensors: device tensors dict
            B: batch size
            active_idx: optional compact active indices
            B_active: number of active lanes
            force_hard: unused (the parity path is always the hard-decision one)
            graph: CSRGraph instance (defaults to self.graphs[gpu_idx])
            gpu_idx: GPU index (for device string if needed)
        """
        if graph is None:
            graph = self.graphs[gpu_idx]
        if B_active is not None and B_active == 0:
            return
        # Launch the right parity kernel
        if self._sparse_par:
            if active_idx is None:
                active_idx = torch.arange(B, device=tensors["par"].device, dtype=torch.int32)
                B_active = B
            check_ok_from_par_kernel[(B_active, (self.C + 255) // 256)](
                tensors["par"],
                tensors["syndrome"],
                tensors["check_ok"],
                active_idx,
                tensors["active"],
                self.C,
                BLOCK=256,
            )
        elif B_active is not None and active_idx is not None and B_active < B:
            self._launch_parity_from_hard_compact_kernel(
                tensors, B, active_idx, B_active, graph=graph, gpu_idx=gpu_idx
            )
        else:
            self._launch_parity_from_hard_compact_with_zero_kernel(
                tensors, B, graph=graph, gpu_idx=gpu_idx
            )

        # Device-side select using pre-resolved config
        gpu_id = self.device_ids[gpu_idx]
        wj_gpu = wj_override if prior_batched else self.wj_per_gpu[gpu_id]

        check_and_select_kernel[(B,)](
            tensors["check_ok"],
            tensors["posterior_ratios"],
            tensors["hard_dec"],
            wj_gpu,
            tensors["best_weights"],
            tensors["best_errors"],
            tensors["valid_solutions"],
            tensors["found_count"],
            tensors["active"],
            B,
            self.C,
            self.V,
            dtype_enum=self._dtype_enum,
            BLOCK_C=self._rc_select_block_c,
            BLOCK_V=self._rc_select_block_v,
            NUM_SOLS=int(self.stop_nconv),
            PRIOR_BATCHED=prior_batched,
            num_warps=self._rc_select_warps,
            num_stages=1,
        )

    def decode(
        self,
        syndromes: torch.Tensor,
        *,
        init_posterior: Optional[torch.Tensor] = None,
        init_gamma: Optional[torch.Tensor] = None,
        skip_relay_legs: bool = False,
        pre_iter_override: Optional[int] = None,
        return_last_posterior: bool = False,
        prior_llr: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode syndromes using Relay-BP algorithm with multi-GPU support.

        Args:
            syndromes: [B, C] syndrome bits (uint8)
            init_posterior: optional [B, V] tensor; when set, overrides the default
                log_prior_ratios initialization of posterior_ratios so the
                pre-iter phase resumes from a caller-supplied posterior, e.g. to
                continue decoding from a previous call.
            init_gamma: optional [B, V] tensor; when set, overrides the per-lane
                gamma vector used during the pre-iter phase (replaces the scalar
                gamma0 broadcast), so each shot can use its own memory strengths.
            skip_relay_legs: when True, return immediately after the pre-iter
                phase instead of running the relay legs (num_sets loop).
            pre_iter_override: optional override for the number of pre-iter
                iterations (replaces self.pre_iter for this call only).
            return_last_posterior: when True, the result dict additionally
                contains "last_posterior": [B, V]: a clone of
                posterior_ratios at the end of decode.
            prior_llr: optional [B, V] tensor of per-shot prior LLRs replacing the
                shared [1, V] log_prior_ratios for this call (each shot gets
                its own prior).

        Returns:
            Dictionary with keys:
                - "errors": [B, V] decoded errors (uint8) or packed if bitpack_output=True
                - "weights": [B] solution weights (float32)
                - "valid_mask": [B] bool, True where found_count >= stop_nconv
                - "iterations": [B] iteration counts
                - "found_count": [B] int32 tensor of number of valid solutions found per lane
                - "last_posterior" (optional): [B, V] cloned posterior at end of decode.
        """
        B = syndromes.shape[0]

        if syndromes.shape[1] != self.C:
            raise ValueError(f"Expected {self.C} syndrome bits, got {syndromes.shape[1]}")

        refill_call_options = (
            ("init_posterior", init_posterior is not None),
            ("init_gamma", init_gamma is not None),
            ("skip_relay_legs", skip_relay_legs),
            ("pre_iter_override", pre_iter_override is not None),
            ("return_last_posterior", return_last_posterior),
            ("prior_llr", prior_llr is not None),
        )
        unsupported_call = [name for name, used in refill_call_options if used]
        if self.refill and unsupported_call and self._refill_mode is True:
            raise ValueError(f"refill=True does not support decode option {unsupported_call[0]}")
        if self.refill and not unsupported_call:
            if B > 0:
                from .refill import decode_refill

                return decode_refill(self, syndromes)
            self.last_refill_stats = {}

        # Validate the advanced kwargs.
        advanced_args_used = (
            init_posterior is not None
            or init_gamma is not None
            or skip_relay_legs
            or pre_iter_override is not None
            or return_last_posterior
            or prior_llr is not None
        )
        if advanced_args_used:
            if self.num_gpus > 1:
                raise ValueError(
                    "init_posterior / init_gamma / skip_relay_legs / pre_iter_override / "
                    "return_last_posterior / prior_llr require single-GPU decode "
                    f"(self.num_gpus={self.num_gpus})."
                )
            if init_posterior is not None and tuple(init_posterior.shape) != (B, self.V):
                raise ValueError(
                    f"init_posterior shape {tuple(init_posterior.shape)} != ({B}, {self.V})"
                )
            if init_gamma is not None and tuple(init_gamma.shape) != (B, self.V):
                raise ValueError(f"init_gamma shape {tuple(init_gamma.shape)} != ({B}, {self.V})")
            if prior_llr is not None and tuple(prior_llr.shape) != (B, self.V):
                raise ValueError(f"prior_llr shape {tuple(prior_llr.shape)} != ({B}, {self.V})")

        # Path for single GPU: avoid thread/gather overhead
        if self.num_gpus == 1:
            gpu_id = self.device_ids[0]
            gpu_idx = 0  # Index in our device_ids list (always 0 for single GPU)
            device_str = f"{self.device_type}:{gpu_id}"

            # Set device context for Triton kernel launches
            with torch.cuda.device(gpu_id):
                # Move syndromes to GPU (if not already there)
                if syndromes.device.type != self.device_type or syndromes.device.index != gpu_id:
                    syndromes = syndromes.to(device_str)

                # Allocate tensors on this GPU
                tensors = self._allocate_device_tensors(B, gpu_id)

                # Use GPU-specific graph and log_prior_ratios
                graph = self.graphs[gpu_idx]
                log_prior_ratios = self.log_prior_ratios_per_gpu[gpu_idx]
                explicit_gammas = (
                    self.explicit_gammas_per_gpu[gpu_idx] if self.explicit_gammas_per_gpu else None
                )

                prior_batched = prior_llr is not None
                wj_override = None
                if prior_batched:
                    plr = prior_llr.to(device=device_str, dtype=self.dtype).contiguous()
                    log_prior_ratios = plr
                    wj_override = torch.where(
                        torch.isfinite(plr), plr, torch.zeros_like(plr)
                    ).contiguous()

                # Run decode loop directly (no thread overhead)
                return self._decode_loop_single_gpu(
                    syndromes,
                    tensors,
                    graph,
                    log_prior_ratios,
                    explicit_gammas,
                    gpu_idx,
                    init_posterior=init_posterior,
                    init_gamma=init_gamma,
                    skip_relay_legs=skip_relay_legs,
                    pre_iter_override=pre_iter_override,
                    return_last_posterior=return_last_posterior,
                    prior_batched=prior_batched,
                    wj_override=wj_override,
                )
        else:
            # Multi-GPU path: split batch and process in parallel
            batch_splits = self._split_batch(B, self.num_gpus)
            results = self._decode_parallel(batch_splits, syndromes)
            return self._gather_results(results)

    def _validate_refill_options(self) -> None:
        """Check that the constructor options are supported with refill=True.

        Raises:
            ValueError: If gamma_draw is not "broadcast", algo is not "relay", more than one GPU is used,
                normalized_min_sum_alpha is 0 (alpha schedule), recompact_frac > 0, overlap_select is set, pre_iter < 1,
                set_max_iter < 1 with num_sets > 0, refill_slots < 1 or refill_interval < 1.
                The message names the option.
        """
        checks = [
            ("gamma_draw", self.gamma_draw != "broadcast"),
            ("algo", self.algo != "relay"),
            ("device", self.num_gpus > 1),
            ("normalized_min_sum_alpha", self.normalized_min_sum_alpha == 0),
            ("recompact_frac", self._recompact_frac > 0.0),
            ("overlap_select", self._overlap),
            ("pre_iter", not self.pre_iter or self.pre_iter < 1),
            ("set_max_iter", self.num_sets > 0 and self.set_max_iter < 1),
            ("refill_slots", self.refill_slots < 1),
            ("refill_interval", self.refill_interval < 1),
        ]
        for name in [n for n, bad in checks if bad]:
            raise ValueError(f"refill=True does not support this value of {name}")

    def _refill_unsupported(self) -> List[str]:
        """Return the constructor options that rule out refill (empty when it is supported)."""
        try:
            self._validate_refill_options()
        except ValueError as err:
            return [str(err)]
        return []

    def _split_batch(self, B: int, num_gpus: int) -> List[Tuple[int, int]]:
        """Split batch into roughly equal chunks across GPUs.

        Args:
            B: Total batch size
            num_gpus: Number of GPUs

        Returns:
            List of (start, end) tuples for each GPU
        """
        batch_per_gpu = B // num_gpus
        remainder = B % num_gpus

        splits = []
        start = 0
        for i in range(num_gpus):
            # Distribute remainder across first few GPUs
            size = batch_per_gpu + (1 if i < remainder else 0)
            end = start + size
            splits.append((start, end))
            start = end

        return splits

    def _decode_parallel(
        self,
        batch_splits: List[Tuple[int, int]],
        syndromes: torch.Tensor,
    ) -> List[Dict[str, torch.Tensor]]:
        """Process batch splits on multiple GPUs in parallel.

        Args:
            batch_splits: List of (start, end) tuples for each GPU
            syndromes: [B, C] syndrome tensor

        Returns:
            List of result dictionaries
        """
        import threading

        results = [None] * self.num_gpus
        threads = []

        def decode_on_gpu(gpu_idx: int, start: int, end: int):
            """Decode batch slice on specific GPU."""
            # Set device context
            with torch.cuda.device(self.device_ids[gpu_idx]):
                # Extract batch slice
                batch_slice = syndromes[start:end].clone()  # Clone to avoid issues
                B_slice = batch_slice.shape[0]

                if B_slice == 0:
                    # Empty batch slice
                    results[gpu_idx] = None
                    return

                # Move to target GPU
                device_str = f"{self.device_type}:{self.device_ids[gpu_idx]}"
                batch_slice = batch_slice.to(device_str)

                # Allocate tensors on this GPU
                tensors = self._allocate_device_tensors(B_slice, self.device_ids[gpu_idx])

                # Use GPU-specific graph and log_prior_ratios
                graph = self.graphs[gpu_idx]
                log_prior_ratios = self.log_prior_ratios_per_gpu[gpu_idx]
                explicit_gammas = (
                    self.explicit_gammas_per_gpu[gpu_idx] if self.explicit_gammas_per_gpu else None
                )

                # Run decode loop on this GPU
                result = self._decode_loop_single_gpu(
                    batch_slice,
                    tensors,
                    graph,
                    log_prior_ratios,
                    explicit_gammas,
                    gpu_idx,
                )
                results[gpu_idx] = result

        # Launch threads for parallel execution
        for gpu_idx, (start, end) in enumerate(batch_splits):
            if start < end:  # Only if batch slice is non-empty
                thread = threading.Thread(target=decode_on_gpu, args=(gpu_idx, start, end))
                thread.start()
                threads.append(thread)

        # Wait for all threads
        for thread in threads:
            thread.join()

        return results

    def _gather_results(
        self,
        results: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Gather results from all GPUs and concatenate.

        Args:
            results: List of result dictionaries from each GPU

        Returns:
            Concatenated result dictionary
        """
        # Move all results to first GPU for concatenation
        target_device = f"{self.device_type}:{self.device_ids[0]}"

        gathered = {
            "errors": [],
            "weights": [],
            "valid_mask": [],
            "iterations": [],
            "found_count": [],
        }

        for result in results:
            if result is not None:
                gathered["errors"].append(result["errors"].to(target_device))
                gathered["weights"].append(result["weights"].to(target_device))
                gathered["valid_mask"].append(result["valid_mask"].to(target_device))
                gathered["iterations"].append(result["iterations"].to(target_device))
                gathered["found_count"].append(result["found_count"].to(target_device))

        # Concatenate on target device
        # Handle case where all results might be None (shouldn't happen, but be safe)
        if not gathered["errors"]:
            raise RuntimeError("No valid results from any GPU. All decode threads may have failed.")

        out = {
            "errors": torch.cat(gathered["errors"], dim=0),
            "weights": torch.cat(gathered["weights"], dim=0),
            "valid_mask": torch.cat(gathered["valid_mask"], dim=0),
            "iterations": torch.cat(gathered["iterations"], dim=0),
            "found_count": torch.cat(gathered["found_count"], dim=0),
        }

        return out

    def _run_bp_iteration(
        self,
        t: int,
        tensors: Dict,
        B: int,
        active_idx: torch.Tensor,
        B_active: int,
        graph: "CSRGraph",
        log_prior_ratios: torch.Tensor,
        gpu_idx: int,
        in_leg_python: bool,
        force_hard: bool = False,
        skip_all_done_sync: bool = False,
        prior_batched: bool = False,
        wj_override: Optional[torch.Tensor] = None,
        c2v_pre_launched: bool = False,
        prelaunch_next_c2v: bool = False,
    ) -> Tuple[torch.Tensor, int, bool]:
        """Run a single BP iteration (shared between pre-iter and relay legs).

        Args:
            t: Iteration index within the current leg
            tensors: Device tensors dictionary
            B: Batch size
            active_idx: Active lane indices tensor
            B_active: Number of active lanes
            graph: CSRGraph instance
            log_prior_ratios: [1, V] log prior ratios
            gpu_idx: GPU index
            in_leg_python: Whether we're in a relay leg (affects sought_solutions logic)
            force_hard: Whether to force hard_dec parity check (pre-iter only)

        Returns:
            Tuple of (active_idx, B_active, all_done)
        """
        # Make explicit local copies of active_idx / B_active so we can mutate
        # them safely without confusing Python's scoping rules. The function
        # returns the updated versions to the caller.
        local_active_idx = active_idx
        local_B_active = B_active

        # Compute Rust-like alpha schedule
        self._alpha_current = self._alpha_for(t)

        compact_active_idx, compact_B_active = local_active_idx, local_B_active

        # Message passing: C2V and V2C
        if local_B_active == 0:
            pass  # nothing to do for BTILE kernels this iteration
        else:
            # Process all checks, then all variables
            if not c2v_pre_launched:
                self._launch_c2v_btile(
                    tensors,
                    B,
                    local_active_idx,
                    local_B_active,
                    graph=graph,
                    gpu_idx=gpu_idx,
                )
            self._wait_select()
            self._launch_v2c_btile(
                tensors,
                B,
                write_hard=True,
                active_idx=local_active_idx,
                B_active=local_B_active,
                graph=graph,
                log_prior_ratios=log_prior_ratios,
                gpu_idx=gpu_idx,
                prior_batched=prior_batched,
            )

        # Check parity and select solutions every iteration
        side = None
        if self._overlap:
            dev = torch.cuda.current_device()
            if dev not in self._side_streams:
                self._side_streams[dev] = torch.cuda.Stream(device=dev)
                self._ev_v2c[dev] = torch.cuda.Event()
                self._ev_sel[dev] = torch.cuda.Event()
            side = self._side_streams[dev]
            self._ev_v2c[dev].record(torch.cuda.current_stream())
            side.wait_event(self._ev_v2c[dev])
        with torch.cuda.stream(side) if side is not None else contextlib.nullcontext():
            self._check_parity_and_select(
                tensors,
                B,
                compact_active_idx,
                compact_B_active,
                force_hard=force_hard,
                graph=graph,
                gpu_idx=gpu_idx,
                prior_batched=prior_batched,
                wj_override=wj_override,
            )
            # Device-side freeze + iter_counter increment + all-done reduction (fused)
            freeze_finished_lanes_kernel[(B,)](
                tensors["best_errors"],
                tensors["hard_dec"],
                tensors["gamma"],
                tensors["active"],
                tensors["found_count"],
                tensors["first_iter"],
                tensors["iter_counter"],
                tensors["sought_solutions"],
                self.stop_nconv,
                in_leg_python,
                True,  # count_iteration
                self.V,
                tensors["all_done_flag"],
                tensors["arrival_counter"],
                B,
            )
        if side is not None:
            self._ev_sel[dev].record(side)
            self._sel_pending = True
            if prelaunch_next_c2v:
                # The next iteration's c2v only needs this iteration's v2c output.
                self._alpha_current = self._alpha_for(t + 1)
                self._launch_c2v_btile(
                    tensors, B, local_active_idx, local_B_active, graph=graph, gpu_idx=gpu_idx
                )
        # Active compaction eliminated: btile kernels use active[] mask directly to skip
        # frozen lanes, avoiding count_active_blocks + compare + .item() sync overhead.

        # Check flag every iteration to match Rust behavior exactly
        if skip_all_done_sync:
            # Skip sync - will be checked at chunk boundary
            all_done = False
        else:
            self._wait_select()
            all_done = tensors["all_done_flag"].item()
            if all_done:
                tensors["all_done_flag"].fill_(0)
                tensors["in_leg"].fill_(0)

        return local_active_idx, local_B_active, all_done

    def _unconverged_hard_dec(self, tensors: Dict) -> torch.Tensor:
        """Return the [B, V] hard decision used for lanes with no valid solution.

        Args:
            tensors: Device tensors dictionary.

        Returns:
            ``first_leg_hard_dec`` for "first_leg", the live ``hard_dec`` for "last_leg".
        """
        if self.unconverged_correction == "first_leg":
            return tensors["first_leg_hard_dec"]
        return tensors["hard_dec"]

    def _decode_loop_single_gpu(
        self,
        syndromes: torch.Tensor,
        tensors: Dict,
        graph: "CSRGraph",
        log_prior_ratios: torch.Tensor,
        explicit_gammas: Optional[torch.Tensor],
        gpu_idx: int,
        *,
        init_posterior: Optional[torch.Tensor] = None,
        init_gamma: Optional[torch.Tensor] = None,
        skip_relay_legs: bool = False,
        pre_iter_override: Optional[int] = None,
        return_last_posterior: bool = False,
        prior_batched: bool = False,
        wj_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Execute the decode loop on a single GPU.

        Args:
            syndromes: [B, C] syndrome bits on this GPU
            tensors: Device tensors dictionary for this GPU
            graph: CSRGraph instance for this GPU
            log_prior_ratios: [1, V] log prior ratios on this GPU
            explicit_gammas: [K, V] explicit gammas on this GPU (or None)
            gpu_idx: GPU index (for device string)
            init_posterior, init_gamma, skip_relay_legs, pre_iter_override,
            return_last_posterior: see ``decode``. Validated by caller.

        Returns:
            Result dictionary with errors, weights, valid_mask, iterations and found_count
        """
        B = syndromes.shape[0]
        device_str = f"{self.device_type}:{self.device_ids[gpu_idx]}"

        # One-time allocations for per-lane freezing and iteration accounting
        if "first_iter" not in tensors:
            tensors["first_iter"] = torch.full((B,), -1, dtype=torch.int32, device=device_str)
        if "iter_counter" not in tensors:
            tensors["iter_counter"] = torch.zeros(B, dtype=torch.int32, device=device_str)
        if "active" not in tensors:
            tensors["active"] = torch.ones(B, dtype=torch.uint8, device=device_str)
        # Reset active lanes at the start of every decode
        tensors["active"].fill_(1)
        # Reset per-decode iteration accounting and frozen state
        tensors["first_iter"].fill_(-1)
        tensors["iter_counter"].fill_(0)
        tensors["all_done_flag"].fill_(0)
        tensors["in_leg"].fill_(0)
        tensors["old_active_count"].fill_(-1)

        # Copy syndromes to device
        tensors["syndrome"][:] = syndromes

        # Initialize beliefs from priors
        # lambda_: Start with prior log-likelihood ratios (Rust: log_prior_ratios)
        tensors["lambda_"].copy_(log_prior_ratios.expand(B, -1))  # Broadcast prior LLRs robustly
        # posterior_ratios: Initialize to log_prior_ratios for first iteration's gamma mixing
        # This matches Rust: posterior_ratios initialized to log_prior_ratios when gamma0 is set
        # (Rust line 157-161: posterior_ratios = log_prior_ratios if gamma0.is_some() else zeros)
        # For Relay-BP, gamma0 is always set, so we initialize posterior_ratios to log_prior_ratios.
        # Caller override: replace with the supplied posterior.
        if init_posterior is not None:
            tensors["posterior_ratios"].copy_(init_posterior.to(self.dtype))
        else:
            tensors["posterior_ratios"].copy_(log_prior_ratios.expand(B, -1))
        tensors["best_weights"].fill_(float("inf"))
        tensors["found_count"].fill_(0)
        tensors["valid_solutions"].fill_(0)
        # Initialize sought_solutions to 1 for pre_iter (will be updated for relay legs)
        tensors["sought_solutions"].fill_(1)

        # Initialize messages (Rust-compatible: nu=zero, mu=priors)
        # Rust: initialize_check_to_variable() -> nu = zero
        # Rust: initialize_variable_to_check() -> mu = log_prior_ratios
        self._launch_init_messages_with_priors_EB(
            tensors["muT"],
            tensors["nuT"],
            B,
            graph=graph,
            log_prior_ratios=log_prior_ratios,
            gpu_idx=gpu_idx,
            prior_batched=prior_batched,
            tensors=tensors,
        )
        # Delta-trick: initialize L to current marginals (lam_mixed + sum(nu)) for this phase
        # by running one standard V2C pass, then copying posterior_ratios -> L.

        # Pre-iterations (T0) with uniform gamma0 (ordered memory phase)
        if self.algo == "plain":
            # Plain BP: no memory mixing; λ remains λ₀ each iteration
            tensors["gamma"].fill_(0.0)
        elif init_gamma is not None:
            # Caller override: per-lane gamma vector for the pre-iter phase.
            tensors["gamma"][:] = init_gamma.to(self.dtype)
        else:
            # Relay BP: use γ-mixing for ordered memory (even with num_sets=0 for MemBP)
            gamma0_tensor = sample_gamma_scalar(B, self.V, self.gamma0, device_str)
            tensors["gamma"][:] = gamma0_tensor

        # Reset per-set valid flags so only one success can be counted in this set
        tensors["valid_solutions"].fill_(0)

        # Initialize active_idx for pre-iter loop (all lanes start active)
        if B == 1:
            # For B=1, skip compaction - lane is always active
            device_str = self._device_strs[self.device_ids[gpu_idx]]
            active_idx = torch.tensor([0], dtype=torch.int32, device=device_str)
            B_active = 1
            # Ensure active[0] is 1 (should already be, but be explicit)
            tensors["active"][0] = 1
            # Store old count for device-side comparison (though we won't use it for B=1)
            tensors["old_active_count"].fill_(1)
        else:
            active_idx, B_active = self._compact_active_indices_on_device(tensors, B, gpu_idx)
            # Store old count for device-side comparison
            tensors["old_active_count"].fill_(B_active)
            if self._msg_slot and 0 < B_active < B:
                # Slot layout: messages of the active lanes go to their slot columns.
                self._launch_init_messages_with_priors_EB(
                    tensors["muT"],
                    tensors["nuT"],
                    B,
                    active_idx=active_idx,
                    B_active=B_active,
                    graph=graph,
                    log_prior_ratios=log_prior_ratios,
                    gpu_idx=gpu_idx,
                    prior_batched=prior_batched,
                    tensors=tensors,
                )

        # Store in_leg as Python variable to avoid .item() calls in hot loop
        in_leg_python = True  # We're in pre-iter phase

        # Resolve all autotuning configs once
        self._resolve_configs(B, tensors, graph, gpu_idx)

        # Pre-iterations loop
        pre_iter_count = self.pre_iter if pre_iter_override is None else int(pre_iter_override)
        # Per-iteration loop
        c2v_ahead = False
        for t in range(pre_iter_count):
            tensors["in_leg"].fill_(1)
            skip_sync = (t + 1) % self._done_check_interval != 0 and t != pre_iter_count - 1
            active_idx, B_active, all_done = self._run_bp_iteration(
                t,
                tensors,
                B,
                active_idx,
                B_active,
                graph,
                log_prior_ratios,
                gpu_idx,
                in_leg_python,
                force_hard=True,
                prior_batched=prior_batched,
                wj_override=wj_override,
                skip_all_done_sync=skip_sync,
                c2v_pre_launched=c2v_ahead,
                prelaunch_next_c2v=self._overlap and skip_sync and t + 1 < pre_iter_count,
            )
            c2v_ahead = self._overlap and skip_sync and t + 1 < pre_iter_count
            if all_done:
                break
            if not skip_sync:
                active_idx, B_active = self._maybe_recompact(tensors, B, active_idx, B_active)

        # Parity and selection already ran after the last pre-iteration.
        # With pre_iter_count == 0 no iteration has run yet; relay leg 1 overwrites this.
        if self.unconverged_correction == "first_leg":
            tensors["first_leg_hard_dec"].copy_(tensors["hard_dec"])
        # Device-side freeze + all-done check (fused).
        freeze_finished_lanes_kernel[(B,)](
            tensors["best_errors"],
            tensors["hard_dec"],
            tensors["gamma"],
            tensors["active"],
            tensors["found_count"],
            tensors["first_iter"],
            tensors["iter_counter"],
            tensors["sought_solutions"],
            self.stop_nconv,
            in_leg_python,
            False,  # count_iteration
            self.V,
            tensors["all_done_flag"],
            tensors["arrival_counter"],
            B,
        )
        # If every lane has stop_nconv solutions, skip legs entirely and return results now.
        # Also returned here when the caller requested skip_relay_legs.
        reduce_all_ge_kernel[(1,)](
            tensors["found_count"],
            self.stop_nconv,
            tensors["all_done_flag"],
            B,
        )
        if tensors["all_done_flag"].item() or skip_relay_legs:
            # Use lifetime-best solutions where they exist. Otherwise _unconverged_hard_dec.
            # A lane has a valid solution iff its best_weights entry is finite.
            has_solution = torch.isfinite(tensors["best_weights"])
            fallback_errors = torch.where(
                has_solution.view(-1, 1),
                tensors["best_errors"],
                self._unconverged_hard_dec(tensors),
            )
            errors = bitpack_errors(fallback_errors) if self.bitpack_output else fallback_errors
            iters = torch.where(
                tensors["first_iter"] >= 0,
                tensors["first_iter"],
                tensors["iter_counter"].expand_as(tensors["first_iter"]),
            )
            result = {
                "errors": errors,
                "weights": tensors["best_weights"],
                "valid_mask": tensors["found_count"] >= self.stop_nconv,
                "iterations": iters,
                "found_count": tensors["found_count"].to(torch.int32),
            }
            if return_last_posterior:
                result["last_posterior"] = tensors["posterior_ratios"].detach().clone()
            return result

        unfreeze_finished_lanes_kernel[(B,)](
            tensors["active"],
            tensors["found_count"],
            self.stop_nconv,
        )

        # Relay legs (R times)
        in_leg_python = True
        for leg in range(self.num_sets):
            tensors["in_leg"].fill_(1)
            tensors["sought_solutions"] = tensors["found_count"] + 1

            # Set leg gamma with the following priority:
            # 1) explicit_gammas (K×V) if provided
            # 2) gamma_dist_interval_by_error (V×2) if provided
            # 3) global gamma_dist_interval (scalar (min, max))
            # Cases 2 and 3 draw from seed + leg: one [1, V] row broadcast to all shots
            # (gamma_draw="broadcast") or one row per shot (gamma_draw="per_row").
            gamma_rows = 1 if self.gamma_draw == "broadcast" else B
            if explicit_gammas is not None:
                K = int(explicit_gammas.shape[0])
                row = explicit_gammas[((leg + 1) % K)]
                tensors["gamma"].copy_(row.unsqueeze(0).expand(B, -1))
            elif self.gamma_dist_interval_by_error_per_gpu is not None:
                gamma_intervals = self.gamma_dist_interval_by_error_per_gpu[gpu_idx]
                gamma_leg = sample_gamma_per_variable(
                    gamma_rows, self.V, gamma_intervals, device_str, self.seed + leg
                )
                tensors["gamma"].copy_(gamma_leg.expand(B, -1))
            else:
                gamma_min, gamma_max = self.gamma_dist_interval
                gamma_leg = sample_gamma_uniform(
                    gamma_rows, self.V, gamma_min, gamma_max, device_str, self.seed + leg
                )
                tensors["gamma"].copy_(gamma_leg.expand(B, -1))

            # Rust-equivalent per-leg reinitialization of messages:
            # reset variable<->check messages at the start of each leg while
            # keeping current beliefs (lambda_) carried over
            # Rust: initialize_check_to_variable() -> nu = zero
            # Rust: initialize_variable_to_check() -> mu = log_prior_ratios
            # Always reset messages between legs per Relay-BP spec
            # Compute active_idx once for the first iteration of the leg
            if B == 1:
                # For B=1, skip compaction - lane is always active
                device_str = self._device_strs[self.device_ids[gpu_idx]]
                active_idx = torch.tensor([0], dtype=torch.int32, device=device_str)
                B_active = 1
                # Ensure active[0] is 1 (should already be, but be explicit)
                tensors["active"][0] = 1
                # Store old count for device-side comparison (though we won't use it for B=1)
                tensors["old_active_count"].fill_(1)
            else:
                active_idx, B_active = self._compact_active_indices_on_device(
                    tensors, B, gpu_idx
                )
                # Update old count for device-side comparison
                tensors["old_active_count"].fill_(B_active)

            # OPTIMIZATION: Only reinitialize messages for ACTIVE lanes (lazy init)
            # This aims to reduce memory traffic when B_active << B
            # For example, if only 10% of lanes are active, we only write 10% of messages
            self._launch_init_messages_with_priors_EB(
                tensors["muT"],
                tensors["nuT"],
                B,
                active_idx=active_idx,
                B_active=B_active,
                graph=graph,
                log_prior_ratios=log_prior_ratios,
                gpu_idx=gpu_idx,
                prior_batched=prior_batched,
                tensors=tensors,
            )

            # Reset per-set valid flags so only one success can be counted in this set
            tensors["valid_solutions"].fill_(0)

            # Relay leg iterations loop
            # Per-iteration loop (configs cached automatically on first call)
            c2v_ahead = False
            for t in range(self.set_max_iter):
                skip_sync = (
                    t + 1
                ) % self._done_check_interval != 0 and t != self.set_max_iter - 1
                active_idx, B_active, all_done = self._run_bp_iteration(
                    t,
                    tensors,
                    B,
                    active_idx,
                    B_active,
                    graph,
                    log_prior_ratios,
                    gpu_idx,
                    in_leg_python,
                    force_hard=False,
                    prior_batched=prior_batched,
                    wj_override=wj_override,
                    skip_all_done_sync=skip_sync,
                    c2v_pre_launched=c2v_ahead,
                    prelaunch_next_c2v=self._overlap
                    and skip_sync
                    and t + 1 < self.set_max_iter,
                )
                c2v_ahead = self._overlap and skip_sync and t + 1 < self.set_max_iter
                if all_done:
                    break
                if not skip_sync:
                    active_idx, B_active = self._maybe_recompact(
                        tensors, B, active_idx, B_active
                    )

            # Parity and selection already ran after the last iteration of the leg.
            # The first leg that ran iterations is relay leg 1 when pre_iter_count == 0.
            if leg == 0 and pre_iter_count == 0 and self.unconverged_correction == "first_leg":
                tensors["first_leg_hard_dec"].copy_(tensors["hard_dec"])
            # Stop the legs only when every lane has stop_nconv solutions.
            reduce_all_ge_kernel[(1,)](
                tensors["found_count"],
                self.stop_nconv,
                tensors["all_done_flag"],
                B,
            )
            # Sync here is acceptable - only called once per leg, not in hot loop
            if tensors["all_done_flag"].item():
                break

            unfreeze_finished_lanes_kernel[(B,)](
                tensors["active"],
                tensors["found_count"],
                self.stop_nconv,
            )

        # Prepare output
        # A lane with no valid solution returns _unconverged_hard_dec (first or last leg)
        has_solution = torch.isfinite(tensors["best_weights"])
        fallback_errors = torch.where(
            has_solution.view(-1, 1),
            tensors["best_errors"],
            self._unconverged_hard_dec(tensors),
        )
        if self.bitpack_output:
            errors = bitpack_errors(fallback_errors)
        else:
            errors = fallback_errors

        # Build per-lane iteration counts (Rust-like): first_iter if set, else per-lane iter_counter
        iters = torch.where(
            tensors["first_iter"] >= 0, tensors["first_iter"], tensors["iter_counter"]
        )

        result = {
            "errors": errors,
            "weights": tensors["best_weights"],
            "valid_mask": tensors["found_count"] >= self.stop_nconv,
            "iterations": iters,
            "found_count": tensors["found_count"].to(torch.int32),
        }
        if return_last_posterior:
            result["last_posterior"] = tensors["posterior_ratios"].detach().clone()
        return result

    def get_stats(self) -> Dict:
        """Get decoder statistics."""
        return {
            "graph": self.graphs[0].get_stats(),
            "parameters": {
                "pre_iter": self.pre_iter,
                "num_sets": self.num_sets,
                "set_max_iter": self.set_max_iter,
                "gamma0": self.gamma0,
                "gamma_dist_interval": self.gamma_dist_interval,
                "stop_nconv": self.stop_nconv,
                "dtype": self.dtype_str,
                "device": self.device_ids,
                "algo": self.algo,
            },
        }
