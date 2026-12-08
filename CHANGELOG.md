<!-- Modified 2026 by AMD to document process-per-GPU execution. -->

# Changelog

All notable changes to Pelagos are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `pelagos.bench.throughput --preset`: named decoder settings. `default` keeps the previous
  settings; `paper-144` and `paper-288` are Table I of "Scaling Pêlagos" (arXiv:2611.16285)
  for the bundled [[144,12,12]] and [[288,12,18]] XZ circuits. Each output line records the
  preset and the decoder arguments used.
- Opt-in process-per-GPU execution (`backend_config={"execution": "process"}` in
  `RelayDecoder`, or `pelagos.process.ProcessRelayBPDecoder`), with one persistent worker per
  GPU, parallel host-side preparation of syndromes and observables, and decoded errors
  returned through shared memory. The default backend and the decoding kernels are unchanged.
  See [docs/process-backend.md](docs/process-backend.md).
- `pelagos.bench`, benchmark and equivalence tooling for the Triton decoder: timed decoding
  runs on a stim circuit (shots/s, iterations per shot, logical error rate) with a command
  line (`python -m pelagos.bench.throughput`), per-kernel timings at a chosen number of
  active lanes (`python -m pelagos.bench.kernel_bench`), a per-shot bit-identity check, and
  a paired statistical comparison (McNemar on failures and convergence, iteration shift)
  for changes that are not bit-identical. No decoder changes. See
  [docs/benchmarking.md](docs/benchmarking.md).
- Throughput switches for `RelayBPDecoder`, also accepted in
  `RelayDecoder`'s `backend_config`: `v2c_kernel="vtile"` (variable-tiled v2c kernel),
  `tail_max_active` (separately tuned kernel configs for the last few active lanes),
  `done_check_interval` (read the all-done flag every N iterations), `msg_layout="slot"`
  (messages indexed by active-lane slot), `c2v_msg="code"` (compressed check-to-variable
  messages), `recompact_frac` (rebuild the active-lane list when few lanes remain),
  `parity="sparse"` (incremental parity) and `overlap_select` (parity, select and freeze on a
  second CUDA stream). Each leaves every output bitwise equal to the generic path; see
  Changed for which of them are now the defaults.
- Opt-in `mu_dtype="float16"` for `RelayBPDecoder` (and `backend_config`), with
  `c2v_msg="code"` and `data_type="float32"`: variable-to-check messages are stored in fp16,
  saturated to +-60000, and converted to fp32 when loaded; all arithmetic stays fp32. Outputs
  are not bitwise equal to fp32 storage, because of the rounding and saturation of those
  messages.
- Opt-in continuous batching for `RelayBPDecoder` (`refill=True`, also in `RelayDecoder`'s
  `backend_config`): `refill_slots` lane slots decode all shots of one `decode` call, and a
  slot whose shot finishes loads the next queued shot at the next boundary step (every
  `refill_interval` iterations). Per-shot outputs are bitwise equal to the decoder without
  refill at a batch size of `refill_slots`. Single GPU; unsupported options
  raise `ValueError`. `python -m pelagos.bench.throughput` gains `--shots-per-call` to compare
  refill against chunked decoding of the same shots. See
  [docs/benchmarking.md](docs/benchmarking.md#continuous-batching-refill).

### Changed

- The variable-to-check messages are implicit by default (`sum_nu`, also in `RelayDecoder`'s
  `backend_config`): the v2c kernel stores each variable's mixed belief and nu sum in a
  `[V, B]` layout instead of the per-edge `muT` rows, and the c2v kernel rebuilds the
  messages from them in the same arithmetic order. Every output is bitwise equal. On an H100
  with the paper presets and refill this is 1.04x the throughput on [[144,12,12]] and 1.07x
  on [[288,12,18]], and `muT` is no longer allocated: 3.2 GiB less GPU memory on
  [[144,12,12]] at 2048 refill slots and 4.8 GiB on [[288,12,18]] at 1024. `sum_nu=None`
  (the default) turns it on with `v2c_kernel="vtile"` and off with `"btile"`;
  `sum_nu=False` restores the `muT` rows. The c2v and v2c autotune keys carry `sum_nu`, so
  the first decode with it retunes those kernels once.
- `RelayDecoder.decode_detailed_batch_from_syndromes` computes `decoding_quality` for all
  shots of a batch in one float64 matrix-vector product on the device of the decodings,
  instead of one `np.dot` per shot on the host. Decodings and all other fields are unchanged;
  `decoding_quality` can differ from the per-shot sum in the last float64 bits.
- Faster throughput-mode defaults, with corrections, convergence and iteration counts
- Faster defaults, with corrections, convergence and iteration counts
  unchanged: `done_check_interval` defaults to 64 (the host reads the all-done flag once per
  64 iterations instead of every iteration), the v2c kernels no longer store the mixed
  priors (`lambda_`), which nothing reads, and `check_and_select_kernel` is autotuned on an
  input with every 64th lane converged, so its weight pass is timed and the chosen config no
  longer varies between tune caches. The chosen select config sets the summation order of
  `weights`, which can differ from before in the last float32 bits. Autotune cache entries
  for the select kernel carry a new key, so it is retuned once.
- `RelayBPDecoder` (and `RelayDecoder`'s `backend_config`) now default to the variable-tiled
  v2c kernel, slot message layout, coded check-to-variable messages and tail kernel configs:
  `v2c_kernel="vtile"`, `msg_layout="slot"`, `c2v_msg="code"` and `tail_max_active=64`. On an
  H100 this is 1.8x to 3.0x the previous throughput on the bundled bivariate-bicycle
  circuits, with the same outputs. `v2c_kernel="btile"`, `msg_layout="lane"`,
  `c2v_msg="full"` and `tail_max_active=0` restore the previous kernels; `v2c_kernel="btile"`
  needs `c2v_msg="full"`. The first decode on an empty autotune cache tunes more kernels: up
  to about 30 s longer on an H100.

### Removed

- The `perf` argument of `RelayBPDecoder` (and the `"perf"` key of `RelayDecoder`'s
  `backend_config`, and `--perf` of `pelagos_benchmark.py`), with the row-wise
  `perf="default"` path and its kernels. The decoder always runs the batched throughput
  kernels, which are faster from a few shots per call upwards (on an H100, 1.9x at 16 shots and
  11x at 1000 shots on the bundled [[72,12,6]] circuit). `pelagos_benchmark.py` previously
  defaulted to `--perf default`.
- Layered scheduling: the `scheduling` argument and `layered_k_iters`,
  `layered_block_policy`, `layered_num_blocks`, `layered_target_edges_per_block` and
  `layered_block_seed` of `RelayBPDecoder` and `RelayDecoder`'s `backend_config`, the
  `--scheduling` and `--layered-*` flags of `pelagos_benchmark.py`, and the block-layered and
  delta-trick kernel paths. Every iteration is flood-fill (all checks, then all variables).
- `RelayBPDecoder` uses continuous batching (refill) by default. `refill=None` (the new
  default) refills whenever the decoder settings and the `decode()` call support it and falls
  back to the batched loop otherwise; `refill=True` still raises on unsupported options and
  `refill=False` turns it off. `refill_slots=None` (the new default) picks min(2048,
  2**31 // E) rounded down to a multiple of 64. Corrections, found counts and iterations are
  the same as without refill; `weights` can differ in the last float32 bits. On one H100 with
  the paper presets, refill was faster at every call size from 256 to 16,384 shots, by up to
  1.36x ([[144,12,12]]) and 1.35x ([[288,12,18]]).

### Fixed

- `RelayDecoder` passed `refill=False` and `refill_slots=1000` to `RelayBPDecoder` when
  `backend_config` did not set them, so it never used the refill default. Without these keys
  it now keeps `RelayBPDecoder`'s defaults (`refill=None`, `refill_slots=None`).
- `CheckMatrices.prune_decided_errors` (and `CheckMatrices.from_dem`, which calls it by
  default) computed `observables_bias` from the detector check matrix, so it equalled
  `syndrome_bias`. It now uses the observables matrix, and both biases are 1-D `uint8`
  arrays. Only DEMs with mechanisms of prior at least `1 - threshold` were affected.
- `CheckMatrices.prune_decided_errors` and `CheckMatrices.from_dem` now reject a `threshold`
  outside `[0, 0.5)` with a `ValueError`. At 0.5 or more a mechanism could fall in both the
  never-occurring and the always-occurring range, so it was removed from the matrices and also
  folded into both biases (#17). The default `threshold=0.0` is unchanged.
- `CheckMatrices.from_dem` combined the priors of decomposed hyperedges that share an edge by
  adding them, which overstates the edge's probability and can reach 1 or more, so pruning
  dropped an uncertain edge as always occurring (#16). The edge prior is now the XOR
  combination `(1 - prod(1 - 2 p_i)) / 2`; an edge used by one hyperedge keeps its prior
  exactly. Only DEMs that `from_dem` decomposes are affected: the bundled bivariate-bicycle
  circuits take the undecomposed path and get the same matrices as before.
- `pelagos_benchmark.py` sampled per-mechanism errors over every DEM mechanism, but decoded
  them with the pruned check matrices, so a DEM with an always- or never-occurring mechanism
  failed the decoder's column check (#15). `CheckMatrices` now records `kept_columns`, the
  columns that pruning kept (`None` when nothing is pruned), and the benchmark keeps only those
  columns of each sampled batch. The bundled circuits prune nothing and are unaffected.
- `pelagos.bench` edge cases from the review of #8: `kernel_bench` now times the kernels on the
  state the decode leaves behind (it ran on buffers reset to zero), rejects `B_active` outside
  `1..B` and multi-GPU decoder settings, and launches on the decoder's GPU. `throughput` rejects
  `n_batches < 1`, no longer fails when `CUDA_VISIBLE_DEVICES` is unset on device 1 or later,
  no longer counts its own process as foreign under a PID namespace (`gpu_busy` was always true
  in containers), establishes its CUDA context before the first busy check so a process already
  on the GPU is seen there too, and passes the real observables matrix to the Rust runner.
  `compare_statistical` rejects inputs of different lengths and handles iteration means of zero
  or with no converged shots explicitly.

## [0.1.0] - Unreleased

First public release.

### Added

- Relay-BP-S and plain min-sum BP decoders for qLDPC codes, as fused Triton kernels
  (`RelayBPDecoder`), batched across syndromes, with `float16`, `float32` and `float64` data types.
- CUDA and ROCm support through Triton; the backend is detected at construction time.
- Batch-independent results: each shot stops on its own `stop_nconv`, and the `gamma_draw`
  option (default `"broadcast"`) shares each relay leg's memory strengths across the batch, so
  a shot decodes the same regardless of batch size or position. `gamma_draw="per_row"` draws
  per shot instead.
- Iteration counts and explicit-gamma rows that match the `relay-bp` Rust reference, and a
  `valid_mask` that is True exactly where `found_count >= stop_nconv`.
- `unconverged_correction` option for shots that find no solution: `"first_leg"` (default,
  as in the Rust reference) returns the hard decision at the end of the pre-iter leg, or of
  relay leg 1 when `pre_iter=0`; `"last_leg"` returns the one from the last leg that ran.
- `DecodeResult.found_count`: the number of solutions found for each shot, reported by both
  `RelayDecoder` detailed-batch methods.
- `RelayDecoder` and `ObservableDecoderRunner` adapters with an interface compatible with the
  `relay-bp` Rust package.
- `CheckMatrices.from_dem` for building decoding problems from stim detector error models.
- `pelagos_benchmark.py` benchmark CLI, with a Rust backend for side-by-side comparison.
- Bundled stim circuits for the [[18,4,3]], [[72,12,6]], [[144,12,12]] and [[288,12,18]]
  bivariate bicycle codes.
- Tutorial 1: a single-GPU quickstart notebook.
- Tests, including bit-exact comparison against the Rust reference (GPU), and CPU-only CI.

[Unreleased]: https://github.com/quantum-supercomputing/pelagos/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/quantum-supercomputing/pelagos/releases/tag/v0.1.0
