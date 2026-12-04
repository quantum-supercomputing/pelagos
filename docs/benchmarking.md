# Benchmarking and equivalence checks

`pelagos.bench` measures the throughput of the Triton relay-BP decoder on a stim circuit and
checks that a change to the decoder leaves its outputs unchanged, or statistically equivalent
when it cannot be bit-identical. It needs the `gpu` and `stim` extras (and `rust` for the Rust
reference mode).

## Throughput runs

```bash
uv run python -m pelagos.bench.throughput \
  --circuit "tests/testdata/bicycle_bivariate/circuit=bicycle_bivariate_72_12_6_memory_X,distance=6,rounds=6,error_rate=0.003,noise_model=uniform_circuit,basis=CX,A=x^3+y+y^2,B=y^3+x+x^2.stim.gz" \
  --name bb72_x --B 1000 --n-batches 10 --out results.jsonl
```

The run builds the decoder, decodes one warm-up batch (which also autotunes on a cold cache),
then times `--n-batches` batches of `--B` shots. Each timed batch covers the host-to-device
copy, the decode and the synchronisation. One JSON line is appended to `--out` and printed,
with `shots_per_s`, `us_per_lane_iteration`, `ler` and `conv_rate`, and the metadata needed
to compare runs: the autotune cache path and hash (and whether the run wrote it), a hash of
the package sources, the GPU name, and `gpu_busy`, set when another process used the GPU or
its state could not be read.

- `--relay-kwargs '{"stop_nconv": 1}'` merges `RelayBPDecoder` arguments into the defaults
  (`pelagos.bench.throughput.RELAY_DEFAULTS`).
- `--mode rust` decodes with the Rust reference (`relay-bp`) on all CPU cores.
- `--outputs run.npz` saves per-shot `fail`, `converged`, `found_count`, `iterations`,
  `weights` and a correction hash `ehash`, for the comparisons below.
- `--max-seconds` stops after the batch that exceeds the time budget.

Shots are sampled from the circuit with `--seed`, so two runs with the same seed and batch
size decode the same shots. When the detector error model contains mechanisms that always
occur, `CheckMatrices.from_dem` prunes them; the workload XORs `syndrome_bias` into every
sampled syndrome and `observables_bias` into every predicted observable vector.

## Kernel timings

```bash
uv run python -m pelagos.bench.kernel_bench --circuit <circuit> --name bb72_x \
  --B 1000 --B-active 1000,100,10
```

prints the median time of one c2v and one v2c launch with the given numbers of active lanes,
which shows how kernel cost scales as shots converge and drop out of a batch.

## Comparing two decoders

`pelagos.bench.equivalence.assert_bit_identical(a, b)` compares two output mappings (decoder
outputs, or the arrays of two `--outputs` files) key by key and reports the first difference.

For changes that are not bit-identical, `compare_statistical` takes the per-shot outcomes of
two runs on the same shots and returns exact McNemar p-values for logical failures and
convergence, Wilson intervals for both LERs, iteration quantiles, the relative shift of the
mean iteration count and the fraction of shots with equal corrections. The comparison passes
when it is conclusive (one decoder has at least `min_failures` failures), both p-values
exceed `alpha` and the iteration shift is within `iter_mean_rel_tol`.
