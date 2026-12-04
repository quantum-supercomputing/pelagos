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

## Continuous batching (refill)

Without refill, a batch runs until its slowest shot finishes: converged lanes are frozen but
the batch keeps iterating for the few that are still decoding. With `refill=True` the decoder
keeps `refill_slots` shots in flight. Each slot has its own leg and iteration-in-leg counter;
every `refill_interval` iterations (or earlier, when every running slot has reached the end
of its leg) a boundary step on the host finishes the shots whose leg ended with `stop_nconv`
solutions or after the last leg, writes their outputs at their shot's row, loads the next
queued shots into the freed slots and starts the next leg of the other ended slots.

```python
dec = RelayBPDecoder(H, priors, refill=True, refill_slots=1000, refill_interval=8,
                     v2c_kernel="vtile", tail_max_active=64, msg_layout="slot", c2v_msg="code")
out = dec.decode(syndromes)          # all N shots in one call, N >> refill_slots
print(dec.last_refill_stats)         # boundary_steps, mean_free_slots, idle_slot_iterations
```

Per-shot outputs are bitwise equal to decoding the same shots without refill in batches of
`refill_slots` (the batch size fixes the autotuned select config, which sets the summation
order of `weights`). Refill pays off when shots finish at very different times, so that a
batch spends many iterations on a short tail of unconverged shots; when most shots run the
same number of iterations there is no tail to recover and refill can be slower.

Refill requires throughput mode, `algo="relay"`, one GPU, `pre_iter >= 1`,
`gamma_draw="broadcast"`, flood-fill scheduling and a constant (or no) normalized min-sum
alpha, and rejects `fast_max_unconverged_pct`, `recompact_frac > 0` and `overlap_select`.
`decode` rejects `init_posterior`, `init_gamma`, `skip_relay_legs`, `pre_iter_override`,
`return_last_posterior` and `prior_llr`.

To compare refill with chunked decoding of the same shots, pass `--shots-per-call`, a
multiple of `--B`: without refill each call decodes its shots in chunks of `--B`, with refill
it passes them to one `decode`:

```bash
uv run python -m pelagos.bench.throughput --circuit <circuit> --name bb72_x --B 1000 \
  --n-batches 3 --shots-per-call 10000 --out results.jsonl \
  --relay-kwargs '{"refill": true, "refill_slots": 1000, "refill_interval": 8}'
```

