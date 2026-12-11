# RBDMK versus PPPM: bounded benchmark plan

Status: completed on 2026-09-28. See the
[timing and force-accuracy report](pppm_comparison_2026-09-28.md).

## Comparison

Use the existing production executable with identical compiler, MPI and
hardware for every method. Report the KISS FFT backend explicitly: this
comparison does not measure a separately tuned FFTW/MKL PPPM build.

The configuration has 8192 charges, equal positive and negative populations,
in a periodic box of side 32. Reproducible random displacements of at most
0.1 per coordinate avoid the vanishing forces of a perfect lattice.
Timing uses frozen coordinates and performs both pair and kspace force work.

| Method | Short-range cutoff | Long-range parameters |
|---|---:|---|
| RBDMK halo | 4 | eps=1e-4, root width=8, n/leaf=16, far=40, tail=40, head=4 |
| RBDMK tree | 4 | Same RBDMK parameters |
| PPPM | 4 | tolerance=1e-4, default interpolation order |
| PPPM | 8 | tolerance=1e-4, default interpolation order |

The two PPPM cutoffs test the real-space/mesh cost tradeoff. Report both;
do not select the slower case to inflate a speedup.

## Force accuracy

The solvers' tolerance parameters have different meanings. Measure actual
total-force error separately from timing. Compare against PPPM at 1e-9,
cutoff 8, interpolation order 7, with pair tables disabled; check reference
sensitivity using 1e-7 as well. These are numerical references, not an
analytic exact solution.

Generate one force snapshot per PPPM setting and eight timestep-seeded
snapshots for each RBDMK backend, all at 32 ranks. Forces are captured before
any force-zeroing fix is installed. Sort by atom ID and verify identical
types and positions before comparing. Report RMS absolute and relative
force errors, including RBDMK batch variability. If errors differ, describe
the timing as a comparison at the listed settings, not at equal accuracy.

## Resource and output bounds

- Existing Genoa allocation, at most 32 MPI ranks, one thread per rank.
- 4 and 32 ranks; five repetitions for each of four methods: 40 timing runs.
- 20 warmup + 400 timed steps per run; rotate/reverse method execution order.
- Six short accuracy invocations; 20 total force snapshots, approximately
  30 MB or less for this configuration.
- Whole campaign limited to 20 minutes; individual invocations limited to
  60 seconds for timing and 90 seconds for accuracy.
- All inputs, logs, snapshots and MPI temporary files remain in
  `test/rbdmk/build-pppm-comparison`.
- Report complete loop time, Pair and Kspace time, steps/s, repeat spread,
  PPPM grid/order and measured force accuracy. No multi-node scaling claim.

Preparation (does not run simulations):

```bash
python3 test/rbdmk/prepare_pppm_benchmark.py
bash -n test/rbdmk/run_pppm_benchmark.sh
```

After authorization and loading the same MPI/compiler modules as the build:

```bash
export RBDMK_BENCH_JOB=7130019  # recheck that this allocation is still active
timeout -k 10s 1200s bash test/rbdmk/run_pppm_benchmark.sh
```
