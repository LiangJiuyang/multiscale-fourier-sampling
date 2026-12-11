# Halo performance measurements — 2026-09-28

## Method

All runs used the existing exclusive Genoa allocation 7125889 on worker7272.
OpenMPI 4.1.8 and icpx 2025.0.4 were loaded through the project's specified
modules. Compiler flags came from `cmake/Modules/RBDMKProduction.cmake`, and
the project's object-code verifier passed, including compiler identity,
recorded flags and the required SVML call boundaries.

The baseline communication source is from commit
`a6fe6df355cef8ab6c3d563b3fdd0c3f410ab083`. Baseline and candidate link identical
benchmark and solver objects, replacing only the communication implementation.
MPI tasks were bound to cores on the same node. Compilation and runs were
sequential, with at most 32 cores in use.

The existing `bench_nodeowner.cpp` drives the actual halo exchange with uniform
synthetic coefficients and checks against its serial oracle. Parameters were
`-nroot 4 -nlev 2 -w 40,365 -steps 60 -p2 axis -cap 32 -csv`, at 4 and 32 ranks.
Five before/after pairs alternated execution order. This is a communication
microbenchmark; its local work is not a molecular dynamics trajectory.

## Regression found and removed

The first candidate also retained outgoing wire-buffer sizes to skip repeated
zero initialization. At 32 ranks and 365 modes, all five initial coarse-level
pairs were slower (paired speedup median 0.948).

An additional three-repeat ablation used 100 steps and 365 modes at 32 ranks.
The packing-only change gave speedup medians of 0.943 at level 0 and 0.937 at
level 1. Routing-only results were 0.996 and 0.988; restoring distinct message
tags did not remove the packing regression. These measurements identify the
packing change as detrimental on this workload; they do not establish a
hardware-level explanation.

The outgoing-buffer change was reverted. The final implementation retains
unique-peer routing, removal of the 15-hop cap, reusable plan/request storage
and direct peer counting. It preserves the original outgoing packing behavior.

## Final communication comparison

Times are medians of five runs, in microseconds per exchange. Speedup is the
median of the five paired baseline/candidate ratios, so it need not equal the
ratio of the two marginal medians. Ranges show all five paired ratios, not a
confidence interval. Messages include count, ID and coefficient sends.

| Ranks | Level | Modes | Before µs | Final µs | Paired speedup | Pair range | Messages/rank |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 40 | 31.502 | 29.876 | 1.059 | 1.010–1.237 | 8→6 |
| 4 | 0 | 365 | 76.057 | 74.622 | 1.020 | 0.978–1.103 | 8→6 |
| 4 | 1 | 40 | 101.649 | 99.979 | 1.020 | 0.991–1.219 | 8→6 |
| 4 | 1 | 365 | 340.828 | 337.457 | 1.000 | 0.938–1.129 | 8→6 |
| 32 | 0 | 40 | 41.219 | 40.044 | 1.029 | 1.017–1.031 | 24→21 |
| 32 | 0 | 365 | 157.689 | 155.293 | 1.021 | 0.987–1.051 | 24→21 |
| 32 | 1 | 40 | 135.020 | 132.506 | 1.013 | 1.012–1.028 | 16→15 |
| 32 | 1 | 365 | 583.851 | 574.748 | 1.007 | 0.992–1.053 | 16→15 |

Payload byte counts matched in every final pair. All benchmark correctness
checks passed. The untouched allreduce control's ratios of before/after median times ranged from
0.976 to 1.046 across these configurations, so small timing differences should
not be generalized. The clearest repeated improvements are the 40-mode
coarse-level exchanges; wide-batch improvements remain small or inconclusive.

After the packing revert, the full numerical validation was rerun: both wire
precisions passed the 1/2/3/4/32-rank reuse tests. Full halo oracles at
2/3/4/32 ranks passed all 792 configurations, including thin domains that need
more than 15 hops (maximum relative errors: FP32 9.81e-8, FP64 1.57e-15).
The original source again failed the 32-rank negative control as expected.

## Complete LAMMPS loop

A full static LAMMPS executable was built with `RBDMK_PRODUCTION_BUILD=ON`,
MPI enabled, OpenMP disabled, the KSPACE package and the internal KISS FFT.
The mandatory post-build verifier and `ctest -R rbdmk_codegen` passed.
Downloads were disabled. The candidate remains at
`build-lammps-perf/candidate/lmp`.

The baseline uses the same static archive with only `rbdmk_comm.cpp.o`
replaced by the old source compiled with the candidate's exact CMake command.
The archive member list was checked to be identical, and executable link
arguments differ only in archive and output paths. An initial direct-object
override changed link ordering; its measurements are retained as `initial_link`
in the CSV but excluded from the final table.

The input `in.halo_performance` creates 8192 atoms with equal positive and
negative charges in a periodic 32×32×32 cell. It uses `exchange halo`, tree
depth 1, 365 deterministic head modes and 40 sampled tail/far modes. Positions
are held fixed while actual pair and kspace forces are computed. Each run has
10 warmup steps followed by 200 measured steps. This is a reproducible synthetic
timing fixture, not a validated material model or a moving-particle trajectory.

Five pairs at each rank count alternated execution order. Times below are
milliseconds per step; Kspace and Pair are LAMMPS's reported rank-average times.
Speedup and ranges use the same paired-ratio convention as above.

| Ranks | Section | Before ms | Final ms | Paired speedup | Pair range |
|---:|---|---:|---:|---:|---:|
| 4 | Complete loop | 4.384905 | 4.440350 | 0.9830 | 0.9470–1.0130 |
| 4 | Kspace | 3.445700 | 3.502750 | 0.9793 | 0.9322–1.0162 |
| 4 | Pair control | 0.831050 | 0.832550 | 0.9997 | 0.9961–1.0041 |
| 32 | Complete loop | 1.030175 | 1.018715 | 1.0096 | 0.9993–1.0272 |
| 32 | Kspace | 0.835800 | 0.828250 | 1.0063 | 0.9968–1.0294 |
| 32 | Pair control | 0.105125 | 0.103020 | 1.0201 | 1.0120–1.0244 |

All printed potential, Coulomb and long-range energy values matched exactly
between each final before/after pair at all seven reported timesteps. This
checks printed energies, not bitwise equality of every per-atom force.

The end-to-end improvement is small: about 1% in the 32-rank paired median,
while the 4-rank paired median is slower and the ranges cross unity. The Pair
control also moves by about 2% at 32 ranks. These results do not establish a
general full-simulation speedup. The supported conclusions are fewer halo
messages, modest gains in some small-batch exchanges, and restored correctness
for the previously truncated hop range.

## Artifacts

- `halo_performance_2026-09-28.csv`: all 570 raw rows, labeled `initial`,
  `ablation` or `final`; includes the unchanged node-owner/allreduce controls.
- `build-halo-perf/compare.sh`, `ablation.sh`, `finalize.sh`: executed commands.
- `build-halo-perf/codegen.final.log`: production flag/code-generation checks.
- `build-halo-perf/final.<version>.n<ranks>.r<repeat>.log`: final paired logs.
- `lammps_halo_performance_2026-09-28.csv`: 40 complete-loop timing rows,
  retaining both `initial_link` and final `matched_archive` phases.
- `in.halo_performance`: the executed self-contained 8192-atom input.
- `build-lammps-perf/run.sh`, `build.sh`, `prepare_archive_baseline.py`,
  `rerun.sh`: full build and comparison commands; configuration/build logs,
  `baseline_compile.json` and `baseline_link.archive.json` record the settings.
- `build-lammps-perf/final.<version>.n<ranks>.r<repeat>.log`: final full-run logs.
- `build-lammps-perf/source_sha256.json`: source and input checksums.

The build directories are local artifacts ignored by Git. The CSV and this
report preserve the measurements independently of those directories.
