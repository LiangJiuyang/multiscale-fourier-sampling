# Staged RBDMK acceleration experiment — 2026-10-10

## Objective and fixed model

Measure the separate and cumulative effects of cache reuse, explicit double-precision
Pair SIMD, and sampled-tree communication overlap / collective merging. Preserve
the current force estimator: eps=1e-3, pF=200, pN=120, head=6, npl=200,
root=L/4, and Coulomb/LJ cutoffs of 10 Å. Use the original local cfg1 L80/L160
data already verified in `build-grid-mpi-external/configs.json`.

All work and temporary files remain under the literal project path
`/mnt/ceph/users/jliang/lammps-rbdmk`. Preserve previous binaries and results.
No new build, submission, or numerical campaign is authorized by this plan alone.

## Independent controls and comparison arms

Use one newly built production binary, with the same compiler and numerical flags
for every arm. Runtime controls select only the new optimizations; existing
optimizations remain enabled.

| Arm | RBDMK_REUSE_CACHES | RBDMK_PAIR_SIMD | RBDMK_TREE_OVERLAP | RBDMK_TREE_REDUCE_MERGE |
|---|---:|---:|---:|---:|
| baseline | 0 | 0 | 0 | 0 |
| cache | 1 | 0 | 0 | 0 |
| pair | 1 | 1 | 0 | 0 |
| overlap | 1 | 1 | 1 | 0 |
| merged | 1 | 1 | 1 | 1 |
| pppm4 | 0 | 0 | 0 | 0 |

The merge arm combines the existing excursion reduction with the exact batch
identity MIN/MAX guard. It does not fuse tree head/tail interior messages.
Leaf head/tail messages were already fused before this experiment.

PPPM uses the previously validated actual-1e-4 ik meshes (75^3 / 150^3,
order 5, gewald 0.34, table 12). Its substantially lower force error means
its time comparison is not an equal-accuracy speedup claim.

## Implementation safeguards

- Cache immutable head/CDF preparation by complete input identity; invalidate
  at initialization and geometry changes. Particle grouping may be reused only
  within an explicit force invocation, never by timestep or pointer alone.
- Keep scalar Pair fallback. Use exact sqrt/division and the existing polynomial;
  preserve ordered Newton writes, special bonds, cutoff masks, energy and virial.
- Complete asynchronous far reduction before near force accumulation so the
  far-then-near order is retained. Keep MPI buffers alive and collective ordering
  uniform on empty ranks and changing tree coverage.
- Preserve all-rank batch disagreement detection with MIN/MAX. A SUM digest is
  not a valid replacement. New collective controls must agree across ranks.

## Build and correctness gates

Build in a separate project output directory using the existing authorized
Intel/OpenMPI/FFTW environment and recorded production flags. Recompile every
translation unit affected by changed headers; do not modify old objects or binaries.

Before performance work:

1. Verify Intel AVX-512/SVML code generation and record all source/binary hashes.
2. Run targeted cache and Pair SIMD scalar comparisons, including arbitrary batches,
   same-timestep changing coordinates, tails, repeated neighbors and masks.
3. Run existing sampled-tree MPI correctness gates with small rank counts and
   selected 96/192/384-rank checks, including empty ranks and changing occupancy.
4. Compare new all-controls-off and optimized forces/energy with the preserved old
   binary on original cfg1 data at identical decompositions and random timesteps.
   Verify unchanged batch selection and force differences at the established
   floating-point floor. Recheck frozen error/variance with small scalar outputs.
5. Exercise real moving-atom dynamics as a correctness smoke test; do not infer
   production dynamics performance from frozen windows.

## Formal timing campaign

- Four exclusive Genoa/Rocky9 nodes; 96 MPI ranks per node, one thread per rank.
- L80/L160, 1/2/4 nodes, six arms, six paired repetitions: **216 formal windows**.
- Rotate arm ordering across paired repetitions. Preserve the same allocated
  host subsets, inputs and timestep/sample sequence for all paired arms.
- Separate 200 warmup steps. Pilots choose a common per-shape window long enough
  that the fastest arm has at least roughly 10 seconds of measured Loop time.
- Use the established nearly frozen timestep=1e-6 fs timing protocol; retain SHAKE.
- Collect Pair/Kspace/Comm/Modify and whole-step time. Run separate bounded
  nonverbose tree profiles, with phase instrumentation disabled in formal windows.
- Output small logs/scalar statistics. Force arrays, if required for correctness,
  are bounded and restricted to named cfg1 comparisons.

Expected resources: one finite four-core build/gate job (up to 32 GB), then the
four-node campaign. Compilation uses at most four concurrent compiler processes.
Estimated campaign duration after allocation: 60–100 minutes, with a three-hour
Slurm safety limit. Ask the user for resource approval before compilation or
submission. Correctness failure stops timing; fix and rerun only affected gates.

## Audit and decision

Independently parse raw Loop times and section tables; check controls, inputs,
binary hashes, placement, warmup exclusion and window duration. Report medians,
paired geometric speed ratios and 95% bootstrap intervals for each incremental
change and the cumulative result. If an optimization regresses a shape, retain
its opt-out and choose defaults from measured evidence. Do not sum per-phase
rank maxima into whole-step wall time or call waits pure network cost.
