# RBDMK runtime acceleration controls

These switches select the reviewed staged implementation and the Pair/head
hotspot optimizations. They retain the same sampled force estimator. The
measured candidate was validated on one, two and four Genoa nodes and copied
into the working source after the complete audits. Existing production binaries
require a fresh build. The [portable maintainer report](reports/parallel_acceleration_2026-10-11/README.md)
contains the three campaigns and their recorded provenance.

## Switches and defaults

Set these variables before launching the MPI program. Accepted values are
`0` and `1`; an unset variable selects the default below.

| Variable | Default | Effect when enabled |
|---|---:|---|
| `RBDMK_REUSE_CACHES` | 1 | Reuse tail sampling distributions, exact head mode/weight plans and scratch. Share particle leaf grouping within one explicit force invocation. |
| `RBDMK_PAIR_SIMD` | 1 on supported CPUs | Evaluate the fused Pair polynomial with AVX-512 double arithmetic, exact square root/division and ordered Newton writes. Unsupported CPUs use the scalar path. |
| `RBDMK_TREE_OVERLAP` | 1 | Start the global far structure-factor reduction asynchronously and perform independent Tree work while it is outstanding. |
| `RBDMK_TREE_REDUCE_MERGE` | 1 | Combine the world excursion check and batch-identity MIN/MAX guard into their shared collective. |
| `RBDMK_PAIR_PACK` | 0 | Gather Pair charge/type/coefficient metadata with AVX-512 masks and use register permutations for small type tables. |
| `RBDMK_HEAD_RUN_EVAL` | 0 | Reuse the XY phase product across adjacent head modes with the same `(mx,my)`, preserving mode accumulation order. |

`RBDMK_REUSE_CACHES=0` selects the original per-call preparation for these
additional caches. The older canonical twist-table cache has its own lifetime
and remains available. Cached head plans check the actual batch, reciprocal
spacing and level count; initialization and rescaling invalidate their data.
Particle leaf grouping ends with the force invocation. Repeated force calls
at the same timestep still observe new coordinates.

Pair metadata packing requires the fused `lj/cut/coul/rbdmk` polynomial Pair
path and enabled SIMD on a CPU with the required AVX-512/FMA support. Coordinate
rows may have arbitrary addresses. Charges, types and coefficients are selected
with masked loads/gathers; repeated neighbor indices retain scalar ordered
force writes. The logged Pair kernel is `scalar`, `avx512-x8` or
`avx512-x8-pack`, according to the effective path.

Head runs cache a mode-index partition, with particle phases generated for the
current coordinates on every force call. They retain no particle phase data
across timesteps. Each run reads the original `mz` index at each batch slot,
including holes, duplicates and reversed order. The original-configuration
head=6 benchmark retains all **1095 head modes**. This switch works with the
portable or AVX-512 vector evaluator; the `RBDMK_NEAR_VEC=0` scalar oracle is
unchanged. `RBDMK_NEAR_VEC` is a separate diagnostic control, outside the six
switches above.

Tree overlap keeps the far request and buffers alive through the independent
Tree work. It waits before using the reduced structure factors and applies
the far force before accumulating near particle forces. Collective merging
combines world checks, including the exact disagreement guard; Tree head/tail
messages follow their existing transport schedule. It introduces no SUM-only
replacement for the MIN/MAX batch-identity check. The Tree controls and head
switch are agreed collectively at setup: disabling a control on any rank
disables it across the communicator. Export the same settings to all ranks.

## Local protection for precise floating-point compilation

The Pair reciprocal uses an inactive denominator of `+1.0`. A local empty
assembly barrier with a vector read/write operand materializes that safe
selection before exact division. This prevents the compiler from moving a
raw `1/rsq` ahead of the inactive-lane selection and raising a divide-by-zero
exception in a short neighbor tail. Active values and inactive `+1.0` values
are retained. The implementation uses no approximate reciprocal, global
floating-point flag change or relaxed numerical tolerance.

The production optimization level is checked by `test_pair_pack.cpp`, which
retains the numeric, bitwise, mask and floating-point exception assertions.
`test_head_run_eval.cpp` compares the original and run evaluators in the same
binary, including moving buffers, arbitrary batches and plan invalidation.

## Measured single-node setting

The following setting was the fastest tested combination on both original
L80/L160 cfg1 configurations, using one Genoa node and 96 MPI ranks:

```bash
export RBDMK_REUSE_CACHES=1
export RBDMK_PAIR_SIMD=1
export RBDMK_TREE_OVERLAP=0
export RBDMK_TREE_REDUCE_MERGE=0
export RBDMK_PAIR_PACK=1
export RBDMK_HEAD_RUN_EVAL=1
```

The first four bits are `1100`, followed by both new switches enabled.
Use this as the measured recommendation for these single-node configurations.
The compiled defaults remain as listed above. The algorithms retain eps=1e-3,
head=6, pF=200, pN=120, npl=200, root=L/4 and 10 Å Coulomb/LJ cutoffs.

The independent single-node audit passed 60 formal timing windows, eight
profiles, nine force comparisons, two moving-coordinate smoke tests and eight
accuracy cases. Ratios below are reference time divided by candidate time;
values above 1 mean faster execution. Intervals are paired 95% bootstrap CIs.

| Comparison | L80 | L160 |
|---|---:|---:|
| Whole step, current / both | 1.124526 [1.109766, 1.144895] | 1.127911 [1.098166, 1.157127] |
| Whole step, current / packing | 1.096734 | 1.091143 |
| Pair section, current / packing | 1.205707 | 1.202829 |
| Whole step, current / head runs | 0.9961 [0.9799, 1.0133] | 1.020329 [1.008558, 1.031747] |

Packing improves whole-step and Pair-section time in both configurations.
Head runs alone have an unresolved effect in L80 and a small measured benefit
in L160. Both enabled give the best tested whole-step time in each size.
These measurements use nearly frozen timesteps and one allocation; the moving
cases check correctness rather than long-time dynamics throughput.

The archive / both ratios are 1.113350 (L80) and 1.155852 (L160). They include
the archive / current differences of 0.990061 and 1.024772, respectively;
`current` contains the shared reciprocal protection and refactoring. Keep this
comparison separate from the same-binary `current / both` result. Do not
multiply gains from the staged and hotspot campaigns.

## Multi-node follow-up

The follow-up used the same candidate binary on two and four nodes, each with
96 MPI ranks. It passed 144 formal timing windows, 20 profiles, 29 force
comparisons, eight accuracy/variance cases and two moving-coordinate checks.
All compared force/energy/pressure summaries were identical, and the paired
same-seed variance blocks were byte-identical. Actual RBDMK force RMS error
remained about 1.53% (L80) and 1.20% (L160).

| Shape | Previous optimized archive / full candidate | Same candidate, matching Tree settings, controls off / on |
|---|---:|---:|
| L80, 2 nodes | 1.111756 [1.087438, 1.138664] | 1.121732 [1.093192, 1.146123] |
| L80, 4 nodes | 1.032057 [1.010118, 1.055430] | 1.070402 [1.061332, 1.079101] |
| L160, 2 nodes | 1.113178 [1.090816, 1.127697] | 1.126297 [1.107358, 1.140725] |
| L160, 4 nodes | 1.107912 [1.090524, 1.126530] | 1.119113 [1.104864, 1.138119] |

The matching-control comparison isolates enabling packing and head runs in
one binary with both Tree controls enabled. The archive already includes the
preceding cache/SIMD/Tree changes; build/refactoring differences explain why
these two comparisons must remain separate. Their cause was not isolated.
Additional overlap had an unresolved whole-step effect in all four shapes.
Merge benefits were conditional on the overlap plus packing/head combination.
The full combination was faster than packing/head without the Tree controls
at two nodes; that comparison was unresolved at four nodes.

For the measured multi-node full combination, enable all six switches. The
single-node setting above disables the two Tree controls. These recommendations
apply to the tested nearly frozen cfg1 workloads and are not a long-time MD or
equal-accuracy PPPM speedup claim. See the portable report for the paired
controls, confidence intervals and parser corrections.

## Integration and fresh rebuild

The measured source inventory and integration record are preserved in the
portable evidence bundle. The source copy performs no compilation or benchmark.
The experimental grid dependencies also require both FFTW precisions; see
[grid prerequisite and build notes](grid_prerequisite.md).

Use a newly named build directory strictly inside the project for the
integrated production binary. Keep the prior measured binaries, frozen source
inventories and campaign protocols intact. The `RbdmkNear` and fused Pair class
layouts changed: rebuild all dependent translation units, including the
`src/force.cpp` style factories that instantiate these classes. Replacing only
the near or Pair object in an old archive can leave inconsistent object layouts.

The [production build helper](build_production_icpx.sh) documents the full
configure/build recipe; its compiler policy comes from
[`RBDMKProduction.cmake`](../../cmake/Modules/RBDMKProduction.cmake).
Use the recorded Intel/OpenMPI/FFTW environment, production mode enabled,
MPI enabled, OpenMP disabled, KSPACE/MOLECULE/RIGID packages and both FFTW
precisions. Preserve the locked ISA, precise floating-point and SVML flags.
Choose a finite compiler worker count and run the code-generation verifier.
The full helper removes its selected build directory, so select a fresh
project directory and review its operations before use on the shared cluster.
Obtain the required resource approval before any build or numerical job.

The bounded experimental recipes and exact file paths are:

- [Staged plan](staged_acceleration/PLAN.md),
  [build driver](staged_acceleration/build.py), and
  [campaign driver](staged_acceleration/campaign.py).
- [Hotspot plan](single_node_hotspots/PLAN.md),
  [preparation](single_node_hotspots/prepare.py),
  [build driver](single_node_hotspots/build.py), and
  [campaign driver](single_node_hotspots/campaign.py).
- [Corrected staged audit](staged_acceleration_audit_corrected.py) and
  [corrected hotspot audit](single_node_hotspots_audit_corrected.py).
  The frozen [staged parser](staged_acceleration/audit.py) and
  [hotspot parser](single_node_hotspots/audit.py) remain as provenance.

All preparation, temporary files, builds and outputs stay under the literal
project path `/mnt/ceph/users/jliang/lammps-rbdmk`.
