# Single-node hotspot follow-up

The existing four-node campaign (job 7212663) continues with its frozen source,
binary and protocol. This follow-up uses an explicit 49-file, approximately
2 MB copy plus two new gate files (51 frozen files in total) under
`build-single-node-hotspots/source`; live production sources
and the running campaign protocol remain separate.

## Two candidate changes

1. Pair metadata packing: masked AVX-512 charge/type/parameter gathers and
   small-table permutations, retaining arbitrary coordinate row pointers and
   ordered Newton writes. `RBDMK_PAIR_PACK=0/1`, initially opt-in.
2. Deterministic head evaluation: reuse the Wx*Wy product for natural-order
   contiguous runs of equal (mx,my). Retain the original mode accumulation
   order, exact intrinsic operations and per-force particle phase generation.
   `RBDMK_HEAD_RUN_EVAL=0/1`, initially opt-in.

The first build exposed division-by-zero exception flags in absent Pair tail
lanes: an inactive-denominator blend was moved after an unmasked reciprocal.
An explicit mask alone was still moved after division in the second build.
The candidate now uses a register-only compiler barrier on the sanitized
denominator before exact division. The active values and inactive +1 values
are retained, and all gate assertions remain enabled. Unit-only O2/O3 checks
each pass all 2,160 cases with no numeric, bitwise, mask or exception failures.
The packing gate is built at production `-O3`; its diagnostic evidence and the
failed snapshot are preserved under the candidate output directory. This shared
fix is also present in the new `current` arm, so archive/current timing controls
cover the change as well as refactoring.

Tree schedule source review found that current empty leaf envelopes maintain
membership and match preposted receives. Occupancy-based deletion requires a
communication protocol change. This follow-up targets computation.

## Fixed configuration and arms

Use original L80/L160 cfg1 SPC/E water, 96 MPI ranks on one Genoa node,
one thread/rank, eps=1e-3, head=6, pF=200, pN=120, npl=200, root=L/4,
LJ/Coulomb cutoffs 10 Å, exchange tree.

All arms enable the preceding cache and Pair SIMD changes; overlap and
reduction merge are off. Compare archive, current, pair_pack, head_runs and
both. The archive is the unchanged preceding stage binary; current is the
candidate binary with both new controls off. Measuring both checks whether
code refactoring changes the reference timing. Also compare selected
original-configuration forces between these two binaries.

## Verification and timing

- Reuse the recorded Intel precise-FP AVX-512/SVML build recipe, bounded to
  four concurrent compilers. Keep every previous binary and result.
- Run standalone pack/run reference tests and existing cache/Pair/Tree gates.
- Compare original-configuration selected forces, whole-force norms,
  projections, energy, Newton-off pressure and moving-coordinate smoke tests.
- Recheck force MSE and variance with eight 32-draw blocks per arm.
- After correctness passes: two boxes, five arms, six paired rounds with
  rotated order, **60 formal windows**; separate 200-step warmup, identical shape-specific
  step counts, target >=15 seconds and require >=10 seconds per formal window.
- Run eight separate 500-step profiles; keep instrumentation off in formal
  timing. Independently audit raw windows and report paired gains with 95% CI.

All files, temporary data and MPI buffers stay under the literal project path.
Before a new build or Slurm submission, request the additional single-node
resources under the user's original HPC rule. This plan alone approves no
new compute job. Expected post-allocation work: approximately 30–45 minutes
including build/gates; finite two-hour safety limit.
