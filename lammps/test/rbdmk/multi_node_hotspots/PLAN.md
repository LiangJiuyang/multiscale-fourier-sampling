# Multi-node validation of Pair packing and head run reuse

## Question

Do the new Pair packing and deterministic head run kernels improve the L80 and
L160 water cases on 2 and 4 nodes, and how do they interact with Tree overlap and
the merged world excursion/digest reduction?

The candidate is the exact Intel binary already audited in the single-node
campaign. This campaign requires a new allocation approval and does not rebuild.

## Fixed systems and numerical parameters

- Original cfg1 water: L80, 51,345 atoms; L160, 410,763 atoms.
- Exclusive Genoa/Rocky 9 nodes, 96 MPI ranks/node, one thread/rank.
- RBDMK eps=1e-3, head=6 (1,095 modes), pF=200, pN=120, npl=200.
- Root scale L/4: 20 Å for L80, 40 Å for L160.
- LJ and real-space Coulomb cutoffs: 10 Å; Tree exchange; near vector mode 2.
- Timing uses the previously audited near-frozen protocol: zero initial velocity,
  timestep 1e-6 fs, SHAKE, 200 excluded warmup steps. It measures this force
  workload; the moving-coordinate runs below are separate correctness checks.

## Six arms

Bits are cache reuse / Pair SIMD / Tree overlap / reduction merge / Pair packing /
head run evaluation. Every bit is explicitly set and checked in the logs.
The launcher removes inherited `RBDMK_*` environment variables before setting the
six controls, near vector mode and intended profiling flag. Diagnostic CSV paths
and alternate transport modes therefore cannot change this campaign.

| Arm | Binary | Bits |
| --- | --- | --- |
| archive | Previous staged binary | 111100 |
| current | Candidate | 110000 |
| both | Candidate | 110011 |
| both_overlap | Candidate | 111011 |
| both_merged | Candidate | 111111 |
| current_merged | Candidate | 111100 |

Candidate SHA256: `ba197b83df068438c5a8d976125f24a2b3ad2a7157254da9e728a1df726d7011`.
Archive SHA256: `68942088464b118816abfa8b74470c4e417f7e55cf00320e96ccc587851b8323`.
The archive already includes the previous cache/SIMD/Tree optimizations. A gain
over this archive is an additional gain, not the gain over the initial scalar code.

## Numerical gates before timing

1. Verify rank count and disjoint CPU affinity for 192 and 384 ranks.
2. Run all six arms at fixed coordinates in all four shapes (24 cases), checking
   at most 1,024 ID-selected forces, whole-system force norm, energy and force
   projections. Compare current with each other arm. Use relative force tolerance
   1e-12 for current/both and the existing 1e-6 communication rounding allowance
   when Tree controls or the archived build differ. Retain the existing scalar
   checks: norm and energy error ≤ max(2×tolerance, 1e-13), projection error
   ≤ max(100×tolerance, 1e-11), pressure error ≤ max(2×tolerance, 1e-12).
   Also compare archive/current_merged and current_merged/both_merged at 1e-12 in
   every shape, where Tree settings match. These add eight comparisons without
   additional runs, for 29 comparisons including the Newton-off pressure check.
3. Compare current/both_merged with Newton off and pressure enabled at L80/n4;
   run both arms for 200 moving-coordinate steps at L80/n4. Moving trajectories
   are finite-execution checks, not identical-coordinate force comparisons.
4. At each shape compare current/both_merged using 256 frozen-coordinate force
   draws and eight independent 32-draw variance/MSE blocks (8 cases). Use the same
   seed sequence and decomposition. Require paired blocks to agree within rtol
   1e-4, atol 1e-14. The PPPM reference is 1e-11, ik/order 7, table off, real cutoff
   14 Å, checked for convergence against 1e-10 within 1e-6.

These gates validate the unchanged estimator and the communication path. They do
not assert RBDMK reaches relative force error 1e-4. Its previously measured error
at these parameters is about 1.2–1.5%.

## Finite timing protocol

- Four shapes: L80/L160 × 2/4 nodes; six arms; six paired rounds.
- 24 pilots, each 200 measured steps after the 200-step warmup.
- One common formal step count per shape, rounded up to a multiple of 200, at
  least 400 steps, targeting 15 seconds for its fastest pilot.
- 144 formal windows. Each must last at least 10 seconds.
- Williams ordering starts with arm indices [0,1,5,2,4,3]; each subsequent round
  adds one modulo six. Each arm occupies each position once, and all 30 directed
  adjacent pairs occur once across the six rounds.
- 20 separate 500-step instrumented profiles for the five candidate arms, after
  formal timing. Instrumentation is disabled in pilots and formal windows.
- No additional PPPM timing arm; the question is the incremental RBDMK gain.

## Report and interpretation

Report absolute total/Pair/Kspace times and paired geometric speed ratios with
20,000-resample 95% bootstrap intervals. Primary contrasts:

- current/both: new kernels with Tree controls off.
- current_merged/both_merged: new kernels with Tree controls on.
- both/both_overlap: overlap increment with new kernels on.
- both_overlap/both_merged: reduction merge increment with overlap on.
- archive/current_merged: matched-control drift between builds.
- archive/both_merged: direct gain over the preceding fully optimized binary.

The per-round combined communication interaction is
`t(current_merged)*t(both)/(t(both_merged)*t(current))`.
This matrix resolves interaction with the combined Tree controls; it does not
resolve separate packing/head effects or each separate Tree interaction.
Intervals are descriptive and unadjusted for multiple comparisons.

Profile phase maxima may belong to different ranks and must not be added as wall
time. Wait includes arrival skew. The far timer excludes outstanding overlapped
reduction time; merged digest work is attributed to the exchange path. Use whole
loop time for the performance conclusion.

## Resource and file boundaries

All named inputs, outputs and temporary files stay in the literal project root
`/mnt/ceph/users/jliang/lammps-rbdmk`. No scans, watchers or automatic retries.
The job reserves four exclusive nodes, runs the two-node steps on the first two,
uses a 3-hour safety walltime and a finite 600-second limit per LAMMPS invocation.
Estimated runtime after allocation is 70–110 minutes; this is not a runtime guarantee.

Preparation freezes only the small named protocol/dependency/provenance records;
it records the prior binary hashes without rereading executables or water data.
After explicit resource approval, the campaign rechecks both executables, the
51-file frozen candidate source, original configurations and all frozen records.
It stops on a failed gate. An independent auditor reads the bounded raw logs and
scalar/dump outputs before any speed claim is accepted.
