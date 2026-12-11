> Portable repository copy. Numerical text and tables are unchanged. Bundled links replace cluster paths; original hashes and reversible link changes are recorded in [the package manifest](../manifest.json).

# SPC/E staged RBDMK acceleration

## Scope and parameters

Campaign job **7212663**: 216 formal windows, 36 pilots, six paired repetitions per box/node shape.
Original cfg1 SPC/E water: L80 (51,345 atoms) and L160 (410,763 atoms); one, two and four Genoa nodes, 96 MPI ranks per node.

All RBDMK stages use head=6, pF=200, pN=120, eps=1e-3, npl=200, exchange tree, roots 20/40 A, and Coulomb/LJ cutoffs 10 A. The stages change implementation while keeping this sampling budget.

| Stage | Caches | Pair AVX-512 | Far overlap | World excursion/digest reduction merge |
|---|---:|---:|---:|---:|
| baseline | 0 | 0 | 0 | 0 |
| cache | 1 | 0 | 0 | 0 |
| pair | 1 | 1 | 0 | 0 |
| overlap | 1 | 1 | 1 | 0 |
| merged | 1 | 1 | 1 | 1 |

PPPM uses the previously force-validated ik/order-5 meshes 75^3/150^3, gewald=0.34 and table bits 12. Its measured relative electrostatic errors were 8.494e-5/8.482e-5; the RBDMK force error is larger, so this PPPM ratio compares throughput across different force accuracies.

The same optimized binary provides every RBDMK stage through runtime controls. The baseline disables the new changes; the raw correctness campaign additionally checks against the archived pre-change binary.

## Whole-step timings

Median ms/step. Each window excludes 200 warmup steps, has the same formal step count as its paired shape, and lasts at least 10 seconds. Timing uses zero initial velocities and a near-frozen 1e-6 fs timestep.

| Box | Nodes / ranks | Baseline | Cache | Pair | Overlap | Merged | PPPM |
|---|---:|---:|---:|---:|---:|---:|---:|
| L80 | 1 / 96 | 4.0624 | 3.9211 | 3.6514 | 3.6706 | 3.6660 | 4.1089 |
| L80 | 2 / 192 | 2.5219 | 2.4214 | 2.2285 | 2.2581 | 2.2260 | 2.4216 |
| L80 | 4 / 384 | 1.7534 | 1.7080 | 1.6286 | 1.5737 | 1.5751 | 1.9006 |
| L160 | 1 / 96 | 31.8567 | 31.3128 | 30.2675 | 30.1224 | 30.0177 | 29.5718 |
| L160 | 2 / 192 | 17.1650 | 16.9241 | 16.2351 | 15.8979 | 15.8251 | 16.2317 |
| L160 | 4 / 384 | 10.3285 | 10.3226 | 9.8097 | 9.5807 | 9.6603 | 10.3910 |

## Incremental and total effects

Ratios are geometric means of six paired time ratios, with 95% paired bootstrap intervals. For the first five columns, >1 means the later stage is faster. Final/PPPM is a time ratio: >1 means RBDMK takes longer. An interval containing 1 does not resolve a speed difference in this allocation.

| Box | Nodes | Cache gain | Pair gain | Overlap gain | Merge gain | Total gain | Final / PPPM |
|---|---:|---:|---:|---:|---:|---:|---:|
| L80 | 1 | 1.042 [1.019, 1.067] | 1.068 [1.056, 1.082] | 0.992 [0.977, 1.007] | 1.005 [0.995, 1.012] | 1.109 [1.082, 1.137] | 0.889 [0.876, 0.902] |
| L80 | 2 | 1.033 [1.011, 1.054] | 1.089 [1.078, 1.099] | 0.987 [0.973, 1.004] | 1.015 [0.999, 1.034] | 1.128 [1.110, 1.148] | 0.925 [0.907, 0.945] |
| L80 | 4 | 1.016 [1.000, 1.028] | 1.055 [1.036, 1.073] | 1.031 [1.007, 1.056] | 1.006 [0.967, 1.051] | 1.112 [1.087, 1.138] | 0.832 [0.813, 0.855] |
| L160 | 1 | 1.015 [0.990, 1.043] | 1.031 [0.983, 1.078] | 0.997 [0.954, 1.029] | 1.021 [0.986, 1.063] | 1.066 [1.052, 1.085] | 1.017 [1.005, 1.030] |
| L160 | 2 | 1.005 [0.986, 1.024] | 1.051 [1.032, 1.072] | 1.014 [1.002, 1.024] | 1.008 [0.994, 1.021] | 1.081 [1.074, 1.088] | 0.973 [0.954, 0.989] |
| L160 | 4 | 1.002 [0.976, 1.033] | 1.048 [1.024, 1.068] | 1.000 [0.953, 1.047] | 1.021 [0.985, 1.061] | 1.073 [1.053, 1.093] | 0.930 [0.912, 0.950] |

## Pair and Kspace sections

Median average-rank section times in ms/step. These values inherit the LAMMPS timing-table rounding. Kspace includes its internal MPI work.

| Box | Nodes | Stage | Pair | Kspace |
|---|---:|---|---:|---:|
| L80 | 1 | baseline | 2.0589 | 1.6596 |
| L80 | 1 | cache | 2.0604 | 1.4872 |
| L80 | 1 | pair | 1.8710 | 1.4178 |
| L80 | 1 | overlap | 1.8683 | 1.4474 |
| L80 | 1 | merged | 1.8642 | 1.4271 |
| L80 | 1 | pppm4 | 1.7765 | 1.9205 |
| L80 | 2 | baseline | 1.0174 | 1.1687 |
| L80 | 2 | cache | 1.0112 | 1.0919 |
| L80 | 2 | pair | 0.9032 | 1.0208 |
| L80 | 2 | overlap | 0.9039 | 1.0282 |
| L80 | 2 | merged | 0.9042 | 0.9769 |
| L80 | 2 | pppm4 | 0.8271 | 1.2140 |
| L80 | 4 | baseline | 0.5019 | 0.9061 |
| L80 | 4 | cache | 0.4930 | 0.8733 |
| L80 | 4 | pair | 0.4326 | 0.8485 |
| L80 | 4 | overlap | 0.4330 | 0.7988 |
| L80 | 4 | merged | 0.4329 | 0.7831 |
| L80 | 4 | pppm4 | 0.3737 | 1.1557 |
| L160 | 1 | baseline | 16.4543 | 13.8278 |
| L160 | 1 | cache | 16.4477 | 13.3174 |
| L160 | 1 | pair | 14.9563 | 13.3504 |
| L160 | 1 | overlap | 14.9544 | 13.5717 |
| L160 | 1 | merged | 14.9551 | 13.5311 |
| L160 | 1 | pppm4 | 14.4176 | 13.0773 |
| L160 | 2 | baseline | 8.2455 | 7.8101 |
| L160 | 2 | cache | 8.2410 | 7.6074 |
| L160 | 2 | pair | 7.4910 | 7.5685 |
| L160 | 2 | overlap | 7.4924 | 7.2954 |
| L160 | 2 | merged | 7.4923 | 7.2605 |
| L160 | 2 | pppm4 | 7.2207 | 7.7513 |
| L160 | 4 | baseline | 4.1052 | 5.3931 |
| L160 | 4 | cache | 4.1028 | 5.2901 |
| L160 | 4 | pair | 3.7271 | 5.2314 |
| L160 | 4 | overlap | 3.7264 | 5.0264 |
| L160 | 4 | merged | 3.7285 | 5.0395 |
| L160 | 4 | pppm4 | 3.6033 | 5.9086 |

## Tree phase diagnostics at four nodes

Separate 500-step diagnostic windows, excluded from the formal speed ratios. Values below are maximum rank averages in ms/step. Waiting includes rank arrival skew; it is not purely network transmission. Different phase maxima can belong to different ranks, and overlapping far/tree intervals must not be summed as wall time.

| Box | Stage | Inject | Evaluate | Reduce leaves | Upward | Downward | Lateral wait | Far |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L80 | baseline | 0.1029 | 0.1018 | 0.0618 | 0.0013 | 0.0005 | 0.2127 | 0.1407 |
| L80 | cache | 0.0905 | 0.0925 | 0.0616 | 0.0013 | 0.0004 | 0.2312 | 0.1434 |
| L80 | pair | 0.0921 | 0.1023 | 0.0594 | 0.0014 | 0.0006 | 0.2241 | 0.1497 |
| L80 | overlap | 0.0932 | 0.0932 | 0.0661 | 0.0013 | 0.0005 | 0.2296 | 0.0816 |
| L80 | merged | 0.0874 | 0.0916 | 0.0643 | 0.0014 | 0.0005 | 0.2361 | 0.0399 |
| L160 | baseline | 1.1124 | 1.2043 | 0.3562 | 0.3350 | 0.2388 | 1.4156 | 0.4389 |
| L160 | cache | 1.3305 | 1.2086 | 0.5455 | 0.5238 | 0.2057 | 1.5383 | 0.4543 |
| L160 | pair | 1.3767 | 1.2327 | 0.6008 | 0.6100 | 0.2599 | 1.7172 | 0.4629 |
| L160 | overlap | 1.0185 | 1.1709 | 0.3169 | 0.3684 | 0.1937 | 1.5654 | 0.5142 |
| L160 | merged | 0.9999 | 1.1683 | 0.3860 | 0.6308 | 0.5536 | 1.9210 | 0.2266 |

## Force error and variance

Accuracy uses 256 ordinary draws and eight independent 32-draw variance blocks at 96 ranks, fixed coordinates and no SHAKE projection. Reference: PPPM 1e-11/order 7, table disabled, Coulomb cutoff 14 A; convergence against 1e-10 is <=1e-6, and its electrostatic norm matches the archived reference. Same-seed stage MSE/variance changes are <=1e-4 relative.

| Box | Stage | Relative force RMS | Variance per Cartesian component | Variance / baseline, 95% CI |
|---|---|---:|---:|---:|
| L80 | baseline | 1.5277% | 0.05782677 | 1.000 [1.000, 1.000] |
| L80 | cache | 1.5277% | 0.05782677 | 1.000 [1.000, 1.000] |
| L80 | pair | 1.5277% | 0.05782677 | 1.000 [1.000, 1.000] |
| L80 | overlap | 1.5277% | 0.05782677 | 1.000 [1.000, 1.000] |
| L80 | merged | 1.5277% | 0.05782677 | 1.000 [1.000, 1.000] |
| L160 | baseline | 1.2023% | 0.03623353 | 1.000 [1.000, 1.000] |
| L160 | cache | 1.2023% | 0.03623353 | 1.000 [1.000, 1.000] |
| L160 | pair | 1.2023% | 0.03623353 | 1.000 [1.000, 1.000] |
| L160 | overlap | 1.2023% | 0.03623353 | 1.000 [1.000, 1.000] |
| L160 | merged | 1.2023% | 0.03623353 | 1.000 [1.000, 1.000] |

Variance units: (kcal/mol/A)^2. RMS is sqrt(mean squared force error / reference electrostatic squared norm). Runtime force/energy verification also passes the scalar cache control, SIMD double-precision roundoff control, and overlap/merge FP32 controls. The audit independently checks selected atom IDs, coordinates and forces plus whole-force norms and potential energy against their raw verification markers.

## Evidence and limits

- Binary SHA-256: `68942088464b118816abfa8b74470c4e417f7e55cf00320e96ccc587851b8323`.
- Minimum formal window: 13.038 seconds.
- Protocol, input, binary and original configuration hashes verified.
- Rank placement and CPU affinity verified independently for all three shapes.
- Numerical gates include moving coordinates, Newton-off and pressure cases.
- Thirty separate tree profiles checked against their raw phase tables.
- Six repetitions share one allocation; confidence intervals describe within-allocation variation and do not measure cross-day or configuration variation.
- This is frozen cfg1 throughput and does not establish long-time MD stability.

- Protocol (cluster-retained artifact: `test/rbdmk/staged_acceleration/PLAN.md`)
- [Independent audit](../auditors/staged-corrected.py)
- [Audited result JSON](../data/staged.json)
- [216 formal windows](../data/staged.csv)
- [Manifest](../provenance/staged/manifest.json)
- [Correctness gates](../provenance/staged/correctness.json)
- [Audit completion](../provenance/staged/audit-complete.json)

Scheduler completion: 02:03:13 elapsed, exit code 0:0. [Accounting](../provenance/staged/slurm-accounting.json).

## Timer interpretation

The merge control combines world excursion and batch-identity checks. Tree head/tail message channels retain their existing schedule. The far timer covers structure-factor preparation/posting, exposed wait and force application; it excludes time while the request is outstanding during independent Tree work. Merged digest preparation moves to the exchange path. Changes in that timer can reflect changed attribution. Use whole-step and Kspace timing for acceleration claims; do not add phase maxima.

The 49 frozen source files (1,964,245 bytes) were independently rehashed and bound to preparation, build and campaign manifests. [Source audit](../provenance/staged/source-independent.json).

## Audit implementation provenance

The independent auditor uses a copy with two log-parser corrections: match expanded numeric parameters and bound timer parsing before communication statistics. All required numerical, timing, hash and 14-phase checks remain. Frozen scripts and raw outputs are retained. [Correction record](../provenance/audit-parser-correction-previous.json); [report before editorial annotations](../provenance/staged/report-as-generated.md).
