> Portable repository copy. Numerical text and tables are unchanged. Bundled links replace cluster paths; original hashes and reversible link changes are recorded in [the package manifest](../manifest.json).

# Multi-node RBDMK computation and communication follow-up

Original cfg1 SPC/E water: L80 (51,345 atoms) and L160 (410,763 atoms), two/four Genoa nodes, 96 MPI ranks/node and one thread/rank. All arms use head=6 (1,095 deterministic modes), pF=200, pN=120, npl=200, eps=1e-3, root=L/4 (20/40 A), 10 A LJ/Coulomb cutoffs and sampled Tree.

Campaign **7213694**: 144 formal windows, 24 pilots, 20 separate profiles, eight 256-draw accuracy cases, 26 fixed force cases, 29 force comparisons and two moving-coordinate smoke tests. Six paired Williams rounds per shape use a separate 200-step warmup; each formal window lasts at least 10 seconds.

## Runtime controls

| Arm | Cache | Pair SIMD | Far overlap | World reduction merge | Pair packing | Head XY runs |
|---|---:|---:|---:|---:|---:|---:|
| archive | 1 | 1 | 1 | 1 | 0 | 0 |
| current | 1 | 1 | 0 | 0 | 0 | 0 |
| both | 1 | 1 | 0 | 0 | 1 | 1 |
| both_overlap | 1 | 1 | 1 | 0 | 1 | 1 |
| both_merged | 1 | 1 | 1 | 1 | 1 | 1 |
| current_merged | 1 | 1 | 1 | 1 | 0 | 0 |

Archive is the preceding optimized binary with its four earlier controls enabled (1111). It already includes cache reuse, Pair SIMD and communication changes. Current uses the candidate binary with the two new computation controls and communication controls off. Both combines Pair metadata packing and head XY-run evaluation. All five candidate arms use one unchanged executable.

Head runs reuse Wx*Wy products across contiguous modes, preserve mode order and do not cache particle phases across timesteps. Far overlap runs an asynchronous far structure-factor reduction concurrently with Tree work, then waits and applies the result before use. Merge combines world excursion/digest reductions; it does not merge the head and tail Tree channels.

## Whole-step time

Median formal Loop time, ms/step.

| Shape | Archive | Current | Both | Both + overlap | Both + overlap + merge | Current + overlap + merge |
|---|---:|---:|---:|---:|---:|---:|
| L80.n2 | 2.1269 | 2.1889 | 1.9947 | 1.9736 | 1.9200 | 2.1668 |
| L80.n4 | 1.4406 | 1.5468 | 1.4106 | 1.4224 | 1.4118 | 1.5035 |
| L160.n2 | 14.9857 | 15.2445 | 13.9281 | 13.6332 | 13.4161 | 15.1677 |
| L160.n4 | 8.8188 | 9.0397 | 8.0699 | 8.1576 | 7.9651 | 8.9206 |

## Paired speed ratios

Geometric mean of six paired round time ratios; brackets are 95% intervals from 20,000 paired bootstrap resamples (seed 20261010). Intervals are descriptive and unadjusted for multiple comparisons. A ratio >1 means the denominator is faster. An interval containing 1 does not resolve a difference within this allocation. Archive/current_merged measures candidate binary/refactor timing drift with matching controls; archive/both_merged compares the two tested optimized implementations.

| Shape | Current/both | Current merged/both merged | Both/overlap | Overlap/merged | Archive/current merged | Archive/both merged |
|---|---:|---:|---:|---:|---:|---:|
| L80.n2 | 1.0996 [1.0869, 1.1142] | 1.1217 [1.0932, 1.1461] | 1.0115 [0.9940, 1.0311] | 1.0185 [1.0067, 1.0294] | 0.9911 [0.9560, 1.0294] | 1.1118 [1.0874, 1.1387] |
| L80.n4 | 1.0924 [1.0646, 1.1216] | 1.0704 [1.0613, 1.0791] | 0.9971 [0.9699, 1.0228] | 1.0026 [0.9762, 1.0290] | 0.9642 [0.9508, 0.9816] | 1.0321 [1.0101, 1.0554] |
| L160.n2 | 1.1190 [1.0960, 1.1401] | 1.1263 [1.1074, 1.1407] | 1.0093 [0.9946, 1.0227] | 1.0116 [1.0012, 1.0229] | 0.9884 [0.9798, 0.9996] | 1.1132 [1.0908, 1.1277] |
| L160.n4 | 1.1313 [1.1093, 1.1578] | 1.1191 [1.1049, 1.1381] | 0.9746 [0.9337, 1.0132] | 1.0420 [1.0023, 1.0939] | 0.9900 [0.9785, 1.0039] | 1.1079 [1.0905, 1.1265] |

## Interaction with communication

Interaction = (both/both_merged)/(current/current_merged), computed by resampling the same six round indices for all four arms. Values >1 mean the communication controls give a larger multiplicative gain with both computation changes enabled. These are within-campaign effects; gains from earlier allocations are not multiplied.

| Shape | Communication gain, current | Communication gain, both | Interaction |
|---|---:|---:|---:|
| L80.n2 | 1.0099 [0.9915, 1.0287] | 1.0302 [1.0062, 1.0478] | 1.0201 [0.9841, 1.0500] |
| L80.n4 | 1.0203 [0.9932, 1.0425] | 0.9997 [0.9775, 1.0252] | 0.9798 [0.9470, 1.0126] |
| L160.n2 | 1.0144 [0.9944, 1.0356] | 1.0210 [1.0018, 1.0407] | 1.0066 [0.9920, 1.0251] |
| L160.n4 | 1.0266 [0.9994, 1.0649] | 1.0155 [0.9972, 1.0346] | 0.9892 [0.9708, 1.0018] |

## Section timing

Median average-rank sections, ms/step. Kspace includes internal MPI work. Section values inherit LAMMPS rounding; the JSON also records paired section ratios with intervals, and leaves ratios undefined when a rounded section is zero.

| Shape | Arm | Pair | Kspace | Comm |
|---|---|---:|---:|---:|
| L80.n2 | archive | 0.9042 | 0.9090 | 0.1548 |
| L80.n2 | current | 0.9271 | 0.9749 | 0.1463 |
| L80.n2 | both | 0.7730 | 0.9353 | 0.1422 |
| L80.n2 | both_overlap | 0.7729 | 0.9028 | 0.1478 |
| L80.n2 | both_merged | 0.7728 | 0.8592 | 0.1469 |
| L80.n2 | current_merged | 0.9266 | 0.9264 | 0.1524 |
| L80.n4 | archive | 0.4323 | 0.7042 | 0.1466 |
| L80.n4 | current | 0.4581 | 0.7837 | 0.1414 |
| L80.n4 | both | 0.3835 | 0.7403 | 0.1379 |
| L80.n4 | both_overlap | 0.3842 | 0.7390 | 0.1460 |
| L80.n4 | both_merged | 0.3841 | 0.7082 | 0.1471 |
| L80.n4 | current_merged | 0.4579 | 0.7349 | 0.1463 |
| L160.n2 | archive | 7.4845 | 6.5333 | 0.4416 |
| L160.n2 | current | 7.5522 | 6.7329 | 0.4670 |
| L160.n2 | both | 6.2813 | 6.6222 | 0.4537 |
| L160.n2 | both_overlap | 6.2797 | 6.3369 | 0.4464 |
| L160.n2 | both_merged | 6.2805 | 6.1304 | 0.4480 |
| L160.n2 | current_merged | 7.5507 | 6.6436 | 0.4542 |
| L160.n4 | archive | 3.7245 | 4.2932 | 0.3773 |
| L160.n4 | current | 3.7559 | 4.5054 | 0.3648 |
| L160.n4 | both | 3.1224 | 4.2062 | 0.3603 |
| L160.n4 | both_overlap | 3.1211 | 4.2397 | 0.3609 |
| L160.n4 | both_merged | 3.1229 | 4.0809 | 0.3568 |
| L160.n4 | current_merged | 3.7585 | 4.3337 | 0.3590 |

## Separate Tree diagnostics

Maximum rank averages in ms/step from separate 500-step runs. Maxima can occur on different ranks, so phase maxima are not additive. Overlap changes attribution of the far timer: it excludes the outstanding Iallreduce interval. Merged digest preparation is charged to the exchange path. Neither attribution change alone is a whole-step speedup. Wait includes arrival skew. Profiles and last-step byte/message diagnostics are excluded from formal timing ratios.

| Shape | Arm | Inject | Evaluate | Reduce leaves | Lateral wait | Far | Tree total |
|---|---|---:|---:|---:|---:|---:|---:|
| L80.n2 | current | 0.1487 | 0.1670 | 0.0633 | 0.1775 | 0.1563 | 0.6380 |
| L80.n2 | both | 0.1429 | 0.1503 | 0.0608 | 0.1842 | 0.1633 | 0.6208 |
| L80.n2 | both_overlap | 0.1832 | 0.1505 | 0.0937 | 0.2047 | 0.1030 | 0.6642 |
| L80.n2 | both_merged | 0.1376 | 0.1484 | 0.0624 | 0.1980 | 0.0662 | 0.6281 |
| L80.n2 | current_merged | 0.1878 | 0.1653 | 0.1432 | 0.2753 | 0.0905 | 0.8501 |
| L80.n4 | current | 0.0717 | 0.0924 | 0.0500 | 0.2050 | 0.2015 | 0.5235 |
| L80.n4 | both | 0.0727 | 0.0914 | 0.0491 | 0.1949 | 0.1133 | 0.5002 |
| L80.n4 | both_overlap | 0.1272 | 0.0820 | 0.0929 | 0.2407 | 0.0770 | 0.5478 |
| L80.n4 | both_merged | 0.0750 | 0.0799 | 0.0521 | 0.2054 | 0.0417 | 0.5061 |
| L80.n4 | current_merged | 0.0793 | 0.0925 | 0.0543 | 0.2129 | 0.0395 | 0.5270 |
| L160.n2 | current | 1.9070 | 2.2371 | 0.3619 | 0.9987 | 0.7083 | 5.4666 |
| L160.n2 | both | 2.0704 | 1.9776 | 0.5631 | 1.0992 | 0.6526 | 5.3712 |
| L160.n2 | both_overlap | 1.8590 | 1.8809 | 0.3959 | 1.0514 | 0.6255 | 5.2017 |
| L160.n2 | both_merged | 1.8516 | 1.9064 | 0.3821 | 1.0794 | 0.4883 | 5.2047 |
| L160.n2 | current_merged | 1.9654 | 2.1881 | 0.5369 | 1.3325 | 0.4867 | 5.7044 |
| L160.n4 | current | 0.9615 | 1.1445 | 0.1906 | 1.1309 | 0.5277 | 3.5748 |
| L160.n4 | both | 0.9884 | 0.9743 | 0.2359 | 1.2349 | 0.5127 | 3.5310 |
| L160.n4 | both_overlap | 0.9839 | 0.9930 | 0.2275 | 1.3484 | 0.5454 | 3.7550 |
| L160.n4 | both_merged | 0.9766 | 1.0391 | 0.2286 | 1.1977 | 0.2482 | 3.5145 |
| L160.n4 | current_merged | 0.9757 | 1.1273 | 0.2290 | 1.3751 | 0.2470 | 3.9958 |

## Force error and variance

Current and both_merged are remeasured on every node/box shape at fixed coordinates, without SHAKE. Each uses 256 ordinary MSE force draws and eight independent 32-draw variance blocks. PPPM 1e-11/order 7, table disabled and 14 A Coulomb cutoff provides the reference; convergence against 1e-10 must be <=1e-6. The stored electrostatic reference norm is also checked. Same-seed MSE/variance block changes must be <=1e-4 relative (absolute floor 1e-14).

| Shape | Arm | Relative force RMS | Variance/component | Variance/current, 95% CI |
|---|---|---:|---:|---:|
| L80.n2 | current | 1.5277% | 0.05782677 | 1.0000 [1.0000, 1.0000] |
| L80.n2 | both_merged | 1.5277% | 0.05782677 | 1.0000 [1.0000, 1.0000] |
| L80.n4 | current | 1.5277% | 0.05782678 | 1.0000 [1.0000, 1.0000] |
| L80.n4 | both_merged | 1.5277% | 0.05782678 | 1.0000 [1.0000, 1.0000] |
| L160.n2 | current | 1.2023% | 0.03623353 | 1.0000 [1.0000, 1.0000] |
| L160.n2 | both_merged | 1.2023% | 0.03623353 | 1.0000 [1.0000, 1.0000] |
| L160.n4 | current | 1.2023% | 0.03623353 | 1.0000 [1.0000, 1.0000] |
| L160.n4 | both_merged | 1.2023% | 0.03623353 | 1.0000 [1.0000, 1.0000] |

Variance units are (kcal/mol/A)^2. Force RMS is sqrt(MSE/reference electrostatic squared norm). Fixed force gates compare <=1024 selected atoms and global squared norm, energy and three projections. Matching Tree-control comparisons, including archive/current_merged and current_merged/both_merged, require 1e-12 relative selected-force agreement. Comparisons that change communication allow 1e-6 for legal float reduction-order changes. Newton-off pair pressure is checked separately.

Maximum selected-force relative difference across all 29 comparisons: 0.

The two moving cases check finite 200-step SHAKE trajectories with rebuilt neighbor lists. Final trajectories are not an identical-coordinate force comparison.

## Evidence and limits

- Candidate SHA-256: `ba197b83df068438c5a8d976125f24a2b3ad2a7157254da9e728a1df726d7011`.
- Archive SHA-256: `68942088464b118816abfa8b74470c4e417f7e55cf00320e96ccc587851b8323`.
- Approved protocol, imported pure audit helper, prior build/audit proofs, frozen 51-file source, original configuration, binaries and bounded raw outputs are hash checked.
- Placement probes check 192/384 unique ranks and 96 disjoint CPU affinities per node.
- One cfg1 configuration per size and one four-node allocation; intervals describe variation within this allocation.
- Near-frozen throughput and short moving smoke tests do not establish long-time MD stability.
- No new PPPM timing arm. Prior RBDMK/PPPM throughput comparisons used unequal force accuracy; this report makes no new PPPM speed claim.
- Archive is already optimized. Archive/both_merged is not speedup over the original unoptimized implementation, and results from separate campaigns are not multiplied.

- Protocol (cluster-retained artifact: `test/rbdmk/multi_node_hotspots/PLAN.md`)
- [Independent audit](../auditors/multi-corrected.py)
- [Result JSON](../data/multi.json)
- [144 formal windows](../data/multi.csv)
- [Manifest](../provenance/multi/manifest.json)
- [Audit completion](../provenance/multi/audit-complete.json)

Scheduler completion: 01:21:28, exit 0:0.


## Audit implementation record

The frozen auditor expected the moving neighbor command in a different word order. The exact frozen input and both raw logs use `neigh_modify delay 0 every 1 check no`. A separate corrected auditor changes only this expected command order. Numerical tolerances, counts, provenance checks and raw experiment files are unchanged. The correction passed independent source review and the complete audit.

- [Correction record](../provenance/multi/audit-parser-correction.json)
- [Original generated report](../provenance/multi/report-as-generated.md)
- [Scheduler completion](../provenance/multi/slurm-accounting.json)
- Independent raw-log recalculation reproduced all six primary paired ratios and confidence intervals; independent raw numerical review confirmed all 29 comparisons and eight scalar accuracy cases.
