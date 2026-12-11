# Verified RBDMK parallel acceleration

This portable evidence bundle supports review of cache reuse, explicit Pair SIMD, Tree communication overlap/reduction merging, Pair metadata packing and head XY-run reuse. It contains 420 audited formal timing windows from three completed campaigns. All measurements used original cfg1 SPC/E water, L80 (51,345 atoms) or L160 (410,763 atoms), Genoa nodes with 96 MPI ranks/node and one thread/rank.

## Scope and numerical budget

All RBDMK arms use sampled Tree, head=6 (1,095 deterministic modes), pF=200, pN=120, npl=200, eps=1e-3, root=L/4 (20/40 Å) and 10 Å LJ/Coulomb cutoffs. Implementation switches retain this force estimator. Timing uses zero initial velocities and a nearly frozen 1e-6 fs timestep, with a separate 200-step warmup and at least 10 seconds per formal window.

Ratios below are before/after whole-step times: >1 means faster execution. Intervals are 95% paired bootstrap intervals from six common rounds and 20,000 resamples (seed 20261010). They are descriptive, unadjusted for multiple comparisons and measure variation within each allocation. Time reduction is 100×(1−1/ratio). The campaigns use separate allocations; their gains are not multiplied.

## Packing and head reuse: the same candidate binary

Both arms enable cache reuse and Pair SIMD and disable both Tree controls. `current` disables Pair packing/head runs (110000); `both` enables them (110011). The bit order is cache, Pair SIMD, overlap, reduction merge, packing, head runs.

| Shape | Current/both, paired 95% interval | Whole-step time reduction |
|---|---:|---:|
| L80.n1 | 1.1245 [1.1098, 1.1449] | 11.07% |
| L80.n2 | 1.0996 [1.0869, 1.1142] | 9.06% |
| L80.n4 | 1.0924 [1.0646, 1.1216] | 8.46% |
| L160.n1 | 1.1279 [1.0982, 1.1571] | 11.34% |
| L160.n2 | 1.1190 [1.0960, 1.1401] | 10.63% |
| L160.n4 | 1.1313 [1.1093, 1.1578] | 11.61% |

With both Tree controls enabled, the same-binary comparison `current_merged` (111100) / `both_merged` (111111) is:

| Shape | Current merged/both merged, paired 95% interval |
|---|---:|
| L80.n2 | 1.1217 [1.0932, 1.1461] |
| L80.n4 | 1.0704 [1.0613, 1.0791] |
| L160.n2 | 1.1263 [1.1074, 1.1407] |
| L160.n4 | 1.1191 [1.1049, 1.1381] |

The packing/head combination resolves a benefit in every measured shape. Packing alone improves both single-node sizes; head runs alone remain unresolved for single-node L80. Individual packing/head effects were not separately measured at two/four nodes.

## Earlier cache, Pair SIMD and Tree stages

The preceding campaign uses one earlier binary for baseline (0000) and final merged (1111) arms. This baseline is distinct from the later candidate `current` arm and from the already optimized archive.

| Shape | Earlier baseline/merged, paired 95% interval |
|---|---:|
| L80.n1 | 1.1092 [1.0817, 1.1375] |
| L80.n2 | 1.1279 [1.1096, 1.1478] |
| L80.n4 | 1.1120 [1.0868, 1.1383] |
| L160.n1 | 1.0664 [1.0518, 1.0854] |
| L160.n2 | 1.0808 [1.0743, 1.0882] |
| L160.n4 | 1.0727 [1.0533, 1.0927] |

Earlier whole-step cache benefits resolve at L80 one/two nodes; explicit Pair SIMD resolves at five of six shapes. Earlier overlap benefits resolve at L80 four nodes and L160 two nodes. Earlier merge increments remain unresolved at all six shapes. In the later multinode experiment, overlap increments remain unresolved at every shape; merge resolves at L80 two nodes and L160 two/four nodes conditional on packing, head runs and overlap. The combined Tree interaction intervals include 1 in all four later shapes.

## Archive comparisons and candidate drift

Archive is the preceding optimized executable, not the original unoptimized implementation. Matched-control archive/current measures candidate binary drift; archive/optimized measures the complete tested update within the later allocation. Tree bits are 00 for one-node rows and 11 for two/four-node rows.

| Shape | Matched-control archive/current | Archive/optimized |
|---|---:|---:|
| L80.n1 | 0.9901 [0.9768, 1.0015] | 1.1133 [1.0992, 1.1305] |
| L80.n2 | 0.9911 [0.9560, 1.0294] | 1.1118 [1.0874, 1.1387] |
| L80.n4 | 0.9642 [0.9508, 0.9816] | 1.0321 [1.0101, 1.0554] |
| L160.n1 | 1.0248 [1.0046, 1.0452] | 1.1559 [1.1358, 1.1780] |
| L160.n2 | 0.9884 [0.9798, 0.9996] | 1.1132 [1.0908, 1.1277] |
| L160.n4 | 0.9900 [0.9785, 1.0039] | 1.1079 [1.0905, 1.1265] |

Candidate drift is material for L80 four nodes, so the same-binary computation benefit and archive comparison are reported separately.

## Force agreement and variance

| Campaign | Force comparisons | Maximum selected relative force difference |
|---|---:|---:|
| staged | 31 | 7.25098e-16 |
| single | 9 | 0 |
| multi | 29 | 0 |

The latest 29 comparisons give exact equality of the parsed selected forces, energy, squared norm and force projections, including Newton-off pair pressure. They use 1,006 or 1,021 selected atoms per snapshot plus global statistics. At every latest box/node shape, current/full-optimization MSE and variance block files are byte-identical for the same seed. Each accuracy case uses 256 ordinary MSE draws and eight independent 32-draw variance blocks, fixed coordinates and no SHAKE force projection.

Actual electrostatic force RMS is approximately **1.52768% (L80)** and **1.20228% (L160)**. Variance/component is approximately 0.05782677 and 0.03623353 (kcal/mol/Å)². The PPPM 1e-11/order-7 reference uses table-disabled 14 Å Coulomb forces; convergence against 1e-10 is 1.65–1.73×10⁻⁷ in the latest campaign. These optimizations preserve the existing force-error budget; eps=1e-3 does not establish 1e-3 or 1e-4 actual force accuracy.

The earlier PPPM timing arm used a validated actual relative error of order 1e-4. RBDMK/PPPM throughput therefore compares different force accuracy. No new PPPM timing was run in the two hotspot campaigns, and this bundle makes no equal-accuracy PPPM speedup claim.

Moving-coordinate gates check finite 200-step SHAKE trajectories and rebuilt neighbors. They do not establish long-time MD stability. These results cover one cfg1 configuration per size and the tested Genoa/AVX-512 implementation.

## Production integration prerequisites

A fresh production rebuild is required because class layouts changed; rebuild all dependent objects, including the `src/force.cpp` style factories. The measured `rbdmk.cpp`/`rbdmk.h` also depend on the experimental exact-near grid implementation: the matching `rbdmk_grid.cpp`, `rbdmk_grid.h`, `rbdmk_grid_mpi.cpp` and `rbdmk_grid_mpi.h` plus FFTW3 and FFTW3F CMake wiring must accompany the source. The benchmarked backend here is sampled Tree; **no grid speedup is claimed**. Preserve the recorded Intel production ISA, precise floating-point and SVML flags. Generic CPUs have a scalar fallback; the measured SIMD path requires supported AVX-512 hardware.

## Included evidence and verification

| Campaign | Portable report | Exact audited JSON | Formal CSV | Audit marker |
|---|---|---|---|---|
| staged | [Report](reports/staged.md) | [JSON](data/staged.json) | [CSV](data/staged.csv) | [Audit](provenance/staged/audit-complete.json) |
| single | [Report](reports/single.md) | [JSON](data/single.json) | [CSV](data/single.csv) | [Audit](provenance/single/audit-complete.json) |
| multi | [Report](reports/multi.md) | [JSON](data/multi.json) | [CSV](data/multi.csv) | [Audit](provenance/multi/audit-complete.json) |

- [Package manifest and original/copied hashes](manifest.json).
- [Machine-readable maintainer summary](summary.json).
- [Earlier parser corrections](provenance/audit-parser-correction-previous.json).
- [Latest parser correction](provenance/multi/audit-parser-correction.json).
- [Source integration proof](provenance/single/integration.json).
- [Earlier independent source proof](provenance/staged/source-independent.json).
- [Offline package verifier](package.py).

The scoped `.gitattributes` disables Git text conversion for this entire bundle, preserving archived bytes across checkout newline settings. It recognizes the archived CSV CRLF endings during whitespace checks.

Run from any checkout with Python 3, without MPI or an allocation:

```bash
python3 -B test/rbdmk/reports/parallel_acceleration_2026-10-11/package.py --verify
```

This checks every packaged hash and Markdown target, restores portable report link transformations to verify their original hashes, checks included audit/build bindings, and recalculates medians and paired geometric means from all 420 formal CSV rows. It does not rerun experiments or reread cluster artifacts. Full audit sources are bundled for inspection; their cluster-specific paths are retained and they are not executed by the verifier.

Manifests retain original project paths and hashes as provenance. Binaries, configuration data, raw run logs/snapshots, build objects and frozen source trees are excluded and remain on the cluster. Packaged JSONs/CSVs are exact copies; only report links and the portable-copy notice are changed. Parser corrections changed log matching, preserving numerical tolerances, counts and provenance gates. Original frozen campaign files remain unchanged.

Separate diagnostic Tree phase maxima can occur on different ranks and cannot be added. Overlap changes the far timer attribution; merged digest preparation moves to the exchange path. Formal whole-step timing supports speed claims.
