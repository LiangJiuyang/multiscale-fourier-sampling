# RBDMK sampling and periodic phase caches: 2026-10-01

Far and no-head near samplers retain their insertion-order probability CDFs across steps. Near-field periodic phase factors are computed once for each canonical mode and level, then gathered in the sampled batch order. The cache uses the original double-precision phase reduction and float conversion. Geometry changes, reinitialization and isotropic rescaling invalidate phase tables. Modified or mirrored wavevectors and cases exceeding 16 MiB of phase tables per rank use the original formula.

The reference binary already includes the previously validated halo routing and energy-demand changes. These timing ratios isolate the added caches; they are not cumulative speedups against the repository parent commit.

## Configuration and correctness

Production compiler: icpx 2025.0.4; Open MPI 4.1.8; FFTW 3.3.10 in double precision; MPI enabled, OpenMP disabled. Flags and SVML call boundaries passed the mandatory RBDMKProduction code-generation checks. The original, cached and RBDMK_DISABLE_STEP_CACHES standalone builds passed test_step_cache.cpp.

Both boxes contain a 2 M NaCl primitive model with dielectric 78.4 and WCA cores: 9,868 ions at 160 Å, 78,934 ions at 320 Å. Parameters are eps=1e-3, pF=27, pN=89, no head, tree exchange, n_per_leaf=4, root r_c=40/80 Å and real-space cutoff 10 Å.

Original and cached forces were bitwise identical over nine frozen force frames for each initial/evolved configuration at both box sizes: 36 frame comparisons in the single-node campaign and 108 in the scaling campaign. Across rank counts, the maximum observed relative L2 difference in total force was 7.52e-8. This is a decomposition comparison, not an error against a high-accuracy electrostatic reference.

## Single-node cache comparison

Job 7151969 on worker7266; 96 MPI ranks. Six alternating-order pairs per box, 1,000 warmup and 20,000 production steps per invocation.

| Box (Å) | Original ms/step | Cached ms/step | Paired speedup | Bootstrap 95% CI |
|---|---:|---:|---:|---|
| 160 | 0.372126 | 0.310075 | 1.1972× | 1.1704–1.2192 |
| 320 | 1.235665 | 1.158498 | 1.0624× | 1.0494–1.0742 |

## Strong scaling

Job 7152691 on worker7091, worker7155, worker7163 and worker7164; 96 ranks per node. Original and cached arms use identical fixed node subsets at each node count. Six rounds rotate node-count order and alternate binary order. Each run uses the same warmup and production lengths as above. The one-node baseline is repeated within this allocation.

| Box (Å) | Nodes | Original ms/step | Cached ms/step | Cache speedup (95% CI) | Cached scaling vs 1 node | Efficiency |
|---|---:|---:|---:|---|---:|---:|
| 160 | 1 | 0.375459 | 0.302785 | 1.2173× (1.1668–1.2611) | 1.0000× | 100.0% |
| 160 | 2 | 0.535593 | 0.522482 | 1.0147× (0.9181–1.1173) | 0.5763× | 28.8% |
| 160 | 4 | 0.664375 | 0.635307 | 1.0431× (0.9664–1.1291) | 0.4858× | 12.1% |
| 320 | 1 | 1.256508 | 1.166460 | 1.0755× (1.0587–1.0916) | 1.0000× | 100.0% |
| 320 | 2 | 1.082747 | 1.018582 | 1.0891× (1.0285–1.1685) | 1.1513× | 57.6% |
| 320 | 4 | 1.131495 | 1.055432 | 1.0703× (1.0390–1.1017) | 1.1120× | 27.8% |

Times are medians; ratios are geometric means of six round-paired ratios. Confidence intervals are paired bootstrap intervals (10,000 samples, seed 20261001). Efficiency is scaling speedup divided by node count. All 72 scaling runs passed raw-log audits; the shortest production segment was about 5.98 seconds.

The 160 Å case is fastest on one node; its multi-node cache intervals include unity. The 320 Å case is fastest on two nodes and retains a measurable cache benefit at every tested node count. Four nodes do not improve the best elapsed time for either fixed-size system in this allocation.

Pair work decreases as more ranks are used, while Kspace time rises for 160 Å and stops improving beyond two nodes for 320 Å. RBDMK tree communication is included in Kspace, so the Comm column is not all MPI time. These measurements support inspecting Kspace synchronization and tree phases; they do not isolate the dominant individual collective or tree stage.

## Scope and archived records

The [timing CSV](cache_performance_2026-10-01.csv) contains all 24 single-node and 72 scaling invocations, including warmup and Pair/Kspace/Comm times. Production timings exclude first-use cache construction. The tests preserve batch sizes, random draws and force formulas; no claim about long-trajectory statistical equivalence or performance on other allocations follows from these finite checks.

The two executed binary SHA-256 values are:

- original: `7295a65da9bd7188283f960fea5674c39d214dc101a20578253c6ef78624ea96`
- cached: `290916fba7584c389c61201a9bde5896008acaffe4f21b775197657aa157d18b`

Builds, frozen force arrays, source manifests, raw logs and Slurm state remain project-local ignored artifacts under cache_optimization/ and cache_multinode/. The portable regression test and compact timing records are versioned.
