> Portable repository copy. Numerical text and tables are unchanged. Bundled links replace cluster paths; original hashes and reversible link changes are recorded in [the package manifest](../manifest.json).

# Single-node Pair packing and head run evaluation

Original L80/L160 cfg1 SPC/E water; one Genoa node, 96 MPI ranks, one thread/rank. All arms use head=6, pF=200, pN=120, eps=1e-3, npl=200, root=L/4, 10 A LJ/Coulomb cutoffs, sampled Tree, preceding cache reuse and Pair SIMD enabled. Far overlap and reduction merge are disabled.

The archive is the preceding unchanged stage binary. Current is the new candidate binary with both new switches off. Pair packing changes metadata gathers; head run evaluation reuses Wx*Wy products across contiguous modes. Both enables both changes.

Campaign 7213129: 60 formal windows, six paired rounds per box/arm, 10 pilots, eight separate profiles, eight accuracy cases, nine force comparisons and two moving-coordinate smoke tests. Each formal window excludes a separate 200-step warmup and runs at least 14.699 seconds.

## Median whole-step time

| Box | Archive | Current | Pair packing | Head runs | Both |
|---|---:|---:|---:|---:|---:|
| L80 | 3.6809 | 3.7028 | 3.3952 | 3.7426 | 3.3201 |
| L160 | 30.1335 | 29.4325 | 26.8415 | 29.0758 | 26.0133 |

Times are ms/step, measured from the formal Loop time.

## Paired speed ratios

Ratios are geometric means of six paired time ratios with 95% bootstrap intervals. >1 means the denominator is faster. Archive/current measures reference timing drift from the new binary/refactor. An interval containing 1 does not resolve a difference within this allocation.

| Box | Archive/current drift | Current/packing | Current/head runs | Current/both | Archive/both |
|---|---:|---:|---:|---:|---:|
| L80 | 0.9901 [0.9768, 1.0015] | 1.0967 [1.0753, 1.1184] | 0.9961 [0.9799, 1.0133] | 1.1245 [1.1098, 1.1449] | 1.1133 [1.0992, 1.1305] |
| L160 | 1.0248 [1.0046, 1.0452] | 1.0911 [1.0570, 1.1264] | 1.0203 [1.0086, 1.0317] | 1.1279 [1.0982, 1.1571] | 1.1559 [1.1358, 1.1780] |

## Pair and Kspace time

Median average-rank section times, ms/step. Values inherit the LAMMPS timing-table rounding. Kspace includes its internal MPI work.

| Box | Arm | Pair | Kspace |
|---|---|---:|---:|
| L80 | archive | 1.8757 | 1.4443 |
| L80 | current | 1.8878 | 1.4681 |
| L80 | pair_pack | 1.5656 | 1.4759 |
| L80 | head_runs | 1.8840 | 1.5067 |
| L80 | both | 1.5683 | 1.3851 |
| L160 | archive | 14.9832 | 12.9667 |
| L160 | current | 15.1053 | 12.7171 |
| L160 | pair_pack | 12.5602 | 12.6981 |
| L160 | head_runs | 15.1015 | 12.4567 |
| L160 | both | 12.5571 | 12.0416 |

## Separate Tree profiles

Maximum rank averages, ms/step, from separate 500-step diagnostics. Phase maxima can belong to different ranks and must not be summed as wall time. Wait includes arrival skew. Overlap and merge are off here, so the far-timer attribution is consistent across these arms. These profiles do not contribute to formal speed ratios.

| Box | Arm | Inject | Evaluate | Reduce leaves | Lateral wait | Far |
|---|---|---:|---:|---:|---:|---:|
| L80 | current | 0.2961 | 0.3307 | 0.1003 | 0.2349 | 0.2373 |
| L80 | pair_pack | 0.4246 | 0.3124 | 0.2186 | 0.3679 | 0.1981 |
| L80 | head_runs | 0.4242 | 0.2692 | 0.2172 | 0.3694 | 0.1879 |
| L80 | both | 0.2635 | 0.2811 | 0.0767 | 0.2289 | 0.2114 |
| L160 | current | 5.3321 | 4.3327 | 2.0286 | 2.2435 | 1.1752 |
| L160 | pair_pack | 5.7630 | 4.3251 | 2.6009 | 2.7991 | 1.1846 |
| L160 | head_runs | 4.3535 | 4.0969 | 1.1531 | 1.1518 | 1.0873 |
| L160 | both | 4.7812 | 4.2606 | 1.3943 | 1.5727 | 1.0744 |

## Force error and variance

Four candidate arms per box are remeasured; archive is checked by same-coordinate force comparison and has no new variance run. Each accuracy case uses 256 ordinary MSE force draws and eight independent 32-draw variance blocks at fixed coordinates, 96 ranks, without SHAKE projection. Reference PPPM uses 1e-11/order 7, table disabled, 14 A Coulomb cutoff; convergence against 1e-10 is <=1e-6. Same-seed MSE/variance block changes must be <=1e-4 relative.

| Box | Arm | Relative force RMS | Variance/component | Variance/current, 95% CI |
|---|---|---:|---:|---:|
| L80 | current | 1.5277% | 0.05782677 | 1.0000 [1.0000, 1.0000] |
| L80 | pair_pack | 1.5277% | 0.05782677 | 1.0000 [1.0000, 1.0000] |
| L80 | head_runs | 1.5277% | 0.05782677 | 1.0000 [1.0000, 1.0000] |
| L80 | both | 1.5277% | 0.05782677 | 1.0000 [1.0000, 1.0000] |
| L160 | current | 1.2023% | 0.03623353 | 1.0000 [1.0000, 1.0000] |
| L160 | pair_pack | 1.2023% | 0.03623353 | 1.0000 [1.0000, 1.0000] |
| L160 | head_runs | 1.2023% | 0.03623353 | 1.0000 [1.0000, 1.0000] |
| L160 | both | 1.2023% | 0.03623353 | 1.0000 [1.0000, 1.0000] |

Variance units: (kcal/mol/A)^2. Force RMS is sqrt(MSE/reference electrostatic squared norm). Fixed-coordinate selected forces are checked to 1e-12 relative, along with whole-force norms, energy and projections. Newton-off pair pressure is checked separately. Moving cases validate finite 200-step SHAKE trajectories and do not compare final trajectories as identical-coordinate force gates.

Maximum selected-force relative difference across nine comparisons: 0.

## Evidence and limits

- Candidate SHA-256: `ba197b83df068438c5a8d976125f24a2b3ad2a7157254da9e728a1df726d7011`.
- Archive SHA-256: `68942088464b118816abfa8b74470c4e417f7e55cf00320e96ccc587851b8323`.
- Protocol, original configuration, frozen source, executable and raw-output hashes checked.
- All 96 ranks and disjoint CPU affinity checked from the placement probe.
- One cfg1 configuration per size and one allocation; intervals describe within-allocation variation.
- Near-frozen throughput does not establish long-time MD stability.
- No new PPPM arm; this follow-up isolates the two computation changes.

- Protocol (cluster-retained artifact: `test/rbdmk/single_node_hotspots/PLAN.md`)
- [Audit](../auditors/single-corrected.py)
- [Result JSON](../data/single.json)
- [60 formal windows](../data/single.csv)
- [Manifest](../provenance/single/manifest.json)
- [Audit completion](../provenance/single/audit-complete.json)

Scheduler completion: 00:35:10, exit 0:0.

## Audit implementation provenance

The independent auditor uses a copy with two log-parser corrections: match expanded numeric parameters and bound timer parsing before communication statistics. All required numerical, timing, hash and 14-phase checks remain. Frozen scripts and raw outputs are retained. [Correction record](../provenance/audit-parser-correction-previous.json); [report before editorial annotations](../provenance/single/report-as-generated.md).
