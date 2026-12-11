# RBDMK global energy reduction: validation and timing

## Change

`RBDMK::compute()` now assembles and reduces the global energy only when
LAMMPS requests global energy or global virial, or a rank needs the energy
for `RBDMK_KDUMP`. Force-only and per-atom-energy-only steps skip both local
energy summation loops and one scalar `MPI_Allreduce` (when using MPI).
The per-atom energy calculation and force assembly are unchanged.

The diagnostic's environment variable remains cached for the process
lifetime, with its first read moved from `compute()` to full `setup()`.
Its local path remains rank-local. A logical OR, packed into the existing
tree-statistics setup collective, agrees whether **any** rank needs the
global energy. This avoids a split collective decision if only one rank
enables the dump, and adds no setup collective. The agreement survives the
isotropic `setup_rescale()` path.

The baseline for this experiment is the working implementation **after**
the previous halo optimization. Thus these results isolate the additional
energy-demand change; they are not cumulative comparisons against HEAD.

## Build and allocation

- Date: 2026-09-28.
- Node: `worker7159`, Slurm Genoa feature, existing interactive allocation
  `7130019`. Each step used at most 32 cores, with exact allocation and core
  binding. All steps completed; the user's interactive allocation was left
  running.
- Two short new-allocation attempts did not obtain resources. No Ice Lake
  measurements were performed.
- Compiler/MPI: icpx 2025.0.4 and OpenMPI 4.1.8, through the project's
  production CMake build; one OpenMP thread, KISS FFT, MPI enabled.
- Production object-code verification and `ctest -R rbdmk_codegen`: PASS.
- Full build, test executables, logs, temporary files and scripts stayed in
  project-local build directories.

Both A/B libraries share every object except `rbdmk.cpp.o`. The saved
baseline source was compiled with the candidate's header and exact recorded
compiler command. The replacement archive retains identical member order.
Source hashes and build commands are recorded under
`build-energy-demand/source_sha256.json` and `baseline_compile.json`.

## Correctness

`test_energy_demand.cpp` was run against both libraries for 20 configurations:

- `halo` and `tree` backends;
- 1, 4 and 32 MPI ranks;
- dense and deliberately empty-rank fixtures (dense only at one rank);
- diagnostic disabled or enabled only on the last rank;
- two consecutive run initializations in every configuration.

All 40 executions passed. The test checks force-only, global energy,
per-atom energy, both supported global virial flags, combined tallies and a
return to force-only evaluation. A PMPI wrapper directly checks that the
scalar energy reduction is omitted or retained as appropriate. Per-atom
energy sums agree with global energy. Forces within each execution are
unchanged across tally flags. Baseline/candidate global energies and force
bit-pattern fingerprints agree exactly for all configurations.

The baseline deliberately run with the new reduction-count expectation
failed exactly 24 assertions: three unnecessary reductions per epoch, two
epochs, four ranks. This verifies that the regression detects the change.

An initial exact comparison of the virial to stored energy divided by three
also failed on the baseline due to rounding. That algebraic check now uses
four double-precision epsilons. The largest observed relative residual was
`1.765e-16`, identical before and after; the A/B comparisons were not relaxed.

Short moving-particle NPT runs additionally exercised isotropic box
rescaling: both backends, four ranks, 5 warmup plus 10 continuation steps.
All 17 printed thermo records per run agree exactly between the two
implementations, including energy, pressure, volume and temperature. The
volume changed from 32768 to approximately 32766.9635, confirming the
rescaling path executed. See
[`energy_demand_npt_2026-09-28.csv`](energy_demand_npt_2026-09-28.csv).

## Complete LAMMPS timing

Input: [`in.halo_performance`](in.halo_performance), with only the exchange
backend changed for the tree runs. It has 8192 frozen charges, 365 head
modes, a 40-mode tail and a 40-mode far batch. Each invocation has 10 warmup
and 200 measured steps; thermo energy is requested every 50 steps.
This is a synthetic timing fixture, not a moving production trajectory.

Each backend/rank configuration has five paired runs, alternating A/B and
B/A order. There are 40 timed invocations. All printed thermo energies
agree exactly within each pair. Times below are medians in ms/step;
speedups are medians of **paired** before/after ratios, with their observed
minimum and maximum. A ratio above one means faster.

| Backend | Ranks | Loop before → after | Loop speedup [range] | Kspace before → after | Kspace speedup [range] |
|---|---:|---:|---:|---:|---:|
| halo | 4 | 4.356470 → 4.381355 | 0.9926 [0.9828, 1.0133] | 3.420600 → 3.442500 | 0.9899 [0.9801, 1.0185] |
| halo | 32 | 1.009995 → 1.003080 | 1.0113 [0.9869, 1.0284] | 0.820450 → 0.813850 | 1.0126 [0.9854, 1.0384] |
| tree | 4 | 2.499680 → 2.455245 | 1.0181 [0.9839, 1.0598] | 1.563900 → 1.517750 | 1.0304 [0.9845, 1.0997] |
| tree | 32 | 0.739020 → 0.729005 | 1.0147 [0.9993, 1.0219] | 0.552400 → 0.541600 | 1.0187 [1.0016, 1.0288] |

The unchanged Pair section's paired ratios were 1.0010, 0.9956, 1.0003 and
0.9898, respectively. This control also moved, illustrating timing noise.
Raw measurements are in
[`energy_demand_performance_2026-09-28.csv`](energy_demand_performance_2026-09-28.csv).

The established improvement is one fewer global synchronization on steps
that do not need global energy. On this node the 32-rank loop ratios show
about 1–1.5% improvement in their medians; their ranges do not establish a
universal speedup. Four-rank halo was slightly slower in its median.
Multi-node scaling and long moving trajectories were not measured. A run
requesting pressure or energy every step, or enabling the diagnostic, keeps
this reduction and should not expect this optimization's synchronization
savings.

## Local artifacts

- Updated full executable: `build-lammps-perf/candidate/lmp`.
- Matched baseline: `build-energy-demand/lmp.before`.
- Regression harness: [`test_energy_demand.cpp`](test_energy_demand.cpp).
- Reproduction guidance: [README](README.md#global-energy-reduction-regression).
- Exact local scripts: `build-energy-demand/run.sh`, `prepare.py`,
  `analyze.py`; raw `test.*.log`, `perf.*.log` and `npt.*.log` files are in
  the same build directory.
