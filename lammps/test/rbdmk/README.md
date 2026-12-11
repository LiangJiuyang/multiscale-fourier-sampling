# RBDMK tests in this repository

## Experimental parallel exact-near grid

`kspace_style rbdmk eps r_c npl pF 0 near exact` evaluates the complete near
mode set using per-box FFTs. The far field still uses `pF` random samples.
`near sampled` is the default; omit `head` when selecting `near exact`.
The current grid supports fixed orthorhombic periodic boxes and requires both
single- and double-precision FFTW. This fork's KSPACE configuration therefore
requires `-DFFT=FFTW3`; the grid does not support KISS, MKL, or NVPL builds.

`test_grid_mpi.cpp` checks particle routing, sparse colleague spectra, ordered
force return, additive outputs, periodic seams, emptied boxes, and empty ranks.
It compares the MPI result with the serial grid and a complete mode sum, at
`eps=1e-3` and `1e-4`, in both grid precisions. The complete mode-sum evaluator
uses the existing production near kernel; the FP64 grid-to-grid check separately
uses a `1e-12` relative tolerance.

On an allocated Genoa node with 96 CPUs and the production compiler, MPI,
and both FFTW precisions loaded, run:

```bash
bash test/rbdmk/run_grid_mpi_tests.sh
```

This finite script compiles with the locked icpx gate flags and runs at
1/2/4/96 ranks. A 2- or 4-node allocation also runs the 192/384-rank gates.
All binaries, logs, and MPI temporary files stay in a project build directory.

The SPC/E campaigns also check production forces against converged PPPM
references, unchanged sampled forces, and MPI decompositions; they benchmark
separate warmed timing windows. `build-grid-mpi/` uses locally generated and
equilibrated water. `build-grid-mpi-external/` uses the two explicitly authorized
original water `cfg1` files. The box-owner grid is experimental: correctness
and reduced variance do not by themselves establish a speedup or strong scaling.

The grid files accompany this change because they are prerequisites of the
measured source snapshot. They remain an experimental alternative; the
acceleration measurements below use the default sampled Tree channel.
See [grid prerequisite and build notes](grid_prerequisite.md).

This repository holds the **solver code only**. Everything here compiles or
links against the LAMMPS source tree:

* `test_*.cpp`, `check.h`, `tree_test_util.h` — the correctness tests
* `bench_*.cpp` — kernel microbenchmarks
* `upward/` — the upward/downward pass harness
* `build_production_icpx.sh`, `icpx_flags.sh` and friends — build helpers.
  `icpx_flags.sh` parses `cmake/Modules/RBDMKProduction.cmake`, so those two
  must stay together.

## Halo communication regression tests

`test_halo_plan.cpp` checks distinct peer coverage and slab selection for axes
of 1–65 ranks, including more than 15 hops, periodic wraparound, and `INT_MAX`
reach. It needs only a C++ compiler. From the repository root:

```bash
RBDMK_TEST_BUILD="$PWD/test/rbdmk/build-halo"
mkdir -p "$RBDMK_TEST_BUILD"
export TMPDIR="$RBDMK_TEST_BUILD"
g++ -std=c++17 -O2 -Isrc/KSPACE test/rbdmk/test_halo_plan.cpp \
    -o "$RBDMK_TEST_BUILD/test_halo_plan"
"$RBDMK_TEST_BUILD/test_halo_plan"
```

`test_halo_reuse.cpp` exercises the actual MPI exchange with reversed rank
numbering, all three axes, changing mode counts, shrinking payloads, empty
ranks, and empty batches. It checks coefficients against a direct serial sum
and requires exactly one count handshake per distinct peer. Build it in both
wire precisions, then run on an allocated node at 1, 2, 3, and 4 ranks:

```bash
for wire in fp32 fp64; do
  wire_flags=()
  if [ "$wire" = fp64 ]; then wire_flags=(-DRBDMK_WIRE_FP64); fi
  mpicxx -std=c++17 -O2 "${wire_flags[@]}" -Isrc/KSPACE \
      test/rbdmk/test_halo_reuse.cpp src/KSPACE/rbdmk_comm.cpp \
      src/KSPACE/rbdmk_tree.cpp -o "$RBDMK_TEST_BUILD/test_halo_reuse.$wire"
  for ranks in 1 2 3 4; do
    timeout 30s mpirun -n "$ranks" "$RBDMK_TEST_BUILD/test_halo_reuse.$wire"
  done
done
```

The existing `test_halo.cpp` additionally checks nonuniform domains, drifting
atoms, slab routing, and a smaller batch after each full batch. Its serial
coefficient oracle is needed alongside the small regression tests.
`run_mpi_tests.sh` defaults to `test/rbdmk/build-mpi` for binaries, build logs,
and MPI temporary files; set `RTOUT` to choose another project build directory.

These tests establish routing and numerical correctness. Wall-clock speedups
require a separate benchmark on the target MPI allocation.

The completed Genoa measurements and the reverted packing experiment are in
[`halo_performance_2026-09-28.md`](halo_performance_2026-09-28.md), with raw CSV
tables beside it. `in.halo_performance` is the self-contained frozen-charge
LAMMPS input used for the complete-loop comparison. It explicitly selects
the halo backend and does not require external data files.

## Global energy reduction regression

`test_energy_demand.cpp` is an integration test against an MPI-enabled LAMMPS
library. Its PMPI wrapper counts scalar double-precision sum reductions only
inside `KSpace::compute()`. Force-only and per-atom-energy-only calls must omit
the global energy reduction. Global energy, either global virial flag, and
`RBDMK_KDUMP` must retain it. The test enables the diagnostic on the last rank
only, checks its global energy, compares forces across tally flags, verifies
per-atom energy sums and virials, and repeats the run initialization.

Use the same compiler/MPI modules as the library build. For example, from the
project root, on an allocated compute node:

```bash
RBDMK_LAMMPS_BUILD="$PWD/test/rbdmk/build-lammps-perf/candidate"
RBDMK_ENERGY_BUILD="$PWD/test/rbdmk/build-energy-demand"
mkdir -p "$RBDMK_ENERGY_BUILD/tmp"
export TMPDIR="$RBDMK_ENERGY_BUILD/tmp" OMP_NUM_THREADS=1
export OMPI_MCA_orte_tmpdir_base="$TMPDIR"
export OMPI_MCA_btl_vader_backing_directory="$TMPDIR"
export PMIX_MCA_tmpdir_base="$TMPDIR"
mpicxx -std=c++17 -O2 -DLAMMPS_SMALLBIG -DOMPI_SKIP_MPICXX \
    -DMPICH_SKIP_MPICXX -Isrc test/rbdmk/test_energy_demand.cpp \
    "$RBDMK_LAMMPS_BUILD/liblammps.a" -lm -ldl \
    -o "$RBDMK_ENERGY_BUILD/test_energy_demand"
timeout 45s mpirun -n 4 "$RBDMK_ENERGY_BUILD/test_energy_demand" \
    halo dense - gated
timeout 45s mpirun -n 4 "$RBDMK_ENERGY_BUILD/test_energy_demand" \
    tree empty "$RBDMK_ENERGY_BUILD/diagnostic" gated
```

The arguments are `halo|tree`, `dense|empty`, `dump-prefix|-`, and
`gated|baseline`. The empty fixture explicitly checks that at least one rank
has no owned atoms when run with multiple ranks. Run both backends at 1, 4,
and 32 ranks, with and without the diagnostic; skip the empty fixture at one
rank. `baseline` expects the previous unconditional reduction and is useful
for A/B validation. The old implementation must fail `gated` without a dump
on multiple ranks. This integration test is separate from the standalone
engine test runners because it requires the complete LAMMPS library.

The completed correctness, NPT and timing results are in
[`energy_demand_2026-09-28.md`](energy_demand_2026-09-28.md).

## Per-step sampling and phase cache regression

`test_step_cache.cpp` checks exact inverse-CDF draws and FP32 periodic phase
factors against the original formulas. It covers warm caches, repeated modes,
reinitialization, isotropic rescaling, changed geometry, arbitrary batches,
mirrored modes and the 16 MiB phase-table fallback. It is included in the
default standalone suite. On an authorized compute allocation, with the
production compiler modules loaded, run from the repository root:

```bash
CXX=icpx bash test/rbdmk/run_tests.sh test_step_cache.cpp
```

`run_tests.sh` defaults to `test/rbdmk/build-serial` for binaries, build logs
and temporary files. The icpx flags come from `RBDMKProduction.cmake` through
`icpx_flags.sh`. Defining `RBDMK_DISABLE_STEP_CACHES` selects the original
per-call sampling and phase calculations as a numerical control.

The [cache performance report](cache_performance_2026-10-01.md) records the
validated production builds, exact force comparisons, six paired runs per
configuration and strong scaling at 1/2/4 nodes. The
[timing CSV](cache_performance_2026-10-01.csv) preserves all 96 measured runs
from the single-node and multi-node campaigns. The cache comparison baseline
already includes the halo and energy-demand changes above.

## PPPM comparison

The [2026-09-28 benchmark report](pppm_comparison_2026-09-28.md) compares
RBDMK halo/tree with PPPM at two real-space cutoffs, using the same production
binary and a reproducible displaced-charge configuration. It includes complete
loop timings at 4/32 ranks and measured total-force errors. The current RBDMK
batch settings have much larger force errors, so the measured timing ratios
must not be presented as equal-accuracy speedups.

`prepare_pppm_benchmark.py` generates inputs without running simulations;
`run_pppm_benchmark.sh` runs the bounded allocated-node campaign after compute
authorization; `analyze_pppm_benchmark.py` validates and summarizes its explicit
log and snapshot files. See the [resource plan](pppm_benchmark_plan.md).

## What moved, 2026-09-22

The benchmark campaigns, LAMMPS input decks, analysis scripts, manuscript
figures, reports, plans and design specs are now in a separate repository:

```
/mnt/home/xgao1/project/rbdmk/rbdmk_benchmark
```

| was | is now |
|---|---|
| `test/rbdmk/bench/` | `rbdmk_benchmark/bench/` |
| `test/rbdmk/slurm/` | `rbdmk_benchmark/slurm/` |
| `test/rbdmk/lammps/` | `rbdmk_benchmark/analysis/` |
| `paper/figures/` | `rbdmk_benchmark/figures/` |
| `docs/superpowers/{reports,plans,specs}/` | `rbdmk_benchmark/{reports,plans,specs}/` |

Comments in `src/KSPACE/rbdmk_*` and in the scripts here still cite the old
paths — those citations were left alone rather than rewritten, because many sit
inside historical rationale that would be misrepresented by a silent
find-and-replace. Map them with the table above.

The sbatch campaigns still need this repository: they set
`REPO=/mnt/home/xgao1/project/rbdmk/lammps-rbdmk` to find `build-icpx-mdacc/lmp`
and to stamp this repo's git hash into every results file.

## Large result data

Not in git, and not in the benchmark repository either — GitHub rejects files
over 100 MB and this history carried single files up to 563 MB. It is on ceph:

```
/mnt/ceph/users/xgao1/rbdmk/archive/      README.md, MANIFEST.tsv, MD5SUMS
```

Ceph is not backed up.

## Parallel acceleration and hotspot gates

The [portable maintainer report](reports/parallel_acceleration_2026-10-11/README.md)
contains audited results for three separate campaigns: 216 staged windows,
60 single-node hotspot windows and 144 multi-node follow-up windows.
[Runtime controls and measured settings](hotspot_controls.md) explain all six
switches, the unchanged estimator parameters and required rebuilds.

`test_near_reuse.cpp` and `test_pair_simd.cpp` check the first-stage caches and
SIMD arithmetic. `test_pair_pack.cpp` covers arbitrary coordinate rows, small
and gathered type tables, special-neighbor masks, exact arithmetic, short tails
and floating-point exceptions. The runner builds the packing gate at
production `-O3` with assertions active. `test_head_run_eval.cpp` checks ordered
phase products, moving buffers, arbitrary batches and plan invalidation.
The packing and head-run gates are in the default serial suite. Generic builds
report an explicit packing-gate skip when AVX-512 is unavailable; Intel
production gates require actual execution.

On an authorized AVX-512 compute allocation with the recorded compiler modules:

```bash
RTOUT="$PWD/test/rbdmk/build-hotspot-gates" CXX=icpx \
  bash test/rbdmk/run_tests.sh test_near_reuse.cpp test_pair_simd.cpp \
  test_pair_pack.cpp test_head_run_eval.cpp
```

Both new switches remain opt-in: set `RBDMK_PAIR_PACK=1` and
`RBDMK_HEAD_RUN_EVAL=1` to select the measured combination. Existing production
binaries require a fresh build with all dependent objects, including the core
style factories, because class layouts changed. Binaries, water configurations
and raw logs stay in the cluster project; they are excluded from this PR.

## Serial MPI API compatibility

[Serial-stub notes and verification](mpi_stub_compatibility.md) cover the new
`MPI_Iallreduce` stub and its finite 55-check test. The measured MPI source is
unchanged. A complete MPI-disabled LAMMPS build remains unverified.
