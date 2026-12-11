#!/usr/bin/env bash
# Scaling sweeps for the upward-pass demo (plan section 11).
#
# Intended for a node with enough cores to run the rank counts natively --
# developed on worker7395 (96 cores, 2x AMD EPYC 9474F). Oversubscribed runs
# are fine for the correctness gates and for the structural counters, which are
# static, but NOT for the timing sweeps.
#
#   ./run_scaling.sh gates      # correctness at 60, 64, 96, 125 ranks
#   ./run_scaling.sh fanin      # measured vs analytic fan-in, 8..96 ranks
#   ./run_scaling.sh strong     # fixed total work, 1..96 ranks
#   ./run_scaling.sh weak       # fixed particles/rank and leaves/rank
#   ./run_scaling.sh modes      # mode-width sweep at fixed ranks
#   ./run_scaling.sh align      # alignment sensitivity, 60 vs 64 ranks
#   ./run_scaling.sh all
set -e
cd "$(dirname "$0")"

if command -v module >/dev/null 2>&1; then
  module load gcc/13.3.0 openmpi/4.1.8 >/dev/null 2>&1 || true
fi

MPICXX="${MPICXX:-mpicxx}"
# -I: upward_geom.h delegates to the shared LAMMPS_NS::RbdmkTreeGeom in
# src/KSPACE (specs/2026-08-07-tree-nearfield-mpi Task 0).
FLAGS="-std=c++17 -O2 -Wall -Wextra -I../../../src/KSPACE"
OUT="${OUT:-/tmp/upward.$USER}"
CSVDIR="${CSVDIR:-$PWD/../../../docs/superpowers/reports/data}"
mkdir -p "$OUT" "$CSVDIR"
SRC="upward_geom.cpp ../../../src/KSPACE/rbdmk_treegeom.cpp upward_field.cpp upward_comm.cpp upward_driver.cpp"

# --oversubscribe only where it is harmless; timing runs must not use it.
MPI="mpirun"
MPI_OS="mpirun --oversubscribe"

build() {
  echo "--- building in $OUT ---"
  $MPICXX $FLAGS bench_upward.cpp $SRC -o "$OUT/bench_upward"
  $MPICXX $FLAGS test_upward_mpi.cpp $SRC -o "$OUT/test_upward_mpi"
  nproc
}

# Correctness at the rank counts the 16-core box had to skip.
do_gates() {
  for np in 60 64 96 125; do
    echo
    echo "########## gates np=$np"
    $MPI_OS -n "$np" "$OUT/test_upward_mpi"
  done
}

# Measured fan-in against the analytic model at real rank counts. The bench
# prints a MISMATCH line if they disagree; silence is the pass.
do_fanin() {
  for np in 8 16 27 32 48 64 96; do
    echo
    echo "########## fan-in np=$np"
    $MPI -n "$np" "$OUT/bench_upward" --base 1,1,1 --levels 5 --modes 64 \
        --particles 4000 --mintime 0.5 \
        --csv "$CSVDIR/upward_fanin.csv"
  done
}

# Strong scaling: fixed tree and fixed TOTAL particles, so particles/rank falls
# as ranks rise.
do_strong() {
  local total=1920000
  for np in 1 2 4 8 12 16 24 32 48 64 96; do
    local per=$(( total / np ))
    echo
    echo "########## strong np=$np  particles/rank=$per (total $total)"
    $MPI -n "$np" "$OUT/bench_upward" --base 1,1,1 --levels 5 --modes 128 \
        --particles "$per" --mintime 2.0 \
        --csv "$CSVDIR/upward_strong.csv"
  done
}

# Weak scaling: particles/rank AND leaves/rank both held fixed, so the leaf
# grid grows 8x every time the rank count grows 8x (one extra level).
do_weak() {
  echo "########## weak np=1  levels=3 (leaf 8^3, 512 leaves/rank)"
  $MPI -n 1 "$OUT/bench_upward" --base 1,1,1 --levels 3 --modes 128 \
      --particles 20000 --mintime 2.0 --csv "$CSVDIR/upward_weak.csv"
  echo "########## weak np=8  levels=4 (leaf 16^3, 512 leaves/rank)"
  $MPI -n 8 "$OUT/bench_upward" --base 1,1,1 --levels 4 --modes 128 \
      --particles 20000 --mintime 2.0 --csv "$CSVDIR/upward_weak.csv"
  echo "########## weak np=64 levels=5 (leaf 32^3, 512 leaves/rank)"
  $MPI -n 64 "$OUT/bench_upward" --base 1,1,1 --levels 5 --modes 128 \
      --particles 20000 --mintime 2.0 --csv "$CSVDIR/upward_weak.csv"
}

# Mode-width scaling at fixed decomposition.
do_modes() {
  echo "########## mode width, np=64"
  $MPI -n 64 "$OUT/bench_upward" --base 1,1,1 --levels 5 \
      --modes 32,128,512,2048 --particles 20000 --mintime 2.0 --maxmem 8192 \
      --csv "$CSVDIR/upward_modes.csv"
}

# Alignment sensitivity: 5x4x3 cuts leaves on x, 4x4x4 divides 12 exactly and
# cuts nothing.
do_align() {
  echo "########## non-aligned 5x4x3 (60 ranks)"
  $MPI -n 60 "$OUT/bench_upward" --procs 5,4,3 --base 3,3,3 --levels 2 \
      --modes 128 --particles 20000 --mintime 2.0 \
      --csv "$CSVDIR/upward_align.csv"
  echo "########## aligned 4x4x4 (64 ranks)"
  $MPI -n 64 "$OUT/bench_upward" --procs 4,4,4 --base 3,3,3 --levels 2 \
      --modes 128 --particles 20000 --mintime 2.0 \
      --csv "$CSVDIR/upward_align.csv"
}

build
case "${1:-all}" in
  gates)  do_gates ;;
  fanin)  do_fanin ;;
  strong) do_strong ;;
  weak)   do_weak ;;
  modes)  do_modes ;;
  align)  do_align ;;
  all)    do_gates; do_fanin; do_strong; do_weak; do_modes; do_align ;;
  *) echo "unknown target $1"; exit 2 ;;
esac
