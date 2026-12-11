#!/usr/bin/env bash
# Build and run the upward-pass demo gates.
#
#   ./run_upward.sh              # M0, M1, then the MPI gate at 3,4,7,9,27 ranks
#   ./run_upward.sh 12           # MPI gate at 12 ranks only
#   ./run_upward.sh bench        # M7 benchmark sweep
#
# The rank counts are not arbitrary. A leaf count is always even, so an axis
# with P in {1,2} never cuts a leaf: np=4 auto-factors to 1x2x2 and exercises
# no split-leaf path at all. 3 and 4 reach 2-way splits, 7 reaches a parent
# whose owner owns none of its children, 9 reaches 4-way and 27 reaches 8-way.
set -e
cd "$(dirname "$0")"

if command -v module >/dev/null 2>&1; then
  module load gcc/13.3.0 openmpi/4.1.8 >/dev/null 2>&1 || true
fi

CXX="${CXX:-g++}"
MPICXX="${MPICXX:-mpicxx}"
# -I: upward_geom.h now delegates to the shared LAMMPS_NS::RbdmkTreeGeom in
# src/KSPACE (specs/2026-08-07-tree-nearfield-mpi Task 0).
FLAGS="-std=c++17 -O2 -Wall -Wextra -I../../../src/KSPACE"
OUT="${OUT:-/tmp/upward.$USER}"
mkdir -p "$OUT"

TREEGEOM="../../../src/KSPACE/rbdmk_treegeom.cpp"
SRC="upward_geom.cpp $TREEGEOM upward_field.cpp upward_comm.cpp upward_driver.cpp"
DSRC="$SRC downward_core.cpp downward_serial.cpp downward_lateral.cpp \
      downward_pass.cpp downward_driver.cpp"

build_serial() {
  $CXX $FLAGS "$1" upward_geom.cpp $TREEGEOM upward_field.cpp -o "$OUT/$2"
}
# The downward serial gates need the operator tables but still no MPI.
build_dserial() {
  $CXX $FLAGS "$1" upward_geom.cpp $TREEGEOM upward_field.cpp downward_core.cpp \
      downward_serial.cpp -o "$OUT/$2"
}
build_mpi() {
  $MPICXX $FLAGS "$1" $SRC -o "$OUT/$2"
}
build_dmpi() {
  $MPICXX $FLAGS "$1" $DSRC -o "$OUT/$2"
}

case "${1:-all}" in
  bench)
    echo "=== building bench ==="
    build_mpi bench_upward.cpp bench_upward
    shift
    NP="${1:-8}"; shift || true
    mpirun --oversubscribe -n "$NP" "$OUT/bench_upward" "$@"
    ;;
  *)
    echo "=== M0 geometry ==="
    build_serial test_upward_geom.cpp test_upward_geom
    "$OUT/test_upward_geom"

    echo
    echo "=== M1 particle -> node ==="
    build_serial test_upward_field.cpp test_upward_field
    "$OUT/test_upward_field"

    echo
    echo
    echo "=== D0/D2 downward algebra and periodic edge cases ==="
    build_dserial test_downward_serial.cpp test_downward_serial
    "$OUT/test_downward_serial"

    echo
    build_mpi test_upward_mpi.cpp test_upward_mpi
    build_dmpi test_downward_mpi.cpp test_downward_mpi
    if [ "${1:-all}" = "all" ]; then
      RANKS="3 4 7 9 27"
    else
      RANKS="$1"
    fi
    for np in $RANKS; do
      echo
      echo "=== M2..M6 (upward) at np=$np ==="
      mpirun --oversubscribe -n "$np" "$OUT/test_upward_mpi"
      echo
      echo "=== D1..D6 (downward) at np=$np ==="
      mpirun --oversubscribe -n "$np" "$OUT/test_downward_mpi"
    done
    ;;
esac
