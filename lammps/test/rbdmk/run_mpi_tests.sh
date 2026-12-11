#!/usr/bin/env bash
# MPI gates. Separate from run_tests.sh because these need mpicxx + mpirun, while every other
# test in this directory is deliberately buildable with plain g++ (rbdmk_near/rbdmk_far are
# MPI-free on purpose). Usage: ./run_mpi_tests.sh [nranks] [test.cpp ...]
set -e
cd "$(dirname "$0")"
RTOUT="${RTOUT:-$PWD/build-mpi}"
mkdir -p "$RTOUT"
export TMPDIR="$RTOUT/tmp"
mkdir -p "$TMPDIR"
export OMPI_MCA_orte_tmpdir_base="$TMPDIR"
export PMIX_MCA_tmpdir_base="$TMPDIR"
export OMPI_MCA_btl_vader_backing_directory="$TMPDIR"
SRC=../../src/KSPACE
NP="${1:-4}"; shift || true
TESTS=("$@"); [ ${#TESTS[@]} -eq 0 ] && TESTS=(test_halo.cpp test_halo_reuse.cpp)
CXX="${MPICXX:-mpicxx} -std=c++17 -O2 -I$SRC -I../../src"
# Built and run TWICE: once with the production float wire, once with -DRBDMK_WIRE_FP64. The
# FP64 build is the exact (1e-13) check on the routing algorithm; the float build checks that
# production loses no more than float rounding. Set WIRE=fp32 or WIRE=fp64 to run just one.
for t in "${TESTS[@]}"; do
  for w in ${WIRE:-fp32 fp64}; do
    [ "$w" = fp64 ] && WD=-DRBDMK_WIRE_FP64 || WD=
    echo "=== $t (np=$NP, wire=$w) ==="
    binary="$RTOUT/${t%.cpp}.$w.mpi.bin"
    build_log="$RTOUT/${t%.cpp}.$w.mpi.build.log"
    $CXX $WD "$t" "$SRC/math_pswf.cpp" "$SRC/rbdmk_kernels.cpp" "$SRC/rbdmk_tree.cpp" \
         "$SRC/rbdmk_far.cpp" "$SRC/rbdmk_near.cpp" "$SRC/rbdmk_comm.cpp" \
         "$SRC/rbdmk_nodeown.cpp" "$SRC/rbdmk_nodecomm.cpp" \
         -o "$binary" 2>"$build_log" || { echo BUILD-FAIL; cat "$build_log"; exit 1; }
    mpirun --oversubscribe -n "$NP" "$binary"
  done
done
