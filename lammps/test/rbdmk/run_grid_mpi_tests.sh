#!/usr/bin/env bash
# Finite exact-near transport gates on an existing Slurm allocation.
set -euo pipefail
if [[ -z ${SLURM_JOB_ID:-} ]]; then
  echo "Run this script inside a Slurm compute allocation." >&2
  exit 2
fi
RBDMK_PROJECT=$(cd -L "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -L)
RBDMK_GRID_TEST_OUT="$RBDMK_PROJECT/test/rbdmk/build-grid-test-$SLURM_JOB_ID"
mkdir -p "$RBDMK_GRID_TEST_OUT/tmp"
export TMPDIR="$RBDMK_GRID_TEST_OUT/tmp"
export OMPI_MCA_orte_tmpdir_base="$TMPDIR" PMIX_MCA_tmpdir_base="$TMPDIR"
export OMPI_MCA_btl_vader_backing_directory="$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
source "$RBDMK_PROJECT/test/rbdmk/icpx_flags.sh"
rbdmk_icpx_env
mpicxx -std=c++17 $RBDMK_ICPX_GATEFLAGS -DRBDMK_HAVE_FFTW3F \
  -I"$RBDMK_PROJECT/src/KSPACE" -I"$RBDMK_PROJECT/src" \
  "$RBDMK_PROJECT/test/rbdmk/test_grid_mpi.cpp" \
  "$RBDMK_PROJECT/src/KSPACE/rbdmk_grid.cpp" \
  "$RBDMK_PROJECT/src/KSPACE/rbdmk_grid_mpi.cpp" \
  "$RBDMK_PROJECT/src/KSPACE/math_pswf.cpp" \
  "$RBDMK_PROJECT/src/KSPACE/rbdmk_kernels.cpp" \
  "$RBDMK_PROJECT/src/KSPACE/rbdmk_tree.cpp" \
  "$RBDMK_PROJECT/src/KSPACE/rbdmk_near.cpp" \
  "$RBDMK_PROJECT/src/KSPACE/rbdmk_far.cpp" \
  -lfftw3f -lfftw3 -o "$RBDMK_GRID_TEST_OUT/test_grid_mpi" \
  > "$RBDMK_GRID_TEST_OUT/build.log" 2>&1
for ranks in 1 2 4 96; do
  srun --nodes=1 --ntasks="$ranks" --cpus-per-task=1 --exact --mpi=pmix \
    --cpu-bind=cores --kill-on-bad-exit=1 \
    "$RBDMK_GRID_TEST_OUT/test_grid_mpi" > "$RBDMK_GRID_TEST_OUT/np$ranks.log" 2>&1
done
for nodes in 2 4; do
  if (( ${SLURM_JOB_NUM_NODES:-1} >= nodes )); then
    srun --nodes="$nodes" --ntasks="$((nodes * 96))" --ntasks-per-node=96 \
      --cpus-per-task=1 --distribution=block:block --exact --mpi=pmix \
      --cpu-bind=cores --kill-on-bad-exit=1 \
      "$RBDMK_GRID_TEST_OUT/test_grid_mpi" \
      > "$RBDMK_GRID_TEST_OUT/np$((nodes * 96)).log" 2>&1
  fi
done
echo "Grid MPI gates passed; logs: $RBDMK_GRID_TEST_OUT"
