#!/usr/bin/env bash
#SBATCH --job-name=upward-gates
#SBATCH --partition=ccm
#SBATCH --constraint=genoa&rocky8
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=96
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=upward-gates-%j.out
#
# Correctness at multi-node rank counts. Everything here has passed on one
# node; the question this job answers is whether anything in the schedule
# derivation depends on ranks sharing memory.
#
# Two families:
#   1. packed node counts (192..768) -- the auto-factored grids
#   2. the plan section 11 explicit grids that need specific rank counts
#      (60 = 5x4x3, 120 = 4x5x6, 125 = 5x5x5), run inside the same allocation
#
# Note the suite reports its own section 9 coverage per rank count and prints
# NOT COVERED for anything the grid cannot reach, so a green run at one rank
# count is not mistaken for full coverage.
#
# Submit: sbatch gates.sbatch

source "$SLURM_SUBMIT_DIR/common.sh"
provenance
build
preflight

MAXN=$SLURM_JOB_NUM_NODES

echo
echo "########## packed multi-node rank counts"
for N in $NODE_LIST; do
  [ "$N" -le "$MAXN" ] || continue
  echo
  echo "===== $N nodes, $(ranks_for "$N") ranks ====="
  RUN "$N" "$(ranks_for "$N")" "$BIN/test_upward_mpi"
done

# The explicit grids in the test suite only run when the rank count matches
# exactly. These are the section 11 processor grids.
echo
echo "########## plan section 11 explicit grids"
for spec in "1 60" "2 120" "2 125"; do
  set -- $spec
  N=$1; n=$2
  [ "$N" -le "$MAXN" ] || continue
  echo
  echo "===== $n ranks on $N node(s) ====="
  # Not evenly divisible by node, so let Slurm place these rather than forcing
  # ntasks-per-node.
  srun --mpi=pmix -N "$N" -n "$n" --cpu-bind=cores "$BIN/test_upward_mpi" \
    || mpirun -n "$n" --bind-to core "$BIN/test_upward_mpi"
done

echo
echo "gates complete"
