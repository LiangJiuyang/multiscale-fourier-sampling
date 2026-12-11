#!/usr/bin/env bash
# Run the 320 A primitive electrolyte on matched coordinates and velocities.
set -euo pipefail
if (( $# != 4 )); then
    echo 'Usage: run-320-electrolyte.sh LMP FRAME OUTPUT_DIR pppm|mrbe|rbe400|rbe3200' >&2
    exit 2
fi
exe=$(realpath "$1")
frame=$(realpath "$2")
output=$(realpath -m "$3")
here=$(cd "$(dirname "$0")" && pwd)
case "$4" in
    pppm) arm=pppm; batch=1;;
    mrbe) arm=mrbe; batch=160;;
    rbe400|rbe3200) arm=rbe; batch=${4#rbe};;
    *) exit 2;;
esac
ranks=${MPI_RANKS:-96}
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    launch=(srun --mpi=pmix --cpu-bind=cores -n "$ranks")
else
    launch=(mpirun -np "$ranks")
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seed_env=()
if [[ "$arm" == rbe ]]; then
    : "${RBE_SEED_LIB:?Set RBE_SEED_LIB to the compiled seed shim}"
    : "${RBE_MODE_SEED:?Set RBE_MODE_SEED to the mode-sampling seed}"
    seed_env=("LD_PRELOAD=$RBE_SEED_LIB" "MRBE_RANDOM_SEED=$RBE_MODE_SEED")
fi
mkdir -p "$output"
sha256sum "$frame" "$exe" > "$output/input-sha256.txt"
offset=${STEP_OFFSET:-0}
endpoint=$((offset+1000000))
"${launch[@]}" env "${seed_env[@]}" "$exe" -screen none -log "$output/lammps.log" \
    -in "$here/primitive-electrolyte/transport.in" -v arm "$arm" -v batch "$batch" \
    -v initial "$frame" -v resume 0 -v out "$output" -v offset "$offset" -v endpoint "$endpoint"
grep -qx "TRANSPORT_DONE $endpoint" "$output/lammps.log"
