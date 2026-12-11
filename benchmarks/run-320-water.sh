#!/usr/bin/env bash
# Run one short paired timing on a single node, with either solver order.
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
    echo 'Usage: run-320-water.sh LMP FRAME OUTPUT_DIR [forward|reverse]' >&2
    exit 2
fi
exe=$(realpath "$1")
frame=$(realpath "$2")
output=$(realpath -m "$3")
here=$(cd "$(dirname "$0")" && pwd)
order=${4:-forward}
case "$order" in
    forward) arms=(pppm multiscale) ;;
    reverse) arms=(multiscale pppm) ;;
    *) exit 2 ;;
esac
ranks=${MPI_RANKS:-96}
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    launch=(srun --mpi=pmix --cpu-bind=cores -n "$ranks")
else
    launch=(mpirun -np "$ranks")
fi
mkdir -p "$output"
sha256sum "$frame" "$exe" > "$output/input-sha256.txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
scratch=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/mfs-water320.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
settings=(RBDMK_CHEB_PROXY=12 RBDMK_PROXY_CHILD=8 RBDMK_REUSE_CACHES=1 RBDMK_PAIR_SIMD=1
 RBDMK_PAIR_PACK=1 RBDMK_HEAD_RUN_EVAL=1 RBDMK_HEAD_ZCONTRACT=1 RBDMK_HEAD_VECTOR_POW=1
 RBDMK_HEAD_INJECT4=1 RBDMK_TREE_OVERLAP=1 RBDMK_TREE_REDUCE_MERGE=1 RBDMK_PAIR_TILES=1
 RBDMK_LEAF_BATCH=1 RBDMK_LEAF_FUSE=1 RBDMK_LEAF_EVAL=1 RBDMK_NODE_STENCIL=1)
for arm in "${arms[@]}"; do
    part=$scratch/$arm
    mkdir "$part" "$part/frames"
    if [[ "$arm" == pppm ]]; then
        method=pppm; acc=1e-4; diagnostic=0; solver_env=()
    else
        method=rbdmk; acc=1e-3; diagnostic=1000; solver_env=("${settings[@]}")
    fi
    "${launch[@]}" env "${solver_env[@]}" "$exe" -screen none -log "$output/$arm.log" \
        -in "$here/water320/in.paired" -v L 320 -v method "$method" -v dfile "$frame" -v seed 410140 -v P 1 \
        -v pF 200 -v pN 120 -v headn 6 -v acc "$acc" -v alpha 0.06809390567464811 -v eqps .032 -v vacfps .002 \
        -v prodps 400 -v tdamp 100 -v eqstart 102000000 -v vacstart 102100000 -v prodstart 102400000 \
        -v kvar "$diagnostic" -v kvnreal 32 -v outtag "$part/trace" -v pstride 1000 \
        -v snapfile "$part/frames/step.*.bin" -v reportstride 5000
    grep -qx PAIRED_WINDOW_DONE "$output/$arm.log"
done
