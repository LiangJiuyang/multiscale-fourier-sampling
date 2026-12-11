#!/usr/bin/env bash
#SBATCH --job-name=upward-recheck768
#SBATCH --partition=ccm
#SBATCH --constraint=genoa&rocky8
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=96
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=upward-recheck768-%j.out
#
# Re-measure the anomalous 768-rank strong-scaling point from job 6780407.
#
# What was wrong there: 768 ranks came out SLOWER than 576 in absolute terms
# (0.1190 vs 0.0952 s), so speedup went backwards, and its `upward` phase read
# 0.0765 s against 0.0478 s at 576 despite having 20% LESS work per rank. That
# is not physical, so either a node was slow, the fabric was congested, or the
# 8x8x12 grid is genuinely worse than 8x8x9 -- and one sample cannot tell them
# apart.
#
# Design:
#
#   - 384, 576 and 768 ranks INTERLEAVED, five passes. Running them back to
#     back rather than in three blocks means drift and outside contention hit
#     all three roughly equally, so a persistent difference is the grid and a
#     wandering one is the machine.
#   - the bench now prints a LOAD line with max/rank, mean/rank and max/mean.
#     T = max over ranks by definition hides which rank was slow; a max/mean
#     near 1 means the whole allocation was slow together, while a large ratio
#     means one straggler set the number and the configuration is not really
#     slower.
#   - the same three points are then repeated with an EXPLICIT 8x8x12 grid at
#     576-equivalent work, to separate "768 ranks" from "the 8x8x12
#     factorisation". factor_procs picks 8x8x9 for 576 (spread 1.125) and
#     8x8x12 for 768 (spread 1.5), and the less cubic grid has more surface,
#     hence more lateral halo.
#
# Submit: sbatch recheck768.sbatch

source "$SLURM_SUBMIT_DIR/common.sh"
provenance
build
build_downward
preflight

MEM=12000
BASE="--base 1,1,1 --levels 6 --modes 64"
TOTAL=11520000        # same total work as sweep D in job 6780407

echo
echo "########## interleaved 384 / 576 / 768, five passes"
for pass in 1 2 3 4 5; do
  echo
  echo "===== pass $pass ====="
  for spec in "4 384" "6 576" "8 768"; do
    set -- $spec
    N=$1; n=$2
    [ "$N" -le "$SLURM_JOB_NUM_NODES" ] || continue
    echo "--- pass $pass, $n ranks on $N nodes, $((TOTAL / n)) particles/rank ---"
    RUN "$N" "$n" "$BIN/bench_downward" $BASE \
        --particles $((TOTAL / n)) --mintime 3.0 --maxmem $MEM --csv "$CSV"
  done
done

# ---------------------------------------------------------------------------
# Is it the rank count or the factorisation? Hold the work per rank at the
# 576-rank value and vary only the grid shape. If 8x8x12 is intrinsically worse
# than 8x8x9 the difference survives here; if it was the machine, it does not.
echo
echo "########## grid shape at fixed work per rank (20000/rank)"
if [ "$SLURM_JOB_NUM_NODES" -ge 8 ]; then
  for spec in "6 576 8,8,9" "8 768 8,8,12" "8 768 8,12,8" "8 768 12,8,8"; do
    set -- $spec
    N=$1; n=$2; P=$3
    echo "--- $n ranks on $N nodes, explicit grid $P ---"
    RUN "$N" "$n" "$BIN/bench_downward" --procs "$P" $BASE \
        --particles 20000 --mintime 3.0 --maxmem $MEM --csv "$CSV"
  done
fi

echo
echo "recheck complete; rows appended to $CSV"
