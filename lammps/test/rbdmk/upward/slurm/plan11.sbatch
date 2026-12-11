#!/usr/bin/env bash
#SBATCH --job-name=upward-plan11
#SBATCH --partition=ccm
#SBATCH --constraint=genoa&rocky8
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=96
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=upward-plan11-%j.out
#
# The plan section 11 benchmark grid, as written:
#
#   box               1 x 1 x 1
#   base grid         3 x 3 x 3
#   levels            3--6            (leaf 24^3, 48^3, 96^3, 192^3)
#   particles/rank    1e4--1e5
#   modes             32, 128, 512, 2048
#   processor grids   2x2x2, 3x3x3, 4x4x4, 4x5x6
#   plus the deliberately misaligned leaf 48^3 against processor grid 5x4x3
#
# Memory is the binding constraint here, not time. At 2048 modes a node holds
# 32 KB of coefficients, so leaf 192^3 = 7.08M nodes is 232 GB of leaf
# coefficients alone before the flat baseline's all-level partials are counted.
# genoa has 1.5 TB/node, and --maxmem makes the bench refuse a configuration
# rather than OOM the node; skipped configurations print a SKIP line with the
# footprint they wanted, which is itself the useful output.
#
# Submit: sbatch plan11.sbatch

source "$SLURM_SUBMIT_DIR/common.sh"
provenance
build
preflight

MAXN=$SLURM_JOB_NUM_NODES
# Per-rank memory ceiling. genoa is 1538 GB over 96 ranks = 16.0 GB/rank, so
# this must stay well under that or the guard lets through a configuration
# that OOMs the node instead of skipping it. 12 GB leaves room for the OS and
# MPI buffers. Raise only together with --ntasks-per-node coming down.
MEM=12000

# --- the four processor grids named in section 11 -------------------------
# 2x2x2=8 and 3x3x3=27 fit on one node; 4x4x4=64 fits on one node;
# 4x5x6=120 needs two. Levels 3 and 4 only for the small grids -- a 96^3 leaf
# grid over 8 ranks is not a sensible measurement, it is a memory test.
echo
echo "########## section 11 processor grids, base 3^3"
for spec in "1 8 2,2,2" "1 27 3,3,3" "1 64 4,4,4" "2 120 4,5,6"; do
  set -- $spec
  N=$1; n=$2; P=$3
  [ "$N" -le "$MAXN" ] || continue
  for lev in 3 4; do
    echo
    echo "===== P=$P ($n ranks, $N node(s)) levels=0..$lev ====="
    RUN "$N" "$n" "$BIN/bench_upward" --procs "$P" --base 3,3,3 \
        --levels "$lev" --modes 32,128,512,2048 --particles 20000 \
        --mintime 3.0 --maxmem $MEM --csv "$CSV" || true
  done
done

# --- the misalignment case section 11 calls out ---------------------------
# leaf 48^3 against processor grid 5x4x3: 48/5 cuts x, 48/4 and 48/3 divide.
# The aligned control is 4x4x4 over the same leaf grid, where nothing is cut.
echo
echo "########## alignment sensitivity, leaf 48^3"
for spec in "1 60 5,4,3" "1 64 4,4,4"; do
  set -- $spec
  N=$1; n=$2; P=$3
  echo
  echo "===== P=$P ($n ranks) leaf 48^3 ====="
  RUN "$N" "$n" "$BIN/bench_upward" --procs "$P" --base 3,3,3 --levels 4 \
      --modes 128,512 --particles 20000 --mintime 3.0 --maxmem $MEM \
      --csv "$CSV" || true
done

# --- deep trees at the rank counts that can hold them ---------------------
# levels 5 and 6 (leaf 96^3 and 192^3) only make sense spread over many ranks.
echo
echo "########## deep trees, 8 nodes"
if [ "$MAXN" -ge 8 ]; then
  for lev in 5 6; do
    echo
    echo "===== 768 ranks, levels=0..$lev ====="
    RUN 8 768 "$BIN/bench_upward" --base 3,3,3 --levels "$lev" \
        --modes 32,128,512 --particles 20000 --mintime 3.0 --maxmem $MEM \
        --csv "$CSV" || true
  done
fi

# --- particle-count sweep, section 11's 1e4--1e5 --------------------------
echo
echo "########## particles/rank sweep at 4 nodes"
if [ "$MAXN" -ge 4 ]; then
  for np in 10000 30000 100000; do
    echo
    echo "===== 384 ranks, $np particles/rank ====="
    RUN 4 384 "$BIN/bench_upward" --base 3,3,3 --levels 4 --modes 128 \
        --particles "$np" --mintime 3.0 --maxmem $MEM --csv "$CSV" || true
  done
fi

echo
echo "plan11 complete; rows appended to $CSV"
