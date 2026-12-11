#!/usr/bin/env bash
#SBATCH --job-name=upward-downward
#SBATCH --partition=ccm
#SBATCH --constraint=genoa&rocky8
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=96
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=upward-downward-%j.out
#
# Multi-node test of the full pipeline (particles -> upward -> lateral O2I ->
# downward -> leaf redistribution -> one evaluation), 2 to 8 genoa nodes.
#
# The on-node results
# (docs/superpowers/reports/2026-08-07-downwardpass-demo.md) decide what is
# worth measuring here. On 96 cores:
#
#   - the downward pass is ~2% of runtime and flat under strong scaling;
#   - strong-scaling efficiency fell 98.4% -> 72.7% between 64 and 96 ranks,
#     and essentially all of that was the LATERAL exchange (lat wait
#     0.0039 -> 0.0145 s), which is the front-end shared with the direct
#     baseline;
#   - at M=512 the lateral exchange moved 361 MiB against the downward
#     back-end's 0.49 MiB, a factor of 700.
#
# So this job spends its time on the lateral exchange and on the two questions
# the on-node runs could not answer: whether the 96-rank degradation is a
# shared-memory artefact or a real communication limit, and whether
# MPI_Ineighbor_alltoallv helps once the peers are genuinely off-node.
#
# Sweeps:
#   A  correctness at 192..768 ranks
#   B  fan-out: lateral peers bounded vs direct fan-out = ranks-1
#   C  p2p vs neighbourhood collective, head to head        <- open question 8
#   D  strong scaling, and where the lateral cost turns over
#   E  weak scaling
#   F  lateral-dominated: compute-light x mode width        <- where the time is
#   G  overlap, off-node                                    <- open question 9
#
# Submit:  sbatch downward.sbatch
# Smaller: sbatch --nodes=4 downward.sbatch

source "$SLURM_SUBMIT_DIR/common.sh"
provenance
build
build_downward
preflight

MAXN=$SLURM_JOB_NUM_NODES
NODES=""
for n in $NODE_LIST; do [ "$n" -le "$MAXN" ] && NODES="$NODES $n"; done
echo "node counts under test:$NODES  (max $MAXN)"

MEM=12000
# Single-root octree: the level-0 node is owned by one rank, so the direct
# baseline must fan out to every other rank while the tree sends to at most 8
# children. leaf 64^3 over 768 ranks is ~341 leaves/rank, so rho > 1.
BASE="--base 1,1,1 --levels 6"

# ---------------------------------------------------------------------------
echo
echo "########## A. correctness at multi-node rank counts"
for N in $NODES; do
  echo
  echo "===== $N nodes, $(ranks_for "$N") ranks ====="
  RUN "$N" "$(ranks_for "$N")" "$BIN/test_downward_mpi"
done

# ---------------------------------------------------------------------------
# B. The structural claim off-node. Lateral representative peers should
# saturate at 26 (a 3x3x3 stencil dilates the owned box by one cell, so sources
# lie in the 3D Moore neighbourhood however many ranks exist) while the direct
# node->particle fan-out grows as ranks-1. Confirmed on one node to 96 ranks.
echo
echo "########## B. fan-out: bounded lateral vs growing direct"
RUN 1 96 "$BIN/bench_downward" $BASE --modes 64 --particles 4000 \
    --mintime 1.5 --maxmem $MEM --verify --csv "$CSV"
for N in $NODES; do
  RUN "$N" "$(ranks_for "$N")" "$BIN/bench_downward" $BASE --modes 64 \
      --particles 4000 --mintime 1.5 --maxmem $MEM --verify --csv "$CSV"
done

# ---------------------------------------------------------------------------
# C. p2p against MPI_Ineighbor_alltoallv, same configuration back to back.
# On one node the collective produced identical results with no timing
# advantage, but with 26 peers all in shared memory that test was close to
# meaningless. Off-node is where a neighbourhood collective could plausibly
# win, so it gets the largest rank counts.
echo
echo "########## C. p2p vs neighbourhood collective"
for N in $NODES; do
  n=$(ranks_for "$N")
  for X in p2p neighbor; do
    echo "----- $n ranks, --exchange $X -----"
    RUN "$N" "$n" "$BIN/bench_downward" $BASE --modes 128 --particles 2000 \
        --exchange "$X" --mintime 2.0 --maxmem $MEM --csv "$CSV"
  done
done

# ---------------------------------------------------------------------------
# D. Strong scaling. TOTAL divides every rank count exactly so none of them
# gets a rounding advantage.
TOTAL=11520000        # /96=120000 /192=60000 /288=40000 /384=30000 /576=20000 /768=15000
echo
echo "########## D. strong scaling (total $TOTAL particles)"
RUN 1 96 "$BIN/bench_downward" $BASE --modes 64 \
    --particles $((TOTAL / 96)) --mintime 3.0 --maxmem $MEM --csv "$CSV"
for N in $NODES; do
  n=$(ranks_for "$N")
  RUN "$N" "$n" "$BIN/bench_downward" $BASE --modes 64 \
      --particles $((TOTAL / n)) --mintime 3.0 --maxmem $MEM --csv "$CSV"
done

# ---------------------------------------------------------------------------
# E. Weak scaling: particles/rank and leaves/rank both fixed, so the leaf grid
# grows 8x per 8x in ranks -- one extra level. 96 -> 768 is exactly 8x.
echo
echo "########## E. weak scaling"
RUN 1 96 "$BIN/bench_downward" --base 1,1,1 --levels 5 --modes 64 \
    --particles 20000 --mintime 3.0 --maxmem $MEM --csv "$CSV"
if [ "$MAXN" -ge 8 ]; then
  RUN 8 768 "$BIN/bench_downward" --base 1,1,1 --levels 6 --modes 64 \
      --particles 20000 --mintime 3.0 --maxmem $MEM --csv "$CSV"
fi

# ---------------------------------------------------------------------------
# F. The lateral exchange on its own terms. Particle work is cut right down so
# the timings are about communication, and the mode width is swept because
# lateral bytes are linear in M -- 361 MiB at M=512 on 64 ranks, against a
# downward back-end of 0.49 MiB. If anything in this pipeline is going to hurt
# off-node, it is here.
echo
echo "########## F. lateral-dominated: compute-light x mode width"
for N in $NODES; do
  n=$(ranks_for "$N")
  RUN "$N" "$n" "$BIN/bench_downward" $BASE --modes 32,128,512 \
      --particles 500 --mintime 3.0 --maxmem $MEM --csv "$CSV"
done

# ---------------------------------------------------------------------------
# G. Overlap, off-node. The three quantities are barrier-synchronised and timed
# identically inside the bench, so they are comparable. On one node the hidden
# fraction scattered -17/+41/-37/-15% -- no evidence of overlap, and the
# scatter exceeded the effect. Shared memory is the least favourable place to
# look for asynchronous progress, so repeat it across a fabric.
echo
echo "########## G. overlap across the fabric"
if [ "$MAXN" -ge 8 ]; then
  for X in p2p neighbor; do
    echo "----- 768 ranks, --exchange $X -----"
    RUN 8 768 "$BIN/bench_downward" $BASE --modes 256 --particles 500 \
        --exchange "$X" --mintime 3.0 --maxmem $MEM --csv "$CSV"
  done
fi

echo
echo "downward campaign complete; rows appended to $CSV"
