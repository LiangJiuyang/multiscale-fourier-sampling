#!/usr/bin/env bash
#SBATCH --job-name=upward-campaign
#SBATCH --partition=ccm
#SBATCH --constraint=genoa&rocky8
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=96
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=upward-campaign-%j.out
#
# Multi-node campaign for the upward-pass demo, 2 to 8 genoa nodes
# (192 to 768 ranks). One 8-node allocation covers every rank count, with each
# sub-run pinned to its own node count so the machine under test is the same
# shape as the label says.
#
# 96 ranks (1 node) is included as the reference point, matching the on-node
# results in docs/superpowers/reports/2026-08-07-upwardpass-scaling.md.
#
# Sweeps, in order:
#   A  fan-in validation      -- does flat == ranks-1 and tree == 7 hold off-node
#   B  communication-dominated -- the case the single-node runs could not reach
#   C  strong scaling          -- fixed total work, 96..768 ranks
#   D  weak scaling            -- fixed particles/rank and leaves/rank
#
# Submit:  sbatch campaign.sbatch
# Smaller: sbatch --nodes=4 campaign.sbatch   (NODE_LIST trims itself)

source "$SLURM_SUBMIT_DIR/common.sh"
provenance
build
preflight

MAXN=$SLURM_JOB_NUM_NODES
NODES=""
for n in $NODE_LIST; do [ "$n" -le "$MAXN" ] && NODES="$NODES $n"; done
echo "node counts under test:$NODES  (max $MAXN)"

# ---------------------------------------------------------------------------
# A. Fan-in validation off-node.
#
# Single-root octree, so the level-0 node is owned by one rank and every other
# rank is a producer: flat fan-in should be exactly ranks-1 while the tree
# stays at 7. The bench prints a MISMATCH line if the analytic model and the
# measured wire traffic disagree; silence is the pass. Confirmed on one node up
# to 96 ranks -- this is the off-node extension.
#
# leaf 64^3 over 768 ranks is ~340 leaves/rank, so rho > 1 per axis, which is
# the regime plan section 2 targets.
echo
echo "########## A. fan-in validation"
RUN 1 96 "$BIN/bench_upward" --base 1,1,1 --levels 6 --modes 64 \
    --particles 4000 --mintime 2.0 --maxmem 12000 --csv "$CSV"
for N in $NODES; do
  RUN "$N" "$(ranks_for "$N")" "$BIN/bench_upward" --base 1,1,1 --levels 6 \
      --modes 64 --particles 4000 --mintime 2.0 --maxmem 12000 --csv "$CSV"
done

# ---------------------------------------------------------------------------
# B. Communication-dominated regime.
#
# The gap the on-node report flagged: there, communication was under 5% of
# total time in every configuration, so the timings measured per-particle
# scatter cost and said nothing about the fan-in claim. Here the particle count
# per rank is deliberately small and the mode count low, so the P-1 message
# latencies into the root owner are no longer hidden behind the sincos pass.
#
# At 768 ranks the flat level-0 owner posts 767 receives against the tree's 7.
# This is a latency-exposure configuration, not a physically sensible one --
# 1500 particles/rank is far below any real workload. Read it as an isolation
# experiment.
echo
echo "########## B. communication-dominated (latency exposure)"
for N in $NODES; do
  RUN "$N" "$(ranks_for "$N")" "$BIN/bench_upward" --base 1,1,1 --levels 6 \
      --modes 32 --particles 1500 --mintime 3.0 --maxmem 12000 --csv "$CSV"
done

# ---------------------------------------------------------------------------
# C. Strong scaling: fixed tree, fixed total particles.
#
# TOTAL is chosen to divide every rank count under test exactly (96, 192, 288,
# 384, 576, 768), so no rank count gets a rounding advantage, and to leave
# 15000 particles/rank at 768 -- small, but not so small that compute vanishes
# and the sweep silently turns into experiment B.
TOTAL=11520000        # 96*120000; /192=60000 /288=40000 /384=30000 /576=20000 /768=15000
echo
echo "########## C. strong scaling (total $TOTAL particles)"
RUN 1 96 "$BIN/bench_upward" --base 1,1,1 --levels 6 --modes 128 \
    --particles $((TOTAL / 96)) --mintime 3.0 --maxmem 12000 --csv "$CSV"
for N in $NODES; do
  n=$(ranks_for "$N")
  RUN "$N" "$n" "$BIN/bench_upward" --base 1,1,1 --levels 6 --modes 128 \
      --particles $((TOTAL / n)) --mintime 3.0 --maxmem 12000 --csv "$CSV"
done

# ---------------------------------------------------------------------------
# D. Weak scaling: particles/rank and leaves/rank both fixed.
#
# Leaves/rank is held constant by growing the leaf grid 8x whenever the rank
# count grows 8x, which means exactly one extra level. 96 -> 768 is 8x:
#   96 ranks,  levels 0..5, leaf 32^3 =  32768 nodes -> 341 leaves/rank
#   768 ranks, levels 0..6, leaf 64^3 = 262144 nodes -> 341 leaves/rank
echo
echo "########## D. weak scaling (constant leaves/rank and particles/rank)"
RUN 1 96 "$BIN/bench_upward" --base 1,1,1 --levels 5 --modes 128 \
    --particles 20000 --mintime 3.0 --maxmem 12000 --csv "$CSV"
if [ "$MAXN" -ge 8 ]; then
  RUN 8 768 "$BIN/bench_upward" --base 1,1,1 --levels 6 --modes 128 \
      --particles 20000 --mintime 3.0 --maxmem 12000 --csv "$CSV"
fi

echo
echo "campaign complete; rows appended to $CSV"
