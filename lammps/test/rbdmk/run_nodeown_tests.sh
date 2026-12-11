#!/usr/bin/env bash
# Task 6 (docs/superpowers/plans/2026-08-06-pdmk-nodeowner-impl.md, R2 Sec11): the two standing
# suites for the static node-owner MPI backend.
#
#   fast     -- normal development. One representative np per MPI gate (4: it lands on the
#               2x2x1 named grid and a grid with a "1" in it), both wire precisions, plus the two
#               serial gates (which carry the deterministic boundary cases -- ties, half-open
#               intervals -- and always run their full level-0..2 / both-cut-style sweep
#               regardless of mode; there is no way to shrink what is INSIDE one gate invocation
#               without editing that gate, which is out of this task's scope).
#   extended -- pre-merge / nightly. The full np sweep {1,2,4,6,8,12,24} (the six plan-named
#               process grids plus the documented np=6 gap, see the report), both wires, for both
#               MPI gates; a handful of additional RBDMK_MODE_SEED batches (see test_nodecomm.cpp
#               and test_nodep2.cpp's g_mode_seed comment -- Task 6 addition) at a couple of world
#               sizes; the two serial gates; ALL standing RED controls via red_nodecomm.sh; and
#               the structural-counters driver (print_node_counters.cpp) over a representative set
#               of (geometry, process grid, np), including all six plan-named grids.
#
# Every gate is a SEPARATE build + run (this project's convention -- run_mpi_tests.sh's `set -e`
# means a failing wire silently skips a later one in the SAME invocation, so this script calls it
# once per (test, np, wire) rather than trying to batch wires together; Task 4's report section 6
# records exactly this trap). Exits non-zero iff any gate fails; prints one line per gate either
# way, plus a final tally.
#
# Usage: ./run_nodeown_tests.sh [fast|extended]      (default: fast)
set -u
cd "$(dirname "$0")"
SRC=../../src/KSPACE

MODE="${1:-fast}"
if [[ "$MODE" != "fast" && "$MODE" != "extended" ]]; then
  echo "usage: $0 [fast|extended]" >&2
  exit 2
fi

START=$SECONDS
OVERALL_RC=0
NGATES=0
NFAIL=0
LOGDIR="${TMPDIR:-/tmp}/run_nodeown_tests.$$"
mkdir -p "$LOGDIR"

summarize() {
  # $1 = label  $2 = logfile  $3 = actual rc
  local label="$1" log="$2" rc="$3"
  NGATES=$((NGATES + 1))
  local tail_line
  tail_line=$(grep -E 'configurations,|RESULT:' "$log" | tail -1)
  if [ "$rc" -eq 0 ]; then
    printf 'PASS  %-58s %s\n' "$label" "${tail_line:-(no summary line found)}"
  else
    NFAIL=$((NFAIL + 1))
    OVERALL_RC=1
    printf 'FAIL  %-58s rc=%s %s -- log: %s\n' "$label" "$rc" "${tail_line:-}" "$log"
  fi
}

run_serial() {
  local test="$1"
  local log="$LOGDIR/serial.$test.log"
  bash ./run_tests.sh "$test" >"$log" 2>&1
  summarize "$test (serial)" "$log" "$?"
}

run_mpi() {
  # $1 = test  $2 = np  $3 = wire (fp32|fp64)  $4 = optional RBDMK_MODE_SEED
  local test="$1" np="$2" wire="$3" seed="${4:-}"
  local label="$test np=$np wire=$wire"
  local log="$LOGDIR/mpi.$test.np$np.$wire"
  if [ -n "$seed" ]; then
    label="$label seed=$seed"
    log="$log.seed$seed"
  fi
  log="$log.log"
  if [ -n "$seed" ]; then
    RBDMK_MODE_SEED="$seed" WIRE="$wire" bash ./run_mpi_tests.sh "$np" "$test" >"$log" 2>&1
  else
    WIRE="$wire" bash ./run_mpi_tests.sh "$np" "$test" >"$log" 2>&1
  fi
  summarize "$label" "$log" "$?"
}

run_red() {
  local log="$LOGDIR/red_nodecomm.log"
  bash ./red_nodecomm.sh >"$log" 2>&1
  summarize "red_nodecomm.sh (all standing RED controls)" "$log" "$?"
}

# Structural counters (Task 6b): no pass/fail verdict of its own -- print_node_counters.cpp prints
# deterministic schedule statistics, it does not gate anything -- but a nonzero exit (a thrown
# geometry exception) IS treated as a suite failure, since every combination below is meant to be
# a legal, buildable configuration.
run_counters() {
  local wire="$1"
  local wire_flag="" wire_bin="/tmp/print_node_counters.fp32.bin"
  if [ "$wire" = fp64 ]; then wire_flag="-DRBDMK_WIRE_FP64"; wire_bin="/tmp/print_node_counters.fp64.bin"; fi
  local blog="$LOGDIR/counters_build.$wire.log"
  if ! ${MPICXX:-mpicxx} -std=c++17 -O2 $wire_flag -I"$SRC" -I../../src \
        print_node_counters.cpp "$SRC/rbdmk_nodeown.cpp" "$SRC/rbdmk_nodecomm.cpp" \
        -o "$wire_bin" 2>"$blog"; then
    NGATES=$((NGATES + 1)); NFAIL=$((NFAIL + 1)); OVERALL_RC=1
    printf 'FAIL  print_node_counters build (%s) -- log: %s\n' "$wire" "$blog"
    return
  fi
  # Representative set: the six plan-named process grids, each at its own np, crossed with both
  # node geometries at level 0. (nroot0,nroot1,nroot2,level,pgx,pgy,pgz)
  local combos=(
    "4 6 5 0 1 1 1"   "3 4 7 0 1 1 1"
    "4 6 5 0 2 1 1"   "3 4 7 0 2 1 1"
    "4 6 5 0 2 2 1"   "3 4 7 0 2 2 1"
    "4 6 5 0 2 2 2"   "3 4 7 0 2 2 2"
    "4 6 5 0 3 2 2"   "3 4 7 0 3 2 2"
    "4 6 5 0 4 3 2"   "3 4 7 0 4 3 2"
  )
  local log="$LOGDIR/counters.$wire.log"
  : >"$log"
  local rc=0
  for combo in "${combos[@]}"; do
    read -r n0 n1 n2 lvl px py pz <<<"$combo"
    local np=$((px * py * pz))
    if ! mpirun --oversubscribe -n "$np" "$wire_bin" "$n0" "$n1" "$n2" "$lvl" "$px" "$py" "$pz" unif \
          >>"$log" 2>&1; then
      rc=1
    fi
  done
  NGATES=$((NGATES + 1))
  if [ "$rc" -eq 0 ]; then
    printf 'PASS  structural counters (%s), %d (geometry,grid) combinations -- log: %s\n' "$wire" \
      "${#combos[@]}" "$log"
  else
    NFAIL=$((NFAIL + 1)); OVERALL_RC=1
    printf 'FAIL  structural counters (%s) -- log: %s\n' "$wire" "$log"
  fi
}

echo "=== run_nodeown_tests.sh: mode=$MODE ==="
echo "logs under $LOGDIR"
echo

# ---- always: the two serial gates (deterministic boundary cases, both node geometries, all
# three levels -- these are properties of the gate itself and not of fast/extended) -------------
run_serial test_nodeown.cpp
run_serial test_nodesched.cpp

if [ "$MODE" = fast ]; then
  # One representative np (4: hits the 2x2x1 named grid and a grid with a "1"), both wires, both
  # MPI gates.
  for test in test_nodep2.cpp test_nodecomm.cpp; do
    run_mpi "$test" 4 fp32
    run_mpi "$test" 4 fp64
  done
else
  # extended: the full np sweep -- {1,2,4,6,8,12,24} realises the six plan-named process grids
  # {1x1x1, 2x1x1, 2x2x1, 2x2x2, 3x2x2, 4x3x2} one per world size (np=6 realises none of them, a
  # documented gap in the plan's own list, not in this sweep -- see the report) -- both wires,
  # both MPI gates.
  for test in test_nodep2.cpp test_nodecomm.cpp; do
    for np in 1 2 4 6 8 12 24; do
      run_mpi "$test" "$np" fp32
      run_mpi "$test" "$np" fp64
    done
  done
  # "Multiple random mode batches": the sweep above is entirely at RBDMK_MODE_SEED=0 (today's one
  # and only deterministic kappa/weight sequence). These extra batches shift that sequence by an
  # integer offset (see g_mode_seed's doc comment in each test file) at two representative world
  # sizes -- np=2 (the smallest with a non-self route) and np=8 (the smallest that reaches an
  # axis with >=3 active owner blocks) -- fp32 only, since fp32 is the tighter gate and the one
  # any mode-content sensitivity would show up in first.
  for test in test_nodep2.cpp test_nodecomm.cpp; do
    for np in 2 8; do
      for seed in 1 2; do
        run_mpi "$test" "$np" fp32 "$seed"
      done
    done
  done
  run_red
  run_counters fp32
  run_counters fp64
fi

ELAPSED=$((SECONDS - START))
echo
echo "=== run_nodeown_tests.sh: mode=$MODE done in ${ELAPSED}s -- $NGATES gates, $NFAIL failed ==="
if [ "$OVERALL_RC" -ne 0 ]; then
  echo "RESULT: FAIL"
else
  echo "RESULT: PASS"
fi
exit "$OVERALL_RC"
