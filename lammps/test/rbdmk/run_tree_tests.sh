#!/usr/bin/env bash
# Gate runner for the tree-based near-field MPI backend
# (specs/2026-08-07-tree-nearfield-mpi).
#
# Structured like run_mpi_tests.sh but split into a SERIAL_TESTS group (plain
# g++, no MPI) and an MPI_TESTS group (mpicxx + mpirun), because Task 0 is
# serial-only: test_treegeom.cpp needs no MPI at all, and it is the only test
# the tree backend has until Task 2 (rbdmk_tree_comm.cpp) adds the first MPI
# one. Both groups are kept here, even with MPI_TESTS empty, so later tasks
# add a source/test entry rather than rewriting this script.
#
# Usage:
#   ./run_tree_tests.sh          # everything wired so far
#   ./run_tree_tests.sh geom     # test_treegeom.cpp only
#   ./run_tree_tests.sh inject   # test_treeinject.cpp only (3 builds, see below)
#   ./run_tree_tests.sh reduce   # test_treereduce.cpp (T1) over the np ladder
#   ./run_tree_tests.sh up       # test_treeup.cpp (T2) over the np ladder
#   ./run_tree_tests.sh lat      # test_treelat.cpp (T3) over the np ladder
#   ./run_tree_tests.sh down     # test_treedown.cpp (T4) over the np ladder
#   ./run_tree_tests.sh pipe     # test_treepipe.cpp (T5) over the np ladder
#   ./run_tree_tests.sh leaf     # test_treeleaf.cpp (T6, O2 protocol) over the np ladder
#   ./run_tree_tests.sh node     # test_treenode.cpp (tree-comm-opt Task 1 RbdmkNodeMap +
#                                #   Task 3 RbdmkNodeRelay) over the np ladder
#   ./run_tree_tests.sh red      # the RED controls only
#   ./run_tree_tests.sh nocoll   # SOURCE gate: no MPI collective on the per-step leaf path
#   ./run_tree_tests.sh leafbench            # build + --verify the sec17 microbench (cheap, correctness only)
#   ./run_tree_tests.sh leafbench-sweep [NP]  # build + run the FULL sec17 timed sweep at NP (default: nproc),
#                                              # writes $OUT/leafiface_npNP.csv and prints the attribution summary
#
# PERSIST=1 rebuilds every MPI test with -DRBDMK_TREE_PERSISTENT (O4, §10 --
# the persistent-MPI leaf-request experiment), same pattern as run_mpi_tests.sh's
# WIRE=fp32/fp64 loop: an env var that changes what build_mpi() compiles, not a
# separate code path in this script. Unset (the default) is byte-identical to
# before Task 5. Example: PERSIST=1 NP_LADDER="6 12" ./run_tree_tests.sh all
set -e
cd "$(dirname "$0")"

if command -v module >/dev/null 2>&1; then
  module load gcc/13.3.0 openmpi/4.1.8 >/dev/null 2>&1 || true
fi

SRC=../../src/KSPACE
CXX="${CXX:-g++} -std=c++17 -O2 -Wall -Wextra -I$SRC"
MPICXX="${MPICXX:-mpicxx} -std=c++17 -O2 -Wall -Wextra -I$SRC -I../../src"
# ---- head-channel precision: the ORACLE build (FP32-uniform conversion) ------
# ORACLE=1 compiles every binary below with -DRBDMK_HEAD_FP64_ORACLE, i.e. with
# the head channel back at FP64. Production is FP32 for BOTH channels
# ([OWNER OVERRIDE 2026-08-10]; rbdmk_simd.h states the policy), so the DEFAULT
# run of this script gates the shipping precision and ORACLE=1 gates the
# non-default oracle backend the 1e-16-class head checks need. Both are required
# to be green. It is a build flag, never a runtime switch -- a default binary has
# no FP64 head in it to call.
HEADORACLE=""
if [ "${ORACLE:-0}" = "1" ]; then
  HEADORACLE="-DRBDMK_HEAD_FP64_ORACLE"
  echo "ORACLE=1: every binary below is built with $HEADORACLE (FP64 head channel)"
fi

OUT="${OUT:-/tmp/rbdmk_tree.$USER}"
# The relay's test-only progress watchdog deadline (rbdmk_noderelay.cpp, [C3]).
# A healthy run never reaches it; it exists so a hang-shaped RED (RED-NODE-DROP)
# aborts fast and NAMED instead of burning GATE_TIMEOUT.
export RBDMK_RELAY_WATCHDOG_S="${RBDMK_RELAY_WATCHDOG_S:-10}"
# Segregate the persistent build's binaries from the plain build's so a
# PERSIST=1 run and a plain run in the same session never overwrite the other's
# binary underneath it.
[ "${PERSIST:-0}" = "1" ] && OUT="${OUT}.persist"
[ "${ORACLE:-0}" = "1" ] && OUT="${OUT}.oracle"
mkdir -p "$OUT"
if [ "${PERSIST:-0}" = "1" ]; then
  echo "PERSIST=1: every MPI test below is built with -DRBDMK_TREE_PERSISTENT (O4, §10 experiment)"
fi

# ---- serial gate (no MPI) --------------------------------------------------
# test_treegeom.cpp compiles the shared geometry AND the demo's own
# upward_geom.cpp, and asserts the two agree -- see that file's header.
GEOM_SRC="test_treegeom.cpp $SRC/rbdmk_treegeom.cpp upward/upward_geom.cpp"

# test_treeinject.cpp needs the production near evaluators to compare against
# (gate (c)), so it links the same source list run_tests.sh uses -- math_pswf
# for the PSWF, kernels for c/h0, tree for the E-grid the production path lives
# on -- plus rbdmk_treegeom.cpp. math_pswf.cpp includes math_const.h from src/,
# hence the extra -I in $CXX_T.
INJECT_SRC="test_treeinject.cpp $SRC/math_pswf.cpp $SRC/rbdmk_kernels.cpp $SRC/rbdmk_tree.cpp"
INJECT_SRC="$INJECT_SRC $SRC/rbdmk_near.cpp $SRC/rbdmk_treegeom.cpp"
CXX_T="$CXX $HEADORACLE -I../../src"
SERIAL_TESTS=(geom inject)

build_serial() {
  case "$1" in
    geom) $CXX $HEADORACLE $GEOM_SRC -o "$OUT/test_treegeom" ;;
    inject)
      # THREE builds, because gate (d) is only worth something if the audit can
      # be seen to fail: the plain build, the audited build, and a RED build
      # that evaluates one atom twice on purpose and MUST report failure.
      $CXX_T $INJECT_SRC -o "$OUT/test_treeinject"
      $CXX_T -DRBDMK_TREE_EVAL_AUDIT $INJECT_SRC -o "$OUT/test_treeinject_audit"
      $CXX_T -DRBDMK_TREE_EVAL_AUDIT -DRBDMK_TREE_EVAL_RED_DOUBLE $INJECT_SRC \
          -o "$OUT/test_treeinject_red"
      ;;
    *) echo "unknown serial test: $1"; exit 2 ;;
  esac
}
run_serial() {
  case "$1" in
    geom) "$OUT/test_treegeom" ;;
    inject)
      echo "--- plain build ---"
      "$OUT/test_treeinject"
      echo "--- -DRBDMK_TREE_EVAL_AUDIT ---"
      "$OUT/test_treeinject_audit"
      echo "--- RED: -DRBDMK_TREE_EVAL_RED_DOUBLE (the audit must trip) ---"
      "$OUT/test_treeinject_red"
      ;;
  esac
}

# ---- MPI gate ---------------------------------------------------------------
# NP is the same rank-count ladder run_upward.sh uses (3/4 reach 2-way splits,
# 7 reaches a childless-owner parent, 9 reaches 4-way, 12/27 reach 8-way and
# beyond) plus 6, matched to this machine's 32 cores.
#
# NO WIRE=fp32/fp64 SWEEP HERE, unlike run_mpi_tests.sh. -DRBDMK_WIRE_FP64
# widens the LEGACY halo's wire type; the tree backend's wire type is the
# CHANNEL's scalar (float for the sampled tail, double for the deterministic
# head) and is not a build option -- narrowing or widening it would be measuring
# a different quantity than the evaluator it feeds (Task 1 review). Both
# precisions are covered in ONE binary, because test_treereduce.cpp drives both
# the float and the double instantiation of RbdmkTreeComm every case.
# rbdmk_nodemap.cpp and rbdmk_noderelay.cpp are in EVERY list that carries
# rbdmk_tree_comm.cpp, from Task 4 on: the leaf transport holds a
# unique_ptr<RbdmkNodeRelay> (the `tree_scatter node` carrier, D4), so its
# destructor references the relay's, and the relay references the node map's.
# A test that linked only the transport used to link; now it fails at link time
# with an undefined ~RbdmkNodeRelay -- which is the right failure (the class is
# genuinely part of the transport's ABI now) and is fixed here rather than by
# hiding the member behind another indirection.
MPI_SRC="$SRC/rbdmk_treegeom.cpp $SRC/rbdmk_tree_comm.cpp $SRC/rbdmk_nodemap.cpp"
MPI_SRC="$MPI_SRC $SRC/rbdmk_noderelay.cpp"
# test_treereduce.cpp and test_treeup.cpp both compare against the production
# injectors, so they link the same near-field sources the serial gate does.
MPI_SRC="$MPI_SRC $SRC/math_pswf.cpp $SRC/rbdmk_kernels.cpp $SRC/rbdmk_tree.cpp $SRC/rbdmk_near.cpp"
# test_treeup.cpp additionally drives the UNMODIFIED upward-pass demo for its
# demo-equivalence gate [F14], so it links the demo's comm/field/geom too.
UP_SRC="upward/upward_geom.cpp upward/upward_field.cpp upward/upward_comm.cpp"
# test_treelat.cpp needs no demo source: its (T3a) oracle is the PRODUCTION E-grid
# path (RbdmkNear::pad_by_twist_field + RbdmkTree::colleagues), already in MPI_SRC.
# test_treedown.cpp needs no demo source either: its (T4a) reference is a literal
# serial ancestor walk over a closed form, and its (T4b/c) layers drive the real
# production pipeline end to end.
# test_treepipe.cpp (T5) needs nothing extra either: its references are the
# PRODUCTION serial evaluators (eval_level_fast + accumulate) and the production
# E-grid pad, all already in MPI_SRC.
# test_treeleaf.cpp (T6) is the O2 envelope-per-edge gate: the transition
# matrix, the §15C/§15D crossings and the zero-id-word steady state. It links
# only the geometry and the comm layer -- it drives membership by leaf id and
# never touches an atom, deliberately (see its header).
# test_treenode.cpp (tree-comm-opt Task 1) is RbdmkNodeMap's gate plus the
# D11 locality-accounting integration RED. Like test_treeleaf.cpp it needs no
# physics -- geometry + comm layer + the new node map, nothing else.
MPI_TESTS=(test_treereduce.cpp test_treeup.cpp test_treelat.cpp test_treedown.cpp
           test_treepipe.cpp test_treeleaf.cpp test_treenode.cpp)
# np=1 is in the ladder on purpose: it is the ALL-LOCAL path, where every peer
# list is empty, every contribution is the local term and nothing touches the
# wire. Both gates run there (they are written against the schedule, not against
# a minimum rank count), and it is the reference point the np-independent probe in
# test_treeup is compared against -- so CI exercises it rather than a human doing
# it by hand.
NP_LADDER="${NP_LADDER:-1 3 4 6 7 9 12 27}"

srcs_for() {
  case "$1" in
    test_treeup.cpp) echo "$MPI_SRC $UP_SRC" ;;
    # test_treeleaf.cpp needs no physics at all: geometry + comm layer only.
    test_treeleaf.cpp) echo "$SRC/rbdmk_treegeom.cpp $SRC/rbdmk_tree_comm.cpp $SRC/rbdmk_nodemap.cpp $SRC/rbdmk_noderelay.cpp" ;;
    # test_treenode.cpp: geometry + comm layer + the node map + the node relay
    # (Task 3), no physics.
    test_treenode.cpp) echo "$SRC/rbdmk_treegeom.cpp $SRC/rbdmk_tree_comm.cpp $SRC/rbdmk_nodemap.cpp $SRC/rbdmk_noderelay.cpp" ;;
    # test_treelat.cpp needs NO extra source since Task 5: MPI_SRC already carries
    # the node map and the relay (see its definition above), which is what (T3d)
    # Section N and --node drive. Naming them again here linked every relay symbol
    # TWICE ("multiple definition of RbdmkNodeRelay::set_epoch") -- caught by this
    # suite, noted here so the next reader does not helpfully re-add them.
    *) echo "$MPI_SRC" ;;
  esac
}

# EXTRA BUILD DEFINES PER TEST. test_treeleaf.cpp is the gate the O2 debug
# instrumentation exists for, so it is ALWAYS built with both switches on:
#   RBDMK_TREE_MIRROR_GATE  the §6 consumers==producers value check, every step
#   RBDMK_TREE_ALLOC_AUDIT  the §9 fast-path layout/buffer-capacity assertion
# Neither is on in production (both cost per-step work the fast path exists to
# avoid); a gate that ran without them would be testing a different binary than
# the one whose properties are claimed, so they are not optional here.
defs_for() {
  case "$1" in
    # RBDMK_TREE_FUSE_GATE is the O3 addition: the full sorted-set equality of
    # the fused channels' touched leaves (production keeps only the O(1) count
    # check, which is what the fast path can afford).
    test_treeleaf.cpp) echo "-DRBDMK_TREE_MIRROR_GATE -DRBDMK_TREE_ALLOC_AUDIT -DRBDMK_TREE_FUSE_GATE" ;;
    # RBDMK_RELAY_WATCHDOG turns every blocking wait in RbdmkNodeRelay into an
    # MPI_Testall poll with a wall deadline and then MPI_Abort [C3]. It is ON
    # for this whole binary, not just the RED builds: a relay protocol bug's
    # natural failure shape is a HANG, and a named abort naming the stage and
    # the peer is worth far more than a shell-level timeout. Production never
    # compiles it (it would poll on the hot path).
    #
    # RBDMK_RELAY_VALIDATE restores the consumer-side ref-presence check that
    # Task 4's [CF-1] allocation rework moved off the step path (a
    # std::set<(src,key)> per delivered packet). The deputy already refuses to
    # forward a section whose reference its own trunk group does not carry, so
    # production does not need it -- but "the deputy checked it" is an argument
    # about code, and this build is where it is a checked fact.
    test_treenode.cpp) echo "-DRBDMK_RELAY_WATCHDOG -DRBDMK_RELAY_VALIDATE" ;;
    # [Task 5] test_treelat.cpp drives the relay too (Section N and --node), so it
    # gets the same two switches for the same reasons: a relay protocol bug's
    # natural failure shape is a HANG, and the consumer-side ref-presence check
    # that production moved off the step path is a checked fact here.
    test_treelat.cpp) echo "-DRBDMK_RELAY_WATCHDOG -DRBDMK_RELAY_VALIDATE" ;;
    *) echo "" ;;
  esac
}

build_mpi() {
  local defs="$1" test="$2" out="$3"
  local pdef=""
  [ "${PERSIST:-0}" = "1" ] && pdef="-DRBDMK_TREE_PERSISTENT"
  $MPICXX $HEADORACLE $defs $pdef $(defs_for "$test") "$test" $(srcs_for "$test") -o "$out"
}

run_mpi_tests() {
  local only="${1:-}"
  for t in "${MPI_TESTS[@]}"; do
    if [ -n "$only" ] && [ "$t" != "$only" ]; then continue; fi
    echo "=== $t ==="
    build_mpi "" "$t" "$OUT/${t%.cpp}.bin"
    for np in $NP_LADDER; do
      echo "--- $t np=$np ---"
      # TIMEOUT-PROTECTED. Every case in these binaries has a fixed step count
      # and a fixed geometry, so an overrun is a protocol deadlock, not a slow
      # run -- and a deadlock must fail the gate rather than hang CI. The bound
      # is generous (oversubscribed np=27 on a 32-core box is the worst cell).
      # `rc=$?` INSIDE `if ! cmd; then` READS THE `!`, NOT THE COMMAND [M11], so it
      # was always 0 and the TIMED OUT message was unreachable. Same
      # "nothing may come between a command and its $?" rule this tree adopted
      # after red_node.sh -- here it was the `if !` itself that came between.
      # `set +e` around it rather than a `|| rc=$?` list, because this file runs
      # under `set -e` and the explicit form cannot be misread.
      set +e
      timeout "${GATE_TIMEOUT:-900}" mpirun --oversubscribe -n "$np" "$OUT/${t%.cpp}.bin"
      rc=$?
      set -e
      if [ "$rc" != 0 ]; then
        if [ "$rc" = 124 ]; then echo "  FAIL: $t np=$np TIMED OUT after ${GATE_TIMEOUT:-900}s"; fi
        return 1
      fi
    done
    # [tree-comm-opt Task 4 review] test_treeleaf's WIRE-ACCOUNTING laws (L-A
    # conservation, L-B one-envelope-per-edge) are exactly where node mode's
    # counter semantics differ, and where the first version of departure (b)
    # broke -- so the whole gate runs a second time with `--node`, which arms the
    # relay on every transport it builds (including MODE_SEPARATE's two at once,
    # the shape Task 5 will create for lateral). np=1 skips itself: node mode
    # needs at least two ranks to have an off-node edge at all.
    if [ "$t" = test_treeleaf.cpp ]; then
      # PERSIST=1 and `--node` (tree_scatter node) are a DOCUMENTED, pre-
      # existing mutual exclusion (rbdmk_tree_comm.cpp, init_scatter_relay():
      # "-DRBDMK_TREE_PERSISTENT (O4) and `tree_scatter node` are mutually
      # exclusive" -- O4's persistent receives are bound to every non-self
      # scatter edge for the DIRECT carrier only). The `--node` pass below
      # therefore aborts by design under a PERSIST=1 build -- not something
      # this pass can route around -- so it is skipped there rather than
      # making this whole test binary FAIL for an unrelated, already-known
      # reason.
      if [ "${PERSIST:-0}" = "1" ]; then
        echo "--- $t --node: SKIPPED under PERSIST=1 (documented mutual exclusion," \
             "init_scatter_relay()) ---"
      else
        for np in $NP_LADDER; do
          echo "--- $t np=$np --node (tree_scatter node) ---"
          if ! timeout "${GATE_TIMEOUT:-900}" mpirun --oversubscribe -n "$np" \
              "$OUT/${t%.cpp}.bin" --node; then
            echo "  FAIL: $t np=$np --node"
            return 1
          fi
        done
      fi
    fi
    # [tree-comm-opt Task 5] The same second pass for the LATERAL gate: --node
    # arms the lateral node relay on every channel it builds, so the (T3a)
    # production-pad oracle and the (T3b) duplicate-wrap layer both run through
    # the three-stage carrier and its receive arena. Section N (the direct-vs-node
    # BITWISE matrix) runs in the FIRST pass too -- it needs both carriers in one
    # process -- so this pass is about the ORACLE seeing the node path, not about
    # the identity claim. np=1 skips itself: node mode needs an off-node edge.
    if [ "$t" = test_treelat.cpp ]; then
      # PERSIST=1 and `--node` are mutually exclusive here for the SAME reason
      # they are on the leaf gate above, and the guard is the same: O4-LAT binds
      # a persistent request to every DIRECT lateral edge at init(), and node
      # mode moves that traffic onto the relay, so init_lateral_relay() refuses
      # the combination by design. This guard was missing when O4-LAT landed --
      # the leaf pass above had it since O4, but this lateral pass was added
      # later (Task 5) and nobody had a reason to guard it until now, so a
      # PERSIST=1 run aborted here on a documented, intended refusal.
      if [ "${PERSIST:-0}" = "1" ]; then
        echo "--- $t --node: SKIPPED under PERSIST=1 (documented mutual exclusion," \
             "init_lateral_relay()) ---"
      else
        for np in $NP_LADDER; do
          [ "$np" = 1 ] && continue
          echo "--- $t np=$np --node (tree_lateral node) ---"
          if ! timeout "${GATE_TIMEOUT:-900}" mpirun --oversubscribe -n "$np" \
              "$OUT/${t%.cpp}.bin" --node; then
            echo "  FAIL: $t np=$np --node"
            return 1
          fi
        done
      fi
      # ---- D15b: the PER-PEER pass -----------------------------------------
      # WITHOUT THIS THE NEW CODE IS UNREACHED BY EVERY GATE. The passes above
      # exercise D15 with RBDMK_TREE_LAT_PEER_CSV unset, which is exactly the
      # branch where per-peer recording is OFF -- so (T3e)'s bitwise identity
      # claim would have said nothing at all about the path this feature adds,
      # while looking like full coverage. That is the "guard that cannot fire"
      # shape this project has now catalogued nine times; it is cheaper to run
      # the ladder once more than to ship the tenth.
      #
      # Re-running (T3e) with recording ON is the point: the peer rows must not
      # perturb the result they describe, and the ONLY way to know is to assert
      # the same bitwise identity with the extra clock reads and the extra
      # accumulation in the posting loop.
      for np in $NP_LADDER; do
        pcsv="$OUT/d15b.np$np.peer"
        rm -f "$pcsv".*.csv
        echo "--- $t np=$np D15b per-peer (RBDMK_TREE_LAT_PEER_CSV) ---"
        if ! timeout "${GATE_TIMEOUT:-900}" env RBDMK_TREE_LAT_PEER_CSV="$pcsv" \
            mpirun --oversubscribe -n "$np" "$OUT/${t%.cpp}.bin"; then
          echo "  FAIL: $t np=$np with per-peer recording on"
          return 1
        fi
      done
    fi
    if [ "$t" = test_treereduce.cpp ]; then
      # The collective memory guard [F6]: a degenerate whole-grid margin against a
      # 1 kB cap must MPI_Abort. It kills the job by design, so it gets its own run
      # and this script asserts the FAILURE.
      echo "--- $t --memcap (the memory guard MUST abort) ---"
      if mpirun --oversubscribe -n 6 "$OUT/${t%.cpp}.bin" --memcap >"$OUT/memcap.log" 2>&1; then
        echo "  FAIL: --memcap exited 0 -- the collective memory guard did not fire"
        tail -5 "$OUT/memcap.log"
        return 1
      fi
      echo "  ok: --memcap aborted as required"
      grep -m1 -i 'memory\|cap' "$OUT/memcap.log" || true

      # The LYING EXCURSION [O1]: the tight regions are exactly as tight as the
      # excursion says, so the D4 stray-escape guard is the only thing between a
      # region built for 0.1 cells and an atom binned 2 cells outside it. Under
      # the old whole-cell margin part of such a lie was absorbed by the +1 cell;
      # nothing absorbs it now, which is why this gets its own gate.
      echo "--- $t --liar (the stray-escape guard MUST abort) ---"
      if mpirun --oversubscribe -n 6 "$OUT/${t%.cpp}.bin" --liar >"$OUT/liar.log" 2>&1; then
        echo "  FAIL: --liar exited 0 -- the D4 stray-escape guard did not fire"
        tail -5 "$OUT/liar.log"
        return 1
      fi
      if ! grep -q 'STRAY ESCAPE' "$OUT/liar.log"; then
        echo "  FAIL: --liar aborted, but not with the stray-escape signature"
        tail -8 "$OUT/liar.log"
        return 1
      fi
      echo "  ok: --liar aborted with STRAY ESCAPE"
      grep -m1 'STRAY ESCAPE' "$OUT/liar.log" | cut -c1-160
    fi
    if [ "$t" = test_treenode.cpp ]; then
      # D3/[C9]: the D1-pattern collective env-agreement check. Rank 0 sees a
      # DIFFERENT RBDMK_TREE_FAKE_NODES than every other rank; RbdmkNodeMap::
      # init() must MPI_Abort collectively rather than let the ranks build two
      # different maps. It kills the job by design, so this asserts the FAILURE.
      echo "--- $t --envmismatch (the D1-pattern env-agreement check MUST abort) ---"
      if mpirun --oversubscribe -n 6 "$OUT/${t%.cpp}.bin" --envmismatch \
          >"$OUT/envmismatch.log" 2>&1; then
        echo "  FAIL: --envmismatch exited 0 -- the collective env-agreement check did not fire"
        tail -5 "$OUT/envmismatch.log"
        return 1
      fi
      if ! grep -qi 'disagree' "$OUT/envmismatch.log"; then
        echo "  FAIL: --envmismatch aborted, but not with the env-disagreement signature"
        tail -8 "$OUT/envmismatch.log"
        return 1
      fi
      echo "  ok: --envmismatch aborted with the env-disagreement signature"
      grep -m1 -i 'disagree' "$OUT/envmismatch.log" | cut -c1-200

      # [C5][R1](a) THE DRAIN CONTRACT'S OWN FAIL-FIRST PROOF (tree-comm-opt
      # Task 3). --liverequest drives one relay phase and SKIPS finish() -- the
      # waits it owes are never made -- then calls begin() again. The
      # live-request gate must MPI_Abort. This is both the phase-isolation
      # contract enforcement the plan asks for AND the "RED that skips one wait
      # -> the counter gate fires" of the drain bullet: the same injection seen
      # from two sides, so it is done once instead of faked twice. It kills the
      # job by design, so this asserts the FAILURE.
      echo "--- $t --liverequest (the relay drain gate MUST abort) ---"
      if mpirun --oversubscribe -n 6 "$OUT/${t%.cpp}.bin" --liverequest \
          >"$OUT/liverequest.log" 2>&1; then
        echo "  FAIL: --liverequest exited 0 -- the relay's live-request gate did not fire"
        tail -5 "$OUT/liverequest.log"
        return 1
      fi
      if ! grep -q 'RELAY LIVE REQUESTS FATAL' "$OUT/liverequest.log"; then
        echo "  FAIL: --liverequest aborted, but not with the live-request signature"
        tail -8 "$OUT/liverequest.log"
        return 1
      fi
      echo "  ok: --liverequest aborted with RELAY LIVE REQUESTS FATAL"
      grep -m1 'RELAY LIVE REQUESTS FATAL' "$OUT/liverequest.log" | cut -c1-200

      # [CF-5] THE RELAY'S D7 STEP-5 MEMORY CAP. It shipped in Task 3 with no
      # gate at all -- every case passed mem_cap_bytes = 0 ("no cap"), so the
      # abort path had never executed. --relaymemcap registers a real edge set
      # against a 1 kB cap; set_epoch() must MPI_Abort. It kills the job by
      # design, so this asserts the FAILURE, exactly like test_treereduce's
      # own --memcap cell for the LEAF transport's guard (a different guard on a
      # different object -- both now have one).
      echo "--- $t --relaymemcap (the relay's epoch memory cap MUST abort) ---"
      if mpirun --oversubscribe -n 6 "$OUT/${t%.cpp}.bin" --relaymemcap \
          >"$OUT/relaymemcap.log" 2>&1; then
        echo "  FAIL: --relaymemcap exited 0 -- the relay's memory cap did not fire"
        tail -5 "$OUT/relaymemcap.log"
        return 1
      fi
      if ! grep -q 'RELAY MEMORY CAP FATAL' "$OUT/relaymemcap.log"; then
        echo "  FAIL: --relaymemcap aborted, but not with the memory-cap signature"
        tail -8 "$OUT/relaymemcap.log"
        return 1
      fi
      echo "  ok: --relaymemcap aborted with RELAY MEMORY CAP FATAL"
      grep -m1 'RELAY MEMORY CAP FATAL' "$OUT/relaymemcap.log" | cut -c1-200
    fi
  done
}

# ---- RED controls -----------------------------------------------------------
# Each injection must make at least one stray/seam case FAIL at np=6. A RED that
# passes is a runner-level anomaly (this function returns nonzero), because a
# control that cannot fire is not a control.
#
# AND A NONZERO EXIT IS NOT ENOUGH (Task 2 deferred minor, folded here). A build
# slip, a segfault, an MPI_Abort from an unrelated guard, or a mistyped -D that
# tripped some other assertion all exit nonzero -- so a runner that accepts any
# failure can report a control as FIRED when it never exercised the property it
# was written for. Every RED below therefore carries the SIGNATURE its injected bug
# must produce, and run_red requires that signature to appear in the log.
#
#   RBDMK_RED_SUBLO_BIN  the harness bins atoms by SLAB arithmetic instead of by
#     coordinate -- the forbidden "derive an atom's leaf from rank geometry".
#     THIS IS RED-A of the leaf-interface brief (§14): "derive touched leaves
#     from the nominal subdomain rather than from actual particles; must fail
#     for a strayed-atom case". It is not duplicated under that name -- slab
#     arithmetic IS deriving the leaf set from the nominal subdomain, and the
#     strayed atoms in gen_atoms are the case it must fail on.
#     DOCUMENTED BLIND SPOT: on a grid where P divides n, and for an atom inside
#     its own subdomain, slab arithmetic gives the SAME cell. It fires on the
#     misaligned (nroot=5) configurations and on strayed atoms, which is why the
#     np=6 run (whose factorizations include P=3 and P=6 against n=5 and n=10)
#     is the one asserted.
#     SIGNATURE, AND WHY IT WIDENED WITH O1. Before the tight regions the
#     mis-derived leaf usually stayed INSIDE the loose margin-expanded producer
#     region, so the control surfaced as a delivered-payload mismatch
#     ("FAIL [rank"). Tight regions are barely wider than the slab, so the leaf
#     a strayed atom is mis-binned into now falls OUTSIDE the region and the D4
#     stray-escape guard aborts FIRST. Both outcomes are this control detecting
#     the injected bug -- the second one detects it earlier and more loudly --
#     so the accepted signature is either.
#   RBDMK_RED_NO_MARGIN  the excursion forced to 0, so an atom 1.5 leaf widths
#     outside its slab lands in a leaf the rank's producer region does not
#     contain and the D4 stray-escape guard must MPI_Abort. (The name predates
#     O1; the quantity it zeroes is now the excursion, not an integer margin.)
#
# The T2 (upward) controls act on the GATE's reference instead, because what has
# to be shown to have teeth there is the per-level comparison itself:
#
#   RBDMK_UP_RED_BLOCK_SHIFT  the reference reads the wrong BLOCK of the
#     multichannel carry (l+1 instead of l). If the gate passed with it, the gate
#     would not be pinning which level's coefficients ended up in Q(l) -- exactly
#     the layout bug the level-ascending carry is designed to exclude.
#   RBDMK_UP_RED_ANCESTOR  the reference sums each leaf into the wrong ancestor
#     (one level too fine). If the gate passed with it, it would not be pinning
#     the tree routing.
#
# ...and one that acts on the PRODUCTION side, so the pair is not two statements
# about the reference alone:
#
#   RBDMK_UP_RED_CARRY_END  upward() truncates the child's carry at the WRONG END
#     (it reads the last cw slots instead of the first cw, i.e. blocks 1..plev+1
#     where blocks 0..plev belong). Same length, same in-bounds read, same message
#     counts -- only the level identity of the coefficients is wrong. It is the
#     mirror image of RBDMK_UP_RED_BLOCK_SHIFT: that one makes the REFERENCE read
#     the wrong block, this one makes the IMPLEMENTATION send it, and both must
#     fail the same per-level comparison. Cannot fire at nlev == 1 (one block, no
#     upward pass), which is why the assertion is over the whole matrix at np=6
#     and not per case.
#
# The T3 (lateral) controls act on the IMPLEMENTATION, and each is aimed at one
# layer of the three-layer gate:
#
#   RBDMK_RED_LAT_DEDUP      records are merged by wrapped source id and the wrap
#     shift rides on the SOURCE (first writer wins) instead of on the record. Must
#     fail the duplicate-wrap layer (where one target reaches one source through
#     two shifts) AND the production-pad oracle at the seam (where two targets
#     reach one source through different shifts).
#   RBDMK_RED_LAT_NOTWIST    the twist is skipped on wrapped records. Only the
#     production-pad oracle can catch this, because only production's kappa is
#     incommensurate with the box -- which is why that layer asserts |tw-1| > 0.1.
#   RBDMK_RED_LAT_SHIFTSIGN  the wrap shift is negated before it indexes tw, i.e.
#     a low wrap is charged the high image's phase. Must fail the oracle; it is the
#     exact coin-flip the oracle exists to arbitrate.
#
# The T4 (downward / scatter) controls act on the IMPLEMENTATION, one per layer:
#
#   RBDMK_RED_DOWN_WRONG_ANC     the child copies its parent's J one block short
#     and appends its own I OVER the parent's deepest block -- the off-by-one
#     ancestor the level-ascending concat layout exists to make impossible. Only
#     the identity layer's literal ancestor walk can see it: the mirror and value
#     layers compare the payload against the owner's own J, which is wrong the
#     same way on both sides.
#   RBDMK_RED_DOWN_STALE_MIRROR  scatter_leaves scatters along the PREVIOUS step's
#     mirror lists (what "skip the per-step reset" would produce). Must fail the
#     mirror layer's SECOND step, where the moved atoms make last step's consumer
#     set the wrong one -- and it does, with leaves RECEIVED BUT NOT INJECTED,
#     which no static superset check would have caught.
#
# The MARGIN MARCH control (D1) acts on the T5 pipeline gate:
#
#   RBDMK_RED_MARGIN_NO_REINIT   run_excursion_march init's both channels ONCE, against
#     the FIRST schedule, and keeps using them across every set_margin() rebuild --
#     the "I rebuilt the schedule and forgot the channels" bug. Must abort with the
#     comm layer's stale-schedule message, which is ALSO what proves the march
#     really rebuilds: a march whose coverage never escaped its built region
#     would leave this control silent and the gate vacuous.

# run_red FLAG TEST SIGNATURE-REGEX
run_red() {
  local flag="$1" test="$2" pat="$3" extra_arg="${4:-}"
  local tag="$flag"
  [ -n "$extra_arg" ] && tag="$flag$extra_arg"
  echo "=== RED: -D$flag${extra_arg:+ $extra_arg} (must FAIL at np=6 with /$pat/) ==="
  if ! build_mpi "-D$flag" "$test" "$OUT/red.$tag.bin" 2>"$OUT/red.$tag.build"; then
    echo "  BUILD-FAIL"; cat "$OUT/red.$tag.build"; return 1
  fi
  # RED_ENV: optional `VAR=VAL ...` the caller sets for controls whose assertion
  # only exists when a feature is switched on at RUN time (D15b's per-peer
  # block). Cleared by the caller after use -- a leaked RED_ENV would silently
  # change the conditions of every later control.
  if env ${RED_ENV:-} mpirun --oversubscribe -n 6 "$OUT/red.$tag.bin" $extra_arg \
      >"$OUT/red.$tag.log" 2>&1; then
    echo "  NOT FIRED: -D$flag exited 0 at np=6. ANOMALY -- the control is decorative."
    return 1
  fi
  if ! grep -qE "$pat" "$OUT/red.$tag.log"; then
    echo "  WRONG SIGNATURE: -D$flag failed at np=6, but not with /$pat/. A nonzero exit"
    echo "  alone proves nothing -- it could be a crash or an unrelated guard. Last lines:"
    tail -8 "$OUT/red.$tag.log" | sed 's/^/    /'
    return 1
  fi
  echo "  FIRED at np=6 with the required signature:"
  grep -m3 -E "$pat" "$OUT/red.$tag.log" | sed 's/^/    /'
  return 0
}

# ---- Task 1 microbenchmark (sec17): a bench VERB, not a per-run gate --------
# bench_leafiface.cpp needs no demo source (srcs_for's default case already
# gives it $MPI_SRC, the same list test_treereduce.cpp uses, because it links
# RbdmkNear only to read RbdmkNear::head_size() -- see that file's header).
# `leafbench` is cheap correctness-only (--verify, no timing loop) and safe to
# run at any np in NP_LADDER: producers/leaf values that do not divide np are
# skipped by the binary itself (printed, not fatal), so a prime np such as 7
# just verifies fewer producer configurations rather than failing.
# `leafbench-sweep` is the actual timed sec17 sweep (the BEFORE table); it is
# deliberately NOT part of `all` -- it takes materially longer than a gate and
# its output is a CSV + attribution report for a human, not a pass/fail.
run_leafbench_verify() {
  echo "=== bench_leafiface --verify ==="
  build_mpi "" bench_leafiface.cpp "$OUT/bench_leafiface.bin"
  for np in $NP_LADDER; do
    echo "--- bench_leafiface --verify np=$np ---"
    mpirun --oversubscribe -n "$np" "$OUT/bench_leafiface.bin" --verify
  done
}

run_leafbench_sweep() {
  local np="${1:-$(nproc)}"
  echo "=== bench_leafiface sec17 sweep (np=$np) ==="
  build_mpi "" bench_leafiface.cpp "$OUT/bench_leafiface.bin"
  local csv="$OUT/leafiface_np${np}.csv"
  mpirun --oversubscribe -n "$np" "$OUT/bench_leafiface.bin" --csv "$csv"
  echo "CSV: $csv"
  if command -v python3 >/dev/null 2>&1; then
    python3 parse_leafiface.py "$csv"
  else
    echo "python3 not found; skipping the attribution summary (parse_leafiface.py $csv)"
  fi
}

# ---- structural gate: NO COLLECTIVE ON THE PER-STEP LEAF PATH (O2, brief 11) --
# The claim after Task 3 is that the pre-existing excursion Allreduce is the ONLY
# per-step collective in the leaf interface. That is a property of the SOURCE and
# exactly the kind a later patch reintroduces by accident -- an Allreduce added
# "just for a check" inside reduce_leaves is invisible to every correctness gate
# and costs the whole optimization. It does not replace test_treeleaf.cpp's
# runtime one-envelope-per-edge assertion: that one catches an extra
# point-to-point message, this one catches a collective, and both are cheap.
check_no_collectives() {
  echo "=== structural: no MPI collective on the per-step leaf path (leaf stages + relay) ==="
  # [CF-8] The relay is on that path now (tree_scatter node drives its
  # begin/flush/deliver/finish every step), so it is scanned too -- every
  # collective it makes must be inside set_epoch().
  python3 check_leaf_collectives.py "$SRC/rbdmk_tree_comm.cpp" "$SRC/rbdmk_noderelay.cpp"
}

run_reds() {
  local rc=0
  run_red RBDMK_RED_SUBLO_BIN test_treereduce.cpp 'FAIL \[rank|STRAY ESCAPE' || rc=1
  run_red RBDMK_RED_NO_MARGIN test_treereduce.cpp 'STRAY ESCAPE' || rc=1
  run_red RBDMK_UP_RED_BLOCK_SHIFT test_treeup.cpp \
      'deviates .* from the literal descendant-leaf sum' || rc=1
  run_red RBDMK_UP_RED_ANCESTOR test_treeup.cpp \
      'deviates .* from the literal descendant-leaf sum' || rc=1
  run_red RBDMK_UP_RED_CARRY_END test_treeup.cpp \
      'deviates .* from the literal descendant-leaf sum' || rc=1
  run_red RBDMK_RED_LAT_DEDUP test_treelat.cpp \
      'from the PRODUCTION E-grid path|merged across wrap images|expected 27 per target' || rc=1
  run_red RBDMK_RED_LAT_NOTWIST test_treelat.cpp 'from the PRODUCTION E-grid path' || rc=1
  run_red RBDMK_RED_LAT_SHIFTSIGN test_treelat.cpp 'from the PRODUCTION E-grid path' || rc=1
  # ---- D15 lateral-timeline control [plans/lateral.md Step 1] --------------
  # RED-LAT-TL-METADROP: the per-request identity list (tl_meta_) loses its
  # first receive entry, so it and req_ go out of step by one and every
  # MPI_Waitsome index after that point resolves to the WRONG peer. The
  # observer's own divergence refusal is the only thing between that and a
  # timeline that silently attributes arrivals to peers they did not come from
  # -- a wrong measurement, which on this brief would be worse than no
  # measurement, since the go/no-go for O2I.md is read off exactly these
  # numbers. Fires at the (T3e) gate, which runs at every T3a case.
  run_red RBDMK_RED_LAT_TL_METADROP test_treelat.cpp \
      'identity list and req_ have diverged' || rc=1
  # D15b. The per-peer assertion block in (T3e) is reachable ONLY when per-peer
  # recording is on, so this control has to switch it on -- otherwise the RED
  # would "not fire" for the trivial reason that the code under test never ran,
  # and would be indistinguishable from a broken control.
  RED_ENV="RBDMK_TREE_LAT_PEER_CSV=$OUT/red.peer.csv" \
    run_red RBDMK_RED_LAT_PEER_NOID test_treelat.cpp \
      'per-peer row with peer < 0' || rc=1
  # ---- D5/M3 node-lateral controls [tree-comm-opt Task 5] ------------------
  # RED-NODE-LATERAL: the [C4] dedup domain collapsed from (source rank ->
  # destination NODE) to (source rank), i.e. a Q block wanted by targets on two
  # DIFFERENT nodes is staged for the first node only -- with the second node's
  # section references stripped to match, so the SOURCE side stays self-consistent
  # and the failure is only knowable at the CONSUMER. It must fire at the
  # consumer's BLOCK-PRESENCE gate. (The ref-KEPT variant of the same bug is
  # already covered by the relay's own DANGLING REF gate, Task 3.)
  run_red RBDMK_RED_NODE_LAT_DEDUP test_treelat.cpp 'BLOCK-PRESENCE' || rc=1
  # [CF-2] for the lateral bypass: skip the same-node drain inside the phase
  # window. The caller's own live-direct-request assert is the only thing between
  # a leaked bypass request and the NEXT LEVEL's epoch-static receive matching.
  run_red RBDMK_RED_NODE_LAT_NODRAIN test_treelat.cpp 'BYPASS left live MPI request' || rc=1
  # The FAIL-FIRST for the build-time union-vs-census cross-check [review fix 5a]:
  # one id dropped from a per-destination-node union, consistently (the union and
  # its count shrink together), so the ONLY thing that can see it is the
  # independent §19 census computation. Without this RED that gate was ungated.
  run_red RBDMK_RED_NODE_LAT_CENSUS test_treelat.cpp \
      'the per-destination-node id UNIONS total' || rc=1
  run_red RBDMK_RED_DOWN_WRONG_ANC test_treedown.cpp \
      'deviates from the literal serial ancestor walk' || rc=1
  run_red RBDMK_RED_DOWN_STALE_MIRROR test_treedown.cpp \
      'step2: the scattered leaf set is not the injected set' || rc=1
  run_red RBDMK_RED_MARGIN_NO_REINIT test_treepipe.cpp \
      'the schedule was rebuilt after init' || rc=1
  # ---- O2 controls (Task 3). All target test_treeleaf.cpp, which is built with
  # the mirror gate and the allocation audit on (defs_for above) -- so RED-C's
  # signature is the mirror gate's own message and RED-FASTPATH_ALLOC's is the
  # audit's. A control whose gate is compiled out is decorative.
  #
  #   RBDMK_RED_OMIT_NEW_LEAF (RED-B) and RBDMK_RED_STALE_MEMBERSHIP (RED-D)
  #     share a signature, and that is not sloppiness: both are membership
  #     failures and the gate that catches them is the same per-step set
  #     comparison. B makes the recorded set too SMALL (a newly touched leaf
  #     never reaches its owner) and D makes it too LARGE and stale (a layout
  #     that stopped tracking the atoms). The signature's job is to reject a
  #     crash or an unrelated guard, and it does that for both.
  #   RBDMK_RED_SEAM_WRAP (RED-G) accepts three signatures because a wrongly
  #     wrapped subscription is caught by whichever structural guard the routed
  #     id reaches first -- the send-schedule lookup, the per-edge region bound,
  #     or the receiver's region check. All three are this control detecting the
  #     injected bug; which one fires depends on the rank grid.
  run_red RBDMK_RED_OMIT_NEW_LEAF test_treeleaf.cpp \
      'the reduce membership did not follow' || rc=1
  run_red RBDMK_RED_SC_OMIT_CONSUMER test_treeleaf.cpp 'MIRROR BROKEN' || rc=1
  run_red RBDMK_RED_STALE_MEMBERSHIP test_treeleaf.cpp \
      'the reduce membership did not follow' || rc=1
  run_red RBDMK_RED_PACK_ORDER test_treeleaf.cpp 'did not sum in the cached order' || rc=1
  run_red RBDMK_RED_SEAM_WRAP test_treeleaf.cpp \
      'the schedule and the binning disagree|not in my send schedule|STRAY ESCAPE' || rc=1
  run_red RBDMK_RED_DISCOVERY_SAME test_treeleaf.cpp 'DISCOVERY VIOLATION' || rc=1
  run_red RBDMK_RED_FASTPATH_ALLOC test_treeleaf.cpp 'FAST-PATH ALLOCATION' || rc=1
  # ---- O3 controls (Task 4), both on the FUSED half of test_treeleaf's matrix.
  #
  #   RBDMK_RED_FUSE_SWAP (RED-F) is THE control for the fused packet. The
  #     sender writes each channel's blocks into the OTHER channel's region;
  #     every count, every id, every opcode and the total envelope length are
  #     unchanged, so nothing structural can see it and only a per-block value
  #     comparison on each channel can. Its signature is the FP32 channel's
  #     value message specifically, not the shared one, so it cannot be
  #     confused with RED-E's swapped block pair.
  #   RBDMK_RED_FUSE_DIVERGE is the control for the ONE-LAYOUT premise: the two
  #     channels are made to touch different leaf sets. A fused packet carries
  #     one id list for both, so a divergence would deliver one channel's blocks
  #     under the other's ids -- with every length still adding up. The
  #     transport's touched-set check must abort.
  run_red RBDMK_RED_FUSE_SWAP test_treeleaf.cpp \
      'fused packet delivered the wrong bytes to this channel' || rc=1
  run_red RBDMK_RED_FUSE_DIVERGE test_treeleaf.cpp 'FUSED CHANNEL DIVERGENCE' || rc=1
  # ---- tree-comm-opt Task 1 controls (test_treenode.cpp) -------------------
  #   RBDMK_RED_NODEMAP_HASH   the D6 exhaustive pairwise lane-agreement gate's
  #     OWN independent reference implementation (not production) has one hash
  #     constant perturbed, simulating two disagreeing evaluators of the same
  #     formula. NOT every triple fails -- K_eff==1 triples (K=1, or any node
  #     of size 1) trivially agree regardless of the perturbed constant -- but
  #     ~20% of the 1152 checked triples do (measured), an unmissable signal.
  #   RBDMK_RED_LOCALITY_SUM   the D11 accounting gate: the leaf-reduce send
  #     site (classify_send()'s own documented target) stops classifying, so
  #     msgs_local+msgs_intra+msgs_inter < msgs on the inject phase.
  #   RBDMK_RED_LOCALITY_SUM_EDGES  [F2] the SIBLING RED: the upward recv
  #     site's edges classification alone stops (msgs/bytes stay correct),
  #     so it is the edges_intra+edges_inter==edges_remote assertion that
  #     must fire, not the pre-existing msgs one.
  #   RBDMK_RED_MATRIX_SUM  [tree-comm-opt Task 2, D14/C22] the node-pair
  #     matrix's [C22] accounting gate: classify_recv()'s recv-side matrix
  #     accumulation is disabled EVERYWHERE while msgs_inter_recv/
  #     bytes_inter_recv (and the send-side matrix) stay correct, so
  #     rbdmk_tree_report_node_matrix()'s send==recv conservation check
  #     must abort with "NODE MATRIX ACCOUNTING FATAL".
  run_red RBDMK_RED_NODEMAP_HASH test_treenode.cpp 'DISAGREEMENT' || rc=1
  run_red RBDMK_RED_LOCALITY_SUM test_treenode.cpp 'LOCALITY ACCOUNTING FATAL' || rc=1
  run_red RBDMK_RED_LOCALITY_SUM_EDGES test_treenode.cpp 'LOCALITY ACCOUNTING FATAL.*edges' || rc=1
  run_red RBDMK_RED_MATRIX_SUM test_treenode.cpp 'NODE MATRIX ACCOUNTING FATAL' || rc=1
  # ---- tree-comm-opt Task 3 controls (RbdmkNodeRelay, test_treenode.cpp) ----
  # All three are FAIL-FIRST and all three are WATCHDOGGED [C3] -- the binary is
  # built with -DRBDMK_RELAY_WATCHDOG (defs_for above), so a hang-shaped
  # injection aborts within RBDMK_RELAY_WATCHDOG_S naming the stage that starved
  # instead of hanging until GATE_TIMEOUT. An ORDINARY COMPLETION under any of
  # these flags is a TEST FAILURE, which run_red already enforces.
  #
  #   RBDMK_RED_NODE_DROP        one trunk (Stage T) send is suppressed. Every
  #     registered MPI edge owes exactly ONE packet per phase (EMPTY included)
  #     because the receive graph is a pure function of the EPOCH [R1], so the
  #     peer node's deputy has a receive posted that can never complete: the
  #     watchdog must fire on a T-recv (and, downstream, on the consumers'
  #     D-recv) rather than the job completing.
  #   RBDMK_RED_NODE_DISTRIBUTE  a deputy drops ONE section from one consumer's
  #     Stage-D packet while the packet header keeps the obligation count it
  #     computed while routing. The consumer's section-count gate must fire --
  #     the count is on the wire precisely so a dropped forward is caught at
  #     the consumer instead of surfacing later as a missing block.
  #   RBDMK_RED_LOCALITY         the relay's OUT-edge destination-node
  #     classification uses the forbidden `grank / ppn` shortcut instead of the
  #     NodeMap. Under an evenly-dividing BLOCK layout that shortcut AGREES
  #     with node_of() and the RED would be silent, so this one runs
  #     --redlocality: ONE strided-layout epoch build, where D7 step 4's
  #     two-sided trunk signature check must fire. The extra_arg also gives the
  #     firing unambiguous attribution (nothing else in the binary runs).
  run_red RBDMK_RED_NODE_DROP test_treenode.cpp \
      'RELAY WATCHDOG FATAL \[(T|D)-recv\]' || rc=1
  run_red RBDMK_RED_NODE_DISTRIBUTE test_treenode.cpp 'RELAY SECTION COUNT FATAL' || rc=1
  run_red RBDMK_RED_LOCALITY test_treenode.cpp 'RELAY EPOCH SIGNATURE FATAL' --redlocality || rc=1
  # ---- Task 2 review fix #4: prove the REDs above fire THROUGH the
  # RELOCATED (fused) call site, not just through Section C/E's pre-existing
  # UNFUSED fixtures. The two run_red calls just above already build+run the
  # FULL default sequence, where test_locality_accounting() (Section C) runs
  # first and its own abort masks whether test_fused_locality_and_matrix_
  # accounting() (Section G) would independently fire too -- a fused call
  # site could be entirely dead code and this would not tell us. --fusedredonly
  # runs ONLY Section G, so the FATAL (if any) can only have come from its
  # "fused inject"/"fused scatter"/"fused test matrix" labels (chosen to be
  # grep-distinguishable from Section C/E's plain "inject"/"scatter"/"test
  # matrix"), which is exactly what rbdmk.cpp's tree_stats_report() calls in
  # production.
  # ---- tree-comm-opt Task 4: the fail-first proofs for CF-2/CF-3/CF-4 -------
  # Task 4 shipped three guards with no control at all -- they were "closed" in
  # the sense that the code was there, which is exactly the standard this
  # project's REDs exist to raise. Each of these deliberately violates one of
  # them, in node mode (Section N is where the leaf transport runs the relay), and
  # must abort with that guard's own message:
  #
  #   RBDMK_RED_NODE_NODRAIN     [CF-2] skip the same-node BYPASS send drain.
  #     D4's bypass ordering makes that traffic part of the same phase, and the
  #     relay cannot enforce it (it never sees the traffic), so the caller's own
  #     live-direct-request assert is the only thing between a leaked bypass
  #     request and the next phase's epoch-static receive matching.
  #   RBDMK_RED_NODE_OVERSTAGE   [CF-3] stage one edge's section TWICE against a
  #     registered max_sections of 1. The point of the per-edge bound check is
  #     that the abort names the CULPRIT EDGE instead of a packet capacity three
  #     hops downstream, so the signature is the per-edge one.
  #   RBDMK_RED_RELAY_PACKSLIP   [CF-4] corrupt one word of this rank's packed
  #     epoch registration after packing it. The D7 step-3 Allgatherv was the one
  #     place in the epoch build where a writer and a reader of the same bytes
  #     were never cross-checked; the round-trip comparison closed that, and this
  #     is what proves the comparison is not decorative.
  run_red RBDMK_RED_NODE_NODRAIN test_treenode.cpp 'BYPASS left live MPI request' || rc=1
  run_red RBDMK_RED_NODE_OVERSTAGE test_treenode.cpp 'EDGE BOUND FATAL' || rc=1
  run_red RBDMK_RED_RELAY_PACKSLIP test_treenode.cpp 'EPOCH ROUND-TRIP FATAL' || rc=1
  run_red RBDMK_RED_LOCALITY_SUM test_treenode.cpp \
    'LOCALITY ACCOUNTING FATAL \[fused (inject|scatter)' --fusedredonly || rc=1
  run_red RBDMK_RED_MATRIX_SUM test_treenode.cpp \
    'NODE MATRIX ACCOUNTING FATAL \[fused test matrix' --fusedredonly || rc=1
  return $rc
}

case "${1:-all}" in
  geom)
    echo "=== test_treegeom (serial) ==="
    build_serial geom
    run_serial geom
    ;;
  inject)
    echo "=== test_treeinject (serial) ==="
    build_serial inject
    run_serial inject
    ;;
  reduce)
    run_mpi_tests test_treereduce.cpp
    ;;
  up)
    run_mpi_tests test_treeup.cpp
    ;;
  lat)
    run_mpi_tests test_treelat.cpp
    ;;
  down)
    run_mpi_tests test_treedown.cpp
    ;;
  pipe)
    run_mpi_tests test_treepipe.cpp
    ;;
  leaf)
    run_mpi_tests test_treeleaf.cpp
    ;;
  node)
    run_mpi_tests test_treenode.cpp
    ;;
  red)
    run_reds
    ;;
  nocoll)
    check_no_collectives
    ;;
  leafbench)
    run_leafbench_verify
    ;;
  leafbench-sweep)
    run_leafbench_sweep "${2:-}"
    ;;
  all)
    for t in "${SERIAL_TESTS[@]}"; do
      echo "=== $t (serial) ==="
      build_serial "$t"
      run_serial "$t"
      echo
    done
    check_no_collectives
    echo
    run_mpi_tests
    echo
    run_reds
    ;;
  *)
    echo "unknown target: $1"; exit 2 ;;
esac
