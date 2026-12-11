#!/usr/bin/env bash
# RED-control runner for the static node-owner MPI backend (plan Task 5's table). Builds and runs
# ALL TEN standing -D injections against test_nodecomm.cpp -- the four this task owns (the
# strayed-atom / schedule-expansion machinery: RBDMK_RED_NO_DELTA, RBDMK_RED_NO_WRAP,
# RBDMK_RED_NODE_FROM_OWNER, RBDMK_RED_EAGER_MIGRATE) and the six inherited from Tasks 2-4
# (RBDMK_RED_NO_TWIST, RBDMK_RED_TWIST_SIGN, RBDMK_RED_TWIST_ONE_AXIS, RBDMK_RED_DROP_PRODUCER,
# RBDMK_RED_DROP_CONSUMER, RBDMK_RED_NO_P2, plus RBDMK_RED_ROUTE_TRANSPOSE and RBDMK_RED_RING_SWAP
# from Task 2, hardened in Task 4) -- PLUS two later additions, each against the specific gate its
# own header makes a claim about rather than only against test_nodecomm.cpp's downstream symptom:
# RBDMK_RED_ROUTE_TRANSPOSE/RBDMK_RED_RING_SWAP re-run against test_nodesched.cpp itself (a fix-
# round finding: the claims in that file's header had never been checked by any committed script),
# and RBDMK_RED_NO_SLIVER, which lives in and is checked against test_nodep2.cpp only.
#
# For every flag: build once, run it at every np this script has picked for it, and classify each
# run as either "must fire" (test_nodecomm.cpp must exit non-zero, AND the named configuration's
# FAIL line must carry the SPECIFIC, MEASURED tag(s) this control's documented mechanism produces
# -- not merely SOME assertion) or "must be blind" (a documented structural reason the injection
# cannot be detected at that world size -- test_nodecomm.cpp must exit ZERO there). Any run that
# comes out the OPPOSITE of what it was classified as, OR that fires through the wrong assertion,
# is a runner-level anomaly and makes this script exit 1.
#
# WHY TAGS, NOT JUST EXIT CODE (task-5 fix round). A review of RBDMK_RED_EAGER_MIGRATE disabled
# ONLY that control's intended detector, left the injection active, and reran: the named
# configuration passed cleanly on the intended check but an UNRELATED, pre-existing invariant
# elsewhere in the same configuration still tripped, so the process still exited non-zero and this
# runner (before this fix) still printed FIRED. A nonzero exit is therefore not sufficient evidence
# that a control's documented mechanism is the thing that actually fired -- a control whose real
# detector silently regressed could hide behind an unrelated assertion indefinitely. test_nodecomm.cpp
# now tags every assertion (CHECK_TAG, near the top of that file) and folds the tag set that fired
# into each configuration's summary line ("| tags:X,Y,Z"); this script reads the NAMED configuration's
# own tag set (the first "FAIL np=" line of the run) and requires ALL of the tags listed for that
# check to be present there. Missing the expected tag is reported as NOT FIRED even when the process
# exit code is non-zero.
#
# Usage: ./red_nodecomm.sh
set -u
cd "$(dirname "$0")"
SRC=../../src/KSPACE
CXX="${MPICXX:-mpicxx} -std=c++17 -O2 -DRBDMK_WIRE_FP64 -I$SRC -I../../src"
BIN=/tmp/red_nodecomm
OVERALL_RC=0

printf '%s\n' "=== red_nodecomm.sh: sanity build (no RED flag) ==="
if ! $CXX test_nodecomm.cpp "$SRC/rbdmk_nodeown.cpp" "$SRC/rbdmk_nodecomm.cpp" \
       -o "$BIN.clean.bin" 2>/tmp/red_nodecomm_build.log; then
  echo "BUILD-FAIL (clean, no flag) -- cannot even build the baseline, aborting"
  cat /tmp/red_nodecomm_build.log
  exit 1
fi
if ! mpirun --oversubscribe -n 2 "$BIN.clean.bin" >/tmp/red_nodecomm_clean.log 2>&1; then
  echo "SANITY-FAIL: the clean (no-flag) build does not pass at np=2 -- something is broken that"
  echo "  is NOT one of the ten RED controls; every result below is meaningless until this is"
  echo "  fixed. Log:"
  tail -40 /tmp/red_nodecomm_clean.log
  exit 1
fi
echo "sanity OK: clean build passes at np=2"
echo

build() {
  local flag="$1"
  $CXX "-D$flag" test_nodecomm.cpp "$SRC/rbdmk_nodeown.cpp" "$SRC/rbdmk_nodecomm.cpp" \
       -o "$BIN.$flag.bin" 2>/tmp/red_nodecomm_build.log
}

# Extracts the "tags:..." field from a single log line (the named configuration's own FAIL line),
# and prints one tag per line -- empty output if the line has no tags field or is empty.
tags_of_line() {
  printf '%s\n' "$1" | grep -o 'tags:[A-Za-z0-9_,-]*' | sed 's/tags://' | tr ',' '\n' | grep -v '^-\?$'
}

# Runs the binary for `flag` at world size `np`, classifies the run as FIRE or BLIND per `mode`,
# and for `fire` requires EVERY tag in the '+'-separated `tags` list to appear on the NAMED
# configuration's own FAIL line (the first one in the log) -- not merely somewhere in the run.
# `reason` is the structural condition text (blind spot, or why this tag is expected).
check() {
  local flag="$1" np="$2" mode="$3" tags="$4" reason="$5"
  local log="/tmp/red_nodecomm_run.$flag.$np.log"
  mpirun --oversubscribe -n "$np" "$BIN.$flag.bin" >"$log" 2>&1
  local rc=$?
  local cfgline
  cfgline=$(grep -m1 '^FAIL np=' "$log")
  local summary
  summary=$(grep -m1 'configurations,' "$log")
  local nfail ntotal
  nfail=$(grep -c '^FAIL np=' "$log")
  ntotal=$(sed -n 's/.*, \([0-9]*\) configurations,.*/\1/p' "$log" | head -1)

  if [ "$mode" = "fire" ]; then
    if [ "$rc" -eq 0 ]; then
      printf '  NOT FIRED np=%-3s -- EXPECTED this control to fire here (%s). ANOMALY.\n' "$np" "$reason"
      OVERALL_RC=1
      return
    fi
    # Every '+'-separated required tag must appear among the NAMED configuration's own tags --
    # the exact thing the review's experiment showed a bare nonzero-exit check cannot guarantee.
    local named_tags missing="" want
    named_tags=$(tags_of_line "$cfgline")
    IFS='+' read -ra want <<< "$tags"
    for t in "${want[@]}"; do
      if ! printf '%s\n' "$named_tags" | grep -qx "$t"; then
        missing="$missing $t"
      fi
    done
    if [ -z "$missing" ]; then
      printf '  FIRED    np=%-3s tag(s) %s confirmed on named config (%s/%s configurations detected it)\n' \
             "$np" "$tags" "$nfail" "${ntotal:-?}"
      printf '           %s\n' "${cfgline:-<no per-config FAIL line found>}"
      [ -n "$summary" ] && printf '           %s\n' "$summary"
    else
      printf '  NOT FIRED np=%-3s -- process exited non-zero but the expected tag(s)%s were NOT on\n' "$np" "$missing"
      printf '           the named configuration (only:%s). Its documented mechanism did not fire;\n' \
             "$(printf '%s' "$named_tags" | tr '\n' ' ')"
      printf '           something ELSE in this configuration did. ANOMALY. %s\n' "${cfgline:-}"
      OVERALL_RC=1
    fi
  else
    if [ "$rc" -eq 0 ]; then
      printf '  BLIND    np=%-3s (documented: %s)\n' "$np" "$reason"
    else
      printf '  UNEXPECTED FIRE np=%-3s -- documented as BLIND (%s) but it fired. ANOMALY -- either\n' "$np" "$reason"
      printf '           the blind-spot documentation is wrong, or this control regressed. %s\n' "${cfgline:-}"
      OVERALL_RC=1
    fi
  fi
}

# flag | build-once | list of "np:mode:tags:reason" checks. `tags` is "-" for blind rows (unused)
# or one-or-more '+'-joined tag tokens for fire rows, MEASURED against a real run, not guessed --
# see docs/superpowers/reports/2026-08-06-pdmk-nodeowner-step12.md Sec4 for the measurement each
# of these came from (the ten-row RED matrix), or just re-run this script -- every number below is
# re-measured on every invocation, not carried over from an earlier run.
run_flag() {
  local flag="$1"; shift
  printf '=== %s ===\n' "$flag"
  if ! build "$flag"; then
    echo "  BUILD-FAIL"
    cat /tmp/red_nodecomm_build.log
    OVERALL_RC=1
    echo
    return
  fi
  for spec in "$@"; do
    local np="${spec%%:*}"; local rest1="${spec#*:}"
    local mode="${rest1%%:*}"; local rest2="${rest1#*:}"
    local tags="${rest2%%:*}"; local reason="${rest2#*:}"
    check "$flag" "$np" "$mode" "$tags" "$reason"
  done
  echo
}

# ---- the four controls this task owns -------------------------------------------------------
run_flag RBDMK_RED_NO_DELTA \
  "1:blind:-:every axis has nproc==1 at np=1 -- the whole-axis touch case dominates and there is no interior boundary to zero the excursion against" \
  "2:fire:TOUCH_MISS:an axis with nproc>=2 has an interior processor boundary; the 'interior' strayed-atom class crosses it by less than the true max_excursion, so the producing rank's un-expanded touch set misses the node -- a touch-index miss"

run_flag RBDMK_RED_NO_WRAP \
  "1:blind:-:every axis has nproc==1 at np=1 -- the whole-axis touch case dominates and there is no periodic seam a wrap step is needed for" \
  "2:fire:TOUCH_MISS:an axis with nproc>=2 has a rank at the seam; a seam1/seam2/seam3 crossing needs that rank's WRAPPED touch of the opposite end -- also a touch-index miss. MEASURED NARROW EXCEPTION (not 36/36 configs): pg=2x1x1, nroot=3,4,7 L0 (unif and skew) both pass -- axis 0 has n0=3, and 2*max_excursion + a rank's own interval width already reaches or exceeds L0 there, so rbdmk_build_touch's PRE-EXISTING whole-axis special case (unaffected by this injection) fires on every axis of that one geometry"

run_flag RBDMK_RED_NODE_FROM_OWNER \
  "1:blind:-:at np=1 the sole rank's owner block already spans the whole axis on every axis, so clamping into it is a no-op" \
  "2:fire:Q:np>=2 gives some rank an owner block that is a proper subset of an axis; a strayed atom crossing out of it is clamped back in, wrongly -- the true node's Q comes out short and the clamped node's Q gets an unearned extra"

run_flag RBDMK_RED_EAGER_MIGRATE \
  "1:blind:-:at np=1 rank-of-position is the constant function (there is only one rank), so the eager decision never disagrees with a.owner_rank and the claims decision is unchanged" \
  "2:fire:Q+CLAIM_PARTITION:np>=2 gives interior/seam crossings whose current-position rank differs from a.owner_rank; the faithful model (task-5 fix round) then has NEITHER rank produce the atom, so its contribution is dropped -- observable both as a genuine Q divergence and as CLAIM_PARTITION, the realised-delivery-partition check, catching the same dropped atom independently"

# ---- the six inherited controls, re-checked through this runner -----------------------------
run_flag RBDMK_RED_DROP_PRODUCER \
  "1:blind:-:at np=1 there is only the self route; DROP_PRODUCER acts on the first NON-SELF route" \
  "2:fire:Q:np>=2 gives every configuration a non-self route (remote_produced > 0 is asserted whenever np>1); Q breaks first and everything downstream of it"

run_flag RBDMK_RED_DROP_CONSUMER \
  "1:blind:-:at np=1 there is only the self route; DROP_CONSUMER acts on the first NON-SELF route" \
  "2:fire:Iin:np>=2 gives every configuration a non-self route touching an owned node; Q, Qc and the owned-node I stay correct (a localising signature) and only incoming() (Iin) breaks"

run_flag RBDMK_RED_NO_P2 \
  "1:fire:Qc:the periodic wrap is a ghost fill even at np=1, so p2() has work to skip on every world size -- a ghost-fill signature (Qc breaks, Q does not)"

run_flag RBDMK_RED_NO_TWIST \
  "1:fire:Qc:every seam crossing has a nonzero twist at np=1 already (the reference's twist-sensitivity floor is asserted > 1e-3 every configuration) -- same ghost-fill signature as NO_P2"

run_flag RBDMK_RED_TWIST_SIGN \
  "1:fire:Qc:same as NO_TWIST -- the conjugated phase is visible on any seam crossing, present at np=1"

run_flag RBDMK_RED_TWIST_ONE_AXIS \
  "1:fire:Qc:the corner (seam3) class exercises all three axes at once at np=1 already, so axis 2's dropped twist is visible there"

run_flag RBDMK_RED_ROUTE_TRANSPOSE \
  "1:blind:-:np=1 has procgrid=1x1x1 everywhere, so pg[1]==1 on the only grid -- the injected index's difference (pg[1]-1)*(oc1-oc0)*pg[2] is identically zero" \
  "2:fire:INIT_THREW:np=2's sweep includes grids with pg[1]>1 (e.g. 1x2x1), where the transposed peer index is generically wrong and RbdmkNodeComm::init's self-route length check throws before any P1/P2/P3 code runs -- caught by the try/catch + Allreduce machinery, not a crash"

run_flag RBDMK_RED_RING_SWAP \
  "1:blind:-:np=1 has one active owner block on every axis (m==1); ax_self takes the periodic wrap as a local copy and never reaches the ring-neighbour swap at all" \
  "2:blind:-:every grid at np=2 has every axis at m<=2 active blocks; the swap prev_pos<->next_pos is the identity whenever m==2" \
  "8:fire:Qc:np=8's sweep includes grids with an axis of >=3 active blocks (e.g. 1x1x8, 4x2x1); a ghost-fill signature (the wrong ring neighbour delivers the wrong ghost). DOCUMENTED BLIND GRID WITHIN THIS RUN: 2x2x2, where every axis still has m==2"

# ---- RBDMK_RED_ROUTE_TRANSPOSE / RBDMK_RED_RING_SWAP AGAINST test_nodesched.cpp ITSELF --------
# The two run_flag blocks above only ever build these injections into test_nodecomm.cpp and check
# their DOWNSTREAM MPI symptom (Qc / INIT_THREW). But both flags are compiled into the SAME
# rbdmk_nodeown.cpp function (RbdmkNodeSchedule::build) that test_nodesched.cpp's own header
# documents specific failure counts for -- "IT USED TO SEGFAULT..." / "route symmetry ... fails
# throughout" for TRANSPOSE, "this file's four active-ring/seam configurations still fail" for
# RING_SWAP -- and nothing committed had ever re-run test_nodesched.cpp under either flag to check
# those specific claims. test_nodesched.cpp is SERIAL (run_tests.sh, g++, no MPI, no -DRBDMK_WIRE_
# FP64), so it needs its own tiny builder rather than reusing $CXX/build() above.
NODESCHED_CXX="${CXX:-g++} -std=c++17 -O2 -I$SRC -I../../src"
check_nodesched() {
  local flag="$1" want_fail="$2" reason="$3"
  local bin="/tmp/red_nodesched.$flag.bin"
  local blog="/tmp/red_nodesched_build.$flag.log"
  local log="/tmp/red_nodesched_run.$flag.log"
  if ! $NODESCHED_CXX "-D$flag" test_nodesched.cpp "$SRC/math_pswf.cpp" "$SRC/rbdmk_kernels.cpp" \
         "$SRC/rbdmk_tree.cpp" "$SRC/rbdmk_far.cpp" "$SRC/rbdmk_near.cpp" "$SRC/rbdmk_nodeown.cpp" \
         -o "$bin" 2>"$blog"; then
    echo "  BUILD-FAIL ($flag, test_nodesched.cpp)"
    cat "$blog"
    OVERALL_RC=1
    return
  fi
  "$bin" >"$log" 2>&1
  local rc=$? nfail
  nfail=$(sed -n 's/.*, \([0-9]*\) failures$/\1/p' "$log" | tail -1)
  if [ "$rc" -ne 0 ] && [ -n "$nfail" ] && [ "$nfail" -eq "$want_fail" ]; then
    printf '  FIRED    test_nodesched.cpp under %s: %s failures, rc=%s (%s)\n' "$flag" "$nfail" "$rc" "$reason"
  else
    printf '  NOT FIRED test_nodesched.cpp under %s -- expected exactly %d failures and rc!=0, got %s failures rc=%s. ANOMALY -- see %s\n' \
           "$flag" "$want_fail" "${nfail:-?}" "$rc" "$log"
    OVERALL_RC=1
  fi
}

printf '=== RBDMK_RED_ROUTE_TRANSPOSE (test_nodesched.cpp, serial) ===\n'
check_nodesched RBDMK_RED_ROUTE_TRANSPOSE 19790 \
  "matches this file's own header: route-symmetry configurations fail throughout"
echo
printf '=== RBDMK_RED_RING_SWAP (test_nodesched.cpp, serial) ===\n'
check_nodesched RBDMK_RED_RING_SWAP 92 \
  "matches this file's own header: the four active-ring/seam configurations with nblock()>=3 fail"
echo

# ---- RBDMK_RED_NO_SLIVER AGAINST test_nodep2.cpp -----------------------------------------------
# A standing RED that lived in test_nodep2.cpp (its own end-of-main comment names it explicitly)
# but that no committed script ever ran: it drops the CUT_SLIVER cut style -- the only producer of
# a nontrivial ax_self (nblock(d)==1, nproc[d]>1) -- while leaving the two-sided class-coverage
# capability predicate untouched, so the "nontrivial-ax_self" row's REQUIRED-count-positive check
# fails wherever that predicate says the class should be producible. Its detector is a plain
# CHECK_TRUE on the coverage count (test_nodep2.cpp does not use test_nodecomm.cpp's CHECK_TAG
# machinery), not a per-configuration "FAIL np=..." line, so it needs its own tiny checker instead
# of check()/run_flag() above -- and it lives in test_nodep2.cpp, an MPI gate, unlike the two
# serial checks just above.
check_nodep2_sliver() {
  local np="$1" mode="$2" reason="$3"
  local flag=RBDMK_RED_NO_SLIVER
  local bin="/tmp/red_nodep2.$flag.bin"
  local blog="/tmp/red_nodep2_build.$flag.log"
  local log="/tmp/red_nodep2_run.$flag.$np.log"
  if [ ! -f "$bin" ]; then
    if ! $CXX "-D$flag" test_nodep2.cpp "$SRC/rbdmk_nodeown.cpp" "$SRC/rbdmk_nodecomm.cpp" \
           -o "$bin" 2>"$blog"; then
      echo "  BUILD-FAIL ($flag, test_nodep2.cpp)"
      cat "$blog"
      OVERALL_RC=1
      return
    fi
  fi
  mpirun --oversubscribe -n "$np" "$bin" >"$log" 2>&1
  local rc=$?
  local covline
  covline=$(grep -m1 'nontrivial-ax_self' "$log")
  if [ "$mode" = "fire" ]; then
    if [ "$rc" -ne 0 ] && printf '%s' "$covline" | grep -q '   0 /.*(required > 0)'; then
      printf '  FIRED    np=%-3s nontrivial-ax_self coverage driven to 0 while still required (%s)\n' "$np" "$reason"
      printf '           %s\n' "$covline"
    else
      printf '  NOT FIRED np=%-3s -- EXPECTED this control to fire here (%s). ANOMALY. %s\n' "$np" "$reason" "$covline"
      OVERALL_RC=1
    fi
  else
    if [ "$rc" -eq 0 ]; then
      printf '  BLIND    np=%-3s (documented: %s)\n' "$np" "$reason"
    else
      printf '  UNEXPECTED FIRE np=%-3s -- documented as BLIND (%s) but it fired. ANOMALY. %s\n' "$np" "$reason" "$covline"
      OVERALL_RC=1
    fi
  fi
}

printf '=== RBDMK_RED_NO_SLIVER (test_nodep2.cpp) ===\n'
check_nodep2_sliver 1 blind \
  "no grid at np=1 has pg[0]>=2, so the sliver cut style never runs even without the injection -- the capability predicate already says 'not producible' here regardless of the flag"
check_nodep2_sliver 2 fire \
  "np=2's grids include pg[0]>=2, where the capability predicate says nontrivial-ax_self IS producible, but the injection drops its only producer, driving the count to 0 against a required-positive check"
echo

echo "=== red_nodecomm.sh: done ==="
if [ "$OVERALL_RC" -ne 0 ]; then
  echo "RESULT: FAIL -- at least one RED control did not behave as documented (see ANOMALY lines above)"
else
  echo "RESULT: PASS -- every RED control fired through its documented tag(s) where expected, and stayed blind only where documented"
fi
exit "$OVERALL_RC"
