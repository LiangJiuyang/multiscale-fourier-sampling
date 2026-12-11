#!/usr/bin/env bash
# =============================================================================
#  run_all_gates.sh -- the one caller for every rbdmk gate in this tree.
# =============================================================================
#
# WHY THIS EXISTS. Every gate under test/rbdmk is an orphan: nothing in this
# repo invokes any of them, there is no CI, and the only thing that decides
# which gates ran before a merge is what somebody remembered to type. This file
# is the memory. It does not reimplement a single check -- it wires the existing
# gates into tiers, runs them in a defined order, and reports one table.
#
# THE CONTRACT IS THE EXIT CODE, NOT THE OUTPUT. Each gate prints its own
# PASS/FAIL tally in its own format (counts, "N of M FAILED", per-cell lines,
# tables). This runner NEVER parses any of that -- it captures the process exit
# status and nothing else. A gate whose tally and whose exit code disagree is a
# bug in that gate, and re-parsing its text here would hide it.
#
# THREE OUTCOMES, AND THEY ARE NOT INTERCHANGEABLE:
#
#   FAIL     the gate ran and exited non-zero (a timeout is a FAIL named
#            TIMEOUT -- a hang must never look like an infinite run).
#   MISSING  the gate is not on disk where this runner expects it. That is a
#            defect in THIS FILE's wiring, not a property of the tree, so it
#            fails the run. A renamed gate must not be able to quietly drop out
#            of coverage; this is the only mechanism that notices.
#   SKIPPED  a prerequisite BUILD does not exist. It does not fail the run, but
#            it is printed loudly at the point of skip AND listed separately in
#            the summary, naming the missing directory and the exact command
#            that would create it. A silent skip is the single worst outcome
#            this runner can produce and this repo has been bitten by that shape
#            repeatedly (see check_harness_syntax.sh's header for the canonical
#            "passes by not running" story).
#
# Usage:
#   ./run_all_gates.sh                 # same as `fast` (t0+t1)
#   ./run_all_gates.sh list            # print the plan, run nothing, exit 0
#   ./run_all_gates.sh fast            # t0 + t1
#   ./run_all_gates.sh full            # t0 + t1 + t2
#   ./run_all_gates.sh all             # t0 .. t5
#   ./run_all_gates.sh t0 t4           # any explicit subset (t0 is ALWAYS run)
#   ./run_all_gates.sh -x t1           # stop at the first failure
#
# Environment:
#   DRYRUN=1        print exactly what would run, in order, and run nothing
#   FAILFAST=1      same as -x
#   OUT=<dir>       base directory for the run logs
#                   (default ${TMPDIR:-/tmp}/rbdmk_gates.$USER)
#   T0_TIMEOUT..T5_TIMEOUT   per-gate timeout in seconds for that tier
#
# --- $OUT IS TAKEN AWAY FROM THE CHILDREN, DELIBERATELY ----------------------
# run_tree_tests.sh, run_headvec.sh, run_farvec.sh, upward/run_upward.sh and
# lammps/run_head_prec.sh each read $OUT as THEIR OWN build/scratch directory.
# If this runner exported its log directory as OUT, every one of them would
# build its binaries into our log tree and, worse, into the SAME tree as each
# other. So OUT is consumed here and then unset: the children get their own
# documented defaults back. Do not "simplify" this by exporting it.
#
# --- TIER 4 IS SERIAL BY CONSTRUCTION, AND IT IS ENFORCED WITH A LOCK --------
# lammps/run_tree_dyn.sh internally re-invokes lammps/run_g4.sh and
# lammps/run_mdreplay.sh, and every one of those writes FIXED-NAME force.* /
# log.* dumps into test/rbdmk/lammps/. Two of them at once make one read a file
# the other deleted, which surfaces as a spurious FAIL ("FileNotFoundError:
# force.g4ref") that is attributed to the code. run_tree_dyn.sh's own header
# says "DO NOT RUN THIS CONCURRENTLY WITH run_g4.sh".
# A comment is not enforcement. The whole of tier 4 is therefore held under an
# flock on a lock file keyed to the absolute path of that directory, so a second
# run_all_gates.sh -- or anything else that takes the same lock -- WAITS instead
# of interleaving. The lock lives outside the repo (in $TMPDIR) so it never
# appears as an untracked file, and it is keyed by path so two different
# worktrees do not block each other.
#
# --- WHY THERE IS NO icpx ARM FOR run_tree_tests.sh (tier 3) ----------------
# run_tests.sh, run_farvec.sh and run_headvec.sh all `. ./icpx_flags.sh` and add
# $RBDMK_ICPX_SEMANTICS + -D$RBDMK_ICPX_SVMLDEF when CXX looks like icpx.
# run_tree_tests.sh does NOT source icpx_flags.sh (verified: it is absent from
# the list of files that reference it). A `CXX=icpx ./run_tree_tests.sh` would
# therefore satisfy NEITHER RBDMK_ENABLE_SVML NOR __AVX512F__, rbdmk_simd.h's
# SVML guard would fail on both counts, and the suite would silently measure a
# DIFFERENT transcendental backend than production ships -- which is exactly how
# run_farvec.sh measured libmvec for a whole campaign under an SVML label. So no
# icpx arm is offered for it here. Wiring one would mean teaching that script
# icpx_flags.sh first, and that is a change to a gate, not to this runner.
# =============================================================================

set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
LAMMPS_DIR="$HERE/lammps"
UPWARD_DIR="$HERE/upward"

# ---- log directory, and the OUT handover described above ---------------------
GATE_OUT_BASE="${OUT:-${TMPDIR:-/tmp}/rbdmk_gates.$USER}"
unset OUT
STAMP="$(date +%Y%m%dT%H%M%S)"
RUNDIR="$GATE_OUT_BASE/$STAMP"

# ---- prerequisite builds -----------------------------------------------------
# Named once, here, so every skip message can quote both the directory and the
# command that creates it.
LMP_PROD="$REPO/build-mpi/lmp"
DIR_FARORACLE="$REPO/build-icpx-faroracle"
DIR_HEADORACLE="$REPO/build-oracle"
DIR_ICPXPROD="$REPO/build-icpx-prod"

CMD_FARORACLE="EXTRA_DEFS=-DRBDMK_FAR_FP64_ORACLE BUILD_DIR=build-icpx-faroracle test/rbdmk/build_production_icpx.sh"
CMD_HEADORACLE="test/rbdmk/lammps/build_prec.sh   (also builds build-mpi and a baseline worktree)"
CMD_LMP="cmake -S cmake -B build-mpi -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=on -DPKG_KSPACE=on -DPKG_MOLECULE=on -DPKG_RIGID=on -DFFT=FFTW3 && make -C build-mpi -j"

# ---- per-tier timeouts (seconds), generous, overridable ----------------------
T0_TIMEOUT="${T0_TIMEOUT:-300}"
T1_TIMEOUT="${T1_TIMEOUT:-1800}"
T2_TIMEOUT="${T2_TIMEOUT:-7200}"
T3_TIMEOUT="${T3_TIMEOUT:-3600}"
T4_TIMEOUT="${T4_TIMEOUT:-7200}"
T5_TIMEOUT="${T5_TIMEOUT:-5400}"

FAILFAST="${FAILFAST:-0}"
DRYRUN="${DRYRUN:-0}"
MODE=run          # run | list  (DRYRUN is orthogonal and also prints only)

# ---- results -----------------------------------------------------------------
R_NAME=(); R_TIER=(); R_STATUS=(); R_SECS=(); R_NOTE=()
N_FAIL=0; N_MISS=0; N_SKIP=0; N_PASS=0
ABORTED=""

# =============================================================================
#  argument parsing
# =============================================================================
TIERS=()
usage() { sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    -x|--failfast) FAILFAST=1 ;;
    -h|--help)     usage; exit 0 ;;
    list)          MODE=list; TIERS+=(t0 t1 t2 t3 t4 t5) ;;
    fast)          TIERS+=(t0 t1) ;;
    full)          TIERS+=(t0 t1 t2) ;;
    all)           TIERS+=(t0 t1 t2 t3 t4 t5) ;;
    t0|t1|t2|t3|t4|t5) TIERS+=("$1") ;;
    *) echo "run_all_gates.sh: unknown argument '$1'" >&2
       echo "  expected: t0..t5, fast, full, all, list, -x" >&2
       exit 2 ;;
  esac
  shift
done
[ ${#TIERS[@]} -eq 0 ] && TIERS=(t0 t1)

# T0 IS NOT OPTIONAL. It is seconds long, it is the check that the harness even
# parses, and every other tier is worthless if it fails.
case " ${TIERS[*]} " in *" t0 "*) ;; *) TIERS=(t0 "${TIERS[@]}") ;; esac

want_tier() { case " ${TIERS[*]} " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

PRINT_ONLY=0
[ "$MODE" = list ] && PRINT_ONLY=1
[ "$DRYRUN" = 1 ] && PRINT_ONLY=1

# =============================================================================
#  environment: the module system
# =============================================================================
# Most tier-0/1/2 gates try `module load gcc/13.3.0 openmpi/4.1.8` themselves,
# guarded by `command -v module`. In a NON-LOGIN shell `module` is undefined, the
# guard silently declines, and every mpirun cell then exits 127 -- an entire
# campaign was lost to exactly that. So bootstrap it here, once, and refuse to
# run if it is still not there.
#
# `set +u` AROUND THE SOURCE IS LOAD-BEARING: /etc/profile.d/modules.sh sources
# lmod's setup, which reads unset variables. Under `set -u` it kills the shell
# outright, with its message swallowed by the redirect -- the script dies at its
# first line with no output at all, which is worse than the problem. The option
# flags are saved from $- and restored rather than re-set literally.
ensure_module() {
  if ! command -v module >/dev/null 2>&1; then
    local _opts=$-
    set +eu
    # shellcheck disable=SC1091
    . /etc/profile.d/modules.sh >/dev/null 2>&1 || true
    case "$_opts" in *e*) set -e ;; esac
    case "$_opts" in *u*) set -u ;; esac
  fi
  if ! command -v module >/dev/null 2>&1; then
    return 1
  fi
  module load gcc/13.3.0 openmpi/4.1.8 fftw/3.3.10 >/dev/null 2>&1 || true
  return 0
}

# =============================================================================
#  the gate primitive
# =============================================================================
# gate <tier> <name> <timeout> <workdir> <required-paths> <cmd> [args...]
#
#   <required-paths>  space-separated list, checked for EXISTENCE only. These
#                     are the companion files a gate needs -- e.g. a sourced
#                     library such as icpx_flags.sh, which is deliberately NOT
#                     executable. Listing them is how a rename becomes a loud
#                     MISSING here instead of a confusing failure inside the
#                     gate 200 lines in.
#   <cmd>             use `env VAR=val /abs/path/gate.sh args` to set gate
#                     environment -- never `export`, so one gate's knobs can
#                     never leak into the next one's. The EXECUTABLE is found by
#                     skipping the leading `env` and any VAR=VAL tokens, and it
#                     is the only thing required to be executable.
gate() {
  local tier=$1 name=$2 to=$3 dir=$4 reqs=$5
  shift 5

  if [ -n "$ABORTED" ]; then return 0; fi

  # ---- wiring check ---------------------------------------------------------
  local missing="" p
  for p in $reqs; do
    [ -e "$p" ] || missing="$missing $p(absent)"
  done
  # the executable this gate actually launches
  local exe="" tok
  for tok in "$@"; do
    case "$tok" in
      env|-|--) continue ;;
      *=*)      continue ;;
      *)        exe="$tok"; break ;;
    esac
  done
  if [ -z "$exe" ]; then
    missing="$missing (no executable in command)"
  elif [ "${exe#*/}" != "$exe" ]; then
    [ -x "$exe" ] || missing="$missing $exe(not-executable-or-absent)"
  else
    command -v "$exe" >/dev/null 2>&1 || missing="$missing $exe(not-on-PATH)"
  fi
  if [ -n "$missing" ]; then
    printf '\n'
    printf '!!! MISSING  [%s] %s\n' "$tier" "$name"
    printf '!!!   this runner is wired to a path that is not there:%s\n' "$missing"
    printf '!!!   That is a defect in run_all_gates.sh, not a skip. Fix the wiring.\n'
    record "$name" "$tier" MISSING 0 "wired path absent:$missing"
    [ "$FAILFAST" = 1 ] && ABORTED="MISSING $name"
    return 0
  fi

  if [ "$PRINT_ONLY" = 1 ]; then
    local shown="${dir#"$REPO"/}"; [ "$shown" = "$dir" ] && shown="."
    printf '  [%s] %-34s (timeout %ss, cwd %s)\n' "$tier" "$name" "$to" "$shown"
    # %q so that a printed line can be pasted into a shell verbatim: without it
    # `env NP_LADDER="1 3 4 6" ...` prints as four separate words and the plan
    # lies about what will run.
    printf '        '; printf '%q ' "$@"; printf '\n'
    return 0
  fi

  # ---- run ------------------------------------------------------------------
  local log="$RUNDIR/${name//\//_}.log"
  local t0 t1 secs rc
  printf '\n'
  printf '=========================================================================\n'
  printf '=== [%s] %s\n' "$tier" "$name"
  printf '===     '; printf '%q ' "$@"; printf '\n'
  printf '===     log: %s\n' "$log"
  printf '=========================================================================\n'
  t0=$(date +%s)
  ( cd "$dir" && timeout -k 30 "$to" "$@" ) 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  t1=$(date +%s)
  secs=$((t1 - t0))

  if [ "$rc" -eq 0 ]; then
    record "$name" "$tier" PASS "$secs" ""
    printf -- '--- [%s] %s: PASS (%ss)\n' "$tier" "$name" "$secs"
  elif [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    # 124 = timeout fired; 137 = SIGKILL from `timeout -k`. A hang is a NAMED
    # failure, never an unbounded wait.
    record "$name" "$tier" FAIL "$secs" "TIMEOUT after ${to}s (rc=$rc)"
    printf -- '--- [%s] %s: FAIL - TIMEOUT after %ss\n' "$tier" "$name" "$to"
    [ "$FAILFAST" = 1 ] && ABORTED="TIMEOUT $name"
  else
    record "$name" "$tier" FAIL "$secs" "exit $rc"
    printf -- '--- [%s] %s: FAIL (exit %s, %ss)\n' "$tier" "$name" "$rc" "$secs"
    [ "$FAILFAST" = 1 ] && ABORTED="FAIL $name"
  fi
  return 0
}

# skip_build <tier> <name> <missing-dir> <create-command> [extra note]
# The LOUD skip. Printed at the point of skip, recorded, and reprinted in its own
# block in the summary.
skip_build() {
  local tier=$1 name=$2 dir=$3 cmd=$4 extra=${5:-}
  printf '\n'
  printf '*** SKIPPED  [%s] %s\n' "$tier" "$name"
  printf '***   prerequisite build directory does NOT exist:\n'
  printf '***     %s\n' "$dir"
  printf '***   create it with:\n'
  printf '***     %s\n' "$cmd"
  [ -n "$extra" ] && printf '***   note: %s\n' "$extra"
  printf '***   This is NOT a pass. Nothing was verified by this entry.\n'
  record "$name" "$tier" SKIPPED 0 "missing $dir"
}

# skip_dep <tier> <name> <why>  -- an ordered prerequisite GATE failed.
skip_dep() {
  printf '\n*** SKIPPED  [%s] %s  (%s)\n' "$1" "$2" "$3"
  record "$2" "$1" SKIPPED 0 "$3"
}

record() {
  R_NAME+=("$1"); R_TIER+=("$2"); R_STATUS+=("$3"); R_SECS+=("$4"); R_NOTE+=("$5")
  case "$3" in
    PASS)    N_PASS=$((N_PASS + 1)) ;;
    FAIL)    N_FAIL=$((N_FAIL + 1)) ;;
    MISSING) N_MISS=$((N_MISS + 1)) ;;
    SKIPPED) N_SKIP=$((N_SKIP + 1)) ;;
  esac
}

tier_banner() {
  printf '\n#########################################################################\n'
  printf '## TIER %s -- %s\n' "$1" "$2"
  printf '#########################################################################\n'
}

# =============================================================================
#  TIER 0 -- preflight. Seconds. Unconditional. Runs first, and a failure here
#  aborts everything: if the harness does not parse, nothing below means anything.
# =============================================================================
tier0() {
  tier_banner 0 "preflight (seconds)"
  gate t0 check_harness_syntax "$T0_TIMEOUT" "$HERE" \
       "$HERE/check_harness_syntax.sh" \
       "$HERE/check_harness_syntax.sh"
  # The leaf-collective SOURCE scan is reached through run_tree_tests.sh's
  # `nocoll` verb rather than by calling check_leaf_collectives.py directly:
  # the verb is how the gate is defined, it supplies the file list, and calling
  # the .py by hand would drift from it. The .py is listed as a required path so
  # that renaming it is reported as MISSING here rather than as a confusing
  # failure inside run_tree_tests.sh.
  gate t0 nocoll_leaf_collectives "$T0_TIMEOUT" "$HERE" \
       "$HERE/run_tree_tests.sh $HERE/check_leaf_collectives.py" \
       "$HERE/run_tree_tests.sh" nocoll
}

# =============================================================================
#  TIER 1 -- fast local. Single box, no LAMMPS build. Target: a few minutes.
# =============================================================================
tier1() {
  tier_banner 1 "fast local, no LAMMPS build (minutes)"
  gate t1 run_tests "$T1_TIMEOUT" "$HERE" \
       "$HERE/run_tests.sh" "$HERE/run_tests.sh"
  gate t1 run_mpi_tests_np4 "$T1_TIMEOUT" "$HERE" \
       "$HERE/run_mpi_tests.sh" "$HERE/run_mpi_tests.sh" 4
  gate t1 run_nodeown_fast "$T1_TIMEOUT" "$HERE" \
       "$HERE/run_nodeown_tests.sh" "$HERE/run_nodeown_tests.sh" fast
  gate t1 run_upward "$T1_TIMEOUT" "$UPWARD_DIR" \
       "$UPWARD_DIR/run_upward.sh" "$UPWARD_DIR/run_upward.sh"
  gate t1 run_farvec "$T1_TIMEOUT" "$HERE" \
       "$HERE/run_farvec.sh" "$HERE/run_farvec.sh"
  gate t1 run_headvec "$T1_TIMEOUT" "$HERE" \
       "$HERE/run_headvec.sh" "$HERE/run_headvec.sh"
  # TRIMMED LADDER. run_tree_tests.sh defaults to NP_LADDER="1 3 4 6 7 9 12 27"
  # and to the `all` target; 27 ranks on a 32-core box is oversubscribed and is
  # most of the wall time. 1/3/4/6 keeps the shapes that matter at this tier
  # (3 and 4 reach 2-way leaf splits, 6 reaches the first non-trivial grid) and
  # leaves the full ladder to tier 2.
  gate t1 run_tree_tests_trimmed "$T1_TIMEOUT" "$HERE" \
       "$HERE/run_tree_tests.sh" \
       env NP_LADDER="1 3 4 6" "$HERE/run_tree_tests.sh"
}

# =============================================================================
#  TIER 2 -- full single node. Tens of minutes. Wants >= 32 cores.
# =============================================================================
tier2() {
  tier_banner 2 "full single node (tens of minutes, wants >= 32 cores)"
  local cores; cores=$(nproc 2>/dev/null || echo 0)
  if [ "$cores" -lt 32 ]; then
    printf '\n!! WARNING: this box reports %s cores. The np=27 rung of the full NP\n' "$cores"
    printf '!!   ladder is oversubscribed below 32 and tier 2 will be slow and noisy.\n'
    printf '!!   It is run anyway -- an oversubscribed PASS is still a PASS -- but do\n'
    printf '!!   not read timings out of it.\n'
  fi
  # THE THREE run_tree_tests.sh RUNS ARE THREE SEPARATE FULL RUNS, not one.
  # PERSIST=1 and ORACLE=1 each change what every binary is COMPILED with
  # (-DRBDMK_TREE_PERSISTENT / -DRBDMK_HEAD_FP64_ORACLE); they are build flags,
  # not targets, so `all` does not contain them. The script gives each its own
  # $OUT suffix precisely so the three do not overwrite each other.
  gate t2 run_tree_tests_all "$T2_TIMEOUT" "$HERE" \
       "$HERE/run_tree_tests.sh" "$HERE/run_tree_tests.sh" all
  gate t2 run_tree_tests_persist "$T2_TIMEOUT" "$HERE" \
       "$HERE/run_tree_tests.sh" \
       env PERSIST=1 "$HERE/run_tree_tests.sh" all
  gate t2 run_tree_tests_oracle "$T2_TIMEOUT" "$HERE" \
       "$HERE/run_tree_tests.sh" \
       env ORACLE=1 "$HERE/run_tree_tests.sh" all
  gate t2 run_nodeown_extended "$T2_TIMEOUT" "$HERE" \
       "$HERE/run_nodeown_tests.sh" "$HERE/run_nodeown_tests.sh" extended
  # ORACLE=1 arms: the FP64-head backend. Production is FP32 for BOTH channels,
  # so the default arms (tier 1) gate what ships and these gate the non-default
  # oracle the 1e-16-class checks need. Both are required to be green. These are
  # -D flags on a source build -- they do NOT need $REPO/build-oracle, which is
  # only for the LAMMPS-binary head-precision gate in tier 4.
  gate t2 run_tests_oracle "$T2_TIMEOUT" "$HERE" \
       "$HERE/run_tests.sh" env ORACLE=1 "$HERE/run_tests.sh"
  gate t2 run_farvec_oracle "$T2_TIMEOUT" "$HERE" \
       "$HERE/run_farvec.sh" env ORACLE=1 "$HERE/run_farvec.sh"
  gate t2 run_headvec_oracle "$T2_TIMEOUT" "$HERE" \
       "$HERE/run_headvec.sh" env ORACLE=1 "$HERE/run_headvec.sh"
}

# =============================================================================
#  TIER 3 -- icpx. Opt-in; needs intel-oneapi-compilers.
#  Each gate loads the oneAPI module itself through icpx_flags.sh's
#  rbdmk_icpx_env (module purge + load + the CMPLR_ROOT/PATH fixup), so this
#  runner does not set the toolchain up -- it only reports if that fails.
#  See the header for why run_tree_tests.sh has no icpx arm.
# =============================================================================
tier3() {
  tier_banner 3 "icpx / oneAPI (opt-in)"
  gate t3 test_icpx_guard "$T3_TIMEOUT" "$HERE" \
       "$HERE/test_icpx_guard.sh $HERE/icpx_flags.sh" \
       "$HERE/test_icpx_guard.sh"
  gate t3 run_tests_icpx "$T3_TIMEOUT" "$HERE" \
       "$HERE/run_tests.sh $HERE/icpx_flags.sh" \
       env CXX=icpx "$HERE/run_tests.sh"
  gate t3 run_farvec_icpx "$T3_TIMEOUT" "$HERE" \
       "$HERE/run_farvec.sh $HERE/icpx_flags.sh" \
       env CXX=icpx "$HERE/run_farvec.sh"
  gate t3 run_headvec_icpx "$T3_TIMEOUT" "$HERE" \
       "$HERE/run_headvec.sh $HERE/icpx_flags.sh" \
       env CXX=icpx "$HERE/run_headvec.sh"
}

# =============================================================================
#  TIER 4 -- LAMMPS integration. Needs build-mpi/lmp. Tens of minutes.
#  HELD UNDER A LOCK FOR ITS WHOLE DURATION (see the header).
# =============================================================================
tier4_body() {
  # ---- the production binary ------------------------------------------------
  if [ ! -x "$LMP_PROD" ]; then
    local g
    for g in run_g4 run_boxlo run_vec_md red_node red_auto red_boxchange run_gridtest \
             run_tree_dyn run_head_prec; do
      skip_build t4 "$g" "$REPO/build-mpi" "$CMD_LMP" \
                 "every tier-4 gate runs this binary; nothing in tier 4 can run"
    done
    return 0
  fi

  # ---- the FP64-far-oracle binary -------------------------------------------
  # run_g4.sh / run_boxlo.sh default to FAR_ORACLE=1 and exit 1 outright when
  # $REPO/build-icpx-faroracle/lmp is absent. FAR_ORACLE=0 is their DOCUMENTED
  # fallback: the additive measured allowance, which they themselves describe as
  # ~20x looser and biased loose. So when the build is missing we run them in
  # the degraded mode -- a loose gate is still a gate -- and register the
  # far-oracle cells as an explicit SKIPPED row so the summary can never be read
  # as "the tight far gate passed".
  local farargs=()
  if [ ! -x "$DIR_FARORACLE/lmp" ]; then
    farargs=(FAR_ORACLE=0)
    skip_build t4 "run_g4:far-oracle-cells" "$DIR_FARORACLE" "$CMD_FARORACLE" \
      "run_g4.sh runs with FAR_ORACLE=0, ~20x LOOSER additive allowance instead"
    skip_build t4 "run_boxlo:far-oracle-cells" "$DIR_FARORACLE" "$CMD_FARORACLE" \
      "run_boxlo.sh runs with FAR_ORACLE=0, additive allowance instead"
  fi

  gate t4 run_g4 "$T4_TIMEOUT" "$LAMMPS_DIR" \
       "$LAMMPS_DIR/run_g4.sh" env "${farargs[@]}" "$LAMMPS_DIR/run_g4.sh"
  gate t4 run_boxlo "$T4_TIMEOUT" "$LAMMPS_DIR" \
       "$LAMMPS_DIR/run_boxlo.sh" env "${farargs[@]}" "$LAMMPS_DIR/run_boxlo.sh"
  gate t4 run_vec_md "$T4_TIMEOUT" "$LAMMPS_DIR" \
       "$LAMMPS_DIR/run_vec_md.sh" "$LAMMPS_DIR/run_vec_md.sh"
  gate t4 red_node "$T4_TIMEOUT" "$LAMMPS_DIR" \
       "$LAMMPS_DIR/red_node.sh" "$LAMMPS_DIR/red_node.sh"
  gate t4 red_auto "$T4_TIMEOUT" "$LAMMPS_DIR" \
       "$LAMMPS_DIR/red_auto.sh" "$LAMMPS_DIR/red_auto.sh"
  # The dynamic-box refusal (npt/nph/fix deform). Added 2026-08-15, the same day
  # as this runner -- and it was an ORPHAN from the moment it was written, which
  # is precisely how the other thirteen got that way. Wiring it here immediately
  # is the whole point of having a runner.
  gate t4 red_boxchange "$T4_TIMEOUT" "$LAMMPS_DIR" \
       "$LAMMPS_DIR/red_boxchange.sh" "$LAMMPS_DIR/red_boxchange.sh"
  # `near exact` (hybrid DMK Phase 1, Task 4): Gate A (exact grid vs the full-set head, per
  # atom), Gate B (sampled estimator unbiased against the exact level) and Gate C (the
  # `near exact` refusals must fail with their named ERROR, plus four must-run controls --
  # final review Important 3; cases 4 and 7 became controls with the MPI box-owner grid of
  # lammps-rbdmk PR #2). Single rank except Gate C case 7 (`mpirun -np 2`), its own
  # scratch directory (not $LAMMPS_DIR), the production binary; needs the frozen water
  # configs on ceph and rbdmk_benchmark/bench/in.gridtest next to this repo.
  gate t4 run_gridtest "$T4_TIMEOUT" "$HERE" \
       "$HERE/run_gridtest.sh $HERE/kdump_compare.py $HERE/kdump_meanz.py" \
       env LMP="$LMP_PROD" "$HERE/run_gridtest.sh" A B C

  # ---- run_tree_dyn.sh: drift cross migrate [mdreg] --------------------------
  # Its default gate list is (drift cross migrate mdreg). ONLY `mdreg` needs the
  # far oracle, and its fallback is NOT usable: with FARFLOOR=0 the mdreg force
  # gate runs WITHOUT the far term and, in run_mdreplay.sh's own words, "will
  # then fail on correct code at np > 1". Running a cell that is documented to
  # fail on correct code would manufacture a FAIL and point it at the code, so
  # mdreg is DROPPED from the gate list and recorded as SKIPPED instead. drift /
  # cross / migrate still run; drift re-invokes run_g4.sh, hence FAR_ORACLE=0
  # must be passed through here too.
  local dyngates=(drift cross migrate mdreg)
  if [ ! -x "$DIR_FARORACLE/lmp" ]; then
    dyngates=(drift cross migrate)
    skip_build t4 "run_tree_dyn:mdreg" "$DIR_FARORACLE" "$CMD_FARORACLE" \
      "mdreg (and the run_mdreplay.sh replay it drives) needs the far term; FARFLOOR=0 is documented to FAIL on correct code, so the cell is not run at all"
  fi
  gate t4 run_tree_dyn "$T4_TIMEOUT" "$LAMMPS_DIR" \
       "$LAMMPS_DIR/run_tree_dyn.sh $LAMMPS_DIR/run_g4.sh $LAMMPS_DIR/run_mdreplay.sh" \
       env "${farargs[@]}" "$LAMMPS_DIR/run_tree_dyn.sh" "${dyngates[@]}"

  # ---- run_head_prec.sh: needs the FP64-HEAD oracle LAMMPS binary ------------
  # Different build from the far oracle: $REPO/build-oracle, built with
  # -DRBDMK_HEAD_FP64_ORACLE. There is no degraded mode -- the gate IS the
  # comparison of the two binaries -- so without it the whole gate is skipped.
  if [ -x "$DIR_HEADORACLE/lmp" ]; then
    gate t4 run_head_prec "$T4_TIMEOUT" "$LAMMPS_DIR" \
         "$LAMMPS_DIR/run_head_prec.sh" "$LAMMPS_DIR/run_head_prec.sh"
  else
    skip_build t4 "run_head_prec" "$DIR_HEADORACLE" "$CMD_HEADORACLE" \
      "the gate IS the FP32-vs-FP64-head binary comparison; with one binary there is nothing to compare and no degraded mode exists"
  fi
}

tier4() {
  tier_banner 4 "LAMMPS integration (serialised under a lock)"
  if [ "$PRINT_ONLY" = 1 ]; then
    printf '  (whole tier held under flock on %s)\n' "$LAMMPS_LOCK"
    tier4_body
    return 0
  fi
  # STRUCTURAL SERIALISATION. Everything in $LAMMPS_DIR writes fixed-name
  # force.* / log.* dumps; two concurrent writers produce spurious FAILs. fd 9
  # is held for the whole tier in THIS shell (not a subshell -- the results
  # arrays must survive), and released explicitly at the end.
  printf 'acquiring the tier-4 serialisation lock: %s\n' "$LAMMPS_LOCK"
  exec 9>"$LAMMPS_LOCK" || { printf 'FATAL: cannot open %s\n' "$LAMMPS_LOCK" >&2; exit 3; }
  if ! flock -w "${LOCK_WAIT:-7200}" 9; then
    printf 'FATAL: another process has held the tier-4 lock for %ss.\n' "${LOCK_WAIT:-7200}" >&2
    printf '  %s cannot be shared: run_tree_dyn.sh and run_g4.sh overwrite each\n' "$LAMMPS_DIR" >&2
    printf "  other's force.*/log.* dumps and produce spurious FAILs.\n" >&2
    exit 3
  fi
  printf 'lock acquired.\n'
  tier4_body
  exec 9>&-
  printf 'tier-4 lock released.\n'
}

# =============================================================================
#  TIER 5 -- production build. STRICTLY ORDERED: build -> ctest -> farclobber.
#  Each step is meaningless if the one before it failed, so a failed step skips
#  the rest of the tier (the failure itself still fails the run).
# =============================================================================
tier5() {
  tier_banner 5 "production icpx build chain (strictly ordered)"
  local before=$N_FAIL
  gate t5 build_production_icpx "$T5_TIMEOUT" "$HERE" \
       "$HERE/build_production_icpx.sh" "$HERE/build_production_icpx.sh"
  if [ "$N_FAIL" -ne "$before" ] || [ -n "$ABORTED" ]; then
    skip_dep t5 codegen_ctest "build_production_icpx failed; nothing to verify"
    skip_dep t5 run_farclobber "build_production_icpx failed; no production binary"
    return 0
  fi

  # build_production_icpx.sh already runs this ctest at its end. It is repeated
  # here as its own summary row because the tier is specified as an ordered
  # THREE-step chain and a step that only exists inside another step's log
  # cannot be reported on. It is seconds long, so the duplication is free.
  # --no-tests=error is load-bearing: without it ctest prints "No tests were
  # found!!!" and EXITS 0.
  module load cmake/3.31.6 >/dev/null 2>&1 || true
  if command -v ctest >/dev/null 2>&1; then
    gate t5 codegen_ctest "$T5_TIMEOUT" "$REPO" \
         "$DIR_ICPXPROD" \
         ctest --test-dir "$DIR_ICPXPROD" -R rbdmk_codegen --output-on-failure --no-tests=error
  else
    record codegen_ctest t5 MISSING 0 "ctest not on PATH and cmake/3.31.6 would not load"
    printf '\n!!! MISSING [t5] codegen_ctest: ctest is not on PATH.\n'
  fi

  # run_farclobber.sh runs out of $REPO/build-icpx-prod, which the step above
  # just built -- so it is only reachable here, after the chain.
  gate t5 run_farclobber "$T5_TIMEOUT" "$LAMMPS_DIR" \
       "$LAMMPS_DIR/run_farclobber.sh" "$LAMMPS_DIR/run_farclobber.sh"
}

# =============================================================================
#  TIER 6 -- multi-node Slurm. NEVER RUN BY THIS SCRIPT. Printed only.
#  Allocating cluster resources is a human check-in point, not something a gate
#  runner does on its own initiative.
# =============================================================================
tier6_note() {
  printf '\n#########################################################################\n'
  printf '## TIER 6 -- multi-node Slurm: NOT RUN, and this script will never run it.\n'
  printf '#########################################################################\n'
  printf '  Allocating a multi-node reservation is a deliberate, human decision.\n'
  printf '  Nothing below was executed. Run them yourself when you want them:\n\n'
  printf '    # >= 96 cores, or inside an existing allocation:\n'
  printf '    %s gates\n' "${UPWARD_DIR#$REPO/}/run_scaling.sh"
  printf '\n    # 8 nodes x 96, 1 hour:\n'
  printf '    sbatch %s\n' "${UPWARD_DIR#$REPO/}/slurm/gates.sbatch"
  printf '\n'
  # Still a wiring check: if these were renamed, say so here rather than let the
  # suggestion rot into a dead path.
  local p
  for p in "$UPWARD_DIR/run_scaling.sh" "$UPWARD_DIR/slurm/gates.sbatch"; do
    [ -e "$p" ] || printf '  !! WARNING: the path suggested above does not exist: %s\n' "$p"
  done
}

# =============================================================================
#  summary
# =============================================================================
summary() {
  local i n=${#R_NAME[@]}
  printf '\n\n'
  printf '=========================================================================\n'
  if [ "$PRINT_ONLY" = 1 ]; then
    printf '  PLAN SUMMARY -- NOTHING WAS RUN. Rows below are decisions, not results.\n'
  else
    printf '  RUN SUMMARY   %s\n' "$STAMP"
    printf '  logs: %s\n' "$RUNDIR"
  fi
  printf '=========================================================================\n'
  printf '  %-6s %-34s %-8s %s\n' TIER GATE STATUS DURATION
  printf '  %-6s %-34s %-8s %s\n' '------' '----------------------------------' '--------' '--------'
  for ((i = 0; i < n; i++)); do
    printf '  %-6s %-34s %-8s %ss\n' "${R_TIER[$i]}" "${R_NAME[$i]}" "${R_STATUS[$i]}" "${R_SECS[$i]}"
  done

  if [ "$N_SKIP" -gt 0 ]; then
    printf '\n  -------------------------------------------------------------------\n'
    printf '  SKIPPED -- NOTHING WAS VERIFIED BY THESE. Read them.\n'
    printf '  -------------------------------------------------------------------\n'
    for ((i = 0; i < n; i++)); do
      [ "${R_STATUS[$i]}" = SKIPPED ] || continue
      printf '    %-34s %s\n' "${R_NAME[$i]}" "${R_NOTE[$i]}"
    done
  fi

  if [ "$N_MISS" -gt 0 ]; then
    printf '\n  -------------------------------------------------------------------\n'
    printf '  MISSING -- run_all_gates.sh is wired to paths that are not there.\n'
    printf '             This is a runner bug and it fails the run.\n'
    printf '  -------------------------------------------------------------------\n'
    for ((i = 0; i < n; i++)); do
      [ "${R_STATUS[$i]}" = MISSING ] || continue
      printf '    %-34s %s\n' "${R_NAME[$i]}" "${R_NOTE[$i]}"
    done
  fi

  if [ "$N_FAIL" -gt 0 ]; then
    printf '\n  -------------------------------------------------------------------\n'
    printf '  FAILED\n'
    printf '  -------------------------------------------------------------------\n'
    for ((i = 0; i < n; i++)); do
      [ "${R_STATUS[$i]}" = FAIL ] || continue
      printf '    %-34s %-16s log: %s\n' "${R_NAME[$i]}" "${R_NOTE[$i]}" \
             "$RUNDIR/${R_NAME[$i]//\//_}.log"
    done
  fi

  printf '\n  pass %s   fail %s   missing %s   skipped %s\n' \
         "$N_PASS" "$N_FAIL" "$N_MISS" "$N_SKIP"
  [ -n "$ABORTED" ] && printf '  ABORTED EARLY (failfast): %s\n' "$ABORTED"
  printf '=========================================================================\n'
}

# =============================================================================
#  main
# =============================================================================
LAMMPS_LOCK="${TMPDIR:-/tmp}/rbdmk_lammpsdir.$USER.$(printf '%s' "$LAMMPS_DIR" | md5sum | cut -c1-12).lock"

printf 'run_all_gates.sh  repo=%s\n' "$REPO"
printf '  tiers    : %s%s\n' "${TIERS[*]}" \
       "$([ "$MODE" = list ] && printf ' (LIST ONLY)'; [ "$DRYRUN" = 1 ] && printf ' (DRYRUN)')"
printf '  failfast : %s\n' "$FAILFAST"
printf '  logs     : %s\n' "$RUNDIR"

# Module bootstrap. In list/dryrun this is reported, not enforced -- printing a
# plan must not require a working toolchain.
if [ "$PRINT_ONLY" = 1 ]; then
  if command -v module >/dev/null 2>&1 || [ -r /etc/profile.d/modules.sh ]; then
    printf '  modules  : available\n'
  else
    printf '  modules  : NOT AVAILABLE -- a real run would abort here\n'
  fi
else
  if ! ensure_module; then
    printf '\nFATAL: `module` is undefined and sourcing /etc/profile.d/modules.sh did\n' >&2
    printf '  not define it. Nearly every gate below tries `module load gcc/13.3.0\n' >&2
    printf '  openmpi/4.1.8` behind a `command -v module` guard, so it would silently\n' >&2
    printf '  decline and every mpirun cell would exit 127 -- a whole campaign has\n' >&2
    printf '  already been lost to exactly that. Refusing to run.\n' >&2
    printf '  Fix: run from a login shell, or `source /etc/profile.d/modules.sh`.\n' >&2
    exit 3
  fi
  printf '  modules  : ok (gcc/13.3.0 openmpi/4.1.8 fftw/3.3.10 requested)\n'
  mkdir -p "$RUNDIR" || { printf 'FATAL: cannot create %s\n' "$RUNDIR" >&2; exit 3; }
fi

# ---- T0 first, always, and a T0 failure aborts everything --------------------
tier0
if [ "$PRINT_ONLY" != 1 ] && { [ "$N_FAIL" -gt 0 ] || [ "$N_MISS" -gt 0 ]; }; then
  printf '\n'
  printf '#########################################################################\n'
  printf '## TIER 0 FAILED -- ABORTING THE ENTIRE RUN.\n'
  printf '##   T0 is the check that the harness parses and that the leaf path holds\n'
  printf '##   no MPI collective. Every tier below it builds on that. Running them\n'
  printf '##   now would spend tens of minutes producing results nobody can read.\n'
  printf '##   Fix T0 and re-run.\n'
  printf '#########################################################################\n'
  summary
  exit 1
fi

want_tier t1 && [ -z "$ABORTED" ] && tier1
want_tier t2 && [ -z "$ABORTED" ] && tier2
want_tier t3 && [ -z "$ABORTED" ] && tier3
want_tier t4 && [ -z "$ABORTED" ] && tier4
want_tier t5 && [ -z "$ABORTED" ] && tier5
tier6_note

summary

# Exit non-zero on ANY failure or ANY missing wiring. A build-prerequisite skip
# does not fail the run -- it is listed above instead.
if [ "$N_FAIL" -gt 0 ] || [ "$N_MISS" -gt 0 ]; then
  exit 1
fi
exit 0
