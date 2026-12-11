#!/usr/bin/env bash
# ============================================================================
#  STANDING SYNTAX CHECK for the rbdmk harness.  Cheap, unconditional, no excuses.
# ============================================================================
#
# WHY THIS IS A SCRIPT AND NOT A HABIT. The 2026-08-12 far-field fix rounds introduced
# THREE bash syntax errors in these scripts. Two were caught immediately. The third was
# MASKED by this shape --
#
#     bash -n a.sh 2>/dev/null || bash -n b.sh; echo "syntax ok"
#
# -- which prints "syntax ok" whatever happens, and it shipped a broken run_mdreplay.sh
# into a gate run that then died at its precision cell after ~20 minutes of compute. The
# lesson is not "be careful": it is that a check whose verdict is separated from its
# result by a `||` or a `;` is not a check. So this file does it once, for everything,
# reads every result from its VALUE, and exits non-zero if anything fails.
#
# THE THREE ERRORS ARE ALL THE SAME BASH GOTCHA and it is worth naming, because it is not
# obvious and it bit three times in one day:
#
#   * bash PARSES QUOTING INSIDE ${var:?word}, ${var:-word} AND ${var:=word}. An
#     apostrophe or a nested `"` in the word opens a quote context that swallows the rest
#     of the file, and the error is reported 40-70 lines later on an innocent line. Do
#     the substitution in a separate statement instead.
#   * a `\` at the end of an echoed string inside double quotes escapes the closing quote.
#
# Usage:  ./check_harness_syntax.sh            (everything)
#         ./check_harness_syntax.sh a.sh b.py  (explicit files, including untracked)
# Exit 0 iff every file parses.
set -uo pipefail
cd "$(dirname "$0")"
HSOUT="${TMPDIR:-$PWD/build-harness-syntax}"
mkdir -p "$HSOUT"
diagnostic="$HSOUT/rbdmk_harness_syntax.$$"
trap 'rm -f "$diagnostic" "$diagnostic.files"' EXIT
fail=0 n=0
# `.sbatch` IS BASH AND WAS NOT BEING CHECKED [tree-comm-opt Task 8].
#
# Every campaign job in test/rbdmk/slurm is a bash script with a `.sbatch` extension, and
# for as long as this file matched only *.sh and *.py, `./check_harness_syntax.sh
# slurm/tree_nodeagg.sbatch` printed "0 file(s) OK" and exited 0 -- the same
# reports-success-by-not-existing shape this file's own header was written about, one
# extension over. A syntax error in a campaign job is the most expensive kind there is: it
# is not found until the allocation starts, and the allocation is 8 nodes.
#
# Caught while shipping tree_nodeagg.sbatch, whose verification step was to run this script
# and read "0 file(s) OK" as a pass. All eight existing .sbatch files were checked by hand at
# the same time and all eight parse; this only closes the hole, it does not fix a live break.
#
# AND THE FIX ABOVE LEFT THE SAME HOLE ONE STEP OVER [I13, 2026-08-13]. Adding
# `*.sbatch` to the case closed the ".sbatch was skipped" instance; it did not
# close the SHAPE, which was `*) return 0 ;;` firing BEFORE n was incremented. So
# any explicit-argument call naming a file whose extension this case does not
# match was a green no-op. MEASURED on a file that does not parse:
#
#     $ ./check_harness_syntax.sh /tmp/broken.bash
#     harness syntax: 0 file(s) OK                 exit 0
#     $ cp /tmp/broken.bash /tmp/broken.sh && ./check_harness_syntax.sh /tmp/broken.sh
#       FAIL  /tmp/broken.sh   ... syntax error: unexpected end of file
#     harness syntax: 1 of 1 FAILED                exit 1
#
# Identical content; the extension decided. An UNRECOGNIZED EXTENSION IS NOW A
# FAILURE, and so is a file that does not exist, and so is a run that matched zero
# files -- three ways of asking this script a question it silently answered "yes"
# to. Adding a fourth extension will now be forced by a red gate instead of
# remembered.
check() {
  local f=$1 ok
  if [ ! -f "$f" ]; then
    printf '  FAIL  %s\n' "$f"
    printf '          no such file -- a check that cannot find its subject must not report OK\n'
    n=$((n + 1)); fail=$((fail + 1))
    return 0
  fi
  case "$f" in
    *.sh|*.sbatch) if bash -n "$f" 2>"$diagnostic"; then ok=1; else ok=0; fi ;;
    *.py) if python3 -B -c 'import ast,sys; ast.parse(open(sys.argv[1]).read())' "$f" 2>"$diagnostic"
          then ok=1; else ok=0; fi ;;
    *)
      printf '  FAIL  %s\n' "$f"
      printf '          UNRECOGNIZED EXTENSION -- this script knows how to parse .sh, .sbatch\n'
      printf '          and .py. It used to `return 0` here, BEFORE counting the file, so a\n'
      printf '          call naming anything else printed "0 file(s) OK" and exited 0. Teach\n'
      printf '          the case block the new extension; do not rename the file to get past\n'
      printf '          this.\n'
      n=$((n + 1)); fail=$((fail + 1))
      return 0 ;;
  esac
  n=$((n + 1))
  if [ "$ok" = 1 ]; then
    printf '  ok    %s\n' "$f"
  else
    printf '  FAIL  %s\n' "$f"
    sed 's/^/          /' "$diagnostic"
    fail=$((fail + 1))
  fi
  rm -f "$diagnostic"
}
if [ $# -gt 0 ]; then
  for f in "$@"; do check "$f"; done
else
  # Read tracked harness paths from the Git index, at any depth. This avoids
  # walking large build/campaign directories on a shared filesystem. Explicit
  # arguments above also check newly created scripts before they are staged.
  if ! git ls-files -z -- '*.sh' '*.py' '*.sbatch' > "$diagnostic.files"; then
    echo "harness syntax: cannot read tracked file list"
    exit 1
  fi
  while IFS= read -r -d '' f; do
    if [ "$n" -ge 512 ]; then
      echo "harness syntax: tracked script count exceeds the 512-file limit"
      exit 1
    fi
    check "$f"
  done < "$diagnostic.files"
fi
echo
# ZERO FILES IS A FAILURE [I13]. "Nothing matched" and "everything passed" printed
# the same line and the same exit status, which is how `./check_harness_syntax.sh
# slurm/tree_nodeagg.sbatch` was once read as a pass while checking nothing at all.
if [ "$n" -eq 0 ]; then
  echo "harness syntax: NO FILES CHECKED -- refusing to report success."
  echo "  Either the argument list matched nothing, or the Git index contained no harness scripts."
  echo "  A gate that passes by not running is the defect this file exists against."
  exit 1
fi
if [ "$fail" -eq 0 ]; then
  echo "harness syntax: $n file(s) OK"
else
  echo "harness syntax: $fail of $n FAILED"
fi
exit $((fail > 0))
