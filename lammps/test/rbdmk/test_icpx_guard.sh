#!/usr/bin/env bash
# ============================================================================
#  FAIL-FIRST TEST FOR THE PRODUCTION-BUILD GUARD.  "Demonstrate it has teeth."
# ============================================================================
#
#   ./test_icpx_guard.sh
#
# A build-time assertion that has never been RUN is not an assertion -- that
# lesson is recorded in test/rbdmk/slurm/build_rbe_bench.sh, where a guard sat in
# the tree for weeks testing the wrong thing because the three builds it checked
# already existed and the script was never executed end to end. So every arm of
# the production guard gets a case here that MUST FAIL, and the suite fails if
# any of them passes.
#
#   A  the correct production configuration                 -> verifier PASSES
#   B  -qopt-zmm-usage=high removed (the narrow 256-bit SVML) -> verifier FAILS
#   C  -DRBDMK_ENABLE_SVML removed                          -> verifier FAILS
#   D  RBDMK_PRODUCTION_BUILD=ON with g++                   -> CONFIGURE fails
#   E  -DRBDMK_NO_FUSED_SINCOS_NEAR (near tail loses its fused form) -> FAILS
#   E' -DRBDMK_NO_FUSED_SINCOS (far field loses its fused form)     -> FAILS
#   E" -DRBDMK_FUSED_SINCOS_NEAR_INLINED (fused but INLINED)        -> FAILS
#   F  gcc objects in a "production" directory              -> verifier FAILS
#   G  an -march below AVX-512                              -> verifier FAILS
#   J  -O0 with the locked semantics intact                 -> verifier FAILS
#   K  two good icpx objects + gcc-built rbdmk siblings     -> verifier FAILS
#   H  the POST_BUILD/ctest wiring exists in the module     -> grep
#   I  a value-unsafe -fp-model                             -> verifier FAILS
#
# A-D are the owner's spec (icpx_check.md section 7); E-G are the other ways this
# tree has actually lost the property, added because each of them was observed
# rather than imagined.
#
# J AND K ARE THE C0b PAIR AND THEY ARE A DIFFERENT KIND OF CASE. Every other
# failure here changes the CODEGEN; J and K do not, which is why a verifier that
# read only object symbols PASSED both of them (measured 2026-08-13, along with
# -Og, -march=native, and a bare directory holding two hand-compiled objects).
# The check they assert reads the DRIVER-NORMALIZED command line back out of each
# object's `.GCC.command.line` section, and the producer of every rbdmk_*.cpp.o
# rather than only the two with a transcendental in them.
#
# ONE MORE THING THE SUITE COULD NOT SEE UNTIL 2026-08-13. Case Er sat green for
# 50 minutes and then went RED for 14 commits, because a `~1 %` in prose made the
# far-field message raise TypeError -- and nothing calls this suite, so nobody
# read the count. The verifier now self-tests every one of its own %-format
# literals before it reads a single object (selftest_message_formats()), which
# turns that class of bug into an immediate named failure with no build needed.
#
# THE E FAMILY IS THE SHARPEST, AND ITS SHAPE CHANGED ON 2026-08-12. Until then
# the near tail shipped the SEPARATE entry points because the fused
# `_mm512_sincos_ps` miscompiled there, so E asserted that the fused form was
# REJECTED in the near unit and E' asserted it was REQUIRED in the far one -- two
# mirrors, so that "make them consistent" could not ship the broken one. The fused
# form is now correct in BOTH units, because in the near tail it sits behind an
# OUT-OF-LINE call boundary; the fault was never the intrinsic, it was a caller
# float destroyed in a vector register across an INLINED call (rbdmk_simd.h has the
# measurement). So the mirrors are now E and E' (each unit must keep its fused
# form) and the shape itself gets its own case, E": fused AND inlined must be
# rejected. E" is asserted on the verifier's SHAPE check (the defined boundary
# symbol) and not on its ISA-pin check, even though an inlined build currently
# trips BOTH -- the pin fires only because this icpx emits the unsuffixed iface
# from inlined sites, which is a compiler accident, while the shape check is about
# the thing that is actually wrong. A LAMMPS timing table cannot
# see any of this -- the broken tail computes near-zeros and so runs FASTER.
# F is the recorded mpicxx/OMPI_CXX fallback; G is how the SVML guard's
# __AVX512F__ leg fails with nothing else changing.
#
# A-C AND E-G COMPILE ONLY THE THREE CHECKED RBDMK TRANSLATION UNITS (far, near and,
# since 2026-10-09, grid -- whose spread/interp kernels carry the one vector-width
# check; cases M, N, O below), not all of LAMMPS.
# The verifier reads OBJECTS, so an object directory is a faithful subject and a
# full build per case would cost ~40 minutes for no extra coverage. D does run a
# real cmake configure, because what it tests IS the configure.
set -eo pipefail
SDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SDIR/../.." && pwd)"
. "$SDIR/icpx_flags.sh"
VERIFY="$REPO/tools/verify_rbdmk_codegen.py"
WORK="${WORK:-${TMPDIR:-/tmp}/rbdmk_icpx_guard.$USER}"
SRC="$REPO/src/KSPACE"
rm -rf "$WORK"; mkdir -p "$WORK"
rbdmk_icpx_env
echo "$(icpx --version | head -1)"
echo

rc=0
pass=0
fail=0

# build_case <name> <extra flags...>  -- two objects into $WORK/<name>/
#
# $RBDMK_ICPX_RECORD (-frecord-command-line) is passed to EVERY case, including the
# ones expected to fail, because the verifier now reads the locked flag set back
# out of the `.GCC.command.line` section it writes and a missing section is itself
# a failure. Without it every case below would fail with "NO RECORDED COMMAND
# LINE" and none would be testing what it says it tests.
build_case() {
  local name=$1; shift
  mkdir -p "$WORK/$name"
  for u in rbdmk_far rbdmk_near rbdmk_grid; do
    # shellcheck disable=SC2086
    icpx -std=c++17 $RBDMK_ICPX_OPT $RBDMK_ICPX_RECORD "$@" -DRBDMK_HAVE_FFTW3F -I"$SRC" -I"$REPO/src" \
         -c "$SRC/$u.cpp" -o "$WORK/$name/$u.cpp.o" 2>"$WORK/$name/$u.log" \
      || { echo "  BUILD FAILED for case $name ($u):"; head -5 "$WORK/$name/$u.log"; return 1; }
  done
}

# grid_case <name> <extra flags...>: case A's far/near objects plus rbdmk_grid.cpp
# rebuilt with the CORRECT production set followed by <extra flags> -- so the far and
# near units are perfect and only the grid unit carries the defect.
grid_case() {
  local name=$1; shift
  mkdir -p "$WORK/$name"
  cp "$WORK/A/rbdmk_far.cpp.o" "$WORK/A/rbdmk_near.cpp.o" "$WORK/$name/"
  # shellcheck disable=SC2086
  icpx -std=c++17 $RBDMK_ICPX_OPT $RBDMK_ICPX_RECORD $RBDMK_ICPX_SEMANTICS -D"$RBDMK_ICPX_SVMLDEF" \
       -DRBDMK_HAVE_FFTW3F "$@" -I"$SRC" -I"$REPO/src" \
       -c "$SRC/rbdmk_grid.cpp" -o "$WORK/$name/rbdmk_grid.cpp.o" 2>"$WORK/$name/rbdmk_grid.log" \
    || { echo "  BUILD FAILED for case $name (rbdmk_grid):"; head -5 "$WORK/$name/rbdmk_grid.log"; return 1; }
}

# expect <name> <PASS|FAIL> <one-line description>
#
# The verifier's exit status is read DIRECTLY and never through a pipe. An
# earlier fail-first check in this tree read `tail`'s status instead of the
# command's and reported success for a case that had failed; the rule since is
# that a status under test is captured from the command itself.
expect() {
  local name=$1 want=$2 desc=$3
  local out status
  out=$(python3 "$VERIFY" --build-dir "$WORK/$name" 2>&1) && status=0 || status=$?
  local got=PASS; [ "$status" -ne 0 ] && got=FAIL
  if [ "$got" = "$want" ]; then
    printf '  ok    %-10s %-8s %s\n' "$name" "$got" "$desc"
    pass=$((pass + 1))
  else
    printf '  WRONG %-10s got %s, expected %s -- %s\n' "$name" "$got" "$want" "$desc"
    echo "$out" | sed 's/^/          | /'
    fail=$((fail + 1)); rc=1
  fi
  # A FAIL case must fail for the RIGHT REASON. A case that fails because the
  # object was missing, or because nm was not found, would score as a pass here
  # and prove nothing -- that is precisely the "assertion that tests the wrong
  # thing" failure this file exists to prevent.
  if [ "$want" = FAIL ] && [ "$got" = FAIL ]; then
    local why
    why=$(printf '%s' "$out" | command grep -c "$4" || true)
    if [ "${why:-0}" -eq 0 ]; then
      printf '        BUT FOR THE WRONG REASON: expected the message to mention %s\n' "$4"
      echo "$out" | sed 's/^/          | /'
      fail=$((fail + 1)); rc=1
    fi
  fi
}

echo "=== A  correct production configuration"
# shellcheck disable=SC2086
build_case A $RBDMK_ICPX_SEMANTICS -D"$RBDMK_ICPX_SVMLDEF"
expect A PASS "fused 16-lane SVML, both units ISA-pinned, near boundary present"

echo "=== B  -qopt-zmm-usage=high REMOVED"
# shellcheck disable=SC2086
build_case B "$RBDMK_ICPX_ARCH" "$RBDMK_ICPX_FPMODEL" -D"$RBDMK_ICPX_SVMLDEF"
expect B FAIL "the 256-bit __svml_sincosf8_l9 body" "NARROW SVML PATH"

echo "=== C  -DRBDMK_ENABLE_SVML REMOVED"
# shellcheck disable=SC2086
build_case C $RBDMK_ICPX_SEMANTICS
expect C FAIL "falls through to libmvec/scalar" "NO SVML SINCOS AT ALL"

echo "=== E  -DRBDMK_NO_FUSED_SINCOS_NEAR (the NEAR tail losing its fused form)"
# shellcheck disable=SC2086
build_case E $RBDMK_ICPX_SEMANTICS -D"$RBDMK_ICPX_SVMLDEF" -DRBDMK_NO_FUSED_SINCOS_NEAR
expect E FAIL "the near tail falling back to separate entry points" "SEPARATE, NOT FUSED"

echo "=== E' -DRBDMK_NO_FUSED_SINCOS (the FAR field losing its fused form)"
# The mirror of E. Both units want the fused form now, so the pair no longer
# guards against "making them consistent" -- E" below is what guards the thing
# that replaced that hazard. The pair is still two cases and not one because the
# two units take DIFFERENT macros and a single case would leave one macro unbuilt.
# shellcheck disable=SC2086
build_case Ep $RBDMK_ICPX_SEMANTICS -D"$RBDMK_ICPX_SVMLDEF" -DRBDMK_NO_FUSED_SINCOS
expect Ep FAIL "the far field falling back to separate entry points" "SEPARATE, NOT FUSED"

echo '=== E" -DRBDMK_FUSED_SINCOS_NEAR_INLINED (fused, but INLINED at the caller)'
# THE CASE THAT COULD NOT EXIST BEFORE, and the one the 2026-08-12 finding needs.
# This build has the RIGHT backend and the WRONG shape. It is caught TWICE today --
# the ISA-pin check fires because an inlined build emits the unsuffixed
# `__svml_sincosf16`, and the boundary check fires because it defines no
# `rbdmk_sincos_f_fused_noinline` -- and this case is deliberately asserted ON THE
# BOUNDARY MESSAGE BY NAME. Two reasons, and the second is the real one:
#   1. a case that accepted EITHER message would still pass with the boundary
#      check deleted, so it would not be testing the check it exists for;
#   2. the ISA-pin catch is a COMPILER ACCIDENT, not a property of the shape.
#      icpx already resolves _z0 statically from the out-of-line site; when a
#      version does the same from inlined sites the pin stops discriminating here,
#      and the boundary check is all that is left. This case must keep failing for
#      the reason that will still be true then.
# shellcheck disable=SC2086
build_case Eq $RBDMK_ICPX_SEMANTICS -D"$RBDMK_ICPX_SVMLDEF" -DRBDMK_FUSED_SINCOS_NEAR_INLINED
expect Eq FAIL "the fused near tail inlined at its call sites, which miscompiles" \
       "INLINED FUSED SINCOS IN THE NEAR TAIL"

echo '=== Er -DRBDMK_FAR_INLINE_SINCOS (the FAR field losing its boundary)'
# THE FAR FIELD'S HALF OF THE 2026-08-12 FINDING, and it is a separate case from E"
# because it is a separate translation unit with a separate message. The far field
# hit the SAME icpx clobber-model fault ONCE (rbdmk_far_sfpass_avx512 holds five live
# zmm across the fused sincos, the apply pass eight): a zero-k mode's structure factor,
# which must be exactly (sum q, 0), computed (-2048.0, 0.0) against (-0.8476, 0.0) at
# -O1/-O2/-O3 and was correct at -O0.
#
# ***THAT OBSERVATION IS NOT CURRENTLY REPRODUCIBLE*** -- 24 of 24 archival cells came
# out correct, including the exact pre-rebase state (see
# farrbe-data/clobber_nonreproduction.ccmlin078.log). So this case does not guard a
# demonstrable fault. It pins the SHAPE (`rbdmk_far_sincos_tile` out of line), which
# costs ~1 % to keep, and it exists so that a future removal of that shape is a
# deliberate act with a red gate rather than a silent edit.
#
# ASSERTED ON THE **FAR** MESSAGE BY NAME, for the reason E" gives and one more of
# its own: before this case existed the two units shared one message text, which
# named the NEAR tail's symbol. A far-field boundary regression would then have
# printed "INLINED FUSED SINCOS IN THE NEAR TAIL" and sent the next reader to the
# wrong file and the wrong experiment. Pinning the message here is what keeps the
# two halves distinguishable.
#
# NOTE the far unit is ISA-PINNED (`require_pinned`), so unlike E" this case may be
# caught by the pin as well. The assertion is on the boundary message regardless --
# same argument: the pin catch is a compiler accident and the boundary check is the
# property that will still be true when the accident stops.
# shellcheck disable=SC2086
build_case Er $RBDMK_ICPX_SEMANTICS -D"$RBDMK_ICPX_SVMLDEF" -DRBDMK_FAR_INLINE_SINCOS
expect Er FAIL "the far field's fused sincos inlined at its call sites" \
       "INLINED FUSED SINCOS IN THE FAR FIELD"

echo "=== F  gcc objects in a directory labelled production"
mkdir -p "$WORK/F"
( module purge >/dev/null 2>&1; module load gcc/13.3.0 >/dev/null 2>&1
  for u in rbdmk_far rbdmk_near; do
    g++ -std=c++17 -O3 -g -march=x86-64-v4 -I"$SRC" -I"$REPO/src" \
        -c "$SRC/$u.cpp" -o "$WORK/F/$u.cpp.o" 2>/dev/null
  done )
expect F FAIL "the mpicxx/OMPI_CXX fallback to g++" "NOT COMPILED BY ICPX"

echo "=== G  -march below AVX-512"
# shellcheck disable=SC2086
build_case G -march=x86-64-v3 "$RBDMK_ICPX_FPMODEL" -D"$RBDMK_ICPX_SVMLDEF"
expect G FAIL "the SVML guard's __AVX512F__ leg fails" "NO SVML SINCOS AT ALL"

# ---------------------------------------------------------------------------
# J AND K ARE THE TWO C0b DIRECTIONS: "the verifier PASSes on a build that is not
# a production build". Both were MEASURED PASSING on 2026-08-13, before the
# recorded-command-line and producer-sweep checks existed, which is why they are
# cases and not comments. Every other case here changes the CODEGEN; these two do
# not -- the two sincos call sites are byte-identical in a -O0 build and untouched
# by what compiled the OTHER ten rbdmk translation units. They are the shape of
# defect that a symbol-only verifier is structurally unable to see.
echo "=== J  -O0 (a DEBUG build with the locked semantics otherwise intact)"
# The locked -O3 is still passed first by build_case; -O0 lands after it and the
# LAST -O wins, which is exactly the override this case is about.
# shellcheck disable=SC2086
build_case J $RBDMK_ICPX_SEMANTICS -D"$RBDMK_ICPX_SVMLDEF" -O0
expect J FAIL "a debug build labelled production" "LOCKED FLAG OVERRIDDEN"

echo "=== K  two good icpx objects next to GCC-BUILT rbdmk siblings"
# UNITS in the verifier lists two of the twelve rbdmk translation units, so this
# is a directory in which ten twelfths of the k-space solver is the
# mpicxx/OMPI_CXX gcc fallback and the two units that ARE inspected are perfect.
# Uses case A's objects, so it depends on A having built (which the suite asserts
# immediately above by expecting A to PASS).
mkdir -p "$WORK/K"
cp "$WORK/A/rbdmk_far.cpp.o" "$WORK/A/rbdmk_near.cpp.o" "$WORK/A/rbdmk_grid.cpp.o" "$WORK/K/"
( module purge >/dev/null 2>&1; module load gcc/13.3.0 >/dev/null 2>&1
  for u in rbdmk_kernels rbdmk_treegeom; do
    g++ -std=c++17 -O3 -g -I"$SRC" -I"$REPO/src" \
        -c "$SRC/$u.cpp" -o "$WORK/K/$u.cpp.o" 2>/dev/null
  done )
expect K FAIL "gcc-built rbdmk siblings beside two perfect icpx units" \
       "NON-ICPX rbdmk OBJECTS"

# ---------------------------------------------------------------------------
# H  THE WIRING ITSELF. Every case above inspects OBJECTS, so all nine would stay
# green if someone deleted the POST_BUILD command and the add_test that CAUSE the
# verifier to run -- the suite would keep proving the verifier works while nothing
# invoked it. That is the same shape as the enable_testing()-inside-a-function bug
# this module was written after (ctest reported "No tests were found!!!" and EXITED
# 0). A source-level assertion is the only thing that can catch a deleted
# invocation, so this case is deliberately a grep and says so.
echo "=== H  the POST_BUILD + ctest wiring must EXIST in the module"
MOD="$REPO/cmake/Modules/RBDMKProduction.cmake"
wiring_ok=1
for pat in 'add_custom_command(TARGET lammps POST_BUILD' 'add_test(NAME rbdmk_codegen' 'enable_testing()'; do
  n=$(command grep -c -- "$pat" "$MOD" || true)
  [ "${n:-0}" -ge 1 ] || { echo "  MISSING from RBDMKProduction.cmake: $pat"; wiring_ok=0; }
done
# enable_testing() must be at DIRECTORY scope, i.e. OUTSIDE the finalize function.
# Called inside it, CMake generates no CTestTestfile.cmake at all and ctest exits 0
# with "No tests were found" -- a gate that passes by not existing.
pre=$(awk '/^function\(rbdmk_production_finalize\)/{exit} /enable_testing\(\)/{n++} END{print n+0}' "$MOD")
[ "${pre:-0}" -ge 1 ] || { echo "  enable_testing() is NOT at directory scope (it must precede"; \
                           echo "  function(rbdmk_production_finalize) -- inside it, no CTestTestfile is generated"; \
                           echo "  and ctest reports 'No tests were found!!!' while EXITING 0)"; wiring_ok=0; }
# And the wrapper must refuse a vacuous ctest run.
n=$(command grep -c -- '--no-tests=error' "$REPO/test/rbdmk/build_production_icpx.sh" || true)
[ "${n:-0}" -ge 1 ] || { echo "  build_production_icpx.sh lost --no-tests=error, so a ctest run"; \
                         echo "  finding no tests would report success"; wiring_ok=0; }
if [ "$wiring_ok" = 1 ]; then
  printf '  ok    %-10s %-8s %s\n' H PRESENT "POST_BUILD + add_test + directory-scope enable_testing + --no-tests=error"
  pass=$((pass + 1))
else
  printf '  WRONG %-10s the verifier is not wired to run; the other cases prove it WORKS,\n' H
  printf '        %-10s not that anything CALLS it\n' ""
  fail=$((fail + 1)); rc=1
fi

echo "=== I  a value-unsafe -fp-model (the hole that had no guard)"
# -fp-model is the one locked flag with no fingerprint of its own, and a trailing
# -fp-model=fast (e.g. on CMAKE_CXX_FLAGS_RELEASE, which lands last) passed every
# other case while destroying the scalar control arm. Detected from the object by
# the MASKED/fmod SVML signature -- symbols no intrinsic in this codebase can
# produce, so they can only come from -fapprox-func.
# shellcheck disable=SC2086
build_case I $RBDMK_ICPX_ARCH $RBDMK_ICPX_ZMM -D"$RBDMK_ICPX_SVMLDEF" -fp-model=fast
expect I FAIL "the masked/fmod SVML signature of -fapprox-func" "VALUE-UNSAFE -fp-model"

# ---------------------------------------------------------------------------
# M, N, O  THE GRID UNIT (hybrid DMK Phase 1 Task 5, ruling I14). Far and near are
# case A's perfect objects in all three; only rbdmk_grid.cpp.o is defective.
#   N is the case the width check exists for: -mno-avx512f appended leaves every
#     LOCKED flag intact (the flag check passes), and the 64/128-byte VecT kernels
#     are split into ymm -- 0 zmm in every kernel (measured 2026-10-09).
#   O is -O0: the kernels go out of line and STILL use zmm (12..75 each, measured),
#     so the width check cannot see it; the locked-flag check on the grid object can.
#   M is the vacuous-gate shape: no grid object at all must not read as a pass.
echo "=== M  no rbdmk_grid.cpp.o in the directory"
mkdir -p "$WORK/M"
cp "$WORK/A/rbdmk_far.cpp.o" "$WORK/A/rbdmk_near.cpp.o" "$WORK/M/"
expect M FAIL "the grid unit missing from a production directory" "MISSING OBJECT: no rbdmk_grid.cpp.o"

echo "=== N  rbdmk_grid.cpp with -mno-avx512f appended (locked flags intact)"
grid_case N -mno-avx512f
expect N FAIL "512-bit VecT grid kernels split into ymm" "NARROW GRID KERNEL"

echo "=== O  rbdmk_grid.cpp at -O0"
grid_case O -O0
expect O FAIL "a debug grid object labelled production" "LOCKED FLAG OVERRIDDEN: rbdmk_grid.cpp"

echo "=== D  RBDMK_PRODUCTION_BUILD=ON with g++ -- CONFIGURE must fail"
# Deliberately the SHORTEST possible configure: no packages, no MPI. The point is
# that the compiler check fires before anything else is decided, so a wrong
# toolchain cannot get as far as producing objects to inspect.
dout=$( ( module purge >/dev/null 2>&1
          module load gcc/13.3.0 cmake/3.31.6 >/dev/null 2>&1
          cmake -S "$REPO/cmake" -B "$WORK/D" -D RBDMK_PRODUCTION_BUILD=ON \
                -D CMAKE_CXX_COMPILER=g++ -D CMAKE_C_COMPILER=gcc \
                -D BUILD_MPI=off -D CMAKE_BUILD_TYPE=Release ) 2>&1 ) && dstat=0 || dstat=$?
if [ "$dstat" -ne 0 ] && printf '%s' "$dout" | command grep -q "requires the Intel LLVM compiler"; then
  printf '  ok    %-10s %-8s %s\n' D FAIL "gcc is rejected at configure time, by name"
  pass=$((pass + 1))
else
  printf '  WRONG %-10s configure exited %s -- it must FATAL_ERROR on gcc\n' D "$dstat"
  printf '%s\n' "$dout" | tail -20 | sed 's/^/          | /'
  fail=$((fail + 1)); rc=1
fi

# AND THE MIRROR OF D, because "rejects gcc" is only half the requirement: gcc
# must still BUILD this tree (compiles-only, per the directive). A guard that
# achieved its rejection by breaking the gcc path would pass every case above.
echo "=== D' RBDMK_PRODUCTION_BUILD=OFF with g++ -- configure must SUCCEED"
d2out=$( ( module purge >/dev/null 2>&1
           module load gcc/13.3.0 cmake/3.31.6 >/dev/null 2>&1
           cmake -S "$REPO/cmake" -B "$WORK/D2" \
                 -D CMAKE_CXX_COMPILER=g++ -D CMAKE_C_COMPILER=gcc \
                 -D BUILD_MPI=off -D PKG_KSPACE=on -D CMAKE_BUILD_TYPE=Release ) 2>&1 ) && d2stat=0 || d2stat=$?
if [ "$d2stat" -eq 0 ] && printf '%s' "$d2out" | command grep -q "development/portability build"; then
  printf "  ok    %-10s %-8s %s\n" "D'" PASS "gcc still configures, and is told it is compiles-only"
  pass=$((pass + 1))
else
  printf "  WRONG %-10s configure exited %s, or printed no compiles-only note\n" "D'" "$d2stat"
  printf '%s\n' "$d2out" | tail -20 | sed 's/^/          | /'
  fail=$((fail + 1)); rc=1
fi

echo
echo "guard cases: $pass ok, $fail wrong"
[ "$rc" -eq 0 ] && echo "PRODUCTION GUARD HAS TEETH: every defect is caught, and gcc still builds."
exit $rc
