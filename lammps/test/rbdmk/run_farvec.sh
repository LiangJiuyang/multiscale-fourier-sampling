#!/usr/bin/env bash
# Paired numerics gate for the FP32 + AVX-512 far field. See test_farvec.cpp for
# what the five rows measure and why they are separated.
#
# FOUR BUILDS, ALL REQUIRED, because the far channel now has three independent
# compile-time axes and a floor measured on only one of them is a floor nobody
# can rely on:
#
#   plain       the shipping build -- FP32 kernels, AVX-512 through the target
#               attribute + __builtin_cpu_supports dispatch, and whatever 16-lane
#               sincos the toolchain has (libmvec under gcc, SVML under icpx).
#   noavx512    -DRBDMK_NO_AVX512. Compiles the intrinsics out entirely, so the
#               PORTABLE far kernels are a code path that runs rather than a
#               branch nobody takes. Under GCC it also removes the libmvec path
#               (which is gated on the AVX-512 target attribute) -- but under ICPX
#               it does NOT remove SVML, whose guard is
#               RBDMK_ENABLE_SVML && __INTEL_LLVM_COMPILER && __AVX512F__ and does
#               not mention the target attribute. This arm is therefore NOT a
#               scalar arm under icpx, and calling it one (as this header did) was
#               wrong. See `scalar` below, which is one in every toolchain.
#   scalar      the TRUE scalar control: -DRBDMK_NO_AVX512 -DRBDMK_NO_LIBMVEC and
#               NO -DRBDMK_ENABLE_SVML, so all three vector backends are compiled
#               out and rbdmk_far_sincos16 resolves to std::cos/std::sin in every
#               toolchain. This is the in-binary reference the other arms' floors
#               are read against, and the directive's "scalar arm retained".
#   nolibmvec   -DRBDMK_NO_LIBMVEC with the AVX-512 kernels still in. Isolates
#               the transcendental backend from the algebra: if a floor moves
#               between `plain` and this, it is the vector sincos and not the
#               kernels. Under icpx this build is a no-op (SVML wins the guard
#               chain) and it says so.
#   nofused     -DRBDMK_NO_FUSED_SINCOS. The A/B on the re-opened landmine: the
#               fused `_mm512_sincos_ps` versus the separate `_mm512_sin_ps` /
#               `_mm512_cos_ps` entry points (rbdmk_simd.h's rbdmk_sincos note
#               records a reproduced FP64 failure with the fused form). Under gcc
#               this build is a no-op -- there is no SVML to fuse -- and the
#               banner line each binary prints says which backend it holds, so
#               the row is never ambiguous about what it measured.
#   oracle      ORACLE=1 => -DRBDMK_HEAD_FP64_ORACLE, which rbdmk_far.h makes
#               imply -DRBDMK_FAR_FP64_ORACLE. Here PRODUCTION is FP64, so rows A
#               and B compare the FP64 oracle against itself and must be EXACT.
#               That is the point: it proves the oracle arm is genuinely the same
#               numbers the FP32 arm is measured against, rather than a second
#               approximation.
#
# Compiled at -O2, the same as run_tests.sh. NOT "with no -march, the same as
# production": production carries -march=x86-64-v4, and under icpx the SVML guard
# needs it (__AVX512F__) as well as the macro. -O2 against production's -O3 is
# fine because -O is not an FP-semantics flag under -fp-model=precise -- verified,
# not assumed: row B below is 1.369e-07 / 1.346e-07 at both levels.
#
# Usage:  ./run_farvec.sh            (the three FP32 builds)
#         ORACLE=1 ./run_farvec.sh   (the FP64-far oracle build)
#         CXX=icpx ./run_farvec.sh   (SVML; see the ICPX block below for why this
#                                     needs -DRBDMK_ENABLE_SVML and an -march)
set -e
cd "$(dirname "$0")"
if command -v module >/dev/null 2>&1; then
  module load gcc/13.3.0 >/dev/null 2>&1 || true
fi
SRC=../../src/KSPACE
# -Wno-unknown-pragmas: math_pswf.cpp carries `#pragma omp critical` guards and
# this gate builds without -fopenmp, so gcc warns seven times about pragmas it is
# correctly ignoring. That is a build-configuration artefact of compiling a
# LAMMPS source outside LAMMPS, not a defect, and leaving it in would make the
# empty-stderr check below (which is how an unused-parameter left behind by a
# guard gets caught) permanently red and therefore useless.
# ---- ICPX NEEDS TWO THINGS THIS SCRIPT USED TO WITHHOLD --------------------
# rbdmk_simd.h gates SVML on
#     defined(RBDMK_ENABLE_SVML) && defined(__INTEL_LLVM_COMPILER) && defined(__AVX512F__)
# so a plain `CXX=icpx ./run_farvec.sh` at -O2 with no -march satisfies NEITHER the
# macro nor __AVX512F__, silently falls through to the libmvec branch, and tests gcc's
# backend with Intel's compiler. The banner said `libmvec-x16` all along; nobody read
# it. Both are supplied here, mirroring the production icpx build's own flags
# (build-icpx-mpi: -march=x86-64-v4 -fp-model=precise -DRBDMK_ENABLE_SVML), and the
# per-arm backend assertion below now makes an arm that does not get what it asked for
# a FAILURE rather than a mislabelled row.
# THE LOCKED SET, SOURCED, NOT RETYPED (2026-08-11). This block used to hard-code
# `-DRBDMK_ENABLE_SVML -march=x86-64-v4 -fp-model=precise` and it was wrong in two
# ways that a hand-typed subset is always going to be wrong in:
#   1. it OMITTED -qopt-zmm-usage=high, so this gate's "SVML" arm carried the
#      256-bit __svml_sincosf8_l9 body while production ships the 512-bit _z0.
#      (The row-B floor happens to be identical either way -- same algorithm, same
#      ~1-ulp SVML -- but the gate was not testing what production ships, and
#      "happens to be identical" is a measurement, not a licence.)
#   2. it never set up the icpx ENVIRONMENT, so `CXX=icpx ./run_farvec.sh` from a
#      shell without the oneAPI module loaded died with `icpx: command not found`
#      at the first build. It worked interactively only because whoever ran it had
#      the module loaded already -- the gate passed for the person who wrote it and
#      failed in every automated wave.
# Both are why the flag values now have exactly one home
# (cmake/Modules/RBDMKProduction.cmake) and the module gotchas one function.
. ./icpx_flags.sh
CXXBIN="${CXX:-g++}"
ICPXFLAGS=""
case "$CXXBIN" in
  *icpx*|*icpc*)
    rbdmk_icpx_env
    ICPXFLAGS="$RBDMK_ICPX_SEMANTICS -D$RBDMK_ICPX_SVMLDEF"
    echo "icpx arms use the LOCKED set: $ICPXFLAGS" ;;
esac
CXX="$CXXBIN -std=c++17 -O2 -Wall -Wextra -Wno-unknown-pragmas -I$SRC -I../../src"
HEADORACLE=""
if [ "${ORACLE:-0}" = "1" ]; then
  HEADORACLE="-DRBDMK_HEAD_FP64_ORACLE"
  echo "ORACLE=1: every binary below is built with $HEADORACLE"
  echo "          (rbdmk_far.h makes that imply RBDMK_FAR_FP64_ORACLE, so the far"
  echo "           channel is FP64 here and rows A/B must come out EXACT)"
fi

# rbdmk_far.cpp is the only source under test; rbdmk_kernels/math_pswf supply the
# PSWF weight w(k) that init() needs. Deliberately NOT the near field or the
# tree: the far channel has no dependency on either (it includes neither header),
# which is itself part of what this gate documents.
SRCS="$SRC/math_pswf.cpp $SRC/rbdmk_kernels.cpp $SRC/rbdmk_far.cpp"
OUT="${OUT:-/tmp/rbdmk_farvec.$USER}"
[ "${ORACLE:-0}" = "1" ] && OUT="${OUT}.oracle"
mkdir -p "$OUT"
rc=0
# TEE THE AGGREGATE STDOUT (see run_headvec.sh for why: a suite whose verdict
# exists only in a report someone typed cannot be checked afterwards).
exec > >(tee "$OUT/aggregate.log") 2>&1
echo "# run_farvec.sh $(date -Is)  CXX=$CXXBIN  ORACLE=${ORACLE:-0}  host=$(hostname -s)"
# EXPECTED BACKEND PER ARM, asserted against the banner each binary prints. An arm
# whose label and backend disagree is how `CXX=icpx` spent a whole campaign testing
# libmvec: the row said "the SVML arm", the banner said `libmvec-x16`, and nothing
# compared them. `*` means "whatever the toolchain has" (the plain arm is toolchain
# dependent by design).
expect_for() {
  case "$1" in
    plain)     [ -n "$ICPXFLAGS" ] && echo "svml-fused-x16" || echo "libmvec-x16" ;;
    nofused)   [ -n "$ICPXFLAGS" ] && echo "svml-separate-x16" || echo "libmvec-x16" ;;
    nolibmvec) [ -n "$ICPXFLAGS" ] && echo "svml-fused-x16" || echo "scalar-libm" ;;
    noavx512)  [ -n "$ICPXFLAGS" ] && echo "svml-fused-x16" || echo "scalar-libm" ;;
    scalar)    echo "scalar-libm" ;;
  esac
}
for variant in plain noavx512 nolibmvec nofused scalar; do
  flags=""; armsvml="$ICPXFLAGS"
  [ "$variant" = noavx512 ] && flags="-DRBDMK_NO_AVX512"
  [ "$variant" = nolibmvec ] && flags="-DRBDMK_NO_LIBMVEC"
  [ "$variant" = nofused ] && flags="-DRBDMK_NO_FUSED_SINCOS"
  # The TRUE scalar arm drops RBDMK_ENABLE_SVML as well, which is the only way to
  # switch SVML off -- there is no RBDMK_NO_SVML, and -DRBDMK_NO_AVX512 does not
  # touch it. Keep the -march/-fp-model so the arm differs from `plain` in the
  # BACKEND and nothing else.
  if [ "$variant" = scalar ]; then
    flags="-DRBDMK_NO_AVX512 -DRBDMK_NO_LIBMVEC"
    armsvml="${ICPXFLAGS//-D$RBDMK_ICPX_SVMLDEF/}"
  fi
  echo "########## build: $variant ${flags:-(none)} ${armsvml:+[$armsvml]} ##########"
  $CXX $HEADORACLE $armsvml $flags test_farvec.cpp $SRCS -o "$OUT/test_farvec.$variant" \
    2>"$OUT/build.$variant.log" ||
    { echo BUILD-FAIL; cat "$OUT/build.$variant.log"; exit 1; }
  # -Wall -Wextra must be CLEAN, not merely non-fatal: a warning here is usually
  # an unused parameter left behind by a guard that removed a kernel.
  if [ -s "$OUT/build.$variant.log" ]; then
    echo "WARNINGS in $variant build:"; cat "$OUT/build.$variant.log"; rc=1
  fi
  "$OUT/test_farvec.$variant" > "$OUT/run.$variant.log" 2>&1 || rc=1
  cat "$OUT/run.$variant.log"
  # THE ARM MUST HAVE GOT THE BACKEND ITS LABEL CLAIMS.
  want=$(expect_for "$variant")
  got=$(sed -n 's/.*sincos=\([a-z0-9-]*\).*/\1/p' "$OUT/run.$variant.log" | head -1)
  if [ -n "$want" ] && [ "$got" != "$want" ]; then
    echo "  ARM MISLABELLED: '$variant' expected sincos=$want but the binary reports"
    echo "  sincos=$got. The row would be published under the wrong backend."
    rc=1
  else
    echo "  arm backend verified: sincos=$got"
  fi
  echo
done

# ===========================================================================
# THE -O SWEEP, AND IT IS NOT OPTIONAL DILIGENCE -- IT IS THE GATE FOR A
# MEASURED, CURRENTLY-LIVE ICPX MISCOMPILE.
# ===========================================================================
# The fused far passes hold five live zmm across an SVML sincos call. Inlined,
# icpx 2025.0.4 does not honour the ABI clobber set there and the caller's live
# values come back as garbage: rbdmk_far_sfpass_avx512 was CORRECT at -O0 and
# O(1) WRONG at -O1/-O2/-O3 before rbdmk_far_sincos16_reg was given `noinline`
# (the -O table and the mechanism are at that function; the corrected mechanism
# is task-fusedtail-report.md's).
#
# TWO THINGS THIS SWEEP DOES THAT THE FIVE BUILDS ABOVE CANNOT:
#   1. It varies -O, which is the axis the fault lives on. Every arm above is -O2.
#   2. It RECORDS the FAIL-FIRST arm (-DRBDMK_FAR_INLINE_SINCOS, which drops the
#      attribute), so the state of the hazard is visible on every run.
#
# ***THE FAIL-FIRST ARM IS RECORDED, NOT REQUIRED, AND THE REASON IS A FINDING THAT
# WEAKENS THE CASE FOR THE BOUNDARY RATHER THAN STRENGTHENING IT.***
#
# It DID fire on the UNTILED kernel (`c09dd98`, before `0ddd622`): phase formed in a
# register immediately before the call with kx/ky/kz live across it computed O(1)
# garbage at -O1/-O2/-O3 and was correct at -O0. After the phases were TILED THROUGH A
# STACK BUFFER (rbdmk_far_sincos_tile -- done for PERFORMANCE, not for safety) the
# same flag NO LONGER REPRODUCES the fault AT ANY CALL SITE OR ANY -O LEVEL, and the
# object check above confirms the intrinsic really was inlined when it did not fire.
#
# WHAT THAT DOES AND DOES NOT LICENCE, stated plainly because an earlier draft of this
# comment got it wrong:
#
#   * It does NOT establish that "production's call context is lucky". On the tiled
#     shape NOTHING fires, so the probe cannot distinguish a lucky production context
#     from a shape that does not express the fault at all. Any claim that the fault
#     "reached a direct call site but not production" is UNTILED-ERA evidence and must
#     be labelled as such wherever it appears.
#   * It does NOT establish that the boundary is unnecessary either. The fault was
#     real and measured in this kernel one revision ago; the tiling that hid it was
#     not designed to fix it and nothing guarantees the next edit keeps hiding it.
#   * So the boundary is INSURANCE AGAINST A FAULT THAT IS NOT CURRENTLY REPRODUCIBLE
#     AT ALL. An archival sweep of 3 kernel shapes x 4 -O levels x {boundary, none} --
#     including `prerebase`, the exact state the fault was first seen in -- came out
#     24/24 CORRECT on the original node, and clean on worker6060 too
#     (farrbe-data/clobber_nonreproduction.ccmlin078.log). The fault was observed; it
#     cannot be re-derived; what changed is not known.
#   * AND THE BOUNDARY COSTS ~1 %, NOT 1.18x: 1.132 with it against 1.119 without,
#     same tiled kernel, same run, adjacent
#     (farrbe-data/bench_farkernel.worker6060.log). The 1.18x that used to be quoted
#     compared tiled+boundary against UNTILED+no-boundary -- two changes at once. So
#     there is no owner trade here: insurance against an unreproducible fault for one
#     percent is simply kept.
#   * requiring the arm to FAIL would make this suite red on correct code. A gate that
#     fails on good news gets deleted, so the arm prints its state loudly, asserts the
#     OBJECT matches its label, and does not set the exit code.
#
# ROW W IS NOT AN "ALWAYS-ON DETECTOR" AND MUST NOT BE DESCRIBED AS ONE. It is a
# bitwise check on pass 1's zero-k structure factor (W1) and on pass 2's accumulators
# (W2). It detected the untiled fault; it has NEVER been shown to fail in the shipping
# shape, because in the shipping shape nothing does. It is the detector IF the fault
# returns in a form that touches those values -- a reasonable bet, not a proof. The
# mechanism is still demonstrated live in this compiler by the NEAR tail's own
# fail-first arm in run_headvec.sh, which is where "the fault is real today" is proved.
#
# GCC IS SKIPPED HERE ON PURPOSE, and the reason is not toolchain politics: gcc
# reaches libmvec, not SVML, and cannot express the fault at any -O level
# (measured: correct at -O2 with the inlined form). A sweep that passed under gcc
# would be reporting that the fault is absent when it is merely unreachable.
if [ -n "$ICPXFLAGS" ]; then
  echo "########## -O SWEEP (icpx only; the fault is SVML-specific) ##########"
  for O in -O0 -O1 -O2 -O3; do
    for arm in shipping failfirst; do
      extra=""
      [ "$arm" = failfirst ] && extra="-DRBDMK_FAR_INLINE_SINCOS"
      bin="$OUT/test_farvec.O${O#-O}.$arm"
      $CXXBIN -std=c++17 $O -Wall -Wextra -Wno-unknown-pragmas -I$SRC -I../../src \
        $HEADORACLE $ICPXFLAGS $extra test_farvec.cpp $SRCS -o "$bin" \
        2>"$bin.build.log" || { echo "  BUILD-FAIL $O $arm"; cat "$bin.build.log"; rc=1; continue; }
      # THE OBJECT MUST AGREE WITH THE ARM'S LABEL. -DRBDMK_FAR_INLINE_SINCOS makes
      # the boundary `always_inline`, so a fail-first binary must define NO
      # `rbdmk_far_sincos_tile` and a shipping one MUST define it. Without this, a
      # green fail-first arm was ambiguous between "inlined and correct" and "the
      # compiler declined to inline, so nothing was tested" -- and the whole point of
      # the arm is to distinguish those. `|| true` because grep's empty result is a
      # legitimate outcome here, not an error (the grep-status trap this tree has hit
      # three times).
      nsym=$(nm "$bin" 2>/dev/null | grep -c rbdmk_far_sincos_tile || true)
      case "$arm:$nsym" in
        shipping:0) echo "  $O shipping: THE BOUNDARY SYMBOL IS ABSENT from a shipping"
                    echo "     build -- noinline was dropped or inlined through (LTO?)."
                    rc=1 ;;
        failfirst:0) : ;;   # correct: forced inline, no out-of-line definition
        failfirst:*) echo "  $O failfirst: the boundary symbol is STILL DEFINED ($nsym), so"
                     echo "     always_inline did not take and this arm tested nothing."
                     rc=1 ;;
      esac
      if "$bin" > "$bin.log" 2>&1; then verdict=PASS; else verdict=FAIL; fi
      floor=$(sed -n 's/.*force relRMS  FP32 vs FP64 oracle, LARGEST DECK *\([0-9.e+-]*\).*/\1/p' \
              "$bin.log" | head -1)
      printf "  %-4s %-10s %s   row-B force floor %s\n" "$O" "$arm" "$verdict" "${floor:-?}"
      case "$arm:$O:$verdict" in
        # The shipping arm must be green everywhere. This is the actual gate.
        shipping:*:FAIL)
          echo "    ^^ THE SHIPPING FAR FIELD IS WRONG AT $O. Do not ship this build."
          rc=1 ;;
        # The fail-first arm is RECORDED, not required -- see this block's header.
        # FIRING means the boundary is provably load-bearing in today's shape.
        # NOT firing means the TILED shape does not express the fault under this
        # compiler, which is the 2026-08-12 measurement and is NOT a licence to
        # remove the boundary.
        failfirst:*:FAIL)
          echo "    ^^ fail-first FIRED: the boundary is provably load-bearing here." ;;
        failfirst:*:PASS)
          echo "    ^^ fail-first did NOT fire, AND THE OBJECT CONFIRMS IT WAS INLINED"
          echo "       (boundary symbol absent, checked above). So this is a MEANINGFUL"
          echo "       negative: the TILED shape does not express the clobber fault under"
          echo "       this compiler even with the intrinsic force-inlined. The UNTILED"
          echo "       shape DID, at -O1/-O2/-O3 (see rbdmk_far_sincos16_reg's -O table)."
          echo "       CONSEQUENCE, stated rather than glossed: on the SHIPPING shape the"
          echo "       fault is currently UNREPRODUCIBLE AT ANY CALL SITE, so there is no"
          echo "       evidence either way about production's call context, and the"
          echo "       boundary is insurance against a fault last seen in an earlier"
          echo "       revision of this kernel. Row W is the detector IF it returns; it"
          echo "       has NOT been shown to fail in the shipping shape. Retiring the"
          echo "       boundary costs ~1% on this shape (1.132 vs 1.119), so it is kept"
          echo "       without an owner trade. See this block's header." ;;
      esac
    done
  done
  echo
else
  echo "########## -O SWEEP SKIPPED: not an icpx run ##########"
  echo "(gcc cannot express the fault -- it reaches libmvec, not SVML -- so this is"
  echo " a real gap in a gcc-only run and NOT a clean bill of health. The sweep must"
  echo " be run with CXX=icpx before any production claim.)"
  echo
fi
exit $rc
