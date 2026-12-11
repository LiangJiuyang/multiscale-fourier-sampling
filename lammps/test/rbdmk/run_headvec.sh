#!/usr/bin/env bash
# Paired numerics gate for the vectorized near-field head kernels and -- since
# the 2026-08-11 icpx migration added an SVML arm to it -- for the near TAIL's
# transcendental backend as well. This script is what caught the fused-sincos
# miscompilation described in the `inlined` arm below, and it caught it because it
# runs three code paths against each other IN ONE BINARY and only two of them use
# SVML. It is also what proved the 2026-08-12 fix, so both facts now live here:
# the shipping out-of-line fused form PASSES and the inlined form STILL FAILS.
#
# FIVE ARMS (three under gcc):
#   plain      the shipping build -- AVX-512 kernels present, reached via the
#              target attribute and the __builtin_cpu_supports dispatch, and
#              whatever 16-lane sincos the toolchain has in rbdmk_sincos_f: since
#              2026-08-12 the FUSED SVML _mm512_sincos_ps behind the out-of-line
#              boundary under icpx, scalar libm under gcc. The near tail has no
#              libmvec arm, and that half of the old lead is CANCELLED under the
#              icpx directive because it would buy a toolchain nobody ships.
#   noavx512   -DRBDMK_NO_AVX512, which compiles the head intrinsics out
#              entirely. This is what proves the PORTABLE fallback is a real code
#              path and not just a branch nobody takes: on this build mode 2
#              resolves to mode 1 and the whole suite runs on the scalar kernels.
#              NOTE it is NOT a scalar-transcendental arm under icpx -- SVML's
#              guard is RBDMK_ENABLE_SVML && __INTEL_LLVM_COMPILER && __AVX512F__
#              and does not mention the target attribute. Calling this "the
#              scalar arm" was wrong in run_farvec.sh's header and would be wrong
#              here; see `scalar` below, which is one in every toolchain.
#   nofused    -DRBDMK_NO_FUSED_SINCOS_NEAR, the opt-OUT: the SEPARATE
#              _mm512_sin_ps/_mm512_cos_ps pair the near tail shipped until
#              2026-08-12. Must PASS. It is the fallback a toolchain without a
#              working fused sincos would take, so it has to stay a live code
#              path and not a comment.
#   inlined    -DRBDMK_FUSED_SINCOS_NEAR_INLINED. THE ARM THAT MUST FAIL. It is
#              the SAME fused intrinsic as `plain`, differing only in being
#              INLINED at the caller instead of reached through the out-of-line
#              boundary -- and that difference is the whole 2026-08-11 revert.
#              Measured: the TAIL-only rows read 0.000e+00 at -O0 and 1.000e+00
#              at -O1/-O2/-O3, because a caller float (`qa`, i.e. (float)q[i])
#              kept live in a vector register across the inlined call is
#              DESTROYED, and the tail's injected coefficients collapse to ~4e-05
#              of the legacy chain's magnitude. The sincos results themselves are
#              correct to 1 float ulp; see the block at rbdmk_sincos_f in
#              rbdmk_simd.h for the full property bisection. This arm is asserted
#              to fail ON THAT ROW SPECIFICALLY, not by exit code, so a toolchain
#              that FIXES the clobber model is detected too -- and so that some
#              unrelated breakage cannot masquerade as this arm working.
#              Under gcc there is no SVML to fuse, so the arm is skipped.
#   scalar     the TRUE scalar control: -DRBDMK_NO_AVX512 -DRBDMK_NO_LIBMVEC and
#              NO -DRBDMK_ENABLE_SVML, so every vector backend is compiled out
#              and rbdmk_sincos_f resolves to std::cos/std::sin in every
#              toolchain. This is the directive's "scalar arm retained", and the
#              in-binary reference the other arms' floors are read against.
#
# UNDER ICPX THE ARMS GET THE LOCKED PRODUCTION SEMANTICS FLAGS, sourced from
# cmake/Modules/RBDMKProduction.cmake via icpx_flags.sh and not retyped here.
# The old header line "compiled at -O2 with NO -march, the same as production"
# is FALSE in its second half now and has been removed: production carries
# -march=x86-64-v4, and under icpx the SVML guard needs it (__AVX512F__) as well
# as the macro, so an arm with neither silently tests a different backend than
# production ships. The optimization LEVEL stays -O2, which is legitimate
# because -O is not an FP-semantics flag under -fp-model=precise (verified: the
# far gate's row B is identical at -O2 and -O3).
#
# Usage:  ./run_headvec.sh              (gcc, the compiles-only toolchain)
#         CXX=icpx ./run_headvec.sh     (production; the locked flags are added)
#         ORACLE=1 ./run_headvec.sh     (the FP64-head oracle backend)
set -e
cd "$(dirname "$0")"
. ./icpx_flags.sh
SRC=../../src/KSPACE
CXXBIN="${CXX:-g++}"
ICPX=0
case "$CXXBIN" in
  *icpx*|*icpc*) ICPX=1 ;;
  *) if command -v module >/dev/null 2>&1; then module load gcc/13.3.0 >/dev/null 2>&1 || true; fi ;;
esac
if [ "$ICPX" = 1 ]; then
  rbdmk_icpx_env
  ARMFLAGS="$RBDMK_ICPX_GATEFLAGS"
  SCALARARM="$RBDMK_ICPX_SCALARFLAGS"
  echo "icpx arms use the LOCKED set: $ARMFLAGS"
else
  ARMFLAGS="-O2"
  SCALARARM="-O2 -DRBDMK_NO_AVX512 -DRBDMK_NO_LIBMVEC"
fi
CXX="$CXXBIN -std=c++17 -Wall -Wextra -Wno-unknown-pragmas -I$SRC -I../../src"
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

SRCS="$SRC/math_pswf.cpp $SRC/rbdmk_kernels.cpp $SRC/rbdmk_tree.cpp $SRC/rbdmk_far.cpp
      $SRC/rbdmk_near.cpp $SRC/rbdmk_treegeom.cpp"
OUT="${OUT:-/tmp/rbdmk_headvec.$USER}"
[ "${ORACLE:-0}" = "1" ] && OUT="${OUT}.oracle"
mkdir -p "$OUT"
rc=0

# TEE THE AGGREGATE STDOUT INTO $OUT. Without this, the only record of a run is
# whatever a report happened to quote by hand -- and this task published an
# 81/70/0/39 count for the tree suite and a guard pass count that could not be
# checked against any artifact afterwards. A suite that prints its verdict and
# keeps no copy makes its own report unfalsifiable.
exec > >(tee "$OUT/aggregate.log") 2>&1
echo "# run_headvec.sh $(date -Is)  CXX=$CXXBIN  ORACLE=${ORACLE:-0}  host=$(hostname -s)"

# EXPECTED near-tail BACKEND PER ARM, asserted against the banner each binary
# prints. An arm whose label and backend disagree is how `CXX=icpx` spent a whole
# campaign testing libmvec: the row said "the SVML arm", the banner said
# `libmvec-x16`, and nothing compared them.
expect_for() {
  case "$1" in
    plain|noavx512) [ "$ICPX" = 1 ] && echo "svml-fused-x16" || echo "scalar-libm" ;;
    nofused)        [ "$ICPX" = 1 ] && echo "svml-separate-x16" || echo "scalar-libm" ;;
    inlined)        [ "$ICPX" = 1 ] && echo "svml-fused-x16-inlined" || echo "scalar-libm" ;;
    scalar)         echo "scalar-libm" ;;
  esac
}

# THE TAIL-ONLY ROW THE MISCOMPILE ACTUALLY MOVES, extracted by name.
#
# WHY A ROW AND NOT AN EXIT CODE. The `inlined` arm is asserted to FAIL, and until
# 2026-08-12 that assertion read the BINARY'S EXIT STATUS -- which any failure
# satisfies, including a build that aborts on startup, a geometry that never runs,
# or a head-channel regression that has nothing to do with the tail. An arm that
# must fail has to fail FOR ITS OWN REASON, the same standard every FAIL case in
# test_icpx_guard.sh is already held to. The reason here is precise and was
# measured: the vectorized tail's injected coefficients collapse to ~4e-05 of the
# legacy chain's magnitude, which this row reports as relRMS ~1.000e+00.
tail_row() {    # <runlog> -> "STATUS VALUE" for TAIL-only 'inject coeff: avx512 vs legacy'
  awk '/TAIL only/ { f = 1 }
       f && /inject coefficients: avx512 vs legacy/ { print $NF, $(NF - 3); exit }' "$1"
}

for variant in plain noavx512 nofused inlined scalar; do
  # `nofused` and `inlined` are only meaningful under icpx: under gcc there is no
  # SVML for either macro to select and both arms would duplicate `plain`.
  { [ "$variant" = nofused ] || [ "$variant" = inlined ]; } && [ "$ICPX" != 1 ] && continue
  flags="$ARMFLAGS"
  [ "$variant" = noavx512 ] && flags="$ARMFLAGS -DRBDMK_NO_AVX512"
  [ "$variant" = nofused ] && flags="$ARMFLAGS -DRBDMK_NO_FUSED_SINCOS_NEAR"
  [ "$variant" = inlined ] && flags="$ARMFLAGS -DRBDMK_FUSED_SINCOS_NEAR_INLINED"
  [ "$variant" = scalar ] && flags="$SCALARARM"
  echo "########## build: $variant [$flags] ##########"
  # shellcheck disable=SC2086
  $CXX $HEADORACLE $flags test_headvec.cpp $SRCS -o "$OUT/test_headvec.$variant" \
    2>"$OUT/build.$variant.log" ||
    { echo BUILD-FAIL; cat "$OUT/build.$variant.log"; exit 1; }
  # -Wall -Wextra must be CLEAN, not merely non-fatal: a warning here is usually
  # an unused parameter left behind by a guard that removed a kernel.
  if [ -s "$OUT/build.$variant.log" ]; then
    echo "WARNINGS in $variant build:"; cat "$OUT/build.$variant.log"; rc=1
  fi
  armrc=0
  "$OUT/test_headvec.$variant" > "$OUT/run.$variant.log" 2>&1 || armrc=1
  cat "$OUT/run.$variant.log"
  # THE `inlined` ARM IS EXPECTED TO FAIL, AND ITS PASSING IS ALSO A FAILURE.
  #
  # It is the fused intrinsic INLINED at the caller -- the shape adopted and
  # reverted on 2026-08-11 -- and it is retained so that both halves of the
  # 2026-08-12 finding stay pinned: the shipping OUT-OF-LINE form is correct AND
  # the inlined form is still broken. If this arm ever passes, the toolchain has
  # changed and the `noinline` boundary in rbdmk_simd.h can be re-costed (it buys
  # correctness today and costs one call per atom); that is good news which must
  # not be discovered by accident three campaigns later.
  if [ "$variant" = inlined ]; then
    read -r trstat trval <<EOF
$(tail_row "$OUT/run.$variant.log")
EOF
    if [ "$armrc" -eq 0 ]; then
      echo "  UNEXPECTED PASS: the INLINED fused near-tail arm no longer fails."
      echo "  That is potentially GOOD NEWS -- the clobber-model fault recorded at"
      echo "  rbdmk_sincos_f may be fixed in this toolchain, in which case the"
      echo "  noinline boundary is no longer load-bearing and the call per atom"
      echo "  can be given back. Re-derive the near floors, re-run the full gate"
      echo "  wave, and only then change the shape. Do NOT simply delete this arm."
      rc=1
    elif [ "$trstat" != FAIL ]; then
      echo "  arm failed, BUT NOT FOR ITS OWN REASON. The TAIL-only"
      echo "  'inject coefficients: avx512 vs legacy' row reads '$trstat $trval',"
      echo "  not FAIL. Something else in this binary is broken and this arm's"
      echo "  failure is no longer evidence about the inlined fused sincos."
      rc=1
    else
      # The fault's signature is a COLLAPSE to ~zero, i.e. relRMS ~1. A row that
      # fails at 3e-07 would be an ordinary numerics regression wearing this
      # arm's name.
      if awk -v v="$trval" 'BEGIN { exit !(v + 0 > 0.5) }'; then
        echo "  arm FAILED AS REQUIRED, on its own row: TAIL-only avx512-vs-legacy"
        echo "  relRMS = $trval (~1.0 = the vectorized tail's coefficients collapse"
        echo "  to ~zero; rbdmk_simd.h has the mechanism)."
      else
        echo "  arm failed on the right row but at relRMS $trval, NOT the ~1.0"
        echo "  collapse this arm exists to pin. That is a different defect."
        rc=1
      fi
    fi
  else
    [ "$armrc" -ne 0 ] && rc=1
  fi
  want=$(expect_for "$variant")
  got=$(sed -n 's/.*near-tail sincos=\([a-z0-9-]*\).*/\1/p' "$OUT/run.$variant.log" | head -1)
  if [ -n "$want" ] && [ "$got" != "$want" ]; then
    echo "  ARM MISLABELLED: '$variant' expected near-tail sincos=$want but the"
    echo "  binary reports sincos=$got. The row would be published under the"
    echo "  wrong backend."
    rc=1
  else
    echo "  arm backend verified: near-tail sincos=$got"
  fi
  echo
done
exit $rc
