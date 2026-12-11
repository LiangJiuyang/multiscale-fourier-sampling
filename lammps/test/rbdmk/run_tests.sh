#!/usr/bin/env bash
set -e

# THE HARNESS MUST PARSE BEFORE ANY OF IT RUNS. Two minutes of compute were lost on
# 2026-08-12 to a shell syntax error that a masked `bash -n` had reported as "syntax ok";
# this is one second and it is unconditional. See check_harness_syntax.sh for the three
# instances and the bash gotcha behind all of them.
#
# THE `cd` COMES FIRST [M12]. This block used to precede it, so `./check_harness_
# syntax.sh` resolved against the CALLER's directory: invoked from the repo root it
# exited 1 and misattributed the failure to "the harness does not parse".
cd "$(dirname "$0")"
RTOUT="${RTOUT:-$PWD/build-serial}"
mkdir -p "$RTOUT"
export TMPDIR="$RTOUT/tmp"
mkdir -p "$TMPDIR"
./check_harness_syntax.sh > "$RTOUT/harness_syntax.log" 2>&1 || {
  echo "FATAL: the harness does not parse -- refusing to run any suite."
  cat "$RTOUT/harness_syntax.log"
  exit 1
}
tail -1 "$RTOUT/harness_syntax.log"
SRC=../../src/KSPACE
# NOTE: math_pswf.cpp #includes "math_const.h", which lives in src/ (one level
# above src/KSPACE), not in src/KSPACE itself. That header is self-contained
# (just namespaced double constexpr constants, no further LAMMPS dependencies),
# so the only extra thing needed to build math_pswf.cpp standalone is an
# include path to src/ alongside src/KSPACE. No changes to math_pswf.{h,cpp}
# were needed.
# UNDER ICPX THE LOCKED PRODUCTION SEMANTICS FLAGS ARE ADDED, sourced from
# cmake/Modules/RBDMKProduction.cmake via icpx_flags.sh and never retyped. Without
# them a `CXX=icpx ./run_tests.sh` satisfies NEITHER RBDMK_ENABLE_SVML nor
# __AVX512F__, so rbdmk_simd.h's SVML guard fails on both counts and the suite
# silently tests a different transcendental backend than production ships -- the
# recorded way run_farvec.sh measured libmvec for a whole campaign under an SVML
# label. -O2 is kept (it is not an FP-semantics flag under -fp-model=precise;
# verified, the far gate's row B is identical at -O2 and -O3).
. ./icpx_flags.sh
CXXBIN="${CXX:-g++}"
ICPXARM=""
case "$CXXBIN" in
  *icpx*|*icpc*) rbdmk_icpx_env; ICPXARM="$RBDMK_ICPX_SEMANTICS -D$RBDMK_ICPX_SVMLDEF"
                 echo "icpx: locked set $ICPXARM" ;;
esac
# -DRBDMK_HAVE_FFTW3F: rbdmk_grid's production <float,float> instantiation uses fftwf_* and has no
# double-FFT fallback (ruling I7); the LAMMPS build gets the same define from KSPACE.cmake.
CXX="$CXXBIN -std=c++17 -O2 $ICPXARM -DRBDMK_HAVE_FFTW3F -I$SRC -I../../src"
# ---- head-channel precision: the ORACLE build (FP32-uniform conversion) ------
# ORACLE=1 compiles every binary below with -DRBDMK_HEAD_FP64_ORACLE, i.e. with
# the head channel back at FP64. Production is FP32 for BOTH channels
# ([OWNER OVERRIDE 2026-08-10]; rbdmk_simd.h states the policy), so the DEFAULT
# run of this script gates the shipping precision and ORACLE=1 gates the
# non-default oracle backend the 1e-16-class head checks need. Both are required
# to be green. It is a build flag, never a runtime switch -- a default binary has
# no FP64 head in it to call.
BINSFX=""
HEADORACLE=""
if [ "${ORACLE:-0}" = "1" ]; then
  HEADORACLE="-DRBDMK_HEAD_FP64_ORACLE"
  BINSFX=".oracle"
  echo "ORACLE=1: every binary below is built with $HEADORACLE (FP64 head channel)"
fi


# THE DEFAULT LIST. `for t in "$@"` alone made a bare `./run_tests.sh` a silent no-op: it
# printed nothing, exited 0, and looked exactly like a clean run of everything. That is the
# worst possible failure mode for a test runner, and it is the reason the serial suites had to
# be invoked with an explicit eleven-name argument list every time (and were, in several task
# reports, which is how the gap survived). Explicit arguments still select a subset.
DEFAULT_TESTS=(
  test_pswf_smoke.cpp test_kernels.cpp test_tree.cpp test_box_range.cpp test_far.cpp
  test_far_split.cpp test_near.cpp test_grid.cpp test_twist.cpp test_o2i.cpp test_residual_equiv.cpp
  test_pair_coul_rbdmk.cpp test_npt_rescale.cpp test_halo_plan.cpp test_step_cache.cpp
  test_pair_pack.cpp test_head_run_eval.cpp
)
TESTS=("$@")
[ ${#TESTS[@]} -eq 0 ] && TESTS=("${DEFAULT_TESTS[@]}")

# TEE THE AGGREGATE STDOUT (see run_headvec.sh for why).
exec > >(tee "$RTOUT/aggregate${BINSFX}.log") 2>&1
echo "# run_tests.sh $(date -Is)  CXX=$CXXBIN  ORACLE=${ORACLE:-0}  host=$(hostname -s)"

for t in "${TESTS[@]}"; do
  echo "=== $t ==="
  binary="$RTOUT/${t%.cpp}${BINSFX}.bin"
  build_log="$RTOUT/${t%.cpp}${BINSFX}.build.log"
  gate_flags=()
  case "$t" in
    test_pair_pack.cpp) gate_flags=(-O3 -UNDEBUG) ;;
    test_head_run_eval.cpp) gate_flags=(-UNDEBUG) ;;
  esac
  $CXX "${gate_flags[@]}" $HEADORACLE "$t" "$SRC/math_pswf.cpp" "$SRC/rbdmk_kernels.cpp" "$SRC/rbdmk_tree.cpp" "$SRC/rbdmk_far.cpp" "$SRC/rbdmk_near.cpp" "$SRC/rbdmk_nodeown.cpp" "$SRC/rbdmk_treegeom.cpp" "$SRC/rbdmk_grid.cpp" -lfftw3f -lfftw3 -o "$binary" 2>"$build_log" || { echo BUILD-FAIL; cat "$build_log"; exit 1; }
  if "$binary"; then
    :
  else
    gate_rc=$?
    if [ "$t" = test_pair_pack.cpp ] && [ "$gate_rc" -eq 77 ] && [ -z "$ICPXARM" ]; then
      echo "SKIP: Pair packing requires AVX-512; this generic build did not execute its SIMD gate."
    else
      echo "FAIL: $t exited $gate_rc (production SIMD gates must execute)."
      exit "$gate_rc"
    fi
  fi
done
