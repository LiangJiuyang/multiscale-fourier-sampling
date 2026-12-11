#!/usr/bin/env bash
# Build + run bench_farkernel.cpp, the instrument behind the FP32 + AVX-512 far
# field (src/KSPACE/rbdmk_simd.h's FAR-FIELD KERNELS section).
#
# PLAIN -O3, NO -march, because that is what production builds
# (test/rbdmk/slurm/build_ab.sh; CMAKE_CXX_FLAGS_RELEASE = "-O3 -DNDEBUG"). The
# central claim is "the win needs no build flag" -- the AVX-512 kernels arrive
# through a target attribute and libmvec through a direct vector-ABI call -- so
# adding a flag here would test a different claim. A `-march=native` row is
# printed too, because for the far field the flag DOES matter to one thing: which
# SVML lane width icpx dispatches (rbebench-report.md §2 found that no
# Intel-targeted -march reaches the 16-wide sincos on AMD Zen 4, and it was worth
# 3.25x to RBE).
#
# THREE COMPILER ARMS, because the far field's transcendental backend differs
# between them and it is the dominant cost:
#   gcc    -> libmvec _ZGVeN16v_{sin,cos}f
#   icpx   -> SVML, fused _mm512_sincos_ps (and a -DRBDMK_NO_FUSED_SINCOS arm, so
#             the re-opened landmine is A/B'd rather than trusted)
# The icpx arms are SKIPPED with a loud line, never silently, if the oneAPI module
# is not loadable.
#
# Writes raw output next to the report data so the numbers quoted in
# .superpowers/sdd/2026-08-10-tree-comm-opt/task-far32-report.md can be diffed
# against a re-run on a future compiler.
#
# Usage:  ./run_farkernel_bench.sh [natoms] [pF] [reps]   (default 51345 100 10)
#         pF=100 is the LOCKED operating point (rbebench-report.md §12.1), not the
#         pF=20 this script defaulted to before that point was fixed.
set -e
cd "$(dirname "$0")"
SRC=../../src/KSPACE
SRCS="$SRC/math_pswf.cpp $SRC/rbdmk_kernels.cpp $SRC/rbdmk_far.cpp"
OUT="${OUT:-/tmp/rbdmk_farkernel.$USER}"
mkdir -p "$OUT"
N="${1:-51345}"; P="${2:-100}"; R="${3:-10}"

echo "host $(hostname)"
echo "cpu  $(grep -m1 '^model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
echo "load $(cut -d' ' -f1-3 /proc/loadavg)   (a loaded box makes every row slower; ratios survive, absolutes do not)"

run_arm() {   # name, compiler, flags
  local name="$1"; shift
  local cxx="$1"; shift
  echo
  echo "########## $name:  $cxx $* ##########"
  if ! $cxx -std=c++17 "$@" -I$SRC -I../../src bench_farkernel.cpp $SRCS \
       -o "$OUT/bench_farkernel.$name" 2>"$OUT/build.$name.log"; then
    echo "BUILD-FAIL ($name):"; cat "$OUT/build.$name.log"; return 1
  fi
  "$OUT/bench_farkernel.$name" "$N" "$P" "$R" | tee "$OUT/raw.$name.txt"
}

if command -v module >/dev/null 2>&1; then
  module load gcc/13.3.0 >/dev/null 2>&1 || true
fi
GXX="${CXX:-g++}"
run_arm gcc-plain  "$GXX" -O3 -DNDEBUG
run_arm gcc-native "$GXX" -O3 -DNDEBUG -march=native
# The scalar-libm reference arm: what the far field cost before this conversion on
# a gcc build, with every vector path compiled out.
run_arm gcc-noavx512 "$GXX" -O3 -DNDEBUG -DRBDMK_NO_AVX512

# ---- icpx arms ------------------------------------------------------------
# THE LOCKED SET, SOURCED, NOT RETYPED. This block used to hard-code
# `-O3 -DNDEBUG -fp-model=precise -march=$march -DRBDMK_ENABLE_SVML` and the
# omission mattered more here than anywhere else in the tree: WITHOUT
# -qopt-zmm-usage=high, icpx emits the 256-bit __svml_sincosf8_l9 body while
# production ships the 512-bit _z0 (the entry-point name is unchanged apart from
# its ISA suffix -- tools/verify_rbdmk_codegen.py's whole reason for existing),
# and the flag is worth 4.59-4.60x to a fused-sincos k-space kernel on Ice Lake
# (rbebench-report.md §12.3). Both icpx arms archived by task-far32 were later
# found to carry the f8 body, which is why that report's §7.1 withdraws its own
# lane-width claim. A bench whose numbers are 2x off from the shipping codegen is
# worse than no bench, so the values now come from the one home they have.
#
# THE -march A/B IS RETAINED as a deliberate exception, on the same footing as
# build_rbe_bench.sh's: the far field's dominant cost is the SVML dispatch and
# `native` versus the locked `x86-64-v4` is exactly the axis that decides it on a
# non-Intel part. It differs from the locked set by ONE flag, and the row says so.
if command -v module >/dev/null 2>&1 && . ./icpx_flags.sh && rbdmk_icpx_env >/dev/null 2>&1; then
  ICPX="$(command -v icpx)"
  echo
  rbdmk_icpx_show
  # The locked set at PRODUCTION's -O3 (RBDMK_ICPX_CXXFLAGS), which is what this
  # instrument must measure -- not the gates' -O2.
  run_arm icpx-locked "$ICPX" $RBDMK_ICPX_CXXFLAGS -DNDEBUG
  # ONE flag different: -march=native instead of the locked -march.
  run_arm icpx-native "$ICPX" $RBDMK_ICPX_OPT -march=native $RBDMK_ICPX_ZMM \
    $RBDMK_ICPX_FPMODEL -D$RBDMK_ICPX_SVMLDEF -DNDEBUG
  # ONE flag different: the fused sincos A/B on the re-opened landmine. This is
  # also the arm that prices rbdmk_far_sincos16_reg's register-output call shape
  # against the separate entry points.
  run_arm icpx-nofused "$ICPX" $RBDMK_ICPX_CXXFLAGS -DNDEBUG -DRBDMK_NO_FUSED_SINCOS
  # THE RETAINED SCALAR CONTROL, at -O3. Not a performance path; it is the arm the
  # ns/elem sincos rows are read against and it must contain zero __svml_ symbols.
  run_arm icpx-scalar "$ICPX" $RBDMK_ICPX_OPT $RBDMK_ICPX_ARCH $RBDMK_ICPX_ZMM \
    $RBDMK_ICPX_FPMODEL -DRBDMK_NO_AVX512 -DRBDMK_NO_LIBMVEC -DNDEBUG
  # WHICH SVML SYMBOL EACH ARM ACTUALLY CALLS -- read from the binary, never
  # assumed. `nm -u` on the OBJECT is what the codegen verifier uses; here the
  # linked binary is all we have, so the ISA suffix is what carries the signal and
  # a bare "some __svml_ symbol" would not.
  for arm in icpx-locked icpx-native icpx-nofused icpx-scalar; do
    [ -x "$OUT/bench_farkernel.$arm" ] || continue
    echo "  SVML symbols, $arm: $(nm -C "$OUT/bench_farkernel.$arm" 2>/dev/null |
      grep -o '__svml_[a-z0-9_]*' | sort -u | tr '\n' ' ')"
  done
else
  echo
  echo "########## icpx arms SKIPPED: intel-oneapi-compilers not loadable here ##########"
  echo "(this is a real gap in the table, not a pass -- the SVML and fused-sincos"
  echo " rows are missing from this run, and gcc is COMPILES-ONLY under the owner's"
  echo " icpx directive, so this run publishes no production number at all)"
fi

echo
echo "raw output: $OUT/raw.*.txt"
