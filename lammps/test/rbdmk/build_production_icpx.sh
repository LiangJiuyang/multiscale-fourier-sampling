#!/usr/bin/env bash
# ============================================================================
#  THE PRODUCTION ICPX BUILD.  THIN BY DESIGN.
# ============================================================================
#
#   ./build_production_icpx.sh                 # -> $REPO/build-icpx-prod
#   BUILD_DIR=build-foo ./build_production_icpx.sh
#   J=64 ./build_production_icpx.sh
#
# THIS SCRIPT HOLDS NO FLAGS. Every production compiler flag lives in
# cmake/Modules/RBDMKProduction.cmake and is applied by -D RBDMK_PRODUCTION_BUILD=ON;
# everything below is environment (the two oneAPI module gotchas), the configure
# call, the build, the verification, and provenance. If you find yourself adding
# a -march or a -fp-model here, the flag set has two homes again and the next
# campaign will publish a column built with the wrong one -- put it in the CMake
# module instead.
#
# WHAT "PRODUCTION" MEANS HERE: not the flags that were typed, but the codegen
# that came out. cmake/Modules/RBDMKProduction.cmake attaches
# tools/verify_rbdmk_codegen.py as a POST_BUILD command on the `lammps` target,
# so `cmake --build` itself fails if the objects do not carry the fused 16-lane
# SVML path. This script re-runs the same verifier afterwards through ctest, so
# the check is visible as its own gate in the log rather than buried in build
# output -- and so a build that was already up to date (no POST_BUILD to run) is
# still verified before anything is printed as provenance.
#
# gcc REMAINS BUILDABLE and is COMPILES-ONLY per the owner's icpx directive:
#     cmake -S cmake -B build-gcc-mpi -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=on \
#           -DPKG_KSPACE=on -DPKG_MOLECULE=on -DPKG_RIGID=on -DFFT=FFTW3
# builds fine with CXX=g++ and prints a note saying no performance claim may be
# made from it. RBDMK_PRODUCTION_BUILD=ON with gcc is a configure-time
# FATAL_ERROR, on purpose.
set -eo pipefail
SDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$SDIR/../.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-build-icpx-prod}"
# EXTRA_DEFS -- ADDITIONAL -D FLAGS, AND THE ONE LEGITIMATE USE IS AN ORACLE ARM.
#
# This script holds no FLAGS and that rule is unchanged: EXTRA_DEFS carries only
# preprocessor DEFINES, never an -O/-march/-fp-model, and the locked set still comes
# from cmake/Modules/RBDMKProduction.cmake untouched. It exists because
# `-DRBDMK_FAR_FP64_ORACLE` builds a binary whose far channel is the FP64 oracle pair,
# which run_g4.sh and run_boxlo.sh now use to REMOVE the far channel's FP32
# partition-dependent term from their tolerances rather than allow for it (task-farrbe
# report section 5.1b). Those are near-field/exchange suites; an FP32 far accumulator's
# noise has no business inside their gate.
#
# It is passed on the CONFIGURE line, so it lands in CMakeCache and in
# compile_commands.json, which is what keeps run_farclobber.sh's one-TU recompile
# consistent with whatever the directory was configured as.
EXTRA_DEFS="${EXTRA_DEFS:-}"
# ALLOWLIST, NOT A DENYLIST, and the difference is the whole point. The first version
# rejected *-O*|*-march*|*-fp-model*|*zmm*, which misses -mprefer-vector-width=256 (the
# OTHER spelling of exactly the defect the zmm pattern guards), -ffast-math,
# -fapprox-func, -flto and -mtune -- and a denylist only ever grows when someone
# remembers. An allowlist of "-D<name> and nothing else" cannot be incomplete: every
# token must match, so a flag nobody thought of is rejected by default rather than
# admitted by default. The locked flag set keeps exactly one home
# (cmake/Modules/RBDMKProduction.cmake); this hook exists solely so an ORACLE ARM can be
# built (-DRBDMK_FAR_FP64_ORACLE), which run_g4.sh and run_boxlo.sh now require.
for _tok in $EXTRA_DEFS; do
  case "$_tok" in
    -D?*) : ;;
    *) echo "FATAL: EXTRA_DEFS may contain ONLY -D<name> tokens; got '$_tok'." >&2
       echo "       It is not a place for code-generation flags: -O, -march, -mtune," >&2
       echo "       -fp-model, -qopt-zmm-usage, -mprefer-vector-width, -ffast-math," >&2
       echo "       -fapprox-func and -flto all change the numerics or the codegen every" >&2
       echo "       measured floor in this tree is read against. The locked set has" >&2
       echo "       exactly one home: cmake/Modules/RBDMKProduction.cmake." >&2
       exit 1 ;;
  esac
done
B="$REPO/$BUILD_DIR"
J="${J:-$(nproc)}"

# The two oneAPI module gotchas, and the fail-fast that goes with them, live in
# one sourced function so that every consumer gets them identically.
#   1. intel-oneapi-compilers/2025.0.4 never sets PATH; it exports CMPLR_ROOT.
#   2. mpicxx picks its backend from OMPI_CXX, NOT from CMakeCache.
. "$SDIR/icpx_flags.sh"
rbdmk_icpx_env

echo "=== production icpx build -> $B"
echo "  compiler : $(icpx --version | head -1)"
echo "  mpicxx   : $(mpicxx --version 2>/dev/null | head -1)"

# FROM SCRATCH, and that is not paranoia. LAMMPS' cmake GLOBs its sources, an
# existing CMakeCache silently keeps whatever flags it was configured with, and
# the recorded failure mode is a campaign comparing two binaries that were meant
# to differ in one flag and actually differed in the cache they inherited.
rm -rf "$B"

# NOTE the compilers are passed explicitly AND OMPI_CXX is exported: the wrapper
# reads the environment, the cache does not control it, and CMake's IntelLLVM
# compiler-id check inside the module is what catches a fallback to g++.
#
# CMAKE_EXPORT_COMPILE_COMMANDS=ON is NOT an IDE convenience here. It is what
# test/rbdmk/lammps/run_farclobber.sh reads to recompile ONE translation unit at a
# different -O with the EXACT command line this configure produced -- which is the
# only way to vary -O for the in-tree clobber gate without a reconfigure that would
# also disturb CMAKE_CXX_FLAGS_RELEASE and therefore the -fp-model lock this module
# exists to hold. Without it that gate cannot run at all.
cmake -S "$REPO/cmake" -B "$B" \
      -D RBDMK_PRODUCTION_BUILD=ON \
      -D CMAKE_BUILD_TYPE=Release \
      -D CMAKE_CXX_COMPILER=mpicxx -D CMAKE_C_COMPILER=mpicc \
      -D BUILD_MPI=on -D BUILD_OMP=off \
      -D CMAKE_EXPORT_COMPILE_COMMANDS=ON \
      ${EXTRA_DEFS:+-D CMAKE_CXX_FLAGS="$EXTRA_DEFS"} \
      -D PKG_KSPACE=on -D PKG_MOLECULE=on -D PKG_RIGID=on \
      -D FFT=FFTW3 \
      2>&1 | tee "$B.cfg.log" | sed -n '/RBDMK PRODUCTION BUILD/,/^-- ====/p'

cmake --build "$B" -j "$J" > "$B.log" 2>&1 || {
  echo "BUILD FAILED -- last 40 lines of $B.log:" >&2
  tail -40 "$B.log" >&2
  exit 1
}
# The POST_BUILD verification's own output, surfaced from the build log rather
# than left for someone to go looking for.
sed -n '/RBDMK codegen verification/,/^$/p' "$B.log" || true

echo
echo "=== codegen verification (ctest -R rbdmk_codegen)"
# --no-tests=error IS LOAD-BEARING. Without it ctest prints "No tests were
# found!!!" and EXITS 0 -- which is what happened the first time this script ran,
# because enable_testing() had been called from inside a CMake function and
# generated no CTestTestfile.cmake. The gate reported success by not existing.
ctest --test-dir "$B" -R rbdmk_codegen --output-on-failure --no-tests=error

echo
echo "=== PROVENANCE (archive this next to any benchmark from this binary)"
# EVERY FIELD IS ASSERTED NON-EMPTY. The first version of this block printed an
# EMPTY "production flags" line -- it read CMAKE_CXX_FLAGS from CMakeCache, which
# holds only what was passed on the configure line, while the module APPENDS to the
# variable. A blank provenance field is worse than a missing one: it archives
# alongside a benchmark and reads as "no flags", so the whole point of provenance
# is lost silently. p() prints and asserts.
prov_bad=0
p() {   # <label> <value>
  printf '  %-22s %s\n' "$1" "$2"
  [ -n "$2" ] || { echo "       ^^ EMPTY -- provenance field '$1' did not resolve." >&2; prov_bad=1; }
}
p "git SHA" "$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo '(not a git tree)')"
p "git status" "$(test -z "$(git -C "$REPO" status --porcelain -- src cmake tools 2>/dev/null)" && echo 'clean (src cmake tools)' || echo 'DIRTY -- src/cmake/tools have uncommitted changes')"
p "icpx" "$(icpx --version | head -1)"
p "build type" "$(grep -m1 '^CMAKE_BUILD_TYPE:' "$B/CMakeCache.txt" | cut -d= -f2)"
p "production mode" "$(grep -m1 '^RBDMK_PRODUCTION_BUILD:' "$B/CMakeCache.txt" | cut -d= -f2)"
# READ FROM flags.make, NOT FROM CMakeCache. The cache holds only what was passed
# on the configure line; the module APPENDS to the CMAKE_CXX_FLAGS variable, and
# LAMMPS' own CMakeLists then appends more (notably a second "-fp-model precise"
# for every IntelLLVM build). The cache entry was EMPTY in the first run of this
# script while the compile line was fully correct -- provenance must state what
# compiled the objects, not what someone typed.
p "compile flags" "$(sed -n 's/^CXX_FLAGS = *//p' "$B/CMakeFiles/lammps.dir/flags.make" | head -1)"
# The symbols are re-read here rather than quoted from the verifier's output, so
# the provenance block states what the binary HAS, not what a check said earlier.
for u in rbdmk_far rbdmk_near; do
  o=$(rbdmk_icpx_find_obj "$B" "$u.cpp")
  p "SVML in $u.o" \
    "$(nm -u "$o" 2>/dev/null | command grep -o '__svml_[A-Za-z0-9_]*' | sort -u | tr '\n' ' ' || true)"
done
p "binary" "$B/lmp"
p "sha256" "$(sha256sum "$B/lmp" | cut -d' ' -f1)"
p "node built on" "$(hostname -s) / $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
if [ "$prov_bad" != 0 ]; then
  echo
  echo "FATAL: at least one provenance field above is EMPTY. The binary may be" >&2
  echo "       fine, but it must not be archived with a benchmark until the" >&2
  echo "       provenance resolves -- a blank field reads as 'no flags'." >&2
  exit 1
fi
echo
echo "REMINDER: these binaries carry no -march=native, so they are portable"
echo "between the Genoa (worker7394) and Ice Lake (worker6060) nodes -- but"
echo "TIMINGS ARE NOT COMPARABLE ACROSS NODE CLASSES. Build and run in the same"
echo "place, and say which in the report."
