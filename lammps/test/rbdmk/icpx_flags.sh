#!/usr/bin/env bash
# ============================================================================
#  SHELL VIEW OF THE LOCKED ICPX FLAG SET.  NOT A SECOND COPY OF IT.
# ============================================================================
#
# THE FLAGS LIVE IN  cmake/Modules/RBDMKProduction.cmake  AND NOWHERE ELSE.
# That file is the authoritative home: it is what -D RBDMK_PRODUCTION_BUILD=ON
# applies, it carries the measurement behind every choice, and it is what the
# codegen verifier's error messages point at. This script PARSES the values out
# of the delimited block in that file and aborts if the block, or any name it
# expects, is missing. Nothing here restates a flag.
#
# WHY A SHELL VIEW EXISTS AT ALL, given CMake is authoritative: the numerics
# gates (run_farvec.sh, run_headvec.sh, run_tests.sh, run_tree_tests.sh) compile
# standalone translation units with a bare `icpx ...` line and never configure a
# LAMMPS build tree. A measured floor is only meaningful if the gate and
# production agree on the FP semantics -- the same -march, the same
# -qopt-zmm-usage, the same -fp-model, the same SVML macro. Before this file
# those gates carried their own hand-typed subsets, and the recorded consequence
# is that `CXX=icpx ./run_farvec.sh` supplied NEITHER the macro nor an -march,
# silently tested libmvec, and published the rows as SVML for a whole campaign.
#
#   . "$REPO/test/rbdmk/icpx_flags.sh"
#   rbdmk_icpx_env                        # the two oneAPI module gotchas
#   $CXX $RBDMK_ICPX_GATEFLAGS ...        # a gate translation unit
#   $CXX $RBDMK_ICPX_SCALARFLAGS ...      # the retained scalar control arm
#
# THE ONE THING THIS FILE DECIDES ON ITS OWN is the gates' OPTIMIZATION LEVEL,
# which is -O2 and always has been (run_tests.sh, run_headvec.sh, run_farvec.sh),
# against production's -O3. That is legitimate because -O is not an FP-semantics
# flag under -fp-model=precise -- verified, not assumed: test_farvec row B is
# 1.369e-07 / 1.346e-07 at both -O2 and -O3.
#
# NOTE also that the old gate-header claim "compiled at -O2 with NO -march, the
# same as production" is now FALSE in its second half, and the scripts saying it
# have been corrected. Production carries -march=x86-64-v4, and under icpx the
# SVML guard needs it (__AVX512F__) as well as the macro; a gate with neither
# tests a different backend than production ships.
# ============================================================================

# --- parse the authoritative block ------------------------------------------
_rbdmk_icpx_src="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/cmake/Modules/RBDMKProduction.cmake"

_rbdmk_icpx_get() {    # <cmake variable name> -> its value, or abort
  local name=$1 val n
  # AWK rather than grep+sed so the extraction is bounded BY THE DELIMITERS: a
  # `set(RBDMK_ICPX_ARCH ...)` that someone later adds outside the block (in an
  # example, in a comment, in a conditional) must not be picked up as the value.
  val=$(awk -v want="$name" '
      /RBDMK-LOCKED-FLAGS-BEGIN/ { inblock = 1; next }
      /RBDMK-LOCKED-FLAGS-END/   { inblock = 0 }
      inblock && $0 ~ "^set\\(" want " " {
        if (match($0, /"[^"]*"/)) { print substr($0, RSTART + 1, RLENGTH - 2) }
      }' "$_rbdmk_icpx_src")
  # `grep -c`-style value reading, not status reading: an empty result here is a
  # real outcome (a renamed variable) and must produce THIS message rather than
  # an empty flag string that silently builds the wrong thing.
  n=$(printf '%s' "$val" | command grep -c . || true)
  if [ "${n:-0}" -ne 1 ]; then
    echo "FATAL: could not read '$name' from the locked-flags block in" >&2
    echo "       $_rbdmk_icpx_src" >&2
    echo "       (found ${n:-0} definitions; expected exactly 1)" >&2
    echo "       That file is the ONLY home of the production flag values. Do" >&2
    echo "       not work around this by hard-coding the flag here -- fix the" >&2
    echo "       block, or the parser, so there is still exactly one home." >&2
    return 1
  fi
  printf '%s' "$val"
}

if [ ! -f "$_rbdmk_icpx_src" ]; then
  echo "FATAL: $_rbdmk_icpx_src not found -- the locked icpx flag set has no" >&2
  echo "       source to read. Are you running from a full checkout?" >&2
  return 1 2>/dev/null || exit 1
fi

RBDMK_ICPX_OPT=$(_rbdmk_icpx_get RBDMK_ICPX_OPT)         || return 1 2>/dev/null || exit 1
RBDMK_ICPX_ARCH=$(_rbdmk_icpx_get RBDMK_ICPX_ARCH)       || return 1 2>/dev/null || exit 1
RBDMK_ICPX_ZMM=$(_rbdmk_icpx_get RBDMK_ICPX_ZMM)         || return 1 2>/dev/null || exit 1
RBDMK_ICPX_FPMODEL=$(_rbdmk_icpx_get RBDMK_ICPX_FPMODEL) || return 1 2>/dev/null || exit 1
RBDMK_ICPX_SVMLDEF=$(_rbdmk_icpx_get RBDMK_ICPX_SVMLDEF) || return 1 2>/dev/null || exit 1
# -frecord-command-line. NOT an FP-semantics flag, so it is deliberately absent
# from RBDMK_ICPX_SEMANTICS and from the gate/scalar flag sets: the gates do not
# run the codegen verifier and gcc spells the equivalent -frecord-gcc-switches.
# It IS in the production line, because the verifier reads the locked set back out
# of the `.GCC.command.line` section it writes -- see C0b in
# cmake/Modules/RBDMKProduction.cmake.
RBDMK_ICPX_RECORD=$(_rbdmk_icpx_get RBDMK_ICPX_RECORD)   || return 1 2>/dev/null || exit 1

# The FP-semantics core: everything that must match between a gate and
# production. The only thing NOT here is the optimization level.
RBDMK_ICPX_SEMANTICS="$RBDMK_ICPX_ARCH $RBDMK_ICPX_ZMM $RBDMK_ICPX_FPMODEL"

# The numerics gates' compile line.
RBDMK_ICPX_GATEFLAGS="-O2 $RBDMK_ICPX_SEMANTICS -D$RBDMK_ICPX_SVMLDEF"

# The RETAINED SCALAR/PORTABLE CONTROL arm. Every vector backend compiled out,
# and RBDMK_ENABLE_SVML DROPPED -- there is no RBDMK_NO_SVML, and
# -DRBDMK_NO_AVX512 does not switch SVML off, which is why an arm built with only
# that flag is NOT a scalar arm under icpx however it is labelled. -march and
# -fp-model are kept so this arm differs from the shipping one in the BACKEND and
# in nothing else. It must contain zero __svml_ symbols; under
# -fp-model=fast it does not, which is the measurement that fixed -fp-model.
RBDMK_ICPX_SCALARFLAGS="-O2 $RBDMK_ICPX_SEMANTICS -DRBDMK_NO_AVX512 -DRBDMK_NO_LIBMVEC"

# The full production line, for anything that needs to state or re-check it.
# `cmake -D RBDMK_PRODUCTION_BUILD=ON` is what APPLIES it -- do not hand this to
# a LAMMPS build in place of the option, or the codegen verification is skipped
# and the binary is unverified.
RBDMK_ICPX_CXXFLAGS="$RBDMK_ICPX_OPT $RBDMK_ICPX_SEMANTICS -D$RBDMK_ICPX_SVMLDEF $RBDMK_ICPX_RECORD"

# rbdmk_icpx_env -- the two oneAPI module gotchas, encapsulated.
#   1. intel-oneapi-compilers/2025.0.4 never sets PATH; it exports CMPLR_ROOT.
#   2. mpicxx picks its backend from OMPI_CXX, NOT from CMakeCache -- without
#      `export OMPI_CXX=icpx` the OpenMPI wrapper silently falls back to g++,
#      __INTEL_LLVM_COMPILER goes undefined, and the build SUCCEEDS as a gcc
#      build wearing an icpx directory name.
# At RUN time icpx needs GCC-13's libstdc++ (GLIBCXX_3.4.32); Rocky 8 ships
# GCC-8's, so gcc/13.3.0 is loaded here and must be loaded by any runner too.
# SVML links STATICALLY (`ldd lmp | grep svml` is empty), so the run side needs
# no oneAPI module.
rbdmk_icpx_env() {
  module purge >/dev/null 2>&1
  # THE GRID CODEGEN CHECK'S objdump (tools/verify_rbdmk_codegen.py, check_grid). Rocky 8's
  # /usr/bin/objdump (binutils 2.30) cannot read icpx's DWARF 5 inline info and attributes
  # nothing to the grid kernels (measured on worker6060, 2026-10-09). binutils/2.43.1 is
  # loaded ONLY to record its objdump path and is purged again before the toolchain loads,
  # so the linker and everything else in the build environment are unchanged. If the module
  # is unavailable the verifier falls back to PATH's objdump and refuses one older than 2.35.
  if [ -z "${RBDMK_OBJDUMP:-}" ] && module load binutils/2.43.1 >/dev/null 2>&1; then
    RBDMK_OBJDUMP=$(command -v objdump) && export RBDMK_OBJDUMP
    module purge >/dev/null 2>&1
  fi
  module load gcc/13.3.0 intel-oneapi-compilers/2025.0.4 openmpi/4.1.8 \
              fftw/3.3.10 cmake/3.31.6 || return 1
  export PATH="$CMPLR_ROOT/bin:$PATH"
  export OMPI_CXX=icpx OMPI_CC=icx
  # FAIL FAST, BEFORE SPENDING A BUILD. With CMPLR_ROOT empty the PATH line is a
  # no-op, icpx is not found, and mpicxx quietly compiles the whole tree with g++
  # -- a full build that produces an "icpx" binary with no SVML in it.
  [ -n "${CMPLR_ROOT:-}" ] || { echo "FATAL: CMPLR_ROOT is empty -- the" \
      "intel-oneapi-compilers module did not load." >&2; return 1; }
  command -v icpx >/dev/null || { echo "FATAL: icpx not on PATH even after" \
      "adding \$CMPLR_ROOT/bin ($CMPLR_ROOT/bin)." >&2; return 1; }
  return 0
}

# rbdmk_icpx_find_obj <builddir> <source basename, e.g. rbdmk_far.cpp>
rbdmk_icpx_find_obj() { find "$1" -name "$2.o" 2>/dev/null | head -1; }

# rbdmk_icpx_show -- print the set, for a script banner or a report header.
rbdmk_icpx_show() {
  echo "locked icpx set (from cmake/Modules/RBDMKProduction.cmake):"
  echo "  production : $RBDMK_ICPX_CXXFLAGS"
  echo "  gates      : $RBDMK_ICPX_GATEFLAGS"
  echo "  scalar arm : $RBDMK_ICPX_SCALARFLAGS"
}
