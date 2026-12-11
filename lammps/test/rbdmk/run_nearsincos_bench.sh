#!/usr/bin/env bash
# Build and run bench_nearsincos.cpp with the LOCKED production semantics flags,
# sourced from cmake/Modules/RBDMKProduction.cmake via icpx_flags.sh rather than
# retyped here. See the bench's own header for what it measures and why.
#
#   ./run_nearsincos_bench.sh                 # this node
#   HOSTS="worker6060 worker7394" ./run_nearsincos_bench.sh
#
# HOSTS runs the SAME binary on other nodes over plain ssh. The binary is written
# to $HOME (not /tmp, which is node-local on these workstations) so the remote
# side can see it, and gcc/13.3.0 is loaded there because icpx links GCC-13's
# libstdc++ while Rocky 8 ships GCC-8's.
#
# CHECK THE LOAD FIRST. This is a microbenchmark on a shared workstation; a node
# under load produces a number, and the number is wrong. The script prints each
# node's loadavg next to its table so a contaminated row is visible rather than
# publishable.
set -eo pipefail
SDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$SDIR/icpx_flags.sh"
OUT="${OUT:-$HOME/.cache/rbdmk-icpx}"
REPS="${REPS:-20000}"
mkdir -p "$OUT"

rbdmk_icpx_env
echo "$(icpx --version | head -1)"
# -O3, not the gates' -O2: this is a PERFORMANCE measurement and must be built
# the way production is. $RBDMK_ICPX_SEMANTICS carries -march/-zmm/-fp-model;
# -DRBDMK_ENABLE_SVML is not needed because the bench's own guard keys off
# __AVX512F__ && __INTEL_LLVM_COMPILER and it includes no RBDMK header.
# shellcheck disable=SC2086
icpx -std=c++17 -O3 $RBDMK_ICPX_SEMANTICS "$SDIR/bench_nearsincos.cpp" -o "$OUT/nearsincos"

# ASSERT THE BACKEND, do not trust the flags. A bench that silently lost SVML
# would print a one-row scalar table, and the arm labels are the whole point.
syms=$(nm -u "$OUT/nearsincos" 2>/dev/null | command grep -o '__svml_[A-Za-z0-9_]*' | sort -u | tr '\n' ' ' || true)
nsym=$(printf '%s' "$syms" | command grep -c '__svml_' || true)
if [ "${nsym:-0}" -eq 0 ]; then
  # SVML links statically, so an empty `nm -u` on the LINKED binary is expected
  # and proves nothing either way -- fall back to the defined symbols.
  syms=$(nm "$OUT/nearsincos" 2>/dev/null | command grep -o '__svml_sincosf16[a-z0-9_]*\|__svml_[sc][io][ns]f16[a-z0-9_]*' | sort -u | tr '\n' ' ' || true)
fi
echo "  SVML in the bench binary: ${syms:-(none -- scalar-only build)}"

for h in ${HOSTS:-$(hostname -s)}; do
  if [ "$h" = "$(hostname -s)" ]; then
    echo "=== $h  load$(cut -d' ' -f1-3 /proc/loadavg | sed 's/^/ /')  $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
    "$OUT/nearsincos" "$REPS"
  else
    echo "=== $h  $(ssh -o BatchMode=yes "$h" 'cut -d" " -f1-3 /proc/loadavg; grep -m1 "model name" /proc/cpuinfo | cut -d: -f2-' 2>/dev/null | tr '\n' ' ')"
    ssh -o BatchMode=yes "$h" bash -lc "'module load gcc/13.3.0 >/dev/null 2>&1; $OUT/nearsincos $REPS'"
  fi
done
