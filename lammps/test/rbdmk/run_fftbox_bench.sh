#!/usr/bin/env bash
# Build + run bench_fftbox.cpp -- PROTOTYPE instrument (spike/fftbox, 2026-10-08): per-box
# FFT evaluation of one RBDMK near-field level vs eval_level_fast (full set R, head H).
#
# Both arms are compiled into ONE binary with the same flags (-O3 -march=native), so the
# R/H vs F ratios are flag-matched. FFTW 3.3.10 (float for F timing; double only as an
# accuracy diagnostic).
#
# Usage:
#   ./run_fftbox_bench.sh build
#   ./run_fftbox_bench.sh check  <datafile> [extra bench args]   # accuracy sweep only
#   PIN=<core> ./run_fftbox_bench.sh time <datafile> [extra bench args]   # accuracy + timing (rebuilds only if stale)
# Timing is only meaningful on an idle, CLAIMED node (NODE-LOCKS.md at the project root).
set -e
cd "$(dirname "$0")"
if command -v module >/dev/null 2>&1; then
  module purge >/dev/null 2>&1 || true
  module load gcc/13.3.0 fftw/3.3.10 >/dev/null 2>&1
fi
SRC=../../src/KSPACE
OUT="${OUT:-/tmp/rbdmk_fftbox.$USER}"
mkdir -p "$OUT"
BIN="$OUT/bench_fftbox.$(hostname -s)"
build() {
  g++ -std=c++17 -O3 -march=native -DNDEBUG -I$SRC -I../../src bench_fftbox.cpp \
    $SRC/math_pswf.cpp $SRC/rbdmk_kernels.cpp $SRC/rbdmk_tree.cpp $SRC/rbdmk_far.cpp \
    $SRC/rbdmk_near.cpp $SRC/rbdmk_nodeown.cpp $SRC/rbdmk_treegeom.cpp -I"$FFTW_BASE/include" -L"$FFTW_BASE/lib" \
    -Wl,-rpath,"$FFTW_BASE/lib" -lfftw3f -lfftw3 -o "$BIN"
  echo "built $BIN  ($(g++ --version | head -1))"
}
mode="${1:-build}"; shift || true
case "$mode" in
  build) build ;;
  check) build; data="$1"; shift; "$BIN" --data "$data" "$@" ;;
  time)  [ "$BIN" -nt bench_fftbox.cpp ] || build    # rebuild only if the source is newer
         echo "# host $(hostname -s)  load $(cut -d' ' -f1-3 /proc/loadavg)  $(lscpu | grep 'Model name' | sed 's/  */ /g')"
         echo "# pinned: ${PIN:-none} (set PIN=<core> to taskset)   args: $*"
         data="$1"; shift
         if [ -n "$PIN" ]; then taskset -c "$PIN" "$BIN" --data "$data" --time --measure "$@"
         else "$BIN" --data "$data" --time --measure "$@"; fi
         echo "# load on exit $(cut -d' ' -f1-3 /proc/loadavg)" ;;
  *) echo "usage: $0 build|check|time <data> [args]"; exit 1 ;;
esac
