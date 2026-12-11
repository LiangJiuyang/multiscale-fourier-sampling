#!/usr/bin/env bash
# Build + run bench_headkernel.cpp, the instrument behind rbdmk_simd.h's claim that
# the autovectorizer fails on the head kernels and intrinsics are required.
#
# PLAIN -O3, NO -march, because that is what production builds
# (test/rbdmk/slurm/build_ab.sh; CMAKE_CXX_FLAGS_RELEASE = "-O3 -DNDEBUG"). The
# claim being tested is specifically "the win needs no build flag", so adding one
# here would test a different claim. A `-march=native` row is printed too, because
# the interesting part is that the autovectorizer loses even WITH it.
#
# Writes the raw output next to the report data so the numbers quoted in
# .superpowers/sdd/2026-08-10-tree-comm-opt/task-vec-report.md §2 can be diffed
# against a re-run on a future compiler.
#
# Usage:  ./run_headkernel_bench.sh [head_radius ...]     (default: 2 4 6)
set -e
cd "$(dirname "$0")"
if command -v module >/dev/null 2>&1; then
  module load gcc/13.3.0 >/dev/null 2>&1 || true
fi
CXX="${CXX:-g++}"
OUT="${OUT:-/tmp/rbdmk_headkernel.$USER}"
mkdir -p "$OUT"
RADII=("$@"); [ ${#RADII[@]} -eq 0 ] && RADII=(2 4 6)
REPS="${REPS:-50000}"

echo "host $(hostname)   $($CXX --version | head -1)"
echo "load $(cut -d' ' -f1-3 /proc/loadavg)   (a loaded box makes every row slower; ratios survive, absolutes do not)"

for arch in plain native; do
  flags="-std=c++17 -O3 -DNDEBUG"
  [ "$arch" = native ] && flags="$flags -march=native"
  echo
  echo "########## build: $arch  ($flags) ##########"
  $CXX $flags bench_headkernel.cpp -o "$OUT/bench_headkernel.$arch"
  for n in "${RADII[@]}"; do
    "$OUT/bench_headkernel.$arch" "$n" "$REPS" | tee -a "$OUT/raw.$arch.txt"
  done
done
echo "raw output: $OUT/raw.{plain,native}.txt"
