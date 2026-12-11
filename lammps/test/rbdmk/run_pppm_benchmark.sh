#!/usr/bin/env bash
# Run only after compute authorization, inside an existing Slurm allocation.
# Outer command must enforce the complete 20-minute budget; see the plan.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$root"
: "${RBDMK_BENCH_JOB:?Set RBDMK_BENCH_JOB to the authorized Slurm allocation}"
out="$root/test/rbdmk/build-pppm-comparison"
binary="$root/test/rbdmk/build-lammps-perf/candidate/lmp"
test -x "$binary"
test -f "$out/manifest.json"
export TMPDIR="$out/tmp" OMP_NUM_THREADS=1
export OMPI_MCA_orte_tmpdir_base="$TMPDIR"
export OMPI_MCA_btl_vader_backing_directory="$TMPDIR"
export PMIX_MCA_tmpdir_base="$TMPDIR"
unset RBDMK_KDUMP RBDMK_TREE_STATS RBDMK_TREE_STATS_VERBOSE
step=(srun --jobid="$RBDMK_BENCH_JOB" --nodes=1 --exact --immediate=10
      --cpu-bind=cores --cpus-per-task=1 --mpi=pmix --chdir="$root")
for method in ref7 ref9 pppm_cut4 pppm_cut8 rbdmk_halo rbdmk_tree; do
  timeout -k 5s 90s "${step[@]}" --ntasks=32 "$binary" \
    -in "$out/in.accuracy.$method" -screen none -log "$out/accuracy.$method.log" \
    > "$out/accuracy.$method.launcher.log" 2>&1
  printf 'Accuracy snapshots: %s completed\n' "$method"
done
methods=(rbdmk_halo rbdmk_tree pppm_cut4 pppm_cut8)
for ranks in 4 32; do
  for repeat in 1 2 3 4 5; do
    # Rotate and reverse method order to reduce order-related timing bias.
    for slot in 0 1 2 3; do
      index=$(((slot + repeat - 1) % 4))
      if ((repeat % 2 == 0)); then index=$((3 - index)); fi
      method=${methods[index]}
      name="time.$method.n$ranks.r$repeat"
      timeout -k 5s 60s "${step[@]}" --ntasks="$ranks" "$binary" \
        -in "$out/in.time.$method" -screen none -log "$out/$name.log" \
        > "$out/$name.launcher.log" 2>&1
      printf 'Timing: %s ranks=%s repeat=%s completed\n' "$method" "$ranks" "$repeat"
    done
  done
done
