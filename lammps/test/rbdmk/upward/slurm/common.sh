# Shared setup for the upward-pass Slurm jobs. Sourced, not executed.
#
# Targets genoa nodes (96 cores, 1.5 TB, ib-genoa). Every job records its own
# provenance: without the node list, the git hash and the fabric, a timing
# table from a shared cluster cannot be compared against another one later.

module purge
module load gcc/13.3.0 openmpi/4.1.8

set -e

UPWARD_DIR="${UPWARD_DIR:-$SLURM_SUBMIT_DIR/..}"
cd "$UPWARD_DIR"

# The binary MUST live on shared storage. /tmp is node-local: the batch script
# runs on the first node of the allocation, so a binary built into /tmp is
# invisible to the other seven and every launch dies with
#   slurmstepd: error: execve(): .../test_upward_mpi: No such file or directory
# (Cost this exactly once, on jobs 6778626-8.) GPFS home is the right place for
# executables per the site guidance, and two binaries per job is nothing
# against the inode quota.
if [ -z "${BIN:-}" ]; then
  BIN="$HOME/.cache/upward-bin/$SLURM_JOB_ID"
  trap 'rm -rf "$BIN"' EXIT      # only clean up a directory we chose ourselves
fi
mkdir -p "$BIN"

# Results go next to the reports, keyed by job id so concurrent jobs never
# append to the same CSV.
CSVDIR="${CSVDIR:-$UPWARD_DIR/../../../docs/superpowers/reports/data}"
mkdir -p "$CSVDIR"
# Job names are "upward-<sweep>"; strip the prefix so the file is not
# upward_upward-gates.<id>.csv.
TAG="${TAG:-${SLURM_JOB_NAME#upward-}.$SLURM_JOB_ID}"
CSV="$CSVDIR/upward_$TAG.csv"

SRC="upward_geom.cpp ../../../src/KSPACE/rbdmk_treegeom.cpp upward_field.cpp upward_comm.cpp upward_driver.cpp"
DSRC="$SRC downward_core.cpp downward_serial.cpp downward_lateral.cpp \
      downward_pass.cpp downward_driver.cpp"
# -I: upward_geom.h delegates to the shared LAMMPS_NS::RbdmkTreeGeom in
# src/KSPACE (specs/2026-08-07-tree-nearfield-mpi Task 0).
FLAGS="-std=c++17 -O2 -Wall -Wextra -I../../../src/KSPACE"

PPN="${PPN:-96}"            # genoa: 96 cores/node, 1 thread/core

# Node counts under test, and the packed rank count for each.
NODE_LIST="${NODE_LIST:-2 3 4 6 8}"
ranks_for() { echo $(( $1 * PPN )); }

# ---------------------------------------------------------------------------
# Launcher. OpenMPI under Slurm can go through srun (needs pmix support in
# both) or through mpirun, which reads the SLURM_* environment itself. srun is
# the default; override with LAUNCHER=mpirun if pmix misbehaves.
if [ -z "${LAUNCHER:-}" ]; then
  if srun --mpi=list 2>&1 | command grep -q pmix; then
    LAUNCHER=srun
  else
    LAUNCHER=mpirun
  fi
fi
echo "launcher: $LAUNCHER"

# RUN <nodes> <tasks> <cmd...>
#
# Pinning the node count per sub-run matters: a 192-rank run inside an 8-node
# allocation would otherwise spread thin over 8 nodes and measure a different
# machine than a packed 2-node run says it does. Binding to cores matters too
# -- unbound ranks migrate, and T = max over ranks picks up the worst
# migration rather than the typical one.
RUN() {
  local N=$1 n=$2
  shift 2
  echo "--- -N $N -n $n ($((n / N)) ranks/node) ---"
  if [ "$LAUNCHER" = srun ]; then
    srun --mpi=pmix -N "$N" -n "$n" --ntasks-per-node="$((n / N))" \
         --cpu-bind=cores "$@"
  else
    mpirun -n "$n" --map-by "ppr:$((n / N)):node" --bind-to core "$@"
  fi
}

build() {
  mpicxx $FLAGS bench_upward.cpp $SRC -o "$BIN/bench_upward"
  mpicxx $FLAGS test_upward_mpi.cpp $SRC -o "$BIN/test_upward_mpi"
}

# The downward half. Separate because the upward jobs do not need it and a
# build is not free, but it lands in the same BIN so preflight already covers
# visibility.
build_downward() {
  mpicxx $FLAGS bench_downward.cpp $DSRC -o "$BIN/bench_downward"
  mpicxx $FLAGS test_downward_mpi.cpp $DSRC -o "$BIN/test_downward_mpi"
}

# Fail in seconds rather than one srun at a time across a whole allocation.
# Two distinct things can be wrong and both have bitten this campaign:
#   1. the binary is not visible on every node (node-local build directory)
#   2. the launcher cannot actually start a multi-node MPI job
# The smoke test covers both, because it is a real cross-node MPI run.
preflight() {
  local N=$SLURM_JOB_NUM_NODES
  echo "--- preflight: $N ranks, one per node ---"
  if ! RUN "$N" "$N" "$BIN/bench_upward" --base 1,1,1 --levels 2 --modes 4 \
       --particles 100 --reps 1 --maxmem 1000 >/dev/null; then
    echo "FATAL: cross-node MPI smoke test failed." >&2
    echo "  - 'No such file or directory' means BIN ($BIN) is not on shared" >&2
    echo "    storage; it must be GPFS home, never node-local /tmp." >&2
    echo "  - a pmix error means the launcher is wrong; retry with" >&2
    echo "    LAUNCHER=mpirun sbatch <job>.sbatch" >&2
    exit 1
  fi
  echo "preflight OK: binaries visible and MPI launches across $N nodes"
}

provenance() {
  echo "=============================================================="
  echo "job          : $SLURM_JOB_NAME ($SLURM_JOB_ID)"
  echo "date         : $(date -Is)"
  echo "git          : $(git -C "$UPWARD_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "nodes        : $SLURM_JOB_NUM_NODES  ($SLURM_JOB_NODELIST)"
  echo "tasks avail  : $SLURM_NTASKS"
  echo "bin          : $BIN"
  echo "cpu model    : $(lscpu | sed -n 's/^Model name: *//p')"
  echo "fabric       : $(ls /sys/class/infiniband 2>/dev/null | tr '\n' ' ')"
  echo "csv          : $CSV"
  echo "=============================================================="
}
