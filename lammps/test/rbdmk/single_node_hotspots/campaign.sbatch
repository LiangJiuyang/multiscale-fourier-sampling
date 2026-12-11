#!/bin/bash
#SBATCH --job-name=rbdmk-single-hotspot-paired
#SBATCH --account=ccm
#SBATCH --partition=ccm
#SBATCH --constraint=genoa&rocky9
#SBATCH --exclude=worker7186
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=96
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --time=02:00:00
#SBATCH --chdir=/mnt/ceph/users/jliang/lammps-rbdmk
#SBATCH --output=/mnt/ceph/users/jliang/lammps-rbdmk/test/rbdmk/build-single-node-hotspots/campaign-%j.log
set -euo pipefail
P=/mnt/ceph/users/jliang/lammps-rbdmk
B="$P/test/rbdmk/build-single-node-hotspots"
cd -L "$P"
export TMPDIR="$B/tmp"
export OMPI_MCA_orte_tmpdir_base="$TMPDIR" PMIX_MCA_tmpdir_base="$TMPDIR"
export OMPI_MCA_btl_vader_backing_directory="$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
source "$P/test/rbdmk/icpx_flags.sh"
rbdmk_icpx_env
python3 -B "$P/test/rbdmk/single_node_hotspots/campaign.py"
