#!/bin/bash
#SBATCH --job-name=rbdmk-single-hotspot-build
#SBATCH --account=ccm
#SBATCH --partition=ccm
#SBATCH --constraint=genoa&rocky9
#SBATCH --exclude=worker7186
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --no-requeue
#SBATCH --time=01:00:00
#SBATCH --chdir=/mnt/ceph/users/jliang/lammps-rbdmk
#SBATCH --output=/mnt/ceph/users/jliang/lammps-rbdmk/test/rbdmk/build-single-node-hotspots/build-%j.log
set -euo pipefail
P=/mnt/ceph/users/jliang/lammps-rbdmk
B="$P/test/rbdmk/build-single-node-hotspots"
cd -L "$P"
export TMPDIR="$B/tmp"
export OMPI_MCA_orte_tmpdir_base="$TMPDIR" PMIX_MCA_tmpdir_base="$TMPDIR"
export OMPI_MCA_btl_vader_backing_directory="$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset RBDMK_TREE_STATS RBDMK_KDUMP
export RBDMK_PAIR_PACK=0 RBDMK_HEAD_RUN_EVAL=0
module purge
module load gcc/13.3.0 intel-oneapi-compilers/2025.0.4 openmpi/4.1.8 fftw/3.3.10
export PATH="$CMPLR_ROOT/bin:$PATH"
export OMPI_CXX=icpx OMPI_CC=icx
python3 -B "$P/test/rbdmk/single_node_hotspots/build.py"
