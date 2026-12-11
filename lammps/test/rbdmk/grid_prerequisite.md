# Exact-near grid prerequisite

The candidate used in the parallel acceleration campaigns contains the existing
experimental `near exact` integration. Its core calls reference
`rbdmk_grid.{cpp,h}` and `rbdmk_grid_mpi.{cpp,h}`, so these files and the matching
CMake linkage must accompany the sampled-channel optimization source.
Removing them would change the measured source or break the build.

The default remains `near sampled`. All acceleration timing and force-variance
claims in the [maintainer report](reports/parallel_acceleration_2026-10-11/README.md)
use that sampled Tree path. The grid is not presented as a measured speedup.

## Build implications

This fork requires `FFT=FFTW3` and both `FFTW3::FFTW3` and `FFTW3F::FFTW3F`.
The grid source instantiates both precisions, independently of PPPM's
`FFT_SINGLE` choice. KISS, MKL and NVPL builds are rejected with a diagnostic.
A full rebuild is required when adopting this source snapshot.

## Algorithm and limits

`kspace_style rbdmk eps r_c npl pF 0 near exact` evaluates every near mode with
per-box FFTs; the far channel still samples `pF` modes. Omit `head` with this
setting. The implementation supports fixed orthorhombic periodic boxes and
rejects box-changing fixes. It uses separate geometry-based box ownership and
MPI particle/spectrum routing, rather than the sampled Tree transport.

The serial grid and its MPI wrapper are included as prerequisites of the exact
measured snapshot. Their regression test compares MPI outputs with the serial
grid and a complete mode sum, checks both precisions, empty boxes/ranks,
periodic seams, particle routing and ordered additive force return.

On an authorized compute allocation with Intel, OpenMPI and both FFTW
precisions loaded, [run_grid_mpi_tests.sh](run_grid_mpi_tests.sh) compiles and
runs the finite 1/2/4/96-rank tests. With two or four nodes allocated it also
runs at 192/384 ranks. It writes only to its named project build directory.

Historical grid benchmark archives remain in the cluster project and the
separate benchmark repository. Their results are separate from the sampled
acceleration evidence packaged here.
