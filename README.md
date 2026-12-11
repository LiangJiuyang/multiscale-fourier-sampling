# Multiscale Fourier sampling

Source code and benchmark inputs for *Controlling force noise in periodic electrostatics with multiscale Fourier sampling*.

## LAMMPS source

The `lammps/` directory contains the LAMMPS implementation at upstream revision `1d508a6e22f9846db08a1828c7455d55117ff50f` (upstream tree `cd43d51212e41cfd11b111e1e5a9ba9552498786`). This revision was used for the updated 320 Å water timings and multiscale primitive-electrolyte calculations. The underlying LAMMPS license is in [lammps/LICENSE](lammps/LICENSE). Third-party notices are retained with their source files.

A Linux MPI build for the 320 Å timing uses FFTW in both precisions, OpenBLAS, the LAMMPS KSPACE, MOLECULE and RIGID packages, and the fork's production build option. The paper used Intel oneAPI 2025.0.4 and Open MPI 4.1.8 on AMD Genoa nodes.

```sh
cmake -S lammps/cmake -B build -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_CXX_COMPILER=mpicxx -D CMAKE_C_COMPILER=mpicc \
  -D BUILD_MPI=ON -D BUILD_OMP=OFF -D BUILD_SHARED_LIBS=OFF \
  -D PKG_KSPACE=ON -D PKG_MOLECULE=ON -D PKG_RIGID=ON \
  -D FFT=FFTW3 -D FFT_SINGLE=OFF -D DOWNLOAD_POTENTIALS=OFF \
  -D RBDMK_PRODUCTION_BUILD=ON -D RBDMK_LEAF_BLAS=ON
cmake --build build --target lmp -j 16
ctest --test-dir build -R rbdmk_codegen --output-on-failure --no-tests=error
```

With Open MPI, select the Intel compilers through `OMPI_CC=icx` and `OMPI_CXX=icpx`. If dependency discovery needs explicit paths, set `RBDMK_OPENBLAS_INCLUDE_DIR` and `RBDMK_OPENBLAS_LIBRARY` at configure time.

## Benchmark inputs

The launchers use 96 MPI ranks by default. Provide a LAMMPS data file for the desired benchmark. The supporting information describes how those configurations were prepared.

| Benchmark | Input and launcher |
| --- | --- |
| 320 Å SPC/E water, paired short timing | [LAMMPS deck](benchmarks/water320/in.paired) and [launcher](benchmarks/run-320-water.sh). Run on two matched nodes with reversed method order. The SHA-256 of the 3,286,104-atom reference configuration is `4a29438c0e7b870ef08e50fb92f9aed22173f385066d36ec73ff8174a5c629c1`. |
| 320 Å primitive-model electrolyte, 1 ns transport | [LAMMPS deck](benchmarks/primitive-electrolyte/transport.in) and [launcher](benchmarks/run-320-electrolyte.sh). Each within-start comparison reads the same positions and velocities for all methods. Fit ion MSD slopes over 500–1,000 ps and divide by six. |

```sh
benchmarks/run-320-water.sh build/lmp /path/to/frame400.data water-timing forward
benchmarks/run-320-electrolyte.sh build/lmp /path/to/frame200.data ion-pppm pppm
benchmarks/run-320-electrolyte.sh build/lmp /path/to/frame200.data ion-multiscale mrbe
```

To launch an RBE arm on Linux, build the RNG seed shim with `cc -shared -fPIC -O2 benchmarks/seed_rbe.c -o seed_rbe.so` and supply `RBE_SEED_LIB` and `RBE_MODE_SEED`. See the supporting information for the production, equilibration, and pressure reevaluation protocols.

The original 320 Å electrolyte settings used the following mode seeds for the two global RBE arms.

| Independent start | 400 modes | 3,200 modes |
| --- | ---: | ---: |
| 1 | 529929 | 577529 |
| 2 | 653386 | 700986 |
| 3 | 776843 | 824443 |
