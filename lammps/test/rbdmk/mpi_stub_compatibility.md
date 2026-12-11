# Serial MPI API compatibility

The far-reduction overlap uses `MPI_Iallreduce`. The serial stub now implements
that API by completing the existing one-rank `MPI_Allreduce` synchronously and
returning `MPI_REQUEST_NULL`. The standard request/status-ignore constants are
also supplied. Invalid request pointers and negative counts are rejected before
writing output. Real MPI builds use their MPI library and are unaffected.

Existing stub `MPI_Wait` behavior is preserved. Some historical nonblocking
stub producers leave output requests uninitialized; reading them to distinguish
a null request would change those callers' behavior. The completed reduction
therefore uses the existing successful no-op wait. Its two historical one-time
self-message warnings are expected in the focused test.

The [verification record](mpi_stub_compatibility_2026-10-11.json) records one
C++11/O2 compile of the test plus `src/STUBS/mpi.cpp` and one execution:
**55 checks, zero failures**. It covers const data, int/float/double/long-long,
MIN/MAX/SUM identity, repeat wait, in-place, count zero, derived extent and
invalid arguments. This verifies the focused stub API; a complete
`BUILD_MPI=OFF` LAMMPS build was not run or claimed.

To repeat the small test from the repository root, keeping outputs in project:

```bash
mkdir -p test/rbdmk/build-stub-gate
g++ -std=c++11 -O2 -UNDEBUG test/rbdmk/test_mpi_iallreduce_stub.cpp \
  src/STUBS/mpi.cpp -o test/rbdmk/build-stub-gate/test_mpi_iallreduce_stub
test/rbdmk/build-stub-gate/test_mpi_iallreduce_stub
```

The [parallel performance report](reports/parallel_acceleration_2026-10-11/README.md)
is based on real MPI builds with the exact measured production-source hashes.
This compatibility patch changes only the serial stub and its focused test.
