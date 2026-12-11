// Focused single-rank stub gate; compile against src/STUBS/mpi.cpp, not real MPI.
#include "../../src/STUBS/mpi.h"

#include <cstdio>
#include <cstring>

namespace {
int failures = 0;
int checks = 0;

void check(bool condition, const char *label)
{
  ++checks;
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label);
  }
}

template <class T, unsigned N>
void check_identity(const T (&input)[N], MPI_Datatype type, MPI_Op operation)
{
  T output[N];
  std::memset(output, 0xa5, sizeof(output));
  MPI_Request request = 127;
  check(MPI_Iallreduce(input, output, N, type, operation, MPI_COMM_WORLD, &request) == MPI_SUCCESS,
        "collective returns success");
  check(std::memcmp(input, output, sizeof(input)) == 0, "one-rank identity before wait");
  check(request == MPI_REQUEST_NULL, "collective supplies completed request");
  MPI_Status status;
  status.MPI_SOURCE = 127;
  check(MPI_Wait(&request, &status) == MPI_SUCCESS, "wait on completed collective");
  check(request == MPI_REQUEST_NULL, "wait retains null request");
  check(MPI_Wait(&request, MPI_STATUS_IGNORE) == MPI_SUCCESS, "repeat wait with ignored status");
  check(std::memcmp(input, output, sizeof(input)) == 0, "wait preserves reduction result");
}
}  // namespace

int main(int argc, char **argv)
{
  check(MPI_Init(&argc, &argv) == MPI_SUCCESS, "initialize serial stub");
  int ranks = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  check(ranks == 1, "single-rank stub oracle");

  const int integers[] = {-19, 0, 7, 91};
  const float singles[] = {-3.25f, 0.125f, 4.0f};
  const double doubles[] = {-17.0, 0.0, 0.03125, 9.25, 1024.5};
  const long long wide[] = {-9000000000LL, 13LL, 9000000001LL};
  check_identity(integers, MPI_INT, MPI_SUM);
  check_identity(singles, MPI_FLOAT, MPI_MAX);
  check_identity(doubles, MPI_DOUBLE, MPI_SUM);
  check_identity(doubles, MPI_DOUBLE, MPI_MIN);
  check_identity(wide, MPI_LONG_LONG, MPI_MAX);

  double in_place[] = {3.5, -2.25};
  const double expected[] = {3.5, -2.25};
  MPI_Request request = 127;
  check(MPI_Iallreduce(MPI_IN_PLACE, in_place, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD,
                      &request) == MPI_SUCCESS,
        "in-place collective");
  check(std::memcmp(in_place, expected, sizeof(expected)) == 0, "in-place identity");
  check(request == MPI_REQUEST_NULL && MPI_Wait(&request, MPI_STATUS_IGNORE) == MPI_SUCCESS,
        "in-place completion");

  double untouched = -41.5;
  request = 127;
  check(MPI_Iallreduce(doubles, &untouched, 0, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD,
                      &request) == MPI_SUCCESS,
        "zero-count collective");
  check(untouched == -41.5 && request == MPI_REQUEST_NULL, "zero count leaves buffer unchanged");
  check(MPI_Wait(&request, MPI_STATUS_IGNORE) == MPI_SUCCESS, "zero-count completion");

  MPI_Datatype pair_type;
  check(MPI_Type_contiguous(2, MPI_DOUBLE, &pair_type) == MPI_SUCCESS,
        "create contiguous datatype");
  check(MPI_Type_commit(&pair_type) == MPI_SUCCESS, "commit contiguous datatype");
  const double pair_input[] = {1.25, -3.5, 9.0, -0.0625};
  double pair_output[] = {0.0, 0.0, 0.0, 0.0};
  request = 127;
  check(MPI_Iallreduce(pair_input, pair_output, 2, pair_type, MPI_SUM, MPI_COMM_WORLD,
                      &request) == MPI_SUCCESS,
        "derived datatype collective");
  check(std::memcmp(pair_input, pair_output, sizeof(pair_input)) == 0,
        "derived datatype copies full extent");
  check(request == MPI_REQUEST_NULL && MPI_Wait(&request, MPI_STATUS_IGNORE) == MPI_SUCCESS,
        "derived datatype completion");
  check(MPI_Type_free(&pair_type) == MPI_SUCCESS, "free contiguous datatype");

  untouched = -41.5;
  check(MPI_Iallreduce(doubles, &untouched, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD,
                      nullptr) == MPI_ERR_ARG,
        "null request rejected");
  check(untouched == -41.5, "null request leaves output unchanged");
  request = 127;
  check(MPI_Iallreduce(doubles, &untouched, -1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD,
                      &request) == MPI_ERR_ARG,
        "negative count rejected");
  check(untouched == -41.5 && request == 127, "invalid count leaves output and request unchanged");

  MPI_Request completed[] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  check(MPI_Waitall(2, completed, MPI_STATUSES_IGNORE) == MPI_SUCCESS,
        "grid-style waitall compiles with ignored statuses");
  check(MPI_Finalize() == MPI_SUCCESS, "finalize serial stub");
  std::printf("MPI_Iallreduce serial stub: %d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
