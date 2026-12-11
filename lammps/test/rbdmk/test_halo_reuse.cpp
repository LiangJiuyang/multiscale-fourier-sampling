// Small MPI gate for unique-peer handshakes and reuse across changing payloads.
// Link only rbdmk_comm.cpp and rbdmk_tree.cpp; no force kernels are needed.
#include "check.h"
#include "rbdmk_comm.h"

#include <vector>

using namespace LAMMPS_NS;

namespace {

struct Field : RbdmkBoxField {
  int p;
  std::vector<double> values;
  std::vector<unsigned char> present;
  std::vector<long> ids;

  Field(long nbox, int modes) : p(modes), values((size_t) nbox * 2 * modes, 0.0),
                               present((size_t) nbox, 0) {}
  int nmode() const override { return p; }
  const std::vector<long>& occupied() const override { return ids; }
  bool has(long b) const override { return present[(size_t) b] != 0; }
  void read(long b, double* out) const override {
    for (int j = 0; j < 2 * p; ++j) out[j] = values[(size_t) b * 2 * p + j];
  }
  void read_wire(long b, RbdmkWire* out) const override {
    for (int j = 0; j < 2 * p; ++j) out[j] = (RbdmkWire) values[(size_t) b * 2 * p + j];
  }
  template<class T> void add_values(long b, const T* in) {
    if (!has(b)) {
      present[(size_t) b] = 1;
      ids.push_back(b);
    }
    for (int j = 0; j < 2 * p; ++j) values[(size_t) b * 2 * p + j] += in[j];
  }
  void add(long b, const double* in) override { add_values(b, in); }
  void add_wire(long b, const RbdmkWire* in) override { add_values(b, in); }
};

void fill(Field& field, const RbdmkTree& tree, int rank, int shape) {
  // Dense -> one box on one rank -> empty exercises shrinking live payloads.
  if (field.p == 0 || shape == 2 || (shape == 1 && rank != 0)) return;
  std::vector<double> row((size_t) 2 * field.p);
  const int limit = shape == 1 ? 1 : 3;
  for (int i = 0; i < limit; ++i) {
    const double x[3] = {4.0 * i + 1.0, 1.0, 1.0};
    for (int j = 0; j < 2 * field.p; ++j)
      row[(size_t) j] = (rank + 1) * (i + 1) + (j + 1) / 16.0;
    field.add(tree.box_index(0, x), row.data());
  }
}

}    // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int me, nranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);
  RbdmkTree tree;
  const double box[3] = {12.0, 12.0, 12.0};
  tree.init_topology(box, 4.0, 216, 1);
  const long nbox = (long) tree.level_dims(0, 0) * tree.level_dims(0, 1) * tree.level_dims(0, 2);

  // Exercise each axis with reversed grid-to-rank numbering.
  for (int axis = 0; axis < 3; ++axis) {
    int pg[3] = {1, 1, 1}, loc[3] = {0, 0, 0};
    pg[axis] = nranks;
    loc[axis] = nranks - 1 - me;
    std::vector<int> rank_map((size_t) nranks);
    for (int i = 0; i < nranks; ++i) rank_map[(size_t) i] = nranks - 1 - i;
    double lo[3] = {0, 0, 0}, hi[3] = {12, 12, 12}, ext[3] = {12, 12, 12};
    lo[axis] = 12.0 * loc[axis] / nranks;
    hi[axis] = 12.0 * (loc[axis] + 1) / nranks;
    // A conservative extent lower bound forces more than 15 hops even at small
    // rank counts. Every peer needs both slabs; on this three-box axis their
    // union covers the entire field, so a direct serial sum is the oracle.
    ext[axis] = 8.0 / (nranks + 20.0);
    RbdmkHaloExchange halo;
    halo.init(MPI_COMM_WORLD, &tree, pg, loc, rank_map.data(), lo, hi, ext, 0.0);
    const int modes[] = {19, 2, 11, 3, 0, 7, 19};
    const int shapes[] = {0, 1, 0, 2, 0, 1, 0};
    for (int trial = 0; trial < 7; ++trial) {
      Field actual(nbox, modes[trial]), expected(nbox, modes[trial]);
      fill(actual, tree, me, shapes[trial]);
      for (int rank = 0; rank < nranks; ++rank) fill(expected, tree, rank, shapes[trial]);
      halo.sum_partials(0, actual);
      CHECK_TRUE(actual.values == expected.values); // dyadic values sum exactly in FP32 too
      CHECK_TRUE(actual.present == expected.present);
      const int count_sends = modes[trial] ? nranks - 1 : 0;
      CHECK_TRUE(halo.last_msgs() == count_sends + 2 * halo.last_partners());
      if (!modes[trial] || shapes[trial] == 2) {
        CHECK_TRUE(halo.last_bytes() == 0);
        CHECK_TRUE(halo.last_bytes_recv() == 0);
        CHECK_TRUE(halo.last_partners() == 0);
      }
    }
  }
  int total = 0;
  MPI_Allreduce(&g_failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0) std::printf("test_halo_reuse: %s (%d failures)\n", total ? "FAIL" : "OK", total);
  MPI_Finalize();
  return total ? 1 : 0;
}
