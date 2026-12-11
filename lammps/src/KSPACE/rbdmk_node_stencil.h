// Single shared-memory node implementation of the three near-level box sums.
// Each producer publishes its own occupied leaves. All work arrays have a
// single writer per box, with MPI shared-window synchronization between phases.
#ifndef LMP_RBDMK_NODE_STENCIL_H
#define LMP_RBDMK_NODE_STENCIL_H
#include "rbdmk_treegeom.h"
#include <algorithm>
#include <array>
#include <complex>
#include <cstring>
#include <memory>
#include <mpi.h>
#include <unordered_map>
#include <vector>

namespace LAMMPS_NS {
class RbdmkNodeStencil {
  struct Segment {
    int *slot;
    float *partial, *a, *b;
  };
  struct Level {
    int n, boxes, chunk;
    size_t offset;
  };
  MPI_Comm local = MPI_COMM_NULL;
  MPI_Win win = MPI_WIN_NULL;
  std::vector<Segment> mem;
  std::array<Level, 3> lv{};
  std::array<std::vector<float>, 18> phase;
  int rank = 0, ranks = 0, nh = 0, nt = 0, width = 0;
  static constexpr int leaves = 4096, capacity = 128;

  void sync() {
    MPI_Win_sync(win);
    MPI_Barrier(local);
    MPI_Win_sync(win);
  }
  float *plane(int l, int box, bool b) {
    const auto &v = lv[l];
    const auto &s = mem[box / v.chunk];
    return (b ? s.b : s.a) + (v.offset + size_t(box % v.chunk)) * width;
  }
  void start(MPI_Comm world, int head, int tail) {
    MPI_Comm_rank(world, &rank);
    MPI_Comm_size(world, &ranks);
    MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                        &local);
    int local_ranks = 0;
    MPI_Comm_size(local, &local_ranks);
    if (local_ranks != ranks)
      return;
    nh = head;
    nt = tail;
    width = 2 * (nt + nh);
    size_t count = 0;
    for (int l = 0; l < 3; ++l) {
      const int n = 4 << l, boxes = n * n * n,
                chunk = (boxes + ranks - 1) / ranks;
      lv[l] = {n, boxes, chunk, count};
      count += chunk;
    }
    const size_t partial_len = size_t(capacity) * 3 * width;
    const MPI_Aint bytes = leaves * sizeof(int) +
                           (partial_len + 2 * count * width) * sizeof(float);
    void *mine = nullptr;
    MPI_Comm_set_errhandler(local, MPI_ERRORS_RETURN);
    if (MPI_Win_allocate_shared(bytes, 1, MPI_INFO_NULL, local, &mine, &win) !=
        MPI_SUCCESS) {
      win = MPI_WIN_NULL;
      return;
    }
    MPI_Win_lock_all(0, win);
    for (int r = 0; r < ranks; ++r) {
      void *start = nullptr;
      MPI_Aint length = 0;
      int disp = 0;
      MPI_Win_shared_query(win, r, &length, &disp, &start);
      int *slots = static_cast<int *>(start);
      float *partials = reinterpret_cast<float *>(slots + leaves);
      float *a = partials + partial_len;
      mem.push_back({slots, partials, a, a + count * width});
    }
  }

public:
  ~RbdmkNodeStencil() {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized)
      return;
    if (win != MPI_WIN_NULL) {
      MPI_Win_unlock_all(win);
      MPI_Win_free(&win);
    }
    if (local != MPI_COMM_NULL)
      MPI_Comm_free(&local);
  }
  bool eligible(MPI_Comm world, const RbdmkTreeGeom &geom,
                const RbdmkLeafField<float> &h,
                const RbdmkLeafField<float> &t) {
    if (geom.nlev() != 3 || geom.ncell(0, 0) != 4 || geom.ncell(0, 1) != 4 ||
        geom.ncell(0, 2) != 4 || h.nmode() != 1095 || t.nmode() != 120)
      return false;
    if (local == MPI_COMM_NULL)
      start(world, h.nmode(), t.nmode());
    if (win == MPI_WIN_NULL)
      return false;
    int ok = h.occupied() == t.occupied() && h.occupied().size() <= capacity,
        all = 0;
    MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_MIN, local);
    return all;
  }
  void twists(int l, const std::vector<std::complex<float>> &h,
              const std::vector<std::complex<float>> &t) {
    constexpr int stride[3] = {9, 3, 1};
    for (int axis = 0; axis < 3; ++axis)
      for (int side = 0; side < 2; ++side) {
        const int row = 13 + (side ? 1 : -1) * stride[axis];
        auto &p = phase[l * 6 + axis * 2 + side];
        p.resize(width);
        std::memcpy(p.data(), h.data() + row * nh, nh * 2 * sizeof(float));
        std::memcpy(p.data() + 2 * nh, t.data() + row * nt,
                    nt * 2 * sizeof(float));
      }
  }
  void transport(const RbdmkLeafField<float> &h, const RbdmkLeafField<float> &t,
                 RbdmkLeafField<float> &ih, RbdmkLeafField<float> &it) {
    auto &mine = mem[rank];
    std::fill_n(mine.slot, leaves, -1);
    int slot = 0;
    for (long long id : h.occupied()) {
      mine.slot[id] = slot;
      for (int l = 0; l < 3; ++l) {
        float *out = mine.partial + (3 * slot + l) * width;
        std::memcpy(out, h.find(id, l), nh * 2 * sizeof(float));
        std::memcpy(out + 2 * nh, t.find(id, l), nt * 2 * sizeof(float));
      }
      ++slot;
    }
    sync();
    for (int l = 0; l < 3; ++l) {
      const auto &v = lv[l];
      const int edge = 16 / v.n;
      for (int box = rank * v.chunk;
           box < std::min(v.boxes, (rank + 1) * v.chunk); ++box) {
        float *q = plane(l, box, false);
        std::fill_n(q, width, 0.f);
        const int x = (box / (v.n * v.n)) * edge, y = (box / v.n % v.n) * edge,
                  z = (box % v.n) * edge;
        for (int i = x; i < x + edge; ++i)
          for (int j = y; j < y + edge; ++j)
            for (int k = z; k < z + edge; ++k) {
              const int leaf = (i * 16 + j) * 16 + k;
              for (const Segment &src : mem) {
                const int s = src.slot[leaf];
                if (s < 0)
                  continue;
                const float *part = src.partial + (3 * s + l) * width;
                for (int m = 0; m < width; ++m)
                  q[m] += part[m];
              }
            }
      }
    }
    sync();
    // A twisted three-point sum on each axis gives the original 27-point
    // periodic stencil. Every wrapped image carries its axis phase factor.
    for (int axis = 0; axis < 3; ++axis) {
      for (int l = 0; l < 3; ++l) {
        const auto &v = lv[l];
        const int stride = axis == 0 ? v.n * v.n : (axis == 1 ? v.n : 1);
        for (int box = rank * v.chunk;
             box < std::min(v.boxes, (rank + 1) * v.chunk); ++box) {
          int coord = box / stride % v.n;
          bool lo = coord == 0, hi = coord == v.n - 1, read_b = axis == 1;
          const float *left =
              plane(l, box + (lo ? (v.n - 1) : -1) * stride, read_b);
          const float *mid = plane(l, box, read_b);
          const float *right =
              plane(l, box + (hi ? 1 - v.n : 1) * stride, read_b);
          float *out = plane(l, box, !read_b);
          if (!lo && !hi) {
            for (int f = 0; f < width; ++f)
              out[f] = left[f] + mid[f] + right[f];
          } else {
            const float *p = phase[l * 6 + axis * 2 + int(hi)].data();
            const float *wrapped = lo ? left : right;
            const float *inner = lo ? right : left;
            for (int f = 0; f < width; f += 2) {
              const float re = wrapped[f], im = wrapped[f + 1];
              out[f] = mid[f] + inner[f] + (re * p[f] - im * p[f + 1]);
              out[f + 1] =
                  mid[f + 1] + inner[f + 1] + (im * p[f] + re * p[f + 1]);
            }
          }
        }
      }
      sync();
    }
    ih.begin_step();
    it.begin_step();
    for (long long id : h.occupied()) {
      for (int l = 0; l < 3; ++l) {
        const int shift = 2 - l, n = lv[l].n;
        const int box =
            (((int(id) / 256) >> shift) * n + ((int(id) / 16 % 16) >> shift)) *
                n +
            ((int(id) % 16) >> shift);
        const float *in = plane(l, box, true);
        std::memcpy(ih.block(id, l), in, 2 * nh * sizeof(float));
        std::memcpy(it.block(id, l), in + 2 * nh, 2 * nt * sizeof(float));
      }
    }
  }
};
inline auto &rbdmk_node_stencils() {
  static thread_local std::unordered_map<const void *,
                                         std::unique_ptr<RbdmkNodeStencil>>
      states;
  return states;
}
} // namespace LAMMPS_NS
#endif
