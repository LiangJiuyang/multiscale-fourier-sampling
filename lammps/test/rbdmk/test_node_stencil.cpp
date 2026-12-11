// Compare shared-node transport with a direct periodic, complex-valued 27-box
// sum.
#include "rbdmk_node_stencil.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

using namespace LAMMPS_NS;
using Complex = std::complex<float>;
using Field = RbdmkLeafField<float>;
using Cell = std::array<int, 3>;

namespace {
constexpr int head_modes = 1095, tail_modes = 120, levels = 3;
const Cell sites[] = {{0, 0, 0},  {15, 15, 15}, {1, 15, 0},
                      {14, 0, 1}, {8, 8, 8},    {7, 8, 6}};
constexpr int nsites = sizeof(sites) / sizeof(sites[0]);

int leaf_id(const Cell &cell) {
  return (cell[0] * 16 + cell[1]) * 16 + cell[2];
}

bool contributes(int rank, int site, int epoch, int ranks) {
  if (ranks > 2 && rank == ranks - 1)
    return false;
  return site != epoch && ((rank + site) % 2 == 0 || site == 1);
}

Complex value(int rank, int site, int level, int mode, int channel) {
  const float k = 1.0f + .01f * (mode % 71) + .11f * channel;
  return {k * (rank + 1) * (site + 1) * .18f, k * (level - site) * .29f};
}

Complex twist(int a, int b, int c, int l, int m, int channel) {
  const float angle =
      (a * .31f + b * .13f - c * .24f) * (1 + m % 7 + channel) / (l + 1);
  return std::polar(1.0f, angle);
}

std::vector<Complex> twists(int count, int l, int channel) {
  std::vector<Complex> out(27 * count);
  for (int a = -1; a <= 1; ++a)
    for (int b = -1; b <= 1; ++b)
      for (int c = -1; c <= 1; ++c)
        for (int m = 0; m < count; ++m)
          out[(((a + 1) * 3 + b + 1) * 3 + c + 1) * count + m] =
              twist(a, b, c, l, m, channel);
  return out;
}

Complex reference(const Cell &target, int level, int mode, int channel,
                  int epoch, int ranks) {
  const int n = 4 << level, edge = 16 / n;
  Complex result{};
  for (int s = 0; s < nsites; ++s) {
    Cell wrap{};
    bool neighbor = true;
    for (int axis = 0; axis < 3; ++axis) {
      int dx = sites[s][axis] / edge - target[axis] / edge;
      if (dx == n - 1) {
        dx = -1;
        wrap[axis] = -1;
      } else if (dx == 1 - n) {
        dx = 1;
        wrap[axis] = 1;
      }
      if (std::abs(dx) > 1)
        neighbor = false;
    }
    if (!neighbor)
      continue;
    for (int r = 0; r < ranks; ++r)
      if (contributes(r, s, epoch, ranks))
        result += twist(wrap[0], wrap[1], wrap[2], level, mode, channel) *
                  value(r, s, level, mode, channel);
  }
  return result;
}
} // namespace

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  int failed = 0;
  {
    RbdmkTreeGeom geom;
    int roots[3] = {4, 4, 4}, procs[3] = {ranks, 1, 1};
    geom.init(roots, levels, procs);
    RbdmkNodeStencil stencil;
    Field h, t, oh, ot;
    h.init(levels, head_modes);
    t.init(levels, tail_modes);
    oh.init(levels, head_modes);
    ot.init(levels, tail_modes);
    for (int epoch = 0; epoch < 2; ++epoch) {
      h.begin_step();
      t.begin_step();
      for (int s = 0; s < nsites; ++s) {
        if (!contributes(rank, s, epoch, ranks))
          continue;
        const int id = leaf_id(sites[s]);
        for (int l = 0; l < levels; ++l) {
          Complex *hp = h.block(id, l), *tp = t.block(id, l);
          for (int m = 0; m < head_modes; ++m)
            hp[m] = value(rank, s, l, m, 0);
          for (int m = 0; m < tail_modes; ++m)
            tp[m] = value(rank, s, l, m, 1);
        }
      }
      if (!stencil.eligible(MPI_COMM_WORLD, geom, h, t)) {
        failed = 1;
        break;
      }
      for (int l = 0; l < levels; ++l)
        stencil.twists(l, twists(head_modes, l, 0), twists(tail_modes, l, 1));
      stencil.transport(h, t, oh, ot);
      if (oh.occupied() != h.occupied() || ot.occupied() != t.occupied())
        failed = 1;
      for (int s = 0; s < nsites; ++s) {
        if (!contributes(rank, s, epoch, ranks))
          continue;
        for (int l = 0; l < levels; ++l)
          for (int channel = 0; channel <= 1; ++channel) {
            const auto *out = (channel ? ot : oh).find(leaf_id(sites[s]), l);
            const int count = channel ? tail_modes : head_modes;
            for (const int m : {0, 1, 37, count - 1}) {
              const auto exact =
                  reference(sites[s], l, m, channel, epoch, ranks);
              if (!out ||
                  !(std::abs(out[m] - exact) <= 2.e-5f * (1 + std::abs(exact))))
                failed = 1;
            }
          }
      }
    }
    h.begin_step();
    t.begin_step();
    if (rank == 0)
      for (int i = 0; i < 129; ++i) {
        h.block(i, 0);
        t.block(i, 0);
      }
    if (stencil.eligible(MPI_COMM_WORLD, geom, h, t))
      failed = 1;
  }
  int result;
  MPI_Allreduce(&failed, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (!rank)
    std::printf("%s periodic stencil, empty ranks, epoch reset, capacity "
                "fallback (%d ranks)\n",
                result ? "FAIL" : "PASS", ranks);
  MPI_Finalize();
  return result;
}
