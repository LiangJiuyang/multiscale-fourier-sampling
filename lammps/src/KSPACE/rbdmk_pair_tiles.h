// Spatially ordered Verlet tiles for the opt-in Newton half-list path.
#ifndef LMP_RBDMK_PAIR_TILES_H
#define LMP_RBDMK_PAIR_TILES_H

#include "atom.h"
#include "rbdmk_pair_simd.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace LAMMPS_NS {
struct RbdmkPairTiles {
  static constexpr int I = 4, J = 16;
  struct Tile {
    int j;
    std::array<unsigned short, I> mask{};
  };
  struct alignas(64) Block {
    float x[J], y[J], z[J];
    float q[J], fx[J], fy[J], fz[J];
    std::array<double, 3> center{};
    unsigned oxy;
  };
  std::vector<std::array<double, 3>> reference;
  struct Special {
    int i, j, kind;
  };
  std::array<double, 3> origin{};
  double coordinate_span = 1.;
  std::vector<int> order, pos, offsets;
  std::vector<Tile> tiles;
  std::vector<Special> special;
  std::vector<Block> blocks;
  int nlocal = -1, natoms = -1;
  bool valid = false, unique = true, enabled = false;

  static uint64_t spread3(uint64_t v)
  {
    v &= 0x1fffff;
    v = (v | (v << 32)) & 0x1f00000000ffffULL;
    v = (v | (v << 16)) & 0x1f0000ff0000ffULL;
    v = (v | (v << 8)) & 0x100f00f00f00f00fULL;
    v = (v | (v << 4)) & 0x10c30c30c30c30c3ULL;
    return (v | (v << 2)) & 0x1249249249249249ULL;
  }

  bool occasional = false;
  void arrange(int nl, int n, double **x)
  {
    nlocal = nl;
    natoms = n;
    valid = true;
    unique = true;
    tiles.clear();
    special.clear();
    const int nb = (n + J - 1) / J;
    blocks.resize(nb);
    order.resize(n);
    pos.resize(n);
    std::iota(order.begin(), order.end(), 0);
    std::array<double, 3> lo{};
    if (n) {
      std::copy_n(x[0], 3, lo.begin());
      for (int j = 1; j < n; ++j)
        for (int k = 0; k < 3; ++k) lo[k] = std::min(lo[k], x[j][k]);
    }
    origin = lo;
    reference.resize(n);
    for (int j = 0; j < n; ++j) std::copy_n(x[j], 3, reference[j].begin());
    double extent = 1.;
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < 3; ++k) extent = std::max(extent, x[j][k] - lo[k]);
    coordinate_span = extent;
    std::vector<uint64_t> key(n);
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < 3; ++k) {
        const auto cell = static_cast<uint64_t>(std::min(2097151., (x[j][k] - lo[k]) * 2.));
        key[j] |= spread3(cell) << k;
      }
    }
    auto spatial = [&](int a, int b) {
      return key[a] < key[b] || (key[a] == key[b] && a < b);
    };
    // Keep owners first for the row blocks. Ghost positions remain image-specific.
    std::sort(order.begin(), order.begin() + nl, spatial);
    std::sort(order.begin() + nl, order.end(), spatial);
    for (int j = 0; j < n; ++j) pos[order[j]] = j;
    for (int s = 0; s < n; s += J)
      for (int d = 0; d < 3; ++d)
        blocks[s / J].center[d] = std::nearbyint(x[order[s]][d] / 4.) * 4.;
  }
  void build(int nl, int n, double **x, int inum, int *ilist, int *num, int **neighbors)
  {
    arrange(nl, n, x);
    const int nb = blocks.size();
    std::vector<unsigned char> listed(nl);
    for (int ii = 0; ii < inum; ++ii) listed[ilist[ii]] = 1;
    std::vector<int> seen(nb, -1), loc(nb);
    const int ni = (nl + I - 1) / I;
    offsets.resize(ni + 1);
    for (int g = 0; g < ni; ++g) {
      offsets[g] = tiles.size();
      for (int a = 0; a < I && g * I + a < nl; ++a) {
        int i = order[g * I + a];
        if (!listed[i]) continue;
        for (int k = 0; k < num[i]; ++k) {
          const unsigned e = static_cast<unsigned>(neighbors[i][k]);
          const int j = e & NEIGHMASK;
          const int kind = (e >> SBBITS) & 3;
          if (kind) {
            special.push_back({i, j, kind});
            continue;
          }
          const int s = pos[j], b = s / J, bit = 1u << (s % J);
          if (seen[b] != g) {
            seen[b] = g;
            loc[b] = tiles.size();
            tiles.push_back(Tile{b, {}});
          }
          auto &m = tiles[loc[b]].mask[a];
          if (m & bit) unique = false;
          m |= bit;
        }
      }
      std::sort(tiles.begin() + offsets[g], tiles.end(), [](const Tile &a, const Tile &b) {
        return a.j < b.j;
      });
    }
    offsets[ni] = tiles.size();
  }
#ifdef RBDMK_PAIR_HAVE_AVX512
  // Build packet neighbors directly from the spatially ordered atom blocks.
  // Keep each local/local pair once by sorted position and split inter-rank
  // pairs by atom tag. Each ghost retains its own periodic image and position.
  RBDMK_PAIR_TGT_AVX512 void geometry(int nl, int n, double **x, const tagint *tag, int **nspecial,
                                      tagint **partners, double radius, Atom *atom)
  {
    arrange(nl, n, x);
    struct Box {
      std::array<double, 3> lo, hi;
      int end = -1, block = -1, stop = 0;
    };
    std::vector<Box> tree;
    const int nj = blocks.size();
    if (nj == 0) {
      offsets.assign(1, 0);
      return;
    }
    tree.reserve(2 * nj);
    auto build_node = [&](auto &self, int left, int right) -> int {
      const int idx = tree.size();
      tree.push_back({});
      Box b{};
      if (right - left == 1) {
        b.block = left;
        for (int a = 0; a < 3; ++a) b.lo[a] = b.hi[a] = x[order[left * J]][a];
        for (int s = left * J + 1; s < std::min(n, (left + 1) * J); ++s)
          for (int a = 0; a < 3; ++a) {
            b.lo[a] = std::min(b.lo[a], x[order[s]][a]);
            b.hi[a] = std::max(b.hi[a], x[order[s]][a]);
          }
      } else {
        const int mid = (left + right) / 2;
        const int first = self(self, left, mid), second = self(self, mid, right);
        for (int a = 0; a < 3; ++a) {
          b.lo[a] = std::min(tree[first].lo[a], tree[second].lo[a]);
          b.hi[a] = std::max(tree[first].hi[a], tree[second].hi[a]);
        }
      }
      b.end = tree.size();
      b.stop = right * J;
      tree[idx] = b;
      return idx;
    };
    build_node(build_node, 0, nj);
    struct alignas(64) Coord {
      float x[J]{}, y[J]{}, z[J]{};
      int tag[J]{};
    };
    std::vector<Coord> xyz(nj);
    for (int s = 0; s < n; ++s) {
      const int j = order[s];
      auto &b = xyz[s / J];
      const int a = s % J;
      b.x[a] = x[j][0] - origin[0];
      b.y[a] = x[j][1] - origin[1];
      b.z[a] = x[j][2] - origin[2];
      b.tag[a] = int(tag[j]);
    }
    const double rsq = radius * radius;
    // Cartesian differences are evaluated in local float only for the padded
    // Verlet filter. Expand by a rounding bound; the force cutoff is unchanged.
    double span = 1;
    for (int k = 0; k < 3; ++k) span = std::max(span, tree[0].hi[k] - tree[0].lo[k]);
    const double margin = 16 * std::numeric_limits<float>::epsilon() * (span + radius + 1.);
    const auto bound = _mm512_set1_ps((radius + margin) * (radius + margin));
    const int ni = (nl + I - 1) / I;
    offsets.resize(ni + 1);
    std::vector<std::array<unsigned short, I>> clear(nj);
    std::vector<int> marked(nj, -1);
    for (int g = 0; g < ni; ++g) {
      offsets[g] = tiles.size();
      const int nrow = std::min(I, nl - g * I);
      Box ib{};
      for (int k = 0; k < 3; ++k) ib.lo[k] = ib.hi[k] = x[order[g * I]][k];
      for (int a = 1; a < nrow; ++a)
        for (int k = 0; k < 3; ++k) {
          double v = x[order[g * I + a]][k];
          ib.lo[k] = std::min(ib.lo[k], v);
          ib.hi[k] = std::max(ib.hi[k], v);
        }
      // Resolve the sparse bonded exceptions once, using the LAMMPS atom
      // map including all local images. The main search handles only masks.
      for (int a = 0; a < nrow; ++a) {
        const int si = g * I + a, i = order[si];
        for (int u = 0; u < nspecial[i][2]; ++u)
          for (int j = atom->map(partners[i][u]); j >= 0; j = atom->sametag[j]) {
            const int sj = pos[j], block = sj / J;
            if (j < nl ? sj <= si : tag[j] <= tag[i]) continue;
            const double dx = x[i][0] - x[j][0], dy = x[i][1] - x[j][1], dz = x[i][2] - x[j][2];
            if (dx * dx + dy * dy + dz * dz > (radius + margin) * (radius + margin)) continue;
            if (marked[block] != g) {
              clear[block].fill(0);
              marked[block] = g;
            }
            clear[block][a] |= 1u << (sj % J);
            const int kind = u < nspecial[i][0] ? 1 : (u < nspecial[i][1] ? 2 : 3);
            special.push_back({i, j, kind});
          }
      }
      for (int node = 0; node < int(tree.size());) {
        const auto &jb = tree[node];
        if (jb.stop <= g * I) {
          node = jb.end;
          continue;
        }
        double sep2 = 0;
        for (int k = 0; k < 3; ++k) {
          const double sep = std::max(0., std::max(jb.lo[k] - ib.hi[k], ib.lo[k] - jb.hi[k]));
          sep2 += sep * sep;
        }
        if (sep2 > rsq) {
          node = jb.end;
          continue;
        }
        ++node;
        if (jb.block < 0) continue;
        const int b = jb.block, start = b * J, stop = std::min(start + J, n);
        if (stop <= g * I) continue;
        const unsigned live = (1u << (stop - start)) - 1;
        const unsigned localmask = (1u << std::max(0, std::min(J, nl - start))) - 1;
        const auto &jc = xyz[b];
        const auto jx = _mm512_load_ps(jc.x), jy = _mm512_load_ps(jc.y), jz = _mm512_load_ps(jc.z);
        const auto jt = _mm512_load_si512(jc.tag);
        Tile tile{b, {}};
        unsigned any = 0;
        for (int a = 0; a < nrow; ++a) {
          const int si = g * I + a, i = order[si];
          unsigned mask = live;
          if (start < nl) mask &= ~((1u << std::max(0, std::min(J, si + 1 - start))) - 1);
          if (stop > nl) {
            unsigned higher =
                _mm512_cmp_epi32_mask(jt, _mm512_set1_epi32(int(tag[i])), _MM_CMPINT_GT);
            mask &= higher | localmask;
          }
          if (!mask) continue;
          const auto &ic = xyz[si / J];
          const int k = si % J;
          auto dx = _mm512_sub_ps(_mm512_set1_ps(ic.x[k]), jx),
               dy = _mm512_sub_ps(_mm512_set1_ps(ic.y[k]), jy),
               dz = _mm512_sub_ps(_mm512_set1_ps(ic.z[k]), jz);
          auto rr = _mm512_fmadd_ps(dx, dx, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dz, dz)));
          mask = _mm512_mask_cmp_ps_mask(mask, rr, bound, _CMP_LE_OQ);
          if (!mask) continue;
          if (marked[b] == g) mask &= ~unsigned(clear[b][a]);
          tile.mask[a] = mask;
          any |= mask;
        }
        if (any) tiles.push_back(tile);
      }
    }
    offsets[ni] = tiles.size();
  }

#endif
};
}    // namespace LAMMPS_NS
#endif
