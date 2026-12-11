// Modes, particles, node coefficient storage and the particle->node kernel for
// the upward-pass demo. See docs/superpowers/plans/upwardpass_demo.md
// sections 3, 5 and 8.
//
// The outgoing expansion of node B is
//
//     Q_B(m) = sum_{i in B} q_i exp(-i k_m . (x_i - c_B))
//
// evaluated as q_i exp(-i k_m . x_i) * exp(+i k_m . c_B). The second factor is
// separable in the three axes because node centres lie on a product grid, so
// it comes from three small 1D tables per level instead of a nodes x modes
// table. That matters for the flat baseline (plan section 8), which visits
// every level: the per-particle transcendentals are paid once for all levels
// rather than once per level, so the baseline is not handicapped on compute
// while the demo measures communication.
#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include "upward_geom.h"

namespace upward {

using cplx = std::complex<double>;

// Fixed mode set shared by every level (plan section 3), which is what makes
// the child->parent translation exact rather than approximate.
struct Modes {
  int M = 0;
  std::vector<double> k;    // 3*M, physical wavevectors

  const double *kv(int m) const { return &k[3 * (size_t)m]; }
};

// Integer-triple modes k = 2*pi*n/L with |n_d| <= kmax. Mode 0 is n = 0 on
// purpose: Q_B(0) is the total charge in B, which gives every stage of the
// pipeline a cheap exactly-conserved invariant. Deterministic in `seed` so all
// ranks and the serial reference build the identical set.
Modes make_modes(const Geometry &g, int M, int kmax, unsigned seed);

struct Particles {
  long long n = 0;
  std::vector<double> u;    // 3n, normalized coordinates in [0,1)
  std::vector<double> q;    // n

  const double *pos(long long i) const { return &u[3 * (size_t)i]; }
};

// Particles uniform in rank r's normalized subdomain, charges in [-1,1) with
// the rank total removed so the box is close to neutral. Seeded by (seed,r) so
// a serial reference can regenerate every rank's particles by looping r --
// this is what makes the serial comparison in M6 possible at all.
Particles make_particles(const Geometry &g, int r, long long n, unsigned seed);

// Dense coefficient block over a Box3 of nodes, M modes each, node-major.
struct NodeField {
  Box3 box;
  int M = 0;
  std::vector<cplx> c;

  void init(const Box3 &b, int m)
  {
    box = b;
    M = m;
    c.assign((size_t)b.count() * m, cplx(0.0, 0.0));
  }
  void zero() { std::fill(c.begin(), c.end(), cplx(0.0, 0.0)); }
  long long nnodes() const { return box.count(); }
  long long slot(int i, int j, int k) const
  {
    return ((long long)(i - box.a[0].lo) * box.a[1].extent() +
            (j - box.a[1].lo)) *
               box.a[2].extent() +
           (k - box.a[2].lo);
  }
  cplx *at(int i, int j, int k) { return c.data() + slot(i, j, k) * M; }
  const cplx *at(int i, int j, int k) const
  {
    return c.data() + slot(i, j, k) * M;
  }
  cplx *at_slot(long long s) { return c.data() + s * M; }
  const cplx *at_slot(long long s) const { return c.data() + s * M; }
};

// Per-level phase tables.
class PhaseTables {
 public:
  PhaseTables(const Geometry &g, const Modes &md);

  // exp(+i k_m[d] * centre_d(lev, i)); index i*M + m.
  const cplx *center(int lev, int d) const
  {
    return center_[lev * 3 + d].data();
  }
  // exp(-i k_m . (c_child - c_parent)) for parent level `plev`; the offset is
  // (+/-) W/4 per axis with W the parent width, so there are exactly 8 of them
  // per level. Index oct*M + m with oct = (bx<<2)|(by<<1)|bz.
  const cplx *translate(int plev) const { return trans_[plev].data(); }

 private:
  int M_;
  std::vector<std::vector<cplx>> center_;   // [lev*3+d]
  std::vector<std::vector<cplx>> trans_;    // [parent level]
};

// Scatters local particles into one NodeField per level.
//
// `targets[lev]` may be null to skip that level; the tree path passes only the
// leaf level, the flat baseline passes every level. Each target's box must
// contain the cell of every local particle -- that is guaranteed when the box
// is the rank's touch_box and the particles are inside its subdomain, and is
// checked rather than assumed, because a particle outside the box would
// otherwise be dropped without trace.
class PartialBuilder {
 public:
  PartialBuilder(const Geometry &g, const Modes &md, const PhaseTables &ph)
      : g_(g), md_(md), ph_(ph)
  {
  }

  // Returns the number of particles that fell outside a target box; must be 0.
  long long scatter(const Particles &p, const std::vector<NodeField *> &targets);

 private:
  const Geometry &g_;
  const Modes &md_;
  const PhaseTables &ph_;
  std::vector<cplx> buf_;   // chunk*M source phases
};

}  // namespace upward
