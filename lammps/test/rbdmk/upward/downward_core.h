// Operators for the downward half of the demo: same-level O2I, the periodic
// image phase, and the parent->child translation.
// See docs/superpowers/plans/downwardpass_demo.md sections 2 and 3.
//
// The incoming (local) representation around node A is
//
//     F_A(x) = sum_m J_A(m) exp[+i k_m . (x - c_A)]
//
// so parent->child translation is diagonal,
//
//     D(A->C, m) = exp[+i k_m . (c_C - c_A)]
//
// which is the conjugate of the upward child->parent factor and, like it,
// takes only eight distinct values per level.
//
// Together with the upward translation this makes the whole pipeline exact:
// the product of translations from level l down to L telescopes to
// exp(+i k.(c_B - c_{A_l})), so accumulating every level's lateral
// contribution J downward and evaluating once at the leaf is algebraically
// identical to evaluating each level's contribution at the particle and
// summing. The 1e-11 gates therefore test plumbing -- ownership, stencil
// wrapping, schedule symmetry, packing order -- and not accuracy.
#pragma once

#include "upward_field.h"
#include "upward_geom.h"

namespace upward {

// ---------------------------------------------------------------------------
// 3x3x3 stencil. Offset (dx,dy,dz) in {-1,0,1}^3 <-> index 0..26.
constexpr int kStencil = 27;

inline int stencil_index(int dx, int dy, int dz)
{
  return ((dx + 1) * 3 + (dy + 1)) * 3 + (dz + 1);
}
inline void stencil_offset(int s, int &dx, int &dy, int &dz)
{
  dz = s % 3 - 1;
  dy = (s / 3) % 3 - 1;
  dx = s / 9 - 1;
}

// Wrap an unwrapped cell index into [0,n) and report the periodic image shift.
// u = a + delta with delta in {-1,0,1} and a in [0,n), so u is in [-1,n] and
// the shift is always in {-1,0,1} -- which is why the image-phase table below
// only needs 27 entries.
inline int wrap_index(int u, int n, int &shift)
{
  int w = u % n;
  if (w < 0) w += n;
  shift = (u - w) / n;
  return w;
}

// ---------------------------------------------------------------------------
// Deterministic synthetic O2I weights W(l, offset, m), plan section 3.
//
// Complex, offset-dependent and mode-dependent on purpose. The
// offset-dependence is what gives the duplicate-wrapped-neighbour gate its
// teeth: on a coarse axis, offsets -1 and +1 land on the same stored node, and
// only W distinguishes them once the image phase turns out to be trivial (see
// ImagePhase below). If W were offset-independent, merging those two records
// would be undetectable.
class O2ITable {
 public:
  O2ITable(const Geometry &g, const Modes &md);
  const cplx *w(int lev, int soff) const
  {
    return &t_[(size_t)lev][(size_t)soff * M_];
  }
  int modes() const { return M_; }

 private:
  int M_;
  std::vector<std::vector<cplx>> t_;   // [lev][soff*M + m]
};

// ---------------------------------------------------------------------------
// Periodic image phase exp(+i k_m . (shift o L)), indexed by the same 27-way
// encoding as the stencil (shift components are in {-1,0,1}).
//
// For the commensurate mode set this demo uses -- k_m = 2*pi*n_m/L with
// integer n_m -- every entry is exactly 1, because k_m.(s o L) = 2*pi*(n_m.s).
// That is worth being explicit about: the plan treats the wrap phase as a
// distinct factor and calls the duplicate-wrapped-neighbour case an important
// gate, but a buggy wrap phase cannot fail that gate while the modes stay
// commensurate. The table is still computed and applied generally, so the code
// stays correct if the mode set ever becomes incommensurate, and
// max_deviation_from_unity() lets a test assert the triviality rather than
// leave it as folklore.
class ImagePhase {
 public:
  ImagePhase(const Geometry &g, const Modes &md);
  const cplx *p(int shift_index) const
  {
    return &t_[(size_t)shift_index * M_];
  }
  bool trivial() const { return trivial_; }
  double max_deviation_from_unity() const { return maxdev_; }

 private:
  int M_;
  bool trivial_;
  double maxdev_;
  std::vector<cplx> t_;                // [shift*M + m]
};

// ---------------------------------------------------------------------------
// Parent->child translation D(A->C,m) = exp(+i k_m.(c_C - c_A)), eight per
// level, indexed by octant (bx<<2)|(by<<1)|bz. Conjugate of the upward
// child->parent factor, which PhaseTables already stores; kept as its own
// table so the downward code never has to remember to conjugate.
class DownTranslate {
 public:
  DownTranslate(const Geometry &g, const Modes &md);
  const cplx *d(int plev, int oct) const
  {
    return &t_[(size_t)plev][(size_t)oct * M_];
  }

 private:
  int M_;
  std::vector<std::vector<cplx>> t_;
};

// Evaluate the local expansion of one node at one particle:
//   sum_m J(m) exp(+i k_m.(x - c))
// `phase` must hold exp(-i k_m.x) conjugated appropriately by the caller; the
// helper below does the straightforward thing instead, for reference use.
double evaluate_local(const Modes &md, const cplx *J, const double x[3],
                      const double c[3]);

}  // namespace upward
