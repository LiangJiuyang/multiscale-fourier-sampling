#include "rbdmk_treegeom.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace LAMMPS_NS {

RbdmkTreeBox rbdmk_box_intersect(const RbdmkTreeBox &x, const RbdmkTreeBox &y) {
  RbdmkTreeBox b;
  for (int d = 0; d < 3; ++d) {
    const int lo = std::max(x.a[d].lo, y.a[d].lo);
    const int hi = std::min(x.a[d].hi, y.a[d].hi);
    b.a[d] = RbdmkTreeRange{lo, hi};
  }
  return b;
}

RbdmkWrapSet rbdmk_wrap_range(long long lo, long long hi, int n) {
  RbdmkWrapSet w;
  if (n <= 0 || hi <= lo) return w;
  if (hi - lo >= (long long) n) {    // canonicalize the whole axis to ONE interval
    w.full_axis = true;
    w.niv = 1;
    w.iv[0] = RbdmkTreeRange{0, n};
    return w;
  }
  long long a = lo % (long long) n;
  if (a < 0) a += n;
  const long long b = a + (hi - lo);    // < a + n <= 2n
  if (b <= (long long) n) {
    w.niv = 1;
    w.iv[0] = RbdmkTreeRange{(int) a, (int) b};
  } else {
    // Ascending, and disjoint because b-n = a + (hi-lo) - n < a when hi-lo < n.
    w.niv = 2;
    w.iv[0] = RbdmkTreeRange{0, (int) (b - n)};
    w.iv[1] = RbdmkTreeRange{(int) a, n};
  }
  return w;
}

RbdmkWrapSet rbdmk_wrap_intersect_range(const RbdmkWrapSet &w, const RbdmkTreeRange &r) {
  RbdmkWrapSet o;
  for (int k = 0; k < w.niv; ++k) {
    const int lo = std::max(w.iv[k].lo, r.lo);
    const int hi = std::min(w.iv[k].hi, r.hi);
    if (hi > lo) o.iv[o.niv++] = RbdmkTreeRange{lo, hi};
  }
  return o;
}

namespace {

// Cell index of a normalized coordinate that may lie one whole period below or
// above [0,1). The period split happens HERE, before cell_of ever sees the
// value, and the offset comes back as an exact integer multiple of n.
//
// The two `!(w < 1.0)` guards are the case double arithmetic cannot express: a
// `u` so close to 0 from below that u+1 rounds up to exactly 1 still denotes a
// point strictly below the seam, whose periodic image lies in the LAST cell.
// Rounding must not be allowed to pull the coverage back INSIDE the axis --
// that direction drops charge. The same argument mirrored gives the upper case.
long long rbdmk_ext_cell(int n, double u) {
  if (u < 0.0) {
    const double w = u + 1.0;
    if (!(w < 1.0)) return -1;    // (n-1) - n
    return (long long) RbdmkTreeGeom::cell_of_n(n, w) - (long long) n;
  }
  if (u >= 1.0) {
    const double w = u - 1.0;
    if (!(w < 1.0)) return 2LL * n;    // more than a period out; caller clamps
    return (long long) RbdmkTreeGeom::cell_of_n(n, w) + (long long) n;
  }
  return RbdmkTreeGeom::cell_of_n(n, u);
}

}    // namespace

void rbdmk_tight_cell_range(int n, int P, int slab, double e, long long &clo, long long &chi) {
  if (n <= 0 || P <= 0) {    // not a valid axis
    clo = 0;
    chi = 0;
    return;
  }
  // A negative or NaN excursion is a caller bug, and the safe reading of it is
  // "no excursion" -- never a shrunken or inverted region, which would strand
  // atoms silently. (!(e > 0.0) catches NaN too.)
  if (!(e > 0.0)) e = 0.0;
  // An excursion of a whole box or more reaches every cell on the axis. Taking
  // it here also keeps the endpoint arithmetic below inside a single period,
  // which is what makes the one-shift rbdmk_ext_cell sufficient.
  if (e >= 1.0) {
    clo = 0;
    chi = n;
    return;
  }
  const double flo = (double) slab / (double) P;
  const double fhi = (double) (slab + 1) / (double) P;
  // Closed at the top (the measured maximum excursion is attained), then one
  // nextafter step outward at each FINAL endpoint -- see the header.
  const double lo = std::nextafter(flo - e, -HUGE_VAL);
  const double hi = std::nextafter(fhi + e, HUGE_VAL);
  clo = rbdmk_ext_cell(n, lo);
  chi = rbdmk_ext_cell(n, hi) + 1;    // +1: half-open, and the top is CLOSED
  if (chi - clo >= (long long) n) {   // canonical whole axis
    clo = 0;
    chi = n;
  }
}

RbdmkTreeBox rbdmk_parent_box(const RbdmkTreeBox &children) {
  RbdmkTreeBox b;
  for (int d = 0; d < 3; ++d) {
    if (children.a[d].empty()) {
      b.a[d] = RbdmkTreeRange{0, 0};
      continue;
    }
    const int lo = children.a[d].lo >> 1;
    const int hi = ((children.a[d].hi - 1) >> 1) + 1;
    b.a[d] = RbdmkTreeRange{lo, hi};
  }
  return b;
}

void RbdmkTreeGeom::init(const int nroot[3], int nlev, const int procgrid[3]) {
  if (nlev < 1)
    throw std::runtime_error("RbdmkTreeGeom::init: nlev must be >= 1");

  for (int d = 0; d < 3; ++d) {
    nroot_[d] = nroot[d];
    P_[d] = procgrid[d];
  }
  nlev_ = nlev;

  axis_owner_.assign(3 * nlev_, {});
  owned_range_.assign(3 * nlev_, {});

  for (int l = 0; l < nlev_; ++l) {
    for (int d = 0; d < 3; ++d) {
      const long long n = ncell(l, d);
      const long long P = P_[d];
      std::vector<int> &own = axis_owner_[l * 3 + d];
      own.resize((size_t) n);

      // Only slabs in [pLo,pHi) can overlap cell i, so this is O(n + P)
      // overall rather than O(n*P).
      for (long long i = 0; i < n; ++i) {
        long long pLo = (i * P) / n;
        long long pHi = ((i + 1) * P + n - 1) / n;    // ceil
        if (pLo < 0) pLo = 0;
        if (pHi > P) pHi = P;
        long long best = -1;
        int arg = (int) pLo;
        for (long long p = pLo; p < pHi; ++p) {
          const long long ov = rbdmk_axis_overlap(i, n, p, P);
          if (ov > best) {    // strict: lowest p wins ties
            best = ov;
            arg = (int) p;
          }
        }
        own[(size_t) i] = arg;
      }

      // own[] is monotone non-decreasing, so each slab's owned cells are one
      // contiguous range. Build it by a single sweep.
      std::vector<RbdmkTreeRange> &orange = owned_range_[l * 3 + d];
      orange.assign((size_t) P_[d], RbdmkTreeRange{0, 0});
      for (long long i = 0; i < n; ++i) {
        const int p = own[(size_t) i];
        if (orange[(size_t) p].extent() == 0) {
          orange[(size_t) p].lo = (int) i;
          orange[(size_t) p].hi = (int) i + 1;
        } else {
          orange[(size_t) p].hi = (int) i + 1;
        }
      }
    }
  }
}

int RbdmkTreeGeom::node_owner_bruteforce(int l, int i, int j, int k) const {
  const int idx[3] = {i, j, k};
  long long best = -1;
  int bestrank = 0;
  for (int px = 0; px < P_[0]; ++px) {
    for (int py = 0; py < P_[1]; ++py) {
      for (int pz = 0; pz < P_[2]; ++pz) {
        const int pc[3] = {px, py, pz};
        long long vol = 1;
        for (int d = 0; d < 3; ++d) vol *= rbdmk_axis_overlap(idx[d], ncell(l, d), pc[d], P_[d]);
        // Strictly greater keeps the first (lowest row-major) rank on ties.
        if (vol > best) {
          best = vol;
          bestrank = rank_id(px, py, pz);
        }
      }
    }
  }
  return bestrank;
}

RbdmkTreeBox RbdmkTreeGeom::owned_box(int l, int cart) const {
  int c[3];
  rank_coords(cart, c);
  RbdmkTreeBox b;
  for (int d = 0; d < 3; ++d) b.a[d] = owned_range_[l * 3 + d][(size_t) c[d]];
  return b;
}

RbdmkTreeBox RbdmkTreeGeom::touch_box(int l, int cart) const {
  int c[3];
  rank_coords(cart, c);
  RbdmkTreeBox b;
  for (int d = 0; d < 3; ++d) {
    const long long n = ncell(l, d);
    const long long P = P_[d];
    const long long p = c[d];
    // cells i with overlap > 0 against slab p: (i+1)*P > p*n and i*P < (p+1)*n
    long long lo = (p * n) / P;
    long long hi = ((p + 1) * n + P - 1) / P;    // ceil
    if (lo < 0) lo = 0;
    if (hi > n) hi = n;
    b.a[d] = RbdmkTreeRange{(int) lo, (int) hi};
  }
  return b;
}

RbdmkTreeBox RbdmkTreeGeom::producer_box(int l, int i, int j, int k) const {
  const int idx[3] = {i, j, k};
  RbdmkTreeBox b;
  for (int d = 0; d < 3; ++d) {
    const long long n = ncell(l, d);
    const long long P = P_[d];
    const long long ii = idx[d];
    long long lo = (ii * P) / n;
    long long hi = ((ii + 1) * P + n - 1) / n;    // ceil
    if (lo < 0) lo = 0;
    if (hi > P) hi = P;
    b.a[d] = RbdmkTreeRange{(int) lo, (int) hi};
  }
  return b;
}

}    // namespace LAMMPS_NS
