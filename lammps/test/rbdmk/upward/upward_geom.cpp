#include "upward_geom.h"

namespace upward {

Geometry::Geometry(const double L[3], const int base[3], int maxlev, const int procs[3])
{
  for (int d = 0; d < 3; ++d) {
    L_[d] = L[d];
    n0_[d] = base[d];
  }
  geom_.init(base, maxlev + 1, procs);
}

void Geometry::subdomain_u(int r, double lo[3], double hi[3]) const
{
  int c[3];
  rank_coords(r, c);
  for (int d = 0; d < 3; ++d) {
    lo[d] = slab_lo_u(d, c[d]);
    hi[d] = slab_hi_u(d, c[d]);
  }
}

void Geometry::subdomain(int r, double lo[3], double hi[3]) const
{
  subdomain_u(r, lo, hi);
  for (int d = 0; d < 3; ++d) {
    lo[d] *= L_[d];
    hi[d] *= L_[d];
  }
}

}  // namespace upward
