#include "downward_core.h"

#include <cmath>

namespace upward {

O2ITable::O2ITable(const Geometry &g, const Modes &md) : M_(md.M)
{
  t_.resize((size_t)g.nlevels());
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    std::vector<cplx> &t = t_[(size_t)lev];
    t.resize((size_t)kStencil * M_);
    for (int s = 0; s < kStencil; ++s) {
      int dx, dy, dz;
      stencil_offset(s, dx, dy, dz);
      const double d2 = dx * dx + dy * dy + dz * dz;
      for (int m = 0; m < M_; ++m) {
        // Closed form rather than a PRNG so every rank reproduces it bitwise
        // with no shared state, and so the value is inspectable by hand.
        const double a =
            0.37 * lev + 0.61 * dx + 1.19 * dy + 1.87 * dz + 0.0231 * m + 0.5;
        const double r =
            (0.5 + 0.5 * std::cos(0.017 * m + 0.9 * lev)) / (1.0 + d2);
        t[(size_t)s * M_ + m] = cplx(r * std::cos(a), r * std::sin(a));
      }
    }
  }
}

ImagePhase::ImagePhase(const Geometry &g, const Modes &md)
    : M_(md.M), trivial_(true), maxdev_(0.0)
{
  t_.resize((size_t)kStencil * M_);
  for (int s = 0; s < kStencil; ++s) {
    int sx, sy, sz;
    stencil_offset(s, sx, sy, sz);
    const double shift[3] = {sx * g.boxlen(0), sy * g.boxlen(1),
                             sz * g.boxlen(2)};
    for (int m = 0; m < M_; ++m) {
      const double *kk = md.kv(m);
      const double a =
          kk[0] * shift[0] + kk[1] * shift[1] + kk[2] * shift[2];
      const cplx v(std::cos(a), std::sin(a));
      t_[(size_t)s * M_ + m] = v;
      const double dev = std::abs(v - cplx(1.0, 0.0));
      if (dev > maxdev_) maxdev_ = dev;
    }
  }
  trivial_ = maxdev_ < 1e-9;
}

DownTranslate::DownTranslate(const Geometry &g, const Modes &md) : M_(md.M)
{
  t_.resize((size_t)g.nlevels());
  for (int plev = 0; plev < g.nlevels(); ++plev) {
    std::vector<cplx> &t = t_[(size_t)plev];
    t.resize(8 * (size_t)M_);
    if (plev >= g.maxlev()) continue;
    for (int oct = 0; oct < 8; ++oct) {
      const int bit[3] = {(oct >> 2) & 1, (oct >> 1) & 1, oct & 1};
      double delta[3];
      for (int d = 0; d < 3; ++d)
        delta[d] = (bit[d] - 0.5) * g.cell_width(plev, d) * 0.5;
      for (int m = 0; m < M_; ++m) {
        const double *kk = md.kv(m);
        // +i k.(c_C - c_A): the conjugate of the upward factor.
        const double a =
            kk[0] * delta[0] + kk[1] * delta[1] + kk[2] * delta[2];
        t[(size_t)oct * M_ + m] = cplx(std::cos(a), std::sin(a));
      }
    }
  }
}

double evaluate_local(const Modes &md, const cplx *J, const double x[3],
                      const double c[3])
{
  double acc = 0.0;
  const double d[3] = {x[0] - c[0], x[1] - c[1], x[2] - c[2]};
  for (int m = 0; m < md.M; ++m) {
    const double *kk = md.kv(m);
    const double a = kk[0] * d[0] + kk[1] * d[1] + kk[2] * d[2];
    // Real part of J(m) exp(+i a).
    acc += J[m].real() * std::cos(a) - J[m].imag() * std::sin(a);
  }
  return acc;
}

}  // namespace upward
