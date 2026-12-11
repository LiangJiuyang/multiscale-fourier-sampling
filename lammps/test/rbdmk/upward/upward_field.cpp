#include "upward_field.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>

namespace upward {

namespace {
constexpr double kTwoPi = 6.283185307179586476925286766559;
}

Modes make_modes(const Geometry &g, int M, int kmax, unsigned seed)
{
  Modes md;
  md.M = M;
  md.k.resize(3 * (size_t)M);

  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<int> dist(-kmax, kmax);
  std::set<std::array<int, 3>> seen;

  for (int m = 0; m < M; ++m) {
    std::array<int, 3> n{0, 0, 0};
    if (m == 0) {
      // Mode 0 is k = 0 by construction: Q_B(0) is the charge in B.
      seen.insert(n);
    } else {
      // Distinct and nonzero. The rejection loop terminates as long as the
      // caller asks for fewer modes than the (2*kmax+1)^3 - 1 available.
      int guard = 0;
      do {
        n = {dist(rng), dist(rng), dist(rng)};
        if (++guard > 1000000) break;
      } while ((n[0] == 0 && n[1] == 0 && n[2] == 0) || seen.count(n));
      seen.insert(n);
    }
    for (int d = 0; d < 3; ++d)
      md.k[3 * (size_t)m + d] = kTwoPi * n[d] / g.boxlen(d);
  }
  return md;
}

Particles make_particles(const Geometry &g, int r, long long n, unsigned seed)
{
  Particles p;
  p.n = n;
  p.u.resize(3 * (size_t)n);
  p.q.resize((size_t)n);

  double lo[3], hi[3];
  g.subdomain_u(r, lo, hi);

  // Seed mixes rank in, so every rank's stream is independent but reproducible
  // from (seed, r) alone.
  std::mt19937_64 rng(((unsigned long long)seed << 32) ^ (0x9e3779b97f4a7c15ULL * (unsigned long long)(r + 1)));
  std::uniform_real_distribution<double> uni(0.0, 1.0);

  double qsum = 0.0;
  for (long long i = 0; i < n; ++i) {
    for (int d = 0; d < 3; ++d) {
      double x = lo[d] + uni(rng) * (hi[d] - lo[d]);
      // uni() < 1 so x < hi already; the guard only covers the rounding of the
      // multiply-add landing exactly on the face.
      if (x >= hi[d]) x = std::nextafter(hi[d], lo[d]);
      if (x < lo[d]) x = lo[d];
      p.u[3 * (size_t)i + d] = x;
    }
    const double q = 2.0 * uni(rng) - 1.0;
    p.q[(size_t)i] = q;
    qsum += q;
  }
  if (n > 0) {
    const double shift = qsum / (double)n;
    for (long long i = 0; i < n; ++i) p.q[(size_t)i] -= shift;
  }
  return p;
}

PhaseTables::PhaseTables(const Geometry &g, const Modes &md) : M_(md.M)
{
  const int nlev = g.nlevels();
  center_.resize(3 * (size_t)nlev);
  trans_.resize((size_t)nlev);

  for (int lev = 0; lev < nlev; ++lev) {
    for (int d = 0; d < 3; ++d) {
      const int n = g.ncell(lev, d);
      std::vector<cplx> &e = center_[lev * 3 + d];
      e.resize((size_t)n * M_);
      for (int i = 0; i < n; ++i) {
        const double cc = g.cell_center(lev, d, i);
        for (int m = 0; m < M_; ++m) {
          const double a = md.kv(m)[d] * cc;      // +i k.c
          e[(size_t)i * M_ + m] = cplx(std::cos(a), std::sin(a));
        }
      }
    }

    // Child-to-parent translation at parent level `lev`. The child centre
    // offset is exactly (bit - 1/2) * W/2 per axis, W the parent width, so
    // eight vectors cover every child of every node at this level.
    std::vector<cplx> &t = trans_[lev];
    t.resize(8 * (size_t)M_);
    if (lev < g.maxlev()) {
      for (int oct = 0; oct < 8; ++oct) {
        const int bit[3] = {(oct >> 2) & 1, (oct >> 1) & 1, oct & 1};
        double delta[3];
        for (int d = 0; d < 3; ++d)
          delta[d] = (bit[d] - 0.5) * g.cell_width(lev, d) * 0.5;
        for (int m = 0; m < M_; ++m) {
          const double *kk = md.kv(m);
          const double a =
              -(kk[0] * delta[0] + kk[1] * delta[1] + kk[2] * delta[2]);
          t[(size_t)oct * M_ + m] = cplx(std::cos(a), std::sin(a));
        }
      }
    }
  }
}

long long PartialBuilder::scatter(const Particles &p,
                                  const std::vector<NodeField *> &targets)
{
  const int M = md_.M;
  const int nlev = g_.nlevels();
  const long long chunk = 64;
  buf_.resize((size_t)chunk * M);

  long long stray = 0;

  for (long long i0 = 0; i0 < p.n; i0 += chunk) {
    const long long i1 = std::min(i0 + chunk, p.n);
    const long long nc = i1 - i0;

    // Source phases q_i * exp(-i k_m . x_i), paid once for all levels.
    for (long long ii = 0; ii < nc; ++ii) {
      const double *uu = p.pos(i0 + ii);
      const double x0 = uu[0] * g_.boxlen(0);
      const double x1 = uu[1] * g_.boxlen(1);
      const double x2 = uu[2] * g_.boxlen(2);
      const double q = p.q[(size_t)(i0 + ii)];
      cplx *b = &buf_[(size_t)ii * M];
      for (int m = 0; m < M; ++m) {
        const double *kk = md_.kv(m);
        const double a = -(kk[0] * x0 + kk[1] * x1 + kk[2] * x2);
        b[m] = cplx(q * std::cos(a), q * std::sin(a));
      }
    }

    for (int lev = 0; lev < nlev; ++lev) {
      NodeField *f = (lev < (int)targets.size()) ? targets[lev] : nullptr;
      if (!f) continue;
      const cplx *ex = ph_.center(lev, 0);
      const cplx *ey = ph_.center(lev, 1);
      const cplx *ez = ph_.center(lev, 2);

      for (long long ii = 0; ii < nc; ++ii) {
        const double *uu = p.pos(i0 + ii);
        const int ci = g_.cell_of(lev, 0, uu[0]);
        const int cj = g_.cell_of(lev, 1, uu[1]);
        const int ck = g_.cell_of(lev, 2, uu[2]);
        if (!f->box.contains(ci, cj, ck)) {
          // A particle outside the target box would vanish from the sum with
          // no other symptom, so it is counted and surfaced by the caller.
          ++stray;
          continue;
        }
        cplx *acc = f->at(ci, cj, ck);
        const cplx *bx = ex + (size_t)ci * M;
        const cplx *by = ey + (size_t)cj * M;
        const cplx *bz = ez + (size_t)ck * M;
        const cplx *b = &buf_[(size_t)ii * M];
        for (int m = 0; m < M; ++m) acc[m] += b[m] * bx[m] * by[m] * bz[m];
      }
    }
  }
  return stray;
}

}  // namespace upward
