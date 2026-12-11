#include "downward_serial.h"

#include <cmath>

namespace upward {

Box3 whole_level(const Geometry &g, int lev)
{
  Box3 b;
  for (int d = 0; d < 3; ++d) b.a[d] = Range{0, g.ncell(lev, d)};
  return b;
}

std::vector<Particles> all_particles(const Geometry &g, int nranks,
                                     long long per_rank, unsigned seed)
{
  std::vector<Particles> p;
  p.reserve((size_t)nranks);
  for (int r = 0; r < nranks; ++r)
    p.push_back(make_particles(g, r, per_rank, seed));
  return p;
}

void serial_build_Q(const Geometry &g, const Modes &md,
                    const std::vector<Particles> &parts, SerialTree &st)
{
  const int M = md.M;
  st.Q.assign((size_t)g.nlevels(), NodeField());
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    st.Q[(size_t)lev].init(whole_level(g, lev), M);
    for (const Particles &p : parts) {
      for (long long i = 0; i < p.n; ++i) {
        const double *uu = p.pos(i);
        const int ci = g.cell_of(lev, 0, uu[0]);
        const int cj = g.cell_of(lev, 1, uu[1]);
        const int ck = g.cell_of(lev, 2, uu[2]);
        const double dx[3] = {uu[0] * g.boxlen(0) - g.cell_center(lev, 0, ci),
                              uu[1] * g.boxlen(1) - g.cell_center(lev, 1, cj),
                              uu[2] * g.boxlen(2) - g.cell_center(lev, 2, ck)};
        cplx *acc = st.Q[(size_t)lev].at(ci, cj, ck);
        const double q = p.q[(size_t)i];
        for (int m = 0; m < M; ++m) {
          const double *kk = md.kv(m);
          const double a =
              -(kk[0] * dx[0] + kk[1] * dx[1] + kk[2] * dx[2]);
          acc[m] += cplx(q * std::cos(a), q * std::sin(a));
        }
      }
    }
  }
}

void serial_o2i(const Geometry &g, const Modes &md, const O2ITable &w,
                const ImagePhase &ph, SerialTree &st)
{
  const int M = md.M;
  st.I.assign((size_t)g.nlevels(), NodeField());
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    st.I[(size_t)lev].init(whole_level(g, lev), M);
    const int n0 = g.ncell(lev, 0), n1 = g.ncell(lev, 1), n2 = g.ncell(lev, 2);
    for (int i = 0; i < n0; ++i)
      for (int j = 0; j < n1; ++j)
        for (int k = 0; k < n2; ++k) {
          cplx *acc = st.I[(size_t)lev].at(i, j, k);
          for (int s = 0; s < kStencil; ++s) {
            int dx, dy, dz;
            stencil_offset(s, dx, dy, dz);
            int sx, sy, sz;
            const int bi = wrap_index(i + dx, n0, sx);
            const int bj = wrap_index(j + dy, n1, sy);
            const int bk = wrap_index(k + dz, n2, sz);
            const cplx *Q = st.Q[(size_t)lev].at(bi, bj, bk);
            const cplx *W = w.w(lev, s);
            const cplx *P = ph.p(stencil_index(sx, sy, sz));
            for (int m = 0; m < M; ++m) acc[m] += W[m] * P[m] * Q[m];
          }
        }
  }
}

void serial_downward(const Geometry &g, const Modes &md,
                     const DownTranslate &dt, SerialTree &st)
{
  const int M = md.M;
  st.J.assign((size_t)g.nlevels(), NodeField());
  for (int lev = 0; lev < g.nlevels(); ++lev)
    st.J[(size_t)lev].init(whole_level(g, lev), M);

  // Level 0 roots take their lateral term only.
  for (long long s = 0; s < st.J[0].nnodes(); ++s) {
    cplx *j = st.J[0].at_slot(s);
    const cplx *ii = st.I[0].at_slot(s);
    for (int m = 0; m < M; ++m) j[m] = ii[m];
  }

  for (int plev = 0; plev < g.maxlev(); ++plev) {
    const int n0 = g.ncell(plev, 0), n1 = g.ncell(plev, 1),
              n2 = g.ncell(plev, 2);
    for (int i = 0; i < n0; ++i)
      for (int j = 0; j < n1; ++j)
        for (int k = 0; k < n2; ++k) {
          const cplx *Jp = st.J[(size_t)plev].at(i, j, k);
          for (int b = 0; b < 8; ++b) {
            const int bx = (b >> 2) & 1, by = (b >> 1) & 1, bz = b & 1;
            const int ci = 2 * i + bx, cj = 2 * j + by, ck = 2 * k + bz;
            cplx *Jc = st.J[(size_t)plev + 1].at(ci, cj, ck);
            const cplx *Ic = st.I[(size_t)plev + 1].at(ci, cj, ck);
            const cplx *D = dt.d(plev, b);
            for (int m = 0; m < M; ++m) Jc[m] = Ic[m] + D[m] * Jp[m];
          }
        }
  }
}

double serial_eval_tree(const Geometry &g, const Modes &md,
                        const SerialTree &st, const double u[3])
{
  const int L = g.maxlev();
  const int ci = g.cell_of(L, 0, u[0]);
  const int cj = g.cell_of(L, 1, u[1]);
  const int ck = g.cell_of(L, 2, u[2]);
  const double x[3] = {u[0] * g.boxlen(0), u[1] * g.boxlen(1),
                       u[2] * g.boxlen(2)};
  const double c[3] = {g.cell_center(L, 0, ci), g.cell_center(L, 1, cj),
                       g.cell_center(L, 2, ck)};
  return evaluate_local(md, st.J[(size_t)L].at(ci, cj, ck), x, c);
}

double serial_eval_direct(const Geometry &g, const Modes &md,
                          const SerialTree &st, const double u[3])
{
  const double x[3] = {u[0] * g.boxlen(0), u[1] * g.boxlen(1),
                       u[2] * g.boxlen(2)};
  double acc = 0.0;
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    const int ci = g.cell_of(lev, 0, u[0]);
    const int cj = g.cell_of(lev, 1, u[1]);
    const int ck = g.cell_of(lev, 2, u[2]);
    const double c[3] = {g.cell_center(lev, 0, ci), g.cell_center(lev, 1, cj),
                         g.cell_center(lev, 2, ck)};
    acc += evaluate_local(md, st.I[(size_t)lev].at(ci, cj, ck), x, c);
  }
  return acc;
}

}  // namespace upward
