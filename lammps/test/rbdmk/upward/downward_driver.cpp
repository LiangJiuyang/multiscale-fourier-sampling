#include "downward_driver.h"

#include <cstdio>

namespace upward {

DownwardDriver::DownwardDriver(const DownConfig &cfg, MPI_Comm comm)
    : cfg_(cfg),
      comm_(comm),
      up_(cfg.up, comm),
      ph_(up_.geom(), up_.modes()),
      w_(up_.geom(), up_.modes()),
      img_(up_.geom(), up_.modes()),
      dt_(up_.geom(), up_.modes())
{
  const Geometry &g = up_.geom();
  const int me = up_.rank();
  const int M = up_.modes().M;
  const int nlev = g.nlevels();

  I_.resize(nlev);
  J_.resize(nlev);
  Itouch_.resize(nlev);
  lat_.resize(nlev);
  scatter_.resize(nlev);
  down_.resize(nlev);

  for (int lev = 0; lev < nlev; ++lev) {
    I_[(size_t)lev].init(g.owned_box(lev, me), M);
    J_[(size_t)lev].init(g.owned_box(lev, me), M);
    Itouch_[(size_t)lev].init(g.touch_box(lev, me), M);
    lat_[(size_t)lev].build(g, lev, me, M, comm);
    scatter_[(size_t)lev].build(g, lev, me, M);
  }
  for (int plev = 0; plev < g.maxlev(); ++plev)
    down_[(size_t)plev].build(g, plev, me, M);

  leafJ_.init(g.touch_box(g.maxlev(), me), M);
  leafScatter_.build(g, g.maxlev(), me, M);
}

double DownwardDriver::estimate_bytes(const DownConfig &cfg, int me,
                                      int nranks)
{
  // The downward path adds I and J over owned nodes, one touch-box field at
  // the leaf, and the direct path's touch-box field at every level, on top of
  // everything the upward demo already holds.
  int P[3] = {cfg.up.procs[0], cfg.up.procs[1], cfg.up.procs[2]};
  if (P[0] <= 0) Driver::factor_procs(nranks, P);
  Geometry g(cfg.up.L, cfg.up.base, cfg.up.maxlev, P);
  const double wbytes = 16.0 * cfg.up.M;
  double nodes = 0.0;
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    nodes += 2.0 * (double)g.owned_box(lev, me).count();   // I and J
    nodes += (double)g.touch_box(lev, me).count();         // direct scatter
    // Lateral halo: at most the owned box dilated by one cell per axis.
    const Box3 ob = g.owned_box(lev, me);
    double dil = 1.0;
    for (int d = 0; d < 3; ++d) dil *= (double)ob.a[d].extent() + 2.0;
    nodes += dil;
  }
  nodes += (double)g.touch_box(g.maxlev(), me).count();    // leaf J
  // 27 stencil weights + 27 image phases + 8 translations per level.
  double tables = 0.0;
  for (int lev = 0; lev < g.nlevels(); ++lev) tables += (27.0 + 8.0) * wbytes;
  tables += 27.0 * wbytes;
  return Driver::estimate_bytes(cfg.up, me, nranks) + nodes * wbytes * 1.3 +
         tables;
}

void DownwardDriver::run_front(DownTimes &t, LateralStats &lat,
                               PathStats &upst)
{
  const Geometry &g = up_.geom();
  const double t0 = MPI_Wtime();
  up_.run_tree(upst);
  strays_ = up_.strays();
  t.upward = MPI_Wtime() - t0;

  lat = LateralStats();
  for (int lev = 0; lev < g.nlevels(); ++lev)
    lat_[(size_t)lev].run(w_, img_, up_.tree(lev), I_[(size_t)lev], comm_,
                          5000 + lev, cfg_.exchange, lat);
  t.lateral_pack = lat.t_pack;
  t.lateral_wait = lat.t_wait;
  t.o2i_local = lat.t_local;
  t.o2i_remote = lat.t_remote;
}

void DownwardDriver::run_tree_back(DownTimes &t, DownStats &down,
                                   DownStats &leaf, std::vector<double> &u)
{
  const Geometry &g = up_.geom();
  const int M = up_.modes().M;
  const double tstart = MPI_Wtime();
  down = DownStats();
  leaf = DownStats();

  // Roots take their lateral term only.
  double t0 = MPI_Wtime();
  for (long long s = 0; s < J_[0].nnodes(); ++s) {
    cplx *j = J_[0].at_slot(s);
    const cplx *ii = I_[0].at_slot(s);
    for (int m = 0; m < M; ++m) j[m] = ii[m];
  }
  down.t_local += MPI_Wtime() - t0;

  // Strictly level by level: J_l(parent) must be complete before its
  // contribution to J_{l+1}(child) goes out.
  for (int plev = 0; plev < g.maxlev(); ++plev)
    down_[(size_t)plev].run(g, dt_, J_[(size_t)plev], I_[(size_t)plev + 1],
                            J_[(size_t)plev + 1], comm_, 6000 + plev, down);
  t.down_local = down.t_local;
  t.down_pack = down.t_pack;
  t.down_wait = down.t_wait;

  t0 = MPI_Wtime();
  leafScatter_.run(J_[(size_t)g.maxlev()], leafJ_, comm_, 7000, leaf);
  t.leaf_scatter = MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  {
    std::vector<const NodeField *> f((size_t)g.nlevels(), nullptr);
    f[(size_t)g.maxlev()] = &leafJ_;      // exactly one evaluation per particle
    Evaluator ev(g, up_.modes(), ph_);
    strays_ += ev.evaluate(up_.particles(), f, u);
    evals_ = ev.plane_wave_evals();
  }
  t.evaluate = MPI_Wtime() - t0;
  t.total = MPI_Wtime() - tstart;
}

void DownwardDriver::run_direct(DirectTimes &t, DownStats &scatter,
                                std::vector<double> &u)
{
  const Geometry &g = up_.geom();
  const double tstart = MPI_Wtime();
  scatter = DownStats();

  double t0 = MPI_Wtime();
  for (int lev = 0; lev < g.nlevels(); ++lev)
    scatter_[(size_t)lev].run(I_[(size_t)lev], Itouch_[(size_t)lev], comm_,
                              8000 + lev, scatter);
  t.scatter = MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  {
    std::vector<const NodeField *> f((size_t)g.nlevels());
    for (int lev = 0; lev < g.nlevels(); ++lev) f[(size_t)lev] = &Itouch_[(size_t)lev];
    Evaluator ev(g, up_.modes(), ph_);
    strays_ += ev.evaluate(up_.particles(), f, u);
  }
  t.evaluate = MPI_Wtime() - t0;
  t.total = MPI_Wtime() - tstart;
}


double DownwardDriver::probe_exchange(int lev, Exchange mode)
{
  return lat_[(size_t)lev].probe_exchange_only(up_.tree(lev), comm_,
                                               9000 + lev, mode);
}

double DownwardDriver::probe_local(int lev)
{
  return lat_[(size_t)lev].probe_local_only(w_, img_, up_.tree(lev),
                                            I_[(size_t)lev]);
}


double DownwardDriver::probe_full(int lev, Exchange mode)
{
  return lat_[(size_t)lev].probe_full(w_, img_, up_.tree(lev),
                                      I_[(size_t)lev], comm_, 9500 + lev, mode);
}

}  // namespace upward
