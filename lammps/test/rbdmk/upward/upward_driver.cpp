#include "upward_driver.h"

#include <cmath>
#include <cstdio>

namespace upward {

namespace {

Geometry make_geom(const Config &cfg, int nranks)
{
  int P[3] = {cfg.procs[0], cfg.procs[1], cfg.procs[2]};
  if (P[0] <= 0 || P[1] <= 0 || P[2] <= 0) Driver::factor_procs(nranks, P);
  return Geometry(cfg.L, cfg.base, cfg.maxlev, P);
}

}  // namespace

void Driver::factor_procs(int n, int out[3])
{
  // Most balanced px*py*pz == n.
  int best[3] = {n, 1, 1};
  double bestspread = 1e300;
  for (int a = 1; a <= n; ++a) {
    if (n % a) continue;
    const int rem = n / a;
    for (int b = 1; b <= rem; ++b) {
      if (rem % b) continue;
      const int c = rem / b;
      const double spread = (double)std::max(a, std::max(b, c)) /
                            (double)std::min(a, std::min(b, c));
      if (spread < bestspread) {
        bestspread = spread;
        best[0] = a;
        best[1] = b;
        best[2] = c;
      }
    }
  }
  out[0] = best[0];
  out[1] = best[1];
  out[2] = best[2];
}

Driver::Driver(const Config &cfg, MPI_Comm comm)
    : cfg_(cfg),
      comm_(comm),
      g_([&] {
        int nr = 1;
        MPI_Comm_size(comm, &nr);
        return make_geom(cfg, nr);
      }()),
      md_(make_modes(g_, cfg.M, cfg.kmax, cfg.seed ^ 0x5bf03635u)),
      ph_(g_, md_)
{
  MPI_Comm_rank(comm_, &me_);
  MPI_Comm_size(comm_, &nranks_);
  if (g_.nranks() != nranks_) {
    if (me_ == 0)
      std::fprintf(stderr,
                   "upward: processor grid %dx%dx%d has %d ranks but the "
                   "communicator has %d\n",
                   g_.procs(0), g_.procs(1), g_.procs(2), g_.nranks(), nranks_);
    MPI_Abort(comm_, 1);
  }

  p_ = make_particles(g_, me_, cfg.particles_per_rank, cfg.seed);

  const int nlev = g_.nlevels();
  qtree_.resize(nlev);
  qflat_.resize(nlev);
  flatpart_.resize(nlev);
  flat_reduce_.resize(nlev);
  for (int lev = 0; lev < nlev; ++lev) {
    qtree_[lev].init(g_.owned_box(lev, me_), md_.M);
    qflat_[lev].init(g_.owned_box(lev, me_), md_.M);
    flatpart_[lev].init(g_.touch_box(lev, me_), md_.M);
    flat_reduce_[lev].build(g_, lev, me_, md_.M);
  }
  leafpart_.init(g_.touch_box(g_.maxlev(), me_), md_.M);
  leaf_reduce_.build(g_, g_.maxlev(), me_, md_.M);

  upward_.resize(nlev);
  for (int plev = 0; plev < g_.maxlev(); ++plev)
    upward_[plev].build(g_, plev, me_, md_.M);
}

double Driver::estimate_bytes(const Config &cfg, int me, int nranks)
{
  int P[3] = {cfg.procs[0], cfg.procs[1], cfg.procs[2]};
  if (P[0] <= 0 || P[1] <= 0 || P[2] <= 0) Driver::factor_procs(nranks, P);
  Geometry g(cfg.L, cfg.base, cfg.maxlev, P);
  const double w = 16.0 * cfg.M;      // one node's coefficients

  double nodes = 0.0;
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    nodes += (double)g.owned_box(lev, me).count() * 2.0;   // qtree + qflat
    nodes += (double)g.touch_box(lev, me).count();         // flat partials
    if (lev == g.maxlev()) nodes += (double)g.touch_box(lev, me).count();
    if (lev < g.maxlev())
      nodes += (double)parent_box(g.owned_box(lev + 1, me)).count();
  }
  // Phase tables: 3 axes x cells x modes per level, plus 8 translations.
  double phase = 0.0;
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    for (int d = 0; d < 3; ++d) phase += (double)g.ncell(lev, d) * w;
    phase += 8.0 * w;
  }
  // Comm buffers are bounded by the partial and owned storage already counted;
  // allow a generous 50% on top rather than replicating the plan build here.
  return (nodes * w + phase) * 1.5 + 16.0 * cfg.M * 64.0;
}

void Driver::run_tree(PathStats &st)
{
  st.t.zero();
  st.comm = CommStats();
  st.per_level.assign(g_.nlevels(), CommStats());

  const double tstart = MPI_Wtime();

  double t0 = MPI_Wtime();
  leafpart_.zero();
  {
    std::vector<NodeField *> targets(g_.nlevels(), nullptr);
    targets[g_.maxlev()] = &leafpart_;
    PartialBuilder pb(g_, md_, ph_);
    strays_ = pb.scatter(p_, targets);
  }
  st.t.particles = MPI_Wtime() - t0;

  // Stage A: split-leaf reduction to the unique leaf owner. This is the only
  // reduction in the tree path that depends on the particle decomposition.
  leaf_reduce_.run(leafpart_, qtree_[g_.maxlev()], comm_,
                   1000 + g_.maxlev(), st.per_level[g_.maxlev()]);

  // Stage B: octree upward, one level at a time from the leaves down to 0.
  for (int plev = g_.maxlev() - 1; plev >= 0; --plev)
    upward_[plev].run(g_, ph_, qtree_[plev + 1], qtree_[plev], comm_,
                      2000 + plev, st.per_level[plev]);

  for (const CommStats &c : st.per_level) st.comm.add(c);
  st.t.local = st.comm.t_local;
  st.t.pack = st.comm.t_pack;
  st.t.wait = st.comm.t_wait;
  st.t.unpack = st.comm.t_unpack;
  st.t.total = MPI_Wtime() - tstart;
}

void Driver::run_flat(PathStats &st)
{
  st.t.zero();
  st.comm = CommStats();
  st.per_level.assign(g_.nlevels(), CommStats());

  const double tstart = MPI_Wtime();

  double t0 = MPI_Wtime();
  {
    std::vector<NodeField *> targets(g_.nlevels());
    for (int lev = 0; lev < g_.nlevels(); ++lev) {
      flatpart_[lev].zero();
      targets[lev] = &flatpart_[lev];
    }
    // One pass over the particles for all levels: the per-particle
    // transcendentals are paid once, so the baseline is not handicapped on
    // compute. What the demo is measuring is its communication.
    PartialBuilder pb(g_, md_, ph_);
    strays_ = pb.scatter(p_, targets);
  }
  st.t.particles = MPI_Wtime() - t0;

  for (int lev = 0; lev < g_.nlevels(); ++lev)
    flat_reduce_[lev].run(flatpart_[lev], qflat_[lev], comm_, 3000 + lev,
                          st.per_level[lev]);

  for (const CommStats &c : st.per_level) st.comm.add(c);
  st.t.local = st.comm.t_local;
  st.t.pack = st.comm.t_pack;
  st.t.wait = st.comm.t_wait;
  st.t.unpack = st.comm.t_unpack;
  st.t.total = MPI_Wtime() - tstart;
}

double total_charge(const Driver &d, const NodeField &f, MPI_Comm comm)
{
  (void)d;
  double local = 0.0;
  for (long long n = 0; n < f.nnodes(); ++n) local += f.at_slot(n)[0].real();
  double all = 0.0;
  MPI_Allreduce(&local, &all, 1, MPI_DOUBLE, MPI_SUM, comm);
  return all;
}

}  // namespace upward
