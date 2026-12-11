// D1, D3, D4, D5, D6 gates: the distributed downward pipeline.
// docs/superpowers/plans/downwardpass_demo.md sections 9, 10, 15.
//
// Three comparisons per case, as the plan asks:
//   tree   vs direct   -- does one downward pass plus a leaf-only evaluation
//                         equal shipping every level to the particle ranks
//   tree   vs serial   -- against a reference that shares no schedule
//   direct vs serial
//
// As in the upward demo the agreement is exact by construction, so these gate
// the plumbing -- representative-only O2I, stencil wrapping, record
// expansion, downward schedules, leaf redistribution -- not an approximation.
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../check.h"
#include "downward_driver.h"
#include "downward_serial.h"

using namespace upward;

namespace {

int g_me = 0, g_np = 1;
#define ROOT0 if (g_me == 0)

struct Err {
  double abs = 0.0, rel = 0.0;
  void add(double a, double b)
  {
    const double d = std::fabs(a - b);
    if (d > abs) abs = d;
    const double r = d / std::max(1.0, std::fabs(b));
    if (r > rel) rel = r;
  }
  void allreduce(MPI_Comm c)
  {
    double in[2] = {abs, rel}, out[2];
    MPI_Allreduce(in, out, 2, MPI_DOUBLE, MPI_MAX, c);
    abs = out[0];
    rel = out[1];
  }
};

struct Cover {
  long long dup_wrapped = 0;      // targets seeing one stored node twice
  long long same_rep_neighbours = 0;
  long long parent_no_child = 0;
  long long n1_axes = 0, n2_axes = 0;
  int max_lateral_peers = 0;
  int max_down_fanout = 0;
  int max_leaf_fanout = 0;
  int max_direct_fanout = 0;
};

void run_case(const char *name, DownConfig cfg, bool with_reference,
              Exchange mode, MPI_Comm comm, Cover &cov)
{
  int np;
  MPI_Comm_size(comm, &np);
  if (cfg.up.procs[0] > 0) {
    const int need = cfg.up.procs[0] * cfg.up.procs[1] * cfg.up.procs[2];
    if (need != np) {
      ROOT0 printf("  [%s] SKIP (needs %d ranks, have %d)\n", name, need, np);
      return;
    }
  }
  cfg.exchange = mode;

  DownwardDriver d(cfg, comm);
  const Geometry &g = d.geom();

  DownTimes tt;
  LateralStats lat;
  PathStats upst;
  d.run_front(tt, lat, upst);

  DownStats down, leaf, scat;
  std::vector<double> u_tree, u_direct;
  d.run_tree_back(tt, down, leaf, u_tree);
  DirectTimes dt;
  d.run_direct(dt, scat, u_direct);

  long long stray = d.strays(), stray_tot = 0;
  MPI_Allreduce(&stray, &stray_tot, 1, MPI_LONG_LONG, MPI_SUM, comm);
  CHECK_TRUE(stray_tot == 0);

  Err tree_vs_direct, tree_vs_ref, direct_vs_ref;
  double mag = 0.0;
  const Particles &p = d.particles();
  for (long long i = 0; i < p.n; ++i) {
    tree_vs_direct.add(u_tree[(size_t)i], u_direct[(size_t)i]);
    mag = std::max(mag, std::fabs(u_direct[(size_t)i]));
  }

  if (with_reference) {
    // Serial reference over every rank's particles, sharing only the operator
    // definitions with the distributed path.
    const Modes &md = d.modes();
    const O2ITable w(g, md);
    const ImagePhase ph(g, md);
    const DownTranslate dtr(g, md);
    SerialTree st;
    const std::vector<Particles> all =
        all_particles(g, np, cfg.up.particles_per_rank, cfg.up.seed);
    serial_build_Q(g, md, all, st);
    serial_o2i(g, md, w, ph, st);
    serial_downward(g, md, dtr, st);
    for (long long i = 0; i < p.n; ++i) {
      const double *uu = p.pos(i);
      const double ref = serial_eval_tree(g, md, st, uu);
      const double refd = serial_eval_direct(g, md, st, uu);
      tree_vs_ref.add(u_tree[(size_t)i], ref);
      direct_vs_ref.add(u_direct[(size_t)i], refd);
    }
  }
  tree_vs_direct.allreduce(comm);
  tree_vs_ref.allreduce(comm);
  direct_vs_ref.allreduce(comm);
  MPI_Allreduce(MPI_IN_PLACE, &mag, 1, MPI_DOUBLE, MPI_MAX, comm);

  // Per-level maximum, not the sum over levels. A peer count can never exceed
  // nranks-1, which is asserted below -- summing across levels produced 78
  // "peers" at 27 ranks before this was fixed.
  int lp = lat.max_peers_recv, df = down.max_fanout, lf = leaf.max_fanout,
      sf = scat.max_fanout;
  MPI_Allreduce(MPI_IN_PLACE, &lp, 1, MPI_INT, MPI_MAX, comm);
  MPI_Allreduce(MPI_IN_PLACE, &df, 1, MPI_INT, MPI_MAX, comm);
  MPI_Allreduce(MPI_IN_PLACE, &lf, 1, MPI_INT, MPI_MAX, comm);
  MPI_Allreduce(MPI_IN_PLACE, &sf, 1, MPI_INT, MPI_MAX, comm);
  cov.max_lateral_peers = std::max(cov.max_lateral_peers, lp);
  cov.max_down_fanout = std::max(cov.max_down_fanout, df);
  cov.max_leaf_fanout = std::max(cov.max_leaf_fanout, lf);
  cov.max_direct_fanout = std::max(cov.max_direct_fanout, sf);
  for (int dd = 0; dd < 3; ++dd) {
    if (g.ncell(0, dd) == 1) ++cov.n1_axes;
    if (g.ncell(0, dd) == 2) ++cov.n2_axes;
  }

  long long lat_blocks = lat.unique_blocks_recv, lat_msgs = lat.msgs_sent;
  long long dmsgs = down.msgs_sent, lmsgs = leaf.msgs_sent,
            smsgs = scat.msgs_sent;
  long long lw = lat.words_sent, dw = down.words_sent, lfw = leaf.words_sent,
            sw = scat.words_sent;
  long long in[8] = {lat_blocks, lat_msgs, dmsgs, lmsgs, smsgs, lw + dw + lfw, sw, d.plane_wave_evals()};
  long long out[8];
  MPI_Reduce(in, out, 8, MPI_LONG_LONG, MPI_SUM, 0, comm);

  ROOT0 {
    printf("  [%s] P=%dx%dx%d leaf=%dx%dx%d M=%d lev=0..%d N/rank=%lld  %s\n",
           name, g.procs(0), g.procs(1), g.procs(2), g.ncell(g.maxlev(), 0),
           g.ncell(g.maxlev(), 1), g.ncell(g.maxlev(), 2), cfg.up.M,
           g.maxlev(), cfg.up.particles_per_rank,
           mode == Exchange::P2P ? "p2p" : "neighbor");
    printf("        tree vs direct: abs=%.3g rel=%.3g   |u|max=%.3g\n",
           tree_vs_direct.abs, tree_vs_direct.rel, mag);
    if (with_reference)
      printf("        vs serial     : tree abs=%.3g rel=%.3g | direct abs=%.3g "
             "rel=%.3g\n",
             tree_vs_ref.abs, tree_vs_ref.rel, direct_vs_ref.abs,
             direct_vs_ref.rel);
    printf("        lateral peers max=%d, unique remote blocks=%lld, msgs=%lld\n",
           lp, out[0], out[1]);
    printf("        downward fan-out max=%d msgs=%lld | leaf fan-out max=%d "
           "msgs=%lld | direct fan-out max=%d msgs=%lld\n",
           df, out[2], lf, out[3], sf, out[4]);
    printf("        words: tree total=%lld  direct scatter=%lld   "
           "plane-wave evals=%lld (particles=%lld)\n",
           out[5], out[6], out[7], cfg.up.particles_per_rank * np);
  }

  // The plan's absolute threshold of 1e-11 presumes a field of order 1. The
  // potential scales with the total particle count, so |u| reaches 1.7e3 at
  // 192 ranks and a fixed absolute bound fails on a result whose relative
  // error is 1e-11. Scale it: at |u| = 1 this is exactly the plan's number.
  const double atol = 1e-11 * std::max(1.0, mag);
  CHECK_TRUE(tree_vs_direct.abs < atol);
  CHECK_TRUE(tree_vs_direct.rel < 1e-10);
  if (with_reference) {
    CHECK_TRUE(tree_vs_ref.abs < atol);
    CHECK_TRUE(tree_vs_ref.rel < 1e-10);
    CHECK_TRUE(direct_vs_ref.abs < atol);
    CHECK_TRUE(direct_vs_ref.rel < 1e-10);
  }
  CHECK_TRUE(mag > 1e-6);                    // not passing on a zero field
  // At most 8, not 7. A parent has eight children and the bound is 7 only when
  // the parent's owner happens to own one of them. It need not: the M0 sweep
  // showed the parent-orphan case is reachable, and at 192 ranks the
  // anisotropic grid produces a parent whose owner owns none of its children,
  // so all eight contributions cross the wire.
  CHECK_TRUE(df <= 8);
  // Any peer count is bounded by the number of other ranks. This is the guard
  // that catches a "max" metric that is secretly a sum over levels.
  CHECK_TRUE(lp <= np - 1);
  CHECK_TRUE(lf <= np - 1);
  CHECK_TRUE(sf <= np - 1);
  // The tree must evaluate each particle exactly once, never once per level.
  ROOT0 CHECK_TRUE(out[7] == cfg.up.particles_per_rank * np);
}

}  // namespace

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm comm = MPI_COMM_WORLD;
  MPI_Comm_rank(comm, &g_me);
  MPI_Comm_size(comm, &g_np);

  bool do_neighbor = true;
  for (int i = 1; i < argc; ++i)
    if (!std::strcmp(argv[i], "--no-neighbor")) do_neighbor = false;

  ROOT0 printf("=== D1/D3/D4/D5 downward pipeline (np=%d) ===\n", g_np);
  Cover cov;

  struct Case {
    const char *name;
    double L[3];
    int base[3];
    int maxlev;
    int procs[3];
    int M;
    long long n;
  };
  const Case cases[] = {
      {"auto grid, base 2^3",      {1, 1, 1},       {2, 2, 2}, 2, {0, 0, 0}, 16, 300},
      {"single root (n=1 axes)",   {1, 1, 1},       {1, 1, 1}, 3, {0, 0, 0}, 12, 250},
      {"n=2 coarse axes",          {1, 1, 1},       {2, 1, 1}, 2, {0, 0, 0}, 12, 250},
      {"anisotropic, deep",        {1.7, 0.8, 2.4}, {1, 2, 3}, 3, {0, 0, 0}, 10, 200},
      {"single mode",              {1, 1, 1},       {2, 2, 2}, 2, {0, 0, 0},  1, 200},
      {"wide modes",               {1, 1, 1},       {2, 2, 2}, 1, {0, 0, 0}, 96, 120},
      {"sparse, many empty nodes", {1, 1, 1},       {3, 3, 3}, 2, {0, 0, 0},  8,   4},
      {"non-aligned 5x4x3",        {1, 1, 1},       {3, 3, 3}, 1, {5, 4, 3},  8, 150},
      {"aligned 4x4x4",            {1, 1, 1},       {3, 3, 3}, 2, {4, 4, 4},  8, 150},
      {"3x3x3 8-way split leaves", {1, 1, 1},       {2, 2, 2}, 2, {3, 3, 3},  8, 120},
      {"7x1x1 parent-orphan",      {1, 1, 1},       {3, 3, 3}, 1, {7, 1, 1},  8, 150},
  };

  for (const Case &c : cases) {
    DownConfig cfg;
    for (int d = 0; d < 3; ++d) {
      cfg.up.L[d] = c.L[d];
      cfg.up.base[d] = c.base[d];
      cfg.up.procs[d] = c.procs[d];
    }
    cfg.up.maxlev = c.maxlev;
    cfg.up.M = c.M;
    cfg.up.kmax = 4;
    cfg.up.particles_per_rank = c.n;
    run_case(c.name, cfg, true, Exchange::P2P, comm, cov);
  }

  // D6: the neighbourhood collective must agree with p2p exactly.
  if (do_neighbor) {
    ROOT0 printf("\n  --- D6: MPI_Ineighbor_alltoallv backend ---\n");
    for (const Case &c : cases) {
      if (c.procs[0] > 0) continue;         // keep it to the auto grids
      DownConfig cfg;
      for (int d = 0; d < 3; ++d) {
        cfg.up.L[d] = c.L[d];
        cfg.up.base[d] = c.base[d];
        cfg.up.procs[d] = c.procs[d];
      }
      cfg.up.maxlev = c.maxlev;
      cfg.up.M = c.M;
      cfg.up.kmax = 4;
      cfg.up.particles_per_rank = c.n;
      run_case(c.name, cfg, true, Exchange::Neighbor, comm, cov);
    }
  }

  ROOT0 {
    printf("\n  --- structural coverage at np=%d ---\n", g_np);
    printf("    max lateral representative peers : %d\n", cov.max_lateral_peers);
    printf("    max downward parent fan-out      : %d (bound 8)\n",
           cov.max_down_fanout);
    printf("    max leaf redistribution fan-out  : %d\n", cov.max_leaf_fanout);
    printf("    max direct node->particle fan-out: %d\n", cov.max_direct_fanout);
    printf("    n=1 coarse axes exercised: %lld, n=2: %lld\n", cov.n1_axes,
           cov.n2_axes);
  }

  int fails = g_failures;
  MPI_Allreduce(MPI_IN_PLACE, &fails, 1, MPI_INT, MPI_SUM, comm);
  ROOT0 {
    if (fails) printf("%d FAILURES\n", fails);
    else printf("ALL PASS\n");
  }
  MPI_Finalize();
  return fails ? 1 : 0;
}
