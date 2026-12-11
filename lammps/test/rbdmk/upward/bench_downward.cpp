// D7: structural metrics and timings for the full pipeline.
// docs/superpowers/plans/downwardpass_demo.md sections 11, 12, 13.
//
// The structural comparison the plan expects:
//
//   DIRECT: every level's node representative fans out to every particle rank
//           that touches it -- a fan-out that grows with rank count.
//   TREE:   a bounded representative stencil exchange, at most 8 child
//           representatives per parent, and leaf-level redistribution only.
//
// Structural counters and timings are reported separately, on purpose: the
// upward demo showed that communication can be a few percent of runtime, in
// which case a fan-out result says nothing about wall time. Use --particles
// small (the compute-light mode of section 13E) to make the timings mean
// something about communication.
//
// Usage:
//   mpirun -n P bench_downward [options]
//     --base a,b,c      --levels L      --modes M[,M...]
//     --procs px,py,pz  --particles N   --repeats N   --mintime S
//     --exchange p2p|neighbor           --algorithm direct|tree|both
//     --maxmem MB       --csv PATH      --verify
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "downward_driver.h"
#include "downward_serial.h"

using namespace upward;

namespace {

int g_me = 0, g_np = 1;
#define ROOT0 if (g_me == 0)

struct Opts {
  DownConfig cfg;
  std::vector<int> modes{32, 128};
  int repeats = 0;
  double mintime = 1.0;
  double maxmem_mb = 8192.0;
  bool tree = true, direct = true, verify = false;
  std::string csv;
};

bool triple(const char *s, int o[3])
{
  return s && std::sscanf(s, "%d,%d,%d", &o[0], &o[1], &o[2]) == 3;
}

Opts parse(int argc, char **argv)
{
  Opts o;
  o.cfg.up.maxlev = 3;
  o.cfg.up.particles_per_rank = 5000;
  o.cfg.up.kmax = 12;
  o.cfg.up.base[0] = o.cfg.up.base[1] = o.cfg.up.base[2] = 2;
  for (int i = 1; i < argc; ++i) {
    const char *a = argv[i];
    auto nxt = [&]() -> const char * { return (i + 1 < argc) ? argv[++i] : nullptr; };
    if (!std::strcmp(a, "--base")) triple(nxt(), o.cfg.up.base);
    else if (!std::strcmp(a, "--procs")) triple(nxt(), o.cfg.up.procs);
    else if (!std::strcmp(a, "--levels")) o.cfg.up.maxlev = std::atoi(nxt());
    else if (!std::strcmp(a, "--particles")) o.cfg.up.particles_per_rank = std::atoll(nxt());
    else if (!std::strcmp(a, "--repeats")) o.repeats = std::atoi(nxt());
    else if (!std::strcmp(a, "--mintime")) o.mintime = std::atof(nxt());
    else if (!std::strcmp(a, "--maxmem")) o.maxmem_mb = std::atof(nxt());
    else if (!std::strcmp(a, "--csv")) o.csv = nxt();
    else if (!std::strcmp(a, "--verify")) o.verify = true;
    else if (!std::strcmp(a, "--exchange")) {
      const char *v = nxt();
      o.cfg.exchange = (v && !std::strcmp(v, "neighbor")) ? Exchange::Neighbor
                                                          : Exchange::P2P;
    } else if (!std::strcmp(a, "--algorithm")) {
      const char *v = nxt();
      o.tree = !v || std::strcmp(v, "direct") != 0;
      o.direct = !v || std::strcmp(v, "tree") != 0;
    } else if (!std::strcmp(a, "--modes") || !std::strcmp(a, "--nmodes")) {
      o.modes.clear();
      char buf[512];
      std::snprintf(buf, sizeof buf, "%s", nxt());
      for (char *t = std::strtok(buf, ","); t; t = std::strtok(nullptr, ","))
        o.modes.push_back(std::atoi(t));
    } else {
      ROOT0 std::fprintf(stderr, "unknown option %s\n", a);
      MPI_Abort(MPI_COMM_WORLD, 2);
    }
  }
  return o;
}

FILE *g_csv = nullptr;

void csv_header()
{
  if (!g_csv) return;
  std::fprintf(g_csv,
               "ranks,px,py,pz,leafx,leafy,leafz,modes,maxlev,particles,"
               "exchange,lat_peers_max,lat_blocks,lat_msgs,lat_words,"
               "down_fanout_max,down_msgs,down_words,leaf_fanout_max,"
               "leaf_msgs,leaf_words,direct_fanout_max,direct_msgs,"
               "direct_words,pw_evals,t_upward,t_lat_pack,t_lat_wait,"
               "t_o2i_local,t_o2i_remote,t_down,t_leaf,t_eval,t_tree_total,"
               "t_direct_total,t_exch_only,t_local_only\n");
}

struct Row {
  long long lat_blocks = 0, lat_msgs = 0, lat_words = 0;
  long long down_msgs = 0, down_words = 0;
  long long leaf_msgs = 0, leaf_words = 0;
  long long direct_msgs = 0, direct_words = 0;
  long long pw = 0;
  int lat_peers = 0, down_fanout = 0, leaf_fanout = 0, direct_fanout = 0;
};

void run_config(DownConfig cfg, const Opts &o, MPI_Comm comm)
{
  double mb = DownwardDriver::estimate_bytes(cfg, g_me, g_np) / (1024.0 * 1024.0);
  MPI_Allreduce(MPI_IN_PLACE, &mb, 1, MPI_DOUBLE, MPI_MAX, comm);
  if (mb > o.maxmem_mb) {
    ROOT0 printf("  M=%-5d SKIP: needs ~%.0f MB/rank, limit %.0f\n", cfg.up.M,
                 mb, o.maxmem_mb);
    return;
  }

  DownwardDriver d(cfg, comm);
  const Geometry &g = d.geom();

  DownTimes tt;
  LateralStats lat;
  PathStats upst;
  DownStats down, leaf, scat;
  DirectTimes dt;
  std::vector<double> u_tree, u_direct;

  // Warmup, and the correctness cross-check if asked for.
  d.run_front(tt, lat, upst);
  if (o.tree) d.run_tree_back(tt, down, leaf, u_tree);
  if (o.direct) d.run_direct(dt, scat, u_direct);

  double worst = 0.0;
  if (o.verify && o.tree && o.direct) {
    for (size_t i = 0; i < u_tree.size(); ++i)
      worst = std::max(worst, std::fabs(u_tree[i] - u_direct[i]) /
                                  std::max(1.0, std::fabs(u_direct[i])));
    MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE, MPI_MAX, comm);
  }

  int reps = o.repeats;
  if (reps <= 0) {
    double probe = std::max(tt.total, dt.total) + tt.upward;
    MPI_Allreduce(MPI_IN_PLACE, &probe, 1, MPI_DOUBLE, MPI_MAX, comm);
    reps = (int)std::ceil(o.mintime / std::max(probe, 1e-6));
    reps = std::min(std::max(reps, 3), 200);
  }

  DownTimes acc;
  DirectTimes accd;
  double exch_only = 0.0, local_only = 0.0;
  // T = max over ranks hides which rank was slow. Track the mean as well: a
  // max/mean ratio near 1 means every rank took the same time, while a large
  // ratio means one straggler set the number and the configuration is not
  // really slower.
  double acc_max_tot = 0.0, acc_mean_tot = 0.0, acc_worst_ratio = 0.0;
  for (int r = 0; r < reps; ++r) {
    MPI_Barrier(comm);
    LateralStats l2;
    PathStats u2;
    DownTimes t2;
    d.run_front(t2, l2, u2);
    DownStats d2, f2, s2;
    if (o.tree) d.run_tree_back(t2, d2, f2, u_tree);
    DirectTimes dt2;
    if (o.direct) d.run_direct(dt2, s2, u_direct);

    double in[11] = {t2.upward,    t2.lateral_pack, t2.lateral_wait,
                     t2.o2i_local, t2.o2i_remote,   t2.down_local + t2.down_pack + t2.down_wait,
                     t2.leaf_scatter, t2.evaluate,  t2.total,
                     dt2.total,    dt2.scatter};
    double out[11];
    MPI_Allreduce(in, out, 11, MPI_DOUBLE, MPI_MAX, comm);

    const double my_tot = t2.upward + t2.total;
    double tot_max = 0.0, tot_sum = 0.0;
    MPI_Allreduce(&my_tot, &tot_max, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(&my_tot, &tot_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
    const double tot_mean = tot_sum / g_np;
    acc_max_tot += tot_max;
    acc_mean_tot += tot_mean;
    if (tot_mean > 0 && tot_max / tot_mean > acc_worst_ratio)
      acc_worst_ratio = tot_max / tot_mean;
    acc.upward += out[0];  acc.lateral_pack += out[1]; acc.lateral_wait += out[2];
    acc.o2i_local += out[3]; acc.o2i_remote += out[4];
    acc.down_local += out[5]; acc.leaf_scatter += out[6];
    acc.evaluate += out[7];  acc.total += out[8];
    accd.total += out[9];    accd.scatter += out[10];
    if (r == 0) { lat = l2; down = d2; leaf = f2; scat = s2; }
  }
  const double inv = 1.0 / reps;
  // These two accumulate a per-repeat value like every acc.* field and must be
  // averaged with them. Omitting this printed max/rank inflated by exactly the
  // repeat count; the max/mean ratio was unaffected because both scale
  // together, which is why the diagnostic still worked while the absolute
  // numbers were nonsense.
  acc_max_tot *= inv;
  acc_mean_tot *= inv;
  acc.upward *= inv; acc.lateral_pack *= inv; acc.lateral_wait *= inv;
  acc.o2i_local *= inv; acc.o2i_remote *= inv; acc.down_local *= inv;
  acc.leaf_scatter *= inv; acc.evaluate *= inv; acc.total *= inv;
  accd.total *= inv; accd.scatter *= inv;

  // Overlap probe. All three quantities are barrier-synchronised and timed
  // identically, so they are comparable; comparing a barrier-synchronised
  // probe against a timed-loop value mixes in rank skew and can report more
  // than 100% "overlap" in either direction.
  double full_probe = 0.0;
  {
    double e = 0.0, l = 0.0, f = 0.0;
    for (int r = 0; r < 3; ++r) {
      double es = 0.0, ls = 0.0, fs = 0.0;
      for (int lev = 0; lev < g.nlevels(); ++lev) {
        es += d.probe_exchange(lev, cfg.exchange);
        ls += d.probe_local(lev);
        fs += d.probe_full(lev, cfg.exchange);
      }
      e = std::max(e, es);
      l = std::max(l, ls);
      f = std::max(f, fs);
    }
    MPI_Allreduce(&e, &exch_only, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(&l, &local_only, 1, MPI_DOUBLE, MPI_MAX, comm);
    MPI_Allreduce(&f, &full_probe, 1, MPI_DOUBLE, MPI_MAX, comm);
  }

  Row row;
  long long in[10] = {lat.unique_blocks_recv, lat.msgs_sent, lat.words_sent,
                      down.msgs_sent, down.words_sent, leaf.msgs_sent,
                      leaf.words_sent, scat.msgs_sent, scat.words_sent,
                      d.plane_wave_evals()};
  long long out[10];
  MPI_Reduce(in, out, 10, MPI_LONG_LONG, MPI_SUM, 0, comm);
  int mi[4] = {lat.max_peers_recv, down.max_fanout, leaf.max_fanout,
               scat.max_fanout};
  int mo[4];
  MPI_Reduce(mi, mo, 4, MPI_INT, MPI_MAX, 0, comm);

  ROOT0 {
    row.lat_blocks = out[0]; row.lat_msgs = out[1]; row.lat_words = out[2];
    row.down_msgs = out[3];  row.down_words = out[4];
    row.leaf_msgs = out[5];  row.leaf_words = out[6];
    row.direct_msgs = out[7]; row.direct_words = out[8]; row.pw = out[9];
    row.lat_peers = mo[0]; row.down_fanout = mo[1];
    row.leaf_fanout = mo[2]; row.direct_fanout = mo[3];

    printf("\n  M=%d  reps=%d  ~%.0f MB/rank  %s\n", cfg.up.M, reps, mb,
           cfg.exchange == Exchange::P2P ? "p2p" : "neighbor");
    if (o.verify) printf("    tree vs direct worst rel = %.3g\n", worst);
    printf("    STRUCTURE  lateral: peers<=%d blocks=%lld msgs=%lld MiB=%.2f\n",
           row.lat_peers, row.lat_blocks, row.lat_msgs,
           row.lat_words * 16.0 / 1048576.0);
    printf("               downward: fan-out<=%d msgs=%lld MiB=%.2f | "
           "leaf: fan-out<=%d msgs=%lld MiB=%.2f\n",
           row.down_fanout, row.down_msgs, row.down_words * 16.0 / 1048576.0,
           row.leaf_fanout, row.leaf_msgs, row.leaf_words * 16.0 / 1048576.0);
    printf("               direct  : fan-out<=%d msgs=%lld MiB=%.2f\n",
           row.direct_fanout, row.direct_msgs,
           row.direct_words * 16.0 / 1048576.0);
    // Upward and the lateral O2I are COMMON to both algorithms -- the direct
    // baseline consumes the same I_l (plan section 8) -- so charging them to
    // the tree would be a straw man. The comparison that means anything is
    // back-end against back-end.
    printf("    COMMON front-end (upward + lateral O2I): msgs=%lld MiB=%.2f\n",
           row.lat_msgs, row.lat_words * 16.0 / 1048576.0);
    printf("    BACK-END   tree msgs=%lld MiB=%.2f (downward+leaf) vs "
           "direct msgs=%lld MiB=%.2f\n",
           row.down_msgs + row.leaf_msgs,
           (row.down_words + row.leaf_words) * 16.0 / 1048576.0,
           row.direct_msgs, row.direct_words * 16.0 / 1048576.0);
    printf("               plane-wave evals=%lld (particles=%lld, ratio %.2f)\n",
           row.pw, cfg.up.particles_per_rank * g_np,
           (double)row.pw / (double)(cfg.up.particles_per_rank * g_np));
    printf("    TIME  upward %.4f | lat pack %.4f wait %.4f | o2i loc %.4f "
           "rem %.4f | down %.4f | leaf %.4f | eval %.4f\n",
           acc.upward, acc.lateral_pack, acc.lateral_wait, acc.o2i_local,
           acc.o2i_remote, acc.down_local, acc.leaf_scatter, acc.evaluate);
    printf("          tree back-end total %.4f s | direct total %.4f s "
           "(scatter %.4f)\n",
           acc.total, accd.total, accd.scatter);
    printf("    LOAD  upward+tree: max/rank %.4f  mean/rank %.4f  "
           "max/mean %.2f (worst repeat %.2f)\n",
           acc_max_tot, acc_mean_tot,
           acc_mean_tot > 0 ? acc_max_tot / acc_mean_tot : 0.0,
           acc_worst_ratio);
    const double sum = exch_only + local_only;
    const double hidden = local_only > 0 ? (sum - full_probe) / local_only : 0.0;
    printf("    OVERLAP  exchange %.5f + local-O2I %.5f = %.5f ; full %.5f "
           "-> %.0f%% of the local O2I is hidden behind the exchange\n",
           exch_only, local_only, sum, full_probe, 100.0 * hidden);

    if (g_csv) {
      std::fprintf(g_csv,
                   "%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%s,%d,%lld,%lld,%lld,"
                   "%d,%lld,%lld,%d,%lld,%lld,%d,%lld,%lld,%lld,"
                   "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                   g_np, g.procs(0), g.procs(1), g.procs(2),
                   g.ncell(g.maxlev(), 0), g.ncell(g.maxlev(), 1),
                   g.ncell(g.maxlev(), 2), cfg.up.M, cfg.up.maxlev,
                   cfg.up.particles_per_rank,
                   cfg.exchange == Exchange::P2P ? "p2p" : "neighbor",
                   row.lat_peers, row.lat_blocks, row.lat_msgs, row.lat_words,
                   row.down_fanout, row.down_msgs, row.down_words,
                   row.leaf_fanout, row.leaf_msgs, row.leaf_words,
                   row.direct_fanout, row.direct_msgs, row.direct_words, row.pw,
                   acc.upward, acc.lateral_pack, acc.lateral_wait,
                   acc.o2i_local, acc.o2i_remote, acc.down_local,
                   acc.leaf_scatter, acc.evaluate, acc.total, accd.total,
                   exch_only, local_only);
    }
  }
}

}  // namespace

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm comm = MPI_COMM_WORLD;
  MPI_Comm_rank(comm, &g_me);
  MPI_Comm_size(comm, &g_np);

  Opts o = parse(argc, argv);
  ROOT0 if (!o.csv.empty()) {
    const bool fresh = std::fopen(o.csv.c_str(), "r") == nullptr;
    g_csv = std::fopen(o.csv.c_str(), "a");
    if (fresh) csv_header();
  }

  int P[3] = {o.cfg.up.procs[0], o.cfg.up.procs[1], o.cfg.up.procs[2]};
  if (P[0] <= 0) Driver::factor_procs(g_np, P);
  ROOT0 {
    Geometry probe(o.cfg.up.L, o.cfg.up.base, o.cfg.up.maxlev, P);
    printf("=== D7 downward pipeline benchmark ===\n");
    printf("  ranks=%d grid=%dx%dx%d base=%dx%dx%d levels=0..%d leaf=%dx%dx%d "
           "particles/rank=%lld\n",
           g_np, P[0], P[1], P[2], o.cfg.up.base[0], o.cfg.up.base[1],
           o.cfg.up.base[2], o.cfg.up.maxlev, probe.ncell(o.cfg.up.maxlev, 0),
           probe.ncell(o.cfg.up.maxlev, 1), probe.ncell(o.cfg.up.maxlev, 2),
           o.cfg.up.particles_per_rank);
  }

  for (int M : o.modes) {
    DownConfig cfg = o.cfg;
    cfg.up.M = M;
    while ((2 * cfg.up.kmax + 1) * (2 * cfg.up.kmax + 1) *
               (2 * cfg.up.kmax + 1) - 1 < M)
      ++cfg.up.kmax;
    run_config(cfg, o, comm);
  }

  ROOT0 if (g_csv) std::fclose(g_csv);
  MPI_Finalize();
  return 0;
}
