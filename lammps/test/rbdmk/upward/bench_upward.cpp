// M7: benchmark and structural counters for the upward-pass demo.
// docs/superpowers/plans/upwardpass_demo.md sections 10, 11 and 13.
//
// What this is for: showing that as the rank count rises, the flat baseline's
// coarse-node owners face a fan-in that keeps growing, while the tree upward
// pass holds every internal node's direct fan-in at no more than 8.
//
// Timing notes, learned the hard way on this cluster:
//   - repeats are chosen per configuration from a target sample time, because
//     one fixed repeat count across configurations that differ by 10x in cost
//     publishes jitter as signal;
//   - the total charge is a control that is constant by construction, checked
//     every repeat, so a run that has quietly gone wrong cannot be reported as
//     a fast one;
//   - T is max over ranks per repeat (section 10), reduced before averaging,
//     not an average of per-rank times.
//
// Usage:
//   mpirun -n P bench_upward [options]
//     --base a,b,c        base grid            (default 3,3,3)
//     --levels L          leaf level           (default 2)
//     --modes M[,M...]    mode counts to sweep (default 32,128,512)
//     --particles N       particles per rank   (default 20000)
//     --procs px,py,pz    explicit rank grid   (default: auto-factor)
//     --reps N            fixed repeats        (default: auto)
//     --mintime S         auto-repeat target   (default 0.35 s)
//     --maxmem MB         per-rank guard       (default 4096)
//     --csv PATH          append CSV rows
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "upward_driver.h"

using namespace upward;

namespace {

int g_me = 0, g_np = 1;
#define ROOT0 if (g_me == 0)

// ---- per-level structural counters, reduced to rank 0 ---------------------
struct LevelAgg {
  long long msgs = 0;            // summed over ranks
  long long words = 0;           // summed over ranks
  long long nodes = 0;
  long long zero_nodes = 0;
  long long max_words_sent = 0;  // max over ranks: the busiest endpoint
  long long max_words_recv = 0;
  int max_fanin = 0;
  long long owned_sum = 0;
  long long owned_max = 0;
  int active_owners = 0;         // ranks owning >=1 node at this level
};

void reduce_levels(const Geometry &g, int me, const std::vector<CommStats> &per,
                   std::vector<LevelAgg> &out, MPI_Comm comm)
{
  const int nlev = g.nlevels();
  out.assign(nlev, LevelAgg());
  std::vector<long long> sum(nlev * 4), maxv(nlev * 4);
  std::vector<int> imax(nlev), iactive(nlev);

  for (int l = 0; l < nlev; ++l) {
    const long long owned = g.owned_box(l, me).count();
    sum[l * 4 + 0] = per[l].msgs_sent;
    sum[l * 4 + 1] = per[l].words_sent;
    sum[l * 4 + 2] = per[l].nodes_sent;
    sum[l * 4 + 3] = per[l].zero_nodes_sent;
    maxv[l * 4 + 0] = per[l].words_sent;
    maxv[l * 4 + 1] = per[l].words_recv;
    maxv[l * 4 + 2] = owned;
    maxv[l * 4 + 3] = 0;
    imax[l] = per[l].max_fanin;
    iactive[l] = owned > 0 ? 1 : 0;
  }
  std::vector<long long> osum(nlev), oin(nlev);
  for (int l = 0; l < nlev; ++l) oin[l] = g.owned_box(l, me).count();

  MPI_Reduce(g_me == 0 ? MPI_IN_PLACE : sum.data(), sum.data(), nlev * 4,
             MPI_LONG_LONG, MPI_SUM, 0, comm);
  MPI_Reduce(g_me == 0 ? MPI_IN_PLACE : maxv.data(), maxv.data(), nlev * 4,
             MPI_LONG_LONG, MPI_MAX, 0, comm);
  MPI_Reduce(g_me == 0 ? MPI_IN_PLACE : imax.data(), imax.data(), nlev,
             MPI_INT, MPI_MAX, 0, comm);
  MPI_Reduce(g_me == 0 ? MPI_IN_PLACE : iactive.data(), iactive.data(), nlev,
             MPI_INT, MPI_SUM, 0, comm);
  MPI_Reduce(oin.data(), osum.data(), nlev, MPI_LONG_LONG, MPI_SUM, 0, comm);

  for (int l = 0; l < nlev; ++l) {
    out[l].msgs = sum[l * 4 + 0];
    out[l].words = sum[l * 4 + 1];
    out[l].nodes = sum[l * 4 + 2];
    out[l].zero_nodes = sum[l * 4 + 3];
    out[l].max_words_sent = maxv[l * 4 + 0];
    out[l].max_words_recv = maxv[l * 4 + 1];
    out[l].owned_max = maxv[l * 4 + 2];
    out[l].max_fanin = imax[l];
    out[l].active_owners = iactive[l];
    out[l].owned_sum = osum[l];
  }
}

// Leaf producer multiplicity over all leaves, reduced to rank 0.
void leaf_producer_hist(const Geometry &g, int me, long long hist[9],
                        MPI_Comm comm)
{
  long long h[9] = {0};
  const int leaf = g.maxlev();
  const Box3 ob = g.owned_box(leaf, me);
  for (int i = ob.a[0].lo; i < ob.a[0].hi; ++i)
    for (int j = ob.a[1].lo; j < ob.a[1].hi; ++j)
      for (int k = ob.a[2].lo; k < ob.a[2].hi; ++k) {
        long long np = g.producer_box(leaf, i, j, k).count();
        if (np > 8) np = 8;
        ++h[np];
      }
  MPI_Reduce(h, hist, 9, MPI_LONG_LONG, MPI_SUM, 0, comm);
}

// ---- analytic fan-in ------------------------------------------------------
//
// The section 13 claim is structural: it depends only on the geometry and the
// ownership rule, not on particles, modes or timing. So compute it directly
// instead of launching the hundreds of ranks it would take to observe the
// divergence -- a level-0 node only sees many ranks once P greatly exceeds the
// coarse cell count, and at np=8 with base 3^3 a level-0 node spans just two
// slabs per axis, which is why tree and flat look identical there.
//
// Computed on one rank for any rank grid, then cross-checked against the
// measured counters at whatever rank count is actually running. An instrument
// that has never been checked against the thing it models is not evidence.
struct FanInProfile {
  std::vector<int> tree;   // per level
  std::vector<int> flat;
};

FanInProfile analytic_fanin(const Geometry &g)
{
  FanInProfile p;
  p.tree.assign(g.nlevels(), 0);
  p.flat.assign(g.nlevels(), 0);

  for (int lev = 0; lev < g.nlevels(); ++lev) {
    int flatmax = 0, treemax = 0;
    for (int i = 0; i < g.ncell(lev, 0); ++i)
      for (int j = 0; j < g.ncell(lev, 1); ++j)
        for (int k = 0; k < g.ncell(lev, 2); ++k) {
          // Flat: every rank overlapping the node is a producer, and the owner
          // is always one of them, so remote sources = producers - 1.
          const int np = (int)g.producer_box(lev, i, j, k).count() - 1;
          if (np > flatmax) flatmax = np;

          if (lev == g.maxlev()) continue;
          // Tree: distinct owners among the eight children, less the owner
          // itself if it holds one of them.
          const int owner = g.node_owner(lev, i, j, k);
          int seen[8], n = 0;
          for (int b = 0; b < 8; ++b) {
            const int o = g.node_owner(lev + 1, 2 * i + ((b >> 2) & 1),
                                       2 * j + ((b >> 1) & 1), 2 * k + (b & 1));
            if (o == owner) continue;
            bool dup = false;
            for (int t = 0; t < n; ++t)
              if (seen[t] == o) dup = true;
            if (!dup) seen[n++] = o;
          }
          if (n > treemax) treemax = n;
        }
    p.flat[lev] = flatmax;
    // At the leaf level the tree path uses the same producer->owner reduction
    // as the baseline, so its leaf fan-in is the baseline's by definition. The
    // claim is about the internal nodes above it.
    p.tree[lev] = (lev == g.maxlev()) ? flatmax : treemax;
  }
  return p;
}

// Growth of the two fan-ins with rank count, for a fixed tree.
void structural_scan(const Config &base_cfg, const std::vector<int> &rank_counts)
{
  printf("\n=== structural fan-in scan (analytic, section 13) ===\n");
  printf("  base=%dx%dx%d levels=0..%d\n", base_cfg.base[0], base_cfg.base[1],
         base_cfg.base[2], base_cfg.maxlev);
  printf("  %8s %10s %14s %14s %12s\n", "ranks", "grid", "flat max fan-in",
         "tree max fan-in", "coarse flat");
  for (int nr : rank_counts) {
    int P[3];
    Driver::factor_procs(nr, P);
    Geometry g(base_cfg.L, base_cfg.base, base_cfg.maxlev, P);
    const FanInProfile p = analytic_fanin(g);
    int fmax = 0, tmax = 0;
    for (int l = 0; l < g.nlevels(); ++l) {
      fmax = std::max(fmax, p.flat[l]);
      tmax = std::max(tmax, p.tree[l]);
    }
    char grid[32];
    std::snprintf(grid, sizeof grid, "%dx%dx%d", P[0], P[1], P[2]);
    printf("  %8d %10s %14d %14d %12d\n", nr, grid, fmax, tmax, p.flat[0]);
  }
  printf("  (\"coarse flat\" is the level-0 fan-in: the quantity the plan says "
         "keeps growing)\n");
}

struct Timing {
  double total = 0.0, particles = 0.0, local = 0.0, pack = 0.0, wait = 0.0,
         unpack = 0.0;
  int reps = 0;
};

// One repeat's wall times, maxed over ranks then accumulated.
void accumulate(const PathTimes &t, Timing &acc, MPI_Comm comm)
{
  double in[6] = {t.total, t.particles, t.local, t.pack, t.wait, t.unpack};
  double out[6];
  MPI_Allreduce(in, out, 6, MPI_DOUBLE, MPI_MAX, comm);
  acc.total += out[0];
  acc.particles += out[1];
  acc.local += out[2];
  acc.pack += out[3];
  acc.wait += out[4];
  acc.unpack += out[5];
  ++acc.reps;
}

void finish(Timing &t)
{
  if (t.reps == 0) return;
  const double r = 1.0 / t.reps;
  t.total *= r; t.particles *= r; t.local *= r;
  t.pack *= r; t.wait *= r; t.unpack *= r;
}

// ---- options --------------------------------------------------------------
struct Opts {
  Config cfg;
  std::vector<int> modes{32, 128, 512};
  int reps = 0;                 // 0 => auto from mintime
  double mintime = 0.35;
  double maxmem_mb = 4096.0;
  std::string csv;
  std::vector<int> scan;        // rank counts for the analytic scan
  bool scan_only = false;
};

bool parse_triple(const char *s, int out[3])
{
  return std::sscanf(s, "%d,%d,%d", &out[0], &out[1], &out[2]) == 3;
}

Opts parse(int argc, char **argv)
{
  Opts o;
  o.cfg.maxlev = 2;
  o.cfg.particles_per_rank = 20000;
  o.cfg.kmax = 12;
  for (int i = 1; i < argc; ++i) {
    const char *a = argv[i];
    auto next = [&]() -> const char * {
      return (i + 1 < argc) ? argv[++i] : nullptr;
    };
    if (!std::strcmp(a, "--base")) parse_triple(next(), o.cfg.base);
    else if (!std::strcmp(a, "--procs")) parse_triple(next(), o.cfg.procs);
    else if (!std::strcmp(a, "--levels")) o.cfg.maxlev = std::atoi(next());
    else if (!std::strcmp(a, "--particles")) o.cfg.particles_per_rank = std::atoll(next());
    else if (!std::strcmp(a, "--reps")) o.reps = std::atoi(next());
    else if (!std::strcmp(a, "--mintime")) o.mintime = std::atof(next());
    else if (!std::strcmp(a, "--maxmem")) o.maxmem_mb = std::atof(next());
    else if (!std::strcmp(a, "--csv")) o.csv = next();
    else if (!std::strcmp(a, "--scan-only")) o.scan_only = true;
    else if (!std::strcmp(a, "--modes")) {
      o.modes.clear();
      char buf[512];
      std::snprintf(buf, sizeof buf, "%s", next());
      for (char *tok = std::strtok(buf, ","); tok; tok = std::strtok(nullptr, ","))
        o.modes.push_back(std::atoi(tok));
    } else if (!std::strcmp(a, "--scan")) {
      o.scan.clear();
      char buf[512];
      std::snprintf(buf, sizeof buf, "%s", next());
      for (char *tok = std::strtok(buf, ","); tok; tok = std::strtok(nullptr, ","))
        o.scan.push_back(std::atoi(tok));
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
               "path,ranks,px,py,pz,leafx,leafy,leafz,modes,maxlev,"
               "particles_per_rank,level,msgs,words,nodes,zero_nodes,"
               "max_words_sent,max_words_recv,max_fanin,owned_sum,owned_max,"
               "active_owners,t_total,t_particles,t_local,t_pack,t_wait,"
               "t_unpack\n");
}

void csv_row(const char *path, const Geometry &g, const Config &cfg, int level,
             const LevelAgg &a, const Timing *t)
{
  if (!g_csv) return;
  std::fprintf(g_csv,
               "%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%d,%lld,%lld,%lld,%lld,"
               "%lld,%lld,%d,%lld,%lld,%d,",
               path, g.nranks(), g.procs(0), g.procs(1), g.procs(2),
               g.ncell(g.maxlev(), 0), g.ncell(g.maxlev(), 1),
               g.ncell(g.maxlev(), 2), cfg.M, cfg.maxlev,
               cfg.particles_per_rank, level, a.msgs, a.words, a.nodes,
               a.zero_nodes, a.max_words_sent, a.max_words_recv, a.max_fanin,
               a.owned_sum, a.owned_max, a.active_owners);
  if (t)
    std::fprintf(g_csv, "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n", t->total,
                 t->particles, t->local, t->pack, t->wait, t->unpack);
  else
    std::fprintf(g_csv, ",,,,,\n");
}

void run_config(Config cfg, const Opts &o, MPI_Comm comm)
{
  const double mb = Driver::estimate_bytes(cfg, g_me, g_np) / (1024.0 * 1024.0);
  double mbmax = mb;
  MPI_Allreduce(MPI_IN_PLACE, &mbmax, 1, MPI_DOUBLE, MPI_MAX, comm);
  if (mbmax > o.maxmem_mb) {
    ROOT0 printf("  M=%-5d SKIP: needs ~%.0f MB/rank, limit %.0f "
                 "(raise with --maxmem)\n",
                 cfg.M, mbmax, o.maxmem_mb);
    return;
  }

  Driver d(cfg, comm);
  const Geometry &g = d.geom();

  PathStats tst, fst;
  // Warmup: first touch of every buffer and the MPI connection setup, which
  // would otherwise land entirely in the first repeat.
  d.run_tree(tst);
  d.run_flat(fst);
  const double q_control = total_charge(d, d.tree(0), comm);

  long long strays = d.strays();
  MPI_Allreduce(MPI_IN_PLACE, &strays, 1, MPI_LONG_LONG, MPI_SUM, comm);
  if (strays) {
    ROOT0 std::fprintf(stderr, "  M=%d ABORT: %lld stray particles\n", cfg.M,
                       strays);
    MPI_Abort(comm, 3);
  }

  // Repeat count from a target sample time, per configuration.
  int reps = o.reps;
  if (reps <= 0) {
    double probe = std::max(tst.t.total, fst.t.total);
    MPI_Allreduce(MPI_IN_PLACE, &probe, 1, MPI_DOUBLE, MPI_MAX, comm);
    reps = (int)std::ceil(o.mintime / std::max(probe, 1e-6));
    reps = std::min(std::max(reps, 3), 200);
  }

  Timing tt, ft;
  for (int r = 0; r < reps; ++r) {
    MPI_Barrier(comm);
    d.run_tree(tst);
    accumulate(tst.t, tt, comm);

    MPI_Barrier(comm);
    d.run_flat(fst);
    accumulate(fst.t, ft, comm);

    // Control: constant by construction. If it moves, the timings are of
    // something other than the computation we think we are measuring.
    const double qt = total_charge(d, d.tree(0), comm);
    const double qf = total_charge(d, d.flat(0), comm);
    if (std::fabs(qt - q_control) > 1e-9 || std::fabs(qf - q_control) > 1e-9) {
      ROOT0 std::fprintf(stderr,
                         "  M=%d ABORT: charge control drifted "
                         "(%.17g -> tree %.17g, flat %.17g)\n",
                         cfg.M, q_control, qt, qf);
      MPI_Abort(comm, 4);
    }
  }
  finish(tt);
  finish(ft);

  std::vector<LevelAgg> tl, fl;
  reduce_levels(g, d.rank(), tst.per_level, tl, comm);
  reduce_levels(g, d.rank(), fst.per_level, fl, comm);
  long long hist[9] = {0};
  leaf_producer_hist(g, d.rank(), hist, comm);

  ROOT0 {
    // Cross-check the analytic model against what actually went over the wire.
    const FanInProfile an = analytic_fanin(g);
    for (int l = 0; l < g.nlevels(); ++l) {
      if (an.tree[l] != tl[l].max_fanin || an.flat[l] != fl[l].max_fanin)
        printf("    MISMATCH level %d: analytic tree=%d flat=%d, measured "
               "tree=%d flat=%d\n",
               l, an.tree[l], an.flat[l], tl[l].max_fanin, fl[l].max_fanin);
    }
  }

  ROOT0 {
    LevelAgg ttot, ftot;
    int tfan = 0, ffan = 0;
    for (int l = 0; l < g.nlevels(); ++l) {
      ttot.msgs += tl[l].msgs; ttot.words += tl[l].words;
      ttot.nodes += tl[l].nodes; ttot.zero_nodes += tl[l].zero_nodes;
      ttot.max_words_sent = std::max(ttot.max_words_sent, tl[l].max_words_sent);
      ttot.max_words_recv = std::max(ttot.max_words_recv, tl[l].max_words_recv);
      tfan = std::max(tfan, tl[l].max_fanin);
      ftot.msgs += fl[l].msgs; ftot.words += fl[l].words;
      ftot.nodes += fl[l].nodes; ftot.zero_nodes += fl[l].zero_nodes;
      ftot.max_words_sent = std::max(ftot.max_words_sent, fl[l].max_words_sent);
      ftot.max_words_recv = std::max(ftot.max_words_recv, fl[l].max_words_recv);
      ffan = std::max(ffan, fl[l].max_fanin);
    }
    ttot.max_fanin = tfan;
    ftot.max_fanin = ffan;

    printf("\n  M=%d  reps=%d  ~%.0f MB/rank\n", cfg.M, reps, mbmax);
    printf("    per-level fan-in (distinct remote sources into one owned node)\n");
    printf("      %-6s %10s %10s %12s %12s %10s\n", "level", "tree", "flat",
           "tree msgs", "flat msgs", "owners");
    for (int l = 0; l < g.nlevels(); ++l)
      printf("      %-6d %10d %10d %12lld %12lld %10d\n", l, tl[l].max_fanin,
             fl[l].max_fanin, tl[l].msgs, fl[l].msgs, fl[l].active_owners);
    printf("    totals: tree fan-in<=%d msgs=%lld MiB=%.2f maxsend=%.2f MiB | "
           "flat fan-in<=%d msgs=%lld MiB=%.2f maxsend=%.2f MiB\n",
           ttot.max_fanin, ttot.msgs, ttot.words * 16.0 / 1048576.0,
           ttot.max_words_sent * 16.0 / 1048576.0, ftot.max_fanin, ftot.msgs,
           ftot.words * 16.0 / 1048576.0,
           ftot.max_words_sent * 16.0 / 1048576.0);
    if (ttot.nodes)
      printf("    static-schedule tax: tree %lld/%lld node blocks all-zero "
             "(%.1f%%) | flat %lld/%lld (%.1f%%)\n",
             ttot.zero_nodes, ttot.nodes,
             100.0 * ttot.zero_nodes / (double)ttot.nodes, ftot.zero_nodes,
             ftot.nodes,
             ftot.nodes ? 100.0 * ftot.zero_nodes / (double)ftot.nodes : 0.0);
    printf("    leaf producers:");
    for (int n = 1; n <= 8; ++n)
      if (hist[n]) printf(" %dp=%lld", n, hist[n]);
    printf("\n");
    printf("    T=max_r T_r  tree %.4f s (p2n %.4f local %.4f pack %.4f "
           "wait %.4f unpack %.4f)\n",
           tt.total, tt.particles, tt.local, tt.pack, tt.wait, tt.unpack);
    printf("                 flat %.4f s (p2n %.4f local %.4f pack %.4f "
           "wait %.4f unpack %.4f)\n",
           ft.total, ft.particles, ft.local, ft.pack, ft.wait, ft.unpack);

    for (int l = 0; l < g.nlevels(); ++l) {
      csv_row("tree", g, cfg, l, tl[l], nullptr);
      csv_row("flat", g, cfg, l, fl[l], nullptr);
    }
    csv_row("tree", g, cfg, -1, ttot, &tt);
    csv_row("flat", g, cfg, -1, ftot, &ft);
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
    if (!g_csv) {
      std::fprintf(stderr, "cannot open %s\n", o.csv.c_str());
      MPI_Abort(comm, 1);
    }
    if (fresh) csv_header();
  }

  int P[3] = {o.cfg.procs[0], o.cfg.procs[1], o.cfg.procs[2]};
  if (P[0] <= 0) Driver::factor_procs(g_np, P);
  ROOT0 {
    Geometry probe(o.cfg.L, o.cfg.base, o.cfg.maxlev, P);
    printf("=== M7 upward-pass benchmark ===\n");
    printf("  ranks=%d grid=%dx%dx%d  base=%dx%dx%d levels=0..%d  "
           "leaf=%dx%dx%d  particles/rank=%lld\n",
           g_np, P[0], P[1], P[2], o.cfg.base[0], o.cfg.base[1], o.cfg.base[2],
           o.cfg.maxlev, probe.ncell(o.cfg.maxlev, 0),
           probe.ncell(o.cfg.maxlev, 1), probe.ncell(o.cfg.maxlev, 2),
           o.cfg.particles_per_rank);
  }

  ROOT0 if (!o.scan.empty()) structural_scan(o.cfg, o.scan);
  if (o.scan_only) {
    ROOT0 if (g_csv) std::fclose(g_csv);
    MPI_Finalize();
    return 0;
  }

  for (int M : o.modes) {
    Config cfg = o.cfg;
    cfg.M = M;
    // Enough distinct integer triples to fill the mode set.
    while ((2 * cfg.kmax + 1) * (2 * cfg.kmax + 1) * (2 * cfg.kmax + 1) - 1 < M)
      ++cfg.kmax;
    run_config(cfg, o, comm);
  }

  ROOT0 if (g_csv) std::fclose(g_csv);
  MPI_Finalize();
  return 0;
}
