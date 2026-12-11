// M2..M6 gate: split-leaf reduction, local and distributed upward, the flat
// baseline, and the all-level comparison of the two against each other and
// against a serial reference.
// docs/superpowers/plans/upwardpass_demo.md sections 5, 6, 8, 9.
//
// Note what the comparison does and does not prove. With one mode set shared
// by every level (section 3), exp(-i k.(c_C - c_A)) translation is an exact
// algebraic regrouping of the same sum -- so tree and flat agree in exact
// arithmetic and the 1e-11 / 1e-10 thresholds are gating the *plumbing*: node
// ownership, split-leaf reduction, schedule symmetry, packing order. That is
// the useful thing to gate, and the gate stays valid when a real PDMK
// cross-level operator replaces the phase. It is not an accuracy result.
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../check.h"
#include "upward_driver.h"

using namespace upward;

namespace {

int g_me = 0, g_np = 1;

#define ROOT0 if (g_me == 0)

struct Err {
  double abs = 0.0;
  double rel = 0.0;
  void add(cplx a, cplx b)
  {
    const double d = std::abs(a - b);
    if (d > abs) abs = d;
    const double r = d / std::max(1.0, std::abs(b));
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

// Independent reference: evaluate the definition
//   Q_B(m) = sum_i q_i exp(-i k_m . (x_i - c_B))
// directly over every rank's particles, for the nodes in `box`. Deliberately
// shares no code with the production path beyond the geometry.
void serial_reference(const Geometry &g, const Modes &md, const Config &cfg,
                      int nranks, int lev, const Box3 &box, NodeField &out)
{
  out.init(box, md.M);
  const int M = md.M;
  for (int r = 0; r < nranks; ++r) {
    const Particles p = make_particles(g, r, cfg.particles_per_rank, cfg.seed);
    for (long long i = 0; i < p.n; ++i) {
      const double *uu = p.pos(i);
      const int ci = g.cell_of(lev, 0, uu[0]);
      const int cj = g.cell_of(lev, 1, uu[1]);
      const int ck = g.cell_of(lev, 2, uu[2]);
      if (!box.contains(ci, cj, ck)) continue;
      const double dx[3] = {uu[0] * g.boxlen(0) - g.cell_center(lev, 0, ci),
                            uu[1] * g.boxlen(1) - g.cell_center(lev, 1, cj),
                            uu[2] * g.boxlen(2) - g.cell_center(lev, 2, ck)};
      cplx *acc = out.at(ci, cj, ck);
      const double q = p.q[(size_t)i];
      for (int m = 0; m < M; ++m) {
        const double *kk = md.kv(m);
        const double a = -(kk[0] * dx[0] + kk[1] * dx[1] + kk[2] * dx[2]);
        acc[m] += cplx(q * std::cos(a), q * std::sin(a));
      }
    }
  }
}

// Structural coverage: which of the section 9 situations this configuration
// actually exercised. Counted globally so a config that silently covers
// nothing cannot pass as a green test.
struct Coverage {
  long long leaves_1p = 0, leaves_2p = 0, leaves_4p = 0, leaves_8p = 0;
  long long parents_all_children_remote = 0;
  long long empty_nodes = 0;
  long long nonempty_nodes = 0;
  int max_leaf_fanin = 0;
  int max_internal_fanin = 0;
  int max_flat_fanin = 0;
};

void measure_coverage(const Driver &d, Coverage &cv, MPI_Comm comm)
{
  const Geometry &g = d.geom();
  const int me = d.rank();
  const int leaf = g.maxlev();

  // Leaf producer multiplicity, over the leaves this rank owns.
  const Box3 ob = g.owned_box(leaf, me);
  for (int i = ob.a[0].lo; i < ob.a[0].hi; ++i)
    for (int j = ob.a[1].lo; j < ob.a[1].hi; ++j)
      for (int k = ob.a[2].lo; k < ob.a[2].hi; ++k) {
        const long long np = g.producer_box(leaf, i, j, k).count();
        if (np == 1) ++cv.leaves_1p;
        else if (np == 2) ++cv.leaves_2p;
        else if (np == 4) ++cv.leaves_4p;
        else if (np == 8) ++cv.leaves_8p;
      }

  // Parents whose eight children are all owned elsewhere -- the case where the
  // parent owner contributes nothing locally and the node is assembled purely
  // from the wire.
  for (int plev = 0; plev < g.maxlev(); ++plev) {
    const Box3 pb = g.owned_box(plev, me);
    for (int i = pb.a[0].lo; i < pb.a[0].hi; ++i)
      for (int j = pb.a[1].lo; j < pb.a[1].hi; ++j)
        for (int k = pb.a[2].lo; k < pb.a[2].hi; ++k) {
          bool any_local = false;
          for (int b = 0; b < 8; ++b)
            if (g.node_owner(plev + 1, 2 * i + ((b >> 2) & 1),
                             2 * j + ((b >> 1) & 1), 2 * k + (b & 1)) == me)
              any_local = true;
          if (!any_local) ++cv.parents_all_children_remote;
        }
  }

  // Empty vs non-empty nodes, from the completed leaf coefficients: mode 0 is
  // the charge, but a node can hold charge ~0 and still be occupied, so count
  // on the full coefficient vector instead.
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    const NodeField &f = d.tree(lev);
    for (long long n = 0; n < f.nnodes(); ++n) {
      bool nz = false;
      for (int m = 0; m < f.M; ++m)
        if (f.at_slot(n)[m] != cplx(0.0, 0.0)) nz = true;
      if (nz) ++cv.nonempty_nodes; else ++cv.empty_nodes;
    }
  }

  long long in[6] = {cv.leaves_1p, cv.leaves_2p, cv.leaves_4p, cv.leaves_8p,
                     cv.parents_all_children_remote, cv.empty_nodes};
  long long out[6];
  MPI_Allreduce(in, out, 6, MPI_LONG_LONG, MPI_SUM, comm);
  cv.leaves_1p = out[0];
  cv.leaves_2p = out[1];
  cv.leaves_4p = out[2];
  cv.leaves_8p = out[3];
  cv.parents_all_children_remote = out[4];
  cv.empty_nodes = out[5];
  long long ne = cv.nonempty_nodes, neout;
  MPI_Allreduce(&ne, &neout, 1, MPI_LONG_LONG, MPI_SUM, comm);
  cv.nonempty_nodes = neout;
}

struct CaseResult {
  Err tree_vs_flat, tree_vs_ref, flat_vs_ref;
  Coverage cov;
  int max_tree_fanin = 0;
  int max_flat_fanin = 0;
  double qtree = 0.0, qflat = 0.0;
};

// Accumulated over every case that actually ran, so the suite can say at the
// end which of the section 9 situations this rank count reached. A green run
// that exercised nothing is the failure mode worth guarding against.
struct GlobalCoverage {
  int cases_run = 0;
  int cases_skipped = 0;
  long long leaves_2p = 0, leaves_4p = 0, leaves_8p = 0;
  long long parent_orphans = 0;
  long long empty_nodes = 0;
  int max_tree_fanin = 0;
  int max_flat_fanin = 0;
};
GlobalCoverage g_cov;

void run_case(const char *name, Config cfg, bool with_reference, MPI_Comm comm)
{
  int np;
  MPI_Comm_size(comm, &np);
  if (cfg.procs[0] > 0) {
    const int need = cfg.procs[0] * cfg.procs[1] * cfg.procs[2];
    if (need != np) {
      ++g_cov.cases_skipped;
      ROOT0 printf("  [%s] SKIP (needs %d ranks, have %d)\n", name, need, np);
      return;
    }
  }
  ++g_cov.cases_run;

  Driver d(cfg, comm);
  const Geometry &g = d.geom();

  PathStats tst, fst;
  d.run_tree(tst);
  const long long stray_tree = d.strays();
  d.run_flat(fst);
  const long long stray_flat = d.strays();

  long long stray_tot = 0, stray_in = stray_tree + stray_flat;
  MPI_Allreduce(&stray_in, &stray_tot, 1, MPI_LONG_LONG, MPI_SUM, comm);
  CHECK_TRUE(stray_tot == 0);

  CaseResult res;
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    const NodeField &a = d.tree(lev);
    const NodeField &b = d.flat(lev);
    CHECK_TRUE(a.nnodes() == b.nnodes());
    for (long long n = 0; n < a.nnodes(); ++n)
      for (int m = 0; m < a.M; ++m)
        res.tree_vs_flat.add(a.at_slot(n)[m], b.at_slot(n)[m]);

    if (with_reference) {
      NodeField ref;
      serial_reference(g, d.modes(), cfg, np, lev, g.owned_box(lev, d.rank()),
                       ref);
      for (long long n = 0; n < a.nnodes(); ++n)
        for (int m = 0; m < a.M; ++m) {
          res.tree_vs_ref.add(a.at_slot(n)[m], ref.at_slot(n)[m]);
          res.flat_vs_ref.add(b.at_slot(n)[m], ref.at_slot(n)[m]);
        }
    }
  }
  res.tree_vs_flat.allreduce(comm);
  res.tree_vs_ref.allreduce(comm);
  res.flat_vs_ref.allreduce(comm);

  // Fan-in, counted the same way on both paths: distinct remote source ranks
  // feeding one owned node.
  int tf = tst.comm.max_fanin, ff = fst.comm.max_fanin;
  MPI_Allreduce(MPI_IN_PLACE, &tf, 1, MPI_INT, MPI_MAX, comm);
  MPI_Allreduce(MPI_IN_PLACE, &ff, 1, MPI_INT, MPI_MAX, comm);
  res.max_tree_fanin = tf;
  res.max_flat_fanin = ff;

  measure_coverage(d, res.cov, comm);
  res.qtree = total_charge(d, d.tree(0), comm);
  res.qflat = total_charge(d, d.flat(0), comm);

  g_cov.leaves_2p += res.cov.leaves_2p;
  g_cov.leaves_4p += res.cov.leaves_4p;
  g_cov.leaves_8p += res.cov.leaves_8p;
  g_cov.parent_orphans += res.cov.parents_all_children_remote;
  g_cov.empty_nodes += res.cov.empty_nodes;
  if (res.max_tree_fanin > g_cov.max_tree_fanin)
    g_cov.max_tree_fanin = res.max_tree_fanin;
  if (res.max_flat_fanin > g_cov.max_flat_fanin)
    g_cov.max_flat_fanin = res.max_flat_fanin;

  ROOT0 {
    printf("  [%s] P=%dx%dx%d leaf=%dx%dx%d M=%d lev=0..%d N/rank=%lld\n", name,
           g.procs(0), g.procs(1), g.procs(2), g.ncell(g.maxlev(), 0),
           g.ncell(g.maxlev(), 1), g.ncell(g.maxlev(), 2), cfg.M, g.maxlev(),
           cfg.particles_per_rank);
    printf("        tree vs flat : abs=%.3g rel=%.3g\n", res.tree_vs_flat.abs,
           res.tree_vs_flat.rel);
    if (with_reference)
      printf("        vs serial ref: tree abs=%.3g rel=%.3g | flat abs=%.3g "
             "rel=%.3g\n",
             res.tree_vs_ref.abs, res.tree_vs_ref.rel, res.flat_vs_ref.abs,
             res.flat_vs_ref.rel);
    printf("        fan-in: tree max=%d  flat max=%d\n", res.max_tree_fanin,
           res.max_flat_fanin);
    printf("        coverage: leaves 1p=%lld 2p=%lld 4p=%lld 8p=%lld | "
           "parents with no local child=%lld | empty nodes=%lld/%lld\n",
           res.cov.leaves_1p, res.cov.leaves_2p, res.cov.leaves_4p,
           res.cov.leaves_8p, res.cov.parents_all_children_remote,
           res.cov.empty_nodes, res.cov.empty_nodes + res.cov.nonempty_nodes);
    printf("        total charge: tree=%.6g flat=%.6g\n", res.qtree, res.qflat);
  }

  CHECK_TRUE(res.tree_vs_flat.abs < 1e-11);
  CHECK_TRUE(res.tree_vs_flat.rel < 1e-10);
  if (with_reference) {
    CHECK_TRUE(res.tree_vs_ref.abs < 1e-11);
    CHECK_TRUE(res.tree_vs_ref.rel < 1e-10);
    CHECK_TRUE(res.flat_vs_ref.abs < 1e-11);
    CHECK_TRUE(res.flat_vs_ref.rel < 1e-10);
  }
  // The claim of plan section 6: a parent's direct fan-in never exceeds 8.
  CHECK_TRUE(res.max_tree_fanin <= 8);
  CHECK_CLOSE(res.qtree, res.qflat, 1e-9);
}

}  // namespace

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm comm = MPI_COMM_WORLD;
  MPI_Comm_rank(comm, &g_me);
  MPI_Comm_size(comm, &g_np);

  ROOT0 printf("=== M2..M6 distributed upward pass (np=%d) ===\n", g_np);

  // Auto-factored grid: runs at any rank count.
  {
    Config c;
    c.base[0] = c.base[1] = c.base[2] = 3;
    c.maxlev = 2;
    c.M = 16;
    c.kmax = 4;
    c.particles_per_rank = 400;
    run_case("auto grid, base 3^3, L=2", c, true, comm);
  }

  // Single mode (section 9 asks for both extremes of the mode vector).
  {
    Config c;
    c.base[0] = c.base[1] = c.base[2] = 3;
    c.maxlev = 1;
    c.M = 1;
    c.kmax = 4;
    c.particles_per_rank = 300;
    run_case("single mode", c, true, comm);
  }

  // Wide mode vector.
  {
    Config c;
    c.base[0] = c.base[1] = c.base[2] = 2;
    c.maxlev = 2;
    c.M = 96;
    c.kmax = 5;
    c.particles_per_rank = 200;
    run_case("wide mode vector", c, true, comm);
  }

  // Very few particles: most nodes empty, so the all-zero blocks the static
  // schedule still sends are exercised.
  {
    Config c;
    c.base[0] = c.base[1] = c.base[2] = 3;
    c.maxlev = 3;
    c.M = 8;
    c.kmax = 4;
    c.particles_per_rank = 5;
    run_case("sparse: 5 particles/rank, many empty nodes", c, true, comm);
  }

  // Anisotropic box and base grid, deep tree.
  {
    Config c;
    c.L[0] = 2.0; c.L[1] = 0.7; c.L[2] = 3.5;
    c.base[0] = 1; c.base[1] = 3; c.base[2] = 2;
    c.maxlev = 3;
    c.M = 12;
    c.kmax = 4;
    c.particles_per_rank = 250;
    run_case("anisotropic box, deep tree", c, true, comm);
  }

  // ---- explicit grids, each chosen to reach a specific section 9 case ----
  //
  // A leaf count is always even (n_L = base * 2^maxlev), so an axis with
  // P[d] in {1,2} never cuts a leaf. Reaching split leaves at a low rank count
  // therefore needs a deliberately unbalanced grid with an odd or non-dividing
  // P on the cut axes -- the auto-factored grid at np=4 is 1x2x2 and splits
  // nothing at all.
  {
    Config c;                        // 8/3 cuts x -> 2-way split leaves
    c.base[0] = c.base[1] = c.base[2] = 2;
    c.maxlev = 2;
    c.procs[0] = 3; c.procs[1] = 1; c.procs[2] = 1;
    c.M = 8;
    c.kmax = 4;
    c.particles_per_rank = 400;
    run_case("3x1x1: 2-way split leaves", c, true, comm);
  }
  {
    Config c;                        // 6/4 cuts x -> 2-way split leaves
    c.base[0] = c.base[1] = c.base[2] = 3;
    c.maxlev = 1;
    c.procs[0] = 4; c.procs[1] = 1; c.procs[2] = 1;
    c.M = 8;
    c.kmax = 4;
    c.particles_per_rank = 400;
    run_case("4x1x1: 2-way split leaves", c, true, comm);
  }
  {
    // Seven ranks over a base-3 axis is the cheapest configuration (found by
    // the M0 sweep) where a parent's owner owns none of its eight children, so
    // the node is assembled purely from the wire.
    Config c;
    c.base[0] = c.base[1] = c.base[2] = 3;
    c.maxlev = 1;
    c.procs[0] = 7; c.procs[1] = 1; c.procs[2] = 1;
    c.M = 8;
    c.kmax = 4;
    c.particles_per_rank = 300;
    run_case("7x1x1: parent owner owns no child", c, true, comm);
  }
  {
    Config c;                        // 8/3 on x and y -> 4-way split leaves
    c.base[0] = c.base[1] = c.base[2] = 2;
    c.maxlev = 2;
    c.procs[0] = 3; c.procs[1] = 3; c.procs[2] = 1;
    c.M = 8;
    c.kmax = 4;
    c.particles_per_rank = 250;
    run_case("3x3x1: 4-way split leaves", c, true, comm);
  }
  {
    Config c;                        // 8/3 on all axes -> 8-way split leaves
    c.base[0] = c.base[1] = c.base[2] = 2;
    c.maxlev = 2;
    c.procs[0] = 3; c.procs[1] = 3; c.procs[2] = 3;
    c.M = 8;
    c.kmax = 4;
    c.particles_per_rank = 150;
    run_case("3x3x3: 8-way split leaves", c, true, comm);
  }

  // Larger explicit grids; the 5x5x5 one is the configuration M0 showed
  // produces 2-, 4- and 8-way split leaves on a 12^3 leaf grid.
  {
    Config c;
    c.base[0] = c.base[1] = c.base[2] = 3;
    c.maxlev = 2;
    c.procs[0] = 5; c.procs[1] = 4; c.procs[2] = 3;
    c.M = 8;
    c.kmax = 4;
    c.particles_per_rank = 200;
    run_case("non-aligned 5x4x3", c, true, comm);
  }
  {
    Config c;
    c.base[0] = c.base[1] = c.base[2] = 3;
    c.maxlev = 2;
    c.procs[0] = 4; c.procs[1] = 4; c.procs[2] = 4;
    c.M = 8;
    c.kmax = 4;
    c.particles_per_rank = 200;
    run_case("aligned 4x4x4 (no split leaves)", c, true, comm);
  }
  {
    Config c;
    c.base[0] = c.base[1] = c.base[2] = 3;
    c.maxlev = 2;
    c.procs[0] = 5; c.procs[1] = 5; c.procs[2] = 5;
    c.M = 8;
    c.kmax = 4;
    c.particles_per_rank = 120;
    run_case("5x5x5: 2-, 4- and 8-way split leaves", c, true, comm);
  }

  // Coverage summary. A pass at a rank count that reaches none of the split
  // cases proves only that the aligned path works, so say so plainly rather
  // than printing ALL PASS and leaving it at that.
  ROOT0 {
    printf("\n  --- section 9 coverage at np=%d (%d cases run, %d skipped) ---\n",
           g_np, g_cov.cases_run, g_cov.cases_skipped);
    struct Item { const char *what; long long n; const char *how; };
    const Item items[] = {
        {"2-way split leaves", g_cov.leaves_2p, "np=3 (3x1x1) or np=4 (4x1x1)"},
        {"4-way split leaves", g_cov.leaves_4p, "np=9 (3x3x1)"},
        {"8-way split leaves", g_cov.leaves_8p, "np=27 (3x3x3)"},
        {"parent owner owns no child", g_cov.parent_orphans, "np=7 (7x1x1)"},
        {"empty nodes", g_cov.empty_nodes, "any np"},
    };
    for (const Item &it : items) {
      if (it.n > 0) printf("    covered   %-28s (%lld)\n", it.what, it.n);
      else          printf("    NOT COVERED %-26s -- run with %s\n", it.what, it.how);
    }
    printf("    max fan-in observed: tree=%d (bound is 8)  flat=%d\n",
           g_cov.max_tree_fanin, g_cov.max_flat_fanin);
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
