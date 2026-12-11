// M1 gate: particle -> node partials, checked against a literal evaluation of
// the definition in plan section 3.
//
// Serial. The point is to pin the separable evaluation
//     q_i exp(-i k.x_i) * exp(+i k.c_B)
// against the direct form
//     q_i exp(-i k.(x_i - c_B))
// before any of it is wired into a communication schedule, and to confirm the
// stray-particle counter actually fires -- an instrument that silently reads
// zero is worse than none.
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "../check.h"
#include "upward_field.h"
#include "upward_geom.h"

using namespace upward;

namespace {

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
};

// Direct evaluation of the definition, one node at a time.
void reference_level(const Geometry &g, const Modes &md, const Particles &p,
                     int lev, NodeField &out)
{
  const int M = md.M;
  for (long long i = 0; i < p.n; ++i) {
    const double *uu = p.pos(i);
    const int ci = g.cell_of(lev, 0, uu[0]);
    const int cj = g.cell_of(lev, 1, uu[1]);
    const int ck = g.cell_of(lev, 2, uu[2]);
    if (!out.box.contains(ci, cj, ck)) continue;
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

void check_against_definition()
{
  const double L[3] = {1.3, 0.9, 2.1};
  const int base[3] = {3, 2, 1};
  const int procs[3] = {1, 1, 1};
  const int maxlev = 2;
  Geometry g(L, base, maxlev, procs);
  const Modes md = make_modes(g, 24, 3, 12345u);
  const PhaseTables ph(g, md);
  const Particles p = make_particles(g, 0, 4000, 777u);

  // Flat-style scatter: every level at once, which is also the M5 path.
  std::vector<NodeField> fields(g.nlevels());
  std::vector<NodeField *> targets(g.nlevels());
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    fields[lev].init(g.touch_box(lev, 0), md.M);
    targets[lev] = &fields[lev];
  }
  PartialBuilder pb(g, md, ph);
  const long long stray = pb.scatter(p, targets);
  CHECK_TRUE(stray == 0);

  for (int lev = 0; lev < g.nlevels(); ++lev) {
    NodeField ref;
    ref.init(g.touch_box(lev, 0), md.M);
    reference_level(g, md, p, lev, ref);

    Err e;
    for (long long s = 0; s < fields[lev].nnodes(); ++s)
      for (int m = 0; m < md.M; ++m)
        e.add(fields[lev].at_slot(s)[m], ref.at_slot(s)[m]);
    printf("  lev=%d  %lld nodes  abs=%.3g  rel=%.3g\n", lev,
           fields[lev].nnodes(), e.abs, e.rel);
    CHECK_TRUE(e.abs < 1e-11);
    CHECK_TRUE(e.rel < 1e-10);
  }

  // Mode 0 is k = 0, so Q_B(0) is exactly the charge in B and the level sums
  // must all equal the total charge.
  double qtot = 0.0;
  for (long long i = 0; i < p.n; ++i) qtot += p.q[(size_t)i];
  for (int lev = 0; lev < g.nlevels(); ++lev) {
    cplx s(0.0, 0.0);
    for (long long n = 0; n < fields[lev].nnodes(); ++n)
      s += fields[lev].at_slot(n)[0];
    CHECK_CLOSE(s.real(), qtot, 1e-10);
    CHECK_CLOSE(s.imag(), 0.0, 1e-10);
  }
  printf("  charge invariant Q(0) holds at every level (qtot=%.3g)\n", qtot);
}

// Every particle must land in the leaf box its own rank advertises. Run the
// per-rank scatter for a decomposition that genuinely splits leaves.
void check_no_strays_per_rank()
{
  const double L[3] = {1.0, 1.0, 1.0};
  const int base[3] = {3, 3, 3};
  const int procs[3] = {5, 5, 5};
  Geometry g(L, base, 2, procs);
  const Modes md = make_modes(g, 4, 2, 99u);
  const PhaseTables ph(g, md);

  long long stray = 0;
  for (int r = 0; r < g.nranks(); ++r) {
    const Particles p = make_particles(g, r, 200, 31u);
    std::vector<NodeField> fields(g.nlevels());
    std::vector<NodeField *> targets(g.nlevels());
    for (int lev = 0; lev < g.nlevels(); ++lev) {
      fields[lev].init(g.touch_box(lev, r), md.M);
      targets[lev] = &fields[lev];
    }
    PartialBuilder pb(g, md, ph);
    stray += pb.scatter(p, targets);
  }
  printf("  %d ranks x 200 particles, all levels: %lld strays\n", g.nranks(),
         stray);
  CHECK_TRUE(stray == 0);
}

// The stray counter must fire when it should. Shrink the target box by one
// cell and confirm particles are reported rather than quietly dropped.
void check_stray_counter_fires()
{
  const double L[3] = {1.0, 1.0, 1.0};
  const int base[3] = {4, 4, 4};
  const int procs[3] = {1, 1, 1};
  Geometry g(L, base, 0, procs);
  const Modes md = make_modes(g, 4, 2, 5u);
  const PhaseTables ph(g, md);
  const Particles p = make_particles(g, 0, 2000, 17u);

  Box3 shrunk = g.touch_box(0, 0);
  shrunk.a[0].hi -= 1;                       // drop the last x-slab of cells
  NodeField f;
  f.init(shrunk, md.M);
  std::vector<NodeField *> targets{&f};
  PartialBuilder pb(g, md, ph);
  const long long stray = pb.scatter(p, targets);
  printf("  RED: box shrunk by one cell -> %lld strays reported (of %lld)\n",
         stray, p.n);
  CHECK_TRUE(stray > 0);
  CHECK_TRUE(stray < p.n);
}

// Distinctness and the k=0 convention for the mode set.
void check_modes()
{
  const double L[3] = {1.0, 2.0, 3.0};
  const int base[3] = {1, 1, 1};
  const int procs[3] = {1, 1, 1};
  Geometry g(L, base, 0, procs);
  const Modes md = make_modes(g, 64, 3, 2024u);
  CHECK_TRUE(md.kv(0)[0] == 0.0 && md.kv(0)[1] == 0.0 && md.kv(0)[2] == 0.0);
  int dup = 0;
  for (int a = 0; a < md.M; ++a)
    for (int b = a + 1; b < md.M; ++b)
      if (md.kv(a)[0] == md.kv(b)[0] && md.kv(a)[1] == md.kv(b)[1] &&
          md.kv(a)[2] == md.kv(b)[2])
        ++dup;
  printf("  %d modes, %d duplicates\n", md.M, dup);
  CHECK_TRUE(dup == 0);

  // Same seed must give the same set on every rank, or the whole demo is
  // comparing different quantities.
  const Modes md2 = make_modes(g, 64, 3, 2024u);
  CHECK_TRUE(md.k == md2.k);
}

}  // namespace

int main()
{
  printf("=== M1 particle -> node partials ===\n");
  check_modes();
  check_against_definition();
  check_no_strays_per_rank();
  check_stray_counter_fires();
  REPORT();
}
