// M0 gate: geometry, tree indexing and node ownership.
//
// Serial on purpose -- none of this needs MPI, and the whole point is to pin
// the ownership rule down before any communication plan is derived from it.
// The claim under test is that the per-axis factorized owner equals the
// brute-force argmax over all P ranks of the 3D overlap volume, with the
// lowest Cartesian rank id winning ties.
#include <cstdio>
#include <set>
#include <vector>

#include "../check.h"
#include "upward_geom.h"

using namespace upward;

namespace {

struct Case {
  const char *name;
  int base[3];
  int maxlev;
  int procs[3];
};

// Aligned cases (P divides the cell count at every level) are the ones where
// node and slab boundaries coincide exactly, so they are where a
// floating-point overlap test would go wrong. Non-aligned cases are the plan's
// main regime.
const Case kCases[] = {
    {"aligned 2x2x2",       {1, 1, 1}, 3, {2, 2, 2}},
    {"aligned 4x4x4",       {2, 2, 2}, 2, {4, 4, 4}},
    {"plan base 3^3, 3^3",  {3, 3, 3}, 2, {3, 3, 3}},
    {"nonaligned 5x4x3",    {3, 3, 3}, 2, {5, 4, 3}},
    {"nonaligned 4x5x6",    {3, 3, 3}, 1, {4, 5, 6}},
    {"anisotropic",         {2, 3, 1}, 3, {3, 2, 5}},
    {"more ranks than 1st levels", {1, 1, 1}, 4, {4, 2, 2}},
    {"single rank",         {3, 3, 3}, 2, {1, 1, 1}},
};

void check_case(const Case &c)
{
  const double L[3] = {1.0, 1.0, 1.0};
  Geometry g(L, c.base, c.maxlev, c.procs);
  const int nr = g.nranks();

  // Every node's owner must match the brute-force reference, and must be a
  // rank that actually overlaps the node.
  long long checked = 0;
  for (int lev = 0; lev <= g.maxlev(); ++lev) {
    for (int i = 0; i < g.ncell(lev, 0); ++i)
      for (int j = 0; j < g.ncell(lev, 1); ++j)
        for (int k = 0; k < g.ncell(lev, 2); ++k) {
          const int fast = g.node_owner(lev, i, j, k);
          const int ref = g.node_owner_bruteforce(lev, i, j, k);
          if (fast != ref) {
            printf("FAIL [%s] owner mismatch lev=%d node=(%d,%d,%d) "
                   "factorized=%d bruteforce=%d\n",
                   c.name, lev, i, j, k, fast, ref);
            ++g_failures;
            return;
          }
          const Box3 pb = g.producer_box(lev, i, j, k);
          int oc[3];
          g.rank_coords(fast, oc);
          CHECK_TRUE(pb.contains(oc[0], oc[1], oc[2]));
          ++checked;
        }
  }

  // owned_box must be exactly the preimage of node_owner, so the owned boxes
  // partition every level. Counting both ways catches a box that is too big
  // (would double-own) or too small (would drop nodes).
  for (int lev = 0; lev <= g.maxlev(); ++lev) {
    long long total = 0;
    for (int r = 0; r < nr; ++r) {
      const Box3 ob = g.owned_box(lev, r);
      total += ob.count();
      for (int i = ob.a[0].lo; i < ob.a[0].hi; ++i)
        for (int j = ob.a[1].lo; j < ob.a[1].hi; ++j)
          for (int k = ob.a[2].lo; k < ob.a[2].hi; ++k)
            CHECK_TRUE(g.node_owner(lev, i, j, k) == r);
    }
    if (total != g.nnodes(lev)) {
      printf("FAIL [%s] lev=%d owned boxes cover %lld of %lld nodes\n", c.name,
             lev, total, g.nnodes(lev));
      ++g_failures;
    }
  }

  // touch_box and producer_box must agree with the exact overlap predicate and
  // with each other -- this symmetry is what lets a sender and a receiver
  // derive matching schedules without exchanging anything.
  for (int lev = 0; lev <= g.maxlev(); ++lev) {
    for (int r = 0; r < nr; ++r) {
      int rc[3];
      g.rank_coords(r, rc);
      const Box3 tb = g.touch_box(lev, r);
      for (int i = 0; i < g.ncell(lev, 0); ++i)
        for (int j = 0; j < g.ncell(lev, 1); ++j)
          for (int k = 0; k < g.ncell(lev, 2); ++k) {
            const int idx[3] = {i, j, k};
            bool overlaps = true;
            for (int d = 0; d < 3; ++d)
              if (axis_overlap(idx[d], g.ncell(lev, d), rc[d], g.procs(d)) == 0)
                overlaps = false;
            CHECK_TRUE(tb.contains(i, j, k) == overlaps);
            const Box3 pb = g.producer_box(lev, i, j, k);
            CHECK_TRUE(pb.contains(rc[0], rc[1], rc[2]) == overlaps);
          }
    }
  }

  // Parent/child consistency across every level pair.
  for (int lev = 0; lev < g.maxlev(); ++lev)
    for (int i = 0; i < g.ncell(lev, 0); ++i) {
      for (int bit = 0; bit < 2; ++bit) {
        const int ci = Geometry::child_index(i, bit);
        CHECK_TRUE(ci < g.ncell(lev + 1, 0));
        CHECK_TRUE(Geometry::parent_index(ci) == i);
      }
    }

  printf("  [%s] P=%dx%dx%d levels=0..%d  %lld nodes checked\n", c.name,
         c.procs[0], c.procs[1], c.procs[2], c.maxlev, checked);
}

// A leaf may straddle ranks, and the demo's whole premise is that this is
// allowed. Confirm the configurations actually produce split leaves, otherwise
// the later milestones would be testing nothing.
//
// A leaf is split on axis d only when P[d] does not divide n_L[d]. So
// P=5x4x3 against a 12^3 leaf grid cuts on x alone (4 and 3 both divide 12)
// and tops out at 2 producers -- fine as an alignment-sensitivity case, but it
// never exercises the 4- and 8-way splits the plan asks for. P=5x5x5 against
// 12^3 cuts on all three axes and reaches 8. Both are pinned here so M6 can
// pick a config knowing which split multiplicities it actually covers.
int split_leaf_hist(const Geometry &g, const char *label, int hist[9])
{
  const int lev = g.maxlev();
  for (int n = 0; n < 9; ++n) hist[n] = 0;
  int maxprod = 0;
  for (int i = 0; i < g.ncell(lev, 0); ++i)
    for (int j = 0; j < g.ncell(lev, 1); ++j)
      for (int k = 0; k < g.ncell(lev, 2); ++k) {
        const Box3 pb = g.producer_box(lev, i, j, k);
        const int np = (int)pb.count();
        if (np > maxprod) maxprod = np;
        if (np < 9) ++hist[np];
      }
  printf("  %s: ", label);
  for (int n = 1; n < 9; ++n)
    if (hist[n]) printf("%dp:%d  ", n, hist[n]);
  printf("max=%d\n", maxprod);
  return maxprod;
}

void check_split_leaves_exist()
{
  const double L[3] = {1.0, 1.0, 1.0};
  const int base[3] = {3, 3, 3};
  int hist[9];

  const int pa[3] = {5, 4, 3};
  Geometry ga(L, base, 2, pa);
  const int maxa = split_leaf_hist(ga, "12^3 leaves, P=5x4x3", hist);
  CHECK_TRUE(hist[1] > 0);            // some leaves interior to one rank
  CHECK_TRUE(maxa == 2);              // x-axis cuts only

  const int pb[3] = {5, 5, 5};
  Geometry gb(L, base, 2, pb);
  int hb[9];
  const int maxb = split_leaf_hist(gb, "12^3 leaves, P=5x5x5", hb);
  CHECK_TRUE(hb[1] > 0);
  CHECK_TRUE(hb[2] > 0);
  CHECK_TRUE(hb[4] > 0);
  CHECK_TRUE(maxb == 8);              // all three axes cut -> 8-way split leaves
  CHECK_TRUE(hb[8] > 0);

  // Aligned control: no leaf may be split at all.
  const int pc[3] = {4, 4, 4};
  Geometry gc(L, base, 2, pc);
  int hc[9];
  const int maxc = split_leaf_hist(gc, "12^3 leaves, P=4x4x4 (aligned)", hc);
  CHECK_TRUE(maxc == 1);
}

// The particle->cell map must land inside the rank's touch_box for every
// coordinate inside that rank's subdomain, at every level. This is the
// assumption the static leaf schedule rests on: if it ever fails, a producer
// holds a partial for a cell it never advertised and the contribution is
// silently dropped.
//
// The interesting samples are the ones an ulp away from a face. Doing the
// mapping in physical units (u = x/L against boundary L*i/n) fails exactly
// there -- the extra rounding pushes a point just below the top face into the
// next cell -- which is why cell_of works in normalized units.
void check_particle_mapping()
{
  struct MapCase {
    const char *name;
    double L[3];
    int base[3];
    int maxlev;
    int procs[3];
  };
  const MapCase cases[] = {
      {"unit box, 5x4x3",      {1.0, 1.0, 1.0}, {3, 3, 3}, 2, {5, 4, 3}},
      {"anisotropic L, 5x4x3", {2.0, 3.0, 5.0}, {3, 3, 3}, 2, {5, 4, 3}},
      {"aligned 4x4x4",        {1.0, 1.0, 1.0}, {2, 2, 2}, 3, {4, 4, 4}},
      {"prime-ish 7x3x5",      {7.0, 1.5, 0.3}, {1, 2, 3}, 3, {7, 3, 5}},
  };

  long long samples = 0;
  for (const MapCase &mc : cases) {
    Geometry g(mc.L, mc.base, mc.maxlev, mc.procs);
    for (int r = 0; r < g.nranks(); ++r) {
      double lo[3], hi[3];
      g.subdomain_u(r, lo, hi);
      for (int lev = 0; lev <= g.maxlev(); ++lev) {
        const Box3 tb = g.touch_box(lev, r);
        // Per axis: the low face exactly, one ulp above it, points spread
        // across the slab, one ulp below the high face, and every internal
        // cell boundary of this level that falls in the slab (exactly, and one
        // ulp either side).
        std::vector<double> su[3];
        for (int d = 0; d < 3; ++d) {
          su[d].push_back(lo[d]);
          su[d].push_back(std::nextafter(lo[d], 1.0));
          su[d].push_back(std::nextafter(hi[d], 0.0));
          for (int t = 1; t < 5; ++t)
            su[d].push_back(lo[d] + (hi[d] - lo[d]) * t / 5.0);
          for (int i = 0; i <= g.ncell(lev, d); ++i) {
            const double b = g.cell_bound_u(lev, d, i);
            if (b >= lo[d] && b < hi[d]) {
              su[d].push_back(b);
              su[d].push_back(std::nextafter(b, 1.0));
              const double bm = std::nextafter(b, 0.0);
              if (bm >= lo[d]) su[d].push_back(bm);
            }
          }
        }
        for (double ux : su[0])
          for (double uy : su[1])
            for (double uz : su[2]) {
              const double u[3] = {ux, uy, uz};
              int idx[3];
              for (int d = 0; d < 3; ++d) idx[d] = g.cell_of(lev, d, u[d]);
              if (!tb.contains(idx[0], idx[1], idx[2])) {
                printf("FAIL [%s] r=%d lev=%d u=(%.17g,%.17g,%.17g) "
                       "cell=(%d,%d,%d) outside touch_box "
                       "[%d,%d)x[%d,%d)x[%d,%d)\n",
                       mc.name, r, lev, ux, uy, uz, idx[0], idx[1], idx[2],
                       tb.a[0].lo, tb.a[0].hi, tb.a[1].lo, tb.a[1].hi,
                       tb.a[2].lo, tb.a[2].hi);
                ++g_failures;
                return;
              }
              // The cell must genuinely contain u.
              for (int d = 0; d < 3; ++d) {
                CHECK_TRUE(u[d] >= g.cell_bound_u(lev, d, idx[d]));
                CHECK_TRUE(idx[d] == g.ncell(lev, d) - 1 ||
                           u[d] < g.cell_bound_u(lev, d, idx[d] + 1));
              }
              ++samples;
            }
      }
    }
    printf("  [%s] particle->cell inside touch_box, all levels, %d ranks\n",
           mc.name, g.nranks());
  }
  printf("  %lld boundary-heavy samples checked\n", samples);
}

// Plan section 9 asks for coverage of "parent owner different from all child
// owners" -- a parent assembled entirely from the wire, with no local
// contribution. Locate the cheapest configuration that produces one, so M6
// can actually exercise the case instead of reporting zero and passing.
//
// The question is 1D. In 3D a parent A owned by (px,py,pz) has a locally owned
// child iff on each axis independently the parent's axis-owner is one of its
// two children's axis-owners, because ownership factorizes and the children
// are the product of the per-axis child pairs. So sweeping (n_parent, P) in 1D
// decides it for every grid and every rank count in range.
//
// It happens when the slabs are narrow relative to the parent: the middle
// slab can take the parent on total overlap while an outer slab wins each
// half. The smallest instance is n_parent=3, P=7 -- reachable in 3D with a
// 7x1x1 grid over a base-3 axis, i.e. seven ranks.
void check_parent_orphan_reachability()
{
  const double L[3] = {1.0, 1.0, 1.0};
  long long triples = 0;
  int orphans = 0;
  int min_ranks = 1 << 30, min_n = 0, min_P = 0;
  for (int np = 1; np <= 40; ++np) {
    for (int P = 1; P <= 40; ++P) {
      const int base[3] = {np, 1, 1};
      const int procs[3] = {P, 1, 1};
      Geometry g(L, base, 1, procs);
      for (int i = 0; i < np; ++i) {
        const int po = g.axis_owner(0, 0, i);
        const int c0 = g.axis_owner(1, 0, 2 * i);
        const int c1 = g.axis_owner(1, 0, 2 * i + 1);
        if (po != c0 && po != c1) {
          ++orphans;
          if (P < min_ranks) {
            min_ranks = P;
            min_n = np;
            min_P = P;
          }
        }
        ++triples;
      }
    }
  }
  printf("  parent-orphan sweep (n<=40, P<=40): %d of %lld axis triples have "
         "no locally owned child; cheapest is n_parent=%d P=%d (%d ranks as "
         "%dx1x1)\n",
         orphans, triples, min_n, min_P, min_P, min_P);
  CHECK_TRUE(orphans > 0);          // the case is real; M6 must cover it
  CHECK_TRUE(min_n == 3 && min_P == 7);
}

}  // namespace

int main()
{
  printf("=== M0 geometry / ownership ===\n");
  for (const Case &c : kCases) check_case(c);
  check_split_leaves_exist();
  check_parent_orphan_reachability();
  check_particle_mapping();
  REPORT();
}
