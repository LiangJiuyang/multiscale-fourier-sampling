// T0 gate: shared tree geometry (specs/2026-08-07-tree-nearfield-mpi, Task 0).
//
// Two claims, over a large batch of random geometries plus the demo's own
// hand-picked cases:
//
//   (a) LAMMPS_NS::RbdmkTreeGeom (src/KSPACE/rbdmk_treegeom.{h,cpp}) is
//       internally consistent: the factorized owner agrees with a brute-force
//       reference, owned boxes exactly partition every level, touch_box and
//       producer_box agree with each other and with the exact overlap
//       predicate, parent/child indices round-trip, node ids are bijective,
//       and cell_of lands every normalized coordinate -- including every
//       internal cell boundary +/- 1 ulp -- inside the advertised touch_box.
//       This is the same claim test/rbdmk/upward/test_upward_geom.cpp (M0)
//       makes about the demo's Geometry, ported to the shared class and
//       driven by randomized geometries instead of a fixed case table.
//
//   (b) RbdmkTreeGeom's arithmetic matches a FROZEN, INDEPENDENT copy of the
//       pre-refactor demo owner/box code (RefGeometry, defined below,
//       sharing no code with rbdmk_treegeom.{h,cpp}) exactly, on every
//       node/rank quantity the two share. Since Task 0 step 6 also refactored
//       upward::Geometry to delegate straight into RbdmkTreeGeom, comparing
//       against upward::Geometry itself (kept below as a secondary check)
//       would only prove the adapter forwards its constructor arguments --
//       both sides would run the identical code, so it could never catch an
//       arithmetic regression. RefGeometry is what makes this an actual
//       cross-check rather than a tautology.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include "check.h"
#include "rbdmk_treegeom.h"
#include "upward/upward_geom.h"

using LAMMPS_NS::RbdmkTreeBox;
using LAMMPS_NS::RbdmkTreeGeom;
using LAMMPS_NS::RbdmkTreeRange;
using LAMMPS_NS::RbdmkWrapSet;
using LAMMPS_NS::rbdmk_wrap_intersect_range;
using LAMMPS_NS::rbdmk_wrap_range;

namespace {

// (double)i/n boundary of cell i in a uniform n-way split of [0,1) -- the same
// formula RbdmkTreeGeom::cell_bound_u uses internally (private there; trivial
// enough to inline here rather than exposing it just for the test).
double cell_bound_u(int n, int i) { return (double) i / n; }

struct RandGeom {
  int nroot[3];
  int nlev;
  int procgrid[3];
};

RandGeom gen_rand_geom(std::mt19937 &rng) {
  std::uniform_int_distribution<int> droot(3, 7);
  std::uniform_int_distribution<int> dlev(1, 4);
  std::uniform_int_distribution<int> dproc(1, 6);    // includes degenerate (1) axes
  RandGeom g;
  for (int d = 0; d < 3; ++d) g.nroot[d] = droot(rng);
  g.nlev = dlev(rng);
  for (int d = 0; d < 3; ++d) g.procgrid[d] = dproc(rng);
  return g;
}

// ---- (a) RbdmkTreeGeom self-consistency -----------------------------------

void check_ownership_and_boxes(const RandGeom &rg, long long &checked) {
  RbdmkTreeGeom g;
  g.init(rg.nroot, rg.nlev, rg.procgrid);
  const int nr = g.nranks();

  for (int l = 0; l < g.nlev(); ++l) {
    // Owner must match the brute-force reference and lie in the node's own
    // producer_box.
    for (int i = 0; i < g.ncell(l, 0); ++i)
      for (int j = 0; j < g.ncell(l, 1); ++j)
        for (int k = 0; k < g.ncell(l, 2); ++k) {
          const int fast = g.node_owner_cart(l, i, j, k);
          const int ref = g.node_owner_bruteforce(l, i, j, k);
          if (fast != ref) {
            printf("FAIL nroot=(%d,%d,%d) nlev=%d P=(%d,%d,%d) l=%d node=(%d,%d,%d) "
                   "factorized=%d bruteforce=%d\n",
                   rg.nroot[0], rg.nroot[1], rg.nroot[2], rg.nlev, rg.procgrid[0],
                   rg.procgrid[1], rg.procgrid[2], l, i, j, k, fast, ref);
            ++g_failures;
            return;
          }
          const RbdmkTreeBox pb = g.producer_box(l, i, j, k);
          int oc[3];
          g.rank_coords(fast, oc);
          CHECK_TRUE(pb.contains(oc[0], oc[1], oc[2]));
          ++checked;
        }

    // owned_box must be exactly the preimage of node_owner_cart: partitions
    // the level, counted both ways so a too-big box (double-owns) and a
    // too-small box (drops nodes) both fail.
    long long total = 0;
    for (int r = 0; r < nr; ++r) {
      const RbdmkTreeBox ob = g.owned_box(l, r);
      total += ob.count();
      for (int i = ob.a[0].lo; i < ob.a[0].hi; ++i)
        for (int j = ob.a[1].lo; j < ob.a[1].hi; ++j)
          for (int k = ob.a[2].lo; k < ob.a[2].hi; ++k)
            CHECK_TRUE(g.node_owner_cart(l, i, j, k) == r);
    }
    CHECK_TRUE(total == g.nnodes(l));

    // touch_box <-> producer_box symmetry against the exact overlap
    // predicate: a rank's touch_box contains node (i,j,k) iff that node's
    // producer_box contains the rank's coordinates iff every axis has
    // positive rbdmk_axis_overlap.
    for (int r = 0; r < nr; ++r) {
      int rc[3];
      g.rank_coords(r, rc);
      const RbdmkTreeBox tb = g.touch_box(l, r);
      for (int i = 0; i < g.ncell(l, 0); ++i)
        for (int j = 0; j < g.ncell(l, 1); ++j)
          for (int k = 0; k < g.ncell(l, 2); ++k) {
            const int idx[3] = {i, j, k};
            bool overlaps = true;
            for (int d = 0; d < 3; ++d)
              if (LAMMPS_NS::rbdmk_axis_overlap(idx[d], g.ncell(l, d), rc[d], g.procs(d)) == 0)
                overlaps = false;
            CHECK_TRUE(tb.contains(i, j, k) == overlaps);
            const RbdmkTreeBox pb = g.producer_box(l, i, j, k);
            CHECK_TRUE(pb.contains(rc[0], rc[1], rc[2]) == overlaps);
          }
    }

    // node_id bijectivity: every node at this level gets a distinct id in
    // [0,nnodes(l)) -- and node_coords is its exact inverse. The inverse used to
    // be hand-rolled at each call site (the comm layer's leaf_coords, the gates'
    // own copies); it is a shared method now, so the round trip is checked once
    // here for every level of every random geometry, INCLUDING the non-cubic ones
    // where swapping the x and z divisions would still produce ids in range.
    std::set<long long> ids;
    for (int i = 0; i < g.ncell(l, 0); ++i)
      for (int j = 0; j < g.ncell(l, 1); ++j)
        for (int k = 0; k < g.ncell(l, 2); ++k) {
          const long long id = g.node_id(l, i, j, k);
          CHECK_TRUE(id >= 0 && id < g.nnodes(l));
          ids.insert(id);
          int c[3] = {-1, -1, -1};
          g.node_coords(l, id, c);
          CHECK_TRUE(c[0] == i && c[1] == j && c[2] == k);
        }
    CHECK_TRUE((long long) ids.size() == g.nnodes(l));
  }

  // Parent/child round-trip across every level pair.
  for (int l = 0; l < g.maxlev(); ++l)
    for (int d = 0; d < 3; ++d)
      for (int i = 0; i < g.ncell(l, d); ++i)
        for (int bit = 0; bit < 2; ++bit) {
          const int ci = RbdmkTreeGeom::child_index(i, bit);
          CHECK_TRUE(ci < g.ncell(l + 1, d));
          CHECK_TRUE(RbdmkTreeGeom::parent_index(ci) == i);
        }
}

// rbdmk_box_intersect / rbdmk_parent_box: exercised against the same random
// geometries, checked against touch_box/owned_box pairs which are boxes the
// geometry itself produces.
void check_box_helpers(const RandGeom &rg) {
  RbdmkTreeGeom g;
  g.init(rg.nroot, rg.nlev, rg.procgrid);
  for (int l = 0; l + 1 < g.nlev(); ++l) {
    for (int r = 0; r < g.nranks(); ++r) {
      const RbdmkTreeBox child_owned = g.owned_box(l + 1, r);
      if (child_owned.empty()) continue;
      const RbdmkTreeBox pb = rbdmk_parent_box(child_owned);
      // Every child's parent must lie in pb, by construction.
      for (int i = child_owned.a[0].lo; i < child_owned.a[0].hi; ++i)
        for (int j = child_owned.a[1].lo; j < child_owned.a[1].hi; ++j)
          for (int k = child_owned.a[2].lo; k < child_owned.a[2].hi; ++k) {
            const int pi = RbdmkTreeGeom::parent_index(i);
            const int pj = RbdmkTreeGeom::parent_index(j);
            const int pk = RbdmkTreeGeom::parent_index(k);
            CHECK_TRUE(pb.contains(pi, pj, pk));
          }
      // pb must not be looser than necessary: every one of its cells' full
      // child pairs on every axis must intersect child_owned's range on that
      // axis (else pb would contain a parent with no child in child_owned).
      for (int d = 0; d < 3; ++d) {
        for (int pi = pb.a[d].lo; pi < pb.a[d].hi; ++pi) {
          const bool c0 = child_owned.a[d].contains(RbdmkTreeGeom::child_index(pi, 0));
          const bool c1 = child_owned.a[d].contains(RbdmkTreeGeom::child_index(pi, 1));
          CHECK_TRUE(c0 || c1);
        }
      }
    }

    // rbdmk_box_intersect: touch_box of two different ranks intersected must
    // equal the box of nodes that appear in BOTH (checked by brute force over
    // a bounded range, since touch_box's own extent already bounds it).
    if (g.nranks() >= 2) {
      const RbdmkTreeBox ta = g.touch_box(l, 0);
      const RbdmkTreeBox tb = g.touch_box(l, g.nranks() - 1);
      const RbdmkTreeBox inter = rbdmk_box_intersect(ta, tb);
      for (int d = 0; d < 3; ++d) {
        CHECK_TRUE(inter.a[d].lo == std::max(ta.a[d].lo, tb.a[d].lo));
        CHECK_TRUE(inter.a[d].hi == std::min(ta.a[d].hi, tb.a[d].hi));
      }
    }
  }
}

// Port of the demo's check_particle_mapping (test_upward_geom.cpp), driven
// directly against RbdmkTreeGeom::cell_of instead of through the demo's
// physical-unit wrapper. Boundary-heavy samples: exact boundary, +/- 1 ulp,
// quarter points, all in normalized [0,1) coordinates.
void check_cell_of(const RandGeom &rg, long long &samples) {
  RbdmkTreeGeom g;
  g.init(rg.nroot, rg.nlev, rg.procgrid);

  for (int r = 0; r < g.nranks(); ++r) {
    int c[3];
    g.rank_coords(r, c);
    double lo[3], hi[3];
    for (int d = 0; d < 3; ++d) {
      lo[d] = (double) c[d] / g.procs(d);
      hi[d] = (double) (c[d] + 1) / g.procs(d);
    }
    for (int l = 0; l < g.nlev(); ++l) {
      const RbdmkTreeBox tb = g.touch_box(l, r);
      std::vector<double> su[3];
      for (int d = 0; d < 3; ++d) {
        su[d].push_back(lo[d]);
        su[d].push_back(std::nextafter(lo[d], 1.0));
        su[d].push_back(std::nextafter(hi[d], 0.0));
        for (int t = 1; t < 5; ++t) su[d].push_back(lo[d] + (hi[d] - lo[d]) * t / 5.0);
        for (int i = 0; i <= g.ncell(l, d); ++i) {
          const double b = cell_bound_u(g.ncell(l, d), i);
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
            for (int d = 0; d < 3; ++d) idx[d] = g.cell_of(l, d, u[d]);
            if (!tb.contains(idx[0], idx[1], idx[2])) {
              printf("FAIL cell_of nroot=(%d,%d,%d) P=(%d,%d,%d) r=%d l=%d "
                     "u=(%.17g,%.17g,%.17g) cell=(%d,%d,%d) outside touch_box\n",
                     rg.nroot[0], rg.nroot[1], rg.nroot[2], rg.procgrid[0], rg.procgrid[1],
                     rg.procgrid[2], r, l, ux, uy, uz, idx[0], idx[1], idx[2]);
              ++g_failures;
              return;
            }
            for (int d = 0; d < 3; ++d) {
              CHECK_TRUE(u[d] >= cell_bound_u(g.ncell(l, d), idx[d]));
              CHECK_TRUE(idx[d] == g.ncell(l, d) - 1 ||
                         u[d] < cell_bound_u(g.ncell(l, d), idx[d] + 1));
            }
            ++samples;
          }
    }
  }
}

// RbdmkNodeField: init sizes the buffer to 2*width*box.count() doubles, zero()
// clears it, and at(i,j,k) gives every node in the box a distinct, correctly
// sized (2*width doubles) slot with no aliasing between nodes -- the demo's
// NodeField property this double-interleaved variant must preserve, since
// Task 2's comm layer will pack/unpack directly through at().
void check_node_field(const RandGeom &rg) {
  RbdmkTreeGeom g;
  g.init(rg.nroot, rg.nlev, rg.procgrid);

  for (int l = 0; l < g.nlev(); ++l) {
    for (int r = 0; r < g.nranks(); ++r) {
      const RbdmkTreeBox box = g.touch_box(l, r);
      if (box.empty()) continue;
      const int width = 3;

      LAMMPS_NS::RbdmkNodeField f;
      f.init(box, width);
      CHECK_TRUE((long long) f.c.size() == 2LL * width * box.count());
      // zero() must actually zero, not just size, the buffer.
      for (double v : f.c) CHECK_TRUE(v == 0.0);

      // Write a value derived from (i,j,k) into every node's slots, then
      // confirm every node reads back exactly what was written and that no
      // two distinct nodes ever collide on a slot (every written slot is
      // read back unchanged by a later write to a different node).
      for (int i = box.a[0].lo; i < box.a[0].hi; ++i)
        for (int j = box.a[1].lo; j < box.a[1].hi; ++j)
          for (int k = box.a[2].lo; k < box.a[2].hi; ++k) {
            double *p = f.at(i, j, k);
            for (int s = 0; s < 2 * width; ++s) p[s] = 1000.0 * i + 10.0 * j + k + 0.01 * s;
          }
      for (int i = box.a[0].lo; i < box.a[0].hi; ++i)
        for (int j = box.a[1].lo; j < box.a[1].hi; ++j)
          for (int k = box.a[2].lo; k < box.a[2].hi; ++k) {
            const double *p = f.at(i, j, k);
            for (int s = 0; s < 2 * width; ++s)
              CHECK_CLOSE(p[s], 1000.0 * i + 10.0 * j + k + 0.01 * s, 1e-12);
          }

      f.zero();
      for (double v : f.c) CHECK_TRUE(v == 0.0);
    }
  }
}

// ---- (b) demo Geometry <-> RbdmkTreeGeom equivalence ----------------------
//
// FROZEN REFERENCE COPY -- DO NOT "CLEAN UP" TO DELEGATE TO RbdmkTreeGeom.
//
// This is the pre-refactor upward::Geometry owner/box arithmetic (the code
// that lived in test/rbdmk/upward/upward_geom.{h,cpp} before Task 0 step 6
// made that class delegate to LAMMPS_NS::RbdmkTreeGeom), copied here
// verbatim and renamed so it has NO dependency on rbdmk_treegeom.{h,cpp}: no
// shared axis_overlap, no shared owner scan, no shared box formulas. Its
// entire purpose is to be a SECOND, INDEPENDENT implementation of the same
// arithmetic, so that comparing it against RbdmkTreeGeom is a real
// arithmetic cross-check rather than the wrapper calling back into the very
// code it is supposed to validate (which is all a comparison against
// upward::Geometry itself proves, now that upward::Geometry is a thin
// adapter over RbdmkTreeGeom). See check_demo_equivalence_independent below
// for the actual T0 gate; check_demo_equivalence (further down) is kept too,
// but only tests that the adapter forwards correctly -- it is NOT
// independent evidence.
//
// RefRange/RefBox3 are plain local structs (NOT aliases of
// RbdmkTreeRange/RbdmkTreeBox, unlike upward::Range/Box3) -- using the shared
// types here would silently reintroduce a dependency on rbdmk_treegeom.h's
// definitions and undermine the independence this class exists for.
struct RefRange {
  int lo = 0, hi = 0;
  int extent() const { return hi > lo ? hi - lo : 0; }
};
struct RefBox3 {
  RefRange a[3];
};

class RefGeometry {
 public:
  RefGeometry(const int base[3], int maxlev, const int procs[3]) : maxlev_(maxlev) {
    for (int d = 0; d < 3; ++d) {
      n0_[d] = base[d];
      P_[d] = procs[d];
    }

    axis_owner_.resize(3 * (maxlev_ + 1));
    owned_range_.resize(3 * (maxlev_ + 1));

    for (int lev = 0; lev <= maxlev_; ++lev) {
      for (int d = 0; d < 3; ++d) {
        const long long n = ncell(lev, d);
        const long long P = P_[d];
        std::vector<int> &own = axis_owner_[lev * 3 + d];
        own.resize((size_t) n);

        for (long long i = 0; i < n; ++i) {
          long long pLo = (i * P) / n;
          long long pHi = ((i + 1) * P + n - 1) / n;    // ceil
          if (pLo < 0) pLo = 0;
          if (pHi > P) pHi = P;
          long long best = -1;
          int arg = (int) pLo;
          for (long long p = pLo; p < pHi; ++p) {
            const long long ov = ref_axis_overlap(i, n, p, P);
            if (ov > best) {    // strict: lowest p wins ties
              best = ov;
              arg = (int) p;
            }
          }
          own[(size_t) i] = arg;
        }

        // own[] is monotone non-decreasing, so each slab's owned cells form
        // one contiguous range. Build it by a single sweep.
        std::vector<RefRange> &orange = owned_range_[lev * 3 + d];
        orange.assign((size_t) P_[d], RefRange{0, 0});
        for (long long i = 0; i < n; ++i) {
          const int p = own[(size_t) i];
          if (orange[(size_t) p].extent() == 0) {
            orange[(size_t) p].lo = (int) i;
            orange[(size_t) p].hi = (int) i + 1;
          } else {
            orange[(size_t) p].hi = (int) i + 1;
          }
        }
      }
    }
  }

  int maxlev() const { return maxlev_; }
  int nlevels() const { return maxlev_ + 1; }
  int nranks() const { return P_[0] * P_[1] * P_[2]; }
  int ncell(int lev, int d) const { return n0_[d] << lev; }
  long long node_id(int lev, int i, int j, int k) const {
    return ((long long) i * ncell(lev, 1) + j) * ncell(lev, 2) + k;
  }
  static int parent_index(int i) { return i >> 1; }
  static int child_index(int i, int bit) { return 2 * i + bit; }
  int rank_id(int px, int py, int pz) const { return (px * P_[1] + py) * P_[2] + pz; }
  void rank_coords(int r, int c[3]) const {
    c[2] = r % P_[2];
    c[1] = (r / P_[2]) % P_[1];
    c[0] = r / (P_[2] * P_[1]);
  }
  int axis_owner(int lev, int d, int i) const { return axis_owner_[lev * 3 + d][(size_t) i]; }
  int node_owner(int lev, int i, int j, int k) const {
    return rank_id(axis_owner(lev, 0, i), axis_owner(lev, 1, j), axis_owner(lev, 2, k));
  }
  RefBox3 owned_box(int lev, int r) const {
    int c[3];
    rank_coords(r, c);
    RefBox3 b;
    for (int d = 0; d < 3; ++d) b.a[d] = owned_range_[lev * 3 + d][(size_t) c[d]];
    return b;
  }

 private:
  // Exact copy of the pre-refactor upward::axis_overlap / the shared
  // rbdmk_axis_overlap -- independently re-typed from the same formula, not
  // called through either, so a regression in the shared inline would show
  // up here as a genuine disagreement rather than being invisible.
  static long long ref_axis_overlap(long long i, long long n, long long p, long long P) {
    const long long lo = std::max(i * P, p * n);
    const long long hi = std::min((i + 1) * P, (p + 1) * n);
    return hi > lo ? hi - lo : 0;
  }

  int n0_[3] = {0, 0, 0};
  int maxlev_ = 0;
  int P_[3] = {0, 0, 0};
  std::vector<std::vector<int>> axis_owner_;
  std::vector<std::vector<RefRange>> owned_range_;
};

// The actual T0 demo-equivalence gate: RbdmkTreeGeom vs the frozen,
// independent RefGeometry above -- node_id, owner, owned_box, parent/child
// and level count, over the same random geometries check_demo_equivalence
// uses. A regression in RbdmkTreeGeom's arithmetic (as opposed to a
// constructor-argument-forwarding bug in the demo adapter) can only be
// caught here, since RefGeometry shares no code with rbdmk_treegeom.{h,cpp}.
void check_demo_equivalence_independent(const RandGeom &rg) {
  RbdmkTreeGeom shared;
  shared.init(rg.nroot, rg.nlev, rg.procgrid);

  RefGeometry ref(rg.nroot, rg.nlev - 1, rg.procgrid);

  CHECK_TRUE(ref.nlevels() == shared.nlev());
  CHECK_TRUE(ref.maxlev() == shared.maxlev());
  CHECK_TRUE(ref.nranks() == shared.nranks());

  for (int l = 0; l < shared.nlev(); ++l) {
    CHECK_TRUE(ref.ncell(l, 0) == shared.ncell(l, 0));
    CHECK_TRUE(ref.ncell(l, 1) == shared.ncell(l, 1));
    CHECK_TRUE(ref.ncell(l, 2) == shared.ncell(l, 2));

    for (int i = 0; i < shared.ncell(l, 0); ++i)
      for (int j = 0; j < shared.ncell(l, 1); ++j)
        for (int k = 0; k < shared.ncell(l, 2); ++k) {
          CHECK_TRUE(ref.node_id(l, i, j, k) == shared.node_id(l, i, j, k));
          CHECK_TRUE(ref.node_owner(l, i, j, k) == shared.node_owner_cart(l, i, j, k));
        }

    for (int r = 0; r < shared.nranks(); ++r) {
      const RefBox3 rob = ref.owned_box(l, r);
      const RbdmkTreeBox sob = shared.owned_box(l, r);
      for (int d = 0; d < 3; ++d) {
        CHECK_TRUE(rob.a[d].lo == sob.a[d].lo);
        CHECK_TRUE(rob.a[d].hi == sob.a[d].hi);
      }
    }

    if (l + 1 < shared.nlev()) {
      for (int i = 0; i < shared.ncell(l, 0); ++i)
        for (int bit = 0; bit < 2; ++bit) {
          CHECK_TRUE(RefGeometry::child_index(i, bit) == RbdmkTreeGeom::child_index(i, bit));
          CHECK_TRUE(RefGeometry::parent_index(i) == RbdmkTreeGeom::parent_index(i));
        }
    }
  }
}

// Adapter-only check: upward::Geometry now delegates straight into
// RbdmkTreeGeom (Task 0 step 6), so agreement here only proves the demo's
// constructor forwards its arguments correctly -- it is NOT an independent
// arithmetic check (both sides run the identical code). Kept because it
// does test the adapter itself; check_demo_equivalence_independent above
// (against the frozen RefGeometry) is the real T0 gate.
void check_demo_equivalence(const RandGeom &rg) {
  RbdmkTreeGeom shared;
  shared.init(rg.nroot, rg.nlev, rg.procgrid);

  const double L[3] = {1.0, 1.0, 1.0};
  upward::Geometry demo(L, rg.nroot, rg.nlev - 1, rg.procgrid);

  CHECK_TRUE(demo.nlevels() == shared.nlev());
  CHECK_TRUE(demo.maxlev() == shared.maxlev());
  CHECK_TRUE(demo.nranks() == shared.nranks());

  for (int l = 0; l < shared.nlev(); ++l) {
    CHECK_TRUE(demo.ncell(l, 0) == shared.ncell(l, 0));
    CHECK_TRUE(demo.ncell(l, 1) == shared.ncell(l, 1));
    CHECK_TRUE(demo.ncell(l, 2) == shared.ncell(l, 2));

    for (int i = 0; i < shared.ncell(l, 0); ++i)
      for (int j = 0; j < shared.ncell(l, 1); ++j)
        for (int k = 0; k < shared.ncell(l, 2); ++k) {
          CHECK_TRUE(demo.node_id(l, i, j, k) == shared.node_id(l, i, j, k));
          CHECK_TRUE(demo.node_owner(l, i, j, k) == shared.node_owner_cart(l, i, j, k));
        }

    for (int r = 0; r < shared.nranks(); ++r) {
      const upward::Box3 dob = demo.owned_box(l, r);
      const RbdmkTreeBox sob = shared.owned_box(l, r);
      for (int d = 0; d < 3; ++d) {
        CHECK_TRUE(dob.a[d].lo == sob.a[d].lo);
        CHECK_TRUE(dob.a[d].hi == sob.a[d].hi);
      }
    }

    if (l + 1 < shared.nlev()) {
      for (int i = 0; i < shared.ncell(l, 0); ++i)
        for (int bit = 0; bit < 2; ++bit) {
          CHECK_TRUE(upward::Geometry::child_index(i, bit) ==
                     RbdmkTreeGeom::child_index(i, bit));
          CHECK_TRUE(upward::Geometry::parent_index(i) == RbdmkTreeGeom::parent_index(i));
        }
    }
  }
}

// ---- (c) rbdmk_wrap_range / rbdmk_wrap_intersect_range --------------------
//
// WHY A DEDICATED SWEEP. The wrapped-interval primitive is the representation
// [F2] every producer region and every send/recv schedule is expressed in, but
// the schedules only ever call it with lo >= -n and hi <= 2n, and they never read
// the full_axis flag at all. So driving it only through Task 2's MPI gate leaves
// its whole stated contract -- canonicalization of extent >= n to exactly one
// [0,n) interval, the flag, and any lo far below -n -- untested. This is that
// contract, checked against a brute-force wrapped-membership reference.
//
// The reference is deliberately dumb: enumerate every raw index j in [lo,hi),
// reduce it to w = ((j % n) + n) % n, and require the set produced that way to be
// EXACTLY the set the interval representation claims -- membership in both
// directions, over a sweep of raw indices wider than [lo,hi) so that "nothing
// else is in there" is also checked.

// Brute-force canonical membership set of the wrapped range [lo,hi) over [0,n).
std::vector<char> wrap_ref(long long lo, long long hi, int n) {
  std::vector<char> in((size_t) n, 0);
  for (long long j = lo; j < hi; ++j) {
    long long w = j % (long long) n;
    if (w < 0) w += n;
    in[(size_t) w] = 1;
  }
  return in;
}

void check_wrap_set(long long lo, long long hi, int n) {
  const RbdmkWrapSet w = rbdmk_wrap_range(lo, hi, n);
  const std::vector<char> ref = wrap_ref(lo, hi, n);

  int ref_count = 0;
  for (int i = 0; i < n; ++i) ref_count += ref[(size_t) i] ? 1 : 0;

  // ---- structural canonicality ----
  CHECK_TRUE(w.niv >= 0 && w.niv <= 2);
  for (int k = 0; k < w.niv; ++k) {
    CHECK_TRUE(w.iv[k].lo >= 0 && w.iv[k].hi <= n);    // canonical: inside [0,n)
    CHECK_TRUE(w.iv[k].hi > w.iv[k].lo);               // no empty interval stored
  }
  // Ascending, disjoint AND separated: two intervals that merely touched would
  // not be canonical, they would be a single interval.
  if (w.niv == 2) CHECK_TRUE(w.iv[0].hi < w.iv[1].lo);
  CHECK_TRUE(w.count() == ref_count);
  CHECK_TRUE(w.empty() == (ref_count == 0));

  // ---- the full-axis contract: extent >= n canonicalizes to ONE [0,n) ----
  const bool want_full = (hi > lo) && (hi - lo >= (long long) n);
  CHECK_TRUE(w.full_axis == want_full);
  if (want_full) {
    CHECK_TRUE(w.niv == 1);
    CHECK_TRUE(w.iv[0].lo == 0 && w.iv[0].hi == n);
    CHECK_TRUE(w.count() == n);
  }
  if (hi <= lo) CHECK_TRUE(w.niv == 0 && !w.full_axis);
  // A proper (non-full) range must not claim the flag even if it happens to
  // cover every cell -- it cannot, since extent < n, but assert the link.
  if (!want_full && hi > lo) CHECK_TRUE(w.count() == (int) (hi - lo));

  // ---- membership, both directions, over a wider sweep than [lo,hi) ----
  for (int i = -2; i < n + 2; ++i) {
    const bool inside = (i >= 0 && i < n) && ref[(size_t) i] != 0;
    CHECK_TRUE(w.contains(i) == inside);
  }

  // ---- intersection with a plain range agrees with the reference ----
  for (int rlo = 0; rlo <= n; ++rlo)
    for (int rhi = rlo; rhi <= n; ++rhi) {
      const RbdmkTreeRange r{rlo, rhi};
      const RbdmkWrapSet x = rbdmk_wrap_intersect_range(w, r);
      CHECK_TRUE(x.niv >= 0 && x.niv <= 2);
      if (x.niv == 2) {
        CHECK_TRUE(x.iv[0].hi < x.iv[1].lo);    // still ascending and disjoint
      }
      for (int k = 0; k < x.niv; ++k) CHECK_TRUE(x.iv[k].hi > x.iv[k].lo);
      int cnt = 0;
      for (int i = 0; i < n; ++i) {
        const bool want = ref[(size_t) i] != 0 && r.contains(i);
        CHECK_TRUE(x.contains(i) == want);
        cnt += want ? 1 : 0;
      }
      CHECK_TRUE(x.count() == cnt);
    }
}

// Exhaustive over small n, with lo swept far below -n and hi far above 2n so
// that the "reduce modulo n from any integer" claim is exercised well outside
// the [-n, 2n) window Task 2's schedules ever produce.
long long check_wrap_range_sweep() {
  long long cases = 0;
  for (int n = 1; n <= 8; ++n) {
    for (long long lo = -3 * (long long) n - 2; lo <= 2 * (long long) n + 2; ++lo)
      for (long long hi = lo - 1; hi <= lo + 2 * (long long) n + 2; ++hi) {
        check_wrap_set(lo, hi, n);
        ++cases;
      }
    // A few extreme offsets on their own, well outside any schedule's reach.
    const long long big = 1000LL * n + 7;
    for (long long off : {-big, big}) {
      check_wrap_set(off, off + 1, n);
      check_wrap_set(off, off + n - 1, n);
      check_wrap_set(off, off + n, n);          // exactly full
      check_wrap_set(off, off + 3 * n + 1, n);  // well past full
      cases += 4;
    }
    // Degenerate/hostile inputs: empty and inverted ranges must be empty sets.
    check_wrap_set(0, 0, n);
    check_wrap_set(5, 3, n);
    cases += 2;
  }
  // n <= 0 is not a valid axis; the primitive must return the empty set rather
  // than divide by zero.
  for (int n : {0, -1}) {
    const RbdmkWrapSet w = rbdmk_wrap_range(-3, 7, n);
    CHECK_TRUE(w.niv == 0 && !w.full_axis && w.empty());
    ++cases;
  }
  return cases;
}

// ---- (c) O1 tight per-face cell coverage -----------------------------------
// rbdmk_tight_cell_range is the whole of the O1 arithmetic
// (docs/superpowers/plans/2026-08-09-leaf-interface-opt.md, "O1 -- Tight
// per-face regions"): the leaf-cell interval a uniform slab needs once its
// atoms may sit `e` (NORMALIZED, i.e. e_phys/prd[d]) outside the slab's real
// faces p/P. It replaces `margin = ceil(e/h)+1` whole cells per face, whose
// pathology is measured in this project's Task 0 baseline: a 3e-5-CELL
// excursion inflated the margin 1 -> 3 and collapsed np=768.
//
// TWO PROPERTIES, PULLING AGAINST EACH OTHER, AND BOTH ARE GATED HERE.
//
//   COMPLETENESS. Every real point of [p/P - e, (p+1)/P + e] -- CLOSED at the
//   top, because the Allreduced excursion is ATTAINED by some atom -- must bin
//   into a covered cell, where "bin" means the production `cell_of` on the
//   wrapped coordinate and nothing else. Checked by sampling the interval
//   densely AND at every hostile position (both endpoints, every cell boundary
//   inside it, and each of those +/- 1 ulp).
//
//   TIGHTNESS. The covered extent must exceed the nominal slab extent
//   (floor/ceil, i.e. RbdmkTreeGeom::touch_box's per-axis range) by at most one
//   cell per face, and by ZERO when the face is farther than e from every cell
//   boundary. That is the actual fix; a completeness-only gate would pass just
//   as happily on the old whole-cell margin.
//
// The +/- ulp positions are load-bearing rather than decorative: the interval
// is widened by exactly one nextafter step outward, so a face sitting ON a cell
// boundary is the case where completeness and tightness are one ulp apart.

// Nominal (excursion-free) leaf-cell range of slab `slab`: floor/ceil in exact
// integers, i.e. the cells with positive overlap -- literally touch_box's
// per-axis factor, written here from the definition rather than called, so the
// tightness assertions do not compare the implementation against itself.
void nominal_slab_cells(int n, int P, int slab, long long &lo, long long &hi) {
  lo = ((long long) slab * n) / P;
  hi = ((long long) (slab + 1) * n + P - 1) / P;
}

// Does the LOW face of this slab reach past the cell boundary below it (i.e.
// does that face cost an extra cell)? Written as an exact-integer question
// about the RATIONAL face plus one double comparison against the boundary --
// the same comparison cell_of makes -- rather than as a re-derivation of the
// implementation's period-shift logic.
//
// slab/P sits exactly on a boundary iff P divides slab*n, and then the outward
// ulp pad ALWAYS opens below it: a coincident face costs one cell at every
// e >= 0, which is the plan's "within e (+/- 1 ulp)" clause and the reason both
// ends of every axis carry one wrapped cell.
bool grow_low(int n, int P, int slab, double e) {
  const long long num = (long long) slab * n;
  if (num % P == 0) return true;
  const long long k0 = num / P;    // the cell boundary just below the face
  return std::nextafter((double) slab / (double) P - e, -HUGE_VAL) < (double) k0 / (double) n;
}
bool grow_high(int n, int P, int slab, double e) {
  const long long num = (long long) (slab + 1) * n;
  if (num % P == 0) return true;    // closed top: the boundary point itself is covered
  const long long k1 = num / P + 1;    // the cell boundary just above the face
  return std::nextafter((double) (slab + 1) / (double) P + e, HUGE_VAL) >=
      (double) k1 / (double) n;
}

// Every point that must be covered, at maximum hostility.
std::vector<double> coverage_probes(int n, int P, int slab, double e) {
  const double flo = (double) slab / (double) P, fhi = (double) (slab + 1) / (double) P;
  const double lo = flo - e, hi = fhi + e;
  std::vector<double> u;
  u.push_back(lo);
  u.push_back(hi);
  u.push_back(flo);
  u.push_back(fhi);
  for (int s = 0; s <= 64; ++s) u.push_back(lo + (hi - lo) * ((double) s / 64.0));
  // every cell boundary in range, and its two neighbours in the ulp lattice
  for (long long i = -n; i <= 2 * (long long) n; ++i) {
    const double b = (double) i / (double) n;
    if (b < lo - 1e-15 || b > hi + 1e-15) continue;
    u.push_back(b);
    u.push_back(std::nextafter(b, -HUGE_VAL));
    u.push_back(std::nextafter(b, HUGE_VAL));
  }
  for (double v : {lo, hi, flo, fhi}) {
    u.push_back(std::nextafter(v, -HUGE_VAL));
    u.push_back(std::nextafter(v, HUGE_VAL));
  }
  // keep only what the interval actually contains (closed at BOTH ends here:
  // the ulp neighbours of an endpoint may fall a hair outside, and those are
  // NOT required to be covered)
  std::vector<double> keep;
  for (double v : u)
    if (v >= lo && v <= hi) keep.push_back(v);
  return keep;
}

long long check_tight_cells_case(int n, int P, int slab, double e) {
  long long clo = 0, chi = 0;
  LAMMPS_NS::rbdmk_tight_cell_range(n, P, slab, e, clo, chi);
  CHECK_TRUE(chi > clo);
  CHECK_TRUE(chi - clo <= (long long) n);    // never more than the whole axis

  const RbdmkWrapSet w = rbdmk_wrap_range(clo, chi, n);

  // ---- COMPLETENESS ----
  long long probes = 0;
  for (double u : coverage_probes(n, P, slab, e)) {
    // the binning frame: wrap into [0,1) exactly as an atom's coordinate is,
    // then cell_of. Nothing else may decide an atom's cell.
    double v = u - std::floor(u);
    if (v >= 1.0) v = std::nextafter(1.0, 0.0);
    if (v < 0.0) v = 0.0;
    const int c = RbdmkTreeGeom::cell_of_n(n, v);
    if (!w.contains(c))
      printf("    tight coverage MISS n=%d P=%d slab=%d e=%.17g: u=%.17g -> cell %d not in "
             "[%lld,%lld)\n",
             n, P, slab, e, u, c, clo, chi);
    CHECK_TRUE(w.contains(c));
    ++probes;
  }

  // ---- TIGHTNESS ----
  long long nlo = 0, nhi = 0;
  nominal_slab_cells(n, P, slab, nlo, nhi);
  const long long nominal = nhi - nlo;
  const bool grow_lo = grow_low(n, P, slab, e);
  const bool grow_hi = grow_high(n, P, slab, e);
  // e can legitimately span whole cells; the bound is "nominal + whatever the
  // excursion itself spans + at most one cell per face".
  const long long span = (long long) std::ceil(e * n);
  const long long upper = std::min<long long>(nominal + 2 * span + 2, n);
  CHECK_TRUE(chi - clo <= upper);
  // The sharp claim, and the one that fails on the old integer margin: a
  // SUB-CELL excursion adds a cell only on a face that is within e of a cell
  // boundary.
  if (e * n < 0.25) {
    const long long want = std::min<long long>(nominal + (grow_lo ? 1 : 0) + (grow_hi ? 1 : 0), n);
    if (chi - clo != want)
      printf("    tight extent n=%d P=%d slab=%d e=%.17g (%.3g cells): covered %lld cells "
             "[%lld,%lld), nominal %lld, expected %lld (grow_lo=%d grow_hi=%d)\n",
             n, P, slab, e, e * n, chi - clo, clo, chi, nominal, want, (int) grow_lo,
             (int) grow_hi);
    CHECK_TRUE(chi - clo == want);
  }
  return probes;
}

long long check_tight_cell_range() {
  long long probes = 0;

  // ---- the §15B sub-leaf excursion regression, as pure arithmetic ----------
  // Geometry selection (plan Task 2): a face sits ON a cell boundary iff P
  // divides n*k for that face index.
  //   (n=8, P=4): faces at 0, 2, 4, 6, 8 cells -- ALL on boundaries (NEAR)
  //   (n=8, P=3): faces at 0, 8/3, 16/3, 8 cells -- the interior two are 2/3
  //               and 1/3 of a cell away (FAR)
  //   (n=4, P=3): faces at 0, 4/3, 8/3, 4 -- the 4^3-leaves/27-ranks analogue
  const double subleaf[3] = {1e-2, 1e-4, 1e-6};    // in CELLS, the §15B trio

  for (double cells : subleaf) {
    // NEAR: every interior face is on a boundary, so every interior face grows
    // by exactly one cell -- and by ONE, never the 2-3 the integer margin gave.
    for (int slab = 0; slab < 4; ++slab) {
      const double e = cells / 8.0;
      long long clo = 0, chi = 0;
      LAMMPS_NS::rbdmk_tight_cell_range(8, 4, slab, e, clo, chi);
      long long nlo = 0, nhi = 0;
      nominal_slab_cells(8, 4, slab, nlo, nhi);
      CHECK_TRUE(chi - clo == (nhi - nlo) + 2);    // one per face, both on boundaries
      probes += check_tight_cells_case(8, 4, slab, e);
    }
    // FAR: the interior faces are 1/3 and 2/3 of a cell from any boundary, so a
    // sub-cell excursion adds NOTHING there. The axis-end faces (0 and 1) are
    // on boundaries by definition and take their one wrapped cell.
    for (int slab = 0; slab < 3; ++slab) {
      const double e = cells / 8.0;
      long long clo = 0, chi = 0;
      LAMMPS_NS::rbdmk_tight_cell_range(8, 3, slab, e, clo, chi);
      long long nlo = 0, nhi = 0;
      nominal_slab_cells(8, 3, slab, nlo, nhi);
      const long long want = (nhi - nlo) + (slab == 0 ? 1 : 0) + (slab == 2 ? 1 : 0);
      CHECK_TRUE(chi - clo == want);
      probes += check_tight_cells_case(8, 3, slab, e);
    }
    // The 4^3-leaves / 27-ranks pathological analogue: 1e-5 cells must NOT
    // canonicalize the axis to full. n=4, P=3 -> nominal extents are 2 cells.
    for (int slab = 0; slab < 3; ++slab) {
      const double e = 1e-5 / 4.0;
      long long clo = 0, chi = 0;
      LAMMPS_NS::rbdmk_tight_cell_range(4, 3, slab, e, clo, chi);
      long long nlo = 0, nhi = 0;
      nominal_slab_cells(4, 3, slab, nlo, nhi);
      const long long want = (nhi - nlo) + (slab == 0 ? 1 : 0) + (slab == 2 ? 1 : 0);
      CHECK_TRUE(chi - clo == want);
      CHECK_TRUE(chi - clo < 4);    // NOT the whole axis
      const RbdmkWrapSet w = rbdmk_wrap_range(clo, chi, 4);
      CHECK_TRUE(!w.full_axis);
      probes += check_tight_cells_case(4, 3, slab, e);
    }
  }

  // ---- the ulp lattice around a slab/cell coincidence ----------------------
  // n=8, P=3, slab 1: its low face is at 1/3, which is 1/12 (normalized) above
  // the cell-2 boundary at 1/4. Sweeping e across that distance must move the
  // covered range by exactly one cell, at the distance itself, +/- one ulp --
  // no earlier (that would be the loose margin) and no later (that would drop
  // an atom).
  {
    // 1/3 - 1/4 is EXACT in binary (Sterbenz), so `gap` is the true distance.
    const double gap = 1.0 / 3.0 - 0.25;
    // Clearly inside: no extra cell. "Clearly" is 1e-12 RELATIVE -- still 8e-14
    // of a cell, i.e. nine orders of magnitude tighter than the integer margin
    // this replaces, and 500x the ulp the pad is allowed to spend.
    for (double e : {0.0, gap * (1.0 - 1e-12), gap * 0.5}) {
      long long clo = 0, chi = 0;
      LAMMPS_NS::rbdmk_tight_cell_range(8, 3, 1, e, clo, chi);
      CHECK_TRUE(clo == 2);
      probes += check_tight_cells_case(8, 3, 1, e);
    }
    // At the coincidence and above, the cell is taken. ONE ULP UNDER IT IS ALSO
    // TAKEN, and that is the pad's entire specified cost: 1/3 - (gap - 1 ulp)
    // is 0.25 exactly, and the outward nextafter then puts the endpoint just
    // below the boundary. Conservative by one ulp, never by a cell.
    for (double e : {std::nextafter(gap, 0.0), gap, std::nextafter(gap, 1.0)}) {
      long long clo = 0, chi = 0;
      LAMMPS_NS::rbdmk_tight_cell_range(8, 3, 1, e, clo, chi);
      CHECK_TRUE(clo == 1);
      probes += check_tight_cells_case(8, 3, 1, e);
    }
    // and a whisker on either side of a face that IS a boundary (slab 0's low
    // face at 0): the pad must always take the wrapped cell, at any e >= 0.
    for (double e : {0.0, std::nextafter(0.0, 1.0), 1e-18, 1e-9}) {
      long long clo = 0, chi = 0;
      LAMMPS_NS::rbdmk_tight_cell_range(8, 3, 0, e, clo, chi);
      CHECK_TRUE(clo == -1);
      probes += check_tight_cells_case(8, 3, 0, e);
    }
  }

  // ---- broad sweep: every small (n,P,slab), excursions from 0 to > 1 box ---
  const double ecells[] = {0.0,  1e-16, 1e-9, 1e-6, 1e-4, 1e-2, 0.1,
                           0.25, 0.5,   0.9,  1.0,  1.5,  2.7,  5.0};
  for (int n = 1; n <= 9; ++n)
    for (int P = 1; P <= 7; ++P)
      for (int slab = 0; slab < P; ++slab)
        for (double c : ecells) probes += check_tight_cells_case(n, P, slab, c / (double) n);

  // Excursions of a whole box or more, and hostile inputs, must degrade to the
  // whole axis rather than to a wrapped set that overlaps itself.
  for (int n = 1; n <= 6; ++n)
    for (int P = 1; P <= 4; ++P)
      for (double e : {1.0, 1.7, 100.0, 1e18}) {
        long long clo = 0, chi = 0;
        LAMMPS_NS::rbdmk_tight_cell_range(n, P, 0, e, clo, chi);
        CHECK_TRUE(chi - clo == (long long) n);
        const RbdmkWrapSet w = rbdmk_wrap_range(clo, chi, n);
        CHECK_TRUE(w.full_axis && w.count() == n);
      }
  // A negative or NaN excursion is a caller bug; it must clamp to 0, never
  // produce an empty or inverted region (which would strand every atom).
  for (double bad : {-1.0, -0.0, std::nan("")}) {
    long long clo = 0, chi = 0;
    LAMMPS_NS::rbdmk_tight_cell_range(8, 3, 1, bad, clo, chi);
    long long clo0 = 0, chi0 = 0;
    LAMMPS_NS::rbdmk_tight_cell_range(8, 3, 1, 0.0, clo0, chi0);
    CHECK_TRUE(clo == clo0 && chi == chi0);
  }
  return probes;
}

}    // namespace

int main() {
  printf("=== T0 shared tree geometry ===\n");

  const long long wrap_cases = check_wrap_range_sweep();
  printf("  %lld rbdmk_wrap_range cases (n in [1,8], lo down to -3n-2, hi up to "
         "lo+2n+2, plus +/-1000n offsets) vs brute-force wrapped membership,\n"
         "      each cross-checked against every plain-range intersection\n",
         wrap_cases);
  if (g_failures) REPORT();

  const long long tight_probes = check_tight_cell_range();
  printf("  O1 tight per-face coverage: §15B sub-leaf trio {1e-2,1e-4,1e-6} cells on the\n"
         "      near (n=8,P=4) and far (n=8,P=3) geometries, the 4^3/27-rank analogue at\n"
         "      1e-5 cells, the ulp lattice around a slab/cell coincidence, and n<=9 x P<=7\n"
         "      x 14 excursions -- %lld hostile coverage probes\n",
         tight_probes);
  if (g_failures) REPORT();

  std::mt19937 rng(20260807u);
  const int kNumGeoms = 200;
  long long checked = 0, boundary_samples = 0;

  for (int n = 0; n < kNumGeoms; ++n) {
    const RandGeom rg = gen_rand_geom(rng);
    check_ownership_and_boxes(rg, checked);
    check_box_helpers(rg);
    if (g_failures) {
      printf("aborting early after failure on geometry #%d\n", n);
      REPORT();
    }
  }
  printf("  %d random geometries, %lld owner/box checks\n", kNumGeoms, checked);

  // cell_of is the most expensive per-geometry check (O(nranks*nlev) boundary
  // sweeps); run it over a smaller subset so the whole binary stays fast.
  std::mt19937 rng_cell(20260808u);
  const int kNumCellGeoms = 40;
  for (int n = 0; n < kNumCellGeoms; ++n) {
    const RandGeom rg = gen_rand_geom(rng_cell);
    check_cell_of(rg, boundary_samples);
  }
  printf("  %d geometries, %lld boundary-heavy cell_of samples\n", kNumCellGeoms,
         boundary_samples);

  std::mt19937 rng_demo(20260809u);
  const int kNumDemoGeoms = 50;
  for (int n = 0; n < kNumDemoGeoms; ++n) {
    const RandGeom rg = gen_rand_geom(rng_demo);
    check_demo_equivalence_independent(rg);    // the real gate: vs frozen RefGeometry
    check_demo_equivalence(rg);                // adapter-forwarding check only
  }
  printf("  %d geometries checked against the frozen independent RefGeometry AND "
         "upward::Geometry (node_id/owner/parent/children/level/owned_box)\n",
         kNumDemoGeoms);

  std::mt19937 rng_field(20260810u);
  const int kNumFieldGeoms = 10;
  for (int n = 0; n < kNumFieldGeoms; ++n) {
    const RandGeom rg = gen_rand_geom(rng_field);
    check_node_field(rg);
  }
  printf("  %d geometries checked for RbdmkNodeField init/zero/at correctness\n",
         kNumFieldGeoms);

  REPORT();
}
