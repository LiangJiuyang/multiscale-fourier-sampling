// Gate for Task 2 (docs/superpowers/plans/2026-08-06-pdmk-nodeowner-impl.md): wrapped touch
// geometry, active-owner blocks, and bidirectional P1/P3 routes -- the static communication
// SCHEDULE that Task 3 will later execute. Pure geometry -- no MPI, no LAMMPS -- but SERIAL in
// a different sense than test_nodeown.cpp: this file builds EVERY rank's RbdmkNodeSchedule for a
// given process grid inside ONE process, specifically so that cross-rank properties (route
// symmetry above all) can be checked directly against each other without needing mpirun at all.
// That is what plan Task 2 §2d's "SERIAL, building every rank's schedule in one process" means:
// not "only tests one rank", but "tests every rank, from a god's-eye view no single real rank
// would have".
//
// Sections, in the order plan Task 2 §2d requires (deterministic boundary cases FIRST, random
// coverage SUPPLEMENTING them, never replacing them):
//   A. deterministic 1D touch-coverage boundary cases (node boundary, processor boundary, 0, L)
//      at max_excursion in {0, h/2, h, 2h, L/2}, operating directly on RbdmkOwnerAxis::touch.
//   B. the zero-excursion RED: the same coverage contract, deliberately broken.
//   C. 20000-random-atom 3D coverage, displaced by a Euclidean ball of radius max_excursion,
//      against a full RbdmkNodeSchedule.
//   D. route symmetry across every rank pair, for several process grids including a sparse axis
//      and a non-identity rank_of_gridcoord.
//   E. active-owner ring / ax_self / seam flags, same grids as D.
//   F. 1D monotonicity of RbdmkOwnerAxis::touch in max_excursion, up to the L/2 "touches
//      everything" limit.
//
// SECTION D'S RESOLUTION RULE, READ THIS BEFORE TOUCHING check_route_symmetry: a node id referred
// to by an RbdmkNodeRoute index is resolved using ONLY the schedule of the rank that OWNS that
// index -- an `up_touch` entry through THAT RANK'S OWN `touch`, a `down_owned` entry through THAT
// RANK'S OWN `owned`. This file happens to hold every rank's schedule in one process (the
// god's-eye view the file header advertises), but resolution never exploits that by trying an
// index against BOTH ranks' arrays to see which interpretation fits -- a real MPI rank never has
// its peer's arrays, so a check that needs both to disambiguate is proving something no single
// rank could ever verify on its own. An earlier version of this file's `recover_node_id` did
// exactly that (tried an index against both `from` and `to` and returned whichever agreed) and it
// passed while the production struct it was checking (RbdmkNodeRoute's old touch_index/owned_index
// pair) had already been shown, by direct injection, to resolve the WRONG node on flipped-role
// entries -- silently, no crash. RbdmkNodeRoute is now split into `up_touch`/`down_owned`
// (rbdmk_nodeown.h), each unambiguously local to the rank holding it, which is what makes a
// single-schedule resolution possible at all.
//
// STANDING RED CONTROLS (plan Task 2 §2d "permanent injection REDs"; rbdmk_nodeown.cpp): the
// transposed-axis and swapped-ring-neighbour bugs found and manually reverted during this task's
// development are now compile-time regressions, guarded by -D flags, rather than something that
// can only be checked by re-injecting the bug by hand:
//   -DRBDMK_RED_ROUTE_TRANSPOSE   axis 0/1 owner coordinates swapped in the touch-side peer
//                                 computation. Fails "route symmetry: nroot=(4,6,5) level=1
//                                 pg=(3,2,2) identity map, skewed cuts, m=1.5h" and the next two
//                                 route-symmetry configurations.
//                                 IT USED TO SEGFAULT on the pg=(1,2,3) World -- procgrid[0]==1,
//                                 so the swap fed an axis-1 coordinate into the flatten formula's
//                                 axis-0 slot and read rank_of_gridcoord out of bounds. Task 4's
//                                 review flagged that as undefined behaviour rather than a
//                                 diagnosis: under a different allocator the same read could
//                                 return a plausible rank and let the control silently PASS. The
//                                 injection now folds the transposed index modulo the rank count
//                                 (see rbdmk_nodeown.cpp for why that keeps it a wrong-peer bug
//                                 and not a weaker one), so it fires through assertions
//                                 throughout. There is no configuration under this flag where
//                                 the suite reports ALL PASS.
//                                 STRUCTURAL BLIND SPOT: a grid with procgrid[1]==1 cannot detect
//                                 it. The injected index differs from the correct one by
//                                 (pg1-1)*(oc1-oc0)*pg2, which is identically zero at pg1==1
//                                 whatever pg0 and pg2 are. Note it is NOT "pg0 == pg1": 2x2x2
//                                 does detect it. Measured in test_nodecomm.cpp's sweep, where
//                                 every pg[1]>1 grid fails and every pg[1]==1 grid passes.
//   -DRBDMK_RED_RING_SWAP         prev/next active-ring positions swapped before computing
//                                 ax_nbr. No crash, and route symmetry unaffected (as expected --
//                                 it never reads ax_nbr).
//                                 STRUCTURAL BLIND SPOT, corrected in Task 4's review round: this
//                                 needs an axis with nblock() >= 3, NOT nblock() > 1 as an earlier
//                                 revision of this comment claimed. The injection swaps
//                                 prev_pos=(pos-1+m)%m with next_pos=(pos+1)%m, and AT m==2 those
//                                 are the SAME VALUE, so the swap is the identity. This file's
//                                 four "active ring/seam" configurations still fail because they
//                                 do contain axes with nblock() >= 3 -- the observed count is
//                                 real, the stated condition for it was not.
// Build and run either with, e.g.:
//   CXX="g++ -DRBDMK_RED_ROUTE_TRANSPOSE" bash run_tests.sh test_nodesched.cpp
// and confirm it exits non-zero (REPORT() returns 1 on any failure, or the process aborts) -- a
// clean ALL-PASS run under either flag means the control has stopped testing anything and needs
// attention, not that the code got better. `red_nodecomm.sh` now builds and runs both flags
// against THIS file directly (a fix-round addition -- the two run_flag() blocks it already had
// only ever checked these flags' downstream symptom in test_nodecomm.cpp, never this file's own
// claims above), requiring exactly 19790 failures under RBDMK_RED_ROUTE_TRANSPOSE and exactly 92
// under RBDMK_RED_RING_SWAP.

#include "check.h"
#include "rbdmk_nodeown.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace LAMMPS_NS;

namespace {

int g_configs = 0;

void report(const char* name, int before) {
  std::printf("%s %s\n", g_failures == before ? "PASS" : "FAIL", name);
  ++g_configs;
}

// Per-axis cut array: nproc+1 ascending coordinates tiling [0,L). Same shape as
// test_nodeown.cpp's make_cuts (uniform, or a quadratic-bump skew) -- reused rather than
// reinvented, so this file exercises the same non-uniform shape the rest of the project already
// relies on.
std::vector<double> make_cuts(int nproc, double L, bool skewed) {
  std::vector<double> cut(nproc + 1);
  for (int i = 0; i <= nproc; ++i) {
    const double f = (double) i / (double) nproc;
    cut[i] = skewed ? L * (f + 0.2 * f * (1.0 - f)) : L * f;
  }
  return cut;
}

double wrap_L(double x, double L) {
  double w = std::fmod(x, L);
  if (w < 0.0) w += L;
  return w;
}

long flatten3(const int c[3], const int pg[3]) {
  return ((long) c[0] * pg[1] + c[1]) * pg[2] + c[2];
}

// The identity flattening -- see test_nodeown.cpp for why this alone would be too weak a check
// (it cannot distinguish "coordinate order" from "rank id order").
std::vector<int> rank_map_identity(const int pg[3]) {
  const long tot = (long) pg[0] * pg[1] * pg[2];
  std::vector<int> m(tot);
  for (int i = 0; i < pg[0]; ++i)
    for (int j = 0; j < pg[1]; ++j)
      for (int k = 0; k < pg[2]; ++k) {
        const int c[3] = {i, j, k};
        m[flatten3(c, pg)] = (int) flatten3(c, pg);
      }
  return m;
}

// A deliberately non-identity, non-monotone bijection (axis priority reversed, axis-0 digit
// mirrored) -- same idea as test_nodeown.cpp's rank_shuffled, reused here so Task 2's route/ring
// construction is also proven not to assume rank_of_gridcoord is the identity flattening.
std::vector<int> rank_map_shuffled(const int pg[3]) {
  const long tot = (long) pg[0] * pg[1] * pg[2];
  std::vector<int> m(tot);
  for (int i = 0; i < pg[0]; ++i)
    for (int j = 0; j < pg[1]; ++j)
      for (int k = 0; k < pg[2]; ++k) {
        const int c[3] = {i, j, k};
        const long id = ((long) k * pg[1] + j) * pg[0] + (pg[0] - 1 - i);
        m[flatten3(c, pg)] = (int) id;
      }
  return m;
}

}    // namespace

// ---------------------------------------------------------------------------------------------
// Section A (plan Task 2 §2d): deterministic 1D boundary coverage. One fixed axis geometry
// (nnode=48, h=1, L=48, nproc=2, cut={0,30.3,48}) shared across all four boundary TYPES and all
// five max_excursion values, so the numbers below are easy to cross-check by hand: h=1, so
// integer coordinates are node boundaries; 30.3 is deliberately non-integer, so it can never be
// mistaken for one; L=48 is comfortably larger than the largest excursion under test (L/2=24),
// so every scenario's starting point x0 stays a valid, in-range coordinate.
//
// For each (boundary type, max_excursion m) pair: x0 is chosen so that displacing it by exactly
// +-m lands exactly ON that boundary type (not "within m of it" -- ON it, since these are the
// exact edge cases GC 6's half-open rule has to get right). x0's OWNING rank r0 is then whichever
// rank's raw (un-expanded) cut interval half-open-contains x0 -- found dynamically, not fixed,
// because for some (type, m) combinations the same x0 formula lands in different ranks (e.g. the
// "processor boundary" scenario at m=0 sits exactly ON the cut, which the half-open rule assigns
// to the rank whose interval it starts, not the one it ends) and asserting a fixed r0 would be
// asserting the wrong thing rather than testing what actually happens. The claim under test is
// always the same regardless: touch, built with excursion m, must include r0 at the landing
// node -- this is Global Constraint 7's contract at its tightest (displacement exactly equal to
// the guaranteed bound), not a random sample of it.
// ---------------------------------------------------------------------------------------------
namespace {

struct BoundaryScenario {
  const char* name;
  double target;    // the coordinate value the displaced particle lands on
  double sign;       // +1: approach target from below (x0 = target - m); -1: from above (x0 = target + m)
};

void run_boundary_case(const BoundaryScenario& sc, double m, const char* mname, int nnode,
                       double L, int nproc, const std::vector<double>& cut) {
  const double h = L / (double) nnode;
  const double x0 = wrap_L(sc.target - sc.sign * m, L);

  int r0 = nproc - 1;
  for (int r = 0; r < nproc; ++r)
    if (x0 >= cut[r] && x0 < cut[r + 1]) {
      r0 = r;
      break;
    }

  RbdmkOwnerAxis A;
  rbdmk_build_owner_axis(A, nproc, cut.data(), nnode, L);
  rbdmk_build_touch(A, m, L);

  const double xw = wrap_L(x0 + sc.sign * m, L);
  int node = (int) std::floor(xw / h);
  if (node >= nnode) node = nnode - 1;
  if (node < 0) node = 0;

  const bool ok = std::binary_search(A.touch[node].begin(), A.touch[node].end(), r0);

  char label[256];
  std::snprintf(label, sizeof label,
                "boundary coverage: %s, m=%s (r0=%d x0=%.6g -> x=%.6g node=%d)", sc.name, mname,
                r0, x0, xw, node);
  const int before = g_failures;
  CHECK_TRUE(ok);
  report(label, before);
}

void check_boundary_coverage() {
  const int nnode = 48;
  const double L = 48.0;
  const double h = L / (double) nnode;    // 1.0
  const int nproc = 2;
  const std::vector<double> cut = {0.0, 30.3, 48.0};

  const double mvals[5] = {0.0, h / 2.0, h, 2.0 * h, L / 2.0};
  const char* mnames[5] = {"0", "h/2", "h", "2h", "L/2"};

  const BoundaryScenario scenarios[4] = {
      {"node boundary (x=40, aligned to neither the processor cut nor 0/L)", 40.0, +1.0},
      {"processor boundary (x=30.3, the rank0/rank1 cut itself)", 30.3, +1.0},
      {"coordinate 0 (periodic seam approached from below L, wrapping down)", 0.0, +1.0},
      {"coordinate L (periodic seam approached from above 0, hitting L before wrap)", 48.0, -1.0},
  };

  for (const auto& sc : scenarios)
    for (int mi = 0; mi < 5; ++mi) run_boundary_case(sc, mvals[mi], mnames[mi], nnode, L, nproc, cut);
}

// ---------------------------------------------------------------------------------------------
// Section A2 (GC 6, the OTHER half of the half-open rule): all of Section A's cases assert a
// zero-measure touch is EXCLUDED implicitly, by never constructing one, but coverage-only
// checks cannot by themselves catch a `<=` typo in rbdmk_build_touch's overlap test -- widening
// `<` to `<=` only ever ADDS entries, and Global Constraint 8 explicitly permits over-inclusion,
// so no coverage assertion in this file can fail merely because touch became too generous. This
// is checked directly and negatively instead: rank0's raw interval is [0,30.3); expanded by
// m=0.7 its upper edge lands EXACTLY on node 31's lower edge (30.3+0.7=31.0), a genuine
// zero-measure touch with node 31=[31,32) that GC 6 says must NOT count, while node 30=[30,31)
// -- entirely inside the same expanded interval -- must.
// ---------------------------------------------------------------------------------------------
void check_touch_zero_measure_excluded() {
  const int before = g_failures;
  const int nnode = 48;
  const double L = 48.0;
  const int nproc = 2;
  const std::vector<double> cut = {0.0, 30.3, 48.0};
  const double m = 0.7;    // 30.3 + 0.7 == 31.0 exactly

  RbdmkOwnerAxis A;
  rbdmk_build_owner_axis(A, nproc, cut.data(), nnode, L);
  rbdmk_build_touch(A, m, L);

  CHECK_TRUE(std::binary_search(A.touch[30].begin(), A.touch[30].end(), 0));     // real overlap
  CHECK_TRUE(!std::binary_search(A.touch[31].begin(), A.touch[31].end(), 0));    // zero-measure only

  report("GC6 negative: a zero-measure touch (expanded edge lands exactly on a node boundary) "
         "is excluded, not merely permitted to be included",
         before);
}

// ---------------------------------------------------------------------------------------------
// Section B (plan Task 2 §2d, RED): "expansion forced to zero must make the displaced-atom
// coverage check FAIL." Reuses Section A's exact geometry. x0=29.0 sits inside rank0's raw
// interval [0,30.3), 1.3 short of the cut; displacing it by +2.0 (=2h) lands at x=31.0, node 31
// = [31,32) -- which rank0's UN-expanded interval [0,30.3) does not reach at all (31 >= 30.3),
// but rank0's interval expanded by 2.0 -- [-2,32.3) wrapped -- comfortably does (32.3 > 32).
// So: max_excursion=2h is a POSITIVE control (must cover), max_excursion=0 is the RED (must NOT
// cover) -- proving the coverage check is actually sensitive to max_excursion doing its job,
// not passing regardless of what max_excursion is set to.
// ---------------------------------------------------------------------------------------------
void check_red_zero_excursion() {
  const int nnode = 48;
  const double L = 48.0;
  const int nproc = 2;
  const std::vector<double> cut = {0.0, 30.3, 48.0};
  const double x0 = 29.0;
  const double delta = 2.0;    // == 2h
  const int r0 = 0;            // x0=29.0 is in [0,30.3)
  const double xw = wrap_L(x0 + delta, L);
  const int node = (int) std::floor(xw / (L / nnode));    // node 31

  RbdmkOwnerAxis A_pos, A_red;
  rbdmk_build_owner_axis(A_pos, nproc, cut.data(), nnode, L);
  rbdmk_build_touch(A_pos, delta, L);    // positive control: excursion == the actual displacement
  rbdmk_build_owner_axis(A_red, nproc, cut.data(), nnode, L);
  rbdmk_build_touch(A_red, 0.0, L);    // RED: excursion forced to zero

  const bool covered_pos = std::binary_search(A_pos.touch[node].begin(), A_pos.touch[node].end(), r0);
  const bool covered_red = std::binary_search(A_red.touch[node].begin(), A_red.touch[node].end(), r0);

  std::printf(
      "RED numbers: r0=%d displaced from x0=%.4g by delta=%.4g to x=%.4g, landing node=%d "
      "(node interval [%.4g,%.4g)); positive control (m=%.4g) covered=%s; "
      "RED (m=0) covered=%s\n",
      r0, x0, delta, xw, node, node * (L / nnode), (node + 1) * (L / nnode), delta,
      covered_pos ? "true" : "false", covered_red ? "true" : "false");

  const int before = g_failures;
  CHECK_TRUE(covered_pos);     // the mechanism CAN detect coverage when given the excursion it needs
  CHECK_TRUE(!covered_red);    // and MUST fail to detect it when that excursion is zeroed out
  report("RED: max_excursion forced to 0 makes a real 2h boundary crossing UNCOVERED", before);
}

}    // namespace

// ---------------------------------------------------------------------------------------------
// World: every rank's RbdmkNodeSchedule for one (grid, process-grid, cuts, max_excursion,
// rank_of_gridcoord) configuration, built in one process. This is the "god's-eye view" the file
// header promises: `sched[r]` is exactly what rank r would have computed on its own (it only
// ever reads ax[3]/procgrid/myloc/rank_of_gridcoord, all of which are visible here too), but
// having every rank's copy side by side in one process is what lets Sections D/E compare rank r's
// route to s against rank s's route to r without any actual message ever being sent.
// ---------------------------------------------------------------------------------------------
namespace {

struct World {
  RbdmkNodeGrid g;
  RbdmkOwnerAxis ax[3];
  int pg[3] = {1, 1, 1};
  std::vector<int> rmap;                    // coordinate-flatten -> rank (rank_of_gridcoord)
  std::vector<std::array<int, 3>> coord;    // rank -> coordinate (inverse of rmap)
  std::vector<RbdmkNodeSchedule> sched;      // indexed by rank
};

void build_world(World& W, const int nroot[3], int level, double rc, const int pg[3],
                 const std::vector<double> cuts[3], double max_excursion,
                 const std::vector<int>& rmap) {
  W.g.init(nroot, rc, level);
  for (int d = 0; d < 3; ++d) {
    const double Ld = (double) W.g.n[d] * W.g.h;
    rbdmk_build_owner_axis(W.ax[d], pg[d], cuts[d].data(), W.g.n[d], Ld);
    rbdmk_build_touch(W.ax[d], max_excursion, Ld);
  }
  for (int d = 0; d < 3; ++d) W.pg[d] = pg[d];
  W.rmap = rmap;
  const long tot = (long) pg[0] * pg[1] * pg[2];
  W.coord.assign(tot, {0, 0, 0});
  W.sched.assign(tot, RbdmkNodeSchedule());
  for (int i = 0; i < pg[0]; ++i)
    for (int j = 0; j < pg[1]; ++j)
      for (int k = 0; k < pg[2]; ++k) {
        const int c[3] = {i, j, k};
        const int r = rmap[flatten3(c, pg)];
        W.coord[r] = {i, j, k};
        W.sched[r].build(W.g, W.ax, pg, c, rmap.data());
      }
}

const RbdmkNodeRoute* find_route(const RbdmkNodeSchedule& s, int peer) {
  for (const auto& r : s.routes)
    if (r.peer == peer) return &r;
  return nullptr;
}

// Resolves an `up_touch` entry through ITS OWNER'S OWN `touch` array -- the only array a real
// rank holding that entry would ever have access to. No peer schedule is consulted; there is
// nothing to disambiguate because up_touch is unambiguously local by construction.
long resolve_up_touch(const RbdmkNodeSchedule& owner_of_index, int idx) {
  return owner_of_index.touch[idx];
}

// Resolves a `down_owned` entry through ITS OWNER'S OWN `owned` array -- same rule, for the
// other role.
long resolve_down_owned(const RbdmkNodeSchedule& owner_of_index, int idx) {
  return owner_of_index.owned[idx];
}

}    // namespace

// ---------------------------------------------------------------------------------------------
// Section D (plan Task 2 §2d, "route symmetry"): for every pair of ranks (r,s) in a World,
// r's up_touch(s) must resolve (via resolve_up_touch on r's OWN schedule) to the same node ids,
// in the same order, as s's down_owned(r) resolves (via resolve_down_owned on s's OWN schedule)
// -- and conversely for r's down_owned(s) against s's up_touch(r) -- exactly acceptance
// criterion 3 ("P1 and P3 routes match exactly in reverse"), resolved using only the schedule
// each index is local to (see this file's header comment for why that, not a god's-eye
// disambiguation, is the correct check). Also checks routes are stored ascending by peer (the
// contract RbdmkNodeSchedule::build promises) and the local-index invariant (every index is in
// range for the array it indexes into, on the rank that holds it).
// ---------------------------------------------------------------------------------------------
namespace {

void check_route_symmetry(const World& W, const char* label) {
  const int before = g_failures;
  const long tot = (long) W.pg[0] * W.pg[1] * W.pg[2];
  for (long r = 0; r < tot; ++r) {
    const RbdmkNodeSchedule& Sr = W.sched[r];
    for (size_t k = 1; k < Sr.routes.size(); ++k) CHECK_TRUE(Sr.routes[k].peer > Sr.routes[k - 1].peer);

    for (const auto& rt : Sr.routes) {
      // LOCAL-INDEX INVARIANT: every index this route holds must be valid against THIS rank's
      // OWN arrays -- checked directly, not merely implied by the resolution below succeeding
      // (an out-of-range index would abort resolution rather than silently mis-resolve, so this
      // is the check that catches it as a distinct, reported failure rather than a crash).
      for (int idx : rt.up_touch) CHECK_TRUE(idx >= 0 && idx < (int) Sr.touch.size());
      for (int idx : rt.down_owned) CHECK_TRUE(idx >= 0 && idx < (int) Sr.owned.size());

      const RbdmkNodeSchedule& Sp = W.sched[rt.peer];
      const RbdmkNodeRoute* back = find_route(Sp, (int) r);
      CHECK_TRUE(back != nullptr);
      if (!back) continue;

      // SYMMETRY, role UP: my up_touch(peer) must name the SAME nodes, in the SAME order, as
      // peer's down_owned(me). Each side is resolved using ONLY the schedule that owns the
      // index being read -- my entries through MY OWN touch, the peer's through the PEER'S OWN
      // owned -- never by trying an index against the other rank's arrays.
      CHECK_TRUE(rt.up_touch.size() == back->down_owned.size());
      {
        const size_t n = std::min(rt.up_touch.size(), back->down_owned.size());
        for (size_t k = 0; k < n; ++k) {
          const long id_mine = resolve_up_touch(Sr, rt.up_touch[k]);
          const long id_peer = resolve_down_owned(Sp, back->down_owned[k]);
          CHECK_TRUE(id_mine == id_peer);
        }
      }

      // SYMMETRY, role DOWN: my down_owned(peer) must name the SAME nodes, in the SAME order,
      // as peer's up_touch(me) -- the conjugate check.
      CHECK_TRUE(rt.down_owned.size() == back->up_touch.size());
      {
        const size_t n = std::min(rt.down_owned.size(), back->up_touch.size());
        for (size_t k = 0; k < n; ++k) {
          const long id_mine = resolve_down_owned(Sr, rt.down_owned[k]);
          const long id_peer = resolve_up_touch(Sp, back->up_touch[k]);
          CHECK_TRUE(id_mine == id_peer);
        }
      }
    }

    // Self-route sanity, checked SEPARATELY from the pairwise loop above: peer==r makes
    // find_route(Sr, r) return r's OWN self-route, so comparing it against itself (as the
    // pairwise loop above does for every OTHER peer) is a tautology -- it would pass even if the
    // self-route's down_owned were built with a transposed or shuffled order, since both "sides"
    // of the comparison are literally the same array. This checks the thing that comparison
    // cannot: the self-route's down_owned must be the IDENTITY permutation [0,1,...] (my own
    // `owned`, trivially, since I own every node in my own box), and up_touch[k] must point at
    // the SAME node as owned[k] in my own `touch` array.
    const RbdmkNodeRoute* self_rt = find_route(Sr, (int) r);
    if (Sr.owned.empty()) {
      CHECK_TRUE(self_rt == nullptr || self_rt->down_owned.empty());
    } else {
      CHECK_TRUE(self_rt != nullptr);
      if (self_rt) {
        CHECK_TRUE(self_rt->down_owned.size() == Sr.owned.size());
        for (size_t k = 0; k < self_rt->down_owned.size(); ++k)
          CHECK_TRUE(self_rt->down_owned[k] == (int) k);
        CHECK_TRUE(self_rt->up_touch.size() == Sr.owned.size());
        for (size_t k = 0; k < self_rt->up_touch.size() && k < Sr.owned.size(); ++k) {
          const int ti = self_rt->up_touch[k];
          const bool in_range = ti >= 0 && ti < (int) Sr.touch.size();
          CHECK_TRUE(in_range);
          if (in_range) CHECK_TRUE(Sr.touch[ti] == Sr.owned[k]);
        }
      }
    }
  }
  report(label, before);
}

// ---------------------------------------------------------------------------------------------
// Section E (plan Task 2 §2d, "active ring" and "seam flags"): for every rank with a nonempty
// owned box, ax_nbr/ax_self/seam_lo/seam_hi must match what is derived directly from
// RbdmkOwnerAxis::active (the ring the schedule is supposed to be reflecting), on every axis
// independently. For a rank with an EMPTY owned box (bn[d]==0 on some axis -- only possible when
// nproc[d] > n[d] on that axis, or a sufficiently lopsided cut), all six fields across all three
// axes must be uniformly invalid (plan Task 2 §2d's resolution: "any axis empty invalidates
// every ring", not a per-axis partial state) -- this is also where "inactive coordinates take no
// part in the ring" is exercised, since a sparse process grid is exactly what produces such
// ranks.
// ---------------------------------------------------------------------------------------------
void check_active_ring(const World& W, const char* label) {
  const int before = g_failures;
  const long tot = (long) W.pg[0] * W.pg[1] * W.pg[2];
  for (long r = 0; r < tot; ++r) {
    const RbdmkNodeSchedule& S = W.sched[r];
    const bool have_box = S.bn[0] > 0 && S.bn[1] > 0 && S.bn[2] > 0;
    if (!have_box) {
      for (int d = 0; d < 3; ++d) {
        CHECK_TRUE(!S.ax_self[d]);
        CHECK_TRUE(!S.seam_lo[d]);
        CHECK_TRUE(!S.seam_hi[d]);
        CHECK_TRUE(S.ax_nbr[d][0] == -1);
        CHECK_TRUE(S.ax_nbr[d][1] == -1);
      }
      // An empty owned box does NOT mean an empty schedule: a rank's cut interval always has
      // positive width on every axis (rbdmk_build_owner_axis validates this), and nodes tile
      // [0,L) with no gaps, so this rank still touches at least one node on every axis and Part
      // A of RbdmkNodeSchedule::build still produces at least one route for it -- see
      // rbdmk_nodeown.h's RbdmkNodeSchedule::routes comment.
      CHECK_TRUE(!S.routes.empty());
      continue;
    }
    const int myloc[3] = {W.coord[r][0], W.coord[r][1], W.coord[r][2]};
    for (int d = 0; d < 3; ++d) {
      const int pos = W.ax[d].pos_of_rank(myloc[d]);
      CHECK_TRUE(pos >= 0);    // have_box true => active on every axis
      const int m = W.ax[d].nblock();
      CHECK_TRUE(S.seam_lo[d] == (pos == 0));
      CHECK_TRUE(S.seam_hi[d] == (pos == m - 1));
      if (m == 1) {
        CHECK_TRUE(S.ax_self[d]);
        CHECK_TRUE(S.ax_nbr[d][0] == -1);
        CHECK_TRUE(S.ax_nbr[d][1] == -1);
      } else {
        CHECK_TRUE(!S.ax_self[d]);
        const int prev = (pos - 1 + m) % m, next = (pos + 1) % m;
        int c[3] = {myloc[0], myloc[1], myloc[2]};
        c[d] = W.ax[d].active[prev];
        const int expect_prev = W.rmap[flatten3(c, W.pg)];
        c[d] = W.ax[d].active[next];
        const int expect_next = W.rmap[flatten3(c, W.pg)];
        CHECK_TRUE(S.ax_nbr[d][0] == expect_prev);
        CHECK_TRUE(S.ax_nbr[d][1] == expect_next);
      }
    }
  }
  // Inactive-coordinate check: no coordinate outside ax[d].active ever appears as an ax_nbr
  // value paired with axis d, for ANY rank -- swept directly rather than trusted, even though
  // the loop above already builds ax_nbr from ax[d].active exclusively (belt-and-suspenders: a
  // regression that started reading raw procgrid+-1 instead of the ring would still be caught
  // here even if it happened to match ax[d].active by coincidence in one grid).
  for (long r = 0; r < tot; ++r) {
    const RbdmkNodeSchedule& S = W.sched[r];
    for (int d = 0; d < 3; ++d)
      for (int dir = 0; dir < 2; ++dir) {
        const int nbr = S.ax_nbr[d][dir];
        if (nbr < 0) continue;
        const int nc[3] = {W.coord[nbr][0], W.coord[nbr][1], W.coord[nbr][2]};
        const bool active_on_d =
            std::find(W.ax[d].active.begin(), W.ax[d].active.end(), nc[d]) != W.ax[d].active.end();
        CHECK_TRUE(active_on_d);
      }
  }
  report(label, before);
}

// ---------------------------------------------------------------------------------------------
// Section E2: the NONTRIVIAL ax_self case plan Task 2 §2b calls out explicitly -- "ax_self[d]
// means exactly one ACTIVE owner on that axis -- NOT procgrid[d]==1". procgrid[d]==1 makes
// ax_self trivially true (there is only one coordinate to be active) and is exercised in the
// pg=(1,2,3) World above; this checks the genuinely distinct case: procgrid[d]=3, but two of
// the three ranks own a sliver so thin (cut width 0.1 against node width h=1) that every node's
// overlap argmax goes to the third rank, collapsing nblock() to 1 despite nproc=3. cut =
// {0, 0.1, 0.2, 6.0}, nnode=6, h=1, L=6: rank 2's interval [0.2,6.0) beats ranks 0/1's slivers
// for every node's overlap by a wide margin, so active=[2] only.
// ---------------------------------------------------------------------------------------------
void check_ax_self_nontrivial() {
  const int before = g_failures;
  const int nnode = 6;
  const double L = 6.0;
  const int nproc = 3;
  const double cut[4] = {0.0, 0.1, 0.2, 6.0};

  RbdmkOwnerAxis A;
  rbdmk_build_owner_axis(A, nproc, cut, nnode, L);
  CHECK_TRUE(A.nblock() == 1);
  CHECK_TRUE(A.active[0] == 2);
  rbdmk_build_touch(A, 0.05, L);

  RbdmkNodeGrid g;
  const int nroot[3] = {nnode, 2, 2};
  g.init(nroot, 1.0, 0);
  RbdmkOwnerAxis ax[3];
  ax[0] = A;
  for (int d = 1; d < 3; ++d) {
    std::vector<double> cutd = make_cuts(2, g.n[d] * g.h, false);
    rbdmk_build_owner_axis(ax[d], 2, cutd.data(), g.n[d], g.n[d] * g.h);
    rbdmk_build_touch(ax[d], 0.05, g.n[d] * g.h);
  }
  const int procgrid[3] = {nproc, 2, 2};
  std::vector<int> rmap = rank_map_identity(procgrid);

  // Coordinate 2 on axis 0 (the sole active owner): must see ax_self[0]==true despite nproc=3.
  {
    const int myloc[3] = {2, 0, 0};
    RbdmkNodeSchedule S;
    S.build(g, ax, procgrid, myloc, rmap.data());
    CHECK_TRUE(S.bn[0] > 0);
    CHECK_TRUE(S.ax_self[0]);
    CHECK_TRUE(S.seam_lo[0] && S.seam_hi[0]);
    CHECK_TRUE(S.ax_nbr[0][0] == -1 && S.ax_nbr[0][1] == -1);
  }
  // Coordinates 0 and 1 on axis 0 own nothing there (RbdmkOwnerAxis::pos_of_rank == -1) despite
  // having ordinary, nonzero-width, valid cut intervals -- this is exactly the "owns zero
  // nodes, not a degenerate cut" case rbdmk_nodeown.h's RbdmkOwnerAxis::pos_of_rank documents.
  for (int r0 : {0, 1}) {
    const int myloc[3] = {r0, 0, 0};
    RbdmkNodeSchedule S;
    S.build(g, ax, procgrid, myloc, rmap.data());
    CHECK_TRUE(S.bn[0] == 0);
    CHECK_TRUE(!S.ax_self[0]);
    CHECK_TRUE(S.ax_nbr[0][0] == -1 && S.ax_nbr[0][1] == -1);
  }

  report("ax_self: exactly-one-ACTIVE-owner (nproc=3, two slivers collapse to nblock()==1) is "
         "distinct from procgrid[d]==1",
         before);
}

}    // namespace

// ---------------------------------------------------------------------------------------------
// Section C (plan Task 2 §2d): 20000 random atoms, placed uniformly in one rank's real
// (cut-based) subdomain, each displaced by a random vector of Euclidean norm <= max_excursion,
// wrapped into [0,L)^3, and checked against that rank's FULL 3D RbdmkNodeSchedule::touch. This
// SUPPLEMENTS Sections A/B's deterministic cases (GC: "random tests must supplement, not
// replace"); in particular it is the only place a genuinely 3D, non-axis-aligned excursion is
// exercised, and the only place the header's warning about the L-infinity box being conservative
// relative to the true L2 ball is actually tested (every displacement sampled here has ||dx||_2
// <= max_excursion by construction, including a stressed subset sampled at exactly the
// boundary, ||dx||_2 == max_excursion).
//
// A companion RED (plan Task 2 §2d): rebuild the SAME rank's schedule with max_excursion
// forced to 0 while the atoms are STILL displaced by the ORIGINAL nonzero max_excursion --
// coverage must then measurably fail for a nontrivial fraction of the 20000 atoms (reported, not
// merely asserted nonzero, per the task instruction to "report the numbers").
// ---------------------------------------------------------------------------------------------
namespace {

void check_random_coverage() {
  const int before_all = g_failures;
  const int nroot[3] = {4, 6, 5};
  const int level = 1;
  const double rc = 1.7;
  const int pg[3] = {3, 2, 2};
  const double max_excursion_frac = 1.5;    // in units of h, chosen so the ball reaches past a
                                             // rank's own subdomain edge for a realistic fraction
                                             // of uniformly-sampled starting points

  RbdmkNodeGrid g;
  g.init(nroot, rc, level);
  const double h = g.h;
  const double max_excursion = max_excursion_frac * h;

  std::vector<double> cuts[3];
  const double Ld[3] = {g.n[0] * h, g.n[1] * h, g.n[2] * h};
  for (int d = 0; d < 3; ++d) {
    // Skewed (quadratic-bump) cuts, same shape used throughout the project, so the subdomain
    // under test is not a suspiciously convenient uniform box.
    const int npd = pg[d];
    cuts[d].resize(npd + 1);
    for (int i = 0; i <= npd; ++i) {
      const double f = (double) i / (double) npd;
      cuts[d][i] = Ld[d] * (f + 0.2 * f * (1.0 - f));
    }
  }

  RbdmkOwnerAxis ax[3];
  for (int d = 0; d < 3; ++d) {
    rbdmk_build_owner_axis(ax[d], pg[d], cuts[d].data(), g.n[d], Ld[d]);
    rbdmk_build_touch(ax[d], max_excursion, Ld[d]);
  }

  const int myloc[3] = {1, 1, 0};    // an interior-ish rank, arbitrary but fixed for reproducibility
  std::vector<int> rmap(pg[0] * pg[1] * pg[2]);
  for (int i = 0; i < pg[0]; ++i)
    for (int j = 0; j < pg[1]; ++j)
      for (int k = 0; k < pg[2]; ++k) rmap[(i * pg[1] + j) * pg[2] + k] = (i * pg[1] + j) * pg[2] + k;
  RbdmkNodeSchedule S;
  S.build(g, ax, pg, myloc, rmap.data());

  std::mt19937 rng(20260806u);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> gauss(0.0, 1.0);

  const double lo[3] = {cuts[0][myloc[0]], cuts[1][myloc[1]], cuts[2][myloc[2]]};
  const double hi[3] = {cuts[0][myloc[0] + 1], cuts[1][myloc[1] + 1], cuts[2][myloc[2] + 1]};

  const int N = 20000;
  long missed = 0;
  for (int a = 0; a < N; ++a) {
    double x0[3];
    for (int d = 0; d < 3; ++d) x0[d] = lo[d] + u01(rng) * (hi[d] - lo[d]);

    double dir[3] = {gauss(rng), gauss(rng), gauss(rng)};
    double norm = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if (norm < 1e-12) norm = 1.0;
    for (int d = 0; d < 3; ++d) dir[d] /= norm;
    // Stress the exact boundary ||dx||_2 == max_excursion on 1 in 5 atoms; otherwise sample the
    // radius uniformly in [0, max_excursion].
    const double radius = (a % 5 == 0) ? max_excursion : max_excursion * u01(rng);

    long nid = 0;
    {
      int c[3];
      for (int d = 0; d < 3; ++d) {
        const double xw = wrap_L(x0[d] + dir[d] * radius, Ld[d]);
        int idx = (int) std::floor(xw / h);
        if (idx >= g.n[d]) idx = g.n[d] - 1;
        if (idx < 0) idx = 0;
        c[d] = idx;
      }
      nid = g.id(c[0], c[1], c[2]);
    }
    const bool ok = std::binary_search(S.touch.begin(), S.touch.end(), nid);
    if (!ok) ++missed;
  }

  CHECK_TRUE(missed == 0);
  char label[160];
  std::snprintf(label, sizeof label,
                "random coverage: 20000 atoms, rank (%d,%d,%d), max_excursion=%.3g*h, missed=%ld",
                myloc[0], myloc[1], myloc[2], max_excursion_frac, missed);
  report(label, before_all);
}

void check_red_random_coverage() {
  const int nroot[3] = {4, 6, 5};
  const int level = 1;
  const double rc = 1.7;
  const int pg[3] = {3, 2, 2};
  const double max_excursion_frac = 1.5;

  RbdmkNodeGrid g;
  g.init(nroot, rc, level);
  const double h = g.h;
  const double max_excursion = max_excursion_frac * h;

  std::vector<double> cuts[3];
  const double Ld[3] = {g.n[0] * h, g.n[1] * h, g.n[2] * h};
  for (int d = 0; d < 3; ++d) {
    const int npd = pg[d];
    cuts[d].resize(npd + 1);
    for (int i = 0; i <= npd; ++i) {
      const double f = (double) i / (double) npd;
      cuts[d][i] = Ld[d] * (f + 0.2 * f * (1.0 - f));
    }
  }

  // RED: build touch with excursion forced to 0, everything else identical to check_random_
  // coverage above.
  RbdmkOwnerAxis ax[3];
  for (int d = 0; d < 3; ++d) {
    rbdmk_build_owner_axis(ax[d], pg[d], cuts[d].data(), g.n[d], Ld[d]);
    rbdmk_build_touch(ax[d], 0.0, Ld[d]);
  }

  const int myloc[3] = {1, 1, 0};
  std::vector<int> rmap(pg[0] * pg[1] * pg[2]);
  for (int i = 0; i < pg[0]; ++i)
    for (int j = 0; j < pg[1]; ++j)
      for (int k = 0; k < pg[2]; ++k) rmap[(i * pg[1] + j) * pg[2] + k] = (i * pg[1] + j) * pg[2] + k;
  RbdmkNodeSchedule S;
  S.build(g, ax, pg, myloc, rmap.data());

  std::mt19937 rng(20260806u);    // SAME seed as check_random_coverage: same 20000 atoms
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<double> gauss(0.0, 1.0);

  const double lo[3] = {cuts[0][myloc[0]], cuts[1][myloc[1]], cuts[2][myloc[2]]};
  const double hi[3] = {cuts[0][myloc[0] + 1], cuts[1][myloc[1] + 1], cuts[2][myloc[2] + 1]};

  const int N = 20000;
  long missed = 0;
  for (int a = 0; a < N; ++a) {
    double x0[3];
    for (int d = 0; d < 3; ++d) x0[d] = lo[d] + u01(rng) * (hi[d] - lo[d]);
    double dir[3] = {gauss(rng), gauss(rng), gauss(rng)};
    double norm = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if (norm < 1e-12) norm = 1.0;
    for (int d = 0; d < 3; ++d) dir[d] /= norm;
    const double radius = (a % 5 == 0) ? max_excursion : max_excursion * u01(rng);

    long nid = 0;
    {
      int c[3];
      for (int d = 0; d < 3; ++d) {
        const double xw = wrap_L(x0[d] + dir[d] * radius, Ld[d]);
        int idx = (int) std::floor(xw / h);
        if (idx >= g.n[d]) idx = g.n[d] - 1;
        if (idx < 0) idx = 0;
        c[d] = idx;
      }
      nid = g.id(c[0], c[1], c[2]);
    }
    const bool ok = std::binary_search(S.touch.begin(), S.touch.end(), nid);
    if (!ok) ++missed;
  }

  std::printf(
      "RED numbers: random coverage with max_excursion forced to 0 (same 20000 atoms, same "
      "seed, actual displacement radius up to %.3g*h): missed=%ld / %d\n",
      max_excursion_frac, missed, N);

  const int before = g_failures;
  CHECK_TRUE(missed > 0);    // the RED must actually fire
  report("RED: max_excursion forced to 0 makes the 3D random-atom coverage check FAIL", before);
}

}    // namespace

// ---------------------------------------------------------------------------------------------
// Section F (plan Task 2 §2d, "monotonicity in max_excursion"): touch(0) subset-of
// touch(h/2) subset-of touch(2h), and at L/2 every rank touches every node. 1D, on
// RbdmkOwnerAxis::touch directly -- monotonicity is fundamentally a per-axis claim (the
// expansion only ever grows with max_excursion, on each axis independently; composing three
// axes into a 3D touch set via Cartesian product, as RbdmkNodeSchedule::build does, preserves
// any per-axis subset relation automatically, so there is nothing 3D-specific left to check
// here that isn't already covered by Section C's 3D exercise of the SAME axis-level machinery).
// ---------------------------------------------------------------------------------------------
namespace {

void check_monotonicity() {
  const int before = g_failures;
  const int nnode = 10;
  const double L = 17.0;    // deliberately not a multiple of nnode's spacing in any tidy way
  const int nproc = 4;
  const std::vector<double> cut = make_cuts(nproc, L, /*skewed=*/true);
  const double h = L / nnode;

  RbdmkOwnerAxis A0, Ah2, Ah, A2h, AL2;
  rbdmk_build_owner_axis(A0, nproc, cut.data(), nnode, L);
  rbdmk_build_owner_axis(Ah2, nproc, cut.data(), nnode, L);
  rbdmk_build_owner_axis(Ah, nproc, cut.data(), nnode, L);
  rbdmk_build_owner_axis(A2h, nproc, cut.data(), nnode, L);
  rbdmk_build_owner_axis(AL2, nproc, cut.data(), nnode, L);
  rbdmk_build_touch(A0, 0.0, L);
  rbdmk_build_touch(Ah2, h / 2.0, L);
  rbdmk_build_touch(Ah, h, L);
  rbdmk_build_touch(A2h, 2.0 * h, L);
  rbdmk_build_touch(AL2, L / 2.0, L);

  for (int i = 0; i < nnode; ++i) {
    for (int r : A0.touch[i])
      CHECK_TRUE(std::binary_search(Ah2.touch[i].begin(), Ah2.touch[i].end(), r));
    for (int r : Ah2.touch[i])
      CHECK_TRUE(std::binary_search(Ah.touch[i].begin(), Ah.touch[i].end(), r));
    for (int r : Ah.touch[i])
      CHECK_TRUE(std::binary_search(A2h.touch[i].begin(), A2h.touch[i].end(), r));
    for (int r : A2h.touch[i])
      CHECK_TRUE(std::binary_search(AL2.touch[i].begin(), AL2.touch[i].end(), r));
    // At L/2, every node's touch list is every rank -- the whole-axis case in rbdmk_build_touch.
    CHECK_TRUE((int) AL2.touch[i].size() == nproc);
  }
  report("monotonicity: touch(0) subset touch(h/2) subset touch(h) subset touch(2h) subset "
         "touch(L/2)==every rank",
         before);
}

}    // namespace

int main() {
  check_boundary_coverage();
  check_touch_zero_measure_excluded();
  check_red_zero_excursion();
  check_random_coverage();
  check_red_random_coverage();
  check_monotonicity();

  {
    World W;
    const int nroot[3] = {4, 6, 5};
    const int pg[3] = {3, 2, 2};
    RbdmkNodeGrid g0;
    g0.init(nroot, 1.7, 1);
    std::vector<double> cuts[3];
    for (int d = 0; d < 3; ++d) cuts[d] = make_cuts(pg[d], g0.n[d] * g0.h, /*skewed=*/true);
    std::vector<int> rmap = rank_map_identity(pg);
    build_world(W, nroot, 1, 1.7, pg, cuts, 1.5 * g0.h, rmap);
    check_route_symmetry(W, "route symmetry: nroot=(4,6,5) level=1 pg=(3,2,2) identity map, "
                           "skewed cuts, m=1.5h");
    check_active_ring(W, "active ring/seam: nroot=(4,6,5) level=1 pg=(3,2,2) identity map, "
                        "skewed cuts, m=1.5h");
  }

  {
    World W;
    const int nroot[3] = {4, 6, 5};
    const int pg[3] = {3, 2, 2};
    RbdmkNodeGrid g0;
    g0.init(nroot, 1.7, 1);
    std::vector<double> cuts[3];
    for (int d = 0; d < 3; ++d) cuts[d] = make_cuts(pg[d], g0.n[d] * g0.h, /*skewed=*/false);
    std::vector<int> rmap = rank_map_shuffled(pg);
    build_world(W, nroot, 1, 1.7, pg, cuts, 2.0 * g0.h, rmap);
    check_route_symmetry(W, "route symmetry: nroot=(4,6,5) level=1 pg=(3,2,2) shuffled map, "
                           "uniform cuts, m=2h");
    check_active_ring(W, "active ring/seam: nroot=(4,6,5) level=1 pg=(3,2,2) shuffled map, "
                        "uniform cuts, m=2h");
  }

  {
    // Sparse axis: nproc[0]=8 > n[0]=4 on axis 0, so several processor-grid coordinates on that
    // axis own zero nodes -- exactly the configuration the active-owner ring exists for.
    World W;
    const int nroot[3] = {4, 4, 4};
    const int pg[3] = {8, 2, 2};
    RbdmkNodeGrid g0;
    g0.init(nroot, 1.0, 0);
    std::vector<double> cuts[3];
    for (int d = 0; d < 3; ++d) cuts[d] = make_cuts(pg[d], g0.n[d] * g0.h, /*skewed=*/false);
    std::vector<int> rmap = rank_map_identity(pg);
    build_world(W, nroot, 0, 1.0, pg, cuts, g0.h, rmap);
    check_route_symmetry(
        W, "route symmetry: nroot=(4,4,4) level=0 pg=(8,2,2) SPARSE axis 0, identity map, m=h");
    check_active_ring(
        W, "active ring/seam: nroot=(4,4,4) level=0 pg=(8,2,2) SPARSE axis 0, identity map, m=h");
  }

  {
    // None of the three World configurations above ever produce nblock()==1 on any axis (all
    // their axes have nproc <= n, with cuts close enough to uniform that no rank's block
    // collapses to nothing) -- verified by direct inspection while writing this test. So
    // ax_self is NEVER true anywhere in the checks above, and the `if (m==1) ax_self[d]=true`
    // branch in RbdmkNodeSchedule::build is untested by them. Fixed here with procgrid[0]==1 --
    // the TRIVIAL way to force nblock()==1 on an axis (only one coordinate exists, so it is
    // trivially the only active one) -- giving every rank ax_self[0]==true, seam_lo[0]==
    // seam_hi[0]==true, and ax_nbr[0][*]==-1, exercised across every rank in a real World.
    World W;
    const int nroot[3] = {4, 6, 5};
    const int pg[3] = {1, 2, 3};
    RbdmkNodeGrid g0;
    g0.init(nroot, 1.3, 1);
    std::vector<double> cuts[3];
    for (int d = 0; d < 3; ++d) cuts[d] = make_cuts(pg[d], g0.n[d] * g0.h, /*skewed=*/true);
    std::vector<int> rmap = rank_map_identity(pg);
    build_world(W, nroot, 1, 1.3, pg, cuts, g0.h, rmap);
    check_route_symmetry(
        W, "route symmetry: nroot=(4,6,5) level=1 pg=(1,2,3) axis0 trivially ax_self, m=h");
    check_active_ring(
        W, "active ring/seam: nroot=(4,6,5) level=1 pg=(1,2,3) axis0 trivially ax_self, m=h");
  }

  check_ax_self_nontrivial();

  std::printf("test_nodesched: %d configurations, %d failures\n", g_configs, g_failures);
  REPORT();
}
