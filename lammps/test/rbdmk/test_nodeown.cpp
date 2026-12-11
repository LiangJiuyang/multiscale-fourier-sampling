// Gate for Task 1 (docs/superpowers/plans/2026-08-06-pdmk-nodeowner-impl.md): the node grid and
// per-axis ownership that everything else in the static node-owner backend is built on. Pure
// geometry -- no MPI, no LAMMPS, serial and single-process by construction.
//
// The one claim this whole design rests on is that per-axis ownership (maximise overlap length
// on each of the three axes independently) is EXACTLY the same as 3D ownership (maximise
// overlap VOLUME over the full process grid), not an approximation of it. That equivalence
// holds because volume factors as a product of independent per-axis lengths -- see the
// rationale in rbdmk_nodeown.h -- and the brute-force cross-check below is what actually tests
// it, rather than trusting the argument.
//
// Configurations swept: nroot = {4,6,5} and {3,4,7} (deliberately unequal per axis, so nothing
// here can assume a cube), levels 0-2, uniform and skewed per-axis cuts, nproc 1-8 per axis
// (exercised both as single-axis sweeps for the per-axis invariants, and via a curated set of
// 3D process grids -- chosen to keep the brute-force cross-check cheap while still touching
// every value 1-8 on some axis -- for the argmax cross-check).
//
// Revision 2 (plan Task 1 §1c amendments) adds three things the original version missed:
//   (1) the brute-force reference's tie-break is on the COORDINATE tuple (r0,r1,r2), broken
//       lexicographically, never on a flattened rank id -- and is cross-checked against a
//       deliberately non-identity, non-monotone rank_of_gridcoord (see check_argmax_core /
//       check_nonidentity_rank_map) so this cannot silently regress to "smallest id" the way
//       it could when only an identity flattening was ever exercised;
//   (2) deterministic (not random) boundary tests pinning GC 6's half-open [a,b) overlap rule
//       exactly, including a zero-measure touch that must never count or win a tie
//       (check_boundary_intervals);
//   (3) a RED test for the strict-ascending cut contract at its exact boundary,
//       cut[r]==cut[r+1] (check_red_zero_width_cut).

#include "check.h"
#include "rbdmk_nodeown.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace LAMMPS_NS;

namespace {

int g_configs = 0;

// Prints one pass/fail line per configuration, from a before/after snapshot of check.h's
// global failure counter -- the same idiom test_halo.cpp uses for its per-configuration
// reporting, adapted to this file's serial (non-MPI) run.
void report(const char* name, int before) {
  std::printf("%s %s\n", g_failures == before ? "PASS" : "FAIL", name);
  ++g_configs;
}

// Per-axis cut array: nproc+1 ascending coordinates tiling [0,L). Uniform splits L into nproc
// equal pieces; skewed reuses test_halo.cpp's skew (a quadratic bump, f + 0.2*f*(1-f)) so this
// file exercises the SAME non-uniform shape the halo exchange gate already relies on, rather
// than inventing a second one that might accidentally be easier to get right.
std::vector<double> make_cuts(int nproc, double L, bool skewed) {
  std::vector<double> cut(nproc + 1);
  for (int i = 0; i <= nproc; ++i) {
    const double f = (double) i / (double) nproc;
    cut[i] = skewed ? L * (f + 0.2 * f * (1.0 - f)) : L * f;
  }
  return cut;
}

// Overlap length of [a,b) and [c,d), clamped to >=0 (disjoint intervals overlap by exactly
// zero, not a negative number -- callers rely on that to skip zero-contribution ranks cheaply).
// This implements GC 6's half-open rule exactly: hi > lo iff min(b,d) > max(a,c) iff
// `a < d && c < b`, i.e. a zero-measure touch (b==c or a==d) yields 0.0, not a spurious overlap.
double seg_overlap(double a, double b, double c, double d) {
  const double lo = std::max(a, c), hi = std::min(b, d);
  return hi > lo ? hi - lo : 0.0;
}

// A processor-grid-coordinate -> flattened-id map, standing in for LAMMPS's `comm->grid2proc`
// (Finding 1, plan Sec 1a). The production code (rbdmk_build_owner_axis) never calls anything
// like this -- it only ever produces per-axis COORDINATES -- but the brute-force 3D reference
// below needs one exactly once, at the very end, to turn a coordinate-space tie-break into a
// final rank id for comparison against `rank_of_gridcoord(composed per-axis owners)`.
using RankOfGridCoord = long (*)(const int pg[3], int r0, int r1, int r2);

// The identity flattening: (r0*pg[1]+r1)*pg[2]+r2. Using this as `rank_of_gridcoord` is exactly
// the case where "smallest flattened rank id" and "lexicographically smallest coordinate" agree
// -- which is why the original (round-1) version of this test, built only against this map,
// could not have distinguished the two tie-break rules.
long rank_identity(const int pg[3], int r0, int r1, int r2) {
  return ((long) r0 * pg[1] + r1) * pg[2] + r2;
}

// A deliberately non-identity, non-monotone map: flatten with the axis PRIORITY reversed
// (r2 most significant, r0 least) AND reverse the r0 digit within its own axis
// (pg[0]-1-r0 instead of r0). Still a bijection onto [0, pg[0]*pg[1]*pg[2]) for any pg (each
// digit is used exactly once, each with the correct modulus), but neither increasing nor
// decreasing in the identity-flattened index, and -- critically for Finding 1 -- it does NOT
// preserve lexicographic order on (r0,r1,r2): see check_nonidentity_rank_map() below for a
// worked numeric example where "lexicographically smallest coordinate" and "smallest
// rank_shuffled id" pick DIFFERENT tuples.
long rank_shuffled(const int pg[3], int r0, int r1, int r2) {
  return ((long) r2 * pg[1] + r1) * pg[0] + (pg[0] - 1 - r0);
}

// ---------------------------------------------------------------------------------------------
// Section A: RbdmkNodeGrid -- shape, id/coord round trip, wrap/nshift agreement.
// ---------------------------------------------------------------------------------------------
void check_grid(const int nroot[3], int level, const char* label) {
  const int before = g_failures;
  RbdmkNodeGrid g;
  const double rc = 1.7;    // arbitrary and non-integer, so nothing here can pass by rc==1 luck
  g.init(nroot, rc, level);

  for (int d = 0; d < 3; ++d) CHECK_TRUE(g.n[d] == (nroot[d] << level));
  CHECK_CLOSE(g.h, rc / (double) (1 << level), 1e-15);
  CHECK_TRUE(g.nnode() == (long) g.n[0] * g.n[1] * g.n[2]);

  // id()/coord() round trip over the WHOLE grid, not a sample -- this grid is small enough
  // (<=7680 nodes at the largest nroot/level combo under test) that exhaustive is cheap and
  // catches an off-by-one on any single axis that a sample could miss.
  for (int i = 0; i < g.n[0]; ++i)
    for (int j = 0; j < g.n[1]; ++j)
      for (int k = 0; k < g.n[2]; ++k) {
        const long nid = g.id(i, j, k);
        CHECK_TRUE(nid >= 0 && nid < g.nnode());
        int c[3];
        g.coord(nid, c);
        CHECK_TRUE(c[0] == i && c[1] == j && c[2] == k);
      }

  // wrap()/nshift() must agree over the ONLY range the +-1 colleague stencil ever produces:
  // i in [-1, n[d]]. nshift is documented as correct only there (see rbdmk_nodeown.h) -- this
  // is the check that holds it to that contract.
  for (int d = 0; d < 3; ++d)
    for (int i = -1; i <= g.n[d]; ++i) {
      const int w = g.wrap(d, i);
      const int s = g.nshift(d, i);
      CHECK_TRUE(w >= 0 && w < g.n[d]);
      CHECK_TRUE(s >= -1 && s <= 1);
      CHECK_TRUE(i == w + s * g.n[d]);
    }

  report(label, before);
}

// ---------------------------------------------------------------------------------------------
// Section B: RbdmkOwnerAxis -- partition, contiguity, pos_of_rank, over one axis at a time,
// swept over nproc = 1..8 (Task 1's required per-axis range) for every axis of the grid.
// ---------------------------------------------------------------------------------------------
void check_axis_properties(const int nroot[3], int level, bool skewed, const char* label) {
  const int before = g_failures;
  RbdmkNodeGrid g;
  g.init(nroot, 1.7, level);

  for (int axis = 0; axis < 3; ++axis) {
    const int n = g.n[axis];
    const double L = n * g.h;
    for (int nproc = 1; nproc <= 8; ++nproc) {
      std::vector<double> cut = make_cuts(nproc, L, skewed);
      RbdmkOwnerAxis A;
      rbdmk_build_owner_axis(A, nproc, cut.data(), n, L);

      CHECK_TRUE(A.owner.size() == (size_t) n);
      CHECK_TRUE((int) A.blo.size() == A.nblock());
      CHECK_TRUE((int) A.bhi.size() == A.nblock());
      CHECK_TRUE((int) A.active.size() == A.nblock());

      // owner[] is non-decreasing (rbdmk_build_owner_axis already asserts this internally and
      // would have thrown; re-checking here is cheap and pins the OBSERVABLE array, not just
      // the fact that construction didn't throw).
      for (int i = 1; i < n; ++i) CHECK_TRUE(A.owner[i] >= A.owner[i - 1]);

      // Partition: blocks are contiguous, ascending, non-overlapping, and cover [0,n) exactly.
      long covered = 0;
      for (int b = 0; b < A.nblock(); ++b) {
        CHECK_TRUE(A.blo[b] <= A.bhi[b]);
        covered += A.bhi[b] - A.blo[b] + 1;
        if (b == 0) {
          CHECK_TRUE(A.blo[b] == 0);
        } else {
          CHECK_TRUE(A.blo[b] == A.bhi[b - 1] + 1);    // contiguous, no gap and no overlap
          CHECK_TRUE(A.active[b] > A.active[b - 1]);   // strictly ascending rank coordinates
        }
        // Every node this block claims must actually name this block's rank as its owner.
        for (int i = A.blo[b]; i <= A.bhi[b]; ++i) CHECK_TRUE(A.owner[i] == A.active[b]);
      }
      if (A.nblock() > 0) CHECK_TRUE(A.bhi[A.nblock() - 1] == n - 1);
      CHECK_TRUE(covered == n);

      // pos_of_rank: -1 exactly for ranks that own nothing on this axis. nproc sweeping past n
      // guarantees this fires (nproc=8 against n as small as 4 or 5 here), but it is checked
      // for every rank at every nproc, not just the ones expected to be empty.
      for (int r = 0; r < nproc; ++r) {
        const int p = A.pos_of_rank(r);
        bool inActive = false;
        for (int a : A.active)
          if (a == r) inActive = true;
        if (inActive) {
          CHECK_TRUE(p >= 0 && A.active[p] == r);
        } else {
          CHECK_TRUE(p == -1);
        }
      }
    }
  }
  report(label, before);
}

// ---------------------------------------------------------------------------------------------
// Section C: the brute-force 3D argmax cross-check. This is the claim the whole per-axis
// design rests on, so it is checked directly rather than trusted: for every node, build the
// full 3D overlap VOLUME against every rank in the process grid, and confirm the argmax equals
// the rank composed from the three independent per-axis owners.
//
// Finding 1 (plan Sec 1a): the tie-break inside the brute force below is on the COORDINATE
// tuple (r0,r1,r2) -- via loop order (r0 outermost, r1, r2 innermost, all ascending) plus a
// strict `>` improvement test, which is exactly a lexicographic-on-coordinates argmax and never
// looks at any flattened id while deciding a tie. `rank_of_gridcoord` (`rof`) is applied only
// ONCE, at the very end, to turn the winning COORDINATE into a rank id for comparison -- never
// used to drive the tie-break itself. This is what makes it safe to plug in a non-identity
// `rof` (check_nonidentity_rank_map below) and still get the right answer.
// ---------------------------------------------------------------------------------------------
void check_argmax_core(const RbdmkNodeGrid& g, const std::vector<double> cut[3], const int pg[3],
                       RankOfGridCoord rof, const char* label) {
  const int before = g_failures;

  RbdmkOwnerAxis ax[3];
  for (int d = 0; d < 3; ++d)
    rbdmk_build_owner_axis(ax[d], pg[d], cut[d].data(), g.n[d], cut[d][pg[d]]);

  // Volume-tie tolerance relative to a node's volume, matching the "relative 1e-12" tie
  // definition used for the per-axis cuts themselves; the extra margin (1e-9 instead of
  // 1e-12) absorbs the roundoff a product of three subtractions accumulates, which the
  // per-axis eps (a single subtraction) does not need to budget for.
  const double vol_eps = 1e-9 * g.h * g.h * g.h;

  for (int i = 0; i < g.n[0]; ++i) {
    const double a0 = i * g.h, b0 = (i + 1) * g.h;
    for (int j = 0; j < g.n[1]; ++j) {
      const double a1 = j * g.h, b1 = (j + 1) * g.h;
      for (int k = 0; k < g.n[2]; ++k) {
        const double a2 = k * g.h, b2 = (k + 1) * g.h;

        const long composed = rof(pg, ax[0].owner[i], ax[1].owner[j], ax[2].owner[k]);

        double best = -1.0;
        int bestc[3] = {0, 0, 0};    // winning COORDINATE tuple, not a flattened id
        for (int r0 = 0; r0 < pg[0]; ++r0) {
          const double ov0 = seg_overlap(a0, b0, cut[0][r0], cut[0][r0 + 1]);
          if (ov0 <= 0.0) continue;
          for (int r1 = 0; r1 < pg[1]; ++r1) {
            const double ov1 = seg_overlap(a1, b1, cut[1][r1], cut[1][r1 + 1]);
            if (ov1 <= 0.0) continue;
            for (int r2 = 0; r2 < pg[2]; ++r2) {
              const double ov2 = seg_overlap(a2, b2, cut[2][r2], cut[2][r2 + 1]);
              if (ov2 <= 0.0) continue;
              const double vol = ov0 * ov1 * ov2;
              // Strict improvement only -- ties keep whichever (r0,r1,r2) was seen FIRST in
              // this ascending nested loop, i.e. the lexicographically smallest coordinate.
              // rof() is deliberately not consulted here.
              if (vol > best + vol_eps) {
                best = vol;
                bestc[0] = r0;
                bestc[1] = r1;
                bestc[2] = r2;
              }
            }
          }
        }
        const long bestrank = rof(pg, bestc[0], bestc[1], bestc[2]);
        CHECK_TRUE(bestrank == composed);
      }
    }
  }
  report(label, before);
}

void check_brute_force_argmax(const int nroot[3], int level, bool skewed, const int pg[3],
                              const char* label) {
  RbdmkNodeGrid g;
  g.init(nroot, 1.7, level);
  std::vector<double> cut[3];
  for (int d = 0; d < 3; ++d) cut[d] = make_cuts(pg[d], g.n[d] * g.h, skewed);
  check_argmax_core(g, cut, pg, rank_identity, label);
}

// ---------------------------------------------------------------------------------------------
// Section C2 (Finding 1): a non-identity, non-monotone rank_of_gridcoord, chosen so that a
// lexicographic-coordinate tie-break and a smallest-flattened-id tie-break pick DIFFERENT
// ranks -- proving the two are not interchangeable, and that this file's reference must (and
// does) use the former.
//
// Grid: nroot=(4,4,4), level=0, rc=1.0 -> n=(4,4,4), h=1, L=4 on every axis. Process grid
// pg=(2,2,2). Axis 0 uses the SAME tie construction as check_tie() (cut={0,2.5,4}): node index
// 2 ([2,3)) is split exactly 50/50 between rank 0 and rank 1 on axis 0. Axes 1 and 2 use
// boundary-aligned cuts ({0,2,4}) so every node has a UNIQUE per-axis owner there -- the only
// genuine 3D tie in the whole grid is at i==2, for every (j,k).
//
// At any such tied node, the two candidate 3D coordinates are A=(0,r1*,r2*) and B=(1,r1*,r2*)
// with r1*,r2* unique. Lexicographically A < B (first coordinate 0 < 1), so the correct owner
// is A, which is exactly what the per-axis composition (owner0[2]==0, the smaller tied
// coordinate) produces. But rank_shuffled(pg,0,r1*,r2*) = (r2**2+r1*)*2 + 1 while
// rank_shuffled(pg,1,r1*,r2*) = (r2**2+r1*)*2 + 0 -- i.e. rank_shuffled(B) < rank_shuffled(A).
// A "smallest flattened id" tie-break using rank_shuffled would therefore pick B, the WRONG
// coordinate. check_argmax_core's lexicographic-on-coordinates tie-break picks A, then maps
// through rank_shuffled -- matching the production composition. See the fix report for the
// verification that reverting to smallest-shuffled-id here actually makes this test fail.
// ---------------------------------------------------------------------------------------------
void check_nonidentity_rank_map() {
  const int nroot[3] = {4, 4, 4};
  RbdmkNodeGrid g;
  g.init(nroot, 1.0, 0);
  const int pg[3] = {2, 2, 2};
  std::vector<double> cut[3];
  cut[0] = {0.0, 2.5, 4.0};    // tie at node index 2 on axis 0
  cut[1] = {0.0, 2.0, 4.0};    // boundary-aligned, unique owner everywhere
  cut[2] = {0.0, 2.0, 4.0};    // boundary-aligned, unique owner everywhere
  check_argmax_core(g, cut, pg, rank_shuffled,
                    "nonidentity rank_of_gridcoord: coordinate-lexicographic tie composed "
                    "correctly through a non-identity map");
}

// ---------------------------------------------------------------------------------------------
// Section D: ties resolve to the smaller rank coordinate, at a cut placed exactly on a node
// centre (per the task resolution: nnode nodes of width h, L = nnode*h, a cut at (k+0.5)*h
// splits node k exactly 50/50 between ranks k's two neighbours -- here nnode=4, k=2, cut =
// {0, 2.5, 4} with h=1, so node 2 spans [2,3] and both ranks overlap it by exactly 0.5).
// ---------------------------------------------------------------------------------------------
void check_tie() {
  const int before = g_failures;
  const int nnode = 4;
  const double L = 4.0;    // h = L/nnode = 1
  const double cut[3] = {0.0, 2.5, 4.0};
  RbdmkOwnerAxis A;
  rbdmk_build_owner_axis(A, 2, cut, nnode, L);
  CHECK_TRUE(A.owner[0] == 0);    // [0,1): entirely rank 0, no tie
  CHECK_TRUE(A.owner[1] == 0);    // [1,2): entirely rank 0, no tie
  CHECK_TRUE(A.owner[2] == 0);    // [2,3): exact 0.5/0.5 tie -> smaller rank (0) wins
  CHECK_TRUE(A.owner[3] == 1);    // [3,4): entirely rank 1, no tie
  report("tie: cut on node centre resolves to smaller rank", before);
}

// ---------------------------------------------------------------------------------------------
// Section D2 (Finding 2, plan Sec 1b, GC 6): half-open interval semantics, pinned with
// deterministic cases -- not random, since the plan requires these exact boundaries checked,
// not sampled. [a,b) overlaps [c,d) iff `a < d && c < b`; a zero-measure touch (b==c or a==d)
// is NOT an overlap and must not be picked as an owner or enter a tie.
// ---------------------------------------------------------------------------------------------
void check_boundary_intervals() {
  const int before = g_failures;

  // (1) A node boundary exactly coincides with a processor boundary. nnode=4, h=1, L=4,
  // nproc=2, cut={0,2,4}: x=2 is simultaneously node1's right edge, node2's left edge, and the
  // rank0/rank1 cut. Node1 = [1,2) touches rank1 = [2,4) at exactly x=2 (overlap length 0, not
  // counted); node2 = [2,3) touches rank0 = [0,2) at exactly x=2 (also 0, not counted).
  {
    const double cut[3] = {0.0, 2.0, 4.0};
    RbdmkOwnerAxis A;
    rbdmk_build_owner_axis(A, 2, cut, 4, 4.0);
    CHECK_TRUE(A.owner[0] == 0);    // [0,1): fully rank0
    CHECK_TRUE(A.owner[1] == 0);    // [1,2): fully rank0; zero-measure touch with rank1 at x=2
    CHECK_TRUE(A.owner[2] == 1);    // [2,3): fully rank1; zero-measure touch with rank0 at x=2
    CHECK_TRUE(A.owner[3] == 1);    // [3,4): fully rank1
  }

  // (2) A processor boundary at 0 and at L -- the domain's own edges. nnode=3, h=1, L=3,
  // nproc=3, cut={0,1,2,3}: every cut lands on a node boundary, so the edge nodes have no
  // phantom rank "before 0" or "after L" to spuriously prefer, and must resolve to the ranks
  // that actually own them.
  {
    const double cut[4] = {0.0, 1.0, 2.0, 3.0};
    RbdmkOwnerAxis A;
    rbdmk_build_owner_axis(A, 3, cut, 3, 3.0);
    CHECK_TRUE(A.owner[0] == 0);    // node at the domain's lower edge, cut[0]==0
    CHECK_TRUE(A.owner[2] == 2);    // node at the domain's upper edge, cut[nproc]==L
  }

  // (3) A node whose overlap with one candidate rank is exactly zero-measure, placed alongside
  // a genuine tie between two OTHER ranks -- so a buggy `>=` (instead of `>`) or a sign error
  // in the eps tolerance would let the zero-measure candidate corrupt or win the tie. nnode=2,
  // h=1, L=2, nproc=3, cut={0,0.5,1,2}: node0=[0,1) overlaps rank0=[0,0.5) by 0.5 and
  // rank1=[0.5,1) by 0.5 (a genuine 0.5/0.5 tie -> smaller rank wins), while rank2=[1,2) touches
  // node0 at exactly x=1 (overlap 0, must not enter the tie at all). node1=[1,2) is fully
  // rank2's, touching rank1 at exactly x=1 (overlap 0, must not win over rank2's full overlap).
  {
    const double cut[4] = {0.0, 0.5, 1.0, 2.0};
    RbdmkOwnerAxis A;
    rbdmk_build_owner_axis(A, 3, cut, 2, 2.0);
    CHECK_TRUE(A.owner[0] == 0);    // 0.5/0.5 tie between rank0/rank1; rank2's zero-measure
                                     // touch at x=1 does not participate
    CHECK_TRUE(A.owner[1] == 2);    // [1,2): fully rank2; zero-measure touch with rank1 at x=1
  }

  report("boundary: half-open [a,b) interval semantics (node/processor boundary coincidence, "
         "domain edges, zero-measure touch excluded)",
         before);
}

// ---------------------------------------------------------------------------------------------
// Section E (RED): a cut array that is not a legal decomposition of the axis must make
// rbdmk_build_owner_axis throw. Three ways to break it, each checked separately so a failure
// names which validation regressed.
// ---------------------------------------------------------------------------------------------
bool throws(int nproc, const double* cut, int nnode, double L) {
  RbdmkOwnerAxis A;
  try {
    rbdmk_build_owner_axis(A, nproc, cut, nnode, L);
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

void check_red_nonmonotone_cut() {
  const int before = g_failures;
  // cut[1] > cut[2]: not ascending. If this validation were removed, the overlap argmax would
  // be computed against a cut array that folds back on itself -- exactly the failure mode that
  // let an earlier version of test_halo.cpp silently double-own atoms instead of crashing.
  const double bad_order[4] = {0.0, 2.0, 1.0, 3.0};
  CHECK_TRUE(throws(3, bad_order, 4, 3.0));
  report("RED: non-ascending cut[] throws", before);
}

void check_red_bad_endpoints() {
  const int before = g_failures;
  const double bad_lo[4] = {0.5, 1.0, 2.0, 3.0};    // cut[0] != 0
  CHECK_TRUE(throws(3, bad_lo, 4, 3.0));
  const double bad_hi[4] = {0.0, 1.0, 2.0, 2.5};    // cut[nproc] != L
  CHECK_TRUE(throws(3, bad_hi, 4, 3.0));
  report("RED: cut[0]!=0 or cut[nproc]!=L throws", before);
}

// Finding 3: the strict-ascending contract must reject a zero-WIDTH rank (cut[r]==cut[r+1]) --
// a distinct failure mode from "rank owns zero NODES" (RbdmkOwnerAxis::pos_of_rank returning
// -1, e.g. whenever nproc > nnode), which is legal and unrelated. cut = {0,1,1,3}: rank 1 would
// have interval [1,1), width zero.
void check_red_zero_width_cut() {
  const int before = g_failures;
  const double cut[4] = {0.0, 1.0, 1.0, 3.0};
  CHECK_TRUE(throws(3, cut, 4, 3.0));
  report("RED: zero-width rank (cut[r]==cut[r+1]) throws", before);
}

}    // namespace

int main() {
  const int nroots[2][3] = {{4, 6, 5}, {3, 4, 7}};
  const bool cuttypes[2] = {false, true};    // uniform, skewed

  // Section A: grid shape / id-coord / wrap-nshift, every (nroot, level) combo.
  for (int r = 0; r < 2; ++r)
    for (int level = 0; level <= 2; ++level) {
      char label[96];
      std::snprintf(label, sizeof label, "grid nroot=(%d,%d,%d) level=%d", nroots[r][0],
                    nroots[r][1], nroots[r][2], level);
      check_grid(nroots[r], level, label);
    }

  // Section B: per-axis ownership invariants, every (nroot, level, cuttype) combo, sweeping
  // all 3 axes and nproc=1..8 inside.
  for (int r = 0; r < 2; ++r)
    for (int level = 0; level <= 2; ++level)
      for (int c = 0; c < 2; ++c) {
        char label[128];
        std::snprintf(label, sizeof label,
                      "axis props nroot=(%d,%d,%d) level=%d %s (nproc 1-8, all axes)",
                      nroots[r][0], nroots[r][1], nroots[r][2], level,
                      cuttypes[c] ? "skewed" : "uniform");
        check_axis_properties(nroots[r], level, cuttypes[c], label);
      }

  // Section C: brute-force 3D argmax cross-check. A curated set of process grids -- not the
  // full 8^3 cross product, which the brief asks to avoid -- chosen so every value 1-8 appears
  // on some axis, plus one grid ({8,8,8}) that is comfortably within nproc 1-8 per axis but
  // exercises the largest rank count under test. seg_overlap's early "continue" on zero
  // overlap keeps even that grid cheap: at most a handful of ranks ever overlap a given node
  // on any one axis, regardless of how many ranks that axis has in total.
  const int pg_list[][3] = {
      {1, 1, 1}, {2, 1, 1}, {1, 3, 1}, {1, 1, 4}, {5, 1, 1}, {1, 1, 6},
      {7, 1, 1}, {1, 8, 1}, {2, 3, 4}, {5, 3, 2}, {4, 3, 2}, {8, 8, 8},
  };
  const int n_pg = (int) (sizeof(pg_list) / sizeof(pg_list[0]));
  for (int r = 0; r < 2; ++r)
    for (int level = 0; level <= 2; ++level)
      for (int c = 0; c < 2; ++c)
        for (int p = 0; p < n_pg; ++p) {
          char label[160];
          std::snprintf(label, sizeof label,
                        "argmax nroot=(%d,%d,%d) level=%d %s pg=(%d,%d,%d)", nroots[r][0],
                        nroots[r][1], nroots[r][2], level, cuttypes[c] ? "skewed" : "uniform",
                        pg_list[p][0], pg_list[p][1], pg_list[p][2]);
          check_brute_force_argmax(nroots[r], level, cuttypes[c], pg_list[p], label);
        }

  // Section C2 (Finding 1): non-identity, non-monotone rank_of_gridcoord -- proves
  // coordinate-lexicographic tie-break and smallest-flattened-id tie-break are NOT
  // interchangeable, and that this file's reference uses the former.
  check_nonidentity_rank_map();

  // Section D: tie resolution.
  check_tie();

  // Section D2 (Finding 2): half-open interval semantics, deterministic boundary cases.
  check_boundary_intervals();

  // Section E: RED controls.
  check_red_nonmonotone_cut();
  check_red_bad_endpoints();
  check_red_zero_width_cut();

  std::printf("test_nodeown: %d configurations, %d failures\n", g_configs, g_failures);
  REPORT();
}
