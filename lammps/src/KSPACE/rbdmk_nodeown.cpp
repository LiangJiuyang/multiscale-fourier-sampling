#include "rbdmk_nodeown.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace LAMMPS_NS {

namespace {

// Half-open overlap test, Global Constraint 6 exactly: [a,b) overlaps [c,d) iff a<d && c<b. Used
// by both rbdmk_build_touch (this file) and, in spirit, rbdmk_build_owner_axis above -- kept as
// a separate tiny helper here rather than merged with that function's inline overlap-length
// computation, because touch only ever needs the boolean, never the length (there is no argmax
// to break ties for here: touch is a membership list, not a winner-take-all assignment).
bool overlap_half_open(double a, double b, double c, double d) { return a < d && c < b; }

}    // namespace

void RbdmkNodeGrid::init(const int nroot[3], double rc, int level) {
  for (int d = 0; d < 3; ++d) n[d] = nroot[d] << level;
  h = rc / (double) (1L << level);
}

long RbdmkNodeGrid::nnode() const { return (long) n[0] * (long) n[1] * (long) n[2]; }

long RbdmkNodeGrid::id(int i, int j, int k) const {
  return ((long) i * n[1] + j) * n[2] + k;
}

void RbdmkNodeGrid::coord(long nid, int c[3]) const {
  c[2] = (int) (nid % n[2]);
  nid /= n[2];
  c[1] = (int) (nid % n[1]);
  nid /= n[1];
  c[0] = (int) nid;
}

int RbdmkNodeGrid::wrap(int d, int i) const {
  int m = i % n[d];
  return m < 0 ? m + n[d] : m;
}

int RbdmkNodeGrid::nshift(int d, int i) const {
  // Valid only for i in [-1, n[d]] (see header): the +-1 stencil never asks for more, so a
  // three-way branch on the raw coordinate covers the whole contract without a division.
  if (i < 0) return -1;
  if (i >= n[d]) return 1;
  return 0;
}

int RbdmkOwnerAxis::pos_of_rank(int r) const {
  for (int i = 0; i < (int) active.size(); ++i)
    if (active[i] == r) return i;
  return -1;
}

void rbdmk_build_owner_axis(RbdmkOwnerAxis& A, int nproc, const double* cut, int nnode,
                            double L) {
  // Validate the cut array BEFORE trusting it for anything. A non-ascending cut array is not a
  // decomposition of [0,L) at all -- see the header for the history of what happens if this is
  // skipped (an earlier bug silently double-owned atoms instead of crashing).
  const double tol = 1e-12 * (L > 0.0 ? L : 1.0);
  if (std::fabs(cut[0] - 0.0) > tol)
    throw std::runtime_error("rbdmk_build_owner_axis: cut[0] != 0");
  if (std::fabs(cut[nproc] - L) > tol)
    throw std::runtime_error("rbdmk_build_owner_axis: cut[nproc] != L");
  for (int r = 0; r < nproc; ++r)
    if (!(cut[r + 1] > cut[r]))
      throw std::runtime_error(
          "rbdmk_build_owner_axis: cut[] is not strictly ascending -- not a decomposition");

  A.nproc = nproc;
  A.nnode = nnode;
  A.cut.assign(cut, cut + (nproc + 1));
  A.owner.assign(nnode, 0);

  const double h = L / (double) nnode;
  const double eps = 1e-12 * (L > 0.0 ? L : 1.0);
  for (int i = 0; i < nnode; ++i) {
    // Node i = [a,b). Half-open overlap with rank r's [cut[r],cut[r+1]) is
    // max(0, min(b,cut[r+1]) - max(a,cut[r])) -- see the header's GC 6 paragraph. `ov` below
    // is exactly `hi - lo`, which is <= 0 (i.e. treated as "no overlap") whenever the two
    // intervals merely touch (b==cut[r] or a==cut[r+1]) or are disjoint; it is never allowed to
    // win against a positive overlap, and best starts at -1.0 so a zero-measure touch can only
    // ever be a placeholder, not a final answer, once any positively-overlapping rank is seen.
    const double a = i * h, b = (i + 1) * h;
    double best = -1.0;
    int bestr = 0;
    for (int r = 0; r < nproc; ++r) {
      const double lo = std::max(a, A.cut[r]);
      const double hi = std::min(b, A.cut[r + 1]);
      const double ov = hi - lo;    // > 0 iff a < cut[r+1] && cut[r] < b (strict half-open GC 6)
      // Strict improvement only, so an exact tie keeps the SMALLER rank -- see the header for
      // why this rule has to be uniform across every axis and every rank.
      if (ov > best + eps) {
        best = ov;
        bestr = r;
      }
    }
    A.owner[i] = bestr;
  }

  // Defense in depth: for cuts that passed the check above, this is provably unreachable (the
  // overlap argmax is monotone in the node index), but the invariant it protects -- contiguous
  // owner blocks, hence a legal 3-pass exchange -- is what everything downstream of this
  // function actually relies on, not the cuts themselves. Keep the check on the thing that
  // matters.
  for (int i = 1; i < nnode; ++i)
    if (A.owner[i] < A.owner[i - 1])
      throw std::runtime_error(
          "rbdmk_build_owner_axis: owner[] came out non-monotone -- owned node sets would not "
          "be contiguous and the 3-pass exchange would fill ghosts wrongly");

  A.active.clear();
  A.blo.clear();
  A.bhi.clear();
  for (int i = 0; i < nnode; ++i) {
    if (A.active.empty() || A.owner[i] != A.active.back()) {
      A.active.push_back(A.owner[i]);
      A.blo.push_back(i);
      A.bhi.push_back(i);
    } else {
      A.bhi.back() = i;
    }
  }
}

void rbdmk_build_touch(RbdmkOwnerAxis& A, double max_excursion, double L) {
#ifdef RBDMK_RED_NO_DELTA
  // STANDING RED CONTROL (plan Task 5's table, row 1): max_excursion forced to 0 in schedule
  // construction, i.e. the caller's excursion bound is silently discarded and the touch geometry
  // is built as if no atom ever moved. Every other line in this function is untouched -- the
  // whole-axis special case and the wrap logic below still run, just fed a zero. Detected by any
  // strayed atom whose displacement is an INTERNAL processor-boundary crossing of magnitude
  // strictly less than the true max_excursion (test_nodecomm.cpp's `interior` class): with the
  // bound zeroed, the producing rank's touch set shrinks to (approximately) its own un-expanded
  // cut interval, no longer reaching the neighbour's node the atom actually strayed into, so the
  // atom's node id is missing from touch[] -- a touch-index miss, not a wrong value.
  max_excursion = 0.0;
#endif
  if (max_excursion < 0.0)
    throw std::runtime_error("rbdmk_build_touch: max_excursion < 0");

  const int nnode = A.nnode, nproc = A.nproc;
  const double h = L / (double) nnode;
  const double eps = 1e-9 * (L > 0.0 ? L : 1.0);
  A.touch.assign(nnode, {});

  for (int i = 0; i < nnode; ++i) {
    const double a = i * h, b = (i + 1) * h;
    for (int r = 0; r < nproc; ++r) {
      // Whole-axis case first (header doc): a slab this wide is never wrapped, just broadcast.
      const double width = (A.cut[r + 1] - A.cut[r]) + 2.0 * max_excursion;
      if (width >= L - eps) {
        A.touch[i].push_back(r);
        continue;
      }
#ifdef RBDMK_RED_NO_WRAP
      // STANDING RED CONTROL (plan Task 5's table, row 2): the expanded slab
      // [cut[r]-max_excursion, cut[r+1]+max_excursion) is tested against node i directly, WITHOUT
      // wrapping it into [0,L) first. A rank whose cut interval sits at either end of the
      // periodic axis (cut[r]==0 or cut[r+1]==L, guaranteed for SOME rank whenever this axis has
      // >= 2 ranks) has its expansion run past the seam into negative territory or past L; the
      // un-wrapped half-open test against [a,b) subset-of [0,L) then simply never sees the node
      // on the OPPOSITE end that the true (wrapped) slab reaches. Detected by a periodic-face
      // crossing (test_nodecomm.cpp's seam1/seam2/seam3 classes) whose OWNER (by rebuild-time
      // position, near one end of the axis) needs the wrapped touch of the node near the other
      // end to still find the atom's post-wrap node -- a touch-index miss there too.
      const bool hit =
          overlap_half_open(a, b, A.cut[r] - max_excursion, A.cut[r + 1] + max_excursion);
#else
      // Otherwise wrap the expanded [cut[r]-x, cut[r+1]+x) slab into [0,L) at most once (width
      // < L guarantees one wrap suffices) and test half-open overlap against node i, splitting
      // into two intervals only if the single wrapped slab itself runs past L.
      double lo_w = std::fmod(A.cut[r] - max_excursion, L);
      if (lo_w < 0.0) lo_w += L;
      const double hi_w = lo_w + width;
      bool hit;
      if (hi_w <= L + eps) {
        hit = overlap_half_open(a, b, lo_w, std::min(hi_w, L));
      } else {
        hit = overlap_half_open(a, b, lo_w, L) || overlap_half_open(a, b, 0.0, hi_w - L);
      }
#endif
      if (hit) A.touch[i].push_back(r);
    }
  }
}

void RbdmkNodeSchedule::build(const RbdmkNodeGrid& g, const RbdmkOwnerAxis ax[3],
                              const int procgrid[3], const int myloc[3],
                              const int* rank_of_gridcoord) {
  // --- This rank's owned box: Cartesian product of the three per-axis owned intervals. ---
  // pos_of_rank(-1) on ANY axis means an empty box overall (Global Constraint per the header:
  // "bn[d]==0 for some d" invalidates the WHOLE box, not just that axis), checked before any
  // ring or route computation touches ax[d].active with a coordinate that might not be a
  // member -- this is the guard the header promises against indexing active[-1].
  bool have_box = true;
  int pos_here[3] = {-1, -1, -1};
  for (int d = 0; d < 3; ++d) {
    pos_here[d] = ax[d].pos_of_rank(myloc[d]);
    if (pos_here[d] < 0) {
      bn[d] = 0;
      blo[d] = bhi[d] = 0;
      have_box = false;
    } else {
      blo[d] = ax[d].blo[pos_here[d]];
      bhi[d] = ax[d].bhi[pos_here[d]];
      bn[d] = bhi[d] - blo[d] + 1;
    }
  }

  owned.clear();
  if (have_box) {
    for (int i = blo[0]; i <= bhi[0]; ++i)
      for (int j = blo[1]; j <= bhi[1]; ++j)
        for (int k = blo[2]; k <= bhi[2]; ++k) owned.push_back(g.id(i, j, k));
  }

  // --- This rank's per-axis touch-INDEX lists (which axis-d node indices touch[i] contains
  // myloc[d]), and the global touch set as their Cartesian product, ascending by construction
  // (nested loop over three ascending per-axis lists always visits global ids in ascending
  // order -- see the header's proof sketch in RbdmkNodeSchedule's own comment -- regardless of
  // whether the per-axis lists are contiguous, which touch's wrap-split lists need not be). ---
  std::vector<int> touch_axis[3];
  for (int d = 0; d < 3; ++d) {
    touch_axis[d].clear();
    for (int i = 0; i < ax[d].nnode; ++i) {
      const auto& lst = ax[d].touch[i];
      if (std::binary_search(lst.begin(), lst.end(), myloc[d])) touch_axis[d].push_back(i);
    }
  }
  touch.clear();
  for (int i : touch_axis[0])
    for (int j : touch_axis[1])
      for (int k : touch_axis[2]) touch.push_back(g.id(i, j, k));

  // --- Routes: entries keyed by peer RANK in a std::map, purely so the final iteration comes
  // out ascending by peer for free (map keys are ordered) -- one fewer sort at the end, and it
  // is a small map (at most a few dozen live peers in any configuration this module targets),
  // so the O(log P) insert cost is not a concern for a build() that runs once per schedule, not
  // per timestep. Each bucket is {up_touch, down_owned}, filled by the two passes below -- NEVER
  // merged into one node-id-sorted list (see rbdmk_nodeown.h's RbdmkNodeRoute comment for why an
  // earlier design that did merge them was a silent-corruption bug). ---
  std::map<int, std::pair<std::vector<int>, std::vector<int>>> by_peer;

  // Touch-side pass (fills every peer's `up_touch`): for every node I TOUCH, in ascending order
  // (touch_k tracks its position in `touch`, which is ascending by construction above), find its
  // OWNER via the composed per-axis owner coordinates (the same composition
  // rbdmk_build_owner_axis's header proves is exact) and record touch_k -- a LOCAL index, no
  // remote position of any kind -- under that owner's `up_touch` bucket. When the owner IS me,
  // this produces exactly the self route's `up_touch`: every node I own, since owned subset-of
  // touch always (Global Constraint 6's argmax owner always has positive, hence touching,
  // overlap), so no special case is needed.
  {
    int touch_k = 0;
    for (int i : touch_axis[0])
      for (int j : touch_axis[1])
        for (int k : touch_axis[2]) {
          const int oc0 = ax[0].owner[i], oc1 = ax[1].owner[j], oc2 = ax[2].owner[k];
#ifdef RBDMK_RED_ROUTE_TRANSPOSE
          // STANDING RED CONTROL (plan Task 2 §2d "permanent injection REDs"; see
          // rbdmk_nodeown.h's RbdmkNodeRoute comment): reintroduces an axis-transposition bug --
          // axis 0's and axis 1's owner coordinates swapped before flattening into a peer rank --
          // the class of bug found and manually reverted during this task's development.
          // test_nodesched.cpp's route-symmetry checks must FAIL when this is defined; if they
          // still pass, this control is not testing the thing it exists for.
          //
          // THE FOLD IS PART OF THE CONTROL, NOT A WEAKENING OF IT. `oc1` ranges over
          // [0, procgrid[1]) but the transposed expression multiplies it by procgrid[1] and adds
          // `oc0` from [0, procgrid[0]), so the index can exceed procgrid[0]*procgrid[1]*
          // procgrid[2] whenever procgrid[1] > procgrid[0] -- e.g. pg = 1x2x2, where it reaches 5
          // in a 4-element array. Until Task 4's review that read out of bounds and the process
          // aborted; a fault is UNDEFINED BEHAVIOUR, and under a different allocator the same
          // read could have returned a plausible rank and let the control silently PASS. Folding
          // modulo the rank count keeps the injected bug exactly what it is meant to be -- a peer
          // computed from transposed coordinates, i.e. the WRONG peer -- and makes the control
          // fail through the gate's own assertions instead of through a segfault. It does not
          // make the control weaker: the fold is only reached on the grids that used to crash,
          // and on those it still yields a wrong peer (on 1x2x2 the transposed index collapses
          // oc1 = 0 and oc1 = 1 onto the same rank).
          const long np_all = (long) procgrid[0] * procgrid[1] * procgrid[2];
          long tpi = ((long) oc1 * procgrid[1] + oc0) * procgrid[2] + oc2;
          if (tpi >= np_all) tpi %= np_all;
          const int peer = rank_of_gridcoord[tpi];
#else
          const int peer =
              rank_of_gridcoord[((long) oc0 * procgrid[1] + oc1) * procgrid[2] + oc2];
#endif
          by_peer[peer].first.push_back(touch_k);
          ++touch_k;
        }
  }

  // Owned-side pass (fills every peer's `down_owned`): for every node I OWN, in ascending order
  // (owned_k tracks its position in `owned`, ascending by construction), find every rank whose
  // (possibly wrap-expanded) subdomain touches it -- the Cartesian product of ax[d].touch[c[d]]
  // over the three axes, including q == myloc -- and record owned_k, again a LOCAL index, under
  // that rank's `down_owned` bucket. q == myloc is NOT skipped here (unlike the earlier merged
  // design): `up_touch` and `down_owned` are separate arrays now, so there is nothing to
  // double-count, and this is exactly what fills the self route's `down_owned` with the identity
  // sequence [0,1,2,...] (I always touch what I own).
  if (have_box) {
    int owned_k = 0;
    for (int i = blo[0]; i <= bhi[0]; ++i)
      for (int j = blo[1]; j <= bhi[1]; ++j)
        for (int k = blo[2]; k <= bhi[2]; ++k) {
          for (int q0 : ax[0].touch[i])
            for (int q1 : ax[1].touch[j])
              for (int q2 : ax[2].touch[k]) {
                const int peer =
                    rank_of_gridcoord[((long) q0 * procgrid[1] + q1) * procgrid[2] + q2];
                by_peer[peer].second.push_back(owned_k);
              }
          ++owned_k;
        }
  }

  routes.clear();
  routes.reserve(by_peer.size());
  for (auto& kv : by_peer) {
    RbdmkNodeRoute r;
    r.peer = kv.first;
    r.up_touch = std::move(kv.second.first);
    r.down_owned = std::move(kv.second.second);
    routes.push_back(std::move(r));
  }

  // --- Active-owner ring (plan Task 2 §2b), invalidated wholesale the moment the owned box
  // is empty on any axis -- see the header for why this is "any axis empties every axis", not a
  // per-axis independent check. ---
  for (int d = 0; d < 3; ++d) {
    ax_self[d] = false;
    seam_lo[d] = seam_hi[d] = false;
    ax_nbr[d][0] = ax_nbr[d][1] = -1;
  }
  if (have_box) {
    for (int d = 0; d < 3; ++d) {
      const int pos = pos_here[d];    // >= 0 here, since have_box required every axis active
      const int m = ax[d].nblock();
      seam_lo[d] = (pos == 0);
      seam_hi[d] = (pos == m - 1);
      if (m == 1) {
        ax_self[d] = true;    // lone active owner: periodic wrap is a local copy-and-scale
        continue;
      }
      int prev_pos = (pos - 1 + m) % m;
      int next_pos = (pos + 1) % m;
#ifdef RBDMK_RED_RING_SWAP
      // STANDING RED CONTROL (plan Task 2 §2d "permanent injection REDs"; see
      // rbdmk_nodeown.h's RbdmkNodeRoute comment): reintroduces the swapped-ring-neighbour bug
      // found and manually reverted during this task's development. test_nodesched.cpp's
      // active-ring checks must FAIL when this is defined; if they still pass, this control is
      // not testing the thing it exists for.
      std::swap(prev_pos, next_pos);
#endif
      int coord[3] = {myloc[0], myloc[1], myloc[2]};
      coord[d] = ax[d].active[prev_pos];
      ax_nbr[d][0] =
          rank_of_gridcoord[((long) coord[0] * procgrid[1] + coord[1]) * procgrid[2] + coord[2]];
      coord[d] = ax[d].active[next_pos];
      ax_nbr[d][1] =
          rank_of_gridcoord[((long) coord[0] * procgrid[1] + coord[1]) * procgrid[2] + coord[2]];
    }
  }
}

}    // namespace LAMMPS_NS
