#ifndef LMP_RBDMK_NODEOWN_H
#define LMP_RBDMK_NODEOWN_H

#include <vector>

namespace LAMMPS_NS {

// One level's INTERIOR node grid: the static node-owner backend's replacement for
// RbdmkTree's E-grid (see docs/superpowers/plans/2026-08-06-pdmk-nodeowner-impl.md, Global
// Constraint 2). There is no "+2 root cube" halo here and no level_dims() padding -- the whole
// point of the periodic phase twist (Global Constraint 3) is that it buys back correctness on
// exactly this interior grid, without ever materialising ghost boxes as extra E-grid cells.
// n[d] = nroot[d] << level and h = rc * 2^-level, so a level-l grid has the SAME node width on
// every axis (root cubes are cubes) but generally different node counts per axis, since nroot
// itself need not be equal across axes (the whole design is tested at nroot={4,6,5} and
// {3,4,7} specifically to catch anything that assumes a cube).
//
// Row-major, axis 0 outermost, z fastest -- id = (i*n[1]+j)*n[2]+k -- the SAME convention
// RbdmkTree::box_index uses for its (padded) E-grid. Keeping the convention identical, even
// though the grid itself differs (interior only, no pad), means a node id computed here and a
// box id computed there never need reconciling: they simply live on different-sized grids, not
// different orderings.
struct RbdmkNodeGrid {
  int n[3] = {0, 0, 0};
  double h = 0.0;    // node width, rc * 2^-level (same on every axis)

  // Sets n[3] and h from the root topology, rc, and the level. Does not validate nroot[d] >= 3
  // or commensurability -- that is RbdmkTree::init_topology's job; this grid trusts whatever
  // nroot[3] it is handed, since a standalone gate (Global Constraint 1) may want to construct
  // one directly without going through a tree at all.
  void init(const int nroot[3], double rc, int level);

  // Total node count, n[0]*n[1]*n[2]. long because a fine level on a large box can exceed
  // int range well before it exceeds what a test or a real run needs to hold (e.g. nroot=32,
  // level=3 is 256^3 = 16.7M, already past INT_MAX/128).
  long nnode() const;

  // Row-major id, matching RbdmkTree::box_index's convention: id = ((long)i*n[1]+j)*n[2]+k.
  // Callers must pass i,j,k already in [0,n[d]) -- this does NOT wrap; wrap(d,i) exists
  // separately for exactly that reason, so a caller who forgets to wrap gets an
  // out-of-range id rather than a silently-aliased one.
  long id(int i, int j, int k) const;

  // Inverse of id(): decodes a node id into i,j,k (each in [0,n[d])). Callers must pass an id
  // in [0,nnode()) -- not checked, since this is a hot per-node loop body in later tasks and
  // the whole grid is enumerated by construction (a bad id here means a bug upstream, not bad
  // user input).
  void coord(long id, int c[3]) const;

  // Periodic wrap of a raw axis-d coordinate into [0,n[d]): ((i % n[d]) + n[d]) % n[d]. Correct
  // for any i, not just the +-1 stencil range -- unlike nshift below, which trades that
  // generality for a simpler implementation because it never needs more.
  int wrap(int d, int i) const;

  // The periodic image shift (in units of n[d], i.e. how many box lengths L_d the true
  // coordinate i lies from its wrapped representative), such that
  //   i == wrap(d,i) + nshift(d,i)*n[d].
  // ONLY GUARANTEED CORRECT FOR i IN [-1, n[d]] -- the +-1 colleague stencil (Global
  // Constraint 3) is the only thing that ever calls this with an out-of-[0,n[d]) coordinate,
  // and it never steps more than one node past an edge. A general "how many box lengths away"
  // function would need a division; this one is three comparisons because that is all the one
  // call site (and Task 2/3's touch/exchange logic, which inherits the same +-1 range) needs.
  int nshift(int d, int i) const;
};

// Per-axis node ownership over one level (Global Constraint 2's node grid, one axis at a
// time). See rbdmk_build_owner_axis below for why per-axis is not an approximation of the true
// 3D assignment but an EXACT decomposition of it.
//
// cut[nproc+1] are the ascending rank-boundary coordinates on this axis: rank r's subdomain is
// [cut[r], cut[r+1]), cut[0]==0 and cut[nproc]==L. This is the same shape LAMMPS's own
// sublo/subhi cuts take (and what test/rbdmk/test_halo.cpp already builds by hand for its
// synthetic decompositions) -- passing it as a flat array, rather than reconstructing it from
// a Comm object, is what keeps this file LAMMPS-free per Global Constraint 1.
struct RbdmkOwnerAxis {
  int nproc = 1, nnode = 0;
  // nproc+1 STRICTLY ascending cuts; cut[0]=0, cut[nproc]=L. "Strictly" is load-bearing:
  // cut[r]==cut[r+1] (a zero-WIDTH rank interval) is rejected by rbdmk_build_owner_axis, not
  // tolerated -- see that function's doc below for why, and why this is a different concept
  // from a rank owning zero NODES (which pos_of_rank below reports with -1 and which IS legal).
  std::vector<double> cut;
  // nnode -> PROCESSOR-GRID COORDINATE on this axis (0..nproc-1), NON-DECREASING. This is a
  // coordinate, not a flattened MPI rank id -- see rbdmk_build_owner_axis's doc for why that
  // distinction matters once three axes get composed into an actual rank.
  std::vector<int> owner;
  std::vector<int> active;      // ascending rank coords owning >= 1 node
  std::vector<int> blo, bhi;    // per active index -> inclusive node interval

  int nblock() const { return (int) active.size(); }

  // Position of processor-grid coordinate r (0..nproc-1 on this axis) in `active`, or -1 if r
  // owns no node on this axis (possible whenever nproc > nnode, or with sufficiently lopsided
  // cuts even when it does not: a rank whose whole interval [cut[r],cut[r+1]) sits strictly
  // inside one node that some OTHER rank wins by strict-overlap majority owns nothing here
  // either). Linear scan over `active`, which is fine: `active` has at most nproc entries and
  // nproc is a per-axis process count, not a node count -- this is never the inner loop of
  // anything per-node.
  //
  // NOTE: "owns zero nodes" (this function returning -1) and "zero-width rank interval"
  // (rejected outright by rbdmk_build_owner_axis, see below) are different things. A rank can
  // legitimately have a wide, valid cut interval and still lose every overlap comparison on
  // this axis (e.g. nproc > nnode) -- that is what -1 here means. A rank whose cut interval
  // itself has zero width is not a valid decomposition at all and is never reached; there is no
  // "-1 because zero width" case.
  int pos_of_rank(int r) const;

  // node index -> ascending processor-GRID COORDINATES (never MPI ranks -- same coordinate-space
  // rule as `owner`) whose cut interval, expanded by `max_excursion` on both ends and wrapped
  // periodically, half-open-overlaps this node (Global Constraint 6). Filled by
  // rbdmk_build_touch, below; empty (all-empty inner vectors) until that call.
  //
  // Superset of `owner`, always, at every excursion including zero: `owner[i]` is a single
  // coordinate whose UN-expanded interval has the LARGEST overlap with node i, but `touch[i]`
  // lists every coordinate whose (possibly expanded) interval has ANY positive overlap, which
  // at excursion 0 already includes every coordinate the argmax in rbdmk_build_owner_axis
  // considered a live candidate, not just the winner. This is exactly Global Constraint 8
  // ("over-inclusion is safe, omission is not") applied to one axis: a rank whose subdomain
  // merely touches a node, without owning the majority of it, still needs that node's current
  // contribution and current result, because P1/P3 do not care who WON the ownership argmax --
  // they care who has particles near the node right now.
  std::vector<std::vector<int>> touch;
};

// Fills A.touch (see the field's doc above) from A's own cut[]/nproc/nnode -- rbdmk_build_owner_
// axis must already have been called on A, since this reuses A.cut and A.nnode rather than
// taking them as separate parameters, and it is meaningless to ask "what touches this node" of
// an axis that has not yet been told what nnode or cut[] it has.
//
// GEOMETRY: rank r's UN-expanded interval is [cut[r], cut[r+1]); expanded by max_excursion on
// BOTH ends it becomes [cut[r]-max_excursion, cut[r+1]+max_excursion), a slab of width
// `(cut[r+1]-cut[r]) + 2*max_excursion`. That slab is then wrapped periodically into [0,L): if
// its width is < L it lands as ONE interval after normalising the low end into [0,L), or as TWO
// disjoint intervals ([lo,L) and [0,hi-L)) if it runs past L once. It is NEVER wrapped twice --
// see the next paragraph for why that case is special-cased out rather than handled by a
// general multi-wrap loop.
//
// THE WHOLE-AXIS CASE (plan Task 2 §2a): if `2*max_excursion + (cut[r+1]-cut[r]) >= L`, the
// slab is at least as wide as the whole periodic axis, so wrapping it even once is meaningless
// (a slab that already covers everything wrapped "once more" still covers everything, and trying
// to express that as two half-open intervals invites an off-by-one at exactly width==L). Handled
// directly: r touches every node on this axis, full stop.
//
// max_excursion MUST be >= 0 -- it is a physical distance a particle may have moved past its
// rebuild-time subdomain, and a negative one has no meaning here (unlike a cut or coordinate,
// which can legitimately be zero or span the whole box). Throws std::runtime_error if violated,
// the same failure mode rbdmk_build_owner_axis uses for its own precondition violations, so a
// caller treats "this axis's touch geometry cannot be trusted" uniformly regardless of which of
// the two builders complained.
//
// THE CONTRACT max_excursion GUARANTEES (Global Constraint 7), stated verbatim, since proving
// any concrete value (e.g. skin/2) satisfies it is a future LAMMPS-integration-layer job, not
// this module's:
//   Every particle currently owned by a rank remains within max_excursion of a position that
//   lay inside that rank's subdomain when the schedule was constructed.
// The expansion below is an AXIS-ALIGNED L-infinity box, not a Euclidean ball, which is
// conservative in the direction that matters: ||dx||_2 <= max_excursion implies |dx_d| <=
// max_excursion for every axis d, so a particle that has moved by at most max_excursion in
// Euclidean distance is guaranteed to still land inside the axis-aligned expansion on every axis
// independently, even though the converse is false (a particle can satisfy the per-axis bound on
// all three axes while its Euclidean displacement exceeds max_excursion, e.g. by moving
// max_excursion along a diagonal). That asymmetry is exactly Global Constraint 8:
// over-inclusion (a node reachable only via the L-infinity box but not the L2 ball still gets a
// touch entry it strictly does not need) is safe; the direction this module actually depends on
// -- every node reachable via the L2 ball is also reachable via the L-infinity box -- is what
// test_nodesched.cpp's random coverage check exercises, by displacing within the L2 ball and
// confirming L-infinity-box touch membership.
//
// EPS DIFFERS FROM rbdmk_build_owner_axis's, DELIBERATELY, NOT BY OVERSIGHT: this function uses
// `1e-9 * L` (its internal `eps`) where rbdmk_build_owner_axis uses `1e-12 * L`. The owner
// axis's eps guards a tie-BREAK (`ov > best + eps`, deciding a WINNER between two candidates
// that must resolve identically on every rank), so it is kept as tight as double precision on a
// single cut-vs-node subtraction allows. This function's eps only ever guards a MEMBERSHIP test
// (is a wrap-expanded slab wide enough to cover the whole axis; does a wrapped slab's edge reach
// L) built from an extra `max_excursion` add/subtract and an `fmod`, which accumulates more
// floating-point drift than a bare cut compare -- and, per Global Constraint 8, the failure mode
// of a too-generous eps here is over-inclusion (an extra, unneeded touch entry), which is safe,
// while the failure mode of a too-tight eps is a missed genuine boundary touch, which is not.
// The larger eps is therefore not a discovered inconsistency to reconcile but a one-sided safety
// margin, sized larger specifically because GC 8 makes erring wide costless here in a way it is
// not for the owner axis's winner-take-all tie-break.
//
// STANDING RED CONTROLS (plan Task 5's table, rows 1-2; GC 9). Each is compiled in with -D and
// must make test/rbdmk/test_nodecomm.cpp exit non-zero (see that file's header for the recorded
// detecting configuration and blind spot):
//   -DRBDMK_RED_NO_DELTA   max_excursion forced to 0 on entry, so the touch geometry is built as
//                          if no atom ever moved. Detected by any INTERNAL processor-boundary
//                          crossing of magnitude < the true max_excursion -- a strayed atom's
//                          node then falls outside its producing rank's (un-expanded) touch set,
//                          a touch-index miss. Needs an axis with nproc >= 2 to have an interior
//                          boundary to cross at all.
//   -DRBDMK_RED_NO_WRAP    the expanded slab tested against node i directly, without wrapping it
//                          into [0,L) first. A rank at either end of a periodic axis (guaranteed
//                          to exist whenever that axis has >= 2 ranks) then never reaches the
//                          node at the OPPOSITE end its true wrapped expansion would cover.
//                          Detected by a periodic-face crossing whose OWNER sits near one end of
//                          the axis and needs the wrapped touch of the node near the other end --
//                          also a touch-index miss. BLIND whenever every axis has exactly one
//                          active rank (nproc==1 on every axis, e.g. np=1 overall): the
//                          whole-axis special case above is untouched by this injection and
//                          dominates, so there is nothing left for the wrap step to break. ALSO
//                          BLIND, MEASURED (not merely nproc==1), on any axis where a single
//                          rank's OWN interval width plus 2*max_excursion already reaches L --
//                          the same whole-axis branch fires there too, regardless of periodicity.
//                          test/rbdmk/test_nodecomm.cpp's np=2 sweep hits this exactly once:
//                          pg=2x1x1 with nroot={3,4,7} at level 0, where axis 0's n0=3 makes
//                          2*max_excursion + one rank's half-width >= L0.
void rbdmk_build_touch(RbdmkOwnerAxis& A, double max_excursion, double L);

// One bidirectional communication partner for RbdmkNodeSchedule::build's owning rank ("me"),
// covering BOTH of the opposite-direction passes that move data between a touching rank and an
// owning rank (plan Task 2 §2c):
//   P1 (producer -> owner): a rank that TOUCHES a node ships its local partial contribution to
//     whichever rank OWNS that node, which accumulates it.
//   P3 (owner -> consumer): the OWNING rank, once it holds the finished result for a node,
//     ships it back to every rank that TOUCHES that node (the producer and consumer sets for one
//     node are the SAME set -- plan Task 2 §2a -- so this is P1 traversed backwards, not a
//     second, independently-built graph).
//
// A peer relationship covers TWO node sets, and Ownership is unique so they are DISJOINT:
//   role UP   -- nodes I TOUCH that `peer` OWNS: I send a partial in P1, I receive the finished
//                result in P3. Recorded in `up_touch`, as indices into MY OWN `touch`.
//   role DOWN -- nodes I OWN that `peer` TOUCHES: I receive a partial in P1, I send the finished
//                result in P3. Recorded in `down_owned`, as indices into MY OWN `owned`.
// Both can be non-empty simultaneously (plan Task 2 §2c: "one rank acting simultaneously as
// producer, owner and consumer" -- e.g. two ranks that are mutual axis neighbours typically both
// own nodes the other touches), and every index in a route is LOCAL to the rank holding it --
// NO FLIPPING, NO PER-ENTRY ROLE. This replaced an earlier design (plan revision 2, corrected in
// revision 2.1) that used one pair of parallel arrays whose local/remote meaning flipped per
// entry with no field recording which; a reviewer's probe confirmed a consumer reading
// `touch[touch_index[k]]` silently resolved to the WRONG node on the flipped-role entries -- no
// crash, just corrupted physics. That is exactly the failure mode this two-array split exists to
// make impossible: a reader never has to know or guess which role an entry plays, because
// `up_touch` and `down_owned` are never merged into one node-id-sorted list.
//
// SYMMETRY INVARIANT (test_nodesched.cpp's route-symmetry check): my `up_touch` to peer `P`
// names the SAME nodes, in the SAME order, as `P`'s `down_owned` to me -- and conversely, my
// `down_owned` to `P` matches `P`'s `up_touch` to me. Both `up_touch` and `down_owned` are
// ordered by ascending global node id, independently derived on both ends from identical static
// `ax[3]` geometry, so neither end ever puts a node id on the wire (Global Constraint 10).
// Concretely, for the two passes (see the field comments below for the accessors):
//   P1: I pack from MY `up_touch` order and send; the peer receives and accumulates into ITS OWN
//       `down_owned` order.
//   P3: I pack from MY `down_owned` order and send; the peer receives and writes into ITS OWN
//       `up_touch` order.
// Either way the peer receives into a same-length buffer at its own opposite-role order, trusting
// that its k-th index names the same node as the sender's k-th index, because both computed that
// order from the same cut arrays.
//
// For the self route (`peer == me`) BOTH lists are present -- `up_touch` lists every node I own
// (I always touch what I own) and `down_owned` lists the same nodes via `owned`'s own order --
// and Task 3 recognises this by comparing peer to its own rank and runs it as a local copy
// instead of an MPI call; the schedule itself does not know or care that optimisation exists.
//
// STANDING RED CONTROLS (plan Task 2 §2d "permanent injection REDs"; RbdmkNodeSchedule::build
// in rbdmk_nodeown.cpp): -DRBDMK_RED_ROUTE_TRANSPOSE reintroduces an axis-transposition bug in
// the touch-side peer computation, and -DRBDMK_RED_RING_SWAP reintroduces a swapped prev/next
// active-ring-neighbour bug -- both are the classes of bug found and manually reverted during
// this task's development; they are now preserved as compile-time regressions so a
// reintroduction is caught by test_nodesched.cpp automatically rather than requiring another
// manual injection. Neither leaves test_nodesched.cpp reporting ALL PASS.
//
// EACH HAS A STRUCTURAL BLIND SPOT, both established in Task 4's review round and both stated
// here because a later task reading only this header would otherwise inherit an over-broad claim:
//   RBDMK_RED_RING_SWAP       requires an axis with >= 3 ACTIVE OWNER BLOCKS. The injection swaps
//                             prev_pos = (pos-1+m)%m with next_pos = (pos+1)%m, and at m == 2
//                             those are the SAME VALUE, so the swap is the identity. An earlier
//                             revision of this comment said "every active-ring configuration",
//                             which is wrong for m == 2; test_nodesched.cpp's four configurations
//                             still fail only because they do contain axes with m >= 3.
//   RBDMK_RED_ROUTE_TRANSPOSE requires procgrid[1] > 1, and nothing else. The injected index is
//                             (oc1*pg1 + oc0)*pg2 + oc2 against the correct
//                             (oc0*pg1 + oc1)*pg2 + oc2, and their difference is
//                             (pg1-1)*(oc1-oc0)*pg2 -- identically zero when pg1 == 1 whatever
//                             pg0 and pg2 are, and generically nonzero otherwise EVEN WHEN
//                             pg0 == pg1 (2x2x2 detects it). It also used to fire on some grids
//                             by reading rank_of_gridcoord OUT OF BOUNDS and faulting; that is
//                             undefined behaviour, not a diagnosis -- under a different allocator
//                             the same read could return a plausible rank and let the control
//                             silently pass -- so the injection now folds the transposed index
//                             modulo the rank count and fails through assertions instead.
// See rbdmk_nodeown.cpp for the guarded code and test_nodesched.cpp's header for the full account.
struct RbdmkNodeRoute {
  int peer = -1;    // MPI rank; equals the schedule owner's own rank for the self route
  // Role UP: nodes I TOUCH that `peer` OWNS. Indices into MY OWN `touch`.
  //   P1: I pack values from these positions in `touch` and send them.
  //   P3: I receive values and write them into these positions in `touch`.
  std::vector<int> up_touch;
  // Role DOWN: nodes I OWN that `peer` TOUCHES. Indices into MY OWN `owned`.
  //   P1: I receive values and accumulate them into these positions in `owned`.
  //   P3: I pack values from these positions in `owned` and send them.
  std::vector<int> down_owned;
};

// The static per-rank communication schedule: this rank's owned nodes, touched nodes, and every
// route (RbdmkNodeRoute, above) it needs for P1/P2/P3, plus the active-owner-ring neighbours P2
// walks. Pure geometry -- no MPI call happens inside build(), it only ever produces the plan a
// later MPI layer (Task 3) executes.
//
// `ax[3]` must already have BOTH rbdmk_build_owner_axis AND rbdmk_build_touch called on each
// axis (with whatever max_excursion this rank's schedule is meant to tolerate) before this is
// called -- build() only reads ax[3], procgrid, myloc and rank_of_gridcoord, and derives
// EVERYTHING else (this rank's own owned/touch sets, AND every peer's, since ax[3] is the same
// static geometry on every rank) from those four inputs alone. That is what makes it possible for
// two different ranks to call build() independently, with no communication between them, and end
// up with routes that agree exactly (test_nodesched.cpp's route-symmetry check).
//
// PRECONDITION ON `rank_of_gridcoord`, stated explicitly because nothing here checks it:
// INJECTIVE -- no two distinct processor-grid coordinates may map to the same rank. Route
// symmetry depends on it: if two coordinates collapsed onto one rank, that rank's `down_owned`
// would receive a push from EVERY touching coordinate that maps to it for EACH of the nodes those
// coordinates own, while the peer side's `up_touch` was built assuming one owner per node --
// the two lists would come out different lengths, and the "same k names the same node on both
// ends" invariant this whole no-IDs-on-the-wire design depends on would break. This is a real
// requirement, not a formality, but it is unreachable in practice: LAMMPS's own `comm->grid2proc`
// is a bijection (every rank owns exactly one grid coordinate and vice versa), so no gate needs to
// construct a non-injective map to demonstrate the failure -- only a non-identity, non-monotone
// bijection, which `test_nodeown.cpp` already does (Task 1 §1a).
struct RbdmkNodeSchedule {
  void build(const RbdmkNodeGrid& g, const RbdmkOwnerAxis ax[3], const int procgrid[3],
             const int myloc[3], const int* rank_of_gridcoord);

  std::vector<long> owned, touch;    // ascending global node ids

  // This rank's owned box: the Cartesian product of the three per-axis owned intervals
  // (RbdmkOwnerAxis::blo/bhi at this rank's own coordinate on each axis), exactly the way
  // `owned` itself is the product of those same three intervals. bn[d]==0 on ANY axis means this
  // rank owns nothing at all on THAT axis (RbdmkOwnerAxis::pos_of_rank returned -1 there), which
  // makes the WHOLE 3D box empty (`owned` is then empty too) -- blo[d]/bhi[d] are left at 0 in
  // that case and must not be read as a real interval.
  int blo[3] = {0, 0, 0}, bhi[3] = {0, 0, 0}, bn[3] = {0, 0, 0};

  // Ascending by peer (RbdmkNodeRoute::peer); the self route (peer == this rank's own MPI rank,
  // i.e. rank_of_gridcoord[flatten(myloc)]) is included exactly like any other entry, never
  // filtered out -- Task 3 recognises it by comparing peer to its own rank and runs it as a
  // local copy instead of an MPI call, but the SCHEDULE does not know or care that that
  // optimisation exists.
  //
  // `routes` is NEVER empty for a valid (strictly-ascending-cut) axis decomposition on every
  // axis, even for a rank that owns zero nodes everywhere (`bn[d]==0` on some axis): a cut
  // interval [cut[r],cut[r+1]) is validated to have strictly positive width, and nodes tile
  // [0,L) with no gaps and no overlaps, so a positive-width interval is geometrically forced to
  // overlap at least one node with positive measure, on every axis, regardless of how thin that
  // interval is relative to a node's width. This rank's `touch` (the Cartesian product of the
  // three per-axis touch memberships) is therefore never empty either, so the touch-side pass of
  // RbdmkNodeSchedule::build (every touched node grouped by its owner, filling `up_touch`)
  // always produces at least one route entry, even for a rank that owns nothing anywhere.
  std::vector<RbdmkNodeRoute> routes;

  // Active-owner ring (plan Task 2 §2b): ax_nbr[d][0]/[1] are the MPI ranks of the previous
  // and next entries in the PERIODIC ring of processor-grid coordinates that own >=1 node on
  // axis d (RbdmkOwnerAxis::active), found by replacing ONLY axis d's coordinate in `myloc` and
  // mapping the result through rank_of_gridcoord -- never raw procgrid[d]-neighbour arithmetic,
  // which would be wrong the moment some coordinate on that axis owns zero nodes (nproc[d] >
  // n[d]) and therefore is not a member of the ring at all.
  //
  // ax_self[d] is true iff there is EXACTLY ONE active owner on axis d -- NOT iff procgrid[d]==1
  // -- because a lone active owner can arise either way (one process on that axis, or several
  // processes sharing an axis so lopsided that only one of them ever wins the ownership argmax).
  // Either way the periodic wraparound ghost on that axis is produced by a LOCAL copy-and-scale
  // (Global Constraint 4), not a message to self, so ax_nbr[d][*] is -1 in this case: there is
  // no "neighbour", only self, and Task 3 must branch on ax_self rather than trying to route a
  // self-message through ax_nbr.
  //
  // seam_lo[d]/seam_hi[d] are true iff this rank's own block is the FIRST/LAST entry in the
  // active ring on axis d (both true together exactly when ax_self[d]). This is what tells
  // Task 3's per-axis twist pass which end of a periodic pair it is on, since the phase factor
  // differs in sign between the low-end and high-end crossing.
  //
  // ALL SIX of ax_self/ax_nbr/seam_lo/seam_hi ACROSS ALL THREE AXES ARE INVALIDATED TOGETHER
  // (ax_self=false, ax_nbr=-1, seam_lo=seam_hi=false, everywhere) THE MOMENT bn[d]==0 for ANY
  // axis d, i.e. whenever this rank's owned box is empty: an empty-box rank has no position in
  // any per-axis active ring at all, on ANY axis, even one where it would otherwise have owned
  // nodes and a valid ring position -- P2 fills ghosts AROUND an owned box, and a rank with no
  // owned box has nothing for P2 to do on ANY axis, so there is no per-axis partial-validity
  // state to represent. This is also what keeps ax[d].pos_of_rank(myloc[d]) == -1 from ever
  // being dereferenced as an array index into ax[d].active: build() checks bn[0..2] for
  // emptiness BEFORE touching the ring fields at all, rather than discovering -1 mid-computation
  // on one axis while having already written valid ring data for another.
  int ax_nbr[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};
  bool ax_self[3] = {false, false, false};
  bool seam_lo[3] = {false, false, false};
  bool seam_hi[3] = {false, false, false};
};

// Assigns each of the `nnode` nodes on one axis (width L/nnode each, tiling [0,L)) to the
// processor-grid coordinate (0..nproc-1 on this axis) whose cut interval overlaps it most,
// ties resolved to the SMALLER coordinate.
//
// HALF-OPEN INTERVAL SEMANTICS (Global Constraint 6), stated exactly: node i is [a,b) =
// [i*h, (i+1)*h); rank r's cut interval is [c,d) = [cut[r], cut[r+1]). They overlap iff
// `a < d && c < b`, and the overlap LENGTH used for the argmax is `max(0, min(b,d) - max(a,c))`.
// A zero-measure touch (b==c, i.e. the node ends exactly where the rank begins, or a==d, the
// mirror case) has overlap length exactly 0 and is NEVER counted as an overlap -- in particular
// it can never become the best candidate for a node that has any positively-overlapping rank,
// and two zero-measure touches can never "tie" with each other for the win, because a real
// (positive-length) overlap always exists for every node once cut[] has passed validation below
// (the rank intervals partition [0,L) with no gaps, and every node lies in [0,L)).
//
// EXACT, NOT AN APPROXIMATION, of the full 3D owner -- but only under the following conditions,
// which is why this file's test builds the full 3D argmax by brute force and checks it, rather
// than trusting the argument. Axis-wise construction equals the full 3D maximum-overlap owner
// exactly when, and because, all four of these hold:
//   - the processor decomposition is a complete Cartesian product;
//   - every processor-grid coordinate maps to exactly one rank;
//   - the overlap volume factorises, V(rx,ry,rz) = Vx(rx)*Vy(ry)*Vz(rz);
//   - the owner coordinate is obtained by independently maximising each factor.
// Maximising a product of non-negative independent factors is exactly maximising each factor on
// its own axis -- there is no cross-axis coupling to lose by splitting the argmax into three 1D
// problems, one per call to this function.
//
// TIE-BREAKING IS IN PROCESSOR-GRID COORDINATE SPACE, not MPI rank-id space, and this function
// never computes or looks at an MPI rank number at all -- it only ever produces and compares
// per-axis coordinates in [0,nproc). Ties keep the SMALLER processor-grid coordinate on this
// axis (strict-improvement comparison: a later, equal-overlap coordinate never replaces the
// current best). Composed across all three axes, this is exactly a lexicographic tie-break on
// the 3D coordinate tuple (rx,ry,rz) -- see the header comment in test_nodeown.cpp's brute-force
// cross-check for the argument. Turning a coordinate tuple into an actual MPI rank happens
// STRICTLY AFTER this tie-break is resolved, via a separate `rank_of_gridcoord` map (in LAMMPS,
// `comm->grid2proc`) that this function neither calls nor assumes anything about. In particular,
// DO NOT assume the smallest MPI rank id is equivalent to the smaller coordinate: that is only
// true when `rank_of_gridcoord` happens to be the identity flattening
// `(rx*pg[1]+ry)*pg[2]+rz`, which is not guaranteed (LAMMPS's `comm->grid2proc` need not be
// that). This is an arbitrary but necessary rule -- exact ties are not just a theoretical edge
// case, they are guaranteed whenever a cut lands exactly on a node boundary, which uniform cuts
// do constantly -- and it must be the SAME rule on every axis and every coordinate, since
// ownership is later composed across axes and a coordinate-dependent tie rule would make that
// composition ill-defined.
//
// THROWS std::runtime_error in two situations, both reported the same way because both mean
// the same thing to a caller -- "this cut array is not a legal decomposition, do not trust
// anything built from it":
//   - cut[] is not STRICTLY ascending (cut[r+1] > cut[r] for every r, so a zero-width rank
//     cut[r]==cut[r+1] is rejected, not tolerated), or cut[0] != 0, or cut[nproc] != L (checked
//     to a relative 1e-12). This is deliberately stricter than merely non-decreasing: a
//     zero-width rank interval is a degenerate decomposition (a rank that can never win any
//     overlap comparison, ever), not a useful edge case, and rejecting it outright is safer
//     than silently carrying a rank that always loses. This is a DIFFERENT thing from a rank
//     legitimately owning zero NODES (RbdmkOwnerAxis::pos_of_rank returning -1, e.g. whenever
//     nproc > nnode) -- that case has a normal, nonzero-width cut interval and is fully
//     supported; only a zero-WIDTH cut interval is rejected. Also, a non-ascending (folded-back)
//     cut array is not a decomposition of the axis at all -- an earlier version of
//     test/rbdmk/test_halo.cpp built exactly this by accident and it silently double-owned atoms
//     rather than crashing -- silently, because nothing downstream expects to check it,
//     everything downstream ASSUMES it.
//   - the resulting owner[] comes out non-decreasing anyway (defense in depth: for cuts that
//     pass the check above, the overlap argmax is provably monotone in the node index -- see
//     the comment above -- so this should be unreachable, but it is one O(nnode) pass and it
//     is the invariant every later task (contiguous owner blocks, hence a Cartesian owner-box
//     grid, hence a legal 3-pass exchange) actually depends on, not the cuts themselves).
void rbdmk_build_owner_axis(RbdmkOwnerAxis& A, int nproc, const double* cut, int nnode,
                            double L);

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_NODEOWN_H
