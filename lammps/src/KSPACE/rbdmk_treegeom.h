#ifndef LMP_RBDMK_TREEGEOM_H
#define LMP_RBDMK_TREEGEOM_H

// Shared tree geometry / node-ownership arithmetic for the tree-based
// near-field MPI backend (specs/2026-08-07-tree-nearfield-mpi). Ported from
// the standalone upward-pass demo (test/rbdmk/upward/upward_geom.{h,cpp}),
// which proved this exact code at np 3/4/7/9/27 and multi-node to 768 ranks
// (docs/superpowers/plans/upwardpass_demo.md). This file drops the demo's
// physical-unit helpers (box length, cell centres, subdomain reporting) --
// those stay in the demo's Geometry, now a thin wrapper over this class --
// and keeps only the index/ownership math every future task (tree comm,
// upward/downward passes) actually needs, LAMMPS-free like the rest of
// src/KSPACE's rbdmk_* files so it stays testable with plain g++.
//
// Two structural facts drive the whole file (carried over from the demo
// verbatim, because they are still why the code below is correct):
//
//   (1) Ownership factorizes. The overlap volume between node B and rank
//       (px,py,pz) is a product of three per-axis overlaps, so the argmax
//       over ranks is the product of three independent per-axis argmaxes.
//       Taking the lowest index on each axis reproduces "lowest Cartesian
//       rank id wins ties" exactly, because the maximizers form a product
//       set.
//
//   (2) Every set we need is a box. Per axis the owner index is a monotone
//       non-decreasing function of the node index, so the nodes a rank owns
//       form a contiguous range on each axis; likewise the slabs overlapping
//       a node, and the nodes overlapping a slab. Everything is O(1) index
//       math over an RbdmkTreeBox instead of a hash map over node ids.
#include <algorithm>
#include <complex>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace LAMMPS_NS {

// Overlap length between cell i of a uniform n-way split of [0,1) and cell p
// of a uniform P-way split of the same interval, in units of 1/(n*P).
//
// Integer arithmetic on purpose. Node and slab boundaries coincide exactly
// whenever the splits share a factor, and a floating-point overlap test would
// make the owner of such a node depend on rounding -- which would then differ
// between a sender deriving a send plan and a receiver deriving the matching
// recv plan, and deadlock.
inline long long rbdmk_axis_overlap(long long i, long long n, long long p, long long P) {
  const long long lo = std::max(i * P, p * n);
  const long long hi = std::min((i + 1) * P, (p + 1) * n);
  return hi > lo ? hi - lo : 0;
}

// Half-open index range [lo,hi).
struct RbdmkTreeRange {
  int lo = 0, hi = 0;
  int extent() const { return hi > lo ? hi - lo : 0; }
  bool empty() const { return hi <= lo; }
  bool contains(int i) const { return i >= lo && i < hi; }
};

// A PERIODICALLY WRAPPED index range over [0,n), stored as a CANONICAL set of
// disjoint, ascending, half-open intervals -- never as an unwrapped [lo,hi)
// with lo<0 or hi>n [F2]. Task 2 needs this because a margin-expanded producer
// region runs off both ends of an axis, and every consumer of it (membership
// tests, intersections with owned boxes, storage addressing) must speak
// canonical cell indices only: an unwrapped range would let two ranks disagree
// about whether cell 0 and cell n-1 are the same set element, and a schedule
// that disagrees across ranks deadlocks.
//
// At most TWO intervals, because a single wrapped range splits at most once:
//   - empty       -> niv = 0
//   - extent >= n -> the WHOLE axis, canonicalized to exactly one [0,n)
//                    interval with full_axis = true. This canonicalization is
//                    the reason a degenerate margin cannot produce n/2
//                    overlapping copies of the axis.
//   - otherwise   -> one interval [a,b) when b <= n, else the two ascending
//                    intervals [0,b-n) and [a,n).
//
// full_axis is set ONLY by rbdmk_wrap_range (it means "this range covered the
// axis before canonicalization"); derived sets built by intersection leave it
// false even when they happen to cover [0,n).
struct RbdmkWrapSet {
  RbdmkTreeRange iv[2];
  int niv = 0;
  bool full_axis = false;

  bool contains(int i) const {
    for (int k = 0; k < niv; ++k)
      if (iv[k].contains(i)) return true;
    return false;
  }
  int count() const {
    int c = 0;
    for (int k = 0; k < niv; ++k) c += iv[k].extent();
    return c;
  }
  bool empty() const { return count() == 0; }
};

// Canonical wrapped range for the (possibly negative, possibly >= n) half-open
// range [lo,hi) reduced modulo n. lo/hi are long long so a caller may subtract
// and add a margin without pre-clamping.
RbdmkWrapSet rbdmk_wrap_range(long long lo, long long hi, int n);

// Intersection of a canonical wrapped set with a plain (already canonical,
// unwrapped) range. Result is canonical and ascending, at most two intervals.
RbdmkWrapSet rbdmk_wrap_intersect_range(const RbdmkWrapSet &w, const RbdmkTreeRange &r);

// Cartesian product of three ranges.
struct RbdmkTreeBox {
  RbdmkTreeRange a[3];
  long long count() const {
    return (long long) a[0].extent() * a[1].extent() * a[2].extent();
  }
  bool empty() const { return count() == 0; }
  bool contains(int i, int j, int k) const {
    return a[0].contains(i) && a[1].contains(j) && a[2].contains(k);
  }
};

// Per-axis intersection of two boxes; empty on any axis with no overlap.
RbdmkTreeBox rbdmk_box_intersect(const RbdmkTreeBox &x, const RbdmkTreeBox &y);

// O1 TIGHT PER-FACE CELL COVERAGE (plan 2026-08-09-leaf-interface-opt, "O1").
//
// The leaf cells a uniform slab may need once its owned atoms are allowed to
// sit `e` outside its real faces. Inputs are the axis's cell count `n`, its
// slab count `P`, the slab index, and `e` NORMALIZED to the box (e_phys/prd[d])
// -- the same [0,1) frame cell_of and the whole geometry class live in. The
// result is the UNWRAPPED half-open cell range [clo,chi): clo may be negative
// and chi may exceed n, and the caller canonicalizes with rbdmk_wrap_range.
//
// WHAT THIS REPLACES, AND WHY THE ARITHMETIC IS WRITTEN THE WAY IT IS. The
// previous rule was `margin = ceil(e/h) + 1` WHOLE CELLS on every face of every
// slab, so a 3e-5-cell excursion bought 2-3 cells per face -- on a small leaf
// grid that is the whole axis, and the measured consequence was the np=768 live
// collapse (Task 0 baseline). The tight rule keeps the same completeness
// anchor and derives the CELL COVERAGE exactly:
//
//   - The slab's faces are the RATIONALS p/P and (p+1)/P -- the same uniform
//     split the binning frame and RbdmkTreeGeom::owned_box are built on, taken
//     as real numbers here rather than pre-rounded to cells.
//   - The covered interval is [p/P - e, (p+1)/P + e], CLOSED AT THE TOP: the
//     Allreduced excursion is a measured maximum and is therefore ATTAINED, so
//     an atom exactly at slab_hi + e must be inside.
//   - Both endpoints are then widened by exactly ONE nextafter step outward.
//     That is an ulp bound, not a tolerance: it absorbs the last rounding
//     between the excursion as measured (fl(face - u)) and the endpoint as
//     reconstructed (fl(face - e)), which cannot exceed one ulp.
//   - The periodic split happens BEFORE any cell conversion, because cell_of
//     requires u in [0,1) and must never see an out-of-range endpoint; the
//     in-range piece goes through the SAME cell_of the injectors bin atoms
//     with, and the whole-period offset is added back in exact integers.
//
// Net effect: a face gains an extra cell ONLY when it sits within e (+/- 1 ulp)
// of that cell boundary. A face at 1/3 of a cell from the nearest boundary
// costs nothing at any sub-cell excursion; a face exactly ON a boundary (which
// includes both ends of every axis, and every face when P divides n) costs
// exactly one. e >= 1 -- an excursion of a whole box -- degrades to the whole
// axis rather than to a self-overlapping wrapped set. A negative or NaN e is
// clamped to 0.
void rbdmk_tight_cell_range(int n, int P, int slab, double e, long long &clo, long long &chi);

// Smallest box of PARENT indices covering every parent of a box of CHILD
// indices: parent(i) = i>>1 is monotone, so per axis lo -> lo>>1 and
// hi -> ((hi-1)>>1)+1 (the parent of the last child index, plus one, to keep
// the result half-open).
RbdmkTreeBox rbdmk_parent_box(const RbdmkTreeBox &children);

// Dense complex field over a box, node-major, `width` complex slots per node,
// stored as interleaved (re,im) scalars of type T -- a LAMMPS-free variant of
// the demo's NodeField (which stores std::complex<double> directly; this one
// keeps raw interleaved scalars so a peer block can be MPI_Isend'd straight out
// of at(), which is what the upward pass does).
//
// T is the CHANNEL's scalar, exactly as in RbdmkLeafField<T>. [I2, 2026-08-13]
// This used to say "float for the sampled tail, double for the deterministic
// head"; PRODUCTION IS FP32 FOR BOTH since the head channel's FP64 -> FP32
// conversion on this branch. The FP64 head instantiation survives only for the
// -DRBDMK_HEAD_FP64_ORACLE build. RbdmkNodeField (no suffix) is the double
// instantiation, which is what Task 0's gate and the FP64-only callers speak.
//
// Empty boxes are legal and normal (a rank can own no node at a coarse level
// when P > n on an axis): init() then allocates nothing and at() must not be
// called -- every loop over the field is a loop over its own box, so it is not.
template <class T>
struct RbdmkNodeFieldT {
  RbdmkTreeBox box;
  int width = 0;             // slots per node (complex)
  std::vector<T> c;          // 2*width*box.count(), interleaved (re,im)

  void init(const RbdmkTreeBox &b, int w) {
    box = b;
    width = w > 0 ? w : 0;
    c.assign((size_t) b.count() * 2 * (size_t) width, T(0));
  }
  void zero() { std::fill(c.begin(), c.end(), T(0)); }
  long long nnodes() const { return box.count(); }
  long long bytes() const { return (long long) c.capacity() * (long long) sizeof(T); }
  long long slot(int i, int j, int k) const {
    return ((long long) (i - box.a[0].lo) * box.a[1].extent() + (j - box.a[1].lo)) *
               box.a[2].extent() +
           (k - box.a[2].lo);
  }
  T *at(int i, int j, int k) { return c.data() + slot(i, j, k) * 2 * width; }
  const T *at(int i, int j, int k) const { return c.data() + slot(i, j, k) * 2 * width; }
};

using RbdmkNodeField = RbdmkNodeFieldT<double>;

// Slot-compacted per-leaf complex blocks, keyed by CANONICAL leaf id (the
// RbdmkTreeGeom::node_id of a cell at near_leaf_level()).
//
// THE KEY TYPE IS `long long`, BECAUSE THAT IS WHAT node_id RETURNS. It was
// `long` until 2026-08-10, which is the same 64 bits on LP64 and therefore never
// produced a wrong answer here -- but it made the tree layer read as if it had
// two id types (node ids `long long`, leaf ids `long`) with a cast at every
// boundary, and the casts were narrowing on any LLP64 target. Do NOT confuse
// this with the LEGACY halo/exchange interface (rbdmk_exchange.h's
// RbdmkBoxField::occupied), whose ids are dense per-rank BOX indices and are
// still `long` on purpose: different id space, different type, no cast between
// them anywhere. The two surviving `std::vector<long>` occupied() overrides in
// the tree tests (test_treelat.cpp, test_treepipe.cpp) implement THAT interface,
// not this one, and are correct as written -- everything that touches a leaf or
// node id is `long long` on both sides of the tests now.
//
// One field holds every near level for one channel: `width = nlev * p` complex
// slots per leaf, laid out level-major, so block(id,l) hands back that leaf's p
// contiguous mode slots for level l. T is the channel's scalar and PRODUCTION IS
// complex<float> FOR BOTH CHANNELS -- [I2, 2026-08-13] this used to say
// "production keeps those [head coefficients] in FP64", which the head channel's
// FP64 -> FP32 conversion on this branch made false, and it was the worst of the
// seven stale sites because it named "production" explicitly. A maintainer sizing
// head bytes from it computes 8 B/coefficient where production sends 4 -- and head
// bytes matter now: the phase's headline localizes the k-space ceiling to the
// lateral stage (77 % of tree total) on the HEAD channel (95 % of the bytes), so
// this is the project's largest open sizing question. The channel's wire precision
// is a property of the channel, not of this container.
//
// STORAGE MODEL (the eval_level_fast slot pattern): an id -> slot hash plus one
// flat array, so memory is O(active leaves * width) and not O(leaves * width).
// A step touches only the leaves this rank's atoms fall into, which at scale is
// a vanishing fraction of the grid.
//
// PER-STEP EPOCH. begin_step() empties the ACTIVE set -- occupied() goes back
// to empty and every id must be re-activated by block() -- while KEEPING the
// allocated array and the hash's buckets. That is the whole reason the epoch is
// explicit rather than implied by a clear(): a leaf that held charge last step
// and holds none this step must not appear in occupied(), because occupied() is
// what the comm layer turns into a send list, and a stale id is a message with
// nothing in it (or worse, last step's data). A block is zeroed when it is
// activated, never on release, so the reuse is free.
//
// POINTER INVALIDATION -- read this before holding a block pointer across a
// call. Activating a leaf can grow the flat array, and growing a std::vector
// reallocates: EVERY pointer previously returned by block() or find() is
// invalidated by any later block() call that activates a NEW leaf id (a
// block() on an already-active id is safe, as is any number of find()s). So:
//
//   - re-fetch the pointer after each activation, or
//   - pre-activate every id you will touch (one block() pass over the id list)
//     and only then take pointers, or
//   - do not hold a pointer across the call at all.
//
// This matters most for an unpack loop that writes receive buffers into blocks:
// caching `block(id0,l)` and then activating id1..idN before using it is a
// use-after-free, and one that will usually appear to work until the array
// happens to outgrow its capacity.
//
// Requires init() before any block()/find(): width_ is 0 otherwise and every
// block aliases slot 0. Callers with a batch in hand should check
// nmode()/nlev() against it -- RbdmkNear's injectors and eval_from_incoming do,
// because find() derives its offset from the FIELD's p_/nlev_ while the caller
// indexes with the BATCH's size, and a mismatch is silent.
//
// Not thread-safe, matching the rest of the rbdmk_* files (one thread/rank).
template <class T>
struct RbdmkLeafField {
  // Width bookkeeping only; does not allocate. Also resets any existing state,
  // since a width change invalidates every slot.
  void init(int nlev, int p) {
    nlev_ = nlev > 0 ? nlev : 0;
    p_ = p > 0 ? p : 0;
    width_ = (long long) nlev_ * (long long) p_;
    slot_.clear();
    occ_.clear();
    data_.clear();
    nact_ = 0;
  }

  // Start a new step: the active id set becomes empty, the storage stays.
  void begin_step() {
    slot_.clear();    // keeps the bucket array
    occ_.clear();     // keeps capacity
    nact_ = 0;        // data_ keeps its allocation; blocks are zeroed on activation
  }

  // p contiguous complex slots for (leaf_id, level l). Activates the leaf on
  // first touch THIS step, zeroing all nlev*p of its slots.
  //
  // INVALIDATES every pointer previously returned by block()/find() whenever it
  // activates a new id -- see the POINTER INVALIDATION note above. Re-fetch, or
  // pre-activate all ids first.
  std::complex<T> *block(long long leaf_id, int l) {
    const long long s = activate(leaf_id);
    return data_.data() + s * width_ + (long long) l * (long long) p_;
  }

  // Read-only view, or null when the leaf is not active this step. The returned
  // pointer is valid only until the next block() that activates a new id.
  const std::complex<T> *find(long long leaf_id, int l) const {
    typename std::unordered_map<long long, long long>::const_iterator it = slot_.find(leaf_id);
    if (it == slot_.end()) return nullptr;
    return data_.data() + it->second * width_ + (long long) l * (long long) p_;
  }

  // Active canonical ids, in slot order (slot k holds occupied()[k]).
  const std::vector<long long> &occupied() const { return occ_; }

  // Memory this field HOLDS (capacity, not live extent), for the plan's memory
  // guard. The flat array and occ_ are grow-only across an epoch, so the only
  // term that shrinks after begin_step() is the hash's node count -- bytes() is
  // therefore not monotone, and a guard must read it as "footprint now", never
  // as "high-water mark".
  long long bytes() const {
    return (long long) data_.capacity() * (long long) sizeof(std::complex<T>) +
           (long long) occ_.capacity() * (long long) sizeof(long long) +
           (long long) slot_.bucket_count() * (long long) sizeof(void *) +
           (long long) slot_.size() *
               (long long) (sizeof(long long) + sizeof(long long) + sizeof(void *));
  }

  int nlev() const { return nlev_; }
  int nmode() const { return p_; }
  long long width() const { return width_; }
  long long nactive() const { return nact_; }

 private:
  long long activate(long long id) {
    typename std::unordered_map<long long, long long>::iterator it = slot_.find(id);
    if (it != slot_.end()) return it->second;
    const long long s = nact_++;
    slot_.emplace(id, s);
    occ_.push_back(id);
    const size_t lo = (size_t) (s * width_), hi = lo + (size_t) width_;
    if (data_.size() < hi) data_.resize(hi);    // may REALLOCATE: see the
                                                // POINTER INVALIDATION note
    // The iterator's own difference_type, not `long`: `lo`/`hi` are size_t and a
    // cast to `long` is a narrowing one on LLP64 for exactly the array sizes
    // (> 2^31 slots) this container is designed to reach.
    typedef typename std::vector<std::complex<T>>::difference_type diff_t;
    std::fill(data_.begin() + (diff_t) lo, data_.begin() + (diff_t) hi, std::complex<T>(0, 0));
    return s;
  }

  int nlev_ = 0, p_ = 0;
  long long width_ = 0, nact_ = 0;
  std::unordered_map<long long, long long> slot_;
  std::vector<long long> occ_;
  std::vector<std::complex<T>> data_;
};

// Tree indexing, rank grid, and node ownership for a uniform-depth forest of
// nroot[3] root cells refined `nlev` levels, decomposed onto a procgrid[3]
// Cartesian rank grid. Pure index arithmetic in [0,1)-normalized space: no
// physical box length, no coordinates. nlev = RbdmkTree::L (the near-field
// tree's uniform refinement depth); level l runs 0..nlev-1 with leaf level
// nlev-1. Requires nlev >= 1 -- a caller must not construct a tree backend
// when L == 0 (no near levels to distribute).
class RbdmkTreeGeom {
 public:
  void init(const int nroot[3], int nlev, const int procgrid[3]);

  int nlev() const { return nlev_; }
  // Finest NEAR level, nlev-1. Say `near_leaf_level()` in tree-backend code,
  // never `maxlev()` and above all never RbdmkTree::L: production's pair-leaf
  // level is L and the finest NEAR level is L-1, so mixing the two names is a
  // factor-of-two bug in the cell count on every axis. maxlev() is kept only
  // for the upward-pass demo adapter, which predates this distinction.
  int near_leaf_level() const { return nlev_ - 1; }
  int maxlev() const { return nlev_ - 1; }
  int ncell(int l, int d) const { return nroot_[d] << l; }
  long long nnodes(int l) const {
    return (long long) ncell(l, 0) * ncell(l, 1) * ncell(l, 2);
  }
  // Row-major id, x outermost, z fastest.
  long long node_id(int l, int i, int j, int k) const {
    return ((long long) i * ncell(l, 1) + j) * ncell(l, 2) + k;
  }
  // Exact inverse of node_id at the same level. Every caller that used to
  // hand-roll this division chain (the comm layer's leaf_coords, the gates'
  // copies) goes through here instead: two copies of the same inverse are two
  // places to get the axis order wrong, and a swapped x/z there routes a leaf to
  // the wrong owner in a way that only shows up on a non-cubic grid.
  void node_coords(int l, long long id, int c[3]) const {
    const long long ny = ncell(l, 1), nz = ncell(l, 2);
    c[2] = (int) (id % nz);
    c[1] = (int) ((id / nz) % ny);
    c[0] = (int) (id / nz / ny);
  }
  // Parent at level l-1 of a child index at level l has index i>>1; the low
  // bit of a child index is its octant coordinate on that axis.
  static int parent_index(int i) { return i >> 1; }
  static int child_index(int i, int bit) { return 2 * i + bit; }

  int procs(int d) const { return P_[d]; }
  int nranks() const { return P_[0] * P_[1] * P_[2]; }
  int rank_id(int px, int py, int pz) const { return (px * P_[1] + py) * P_[2] + pz; }
  void rank_coords(int r, int c[3]) const {
    c[2] = r % P_[2];
    c[1] = (r / P_[2]) % P_[1];
    c[0] = r / (P_[2] * P_[1]);
  }

  // Owner slab index on one axis for cell i at level l (structural fact (1)
  // above): exact-integer max overlap, strict-> tie-break keeps the lowest
  // slab index.
  int axis_owner(int l, int d, int i) const { return axis_owner_[l * 3 + d][i]; }
  int node_owner_cart(int l, int i, int j, int k) const {
    return rank_id(axis_owner(l, 0, i), axis_owner(l, 1, j), axis_owner(l, 2, k));
  }
  // Reference implementation: brute-force argmax of the 3D overlap volume
  // over all ranks, lowest rank id on ties. Gate-only (O(P) per node); never
  // called on a hot path.
  int node_owner_bruteforce(int l, int i, int j, int k) const;

  // Nodes at level l owned by rank `cart` (structural fact (2) above).
  RbdmkTreeBox owned_box(int l, int cart) const;

  // ---- D8: THE TREE-RANK PREDICATE (tree-comm-opt, `tree_ranks owners`) ----
  // Does rank `cart` own at least ONE representative at ANY level, i.e. does it
  // have any internal-tree work to do at all?
  //
  // PURE, LOCAL, DETERMINISTIC, AND THAT IS THE WHOLE POINT. Every rank can
  // evaluate this for EVERY cart from the geometry alone -- nroot, nlev and
  // procgrid, all of which are identical everywhere by construction -- so the
  // membership of the reduced tree communicator needs NO communication to agree
  // on, and the world<->tree rank translation table can be built locally from
  // the same predicate (RbdmkTreeSchedule::set_tree_ranks_owners, which then
  // CHECKS its locally-derived table against MPI's own numbering once per split
  // rather than trusting this argument).
  //
  // WHY THE OR OVER LEVELS AND NOT JUST THE FINEST. Ownership is a per-level
  // argmax (axis_owner), so a rank that owns nothing at the leaf level can still
  // own a coarse box (n_l < P on some axis makes the coarse levels the SCARCE
  // ones, but the maximizers are not nested across levels in general). A
  // predicate that read only one level could therefore drop a rank that a
  // COARSE-level schedule still names as a peer, which is a deadlock. The OR is
  // the safe direction: it can only ever keep a rank that has nothing to do
  // (harmless -- it runs empty schedules exactly as it does today), never drop
  // one that does.
  bool owns_any_tree_work(int cart) const {
    for (int l = 0; l < nlev_; ++l)
      if (!owned_box(l, cart).empty()) return true;
    return false;
  }
  // Nodes at level l whose cell has positive overlap with rank `cart`'s
  // subdomain. Superset of owned_box; the basis of the static send/recv
  // schedules a comm layer derives with no metadata exchange.
  RbdmkTreeBox touch_box(int l, int cart) const;
  // Ranks whose subdomain overlaps node (l,i,j,k), as a box in rank-grid
  // coordinate space. touch_box and producer_box are the same overlap
  // relation viewed from opposite sides -- see the T0 gate for the symmetry
  // this must satisfy.
  RbdmkTreeBox producer_box(int l, int i, int j, int k) const;

  // Cell holding normalized coordinate u (must be in [0,1)) on axis d at
  // level l. u in [0,1) is load-bearing, not cosmetic:
  //
  //   - when a cell boundary i/n and a slab boundary p/P are the same
  //     rational, (double)i/n and (double)p/P are both the correctly-rounded
  //     value of the same real, hence bit-identical;
  //   - when they are different rationals they differ by at least 1/(n*P),
  //     astronomically more than an ulp.
  //
  // So a u inside slab p always lands in a cell inside touch_box(l,p). Going
  // through physical coordinates instead (u = x/L, boundary = L*i/n) breaks
  // this: the extra rounding lets a particle an ulp below the top of its own
  // subdomain map to a cell the rank does not advertise, and its contribution
  // is then silently dropped. The two correction loops below exist for
  // exactly this reason -- the initial truncating cast is usually right but
  // is not trusted blindly.
  int cell_of(int l, int d, double u) const { return cell_of_n(ncell(l, d), u); }

  // The same function of (cell count, normalized coordinate), with the level
  // and axis already resolved. It is STATIC and public for exactly one reason:
  // rbdmk_tight_cell_range must convert its region endpoints with the SAME
  // truncate/clamp/correct path an atom is binned with, and a second copy of
  // this five-line body is a second place for the coverage and the binning to
  // disagree by one cell -- which is a silently dropped charge, not a crash.
  static int cell_of_n(int n, double u) {
    if (n <= 1) return 0;
    int i = (int) (u * n);
    if (i < 0) i = 0;
    if (i > n - 1) i = n - 1;
    // At most one correction step in practice; loop for safety.
    while (i > 0 && u < (double) i / n) --i;
    while (i < n - 1 && u >= (double) (i + 1) / n) ++i;
    return i;
  }

 private:
  int nroot_[3] = {0, 0, 0};
  int nlev_ = 0;
  int P_[3] = {0, 0, 0};
  // axis_owner_[l*3+d][i] -> owning slab index on that axis
  std::vector<std::vector<int>> axis_owner_;
  // owned_range_[l*3+d][p] -> contiguous cell range owned by slab p
  std::vector<std::vector<RbdmkTreeRange>> owned_range_;
};

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_TREEGEOM_H
