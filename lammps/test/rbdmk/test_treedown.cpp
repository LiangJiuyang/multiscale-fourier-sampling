// Gate T4 for Task 5 of the tree-based near-field MPI backend
// (specs/2026-08-07-tree-nearfield-mpi): the DOWNWARD PASS and the MIRRORED
// LEAF SCATTER -- the last two communication stages of the pipeline.
//
// ---------------------------------------------------------------------------
// WHAT THE TWO STAGES ARE
// ---------------------------------------------------------------------------
//
// DOWNWARD [D1]. After lateral() every level's incoming field I_l sits complete
// on the level-l owners. The accumulated incoming payload at level l is the
// CONCATENATION of a node's own I block with those of all its ancestors,
// level-ascending, block j at complex offset j*p:
//
//     J_l(A) = [ I_0(anc_0(A)) | I_1(anc_1(A)) | ... | I_l(A) ],   width (l+1)*p
//
// with anc_j(A) = A >> (l-j) per axis. Since anc_j(C) = anc_j(parent(C)) for
// every j <= l, the child's first (l+1)*p slots are LITERALLY ITS PARENT'S J:
//
//     J_{l+1}(C) = concat( J_l(parent(C)), I_{l+1}(C) ).
//
// NO ARITHMETIC AND NO PHASE. The whole stage is routing plus two memcpys per
// node, which is why this gate can and does assert BITWISE equality (see below)
// rather than a tolerance.
//
// MIRRORED LEAF SCATTER [D8]. Each near-leaf owner ends up holding that leaf's
// full J payload (width nlev*p). scatter_leaves() sends it back to EXACTLY the
// ranks that sent partials for that leaf THIS STEP -- the per-producer id lists
// reduce_leaves recorded. It is the exact reverse of the injection messages:
// same peers, same ids, opposite direction. NOTHING about the consumer set is
// re-derived from geometry; if it were, the "exactly the ranks that injected"
// property would be a statement about the geometry instead of about the step.
//
// ---------------------------------------------------------------------------
// THREE LAYERS, AND WHAT EACH ONE CAN CATCH THAT THE OTHERS CANNOT
// ---------------------------------------------------------------------------
//
// (T4a) THE IDENTITY LAYER -- the arbiter of the J LAYOUT.
//   Deterministic closed-form values are written straight into I(l) on every
//   owner at every level (no atoms, no physics, no upstream stage), downward()
//   runs, and every level's J is gathered and compared against a LITERAL SERIAL
//   ANCESTOR WALK on rank 0: for each node, for each block j, look up the value
//   the closed form puts at anc_j = node >> (l-j) per axis. The reference shares
//   no code with the implementation -- it is a loop over ids and shifts, with no
//   tree, no ownership and no communication.
//
//   THE COMPARISON IS BITWISE, for BOTH channels. Downward copies; it never
//   sums and never multiplies, so a float channel rounds exactly as little as a
//   double one. Asserting a tolerance here would hide a permuted block.
//
// (T4b) THE MIRROR LAYER -- the arbiter of the per-step CONSUMER SET.
//   The REAL pipeline runs end to end on the Task 2 stray configurations
//   (inject -> reduce_leaves -> upward -> lateral(every level) -> downward ->
//   scatter_leaves), and every rank asserts that the set of leaf ids with
//   blocks in `incoming` is EXACTLY the set it injected this step -- strays,
//   seam atoms and empty ranks included. Then a SECOND step runs with MOVED
//   atoms (half the population, displaced 1.5 leaf widths on every axis, so the
//   touched set both shrinks and shifts) and the NEW set must be delivered. The
//   world is required to actually change its set between the steps, so a mirror
//   that was accidentally cumulative -- or static -- cannot pass silently.
//
// (T4c) THE VALUE LAYER -- the arbiter of the PAYLOAD.
//   The leaf-level J of every owner and every rank's received blocks are
//   gathered on rank 0 and compared BITWISE: what rank r received for leaf b
//   must be the bits the owner of b holds for b. This is what makes (T4b) a
//   statement about delivery rather than about an empty envelope.
//
// (T4d) REDs, runner-asserted at np=6 (see run_tree_tests.sh):
//   -DRBDMK_RED_DOWN_WRONG_ANC     the child copies the parent's J one block
//                                  short and appends its own I over the parent's
//                                  DEEPEST block -- the off-by-one ancestor. Must
//                                  fail (T4a) at every level >= 1.
//   -DRBDMK_RED_DOWN_STALE_MIRROR  scatter_leaves uses the PREVIOUS step's
//                                  mirror lists. Must fail (T4b).
//
// CONFIGURATIONS. (T4a) needs no physics, so it runs on raw RbdmkTreeGeom
// geometries including ones RbdmkTree cannot represent (axis dims 1 and 2, where
// P > n on an axis and most ranks own nothing at a coarse level). (T4b/T4c) run
// on the real Task 2 configurations -- nroot 3 and 5, nonzero boxlo, a permuted
// cart -> MPI rank map, L=1, and a clustered case where whole ranks inject
// nothing. Every ordered factorization of the world size is run at both layers.
//
// ORPHAN PARENTS ARE REQUIRED, NOT HOPED FOR. A parent's owner may own NONE of
// its eight children (ownership is per-axis argmax, so it happens as soon as a
// parent's axis-owner is neither child's), and downward for such a parent is
// PURE SEND: the owner routes J to ranks it is not one of. At np=7 the 3^3
// geometries must produce a positive world orphan count, computed in this file
// from the geometry rather than read back out of the schedule.
//
// AND SO IS DOWNWARD TRAFFIC. An ALIGNED geometry legitimately needs no downward
// message at all -- every parent's owner owns all eight children -- so
// non-vacuity is asserted over the whole identity matrix rather than per case.

#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include "rbdmk_tree_comm.h"
#include "rbdmk_treegeom.h"
#include "tree_test_util.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

using namespace LAMMPS_NS;
using namespace tree_test;

namespace {

enum Channel { CH_SYN, CH_HEAD, CH_TAIL };
const char *ch_name(Channel c)
{
  return c == CH_SYN ? "syn(fp64)"
                    : (c == CH_HEAD ? (RBDMK_HEAD_IS_FP32 ? "head(fp32)" : "head(fp64)")
                                    : "tail(fp32)");
}

template <class F> void for_box(const RbdmkTreeBox &b, F f)
{
  for (int i = b.a[0].lo; i < b.a[0].hi; ++i)
    for (int j = b.a[1].lo; j < b.a[1].hi; ++j)
      for (int k = b.a[2].lo; k < b.a[2].hi; ++k) f(i, j, k);
}

// ---- the (T4a) closed form -------------------------------------------------
// Keyed by (level, node id) through tree_test::syn_value's two-moduli key, so a
// value identifies BOTH which node it came from and which level's block it is.
// 104729 is not a multiple of 7, so 7*id + 104729*l collides only if the levels
// differ by a multiple of 7 -- more depth than any geometry here has, and
// check_injectivity asserts the property over the exact key set used rather
// than trusting this sentence.
long long down_key(int l, long long id) { return id * 7 + 13 + 104729LL * (long long) l; }
std::complex<double> down_value(int l, long long id, int s)
{
  return syn_value(down_key(l, id), l, s);
}

void check_injectivity(int max_nlev, long long max_nodes)
{
  if (me != 0) return;
  struct KV {
    double re, im;
    long long key;
    bool operator<(const KV &o) const
    {
      return re != o.re ? re < o.re : (im != o.im ? im < o.im : key < o.key);
    }
  };
  std::vector<KV> v;
  for (int l = 0; l < max_nlev; ++l)
    for (long long id = 0; id < max_nodes; ++id) {
      const std::complex<double> z = down_value(l, id, 0);
      v.push_back(KV{z.real(), z.imag(), down_key(l, id)});
    }
  std::sort(v.begin(), v.end());
  long long ncoll = 0, a = -1, b = -1;
  for (size_t i = 1; i < v.size(); ++i)
    if (v[i].re == v[i - 1].re && v[i].im == v[i - 1].im) {
      ++ncoll;
      if (a < 0) {
        a = v[i - 1].key;
        b = v[i].key;
      }
    }
  if (ncoll)
    fail("down_value: %lld colliding (level,node) pairs over %zu keys (e.g. %lld and %lld) -- a "
         "block permutation within a collision class would be invisible to this gate",
         ncoll, v.size(), a, b);
  else
    std::printf("  down_value injective over %zu (level,node-id) keys\n", v.size());
}

// A synthetic twist table for the structural channel: 27*p complex<float>, row
// 13 the identity (matching RbdmkNear::twist_factors' convention), every other
// row far from 1 so the lateral stage the pipeline runs is not a no-op. Its
// VALUES are irrelevant to what (T4b)/(T4c) assert -- only that the stages ran.
void syn_twist(int p, int l, std::vector<std::complex<float>> &tw)
{
  tw.assign(27 * (size_t) p, std::complex<float>(1.0f, 0.0f));
  for (int sh = 0; sh < 27; ++sh) {
    if (sh == 13) continue;
    for (int s = 0; s < p; ++s) {
      const double a = 0.37 * sh + 0.11 * s + 0.23 * l;
      tw[(size_t) sh * p + (size_t) s] =
          std::complex<float>((float) std::cos(a), (float) std::sin(a));
    }
  }
}

// ---- gathering -------------------------------------------------------------
// Every rank's owned level-l field, as (node id, 2*width scalars) pairs, on
// rank 0. Same shape as test_treeup's gather_level but the width comes from the
// FIELD, because a J field's width is (l+1)*p and not p.
template <class T>
void gather_field(const RbdmkNodeFieldT<T> &F, const RbdmkTreeGeom &G, int l, MPI_Comm comm,
                  std::vector<long long> &ids, std::vector<T> &vals, std::vector<int> &from)
{
  const int wsc = 2 * F.width;
  std::vector<long long> myids;
  std::vector<T> myvals;
  for_box(F.box, [&](int i, int j, int k) {
    myids.push_back(G.node_id(l, i, j, k));
    const T *v = F.at(i, j, k);
    myvals.insert(myvals.end(), v, v + wsc);
  });
  const int nloc = (int) myids.size();

  std::vector<int> cnt((size_t) nprocs, 0), disp((size_t) nprocs, 0), vcnt((size_t) nprocs, 0),
      vdisp((size_t) nprocs, 0);
  MPI_Gather(&nloc, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, comm);
  int tot = 0;
  if (me == 0) {
    for (int r = 0; r < nprocs; ++r) {
      disp[(size_t) r] = tot;
      tot += cnt[(size_t) r];
      vcnt[(size_t) r] = cnt[(size_t) r] * wsc;
    }
    for (int r = 1; r < nprocs; ++r)
      vdisp[(size_t) r] = vdisp[(size_t) r - 1] + vcnt[(size_t) r - 1];
  }
  ids.assign((size_t) std::max(tot, 1), 0);
  vals.assign((size_t) std::max(tot, 1) * (size_t) std::max(wsc, 1), T(0));
  from.assign((size_t) std::max(tot, 1), -1);
  MPI_Gatherv(myids.data(), nloc, MPI_LONG_LONG, ids.data(), cnt.data(), disp.data(), MPI_LONG_LONG,
              0, comm);
  MPI_Gatherv(myvals.data(), nloc * wsc, mpi_t<T>(), vals.data(), vcnt.data(), vdisp.data(),
              mpi_t<T>(), 0, comm);
  if (me == 0) {
    for (int r = 0; r < nprocs; ++r)
      for (int k = 0; k < cnt[(size_t) r]; ++k) from[(size_t) (disp[(size_t) r] + k)] = r;
    ids.resize((size_t) tot);
    vals.resize((size_t) tot * (size_t) wsc);
    from.resize((size_t) tot);
  } else {
    ids.clear();
    vals.clear();
    from.clear();
  }
}

// Every rank's (leaf id, 2*width scalars) blocks of a sparse leaf field, on
// rank 0, tagged with the rank that holds them.
template <class T>
void gather_leaf_blocks(const RbdmkLeafField<T> &F, int width, MPI_Comm comm,
                        std::vector<long long> &ids, std::vector<T> &vals, std::vector<int> &from)
{
  const int wsc = 2 * width;
  std::vector<long long> myids;
  std::vector<T> myvals;
  for (long long id : F.occupied()) {
    myids.push_back(id);
    const std::complex<T> *b = F.find(id, 0);
    const T *raw = reinterpret_cast<const T *>(b);
    myvals.insert(myvals.end(), raw, raw + wsc);
  }
  const int nloc = (int) myids.size();

  std::vector<int> cnt((size_t) nprocs, 0), disp((size_t) nprocs, 0), vcnt((size_t) nprocs, 0),
      vdisp((size_t) nprocs, 0);
  MPI_Gather(&nloc, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, comm);
  int tot = 0;
  if (me == 0) {
    for (int r = 0; r < nprocs; ++r) {
      disp[(size_t) r] = tot;
      tot += cnt[(size_t) r];
      vcnt[(size_t) r] = cnt[(size_t) r] * wsc;
    }
    for (int r = 1; r < nprocs; ++r)
      vdisp[(size_t) r] = vdisp[(size_t) r - 1] + vcnt[(size_t) r - 1];
  }
  ids.assign((size_t) std::max(tot, 1), 0);
  vals.assign((size_t) std::max(tot, 1) * (size_t) wsc, T(0));
  from.assign((size_t) std::max(tot, 1), -1);
  MPI_Gatherv(myids.data(), nloc, MPI_LONG_LONG, ids.data(), cnt.data(), disp.data(), MPI_LONG_LONG,
              0, comm);
  MPI_Gatherv(myvals.data(), nloc * wsc, mpi_t<T>(), vals.data(), vcnt.data(), vdisp.data(),
              mpi_t<T>(), 0, comm);
  if (me == 0) {
    for (int r = 0; r < nprocs; ++r)
      for (int k = 0; k < cnt[(size_t) r]; ++k) from[(size_t) (disp[(size_t) r] + k)] = r;
    ids.resize((size_t) tot);
    vals.resize((size_t) tot * (size_t) wsc);
    from.resize((size_t) tot);
  } else {
    ids.clear();
    vals.clear();
    from.clear();
  }
}

// ---- shared per-level assertions -------------------------------------------
// Fan-out bound and per-level conservation. Returns the world-wide number of
// parent J blocks that crossed the wire, which the driver accumulates: a
// geometry where every parent's owner also owns all eight children needs NO
// downward message and is correct with zero traffic, so non-vacuity can only be
// asserted over the whole configuration matrix, not per case.
template <class T>
long long check_down_stats(const RbdmkTreeComm<T> &tc, const RbdmkTreeSchedule &sched, int nlev,
                           const char *what, bool verbose)
{
  MPI_Comm comm = MPI_COMM_WORLD;
  const int ndown = nlev > 1 ? nlev - 1 : 0;
  if ((int) tc.stats().down.size() != ndown) {
    fail("%s: stats().down has %zu levels, expected %d", what, tc.stats().down.size(), ndown);
    return 0;
  }
  if (sched.n_down_levels() != ndown) {
    fail("%s: schedule has %d downward levels, expected %d", what, sched.n_down_levels(), ndown);
    return 0;
  }
  long long world_nodes = 0;
  for (int plev = 0; plev < ndown; ++plev) {
    const RbdmkTreePhase &ph = tc.stats().down[(size_t) plev];
    if (ph.max_fanout > 8)
      fail("%s: down[%d].max_fanout = %d > 8 -- a parent has only 8 children, so it cannot have "
           "more than 8 distinct remote child-owners",
           what, plev, ph.max_fanout);
    if (sched.down_level(plev).max_fanout != ph.max_fanout)
      fail("%s: down[%d] reports fan-out %d but the schedule computed %d", what, plev,
           ph.max_fanout, sched.down_level(plev).max_fanout);
    long long lo[5] = {ph.msgs, ph.msgs_recv, ph.bytes, ph.bytes_recv, ph.nodes},
              hi[5] = {0, 0, 0, 0, 0};
    MPI_Allreduce(lo, hi, 5, MPI_LONG_LONG, MPI_SUM, comm);
    if (me == 0 && (hi[0] != hi[1] || hi[2] != hi[3]))
      fail("%s: down[%d] stats not conserved: msgs %lld vs %lld, bytes %lld vs %lld", what, plev,
           hi[0], hi[1], hi[2], hi[3]);
    world_nodes += hi[4];
    if (verbose && me == 0)
      std::printf("      down[%d]: %lld parent blocks / %lld msgs world-wide, fan-out %d\n", plev,
                  hi[4], hi[0], ph.max_fanout);
  }
  return world_nodes;
}

// ---------------------------------------------------------------------------
// (T4a) the identity layer
// ---------------------------------------------------------------------------

template <class T>
long long run_identity(const char *name, const int nroot[3], int nlev, const int pg[3], int p,
                       bool permute, bool require_orphans, bool verbose)
{
  char what[192];
  std::snprintf(what, sizeof(what), "ident-%s/%dx%dx%d/%s", name, pg[0], pg[1], pg[2],
                std::is_same<T, double>::value ? "fp64" : "fp32");

  RbdmkTreeGeom G;
  G.init(nroot, nlev, pg);
  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = permute ? (c + 1) % nprocs : c;
  int mycart = -1;
  for (int c = 0; c < nprocs; ++c)
    if (rank_map[(size_t) c] == me) mycart = c;

  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);
  const double e_zero[3] = {0.0, 0.0, 0.0};
  sched.set_excursion(e_zero);

  RbdmkTreeComm<T> tc;
  tc.init(&sched, p, 1LL << 30);

  // The closed form, straight into I(l) on every owner. Nothing upstream runs,
  // so this layer tests downward() and only downward().
  for (int l = 0; l < nlev; ++l)
    for_box(tc.I(l).box, [&](int i, int j, int k) {
      const long long id = G.node_id(l, i, j, k);
      T *v = tc.I(l).at(i, j, k);
      for (int s = 0; s < p; ++s) {
        const std::complex<double> z = down_value(l, id, s);
        v[2 * s] = (T) z.real();
        v[2 * s + 1] = (T) z.imag();
      }
    });

  tc.downward();

  // J(l) must span EXACTLY owned_box(l) and be (l+1)*p wide: the comparison
  // below walks the gathered ids and would silently miss a node the field never
  // had, or read the wrong slots if the width drifted.
  for (int l = 0; l < nlev; ++l) {
    const RbdmkTreeBox ob = G.owned_box(l, mycart);
    for (int d = 0; d < 3; ++d)
      if (tc.J(l).box.a[d].lo != ob.a[d].lo || tc.J(l).box.a[d].hi != ob.a[d].hi)
        fail("%s: J(%d).box axis %d is [%d,%d) but owned_box is [%d,%d)", what, l, d,
             tc.J(l).box.a[d].lo, tc.J(l).box.a[d].hi, ob.a[d].lo, ob.a[d].hi);
    if (tc.J(l).width != (l + 1) * p)
      fail("%s: J(%d).width = %d, expected (%d+1)*%d = %d", what, l, tc.J(l).width, l, p,
           (l + 1) * p);
  }

  // L = 1: no downward edge exists at all, and J(0) must be I(0) bitwise.
  if (nlev == 1) {
    if (!tc.stats().down.empty())
      fail("%s: nlev==1 but stats().down has %zu levels -- a downward exchange ran with no child "
           "level to send to",
           what, tc.stats().down.size());
    bool bad = false;
    for_box(tc.J(0).box, [&](int i, int j, int k) {
      if (bad) return;
      const T *a = tc.J(0).at(i, j, k);
      const T *b = tc.I(0).at(i, j, k);
      for (int s = 0; s < 2 * p; ++s)
        if (a[s] != b[s]) {
          fail("%s: nlev==1 but J(0) differs from I(0) at node (%d,%d,%d) slot %d", what, i, j, k,
               s);
          bad = true;
          return;
        }
    });
  }

  const long long world_blocks = check_down_stats(tc, sched, nlev, what, verbose);

  // ---- ORPHAN PARENTS: the case where downward is PURE SEND ----------------
  // A parent's owner may own NONE of its eight children -- ownership is per-axis
  // argmax, so it happens as soon as a parent's axis-owner is neither child's
  // axis-owner (nroot 3 against 7 slabs on one axis, for instance). Such a
  // parent's owner routes J to ranks it is not one of, and nothing local
  // shortcuts it. The count is computed HERE, from the geometry, independently
  // of the schedule's own bookkeeping: the point is to prove the configuration
  // matrix REACHES the case, not to re-read a number the implementation
  // produced.
  {
    long long mine = 0;
    for (int plev = 0; plev + 1 < nlev; ++plev)
      for_box(G.owned_box(plev, mycart), [&](int i, int j, int k) {
        bool any = false;
        for (int b = 0; b < 8; ++b)
          if (G.node_owner_cart(plev + 1, RbdmkTreeGeom::child_index(i, (b >> 2) & 1),
                                RbdmkTreeGeom::child_index(j, (b >> 1) & 1),
                                RbdmkTreeGeom::child_index(k, b & 1)) == mycart)
            any = true;
        if (!any) ++mine;
      });
    long long all = 0;
    MPI_Allreduce(&mine, &all, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0 && require_orphans && all == 0)
      fail("%s: no orphan parent anywhere in the world, but this geometry was chosen because a "
           "parent's owner owns none of its eight children here -- the pure-send downward path is "
           "not being exercised",
           what);
    if (me == 0 && (verbose || require_orphans))
      std::printf("      orphan parents (world) %lld%s\n", all,
                  require_orphans ? "  [REQUIRED > 0 on this geometry]" : "");
  }

  // ---- the literal serial ancestor walk, rank 0 ----------------------------
  for (int l = 0; l < nlev; ++l) {
    std::vector<long long> ids;
    std::vector<T> vals;
    std::vector<int> from;
    gather_field(tc.J(l), G, l, MPI_COMM_WORLD, ids, vals, from);
    if (me != 0) continue;

    const int w = (l + 1) * p;
    if ((long long) ids.size() != G.nnodes(l)) {
      fail("%s: level %d delivered %zu J nodes, but the level has %lld", what, l, ids.size(),
           G.nnodes(l));
      continue;
    }
    {
      std::vector<long long> s(ids);
      std::sort(s.begin(), s.end());
      bool dup = false;
      for (size_t k = 1; k < s.size(); ++k)
        if (s[k] == s[k - 1]) dup = true;
      if (dup) {
        fail("%s: a level-%d node appears in more than one rank's J(l)", what, l);
        continue;
      }
    }

    long long nbad = 0, first_node = -1;
    int first_block = -1, first_slot = -1;
    double got = 0.0, want = 0.0;
    for (size_t t = 0; t < ids.size(); ++t) {
      int c[3];
      G.node_coords(l, ids[t], c);
      if (sched.rank_of_cart(G.node_owner_cart(l, c[0], c[1], c[2])) != from[t]) {
        fail("%s: level %d node %lld reported by rank %d but owned by rank %d", what, l, ids[t],
             from[t], sched.rank_of_cart(G.node_owner_cart(l, c[0], c[1], c[2])));
        break;
      }
      const T *g = &vals[t * (size_t) (2 * w)];
      for (int j = 0; j <= l; ++j) {
        // The literal ancestor: anc_j = node >> (l-j) on every axis. No tree, no
        // ownership, no communication -- the definition itself.
        int a[3];
        for (int d = 0; d < 3; ++d) a[d] = c[d] >> (l - j);
        const long long aid = G.node_id(j, a[0], a[1], a[2]);
        for (int s = 0; s < p; ++s) {
          const std::complex<double> z = down_value(j, aid, s);
          const T re = (T) z.real(), im = (T) z.imag();
          const T gr = g[2 * (j * p + s)], gi = g[2 * (j * p + s) + 1];
          if (gr != re || gi != im) {
            ++nbad;
            if (first_node < 0) {
              first_node = ids[t];
              first_block = j;
              first_slot = s;
              got = (double) gr;
              want = (double) re;
            }
          }
        }
      }
    }
    // BITWISE, on purpose: downward only copies, so there is nothing to round.
    if (nbad)
      fail("%s: level %d J deviates from the literal serial ancestor walk in %lld slots (first: "
           "node %lld block %d mode %d, got %.17g want %.17g)",
           what, l, nbad, first_node, first_block, first_slot, got, want);
    else if (verbose)
      std::printf("      level %d: %lld nodes x %d blocks bitwise equal to the ancestor walk\n", l,
                  G.nnodes(l), l + 1);
  }
  return world_blocks;
}

// ---------------------------------------------------------------------------
// (T4b)/(T4c) the full-pipeline mirror layer
// ---------------------------------------------------------------------------

struct Ctx {
  RbdmkTree Tr;
  RbdmkKernels K;
  RbdmkNear N;
  std::vector<NearMode> batch, hbatch;
  double prd[3];
};

bool setup_ctx(const Config &cfg, Ctx &C)
{
  const int nroot = (int) std::lround(cfg.boxL / cfg.rc);
  double box[3] = {cfg.boxL, cfg.boxL, cfg.boxL};
  const long want = (long) nroot * nroot * nroot * (1L << (3 * cfg.depth));
  C.Tr.init_topology(box, cfg.rc, (int) want, 1);
  if (C.Tr.L != cfg.depth) {
    if (me == 0) fail("%s: tree depth %d != %d", cfg.name, C.Tr.L, cfg.depth);
    return false;
  }
  for (int d = 0; d < 3; ++d) C.prd[d] = cfg.boxL;
  C.K.init(1e-6, cfg.rc, cfg.depth);
  C.N.init(C.K);
  C.N.head_batch(1, C.hbatch);
  C.N.sample_tail(1, 8, 0xC0FFEEULL, C.batch);
  if (C.hbatch.empty() || C.batch.empty()) {
    if (me == 0)
      fail("%s: empty batch (head %zu tail %zu)", cfg.name, C.hbatch.size(), C.batch.size());
    return false;
  }
  return true;
}

const int kSynModes = 3;

// The structural per-leaf injection: closed form in (global atom tag, level,
// mode). The leaf ALWAYS comes from the coordinate, never from rank geometry.
void syn_inject(const RbdmkTreeGeom &G, const double *xw, const double *prd, const long long *tag,
                int n, int nlev, int p, RbdmkLeafField<double> &F)
{
  for (int i = 0; i < n; ++i) {
    const long long id = leaf_of(G, &xw[3 * (size_t) i], prd);
    std::complex<double> *base = F.block(id, 0);
    for (int l = 0; l < nlev; ++l)
      for (int s = 0; s < p; ++s) base[(long long) l * p + s] += syn_value(tag[i], l, s);
  }
}

// Step 2's atoms: the first half of step 1's, displaced 1.5 leaf widths on every
// axis and re-wrapped. That both SHRINKS the population and MOVES every atom
// across at least one leaf boundary, so the touched leaf set genuinely changes
// -- which is the whole point of the second step.
void move_atoms(const RbdmkTreeGeom &G, const double *prd, const Atoms &A, Atoms &B)
{
  const int lv = G.near_leaf_level();
  const int keep = A.n > 1 ? (A.n + 1) / 2 : A.n;
  B.xw.assign((size_t) keep * 3, 0.0);
  B.q.assign((size_t) keep, 0.0);
  B.tag.assign((size_t) keep, 0);
  B.cls.assign((size_t) keep, 0);
  B.n = keep;
  B.planted = false;
  for (int i = 0; i < keep; ++i) {
    for (int d = 0; d < 3; ++d)
      B.xw[3 * (size_t) i + d] =
          wrap_to(A.xw[3 * (size_t) i + d] + 1.5 * prd[d] / G.ncell(lv, d), prd[d]);
    B.q[(size_t) i] = A.q[(size_t) i];
    B.tag[(size_t) i] = A.tag[(size_t) i];
    B.cls[(size_t) i] = A.cls[(size_t) i];
  }
}

// One step of the REAL pipeline, plus the mirror and value assertions. Fills
// `received` with the sorted leaf ids this rank got back, which the caller
// compares ACROSS the two steps.
template <class T>
void run_step(const Config &cfg, Ctx &C, const RbdmkTreeGeom &G, const RbdmkTreeSchedule &sched,
              RbdmkTreeComm<T> &tc, const Atoms &A, Channel ch, int p, const char *gridtag,
              int step, bool verbose, std::vector<long long> &received)
{
  const int nlev = G.nlev(), lv = G.near_leaf_level();
  MPI_Comm comm = MPI_COMM_WORLD;
  char what[224];
  std::snprintf(what, sizeof(what), "%s/%s/%s/step%d", cfg.name, gridtag, ch_name(ch), step);

  const std::vector<NearMode> &batch = (ch == CH_HEAD) ? C.hbatch : C.batch;

  RbdmkLeafField<T> partials;
  partials.init(nlev, p);
  partials.begin_step();
  // WHICH INJECTOR: by CHANNEL. The `if constexpr` guards exist only for
  // COMPILABILITY (each injector takes one concrete field type); the type stopped
  // naming the channel when the head went FP32 and became `float` like the tail.
  // The SYN channel stays FP64 on purpose, so the double transport template is
  // still exercised in a production build.
  bool did_inject = false;
  if constexpr (std::is_same<T, double>::value) {
    if (ch == CH_SYN) {
      syn_inject(G, A.xw.data(), C.prd, A.tag.data(), A.n, nlev, p, partials);
      did_inject = true;
    }
  }
  if constexpr (std::is_same<T, RbdmkHeadScalar>::value) {
    if (ch == CH_HEAD) {
      C.N.inject_head(G, A.xw.data(), C.prd, A.q.data(), A.n, batch, partials);
      did_inject = true;
    }
  }
  if constexpr (std::is_same<T, float>::value) {
    if (ch == CH_TAIL) {
      C.N.inject_tail(G, A.xw.data(), C.prd, A.q.data(), A.n, batch, partials);
      did_inject = true;
    }
  }
  if (!did_inject) fail("%s: no injector for this channel at this scalar type", what);

  // The set this rank injected THIS STEP, before anything else can touch it.
  std::vector<long long> injected;
  for (long id : partials.occupied()) injected.push_back((long long) id);
  std::sort(injected.begin(), injected.end());

  tc.reduce_leaves(partials);
  tc.upward();
  for (int l = 0; l < nlev; ++l) {
    std::vector<std::complex<float>> tw;
    if (ch == CH_SYN) syn_twist(p, l, tw);
    else C.N.twist_factors(C.Tr, l, batch, tw);
    tc.lateral(l, tw.data());
  }
  tc.downward();

  RbdmkLeafField<T> incoming;
  incoming.init(nlev, p);
  tc.scatter_leaves(incoming);

  // ---- (T4b) the mirror property, on EVERY rank ----------------------------
  received.clear();
  for (long long id : incoming.occupied()) received.push_back(id);
  std::sort(received.begin(), received.end());
  {
    std::vector<long long> a(injected), b(received);
    a.erase(std::unique(a.begin(), a.end()), a.end());
    b.erase(std::unique(b.begin(), b.end()), b.end());
    if (a != b) {
      long long only_inj = 0, only_rec = 0, ex_i = -1, ex_r = -1;
      for (long long id : a)
        if (!std::binary_search(b.begin(), b.end(), id)) {
          ++only_inj;
          if (ex_i < 0) ex_i = id;
        }
      for (long long id : b)
        if (!std::binary_search(a.begin(), a.end(), id)) {
          ++only_rec;
          if (ex_r < 0) ex_r = id;
        }
      fail("%s: the scattered leaf set is not the injected set -- %lld injected but not received "
           "(e.g. %lld), %lld received but not injected (e.g. %lld); %zu injected, %zu received",
           what, only_inj, ex_i, only_rec, ex_r, a.size(), b.size());
    }
  }

  // ---- scatter stats: conservation, and the fan bound ----------------------
  {
    const RbdmkTreePhase &ph = tc.stats().scatter;
    long long lo[5] = {ph.msgs, ph.msgs_recv, ph.bytes, ph.bytes_recv, ph.nodes},
              hi[5] = {0, 0, 0, 0, 0};
    MPI_Allreduce(lo, hi, 5, MPI_LONG_LONG, MPI_SUM, comm);
    if (me == 0 && (hi[0] != hi[1] || hi[2] != hi[3]))
      fail("%s: scatter stats not conserved: msgs %lld vs %lld, bytes %lld vs %lld", what, hi[0],
           hi[1], hi[2], hi[3]);
    if (ph.nodes != (long long) received.size())
      fail("%s: scatter reports %lld delivered blocks but `incoming` holds %zu", what, ph.nodes,
           received.size());
    // THE PHASE TIMERS MUST PARTITION THE STAGE. All four are DISJOINT slices of
    // one stage measured on one clock, and their sum IS the stage -- not
    // approximately, but as a matter of arithmetic. Asserting it is what turns a
    // double-counted timer from an invisible reporting error into a test
    // failure: the count handshake really was charged to t_wait twice, and this
    // check (sum 0.030 ms against a 0.021 ms stage at np=6) is what caught it.
    //
    // THE SPELLING CHANGED ON 2026-08-10, THE PROPERTY DID NOT. t_local used to
    // be the WHOLE stage and this read `pack + wait + unpack <= t_local`; that
    // made the §17 t_ms column (which sums all four) count the leaf stages'
    // sub-intervals twice. t_local is now the RESIDUAL -- stage minus the three
    // sub-timers, computed but deliberately NOT clamped -- so the identical
    // statement is `t_local >= 0`. A sub-timer that claims an interval twice
    // drives it negative, exactly as it used to drive `parts` above the stage.
    // The slack is one nanosecond, for the subtraction only.
    {
      const double parts = ph.t_pack + ph.t_wait + ph.t_unpack;
      if (ph.t_local < -1e-9)
        fail("%s: scatter phase timers do not partition the stage: pack %.6f + wait %.6f + unpack "
             "%.6f = %.6f ms exceeds the stage's own %.6f ms -- some interval is counted twice",
             what, 1e3 * ph.t_pack, 1e3 * ph.t_wait, 1e3 * ph.t_unpack, 1e3 * parts,
             1e3 * (parts + ph.t_local));
    }
    if (verbose && me == 0) {
      std::printf("      scatter: %lld blocks delivered world-wide, %lld msgs\n", hi[4], hi[0]);
      // Rank 0's own timers, in ms. The four are disjoint slices, so `total` is
      // their sum -- which is the cheap sanity check on the phase accounting,
      // and the one that showed t_wait double-counting the count handshake.
      const double total = ph.t_local + ph.t_pack + ph.t_wait + ph.t_unpack;
      std::printf("      scatter timers [rank 0]: total %.3f  local %.3f  pack %.3f  wait %.3f  "
                  "unpack %.3f ms  (wait/total %.2f)\n",
                  1e3 * total, 1e3 * ph.t_local, 1e3 * ph.t_pack, 1e3 * ph.t_wait,
                  1e3 * ph.t_unpack, total > 0 ? ph.t_wait / total : 0.0);
    }
  }

  check_down_stats(tc, sched, nlev, what, false);

  // ---- (T4c) value integrity: what I got is what the owner holds -----------
  {
    std::vector<long long> jids, rids;
    std::vector<T> jvals, rvals;
    std::vector<int> jfrom, rfrom;
    gather_field(tc.J(lv), G, lv, comm, jids, jvals, jfrom);
    gather_leaf_blocks(incoming, (int) (nlev * p), comm, rids, rvals, rfrom);
    if (me == 0) {
      const int wsc = 2 * nlev * p;
      std::vector<long long> where((size_t) G.nnodes(lv), -1);
      bool ok = true;
      for (size_t t = 0; t < jids.size(); ++t) {
        if (jids[t] < 0 || jids[t] >= G.nnodes(lv)) {
          fail("%s: gathered leaf J id %lld out of range", what, jids[t]);
          ok = false;
          break;
        }
        where[(size_t) jids[t]] = (long long) t;
      }
      long long nbad = 0, ex_id = -1;
      int ex_rank = -1, ex_slot = -1;
      if (ok)
        for (size_t t = 0; t < rids.size(); ++t) {
          const long long w = where[(size_t) rids[t]];
          if (w < 0) {
            fail("%s: rank %d received leaf %lld, which no owner reported a J for", what, rfrom[t],
                 rids[t]);
            break;
          }
          const T *a = &rvals[t * (size_t) wsc];
          const T *b = &jvals[(size_t) w * (size_t) wsc];
          for (int s = 0; s < wsc; ++s)
            if (a[s] != b[s]) {
              ++nbad;
              if (ex_id < 0) {
                ex_id = rids[t];
                ex_rank = rfrom[t];
                ex_slot = s;
              }
              break;
            }
        }
      if (nbad)
        fail("%s: %lld received leaf blocks differ from the owner's J (first: rank %d leaf %lld "
             "slot %d) -- the scatter payload is not the owner's payload",
             what, nbad, ex_rank, ex_id, ex_slot);
    }
  }

}

void run_pipeline_case(const Config &cfg, Ctx &C, const int pg[3], bool verbose)
{
  RbdmkTreeGeom G;
  G.init(C.Tr.nroot, C.Tr.L, pg);

  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c)
    rank_map[(size_t) c] = cfg.permute_ranks ? (c + 1) % nprocs : c;
  int mycart = -1;
  for (int c = 0; c < nprocs; ++c)
    if (rank_map[(size_t) c] == me) mycart = c;

  char gridtag[64];
  std::snprintf(gridtag, sizeof(gridtag), "%dx%dx%d", pg[0], pg[1], pg[2]);

  Atoms A1, A2;
  gen_atoms(G, cfg, mycart, me, A1);
  move_atoms(G, C.prd, A1, A2);

  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);
  // ONE schedule for BOTH steps: the margin covers the worst excursion of
  // either, so the schedule -- and therefore the peer set -- is identical
  // across the two steps. Anything that changes between them is the MIRROR,
  // which is exactly the per-step object under test.
  // BOTH steps' atoms, because the coverage is built once and must carry the
  // second step's strays too -- max per axis, exactly as an Allreduced maximum
  // over a longer run would give.
  double e1[3], e2[3], e_all[3];
  compute_excursion(G, A1, C.prd, mycart, MPI_COMM_WORLD, e1);
  compute_excursion(G, A2, C.prd, mycart, MPI_COMM_WORLD, e2);
  for (int d = 0; d < 3; ++d) e_all[d] = std::max(e1[d], e2[d]);
  sched.set_excursion(e_all);

  struct ChSpec {
    Channel ch;
    int p;
  };
  const ChSpec specs[3] = {{CH_SYN, kSynModes},
                           {CH_HEAD, (int) C.hbatch.size()},
                           {CH_TAIL, (int) C.batch.size()}};

  for (const ChSpec &sp : specs) {
    std::vector<long long> r1, r2;
    if (sp.ch == CH_TAIL) {
      RbdmkTreeComm<float> tc;
      tc.init(&sched, sp.p, 1LL << 30);
      run_step<float>(cfg, C, G, sched, tc, A1, sp.ch, sp.p, gridtag, 1, verbose, r1);
      run_step<float>(cfg, C, G, sched, tc, A2, sp.ch, sp.p, gridtag, 2, verbose, r2);
    } else if (sp.ch == CH_HEAD) {
      // The head channel's scalar follows RbdmkHeadScalar -- float in production.
      RbdmkTreeComm<RbdmkHeadScalar> tc;
      tc.init(&sched, sp.p, 1LL << 30);
      run_step<RbdmkHeadScalar>(cfg, C, G, sched, tc, A1, sp.ch, sp.p, gridtag, 1, verbose, r1);
      run_step<RbdmkHeadScalar>(cfg, C, G, sched, tc, A2, sp.ch, sp.p, gridtag, 2, verbose, r2);
    } else {
      // SYN: FP64, deliberately, so the double transport is still gated here.
      RbdmkTreeComm<double> tc;
      tc.init(&sched, sp.p, 1LL << 30);
      run_step<double>(cfg, C, G, sched, tc, A1, sp.ch, sp.p, gridtag, 1, verbose, r1);
      run_step<double>(cfg, C, G, sched, tc, A2, sp.ch, sp.p, gridtag, 2, verbose, r2);
    }
    // NON-VACUITY OF THE SECOND STEP. If the two steps delivered the same leaves
    // everywhere, a cumulative or a frozen mirror would satisfy the set equality
    // above and the second step would prove nothing. The comparison is of the
    // SETS, per rank, OR-reduced: two steps can easily deliver the same world
    // TOTAL while touching different leaves (they do, at several rank counts),
    // and a count-based proxy for this is a false negative waiting to happen --
    // it was one, on the first full run of this gate.
    const int changed = (r1 != r2) ? 1 : 0;
    int any = 0;
    long long n[2] = {(long long) r1.size(), (long long) r2.size()}, all[2] = {0, 0};
    MPI_Allreduce(&changed, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(n, all, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0 && !any)
      fail("%s/%s/%s: no rank's delivered leaf set changed between the two steps (%lld then %lld "
           "blocks world-wide) -- the moved atoms did not change the touched set anywhere, so the "
           "per-step mirror is not exercised",
           cfg.name, gridtag, ch_name(sp.ch), all[0], all[1]);
    if (verbose && me == 0)
      std::printf("      %s: step1 %lld blocks, step2 %lld blocks (world)\n", ch_name(sp.ch),
                  all[0], all[1]);
  }
}

}    // namespace

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  (void) argc;
  (void) argv;

  if (me == 0) {
    std::printf("=== test_treedown (np=%d) ===\n", nprocs);
#ifdef RBDMK_RED_DOWN_WRONG_ANC
    std::printf("    build: RBDMK_RED_DOWN_WRONG_ANC (child drops the deepest parent block; MUST "
                "fail)\n");
#endif
#ifdef RBDMK_RED_DOWN_STALE_MIRROR
    std::printf("    build: RBDMK_RED_DOWN_STALE_MIRROR (scatter uses last step's mirror; MUST "
                "fail)\n");
#endif
    std::fflush(stdout);
  }
  check_injectivity(4, 9000);

  const std::vector<int> gf = factorizations(nprocs);

  // ---- (T4a) identity layer ------------------------------------------------
  // No physics and no atoms, so geometries RbdmkTree cannot represent are fair
  // game: axis dims 1 and 2 put P > n on an axis, where most ranks own nothing
  // at a coarse level and the downward schedule must stay symmetric anyway.
  struct IdCase {
    const char *name;
    int nroot[3], nlev, p;
    bool permute;
    bool orphan_case;    // at np=7 this geometry MUST produce orphan parents
  };
  long long ident_traffic = 0;
  const IdCase ids[] = {
      {"3cube-d2", {3, 3, 3}, 2, 3, false, true},
      {"3cube-d3", {3, 3, 3}, 3, 2, false, true},
      {"5cube-d3", {5, 5, 5}, 3, 2, false, false},
      {"423-d3", {4, 2, 3}, 3, 3, true, false},
      {"L1", {2, 2, 2}, 1, 3, false, false},
      {"thin123-d3", {1, 2, 3}, 3, 2, false, false},
  };
  for (const IdCase &ic : ids) {
    for (size_t g = 0; g + 2 < gf.size(); g += 3) {
      const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
      const bool verbose = (&ic == &ids[0]) && g == 0;
      if (me == 0) {
        std::printf("  --- ident-%-11s pg=%dx%dx%d ---\n", ic.name, pg[0], pg[1], pg[2]);
        std::fflush(stdout);
      }
      const bool orph = ic.orphan_case && nprocs == 7;
      ident_traffic +=
          run_identity<double>(ic.name, ic.nroot, ic.nlev, pg, ic.p, ic.permute, orph, verbose);
      ident_traffic +=
          run_identity<float>(ic.name, ic.nroot, ic.nlev, pg, ic.p, ic.permute, false, false);
    }
  }
  // NON-VACUITY, over the whole matrix rather than per case. A geometry where
  // every parent's owner also owns all eight of its children is correct with
  // zero downward messages -- and the aligned cases really are like that -- so
  // the remote half is asserted to be exercised SOMEWHERE, which the misaligned
  // 5^3 and 1x2x3 geometries guarantee for every rank count in the ladder.
  if (me == 0 && nprocs > 1 && ident_traffic == 0)
    fail("no parent J block crossed the wire in ANY identity configuration -- the remote half of "
         "the downward exchange is completely untested at np=%d",
         nprocs);

  // ---- (T4b)/(T4c) the real pipeline --------------------------------------
  const Config cases[] = {
      //  name             boxL     rc  depth boxlo nrand perm  cluster
      {"nroot3-d2", 60.0, 20.0, 2, 0.0, 40, false, false},
      {"nroot5-d2", 100.0, 20.0, 2, 0.0, 40, false, false},
      {"L1", 80.0, 20.0, 1, 0.0, 40, false, false},
      {"shifted-perm", 80.0, 20.0, 2, 10.0, 40, true, false},
      {"cluster", 80.0, 20.0, 2, 0.0, 40, false, true},
  };
  for (const Config &cfg : cases) {
    Ctx C;
    if (!setup_ctx(cfg, C)) continue;
    for (size_t g = 0; g + 2 < gf.size(); g += 3) {
      const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
      const bool verbose = (&cfg == &cases[0]) && g == 0;
      if (me == 0) {
        std::printf("  --- pipe-%-12s pg=%dx%dx%d ---\n", cfg.name, pg[0], pg[1], pg[2]);
        std::fflush(stdout);
      }
      run_pipeline_case(cfg, C, pg, verbose);
    }
  }

  int tot = 0;
  MPI_Allreduce(&failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0)
    std::printf("\n%s (np=%d, %d failure%s)\n", tot ? "FAILED" : "PASSED", nprocs, tot,
                tot == 1 ? "" : "s");
  MPI_Finalize();
  return tot ? 1 : 0;
}
