// Gate T2 for Task 3 of the tree-based near-field MPI backend
// (specs/2026-08-07-tree-nearfield-mpi): the UPWARD PASS. After
// reduce_leaves has put each near leaf's COMPLETE payload on its owner,
// RbdmkTreeComm<T>::upward() reduces those payloads hierarchically so that the
// level-l coefficient field Q_l materializes COMPLETE on each level-l node's
// owner, for every near level l.
//
// ---------------------------------------------------------------------------
// WHAT THE MATH LETS US ASSERT [D1]
// ---------------------------------------------------------------------------
// Production coefficients are ABSOLUTE-POSITION sums
//
//     Q_l(B) = sum_{i in B} q_i exp(-i kappa_l . x_i),
//
// so restricting the sum to a sub-box and re-summing is EXACT and the
// child -> parent translation is the IDENTITY per level-channel. Two things
// follow, and this file is built on both:
//
//   (1) The literal serial reference is available. For every level l and every
//       node B at level l, Q_l(B) is just the sum of the per-leaf level-l
//       blocks over the leaves descending from B -- computable on rank 0 from
//       all the world's atoms with no communication and no tree at all. Rank 0
//       therefore knows the right answer for EVERY node of EVERY level, and
//       this gate compares every delivered node against it. Nothing here is a
//       self-consistency check.
//   (2) The FP64 channels must agree with that reference to roughly the
//       accumulated rounding of the same sums in a different order, i.e. 1e-13
//       relative to the level's own scale -- not to some "structural" slack.
//
// ---------------------------------------------------------------------------
// WHAT IS ACTUALLY ASSERTED, per (configuration, processor grid, channel)
// ---------------------------------------------------------------------------
//  (T2a) DELIVERY, EVERY LEVEL, EVERY NODE. The gathered Q(l) of all ranks must
//        be a PARTITION of level l -- exactly nnodes(l) nodes, no id twice,
//        every id reported by the rank that owns it -- and every node's p
//        complex values must equal the rank-0 literal descendant-leaf sum.
//        Tolerances, relative to the level's own scale: syn(fp64) 1e-13,
//        head(fp64) 1e-12, tail(fp32) 1e-5 (production's tail wire IS float).
//  (T2b) THE FINEST BLOCK IS A COPY, NOT AN ALIAS [F7]. Q(near_leaf_level) must
//        equal the owned leaf field's finest block BITWISE, and be exactly zero
//        on owned leaves that hold no charge. Checked locally on every rank, so
//        it is a statement about the copy itself and not about the reference.
//  (T2c) L = 1 IS A NO-OP. With one near level there is no upward exchange at
//        all: stats().up must be EMPTY and Q(0) must be (T2b)'s copy.
//  (T2d) FAN-IN BOUND. up[j].max_fanin <= 8 at every level: a parent has 8
//        children, so it cannot have more than 8 distinct remote child-owners.
//  (T2e) STATS CONSERVATION, PER LEVEL. sum_ranks msgs == sum_ranks msgs_recv
//        and the same for bytes, at every level. The counters are real MPI
//        counts taken next to the calls, so they balance exactly.
//  (T2f) PARENT ORPHANS EXIST. A parent's owner may own NONE of its 8 children
//        (it happens as soon as, on one axis, the parent's axis-owner is not the
//        axis-owner of either child -- e.g. nroot=3 at 7 ranks on one axis,
//        where level-0 cell 1 is owned by rank 3 while its two children are
//        owned by ranks 2 and 4). At np=7 on the nroot=3 configuration this gate
//        REQUIRES the global orphan count to be positive, so the case is covered
//        rather than hoped for.
//  (T2g) LOCAL AND REMOTE ARRIVALS AGREE. For each np the reference is computed
//        from the same atoms the distributed run used, so (T2a) holding across
//        the whole np ladder is exactly the statement that a node's value does
//        not depend on whether its children's contributions arrived locally or
//        over the wire. The per-case `probe` line prints one fixed node (level 0,
//        node (0,0,0), mode 0) at %.17g, but note it is NOT comparable across np:
//        gen_atoms places atoms relative to each rank's own subdomain, so the
//        atom set itself changes with the grid. The comparable probe is the
//        demo-equiv one, whose input (a closed form over the leaf INDEX) is the
//        same set of leaf payloads at every np -- so that node's value must agree
//        across the whole ladder up to summation order.
//  (T2h) DEMO EQUIVALENCE [F14]. See run_demo_equiv below: the production
//        pipeline and the PROVEN upward-pass demo's UpwardExchange are driven
//        with the same synthetic leaf payloads on a shared geometry, and both
//        the delivered VALUES and the per-level ROUTING COUNTS must agree. The
//        two geometries' owned boxes are asserted equal per axis per level FIRST,
//        because each side then indexes the other's field.
//  (T2i) THE ORACLE IS INJECTIVE. Every value comparison above is only as strong
//        as the closed form's injectivity over the keys actually used -- two keys
//        mapping to one value would make a permutation within that class
//        invisible. check_syn_injectivity asserts it over the exact key sets,
//        because an earlier version of the closed form really was degenerate.
//
// CONFIGURATIONS. aligned (nroot 4, depth 2 and 3), misaligned (nroot 5, so no
// axis divides), nonzero boxlo, a permuted cart -> MPI rank map, L=1, a deep
// nlev=4 tree, and a CLUSTERED case where every atom sits in one octant so most
// nodes -- and whole ranks -- carry nothing. Every ordered factorization of the
// world size is run, which covers the explicitly-required 3x2x1 (np 6) and
// 4x1x1 (np 4) non-cubic grids; the driver prints RUN/SKIP for those two by
// name so a np that cannot reach them says so.

#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include "rbdmk_tree_comm.h"
#include "rbdmk_treegeom.h"
#include "tree_test_util.h"

// The upward-pass demo, unmodified, for (T2h).
#include "upward/upward_comm.h"
#include "upward/upward_field.h"
#include "upward/upward_geom.h"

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
// Per-channel tolerance for the "level l equals the literal sum over its
// descendant leaves" check. syn/tail unchanged. The HEAD constant is per BUILD,
// because the head channel's dtype is now RbdmkHeadScalar:
//   ORACLE (-DRBDMK_HEAD_FP64_ORACLE) 1e-12 -- unchanged, FP64 both sides.
//   DEFAULT (FP32 head) 5e-7 -- DERIVED FROM MEASUREMENT like every other head
//     constant in this conversion, not inherited from the tail. The quantity is an
//     FP32 accumulation of ~nleaf-per-node blocks against a differently-ordered
//     FP32 sum. MEASURED, head channel ONLY (the tail's rows are separated out; both
//     channels carry tol 1e-5 in the printout, so they are told apart by their order
//     within a config -- head first, then tail): worst 2.071e-07 over 112 rows =
//     the whole np ladder 1..27 x every config x every grid x every level.
//     GATE 5e-7 = 2.4x that, the next round number above the house 2x rule.
//     An earlier revision of this file used the TAIL's own 1e-5 here on the grounds
//     that the head now shares its dtype. That was 48x over the measurement and is
//     not what the convention says: reusing the loosest constant already in the file
//     is not a derivation. The tail's 1e-5 is untouched -- it is a standing project
//     constant with its own history and its own rows.
//     (Head worst under the ORACLE build, same 112 rows: 4.291e-16 -- 3 orders inside 1e-12.)
double ch_tol(Channel c)
{
#ifdef RBDMK_HEAD_FP64_ORACLE
  const double head = 1e-12;
#else
  const double head = 5e-7;
#endif
  return c == CH_SYN ? 1e-13 : (c == CH_HEAD ? head : 1e-5);
}

// ---- the synthetic (structural) channel ------------------------------------
// Closed form in (global atom tag, level, mode), summed per leaf. It shares
// nothing with the physics, so an upward routing bug cannot hide behind an FP32
// floor or behind a kernel's own smoothness. The leaf ALWAYS comes from the
// coordinate -- never from rank geometry.
void syn_inject(const RbdmkTreeGeom &G, const double *xw, const double *prd, const long long *tag,
                int n, int nlev, int p, RbdmkLeafField<double> &F)
{
  for (int i = 0; i < n; ++i) {
    const long long id = leaf_of(G, &xw[3 * (size_t) i], prd);
    // block() may reallocate on a new activation, so the pointer is re-fetched
    // for every atom rather than cached across the loop.
    std::complex<double> *base = F.block(id, 0);
    for (int l = 0; l < nlev; ++l)
      for (int s = 0; s < p; ++s) base[(long long) l * p + s] += syn_value(tag[i], l, s);
  }
}

// ---- the literal per-level reference ---------------------------------------
// R[l][node_id*p + s] = sum over the leaves descending from that node of the
// leaf's level-l block. The ancestor of leaf cell c at level l is c >> (lv-l) on
// each axis, which is the same statement as "the descendants of B are the leaves
// whose index prefix is B" -- no tree, no comm, no ownership.
//
// TWO RED CONTROLS live here, both one line, because a comparison that cannot
// fail is not a comparison:
//   -DRBDMK_UP_RED_BLOCK_SHIFT  the reference reads block (l+1)%nlev instead of
//     block l -- exactly the "off by one block in the multichannel carry" bug the
//     level-ascending layout is designed to make impossible. Must FAIL, which is
//     what proves this gate pins the per-level BLOCK IDENTITY and not just the
//     totals.
//   -DRBDMK_UP_RED_ANCESTOR  the reference attributes each leaf to the wrong
//     ancestor (one level too fine). Must FAIL, which is what proves the gate
//     pins the TREE ROUTING.
// Neither can fire on an nlev==1 configuration (there is one block and the
// ancestor is the leaf itself), which is why the runner asserts the failure over
// the whole configuration matrix rather than per case.
//
// A THIRD control, -DRBDMK_UP_RED_CARRY_END, lives in PRODUCTION
// (rbdmk_tree_comm.cpp, the sibling pre-summation) rather than here, and is
// asserted by the same runner against the same signature. Both of the controls
// above sabotage this reference, so on their own they only prove the reference
// has teeth; the carry-end one sabotages upward() itself, which is what proves
// the comparison would catch the implementation getting the block identity wrong.
template <class T>
void build_reference(const RbdmkTreeGeom &G, const RbdmkLeafField<T> &ref, int p,
                     std::vector<std::vector<std::complex<double>>> &R)
{
  const int nlev = G.nlev(), lv = G.near_leaf_level();
  R.assign((size_t) nlev, std::vector<std::complex<double>>());
  for (int l = 0; l < nlev; ++l)
    R[(size_t) l].assign((size_t) G.nnodes(l) * (size_t) p, std::complex<double>(0.0, 0.0));
  for (long long id : ref.occupied()) {
    int c[3];
    G.node_coords(lv, id, c);
    for (int l = 0; l < nlev; ++l) {
#ifdef RBDMK_UP_RED_ANCESTOR
      const int sh = (lv - l > 0) ? lv - l - 1 : 0;
#else
      const int sh = lv - l;
#endif
      // The clamp only matters under RBDMK_UP_RED_ANCESTOR, where the too-fine
      // shift can leave the level's index range; without it the RED would write
      // out of bounds instead of producing a wrong -- but comparable -- answer.
      int ci[3];
      for (int d = 0; d < 3; ++d) ci[d] = std::min(c[d] >> sh, G.ncell(l, d) - 1);
      const long long nid = G.node_id(l, ci[0], ci[1], ci[2]);
#ifdef RBDMK_UP_RED_BLOCK_SHIFT
      const std::complex<T> *b = ref.find(id, (l + 1) % nlev);
#else
      const std::complex<T> *b = ref.find(id, l);
#endif
      for (int s = 0; s < p; ++s)
        R[(size_t) l][(size_t) nid * (size_t) p + (size_t) s] +=
            std::complex<double>((double) b[s].real(), (double) b[s].imag());
    }
  }
}

// ---- gathering -------------------------------------------------------------

template <class T> void for_box(const RbdmkTreeBox &b, T f)
{
  for (int i = b.a[0].lo; i < b.a[0].hi; ++i)
    for (int j = b.a[1].lo; j < b.a[1].hi; ++j)
      for (int k = b.a[2].lo; k < b.a[2].hi; ++k) f(i, j, k);
}

// Every rank's owned level-l field, as (node id, 2p scalars) pairs, on rank 0.
template <class T>
void gather_level(const RbdmkNodeFieldT<T> &Qf, const RbdmkTreeGeom &G, int l, int p, MPI_Comm comm,
                  std::vector<long long> &ids, std::vector<T> &vals, std::vector<int> &from)
{
  const int wsc = 2 * p;
  std::vector<long long> myids;
  std::vector<T> myvals;
  for_box(Qf.box, [&](int i, int j, int k) {
    myids.push_back(G.node_id(l, i, j, k));
    const T *v = Qf.at(i, j, k);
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

// All the world's atoms on rank 0, so it can build the reference.
struct AllAtoms {
  std::vector<double> xw, q;
  std::vector<long long> tag;
  int n = 0;
};

void gather_atoms(const Atoms &A, MPI_Comm comm, AllAtoms &X)
{
  const int n = A.n;
  std::vector<int> cnt((size_t) nprocs, 0), d1((size_t) nprocs, 0), c3((size_t) nprocs, 0),
      d3((size_t) nprocs, 0);
  MPI_Gather(&n, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, comm);
  int tot = 0;
  if (me == 0) {
    for (int r = 0; r < nprocs; ++r) {
      d1[(size_t) r] = tot;
      tot += cnt[(size_t) r];
      c3[(size_t) r] = 3 * cnt[(size_t) r];
    }
    for (int r = 1; r < nprocs; ++r) d3[(size_t) r] = d3[(size_t) r - 1] + c3[(size_t) r - 1];
  }
  X.xw.assign((size_t) std::max(tot, 1) * 3, 0.0);
  X.q.assign((size_t) std::max(tot, 1), 0.0);
  X.tag.assign((size_t) std::max(tot, 1), 0);
  MPI_Gatherv(A.xw.data(), 3 * n, MPI_DOUBLE, X.xw.data(), c3.data(), d3.data(), MPI_DOUBLE, 0,
              comm);
  MPI_Gatherv(A.q.data(), n, MPI_DOUBLE, X.q.data(), cnt.data(), d1.data(), MPI_DOUBLE, 0, comm);
  MPI_Gatherv(A.tag.data(), n, MPI_LONG_LONG, X.tag.data(), cnt.data(), d1.data(), MPI_LONG_LONG, 0,
              comm);
  X.n = (me == 0) ? tot : 0;
  if (me == 0) {
    X.xw.resize((size_t) tot * 3);
    X.q.resize((size_t) tot);
    X.tag.resize((size_t) tot);
  }
}

// ---- per-configuration physics context -------------------------------------

struct Ctx {
  RbdmkTree Tr;
  RbdmkKernels K;
  RbdmkNear N;
  std::vector<NearMode> batch, hbatch;
  double prd[3];
  bool physics = false;
};

bool setup_ctx(const Config &cfg, bool want_physics, Ctx &C)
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
  C.physics = want_physics;
  if (!want_physics) return true;    // the structural channel needs no kernels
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

// ---- one (config, grid, channel) case --------------------------------------

const int kSynModes = 3;    // p is a free parameter for the structural channel;
                            // small keeps the rank-0 dense reference cheap

template <class T>
void run_channel(const Config &cfg, Ctx &C, const RbdmkTreeGeom &G, RbdmkTreeSchedule &sched,
                 const Atoms &A, const AllAtoms &X, Channel ch, int p, const char *gridtag,
                 bool require_orphans, bool verbose)
{
  const int nlev = G.nlev(), lv = G.near_leaf_level();
  MPI_Comm comm = MPI_COMM_WORLD;

  RbdmkTreeComm<T> tc;
  tc.init(&sched, p, 1LL << 30);

  RbdmkLeafField<T> partials;
  partials.init(nlev, p);
  partials.begin_step();
  // WHICH INJECTOR: selected by the CHANNEL; the `if constexpr` guards are there
  // only for COMPILABILITY, since each injector takes one concrete field type.
  // This was `if constexpr (std::is_same<T, double>::value)` until the head
  // channel went FP32 -- at which point T stopped naming the channel, because the
  // head and the tail are both `float` in a production build. The SYN channel
  // deliberately stays FP64 so the double transport template is still exercised
  // in the default build.
  bool injected = false;
  if constexpr (std::is_same<T, double>::value) {
    if (ch == CH_SYN) {
      syn_inject(G, A.xw.data(), C.prd, A.tag.data(), A.n, nlev, p, partials);
      injected = true;
    }
  }
  if constexpr (std::is_same<T, RbdmkHeadScalar>::value) {
    if (ch == CH_HEAD) {
      C.N.inject_head(G, A.xw.data(), C.prd, A.q.data(), A.n, C.hbatch, partials);
      injected = true;
    }
  }
  if constexpr (std::is_same<T, float>::value) {
    if (ch == CH_TAIL) {
      C.N.inject_tail(G, A.xw.data(), C.prd, A.q.data(), A.n, C.batch, partials);
      injected = true;
    }
  }
  if (!injected)
    fail("%s/%s/%s: no injector for this channel at this scalar type", cfg.name, gridtag,
         ch_name(ch));

  tc.reduce_leaves(partials);
  tc.upward();

  // ---- (T2b) the finest block is a COPY of the owned leaf payload -----------
  // Bitwise, and zero where the owned leaf holds nothing. This is a local claim
  // about the copy, independent of the reference below.
  {
    bool bad = false;
    for_box(tc.Q(lv).box, [&](int i, int j, int k) {
      if (bad) return;
      const long long id = G.node_id(lv, i, j, k);
      const std::complex<T> *b = tc.owned_leaves().find(id, lv);
      const T *q = tc.Q(lv).at(i, j, k);
      for (int s = 0; s < p; ++s) {
        const T re = b ? b[s].real() : T(0), im = b ? b[s].imag() : T(0);
        if (q[2 * s] != re || q[2 * s + 1] != im) {
          fail("%s/%s/%s: Q(%d) at node (%d,%d,%d) mode %d is (%g,%g) but the leaf block says "
               "(%g,%g) -- the finest block is not a faithful copy",
               cfg.name, gridtag, ch_name(ch), lv, i, j, k, s, (double) q[2 * s],
               (double) q[2 * s + 1], (double) re, (double) im);
          bad = true;
          return;
        }
      }
    });
  }

  // ---- (T2c) L = 1 is a no-op ---------------------------------------------
  if (nlev == 1 && !tc.stats().up.empty())
    fail("%s/%s/%s: nlev==1 but stats().up has %zu levels -- an upward exchange ran with no parent "
         "level to exchange with",
         cfg.name, gridtag, ch_name(ch), tc.stats().up.size());
  if ((int) tc.stats().up.size() != nlev - 1)
    fail("%s/%s/%s: stats().up has %zu levels, expected %d", cfg.name, gridtag, ch_name(ch),
         tc.stats().up.size(), nlev - 1);

  // ---- (T2d) fan-in bound and (T2e) per-level conservation -----------------
  for (int j = 0; j < (int) tc.stats().up.size(); ++j) {
    const RbdmkTreePhase &ph = tc.stats().up[(size_t) j];
    if (ph.max_fanin > 8)
      fail("%s/%s/%s: up[%d].max_fanin = %d > 8 -- a parent has only 8 children", cfg.name, gridtag,
           ch_name(ch), j, ph.max_fanin);
    long long lo[4] = {ph.msgs, ph.msgs_recv, ph.bytes, ph.bytes_recv}, hi[4] = {0, 0, 0, 0};
    MPI_Allreduce(lo, hi, 4, MPI_LONG_LONG, MPI_SUM, comm);
    if (me == 0 && (hi[0] != hi[1] || hi[2] != hi[3]))
      fail("%s/%s/%s: up[%d] stats not conserved: msgs %lld vs %lld, bytes %lld vs %lld", cfg.name,
           gridtag, ch_name(ch), j, hi[0], hi[1], hi[2], hi[3]);
  }

  // ---- (T2f) parent orphans ------------------------------------------------
  {
    long long mine = tc.stats().parent_orphans, all = 0;
    MPI_Allreduce(&mine, &all, 1, MPI_LONG_LONG, MPI_SUM, comm);
    if (require_orphans && me == 0 && all == 0)
      fail("%s/%s/%s: no parent orphans at all, but this geometry has parents whose owner owns none "
           "of their 8 children",
           cfg.name, gridtag, ch_name(ch));
    if ((verbose || require_orphans) && me == 0)
      std::printf("      parent_orphans (world) %lld%s\n", all,
                  require_orphans ? "  [REQUIRED > 0 on this geometry]" : "");
  }

  // ---- (T2g) the probe: one fixed node, printed to the last bit ------------
  {
    double pr[2] = {0.0, 0.0};
    const RbdmkTreeBox &b0 = tc.Q(0).box;
    if (b0.contains(0, 0, 0)) {
      const T *v = tc.Q(0).at(0, 0, 0);
      pr[0] = (double) v[0];
      pr[1] = (double) v[1];
    }
    double all[2] = {0.0, 0.0};
    MPI_Allreduce(pr, all, 2, MPI_DOUBLE, MPI_SUM, comm);
    if (verbose && me == 0)
      std::printf("      probe Q(0)[node 0,0,0][mode 0] = %.17g %+.17gi\n", all[0], all[1]);
  }

  // ---- (T2a) every level, every node, against the literal reference --------
  std::vector<std::vector<long long>> gids((size_t) nlev);
  std::vector<std::vector<T>> gvals((size_t) nlev);
  std::vector<std::vector<int>> gfrom((size_t) nlev);
  for (int l = 0; l < nlev; ++l) gather_level(tc.Q(l), G, l, p, comm, gids[(size_t) l], gvals[(size_t) l], gfrom[(size_t) l]);

  if (me != 0) return;    // no collectives below

  RbdmkLeafField<T> ref;
  ref.init(nlev, p);
  ref.begin_step();
  // Same channel-selected dispatch as the producer side above.
  bool ref_injected = false;
  if constexpr (std::is_same<T, double>::value) {
    if (ch == CH_SYN) {
      syn_inject(G, X.xw.data(), C.prd, X.tag.data(), X.n, nlev, p, ref);
      ref_injected = true;
    }
  }
  if constexpr (std::is_same<T, RbdmkHeadScalar>::value) {
    if (ch == CH_HEAD) {
      C.N.inject_head(G, X.xw.data(), C.prd, X.q.data(), X.n, C.hbatch, ref);
      ref_injected = true;
    }
  }
  if constexpr (std::is_same<T, float>::value) {
    if (ch == CH_TAIL) {
      C.N.inject_tail(G, X.xw.data(), C.prd, X.q.data(), X.n, C.batch, ref);
      ref_injected = true;
    }
  }
  if (!ref_injected)
    fail("%s/%s/%s: no reference injector for this channel", cfg.name, gridtag, ch_name(ch));
  std::vector<std::vector<std::complex<double>>> R;
  build_reference(G, ref, p, R);

  for (int l = 0; l < nlev; ++l) {
    const std::vector<long long> &ids = gids[(size_t) l];
    const std::vector<T> &vals = gvals[(size_t) l];
    const std::vector<int> &from = gfrom[(size_t) l];
    const std::vector<std::complex<double>> &Rl = R[(size_t) l];

    // PARTITION: the owned boxes tile the level, so the gathered ids must be
    // every node exactly once. A node delivered twice would be double counted
    // downstream; a node delivered nowhere would silently vanish.
    if ((long long) ids.size() != G.nnodes(l)) {
      fail("%s/%s/%s: level %d delivered %zu nodes, but the level has %lld", cfg.name, gridtag,
           ch_name(ch), l, ids.size(), G.nnodes(l));
      continue;
    }
    {
      std::vector<long long> s(ids);
      std::sort(s.begin(), s.end());
      for (size_t k = 1; k < s.size(); ++k)
        if (s[k] == s[k - 1]) {
          fail("%s/%s/%s: level %d node %lld delivered to more than one owner", cfg.name, gridtag,
               ch_name(ch), l, s[k]);
          break;
        }
    }

    double scale = 0.0;
    for (const std::complex<double> &z : Rl)
      scale = std::max(scale, std::max(std::fabs(z.real()), std::fabs(z.imag())));
    if (scale <= 0.0) scale = 1.0;

    double worst = 0.0;
    long long worst_node = -1;
    for (size_t k = 0; k < ids.size(); ++k) {
      int c[3];
      G.node_coords(l, ids[k], c);
      const int own = G.node_owner_cart(l, c[0], c[1], c[2]);
      if (sched.rank_of_cart(own) != from[k]) {
        fail("%s/%s/%s: level %d node %lld reported by rank %d but owned by rank %d", cfg.name,
             gridtag, ch_name(ch), l, ids[k], from[k], sched.rank_of_cart(own));
        break;
      }
      const T *g = &vals[k * (size_t) (2 * p)];
      for (int s = 0; s < p; ++s) {
        const std::complex<double> &z = Rl[(size_t) ids[k] * (size_t) p + (size_t) s];
        const double d0 = std::fabs((double) g[2 * s] - z.real());
        const double d1 = std::fabs((double) g[2 * s + 1] - z.imag());
        if (std::max(d0, d1) > worst) {
          worst = std::max(d0, d1);
          worst_node = ids[k];
        }
      }
    }
    const double rel = worst / scale;
    if (!(rel <= ch_tol(ch)))
      fail("%s/%s/%s: level %d deviates %.3e from the literal descendant-leaf sum (scale %.3e, tol "
           "%.1e), worst at node %lld",
           cfg.name, gridtag, ch_name(ch), l, rel, scale, ch_tol(ch), worst_node);
    if (verbose)
      std::printf("      level %d: %lld nodes, max rel deviation %.3e (tol %.1e)\n", l,
                  G.nnodes(l), rel, ch_tol(ch));
  }
}

// ---- (T2h) demo equivalence -------------------------------------------------
//
// The upward-pass demo (test/rbdmk/upward, proven at np 3/4/7/9/27 and to 768
// ranks, docs/superpowers/plans/upwardpass_demo.md) carries a fixed M-wide
// payload and applies a per-octant PHASE as its child -> parent operator. Set
// its wavevectors to ZERO and that phase table is exactly 1, which turns its
// operator into the plain summation D1 prescribes here -- so the demo's
// UpwardExchange becomes an independent implementation of THIS pass, and it can
// be driven with the same payloads and compared directly. Nothing in the demo is
// modified: Modes is a plain struct, so `k = 0` is just a different input.
//
// Both sides get the same closed-form leaf values under a SINGLE-PRODUCER layout
// (each rank injects exactly the leaves it owns, so reduce_leaves is pure
// self-delivery and the upward pass is the only thing under test). Then, for
// each target level, the demo chains UpwardExchange from the leaf level up and
// the result is compared against Q(target) node by node. The per-level ROUTING
// counts (messages both ways, nodes both ways, fan-in) are compared too, so this
// ties the production schedule to the demo's proven schedule structurally as
// well as numerically.
//
// GEOMETRY: nroot 5 on every axis with nlev 3 (levels 5/10/20). 5 is coprime to
// every rank count in the ladder, so the level-to-level ownership really is
// misaligned and the exchange is not vacuous -- the gate asserts a positive
// world message count, so a geometry that happened to need no communication
// could not pass silently.
std::complex<double> eq_value(long long id, int l, int s) { return syn_value(id * 7 + 13, l, s); }

void run_demo_equiv(const int pg[3])
{
  const int nroot[3] = {5, 5, 5};
  const int nlev = 3, p = 3, lv = nlev - 1;
  char gridtag[64];
  std::snprintf(gridtag, sizeof(gridtag), "%dx%dx%d", pg[0], pg[1], pg[2]);

  RbdmkTreeGeom G;
  G.init(nroot, nlev, pg);
  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;    // the demo assumes cart == rank
  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, me);
  const double e_zero[3] = {0.0, 0.0, 0.0};
  sched.set_excursion(e_zero);

  RbdmkLeafField<double> partials;
  partials.init(nlev, p);
  partials.begin_step();
  const RbdmkTreeBox ob = G.owned_box(lv, me);
  for_box(ob, [&](int i, int j, int k) {
    const long long id = G.node_id(lv, i, j, k);
    std::complex<double> *b = partials.block(id, 0);
    for (int l = 0; l < nlev; ++l)
      for (int s = 0; s < p; ++s) b[(long long) l * p + s] = eq_value(id, l, s);
  });

  RbdmkTreeComm<double> tc;
  tc.init(&sched, p, 1LL << 30);
  tc.reduce_leaves(partials);
  tc.upward();

  // The np-INDEPENDENT probe. The payload above is a closed form over the leaf
  // INDEX, so the world's set of leaf values is identical at every rank count;
  // level-0 node (0,0,0) sums the 4^3 leaves under it, all local at np=1 and
  // mostly remote at np=27. Its value must therefore agree across the whole np
  // ladder up to summation order, and the printed digits let that be checked
  // directly rather than inferred.
  {
    double pr[2] = {0.0, 0.0};
    if (tc.Q(0).box.contains(0, 0, 0)) {
      const double *v = tc.Q(0).at(0, 0, 0);
      pr[0] = v[0];
      pr[1] = v[1];
    }
    double all[2] = {0.0, 0.0};
    MPI_Allreduce(pr, all, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0)
      std::printf("      demo-equiv probe Q(0)[0,0,0][0] = %.17g %+.17gi\n", all[0], all[1]);
  }

  const double Lbox[3] = {1.0, 1.0, 1.0};
  upward::Geometry g(Lbox, nroot, nlev - 1, pg);

  // BOX EQUALITY FIRST, BEFORE EITHER SIDE INDEXES THE OTHER'S FIELD. Everything
  // below walks a box obtained from the DEMO geometry and dereferences the
  // PRODUCTION field at those indices (and vice versa for the leaf fill). If the
  // two ever disagreed -- the most likely way for these two geometries to
  // diverge -- that would be out-of-bounds access, i.e. undefined behaviour
  // instead of a reported failure. So the agreement is asserted explicitly, per
  // axis, per level, and a mismatch returns before any indexing happens. It also
  // turns an assumption the gate was only making implicitly into a real check.
  {
    bool ok = true;
    for (int l = 0; l <= lv; ++l) {
      const RbdmkTreeBox bp = G.owned_box(l, me);
      const RbdmkTreeBox bd = g.owned_box(l, me);
      const RbdmkTreeBox bq = tc.Q(l).box;
      for (int d = 0; d < 3; ++d) {
        if (bp.a[d].lo != bd.a[d].lo || bp.a[d].hi != bd.a[d].hi) {
          fail("demo-equiv/%s: level %d axis %d: production owned_box [%d,%d) != demo owned_box "
               "[%d,%d) -- the two geometries disagree, so neither may index the other's field",
               gridtag, l, d, bp.a[d].lo, bp.a[d].hi, bd.a[d].lo, bd.a[d].hi);
          ok = false;
        }
        if (bq.a[d].lo != bp.a[d].lo || bq.a[d].hi != bp.a[d].hi) {
          fail("demo-equiv/%s: level %d axis %d: Q(%d).box [%d,%d) != owned_box [%d,%d)", gridtag, l,
               d, l, bq.a[d].lo, bq.a[d].hi, bp.a[d].lo, bp.a[d].hi);
          ok = false;
        }
      }
    }
    if (!ok) return;
  }

  upward::Modes md;
  md.M = p;
  md.k.assign(3 * (size_t) p, 0.0);    // ZERO wavevectors -> translate table == 1
  upward::PhaseTables ph(g, md);
  // Guard the premise rather than trusting it: if the translate table were not
  // exactly 1 the demo would be computing a different operator and the whole
  // comparison would be meaningless.
  for (int plev = 0; plev < lv; ++plev) {
    const upward::cplx *Tt = ph.translate(plev);
    for (int t = 0; t < 8 * p; ++t)
      if (Tt[t].real() != 1.0 || Tt[t].imag() != 0.0)
        fail("demo-equiv/%s: demo translate[%d][%d] = (%g,%g), not the identity -- the zero-mode "
             "premise is broken",
             gridtag, plev, t, Tt[t].real(), Tt[t].imag());
  }

  long long msgs_world = 0;
  for (int target = lv; target >= 0; --target) {
    upward::NodeField cur;
    cur.init(g.owned_box(lv, me), p);
    for_box(g.owned_box(lv, me), [&](int i, int j, int k) {
      const long long id = G.node_id(lv, i, j, k);
      upward::cplx *v = cur.at(i, j, k);
      for (int s = 0; s < p; ++s) v[s] = eq_value(id, target, s);
    });

    for (int plev = lv - 1; plev >= target; --plev) {
      upward::UpwardExchange ux;
      ux.build(g, plev, me, p);
      upward::NodeField par;
      par.init(g.owned_box(plev, me), p);
      upward::CommStats st;
      ux.run(g, ph, cur, par, MPI_COMM_WORLD, 0x6100 + plev, st);

      if (target == 0) {    // the routing comparison is per level, not per target
        const RbdmkTreePhase &mine = tc.stats().up[(size_t) plev];
        const long long wsc = 2LL * (long long) (plev + 1) * p * (long long) sizeof(double);
        const long long recv_nodes = wsc > 0 ? mine.bytes_recv / wsc : 0;
        if (mine.msgs != st.msgs_sent || mine.msgs_recv != st.msgs_recv ||
            mine.nodes != st.nodes_sent || recv_nodes != st.nodes_recv ||
            mine.max_fanin != st.max_fanin)
          fail("demo-equiv/%s: level %d routing differs from the demo: mine (msgs %lld/%lld, nodes "
               "%lld/%lld, fanin %d) vs demo (msgs %lld/%lld, nodes %lld/%lld, fanin %d)",
               gridtag, plev, mine.msgs, mine.msgs_recv, mine.nodes, recv_nodes, mine.max_fanin,
               st.msgs_sent, st.msgs_recv, st.nodes_sent, st.nodes_recv, st.max_fanin);
        msgs_world += st.msgs_sent;
      }
      cur = par;
    }

    // Values, node by node, over my owned box at the target level.
    double worst = 0.0, scale = 0.0;
    int wn[4] = {-1, -1, -1, -1};
    for_box(g.owned_box(target, me), [&](int i, int j, int k) {
      const upward::cplx *a = cur.at(i, j, k);
      const double *b = tc.Q(target).at(i, j, k);
      for (int s = 0; s < p; ++s) {
        scale = std::max(scale, std::max(std::fabs(a[s].real()), std::fabs(a[s].imag())));
        const double d0 = std::fabs(a[s].real() - b[2 * s]);
        const double d1 = std::fabs(a[s].imag() - b[2 * s + 1]);
        if (std::max(d0, d1) > worst) {
          worst = std::max(d0, d1);
          wn[0] = i;
          wn[1] = j;
          wn[2] = k;
          wn[3] = s;
        }
      }
    });
    // The leaf level is a pure copy on both sides, so it must agree EXACTLY --
    // the closed form is evaluated from the same key by both. A nonzero
    // difference there is a layout bug, not rounding, and would otherwise hide
    // under the 1e-11 tolerance the summed levels need.
    if (target == lv && worst != 0.0)
      fail("demo-equiv/%s: leaf level differs from the demo by %.3e at node (%d,%d,%d) mode %d -- "
           "the finest block is a copy on both sides and must match bitwise",
           gridtag, worst, wn[0], wn[1], wn[2], wn[3]);
    double gscale = 0.0, gworst = 0.0;
    MPI_Allreduce(&scale, &gscale, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&worst, &gworst, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (gscale <= 0.0) gscale = 1.0;
    if (me == 0 && !(gworst / gscale <= 1e-11))
      fail("demo-equiv/%s: level %d differs from the demo's upward pass by %.3e (scale %.3e, tol "
           "1e-11)",
           gridtag, target, gworst / gscale, gscale);
    if (me == 0)
      std::printf("      demo-equiv level %d: max |mine - demo| / scale = %.3e\n", target,
                  gworst / gscale);
  }

  long long all = 0;
  MPI_Allreduce(&msgs_world, &all, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0) {
    if (nprocs > 1 && all == 0)
      fail("demo-equiv/%s: the demo exchange sent no messages at all -- the equivalence gate is "
           "vacuous on this geometry",
           gridtag);
    std::printf("      demo-equiv: %lld demo upward messages world-wide\n", all);
  }
}

// ---- (T2i) the closed form must be INJECTIVE over the keys this gate uses ----
//
// This gate leans on bitwise equality of two independently-filled copies of
// syn_value (the leaf-level demo comparison), and on value comparisons that are
// supposed to detect a leaf landing in the wrong node. Both are only as strong as
// the closed form's injectivity: if two distinct keys mapped to the SAME value, a
// PERMUTATION of leaves within that collision class would be invisible.
//
// That is not hypothetical -- an earlier version of syn_value reduced the key
// modulo 1013 only, so keys 1013 apart were bit-identical and each value recurred
// about 8 times over the 8000 leaf keys used below. So the property is checked
// here, directly, over the EXACT key sets the gate forms:
//
//   (a) keys 1013 apart must differ -- the specific degeneracy that existed;
//   (b) the demo-equivalence leaf keys 7*id+13, id in [0, nnodes(leaf level));
//   (c) the atom-tag keys rank*100003 + i that gen_atoms hands out.
//
// Injectivity of the first mode alone is asserted, which is stronger than the
// per-leaf BLOCK injectivity the gate actually needs.
void check_syn_injectivity()
{
  if (me != 0) return;

  const long long probes[] = {0, 13, 1000, 56006, 123456, 2600078};
  for (long long key : probes)
    for (int l = 0; l < 3; ++l)
      if (syn_value(key, l, 0) == syn_value(key + 1013, l, 0))
        fail("syn_value: keys %lld and %lld are identical at level %d -- the closed form is "
             "degenerate modulo 1013 and a permutation within that class would be invisible",
             key, key + 1013, l);

  struct KV {
    double re, im;
    long long id;
    bool operator<(const KV &o) const
    {
      return re != o.re ? re < o.re : (im != o.im ? im < o.im : id < o.id);
    }
  };
  auto sweep = [](const char *what, const std::vector<long long> &keys,
                  const std::vector<long long> &tags) {
    std::vector<KV> v;
    v.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      const std::complex<double> z = syn_value(keys[i], 0, 0);
      v.push_back(KV{z.real(), z.imag(), tags[i]});
    }
    std::sort(v.begin(), v.end());
    long long ncoll = 0;
    long long a = -1, b = -1;
    for (size_t i = 1; i < v.size(); ++i)
      if (v[i].re == v[i - 1].re && v[i].im == v[i - 1].im) {
        ++ncoll;
        if (a < 0) {
          a = v[i - 1].id;
          b = v[i].id;
        }
      }
    if (ncoll)
      fail("syn_value: %s -- %lld colliding key pairs over %zu keys (e.g. %lld and %lld map to the "
           "same value); a permutation within a collision class is invisible to this gate",
           what, ncoll, keys.size(), a, b);
    else
      std::printf("  syn_value injective over %zu %s keys\n", keys.size(), what);
  };

  {    // (b) demo-equivalence leaf-index keys: nroot 5, nlev 3 -> 20^3 leaves
    std::vector<long long> keys, ids;
    for (long long id = 0; id < 8000; ++id) {
      keys.push_back(id * 7 + 13);
      ids.push_back(id);
    }
    sweep("demo-equiv leaf-index (7*id+13)", keys, ids);
  }
  {    // (c) atom-tag keys, over the whole np ladder's worth of ranks
    std::vector<long long> keys, tags;
    for (int r = 0; r < 32; ++r)
      for (int i = 0; i < 600; ++i) {
        keys.push_back((long long) r * 100003LL + i);
        tags.push_back((long long) r * 100003LL + i);
      }
    sweep("atom-tag (rank*100003+i)", keys, tags);
  }
}

// ---- driver ----------------------------------------------------------------

struct UpCase {
  Config cfg;
  bool physics;       // run the head/tail channels too, not just the structural one
  bool orphan_case;   // nroot=3: at np=7 this geometry MUST produce parent orphans
};

void run_case(const UpCase &uc, Ctx &C, const int pg[3], bool verbose)
{
  const Config &cfg = uc.cfg;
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

  Atoms A;
  gen_atoms(G, cfg, mycart, me, A);

  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);
  double e_all[3];
  compute_excursion(G, A, C.prd, mycart, MPI_COMM_WORLD, e_all);
  sched.set_excursion(e_all);

  AllAtoms X;
  gather_atoms(A, MPI_COMM_WORLD, X);

  const bool require_orphans = uc.orphan_case && nprocs == 7;

  run_channel<double>(cfg, C, G, sched, A, X, CH_SYN, kSynModes, gridtag, require_orphans, verbose);
  if (uc.physics) {
    run_channel<RbdmkHeadScalar>(cfg, C, G, sched, A, X, CH_HEAD, (int) C.hbatch.size(), gridtag,
                        require_orphans, verbose);
    run_channel<float>(cfg, C, G, sched, A, X, CH_TAIL, (int) C.batch.size(), gridtag,
                       require_orphans, verbose);
  }
}

}    // namespace

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  (void) argv;
  (void) argc;

  if (me == 0) {
    std::printf("=== test_treeup (np=%d) ===\n", nprocs);
    std::fflush(stdout);
  }
  check_syn_injectivity();    // (T2i): the value comparisons below need it

  const UpCase cases[] = {
      //  name           boxL     rc  depth boxlo nrand perm cluster | physics orphan
      {{"aligned-d2", 80.0, 20.0, 2, 0.0, 40, false, false}, true, false},
      {{"aligned-d3", 80.0, 20.0, 3, 0.0, 40, false, false}, true, false},
      {{"misaligned10", 100.0, 20.0, 2, 0.0, 40, false, false}, true, false},
      {{"misaligned5-L1", 100.0, 20.0, 1, 0.0, 40, false, false}, true, false},
      {{"L1", 80.0, 20.0, 1, 0.0, 40, false, false}, true, false},
      {{"shifted", 80.0, 20.0, 2, 10.0, 40, false, false}, true, false},
      {{"nroot3-perm", 60.0, 20.0, 2, 0.0, 40, true, false}, true, true},
      {{"deep4", 60.0, 20.0, 4, 0.0, 20, false, false}, false, false},
      {{"cluster", 80.0, 20.0, 2, 0.0, 40, false, true}, true, false},
  };

  const std::vector<int> gf = factorizations(nprocs);
  bool saw_3x2x1 = false, saw_4x1x1 = false;
  for (const UpCase &uc : cases) {
    Ctx C;
    if (!setup_ctx(uc.cfg, uc.physics, C)) continue;
    for (size_t g = 0; g + 2 < gf.size(); g += 3) {
      const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
      if (pg[0] == 3 && pg[1] == 2 && pg[2] == 1) saw_3x2x1 = true;
      if (pg[0] == 4 && pg[1] == 1 && pg[2] == 1) saw_4x1x1 = true;
      const bool verbose = (&uc == &cases[0]);
      if (me == 0) {
        std::printf("  --- %-14s pg=%dx%dx%d ---\n", uc.cfg.name, pg[0], pg[1], pg[2]);
        std::fflush(stdout);
      }
      run_case(uc, C, pg, verbose);
    }
  }

  // The two non-cubic grids the gate names explicitly.
  if (me == 0) {
    std::printf("  grid 3x2x1: %s\n", saw_3x2x1 ? "RUN" : "SKIP (np != 6)");
    std::printf("  grid 4x1x1: %s\n", saw_4x1x1 ? "RUN" : "SKIP (np != 4)");
    std::fflush(stdout);
  }

  // (T2h) demo equivalence, on every grid this world size can form.
  for (size_t g = 0; g + 2 < gf.size(); g += 3) {
    const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
    if (me == 0) {
      std::printf("  --- demo-equiv     pg=%dx%dx%d ---\n", pg[0], pg[1], pg[2]);
      std::fflush(stdout);
    }
    run_demo_equiv(pg);
  }

  int tot = 0;
  MPI_Allreduce(&failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0)
    std::printf("\n%s (np=%d, %d failure%s)\n", tot ? "FAILED" : "PASSED", nprocs, tot,
                tot == 1 ? "" : "s");
  MPI_Finalize();
  return tot ? 1 : 0;
}
