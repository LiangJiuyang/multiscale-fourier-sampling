// Gate T1 (MPI half) for Task 2 of the tree-based near-field MPI backend
// (specs/2026-08-07-tree-nearfield-mpi): the DISTRIBUTED LEAF REDUCTION.
// Producer ranks hold per-leaf PARTIAL coefficient blocks (Task 1's injectors);
// RbdmkTreeComm<T>::reduce_leaves moves each leaf's partials to that leaf's
// owner, so a complete leaf payload exists exactly once in the world.
//
// ---------------------------------------------------------------------------
// STEP 0 -- THE COORDINATE FRAME, WRITTEN DOWN [F3/D4]
// ---------------------------------------------------------------------------
// Production builds its wrapped coordinates at rbdmk.cpp:586:
//
//     xw_[i][d] = x[i][d];  while (xw_[i][d] < 0) xw_[i][d] += prd[d];
//                           while (xw_[i][d] >= prd[d]) xw_[i][d] -= prd[d];
//
// i.e. it wraps the RAW LAMMPS coordinate modulo the box length WITHOUT
// subtracting boxlo. So xw_ as it stands today is NOT boxlo-anchored -- it is
// correct only for a box whose origin is 0. Fixing that construction site is
// Task 6's business, not this task's (the fix there is xw = wrap(x - boxlo) for
// every backend, a bitwise no-op when boxlo == 0).
//
// What binds THIS file is the contract the injectors and the schedule share:
// every leaf index is derived from the NORMALIZED coordinate
//
//     u = wrap(x - boxlo)/prd   in [0,1)
//
// and from nothing else. RbdmkNear::inject_tail/inject_head take `xw`/`prd` and
// divide; they never see a boxlo. This harness therefore does the anchoring
// itself: atoms are generated as physical coordinates in (and deliberately
// outside) [boxlo, boxlo+prd), and the harness hands
// xw = wrap(x - boxlo) in [0,prd) to the injectors. One configuration
// ("shifted") sets boxlo = 10, with atoms both below boxlo and above boxhi, so
// the subtraction is exercised with its real rounding: (10 + u*80) - 10 is not
// bit-identical to u*80, and an atom an ulp either side of a cell face is
// exactly the case that would otherwise route to a rank that does not
// advertise the cell.
//
// ---------------------------------------------------------------------------
// WHAT IS ACTUALLY ASSERTED
// ---------------------------------------------------------------------------
// For every (configuration, processor grid, channel) and each of two steps:
//
//  (T1a) DELIVERY.  Every rank's gathered owned-leaf blocks, collected on
//        rank 0, must equal a rank-0 SERIAL injection of ALL the world's atoms
//        into one leaf field: same id set, same values, no id delivered twice
//        (a leaf counted twice would be double-counted by everything
//        downstream), and every gathered id owned by the rank that reported it.
//        The `double` instantiation is a STRUCTURAL oracle (1e-10 relative to
//        the field's own scale); the `float` instantiation carries production's
//        FP32 tail on the wire, so 1e-5.
//  (T1b) SEAM SLOTS.  The delivered set's occupancy of the two seam classes
//        (canonical cell index 0, and index n-1) must EQUAL the SERIAL
//        reference's -- the wrap-set canonicalization is what makes a stray
//        that crosses the periodic seam land in cell n-1 rather than a phantom
//        -1, and "the oracle put k leaves there, so must the wire" is the
//        statement that is true in every cell. Non-vacuity is asserted
//        separately, at step 0, where the harness's face atoms put an atom at
//        u = nextafter(1,0) on all three axes (cell n-1) and at u = 0 (cell 0)
//        BY CONSTRUCTION, on every configuration, grid and rank count.
//        See the long comment at the check itself for why the old
//        unconditional "both classes non-empty" form was a lottery at step 1.
//  (T1c) SPLIT LEAVES.  Planted atoms give every cell of every rank's touch box
//        one producer per overlapping slab, so the MEASURED maximum number of
//        producer ranks per leaf must EQUAL the geometric maximum
//        max_cell |producer_box(cell)|. That is the 2-/4-/8-way (and, where
//        P > n, many-way) split coverage asserted rather than hoped for.
//  (T1d) MIRROR.  The multiset {(producer rank, leaf id)} recorded by the
//        OWNERS this step must equal the multiset {(producer rank, leaf id)} of
//        the PRODUCERS' occupied() sets -- compared as PAIRS, so a mirror that
//        recorded the right ids under the WRONG producers fails. (An earlier
//        version of this check sorted the interleaved [rank,id,...] arrays as
//        flat scalars, which a cross-attribution passes; the attribution is
//        exactly what Task 5's scatter routes by.) Sets, not sizes.
//  (T1e) STATS CONSERVATION.  sum_ranks msgs == sum_ranks msgs_recv, and the
//        same for bytes: the counters are real MPI counts, so they balance.
//  (T1f) SCHEDULE SYMMETRY.  The allgathered send-to matrix must be the exact
//        transpose of the recv-from sets. Both sides come from the same formula
//        (producer region of the SENDER intersect owned box of the RECEIVER),
//        so this checks that the formula really is shared.
//  (T1g) EPOCH.  A second step with fewer atoms must SHRINK the mirror lists --
//        they are per-step, not cumulative -- and still satisfy (T1a)/(T1d).
//  (T1h) HYSTERESIS.  set_excursion returns true the first time and false when
//        called again with the same OR a smaller excursion -- the built
//        coverage is monotone, so a jittering excursion cannot make the
//        schedule oscillate.
//  (T1i) TIGHT PER-FACE COVERAGE (§15B).  A sub-leaf excursion must not buy a
//        whole cell on a face that is not near a cell boundary, and must never
//        canonicalize an axis to full. See check_tight_regions().
//
// Two runner-level REDs and one abort mode live here:
//   -DRBDMK_RED_SUBLO_BIN   the harness's synthetic injector bins atoms by SLAB
//                           arithmetic (rank geometry) instead of by coordinate
//                           -- the forbidden derivation. Must FAIL.
//   -DRBDMK_RED_NO_MARGIN   the excursion forced to 0, so a strayed atom escapes
//                           its producer region and the D4 guard must MPI_Abort.
//   --memcap                a degenerate whole-grid coverage with a 1 kB cap: the
//                           collective memory guard must MPI_Abort.
//   --liar                  the LYING EXCURSION: atoms are binned two cells
//                           outside their slab while the excursion says 0.1
//                           cells. The tight regions are exactly as tight as the
//                           excursion claims, so the D4 stray-escape guard is
//                           what stands between a shrunken region and a silently
//                           dropped charge. It must MPI_Abort.
//
// GRIDS. Every ordered factorization pg[0]*pg[1]*pg[2] == nprocs is run, so a
// prime world size exercises the single-split-axis case while 27 reaches 3x3x3
// (aligned on all axes) and 1x1x27 (P > n on an axis, where most ranks own no
// leaf at all and the peer lists must still stay symmetric).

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
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace LAMMPS_NS;
using namespace tree_test;    // me/nprocs/failures, fail, rnd, wrap_to, mpi_t,
                              // syn_value, leaf_of, factorizations, Config,
                              // Atoms/gen_atoms, compute_excursion -- see
                              // tree_test_util.h

namespace {

// Synthetic injector, producer side. The leaf comes from the COORDINATE.
//
// -DRBDMK_RED_SUBLO_BIN replaces that with slab arithmetic: the rank splits its
// own subdomain into ceil(n/P) uniform cells and indexes up from its own lowest
// touched cell. Where P divides n, and for an atom inside the subdomain, that is
// the same answer -- a documented blind spot. On a misaligned grid (nroot=5) or
// for a strayed atom it is a different leaf, and the delivered payload then no
// longer matches the serial reference (or trips the D4 stray guard).
void syn_inject(const RbdmkTreeGeom &G, const double *xw, const double *prd, const long long *tag,
                int n, int nlev, int p, int mycart, RbdmkLeafField<double> &F)
{
  const int lv = G.near_leaf_level();
  int pc[3];
  G.rank_coords(mycart, pc);
  (void) pc;
  for (int i = 0; i < n; ++i) {
    const double *x = &xw[3 * (size_t) i];
    int c[3];
    for (int d = 0; d < 3; ++d) {
#ifdef RBDMK_RED_SUBLO_BIN
      const int nn = G.ncell(lv, d), P = G.procs(d);
      const int ns = (nn + P - 1) / P;                            // the rank's GUESS
      const int mylo = (int) (((long long) pc[d] * nn) / P);      // its lowest touched cell
      const double t = (x[d] / prd[d] - (double) pc[d] / (double) P) * (double) P;
      int cc = mylo + (int) std::floor(t * (double) ns);
      if (cc < 0) cc = 0;
      if (cc >= nn) cc = nn - 1;
      c[d] = cc;
#else
      c[d] = G.cell_of(lv, d, x[d] / prd[d]);
#endif
    }
    const long long id = G.node_id(lv, c[0], c[1], c[2]);
    // block() may reallocate on a new activation, so the pointer is re-fetched
    // for every atom rather than cached across the loop.
    std::complex<double> *base = F.block(id, 0);
    for (int l = 0; l < nlev; ++l)
      for (int s = 0; s < p; ++s) base[(long long) l * p + s] += syn_value(tag[i], l, s);
  }
}

// The synthetic REFERENCE, written out separately and always binning by
// coordinate, so -DRBDMK_RED_SUBLO_BIN cannot corrupt the oracle it is measured
// against.
void syn_inject_ref(const RbdmkTreeGeom &G, const double *xw, const double *prd,
                    const long long *tag, int n, int nlev, int p, RbdmkLeafField<double> &F)
{
  const int lv = G.near_leaf_level();
  for (int i = 0; i < n; ++i) {
    const double *x = &xw[3 * (size_t) i];
    const long long id = G.node_id(lv, G.cell_of(lv, 0, x[0] / prd[0]),
                                   G.cell_of(lv, 1, x[1] / prd[1]),
                                   G.cell_of(lv, 2, x[2] / prd[2]));
    std::complex<double> *base = F.block(id, 0);
    for (int l = 0; l < nlev; ++l)
      for (int s = 0; s < p; ++s) base[(long long) l * p + s] += syn_value(tag[i], l, s);
  }
}

// ---- channels --------------------------------------------------------------

enum Channel { CH_SYN, CH_HEAD, CH_TAIL };
const char *ch_name(Channel c)
{
  return c == CH_SYN ? "syn(fp64)"
                    : (c == CH_HEAD ? (RBDMK_HEAD_IS_FP32 ? "head(fp32)" : "head(fp64)")
                                    : "tail(fp32)");
}

// ---- gathering -------------------------------------------------------------

template <class T>
void gather_blocks(const RbdmkLeafField<T> &F, long long width, MPI_Comm comm,
                   std::vector<long long> &ids, std::vector<T> &vals, std::vector<int> &from)
{
  const int nloc = (int) F.occupied().size();
  const int wsc = (int) (2 * width);
  std::vector<long long> myids((size_t) nloc);
  std::vector<T> myvals((size_t) nloc * (size_t) wsc);
  for (int k = 0; k < nloc; ++k) {
    myids[(size_t) k] = F.occupied()[(size_t) k];
    const std::complex<T> *b = F.find(F.occupied()[(size_t) k], 0);
    std::memcpy(&myvals[(size_t) k * (size_t) wsc], b, (size_t) wsc * sizeof(T));
  }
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
  MPI_Gatherv(myids.data(), nloc, MPI_LONG_LONG, ids.data(), cnt.data(), disp.data(),
              MPI_LONG_LONG, 0, comm);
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

void gather_pairs(const std::vector<long long> &mine, MPI_Comm comm, std::vector<long long> &all)
{
  const int nloc = (int) mine.size();
  std::vector<int> cnt((size_t) nprocs, 0), disp((size_t) nprocs, 0);
  MPI_Gather(&nloc, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, comm);
  int tot = 0;
  if (me == 0)
    for (int r = 0; r < nprocs; ++r) {
      disp[(size_t) r] = tot;
      tot += cnt[(size_t) r];
    }
  all.assign((size_t) std::max(tot, 1), 0);
  MPI_Gatherv(mine.data(), nloc, MPI_LONG_LONG, all.data(), cnt.data(), disp.data(), MPI_LONG_LONG,
              0, comm);
  if (me == 0) all.resize((size_t) tot);
  else all.clear();
}

// ---- per-configuration physics context -------------------------------------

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
  C.K.init(1e-6, cfg.rc, cfg.depth);
  C.N.init(C.K);
  C.N.head_batch(1, C.hbatch);
  C.N.sample_tail(1, 8, 0xC0FFEEULL, C.batch);
  if (C.hbatch.empty() || C.batch.empty()) {
    if (me == 0)
      fail("%s: empty batch (head %zu tail %zu)", cfg.name, C.hbatch.size(), C.batch.size());
    return false;
  }
  for (int d = 0; d < 3; ++d) C.prd[d] = cfg.boxL;
  return true;
}

// ---- (T1b) run-level non-vacuity bookkeeping -------------------------------
// Counted on rank 0 only (the seam check is inside the rank-0-only section).
// `seam_exercised` counts the (config, grid, channel, step) cases whose SERIAL
// reference occupies BOTH seam classes, i.e. the cases in which the seam
// agreement check has something to bite on. main() asserts it is nonzero, so
// the gate cannot silently degenerate into a run of vacuous comparisons if
// gen_atoms is ever changed; `seam_vacuous` is reported, not asserted, because
// a subsampled step legitimately may miss a seam class (that is exactly the
// artifact this check was rewritten to stop treating as a defect).
int seam_exercised = 0, seam_vacuous = 0;

// ---- one (config, grid, channel) case, two steps ---------------------------

template <class T>
void run_channel(const Config &cfg, Ctx &C, const RbdmkTreeGeom &G, RbdmkTreeSchedule &sched,
                 int mycart, const Atoms &A, Channel ch, int p, long long mem_cap,
                 const char *gridtag, bool planted_everywhere, int gmax)
{
  const int nlev = G.nlev();
  const long long width = (long long) nlev * p;
  const int lv = G.near_leaf_level();
  MPI_Comm comm = MPI_COMM_WORLD;

  RbdmkTreeComm<T> tc;
  tc.init(&sched, p, mem_cap);
  long long mirr_step0 = -1;

  for (int step = 0; step < 2; ++step) {
    const int n = (step == 0) ? A.n : std::max(1, A.n / 8);

    RbdmkLeafField<T> partials;
    partials.init(nlev, p);
    partials.begin_step();
    // WHICH INJECTOR: selected by the CHANNEL. The `if constexpr` is there only
    // for COMPILABILITY -- each injector takes one concrete field type. This used
    // to be `if constexpr (std::is_same<T, double>::value)`, which stopped naming a
    // channel the moment the head channel went FP32 and T became `float` for all
    // three; the runtime `ch` is now the only thing that knows.
    bool injected = false;
    if constexpr (std::is_same<T, float>::value) {
      if (ch == CH_TAIL) {
        C.N.inject_tail(G, A.xw.data(), C.prd, A.q.data(), n, C.batch, partials);
        injected = true;
      }
    }
    if constexpr (std::is_same<T, double>::value) {
      if (ch == CH_SYN) {
        syn_inject(G, A.xw.data(), C.prd, A.tag.data(), n, nlev, p, mycart, partials);
        injected = true;
      }
    }
    if constexpr (std::is_same<T, RbdmkHeadScalar>::value) {
      if (ch == CH_HEAD) {
        C.N.inject_head(G, A.xw.data(), C.prd, A.q.data(), n, C.hbatch, partials);
        injected = true;
      }
    }
    if (!injected)
      fail("%s/%s/%s: no injector for this channel at this scalar type -- the channel/type "
           "pairing in the caller is wrong",
           cfg.name, gridtag, ch_name(ch));

    tc.reduce_leaves(partials);

    // ---- (T1d) mirror vs producer-occupied, as multisets of pairs ----------
    std::vector<long long> mine_prod, mine_mirror;
    for (long long id : partials.occupied()) {
      mine_prod.push_back((long long) sched.myrank());
      mine_prod.push_back(id);
    }
    for (int k = 0; k < tc.n_recv_peers(); ++k) {
      const long long r = tc.recv_peer_rank(k);
      // The mirror is a VIEW under O2 (the cached layout plus this step's active
      // count), not a per-step vector: read the count, never the whole list.
      const long long *ids = tc.mirror_ids(k);
      for (int m = 0; m < tc.mirror_count(k); ++m) {
        mine_mirror.push_back(r);
        mine_mirror.push_back(ids[m]);
      }
    }
    std::vector<long long> allp, allm;
    gather_pairs(mine_prod, comm, allp);
    gather_pairs(mine_mirror, comm, allm);

    // ---- the delivered owned blocks ---------------------------------------
    std::vector<long long> gids;
    std::vector<T> gvals;
    std::vector<int> gfrom;
    gather_blocks(tc.owned_leaves(), width, comm, gids, gvals, gfrom);

    // ---- all atoms, plus which rank produced each --------------------------
    std::vector<double> axw, aq;
    std::vector<long long> atag;
    std::vector<int> arank, acls;
    {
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
      axw.assign((size_t) std::max(tot, 1) * 3, 0.0);
      aq.assign((size_t) std::max(tot, 1), 0.0);
      atag.assign((size_t) std::max(tot, 1), 0);
      acls.assign((size_t) std::max(tot, 1), 0);
      MPI_Gatherv(A.xw.data(), 3 * n, MPI_DOUBLE, axw.data(), c3.data(), d3.data(), MPI_DOUBLE, 0,
                  comm);
      MPI_Gatherv(A.q.data(), n, MPI_DOUBLE, aq.data(), cnt.data(), d1.data(), MPI_DOUBLE, 0, comm);
      MPI_Gatherv(A.tag.data(), n, MPI_LONG_LONG, atag.data(), cnt.data(), d1.data(),
                  MPI_LONG_LONG, 0, comm);
      MPI_Gatherv(A.cls.data(), n, MPI_INT, acls.data(), cnt.data(), d1.data(), MPI_INT, 0, comm);
      if (me == 0) {
        axw.resize((size_t) tot * 3);
        aq.resize((size_t) tot);
        atag.resize((size_t) tot);
        acls.resize((size_t) tot);
        arank.reserve((size_t) tot);
        for (int r = 0; r < nprocs; ++r)
          for (int k = 0; k < cnt[(size_t) r]; ++k) arank.push_back(r);
      } else {
        axw.clear();
        aq.clear();
        atag.clear();
      }
    }

    // ---- (T1e) stats conservation -----------------------------------------
    {
      const RbdmkTreePhase &ph = tc.stats().inject;
      long long lo[4] = {ph.msgs, ph.msgs_recv, ph.bytes, ph.bytes_recv}, hi[4] = {0, 0, 0, 0};
      MPI_Allreduce(lo, hi, 4, MPI_LONG_LONG, MPI_SUM, comm);
      if (me == 0 && (hi[0] != hi[1] || hi[2] != hi[3]))
        fail("%s/%s/%s step%d: stats not conserved: msgs %lld vs %lld, bytes %lld vs %lld",
             cfg.name, gridtag, ch_name(ch), step, hi[0], hi[1], hi[2], hi[3]);
    }

    // ---- (T1g) epoch: the mirrors are per-step and must shrink -------------
    {
      long long mirr = 0;
      for (int k = 0; k < tc.n_recv_peers(); ++k) mirr += (long long) tc.mirror_count(k);
      long long mirr_all = 0;
      MPI_Allreduce(&mirr, &mirr_all, 1, MPI_LONG_LONG, MPI_SUM, comm);
      if (step == 0) mirr_step0 = mirr_all;
      else if (me == 0 && !(mirr_all < mirr_step0 && mirr_all > 0))
        fail("%s/%s/%s: mirrors are not per-step: %lld -> %lld across the epoch", cfg.name,
             gridtag, ch_name(ch), mirr_step0, mirr_all);
    }

    // ---- rank-0 only from here; no collectives below -----------------------
    if (me != 0) continue;

    const int ntot = (int) aq.size();
    RbdmkLeafField<T> ref;
    ref.init(nlev, p);
    ref.begin_step();
    // Same channel-selected dispatch as the producer side above.
    bool ref_injected = false;
    if constexpr (std::is_same<T, float>::value) {
      if (ch == CH_TAIL) {
        C.N.inject_tail(G, axw.data(), C.prd, aq.data(), ntot, C.batch, ref);
        ref_injected = true;
      }
    }
    if constexpr (std::is_same<T, double>::value) {
      if (ch == CH_SYN) {
        syn_inject_ref(G, axw.data(), C.prd, atag.data(), ntot, nlev, p, ref);
        ref_injected = true;
      }
    }
    if constexpr (std::is_same<T, RbdmkHeadScalar>::value) {
      if (ch == CH_HEAD) {
        C.N.inject_head(G, axw.data(), C.prd, aq.data(), ntot, C.hbatch, ref);
        ref_injected = true;
      }
    }
    if (!ref_injected)
      fail("%s/%s/%s: no reference injector for this channel", cfg.name, gridtag, ch_name(ch));

    // (T1a) uniqueness and cardinality
    const size_t ng = gids.size();
    {
      std::vector<long long> sorted(gids);
      std::sort(sorted.begin(), sorted.end());
      for (size_t k = 1; k < sorted.size(); ++k)
        if (sorted[k] == sorted[k - 1]) {
          fail("%s/%s/%s step%d: leaf %lld delivered to more than one owner", cfg.name, gridtag,
               ch_name(ch), step, sorted[k]);
          break;
        }
    }
    if (ng != ref.occupied().size())
      fail("%s/%s/%s step%d: %zu delivered leaves vs %zu in the serial reference", cfg.name,
           gridtag, ch_name(ch), step, ng, ref.occupied().size());

    double scale = 0.0, worst = 0.0;
    for (long long id : ref.occupied()) {
      const std::complex<T> *b = ref.find(id, 0);
      for (long long k = 0; k < width; ++k)
        scale = std::max(
            scale, std::max(std::fabs((double) b[k].real()), std::fabs((double) b[k].imag())));
    }
    if (scale <= 0.0) scale = 1.0;

    // (T1a) ownership + values, and (T1b) the seam classes
    int nseam_lo = 0, nseam_hi = 0;
    for (size_t k = 0; k < ng; ++k) {
      int c[3];
      G.node_coords(lv, gids[k], c);
      const int own = G.node_owner_cart(lv, c[0], c[1], c[2]);
      if (sched.rank_of_cart(own) != gfrom[k]) {
        fail("%s/%s/%s step%d: leaf %lld reported by rank %d but owned by rank %d", cfg.name,
             gridtag, ch_name(ch), step, gids[k], gfrom[k], sched.rank_of_cart(own));
        break;
      }
      for (int d = 0; d < 3; ++d) {
        if (c[d] == 0) ++nseam_lo;
        if (c[d] == G.ncell(lv, d) - 1) ++nseam_hi;
      }
      const std::complex<T> *r = ref.find((long) gids[k], 0);
      if (!r) {
        fail("%s/%s/%s step%d: delivered leaf %lld is not in the serial reference", cfg.name,
             gridtag, ch_name(ch), step, gids[k]);
        break;
      }
      const T *g = &gvals[(size_t) k * (size_t) (2 * width)];
      for (long long j = 0; j < 2 * width; ++j) {
        const double rv = (j & 1) ? (double) r[j / 2].imag() : (double) r[j / 2].real();
        worst = std::max(worst, std::fabs((double) g[j] - rv));
      }
    }
    const double rel = worst / scale;
    // Keyed on the CHANNEL'S SCALAR, which is what sets the floor.
    //   CH_SYN (always FP64): 1e-10 structural, unchanged.
    //   CH_TAIL (always FP32): 1e-5, unchanged.
    //   CH_HEAD: FP64 under -DRBDMK_HEAD_FP64_ORACLE, FP32 in production. The
    //     quantity is a scaled max deviation between a distributed reduce and a
    //     rank-0 serial injection of the whole world -- a pure summation-order
    //     difference at the channel's dtype. RE-DERIVED FROM MEASUREMENT at FP32
    //     over the full np ladder (1 3 4 6 7 9 12 27) and every config/grid/step:
    //     worst 1.380e-07. GATE 5e-7 = 3.6x that; deliberately NOT the tail's
    //     1e-5, because a tighter bound is available here and the house rule is
    //     2x the measurement, not "reuse the loosest constant in the file".
    //     MEASURED under the ORACLE build: 0.000e+00 (bitwise), as before.
#ifdef RBDMK_HEAD_FP64_ORACLE
    const double head_tol = 1e-10;
#else
    const double head_tol = 5e-7;
#endif
    const double tol = (ch == CH_TAIL) ? 1e-5 : (ch == CH_HEAD ? head_tol : 1e-10);
    if (!(rel <= tol))
      fail("%s/%s/%s step%d: payload deviates %.3e (scaled, tol %.1e)", cfg.name, gridtag,
           ch_name(ch), step, rel, tol);
    // (T1b) SEAM SLOTS, against the SERIAL ORACLE -- not as an unconditional
    // "both seam classes are occupied".
    //
    // WHY THE OLD FORM WAS WRONG. It asserted nseam_lo > 0 && nseam_hi > 0 on
    // the DELIVERED set at BOTH steps. At step 1 the harness keeps only the
    // first max(1, A.n/8) atoms per rank, and gen_atoms emits the random
    // interior atoms FIRST and the strays/faces LAST -- so the step-1 subsample
    // is, on every configuration without planted atoms, purely interior atoms
    // drawn from u in [(p+0.02)/P, (p+0.98)/P). Whether any of them lands in
    // cell n-1 is then a LOTTERY in the generator's PRNG, with nothing to do
    // with the code under test. Measured (aligned-d3, nrand=40, no planting, so
    // A.n = 51 and the subsample is 6 atoms/rank) at np=2:
    //
    //   grid    ntot  ref.occ  ref seam(lo,hi)  delivered seam(lo,hi)
    //   1x1x2    12     12        (2, 0)             (2, 0)     <-- old form FAILED
    //   1x2x1    12     12        (1, 2)             (1, 2)         old form passed
    //   2x1x1    12     12        (2, 1)             (2, 1)         old form passed
    //
    // The three grids are the SAME degeneracy class (one axis split two ways,
    // both face neighbours the same rank); they differ only in which PRNG draws
    // land on which axis. And in all three the RANK-0 SERIAL REFERENCE -- built
    // with no MPI at all, from the gathered atoms -- has the identical seam
    // counts to the delivered set. A gate whose verdict flips with the axis a
    // random number lands on, while the serial oracle agrees with the wire
    // exactly, is testing the generator, not the delivery. The old np==1 step-1
    // SKIP that used to sit here was the same artifact caught at one rank count.
    //
    // WHAT IS ASSERTED NOW. (a) delivered seam occupancy == reference seam
    // occupancy, in EVERY cell -- deterministic, and it still catches a seam
    // leaf dropped, misrouted or invented on the wire (it catches strictly more
    // than "> 0" did, since it pins the count in both directions); and (b)
    // NON-VACUITY at step 0, where every atom is injected: gen_atoms's face
    // atoms sit at u = 0 on all three axes (cell 0) and at
    // u = nextafter((p+1)/P, 0) on all three axes, which for the top rank of
    // each axis is nextafter(1,0) -- cell n-1 -- by construction, for every
    // configuration, grid and rank count. So step 0 must ALWAYS see both
    // classes, and the wrap canonicalization is covered in every case rather
    // than in the cases the PRNG happened to favour.
    {
      int rseam_lo = 0, rseam_hi = 0;
      for (long long id : ref.occupied()) {
        int c[3];
        G.node_coords(lv, id, c);
        for (int d = 0; d < 3; ++d) {
          if (c[d] == 0) ++rseam_lo;
          if (c[d] == G.ncell(lv, d) - 1) ++rseam_hi;
        }
      }
      if (nseam_lo != rseam_lo || nseam_hi != rseam_hi)
        fail("%s/%s/%s step%d: delivered seam occupancy (cell-0 %d, cell-(n-1) %d) != serial "
             "reference (cell-0 %d, cell-(n-1) %d)",
             cfg.name, gridtag, ch_name(ch), step, nseam_lo, nseam_hi, rseam_lo, rseam_hi);
      if (step == 0 && (rseam_lo == 0 || rseam_hi == 0))
        fail("%s/%s/%s step0: the serial reference itself has no seam leaf (cell-0 %d, "
             "cell-(n-1) %d) -- gen_atoms stopped covering the wrap canonicalization",
             cfg.name, gridtag, ch_name(ch), rseam_lo, rseam_hi);
      if (rseam_lo > 0 && rseam_hi > 0) ++seam_exercised;
      else ++seam_vacuous;
    }

    // (T1c) SPLIT MULTIPLICITY, two readings of the same histogram.
    //
    // Restricted to PLANTED atoms it must equal the geometric maximum EXACTLY:
    // planting puts one atom in every (cell, overlapping slab) pair, so a cell
    // straddling k slabs has exactly k producers and the maximum over cells is
    // max_cell |producer_box(cell)|. This is the 2-/4-/8-way (and, where P > n,
    // many-way) coverage, measured rather than assumed.
    //
    // Over ALL atoms it can only be LARGER, because a strayed atom adds a
    // producer to a cell its own slab does not even overlap -- which is exactly
    // the margin's reason to exist, so that reading is asserted as a lower
    // bound and reported.
    if (step == 0 && planted_everywhere) {
      const long long nlf = (long long) G.ncell(lv, 0) * G.ncell(lv, 1) * G.ncell(lv, 2);
      std::vector<std::vector<int>> prod_p((size_t) nlf), prod_a((size_t) nlf);
      for (int i = 0; i < ntot; ++i) {
        const long long id = leaf_of(G, &axw[3 * (size_t) i], C.prd);
        const int r = arank[(size_t) i];
        std::vector<int> &va = prod_a[(size_t) id];
        if (std::find(va.begin(), va.end(), r) == va.end()) va.push_back(r);
        if (acls[(size_t) i] == 1) {
          std::vector<int> &vp = prod_p[(size_t) id];
          if (std::find(vp.begin(), vp.end(), r) == vp.end()) vp.push_back(r);
        }
      }
      int mxp = 0, mxa = 0;
      for (long long b = 0; b < nlf; ++b) {
        mxp = std::max(mxp, (int) prod_p[(size_t) b].size());
        mxa = std::max(mxa, (int) prod_a[(size_t) b].size());
      }
      if (mxp != gmax)
        fail("%s/%s/%s step%d: planted split multiplicity %d != geometric max %d", cfg.name,
             gridtag, ch_name(ch), step, mxp, gmax);
      if (mxa < gmax)
        fail("%s/%s/%s step%d: overall split multiplicity %d below the geometric max %d", cfg.name,
             gridtag, ch_name(ch), step, mxa, gmax);
      if (ch == CH_SYN)
        std::printf("      split multiplicity: planted %d (== geometric max), with strays %d\n",
                    mxp, mxa);
    }

    // (T1d) MIRROR, compared as PAIRS -- and it has to be pairs.
    //
    // The gathers above produce interleaved [rank, id, rank, id, ...] arrays.
    // Sorting those as flat scalars and comparing would destroy the attribution
    // completely: an owner that recorded producer 2's leaf under producer 3 and
    // producer 3's leaf under producer 2 emits the same multiset of scalars and
    // would pass. Per-producer attribution is precisely what Task 5's scatter
    // routes by -- a crossed mirror sends each leaf's field back to the wrong
    // rank -- so the pairing is the thing under test, not the totals.
    auto to_pairs = [](const std::vector<long long> &flat) {
      std::vector<std::pair<long long, long long>> v;
      v.reserve(flat.size() / 2);
      for (size_t i = 0; i + 1 < flat.size(); i += 2)
        v.push_back(std::make_pair(flat[i], flat[i + 1]));
      std::sort(v.begin(), v.end());
      return v;
    };
    const std::vector<std::pair<long long, long long>> pp = to_pairs(allp), pm = to_pairs(allm);
    if (pp != pm) {
      size_t k = 0;
      while (k < pp.size() && k < pm.size() && pp[k] == pm[k]) ++k;
      const char *pk = (k < pp.size()) ? "" : " (producer list is shorter)";
      const char *mk = (k < pm.size()) ? "" : " (mirror list is shorter)";
      fail("%s/%s/%s step%d: mirror pair multiset != producer pair multiset (%zu vs %zu pairs); "
           "first divergence at sorted index %zu: producer side (rank %lld, leaf %lld)%s vs mirror "
           "side (rank %lld, leaf %lld)%s",
           cfg.name, gridtag, ch_name(ch), step, pp.size(), pm.size(), k,
           k < pp.size() ? pp[k].first : -1, k < pp.size() ? pp[k].second : -1, pk,
           k < pm.size() ? pm[k].first : -1, k < pm.size() ? pm[k].second : -1, mk);
    }
  }
}

// ---- (T1f) schedule symmetry ----------------------------------------------
void check_symmetry(const RbdmkTreeSchedule &sched, const char *tag)
{
  std::vector<char> mysend((size_t) nprocs, 0), myrecv((size_t) nprocs, 0);
  for (const RbdmkTreeSchedule::Peer &pp : sched.send_peers()) mysend[(size_t) pp.rank] = 1;
  for (const RbdmkTreeSchedule::Peer &pp : sched.recv_peers()) myrecv[(size_t) pp.rank] = 1;
  std::vector<char> allsend((size_t) nprocs * (size_t) nprocs, 0);
  MPI_Allgather(mysend.data(), nprocs, MPI_CHAR, allsend.data(), nprocs, MPI_CHAR, MPI_COMM_WORLD);
  for (int r = 0; r < nprocs; ++r) {
    const char sends_to_me = allsend[(size_t) r * (size_t) nprocs + (size_t) me];
    if (sends_to_me != myrecv[(size_t) r])
      fail("%s: symmetry broken: rank %d sends-to-me=%d but my recv-from=%d", tag, r,
           (int) sends_to_me, (int) myrecv[(size_t) r]);
  }
}

// ---- driver ---------------------------------------------------------------

void run_case(const Config &cfg, Ctx &C, const int pg[3], long long mem_cap)
{
  RbdmkTreeGeom G;
  G.init(C.Tr.nroot, C.Tr.L, pg);

  // cart -> MPI rank. Identity for most configurations; "nroot3" rotates it, so
  // no code path can get away with assuming cart == MPI rank.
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
#ifdef RBDMK_RED_NO_MARGIN
  e_all[0] = e_all[1] = e_all[2] = 0.0;
#endif
  // (T1h)
  if (!sched.set_excursion(e_all))
    fail("%s/%s: first set_excursion(%.4g cells) did not build", cfg.name, gridtag,
         excursion_cells(G, e_all));
  if (sched.set_excursion(e_all))
    fail("%s/%s: set_excursion(%.4g cells) rebuilt on an unchanged excursion (hysteresis broken)",
         cfg.name, gridtag, excursion_cells(G, e_all));
  // ... and neither does a SMALLER one: the built coverage only grows, so a
  // shrinking excursion must not invalidate a single channel buffer.
  {
    double half[3] = {0.5 * e_all[0], 0.5 * e_all[1], 0.5 * e_all[2]};
    if (sched.set_excursion(half))
      fail("%s/%s: set_excursion rebuilt on a SHRINKING excursion -- coverage must be monotone",
           cfg.name, gridtag);
    sched.set_excursion(e_all);    // restore the reported excursion; still no rebuild
  }

  check_symmetry(sched, gridtag);

  // Collective facts the rank-0 gates need: did EVERY rank plant, and what is
  // the geometric split maximum for this (config, grid)?
  int mine = A.planted ? 1 : 0, allp = 0;
  MPI_Allreduce(&mine, &allp, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  const int lv = G.near_leaf_level();
  int gmax = 0;
  for (int i = 0; i < G.ncell(lv, 0); ++i)
    for (int j = 0; j < G.ncell(lv, 1); ++j)
      for (int k = 0; k < G.ncell(lv, 2); ++k)
        gmax = std::max(gmax, (int) G.producer_box(lv, i, j, k).count());

  run_channel<double>(cfg, C, G, sched, mycart, A, CH_SYN, (int) C.hbatch.size(), mem_cap, gridtag,
                      allp == 1, gmax);
  run_channel<RbdmkHeadScalar>(cfg, C, G, sched, mycart, A, CH_HEAD, (int) C.hbatch.size(), mem_cap,
                      gridtag, allp == 1, gmax);
  run_channel<float>(cfg, C, G, sched, mycart, A, CH_TAIL, (int) C.batch.size(), mem_cap, gridtag,
                     allp == 1, gmax);
}

// ===========================================================================
// (T1i) §15B: TIGHT PER-FACE REGIONS UNDER A SUB-LEAF EXCURSION
// ===========================================================================
//
// The regression for the measured pathology this task exists to fix: a 3e-5
// LEAF-CELL excursion inflated the old `ceil(e/h)+1` margin from 1 to 3 whole
// cells per face, which on a small leaf grid canonicalizes whole axes and made
// every rank a peer of every other -- np=768 live went to 255 ms/step.
//
// WHAT IS ASSERTED, AND WHY BOTH HALVES ARE NEEDED. test_treegeom gates the
// coverage ARITHMETIC exhaustively; this gate is about the SCHEDULE: that the
// arithmetic is actually what producer_region() serves, that a real excursion
// derived from real atom positions lands where the arithmetic says, and that
// the atoms concerned still survive a real reduce (the D4 guard would abort if
// the tight region dropped one).
//
//   NEAR case (P divides n on every axis): every slab face sits ON a leaf-cell
//   boundary, so every face takes exactly ONE extra cell -- never two, never
//   three -- no matter how small the excursion is.
//   FAR case (P does not divide n): the interior faces are a third of a cell
//   from any boundary, so a sub-leaf excursion buys NOTHING there.
//
// The atoms are the §15B trio: 1e-2, 1e-4 and 1e-6 leaf cells outside the slab,
// ALL IN THE SAME LEAF, so the three excursion magnitudes are exercised against
// one geometry and the smallest of them is nine orders of magnitude below the
// cell the old margin would have bought.
struct TightCase {
  const char *name;
  int nroot;      // leaf grid is nroot cells/axis (nlev = 1)
  int P;          // ranks on the split axis
  bool near;      // every face on a cell boundary?
};

// Runs one (nroot, P) case on the split axis `ax`, with the other two axes
// undivided. Returns without asserting if this np cannot form the rank grid.
void run_tight_case(const TightCase &tc, int ax, double cells_out)
{
  if (nprocs != tc.P) return;
  int pg[3] = {1, 1, 1};
  pg[ax] = tc.P;
  const int nroot[3] = {tc.nroot, tc.nroot, tc.nroot};
  RbdmkTreeGeom G;
  G.init(nroot, 1, pg);    // nlev = 1: the leaf level IS level 0, n = nroot
  const int lv = G.near_leaf_level();
  const int n = G.ncell(lv, ax);

  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, me);

  char tag[128];
  std::snprintf(tag, sizeof(tag), "%s/n=%d/P=%d/axis%d/%.0e cells", tc.name, n, tc.P, ax,
                cells_out);

  // The atoms: three of them, all just BELOW this rank's low face and all in
  // the same leaf, at 1e-2 / 1e-4 / 1e-6 cells out (scaled by cells_out).
  int pc[3];
  G.rank_coords(me, pc);
  Atoms A;
  const double prd[3] = {1.0, 1.0, 1.0};    // normalized box: xw IS u
  const double face = (double) pc[ax] / (double) tc.P;
  for (int k = 0; k < 3; ++k) {
    double u[3] = {0.5 / (double) G.ncell(lv, 0), 0.5 / (double) G.ncell(lv, 1),
                   0.5 / (double) G.ncell(lv, 2)};
    for (int d = 0; d < 3; ++d)
      if (d != ax) u[d] = ((double) pc[d] + 0.5) / (double) G.procs(d);
    u[ax] = face - cells_out / (double) n;
    if (u[ax] < 0.0) u[ax] += 1.0;    // the seam rank strays across the wrap
    for (int d = 0; d < 3; ++d) A.xw.push_back(u[d]);
    A.q.push_back(1.0);
    A.tag.push_back((long long) me * 1000 + k);
    A.cls.push_back(0);
    cells_out *= 1e-2;    // 1e-2 -> 1e-4 -> 1e-6 of a cell
  }
  A.n = 3;

  double e[3];
  compute_excursion(G, A, prd, me, MPI_COMM_WORLD, e);
  if (!sched.set_excursion(e)) fail("%s: first set_excursion did not build", tag);

  // ---- the assertion: extra cells per face, against the nominal slab --------
  for (int d = 0; d < 3; ++d) {
    const int nd = G.ncell(lv, d), P = G.procs(d);
    for (int s = 0; s < P; ++s) {
      long long lo = 0, hi = 0;
      sched.covered_cells(d, s, lo, hi);
      const long long nlo = ((long long) s * nd) / P;
      const long long nhi = ((long long) (s + 1) * nd + P - 1) / P;
      const long long extra = (hi - lo) - (nhi - nlo);
      // An UNDIVIDED axis (P == 1) is the whole axis already and has nowhere to
      // grow -- the canonicalization is correct there, not the pathology.
      if (nhi - nlo >= nd) {
        if (hi - lo != nd)
          fail("%s: axis %d slab %d covers %lld cells but the nominal slab is already the whole "
               "%d-cell axis",
               tag, d, s, hi - lo, nd);
        continue;
      }
      // A face is on a cell boundary iff P divides s*nd (low) / (s+1)*nd (high),
      // and ONLY such a face may take a cell.
      const long long want = (((long long) s * nd) % P == 0 ? 1 : 0) +
          ((((long long) (s + 1)) * nd) % P == 0 ? 1 : 0);
      if (extra != want)
        fail("%s: axis %d slab %d covers %lld cells [%lld,%lld), nominal %lld -- extra %lld, "
             "expected %lld. A sub-leaf excursion may buy a cell ONLY on a face that sits on a "
             "cell boundary; this is the margin 1->3 pathology.",
             tag, d, s, hi - lo, lo, hi, nhi - nlo, extra, want);
      // and NEVER the whole axis
      const RbdmkWrapSet w = sched.my_producer_axis(d);
      (void) w;
      if (hi - lo >= nd && nd > 1)
        fail("%s: axis %d slab %d canonicalized to the FULL axis (%lld cells of %d) under a "
             "%.1e-cell excursion",
             tag, d, s, hi - lo, nd, excursion_cells(G, e));
    }
  }

  // ---- and the atoms still make it through a real reduce -------------------
  // The tight region is only correct if it is a superset of where the atoms
  // actually bin; reduce_leaves' D4 guard aborts if it is not, so reaching the
  // end of this call IS the completeness assertion.
  RbdmkTreeComm<double> tc2;
  tc2.init(&sched, 1, 1LL << 28);
  RbdmkLeafField<double> partials;
  partials.init(G.nlev(), 1);
  partials.begin_step();
  syn_inject(G, A.xw.data(), prd, A.tag.data(), A.n, G.nlev(), 1, me, partials);
  if ((long long) partials.occupied().size() != 1)
    fail("%s: the three atoms were meant to share ONE leaf, got %zu", tag,
         partials.occupied().size());
  tc2.reduce_leaves(partials);
  tc2.upward();
}

void check_tight_regions()
{
  // Geometry selection (plan Task 2): faces coincide with cell boundaries when
  // P divides n*k for the face index.
  //   (n=8, P=4): faces at 0,2,4,6,8 cells -> ALL on boundaries      (NEAR)
  //   (n=8, P=3): faces at 0,8/3,16/3,8    -> 2/3 and 1/3 cell away  (FAR)
  //   (n=4, P=3): the 4^3-leaves / 27-ranks analogue, one axis at a time
  const TightCase cases[] = {
      {"near", 8, 4, true},
      {"far", 8, 3, false},
      {"path4", 4, 3, false},
      {"path4-27", 4, 27, false},
  };
  for (const TightCase &tc : cases)
    for (int ax = 0; ax < 3; ++ax) run_tight_case(tc, ax, 1e-2);
  // The 4^3-leaves / 27-ranks pathological analogue PROPER: 3x3x3 over a 4^3
  // leaf grid, the geometry whose margin-1->3 expansion is the measured
  // collapse, under a 1e-5-cell excursion.
  if (nprocs == 27) {
    const int pg[3] = {3, 3, 3};
    const int nroot[3] = {4, 4, 4};
    RbdmkTreeGeom G;
    G.init(nroot, 1, pg);
    std::vector<int> rank_map((size_t) nprocs);
    for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
    RbdmkTreeSchedule sched;
    sched.init(MPI_COMM_WORLD, &G, rank_map, me);
    double e[3];
    excursion_for_cells(G, 1e-5, e);
    sched.set_excursion(e);
    for (int d = 0; d < 3; ++d)
      for (int s = 0; s < 3; ++s) {
        long long lo = 0, hi = 0;
        sched.covered_cells(d, s, lo, hi);
        const long long nlo = ((long long) s * 4) / 3, nhi = ((long long) (s + 1) * 4 + 2) / 3;
        const long long want = (nhi - nlo) + (s == 0 ? 1 : 0) + (s == 2 ? 1 : 0);
        if (hi - lo != want)
          fail("4^3/27: axis %d slab %d covers %lld cells [%lld,%lld), expected %lld under a "
               "1e-5-cell excursion (faces at 4/3 and 8/3 cells are FAR from any boundary)",
               d, s, hi - lo, lo, hi, want);
      }
    // NOT canonicalized to the full axis -- which is exactly what the old
    // margin did here: ceil(1e-5 cells) = 1, +1 for the ulp, +1 for the
    // hysteresis = 3 cells per face on a 4-cell axis, i.e. full_axis on all
    // three. 3 of 4 cells is not full, and the flag says so.
    for (int d = 0; d < 3; ++d)
      if (sched.my_producer_axis(d).full_axis)
        fail("4^3/27: axis %d canonicalized to the FULL axis under a 1e-5-cell excursion -- this "
             "is the margin 1->3 pathology reproduced",
             d);
    // The peer count is NOT asserted here and deliberately so: with 4 cells and
    // 3 slabs per axis, a 3-cell region touches every slab's owned box whatever
    // the excursion is, so 27 peers is this toy geometry's honest answer, not a
    // regression. The coverage extent above is the quantity that separates
    // tight regions from the old margin. It is printed because the np=768 /
    // 8^3-leaf case it stands in for is where the peer count DOES move.
    if (me == 0)
      std::printf("    4^3 leaves / 27 ranks @ 1e-5 cells: coverage 3 of 4 cells per axis "
                  "(nominal 2, +1 at each axis end), no full-axis canonicalization; "
                  "%zu send / %zu recv peers\n",
                  sched.send_peers().size(), sched.recv_peers().size());
  }
}

// The LYING-EXCURSION mode: the stray-escape guard, with the region built to
// cover 0.1 cells while atoms are binned two cells outside their slab. Under
// the OLD whole-cell margin a lie this size was partly absorbed by the +1 cell;
// tight regions are exactly as tight as the excursion claims, so this guard is
// now the only thing between a shrunken region and a silently dropped charge.
// It is an MPI_Abort, so it gets its own process like --memcap.
void run_liar()
{
  Config cfg = {"liar", 80.0, 20.0, 2, 0.0, 0, false, false};
  Ctx C;
  if (!setup_ctx(cfg, C)) return;
  int pg[3] = {1, 1, nprocs};
  RbdmkTreeGeom G;
  G.init(C.Tr.nroot, C.Tr.L, pg);
  const int lv = G.near_leaf_level();
  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, me);
  // The lie: 0.1 cells, told to a schedule whose atoms are 2 cells out.
  double e[3];
  excursion_for_cells(G, 0.1, e);
  sched.set_excursion(e);

  int pc[3];
  G.rank_coords(me, pc);
  Atoms A;
  double u[3];
  for (int d = 0; d < 3; ++d) u[d] = ((double) pc[d] + 0.5) / (double) G.procs(d);
  u[2] = (double) pc[2] / (double) G.procs(2) - 2.0 / (double) G.ncell(lv, 2);
  if (u[2] < 0.0) u[2] += 1.0;
  for (int d = 0; d < 3; ++d) A.xw.push_back(u[d] * C.prd[d]);
  A.q.push_back(1.0);
  A.tag.push_back(me);
  A.cls.push_back(0);
  A.n = 1;

  RbdmkTreeComm<RbdmkHeadScalar> tc;
  tc.init(&sched, (int) C.hbatch.size(), 1LL << 30);
  RbdmkLeafField<RbdmkHeadScalar> partials;
  partials.init(G.nlev(), (int) C.hbatch.size());
  partials.begin_step();
  C.N.inject_head(G, A.xw.data(), C.prd, A.q.data(), A.n, C.hbatch, partials);
  if (me == 0) std::printf("  --liar: the D4 stray-escape guard must MPI_Abort here\n");
  std::fflush(stdout);
  tc.reduce_leaves(partials);
  if (me == 0) std::printf("  --liar: reduce_leaves RETURNED -- the guard did NOT fire\n");
}

// The memory-guard mode: a degenerate margin covering the whole grid on every
// rank, with a cap far below what the exchange needs. The guard is collective
// and MPI_Aborts, so it cannot share a process with the green run.
void run_memcap()
{
  Config cfg = {"memcap", 80.0, 20.0, 2, 0.0, 40, false, false};
  Ctx C;
  if (!setup_ctx(cfg, C)) return;
  const int pg[3] = {1, 1, nprocs};
  RbdmkTreeGeom G;
  G.init(C.Tr.nroot, C.Tr.L, pg);
  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
  Atoms A;
  gen_atoms(G, cfg, me, me, A);
  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, me);
  const double e_huge[3] = {4.0, 4.0, 4.0};    // >= 1 box: the whole grid, every axis
  sched.set_excursion(e_huge);
  RbdmkTreeComm<RbdmkHeadScalar> tc;
  tc.init(&sched, (int) C.hbatch.size(), 1024);             // 1 kB cap
  RbdmkLeafField<RbdmkHeadScalar> partials;
  partials.init(G.nlev(), (int) C.hbatch.size());
  partials.begin_step();
  C.N.inject_head(G, A.xw.data(), C.prd, A.q.data(), A.n, C.hbatch, partials);
  if (me == 0) std::printf("  --memcap: the collective memory guard must MPI_Abort here\n");
  std::fflush(stdout);
  tc.reduce_leaves(partials);
  if (me == 0) std::printf("  --memcap: reduce_leaves RETURNED -- the guard did NOT fire\n");
}

}    // namespace

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  bool memcap = false, liar = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--memcap") memcap = true;
    if (std::string(argv[i]) == "--liar") liar = true;
  }

  if (me == 0) {
    std::printf("=== test_treereduce (np=%d) ===\n", nprocs);
#ifdef RBDMK_RED_SUBLO_BIN
    std::printf("    build: RBDMK_RED_SUBLO_BIN (atoms binned by slab arithmetic; MUST fail)\n");
#endif
#ifdef RBDMK_RED_NO_MARGIN
    std::printf("    build: RBDMK_RED_NO_MARGIN (margin forced 0; MUST fail)\n");
#endif
    std::fflush(stdout);
  }

  if (memcap || liar) {
    if (memcap) run_memcap();
    if (liar) run_liar();
    MPI_Finalize();
    return 0;    // getting here at all is the failure; the runner reads the exit code
  }

  // (T1i) §15B, before the config sweep: it builds its own geometries and is
  // the regression for this task's whole point.
  check_tight_regions();

  const Config configs[] = {
      // name            boxL     rc  depth  boxlo  nrand  permute
      {"aligned-d3", 80.0, 20.0, 3, 0.0, 40, false, false},       // nroot 4, leaf n=16
      {"aligned-d2", 80.0, 20.0, 2, 0.0, 40, false, false},       // nroot 4, leaf n=8
      {"misaligned5", 100.0, 20.0, 1, 0.0, 40, false, false},     // nroot 5, leaf n=5, L=1
      {"misaligned10", 100.0, 20.0, 2, 0.0, 40, false, false},    // nroot 5, leaf n=10
      {"L1", 80.0, 20.0, 1, 0.0, 40, false, false},               // nroot 4, leaf n=4, L=1
      {"nroot3", 60.0, 20.0, 2, 0.0, 40, true, false},            // leaf n=6, PERMUTED rank map
      {"shifted", 80.0, 20.0, 2, 10.0, 40, false, false},         // boxlo = 10
  };

  const std::vector<int> gf = factorizations(nprocs);
  for (const Config &cfg : configs) {
    Ctx C;
    if (!setup_ctx(cfg, C)) continue;
    for (size_t g = 0; g + 2 < gf.size(); g += 3) {
      const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
      if (me == 0) {
        std::printf("  --- %-13s pg=%dx%dx%d ---\n", cfg.name, pg[0], pg[1], pg[2]);
        std::fflush(stdout);
      }
      run_case(cfg, C, pg, 1LL << 30);
    }
  }

  // (T1b) run-level non-vacuity: the seam agreement check must have had at
  // least one case where the reference occupies both seam classes. Step 0 makes
  // that true by construction in every case, so a zero here means gen_atoms
  // stopped generating the face atoms, not that the wire is wrong.
  if (me == 0) {
    std::printf("  (T1b) seam agreement: %d case%s with both seam classes occupied in the "
                "reference, %d subsampled case%s vacuous\n",
                seam_exercised, seam_exercised == 1 ? "" : "s", seam_vacuous,
                seam_vacuous == 1 ? "" : "s");
    if (seam_exercised == 0)
      fail("(T1b) no case exercised both seam classes -- the seam check ran vacuously");
  }

  int tot = 0;
  MPI_Allreduce(&failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0)
    std::printf("\n%s (np=%d, %d failure%s)\n", tot ? "FAILED" : "PASSED", nprocs, tot,
                tot == 1 ? "" : "s");
  MPI_Finalize();
  return tot ? 1 : 0;
}
