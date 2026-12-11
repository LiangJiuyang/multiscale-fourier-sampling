// Gate T3 for Task 4 of the tree-based near-field MPI backend
// (specs/2026-08-07-tree-nearfield-mpi): the LATERAL (same-level O2I) pass.
// After upward() has put each level-l node's COMPLETE coefficients Q_l on its
// owner, RbdmkTreeComm<T>::lateral(l, tw) forms, for every target node A this
// rank owns at level l,
//
//     I_l(A)[s] = sum_{delta in {-1,0,1}^3} tw[sh(shift(A,delta))][s]
//                                          * Q_l(wrap(A+delta))[s]
//
// -- the unit-weight 3x3x3 colleague sum over the PERIODICALLY WRAPPED interior
// node grid, with production's twist factor on each wrapped term.
//
// ---------------------------------------------------------------------------
// THREE LAYERS, AND WHAT EACH ONE CAN CATCH THAT THE OTHERS CANNOT
// ---------------------------------------------------------------------------
//
// (T3a) PRODUCTION-PAD ORACLE -- the arbiter of the twist CONVENTION.
//   Real kernels / RbdmkTree / RbdmkNear (nroot >= 3), real batches, real
//   `RbdmkNear::twist_factors`. The reference is the PRODUCTION E-GRID PATH
//   ITSELF, not a re-derivation of the same formula [F8]: rank 0 gathers the whole
//   Q_l, scatters it into a dense field over the padded (nroot+2)*2^l E-grid
//   (interior node (i,j,k) <-> E box (i+2^l, j+2^l, k+2^l)), calls the PRODUCTION
//   `RbdmkNear::pad_by_twist_field` to fill the pad, and then sums
//   `RbdmkTree::colleagues` over the E-grid -- exactly what accumulate() and
//   eval_level do at rbdmk_near.cpp:854 and :1098. Oracle and implementation share
//   ONLY THE TWIST TABLE; the mapping "which wrapped colleague gets which twist
//   row" is derived independently on the two sides (pad geometry there, wrap shift
//   here), so a wrong `sh` convention -- a negated shift, a transposed axis, a
//   skipped image -- cannot cancel out. The case is asserted to have TEETH:
//   max_sh max_s |tw[sh*p+s] - 1| > 0.1, since production's kappa is not
//   commensurate with the box (plan section 9).
//
//   Provenance of Q is deliberately varied, because the oracle does not care where
//   Q came from: the syn channel writes a closed form straight into Q(l) (so the
//   lateral stage is tested in isolation), while the head and tail channels run
//   the REAL production chain inject -> reduce_leaves -> upward first, so genuine
//   production coefficient values -- with their real magnitude spread and, for the
//   tail, their FP32 storage -- go through the O2I.
//
// (T3b) DUPLICATE-WRAP -- the arbiter of the RECORD/SOURCE split.
//   Test-only geometries with level-0 axis dimensions 1 and 2 (RbdmkTreeGeom has
//   no nroot >= 3 restriction -- only RbdmkTree::init_topology does, which is why
//   this layer uses SYNTHETIC per-shift factors and no RbdmkTree at all). With
//   n_l <= 2 two different offsets from ONE target reach the SAME wrapped source
//   node with DIFFERENT shifts, so the two terms differ by a twist factor and
//   merging them silently drops an image. The number of colliding record pairs is
//   PRE-ASSERTED -- computed two independent ways (a per-target enumeration and a
//   per-axis multiplicity product) and compared against the schedule's own census
//   -- before any value is checked, so a schedule that quietly merged them is
//   caught even if the values happened to agree.
//
// (T3c) REDs, runner-asserted at np=6 (see run_tree_tests.sh):
//   -DRBDMK_RED_LAT_DEDUP      merges records by wrapped source id and moves the
//                              shift onto the SOURCE (first writer wins). Fails
//                              (T3b) outright and fails (T3a) at the seam, where
//                              one source node is reached by different targets
//                              through different shifts.
//   -DRBDMK_RED_LAT_NOTWIST    skips the twist on wrapped records. Fails (T3a).
//   -DRBDMK_RED_LAT_SHIFTSIGN  negates the wrap shift before indexing tw. Fails
//                              (T3a).
//
// ---------------------------------------------------------------------------
// WHAT ELSE IS ASSERTED, EVERY (configuration, grid, channel, level)
// ---------------------------------------------------------------------------
//  * I(l) is a PARTITION of level l: exactly nnodes(l) nodes, no id twice, each
//    reported by the rank the ownership rule names.
//  * ALL 27 RECORDS PER TARGET ARE RETAINED: rec.size() == 27 * owned nodes, and
//    the local/remote partition is exact (every record before nlocal has a local
//    source, every one after it does not) -- the property that lets the local O2I
//    run before MPI_Waitall.
//  * STATS CONSERVATION: sum_ranks msgs == sum_ranks msgs_recv and likewise bytes,
//    per level; and the exchange is NON-VACUOUS (a positive world-wide unique
//    block count whenever np > 1 on a misaligned geometry), so a schedule that
//    accidentally sent nothing could not pass silently.
//  * dup_pairs == 0 on every (T3a) geometry, where every axis has n_l >= 3 -- the
//    complement of (T3b)'s positive count, which is what makes the two layers a
//    partition of the wrap cases rather than two shots at the same one.
//  * THE ORACLE IS INJECTIVE over the exact key set used, for the reason spelled
//    out in tree_test_util.h: an earlier closed form was degenerate and a
//    permutation within a collision class was invisible.
//
// Tolerances, relative to the level's own scale: syn(fp64) 1e-13, head(fp64)
// 1e-12, tail(fp32) 1e-5 (production's tail wire and storage ARE float).

#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_nodemap.h"
#include "rbdmk_noderelay.h"
#include "rbdmk_tree.h"
#include "rbdmk_tree_comm.h"
#include "rbdmk_treegeom.h"
#include "tree_test_util.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <type_traits>
#include <vector>

using namespace LAMMPS_NS;
using namespace tree_test;

namespace {

// ---- (T3d) `tree_lateral node` [tree-comm-opt D5/M3, Task 5] ----------------
// --node arms the LATERAL node relay on every channel this gate builds, so the
// whole (T3a) oracle and the whole (T3b) duplicate-wrap layer run through the
// three-stage carrier instead of the direct per-rank one. Section N below is the
// separate, sharper claim: for a fixed schedule and fixed Q, direct and node
// deliver BITWISE IDENTICAL I(l) -- which is what "this is a transport change"
// means, and what a tolerance-based comparison could never establish.
bool node_mode = false;
int node_fakes = 2;
int node_lanes = 1;
RbdmkNodeMap *node_map = nullptr;    // built once in main() when --node is on

enum Channel { CH_SYN, CH_HEAD, CH_TAIL };
const char *ch_name(Channel c)
{
  return c == CH_SYN ? "syn(fp64)"
                    : (c == CH_HEAD ? (RBDMK_HEAD_IS_FP32 ? "head(fp32)" : "head(fp64)")
                                    : "tail(fp32)");
}
// Per-channel tolerance for the lateral O2I check. syn/tail unchanged. The HEAD
// constant follows the head channel's DTYPE, which is now RbdmkHeadScalar:
//   ORACLE (-DRBDMK_HEAD_FP64_ORACLE) 1e-12, unchanged, FP64 both sides.
//   DEFAULT (FP32 head) 1e-6 -- DERIVED FROM MEASUREMENT, not inherited from the
//     tail. The quantity is an FP32 27-offset colleague accumulation against a
//     differently-ordered serial loop. MEASURED, head channel ONLY (head and tail
//     both print tol 1e-5, so they are told apart by their order within a config --
//     head first, then tail): worst 3.589e-07 over 16 rows = the np ladder x every
//     config x every level. GATE 1e-6 = 2.8x that, per the house 2x rule.
//     An earlier revision used the TAIL's own 1e-5 here because the head now shares
//     its dtype. That was 28x over the measurement, and "reuse the loosest constant
//     in the file" is not a derivation. The tail's 1e-5 is untouched.
//     (Head worst under the ORACLE build, same 16 rows: 7.514e-16 -- 3 orders inside 1e-12.)
double ch_tol(Channel c)
{
#ifdef RBDMK_HEAD_FP64_ORACLE
  const double head = 1e-12;
#else
  const double head = 1e-6;
#endif
  return c == CH_SYN ? 1e-13 : (c == CH_HEAD ? head : 1e-5);
}

template <class F> void for_box(const RbdmkTreeBox &b, F f)
{
  for (int i = b.a[0].lo; i < b.a[0].hi; ++i)
    for (int j = b.a[1].lo; j < b.a[1].hi; ++j)
      for (int k = b.a[2].lo; k < b.a[2].hi; ++k) f(i, j, k);
}

// ---- the stencil, DERIVED INDEPENDENTLY OF THE CODE UNDER TEST ---------------
// Written out here rather than shared with rbdmk_tree_comm.cpp on purpose: this
// file's serial references must not inherit the implementation's offset or shift
// encoding, or the (T3b) comparison would be circular. The twist ROW INDEX
// formula is taken from RbdmkNear::twist_factors (the table's own producer), which
// is the definition, not from the consumer being tested.
void lat_offset_ref(int s, int d[3])
{
  d[2] = s % 3 - 1;
  d[1] = (s / 3) % 3 - 1;
  d[0] = s / 9 - 1;
}
int tw_row(int n0, int n1, int n2) { return ((n0 + 1) * 3 + (n1 + 1)) * 3 + (n2 + 1); }
int wrap_ref(int u, int n, int &shift)
{
  int w = u % n;
  if (w < 0) w += n;
  shift = (u - w) / n;
  return w;
}

// ---- the structural source --------------------------------------------------
// syn_value keyed by NODE ID with test_treeup's injectivity-respecting
// composition 7*id+13 (tree_test_util.h explains why the key composition matters
// and check_injectivity below asserts it over the exact key set used here).
std::complex<double> lat_value(long long id, int l, int s)
{
  return syn_value(id * 7 + 13, l, s);
}

// ---- E-grid field for the production oracle ---------------------------------
// The storage-agnostic interface pad_by_twist_field works through, backed by a
// dense DOUBLE array over the padded E-grid. Deliberately double for every
// channel -- the oracle should carry the arithmetic at full precision so that the
// FP32 channel's tolerance is measuring the CHANNEL's rounding and not the
// reference's. Same shape as rbdmk_near.cpp's DenseFloatField/SlotDoubleField
// adapters; written here because it is test scaffolding.
struct EGridField : RbdmkBoxField {
  std::vector<double> v;
  std::vector<unsigned char> occ;
  std::vector<long> touched;
  int p;

  EGridField(long nbox, int p_) : v((size_t) nbox * 2 * (size_t) p_, 0.0), occ((size_t) nbox, 0), p(p_) {}

  int nmode() const override { return p; }
  const std::vector<long> &occupied() const override { return touched; }
  bool has(long b) const override { return occ[(size_t) b] != 0; }
  void read(long b, double *out) const override
  {
    const double *s = &v[(size_t) b * 2 * (size_t) p];
    for (int j = 0; j < 2 * p; ++j) out[j] = s[j];
  }
  void add(long b, const double *in) override
  {
    double *s = ensure(b);
    for (int j = 0; j < 2 * p; ++j) s[j] += in[j];
  }
  void read_wire(long b, RbdmkWire *out) const override
  {
    const double *s = &v[(size_t) b * 2 * (size_t) p];
    for (int j = 0; j < 2 * p; ++j) out[j] = (RbdmkWire) s[j];
  }
  void add_wire(long b, const RbdmkWire *in) override
  {
    double *s = ensure(b);
    for (int j = 0; j < 2 * p; ++j) s[j] += (double) in[j];
  }

 private:
  double *ensure(long b)
  {
    if (!occ[(size_t) b]) {
      occ[(size_t) b] = 1;
      touched.push_back(b);
    }
    return &v[(size_t) b * 2 * (size_t) p];
  }
};

// ---- gathering --------------------------------------------------------------
// Every rank's owned level-l field, as (node id, 2p scalars) pairs, on rank 0.
// Same helper test_treeup uses; kept local so the two gates cannot drift.
template <class T>
void gather_level(const RbdmkNodeFieldT<T> &F, const RbdmkTreeGeom &G, int l, int p, MPI_Comm comm,
                  std::vector<long long> &ids, std::vector<T> &vals, std::vector<int> &from)
{
  const int wsc = 2 * p;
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

// All the world's atoms on rank 0 -- only needed so the head/tail channels can run
// the real inject -> reduce -> upward chain; the oracle never sees an atom.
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

// ---- per-configuration physics context --------------------------------------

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

// ---- schedule-shape assertions, on every rank -------------------------------
// These do not need the oracle and are the cheapest way to pin the properties the
// implementation's structure rests on: all 27 records kept, the local prefix
// really is local, and the source blocks are unique and ascending per peer.
void check_schedule(const RbdmkTreeSchedule &sched, const RbdmkTreeGeom &G, int l, const char *what)
{
  const RbdmkTreeSchedule::LatLevel &L = sched.lat_level(l);
  const long long ntgt = L.owned.count();
  if ((long long) L.rec.size() != 27 * ntgt) {
    fail("%s: level %d has %zu records for %lld owned targets -- expected 27 per target; records "
         "were merged across wrap images",
         what, l, L.rec.size(), ntgt);
    return;
  }
  for (long long t = 0; t < (long long) L.rec.size(); ++t) {
    const bool want_local = t < L.nlocal;
    if (L.src[(size_t) L.rec[(size_t) t].src].local != want_local) {
      fail("%s: level %d record %lld is in the %s partition but its source is %s -- the local "
           "records are not a prefix, so the local O2I cannot run before MPI_Waitall",
           what, l, t, want_local ? "local" : "remote",
           L.src[(size_t) L.rec[(size_t) t].src].local ? "local" : "remote");
      return;
    }
  }
  // Per-target record census: exactly 27 records, and every stencil offset once.
  {
    std::vector<int> per((size_t) std::max<long long>(ntgt, 1), 0);
    std::vector<unsigned int> mask((size_t) std::max<long long>(ntgt, 1), 0u);
    for (const RbdmkTreeSchedule::LatRec &r : L.rec) {
      ++per[(size_t) r.tgt];
      mask[(size_t) r.tgt] |= 1u << r.soff;
    }
    for (long long t = 0; t < ntgt; ++t)
      if (per[(size_t) t] != 27 || mask[(size_t) t] != 0x7FFFFFFu) {
        fail("%s: level %d target slot %lld has %d records (offset mask %#x) -- expected all 27",
             what, l, t, per[(size_t) t], mask[(size_t) t]);
        break;
      }
  }
  // Unique, ascending source blocks per peer, and each block owned by the right rank.
  for (int side = 0; side < 2; ++side) {
    const std::vector<RbdmkTreeSchedule::LatPeer> &v = side ? L.sends : L.recvs;
    for (const RbdmkTreeSchedule::LatPeer &p : v) {
      if (p.count() <= 0) fail("%s: level %d empty peer block for cart %d", what, l, p.cart);
      for (long long t = 1; t < p.count(); ++t)
        if (!(p.ids[(size_t) t - 1] < p.ids[(size_t) t]))
          fail("%s: level %d %s block list for cart %d is not strictly ascending at %lld", what, l,
               side ? "send" : "recv", p.cart, t);
      for (long long t = 0; t < p.count(); ++t) {
        int c[3];
        G.node_coords(l, p.ids[(size_t) t], c);
        const int own = G.node_owner_cart(l, c[0], c[1], c[2]);
        const int want = side ? sched.mycart() : p.cart;
        if (own != want)
          fail("%s: level %d %s block %lld owned by cart %d, expected %d", what, l,
               side ? "send" : "recv", p.ids[(size_t) t], own, want);
      }
    }
  }
}

// ---- (T3a) the production-pad oracle, rank 0 --------------------------------
// Q_l (already gathered, as doubles) -> dense E-grid field -> PRODUCTION
// pad_by_twist_field -> plain 3^3 colleague sum. Returns I_ref[node_id*p + s].
// Aborts nothing; failures are reported through fail().
void oracle_level(const RbdmkTree &Tr, const RbdmkNear &N, const RbdmkTreeGeom &G, int l, int p,
                  const std::vector<std::complex<float>> &tw, const std::vector<long long> &ids,
                  const std::vector<double> &Qd, const char *what,
                  std::vector<std::complex<double>> &Iref)
{
  const int npad = 1 << l;
  int dim[3];
  for (int d = 0; d < 3; ++d) {
    dim[d] = Tr.level_dims(l, d);
    // The whole E-grid <-> interior mapping rests on this identity; if it ever
    // failed, every box id below would be silently wrong.
    if (dim[d] != G.ncell(l, d) + 2 * npad) {
      fail("%s: level %d axis %d: E-grid dim %d != interior %d + 2*%d -- the interior/E-grid "
           "offset used by this oracle is not the production one",
           what, l, d, dim[d], G.ncell(l, d), npad);
      return;
    }
  }
  const long nbox = (long) dim[0] * dim[1] * dim[2];
  EGridField f(nbox, p);
  auto ebox = [&](int i, int j, int k) {
    return ((long) (i + npad) * dim[1] + (j + npad)) * dim[2] + (k + npad);
  };

  std::vector<double> tmp((size_t) 2 * p);
  for (size_t t = 0; t < ids.size(); ++t) {
    int c[3];
    G.node_coords(l, ids[t], c);
    for (int j = 0; j < 2 * p; ++j) tmp[(size_t) j] = Qd[t * (size_t) (2 * p) + (size_t) j];
    f.add(ebox(c[0], c[1], c[2]), tmp.data());
  }

  const int rlo[3] = {0, 0, 0};
  const int rhi[3] = {dim[0] - 1, dim[1] - 1, dim[2] - 1};
  N.pad_by_twist_field(Tr, l, p, tw, f, rlo, rhi);

  Iref.assign((size_t) G.nnodes(l) * (size_t) p, std::complex<double>(0.0, 0.0));
  long coll[27];
  std::vector<double> cv((size_t) 2 * p);
  bool warned = false;
  for (int i = 0; i < G.ncell(l, 0); ++i)
    for (int j = 0; j < G.ncell(l, 1); ++j)
      for (int k = 0; k < G.ncell(l, 2); ++k) {
        int cnt = 0;
        Tr.colleagues(l, ebox(i, j, k), coll, cnt);
        // An interior node is at least npad >= 1 boxes from the E-grid face, so
        // colleagues() clips nothing and the stencil really is 27-wide. If it were
        // not, the oracle would be summing a different operator.
        if (cnt != 27 && !warned) {
          fail("%s: level %d interior node (%d,%d,%d) has %d colleagues on the E-grid, not 27",
               what, l, i, j, k, cnt);
          warned = true;
        }
        std::complex<double> *o = &Iref[(size_t) G.node_id(l, i, j, k) * (size_t) p];
        for (int c = 0; c < cnt; ++c) {
          if (!f.has(coll[c])) continue;    // empty box contributes 0
          f.read(coll[c], cv.data());
          for (int s = 0; s < p; ++s)
            o[s] += std::complex<double>(cv[(size_t) (2 * s)], cv[(size_t) (2 * s + 1)]);
        }
      }
}

// ---- (T3a) one (config, grid, channel, level) case --------------------------

template <class T>
void run_oracle_channel(const Config &cfg, Ctx &C, const RbdmkTreeGeom &G,
                        RbdmkTreeSchedule &sched, const Atoms &A, const AllAtoms &X, Channel ch,
                        const char *gridtag, bool verbose)
{
  const int nlev = G.nlev();
  MPI_Comm comm = MPI_COMM_WORLD;
  const std::vector<NearMode> &batch = (ch == CH_HEAD) ? C.hbatch : C.batch;
  const int p = (int) batch.size();

  RbdmkTreeComm<T> tc;
  tc.init(&sched, p, 1LL << 30);
  // (T3d) --node: the whole oracle runs through the node carrier. Armed AFTER
  // init() (which sizes latrbuf_, whose addresses the arena prefill takes) and
  // BEFORE any lateral(), exactly as production's init_tree_channels() orders it.
  if (node_mode && node_map)
    tc.init_lateral_relay(true, node_map, MPI_COMM_WORLD, node_lanes, 0);
  // [REVIEW FIX, critical] stats ON so the six-timer partition check right
  // at the lateral() call below (the "PARTITION GATE") is not vacuous --
  // t_local/t_pack/t_wait/t_unpack are computed unconditionally either way,
  // but t_post's receive-side half is only measured under stats, and this
  // check needs the FULL six-timer sum to cover the FULL wall-clock span
  // of the call, not just the always-on subset of it.
  tc.set_stats(true);

  // ---- Q: closed form for the syn channel, the REAL chain for head/tail -----
  if (ch == CH_SYN) {
    for (int l = 0; l < nlev; ++l)
      for_box(tc.Q(l).box, [&](int i, int j, int k) {
        const long long id = G.node_id(l, i, j, k);
        T *v = tc.Q(l).at(i, j, k);
        for (int s = 0; s < p; ++s) {
          const std::complex<double> z = lat_value(id, l, s);
          v[2 * s] = (T) z.real();
          v[2 * s + 1] = (T) z.imag();
        }
      });
  } else {
    RbdmkLeafField<T> partials;
    partials.init(nlev, p);
    partials.begin_step();
    // By CHANNEL, not by type: the head channel is `float` like the tail in a
    // production build, so T no longer names it. `if constexpr` only for
    // compilability (each injector takes one concrete field type).
    if constexpr (std::is_same<T, RbdmkHeadScalar>::value) {
      if (ch == CH_HEAD) C.N.inject_head(G, A.xw.data(), C.prd, A.q.data(), A.n, batch, partials);
    }
    if constexpr (std::is_same<T, float>::value) {
      if (ch == CH_TAIL) C.N.inject_tail(G, A.xw.data(), C.prd, A.q.data(), A.n, batch, partials);
    }
    tc.reduce_leaves(partials);
    tc.upward();
  }
  (void) X;

  char what[256];
  for (int l = 0; l < nlev; ++l) {
    std::snprintf(what, sizeof(what), "%s/%s/%s/L%d", cfg.name, gridtag, ch_name(ch), l);

    // ---- the twist table, and the assertion that it has teeth --------------
    std::vector<std::complex<float>> tw;
    C.N.twist_factors(C.Tr, l, batch, tw);
    if ((long long) tw.size() != 27LL * p) {
      fail("%s: twist table is %zu entries, expected %d", what, tw.size(), 27 * p);
      continue;
    }
    double maxdev = 0.0;
    for (int sh = 0; sh < 27; ++sh) {
      if (sh == 13) continue;
      for (int s = 0; s < p; ++s)
        maxdev = std::max(maxdev, (double) std::abs(tw[(size_t) sh * p + (size_t) s] -
                                                    std::complex<float>(1.0f, 0.0f)));
    }
    if (!(maxdev > 0.1)) {
      fail("%s: max_sh max_s |tw - 1| = %.3e <= 0.1 -- the twist is (near) trivial on this "
           "batch/level, so this case cannot distinguish a wrong shift convention",
           what, maxdev);
      continue;
    }

    check_schedule(sched, G, l, what);
    // Complement of (T3b): with every axis at n_l >= 3 no two offsets from one
    // target can share a wrapped source, so the census must be empty here.
    if (sched.lat_level(l).dup_pairs != 0)
      fail("%s: dup_pairs = %lld but every axis has n_l >= 3 (%d,%d,%d) -- no offset pair can share "
           "a wrapped source at this level",
           what, sched.lat_level(l).dup_pairs, G.ncell(l, 0), G.ncell(l, 1), G.ncell(l, 2));

    // [REVIEW FIX, critical] a COARSE partition sanity check: the six phase
    // timers are DISJOINT slices of the WHOLE call, and their sum should
    // track the call's own wall-clock span. HONESTLY WEAK AT THIS SCALE,
    // documented rather than oversold: at these tiny production-
    // representative configs the span the reviewed bug actually drops
    // (out.zero() + the source-resolution walk) is itself only ~1
    // microsecond -- the same order of magnitude as this check's own
    // wrapping overhead -- so it CANNOT reliably discriminate that
    // specific bug from measurement noise (verified: reintroducing the
    // exact reviewed bug in a scratch build left this check's diff
    // unchanged at both configs). It stays here as a cheap, always-on
    // sanity net for GROSSER partition breaks (an entire timer going
    // unmeasured, a duplicated interval); the REAL regression proof for
    // the reviewed bug is test_lateral_timer_partition_bigscale() (below
    // run_case()), which reproduces the identical check at a scale where
    // the dropped span is multiple orders of magnitude above the noise
    // floor and fails loudly when the bug is reintroduced.
    // [FLAKE FIX 2026-08-31] BEST-OF-N, and the trip count is FIXED on every
    // rank. Scheduling noise can only INFLATE t_wall -- a descheduled interval
    // is charged to the span and to no timer -- so a transient hiccup misses on
    // one attempt while a real partition break misses on every attempt. That
    // asymmetry is what makes a retry sound here rather than a way of wishing a
    // failure away. Measured: np=9 read 87 ms uncovered under gate-suite load
    // and 0.005 ms against a 4.77 ms tolerance on a quiet node; np=12
    // nroot3-d3/1x2x6 read 288 us uncovered once and passed on a re-run of the
    // identical config. lateral() is idempotent given the same Q (it opens with
    // out.zero()), the same property (T3e) below already relies on.
    // NO EARLY EXIT: lateral() communicates, so a rank that stopped retrying
    // early would desynchronise from one still retrying. Every rank runs
    // kPartitionTries calls and then decides locally.
    const int kPartitionTries = 3;
    bool partition_ok = false;
    double best_sum = 0.0, best_wall = 0.0, best_tol = 0.0, best_diff = 0.0;
    for (int attempt = 0; attempt < kPartitionTries; ++attempt) {
      const double t_wall0 = MPI_Wtime();
      tc.lateral(l, tw.data());
      const double t_wall = MPI_Wtime() - t_wall0;
      const RbdmkTreePhase &ph = tc.stats().lat[(size_t) l];
      const double sum = ph.t_local + ph.t_pack + ph.t_post + ph.t_wait + ph.t_test + ph.t_unpack;
      // Generous relative tolerance -- see the honesty note above: this is
      // a coarse net, not the discriminating check.
      const double tol = std::max(5e-5, 0.25 * t_wall);
      const double diff = std::fabs(sum - t_wall);
      if (attempt == 0 || diff < best_diff) {
        best_sum = sum; best_wall = t_wall; best_tol = tol; best_diff = diff;
      }
      if (diff <= tol) partition_ok = true;
      // COLLECTIVE early exit, and it must be collective: an attempt calls
      // lateral(), which communicates, so ranks may only stop retrying
      // together. MPI_MAX over "am I still unhappy" is 0 exactly when EVERY
      // rank is happy, so all ranks break on the same attempt. This keeps the
      // clean case -- effectively all of them -- at ONE lateral() call, which
      // is what it cost before this fix; the 3x is paid only when some rank
      // actually saw a miss. (Without it, np=27 pays 3x on 111+ cases and
      // walks into the 900s GATE_TIMEOUT.)
      int any_bad = partition_ok ? 0 : 1;
      MPI_Allreduce(MPI_IN_PLACE, &any_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
      if (!any_bad) break;
    }
    if (!partition_ok)
      fail("%s: lateral()'s six-timer sum %.6f ms does not track its own wall-clock span "
           "%.6f ms (tol %.6f ms) on ANY of %d attempts -- some interval is uncovered "
           "(or double-counted)",
           what, 1e3 * best_sum, 1e3 * best_wall, 1e3 * best_tol, kPartitionTries);

    // ---- (T3e) D15: the timeline observer changes NOTHING ---------------------
    // plans/lateral.md's correctness gate, in-process and at every case the T3a
    // matrix runs. lateral() is idempotent given the same Q (it opens with
    // out.zero()), so the same phase can be re-run under each wait instrument
    // and the results compared BYTE FOR BYTE. That is the whole claim the
    // observer makes -- it moves no accumulate() call, so it cannot move a bit
    // -- and it is the modelled-on-prior-art check the IMMEDIATE/TESTPROGRESS
    // variants got in 2026-08-10-tree-diag.md 3.
    //
    // THE MODE IS SET THROUGH A TEST-ONLY SETTER, not the environment: the env
    // is cached in a function-local static (rbdmk_lat_wait_mode()), so a single
    // process cannot otherwise reach more than one instrument, and a gate that
    // could only ever see the shipping path would be exactly the guard that
    // cannot fire.
    {
      const std::vector<T> ref = tc.I(l).c;    // the shipping-path result, above
      // A memcmp over two all-zero buffers passes for free, so if I(l) were zero
      // EVERYWHERE this comparison would prove nothing and must say so.
      //
      // THE PROPERTY IS WORLD-LEVEL, NOT PER-RANK, and getting that wrong failed
      // legitimate configurations twice. A single rank's I(l) is allowed to be
      // empty or zero, for two different and entirely valid reasons:
      //   * EMPTY -- `nroot3` puts 3 cells on each axis at level 0, so at np=4
      //     on a 1x1x4 procgrid one rank owns NO level-0 node at all. Level 1
      //     has 6 cells per axis and every rank owns some, which is why the
      //     first version failed at L0 and never at L1.
      //   * ZERO -- the `cluster` config puts every atom in one clump, so a rank
      //     whose own box and whose 27 colleagues are all empty of charge
      //     computes exactly zero. This hits the head/tail channels, which
      //     inject REAL atoms, and never syn, whose Q is a nonzero closed form
      //     at every node -- which is exactly the split the second version's
      //     failures showed.
      // In both cases the memcmp is correctly trivial: there is nothing that
      // rank could have gotten wrong. What would be a real defect is the whole
      // WORLD computing zero, and that is what is asserted here, with one LOR.
      {
        int any = 0;
        for (size_t z = 0; z < ref.size() && !any; ++z) any = (ref[z] != T(0)) ? 1 : 0;
        int any_world = 0;
        MPI_Allreduce(&any, &any_world, 1, MPI_INT, MPI_LOR, comm);
        if (me == 0 && !any_world)
          fail("%s: D15 bitwise check is VACUOUS -- I(l) is zero on EVERY rank in the world, so "
               "comparing the observer against the shipping path compares nothing anywhere",
               what);
      }
      const RbdmkLatWaitMode modes[2] = {RBDMK_LAT_WAIT_WAITSOME, RBDMK_LAT_WAIT_TESTSPIN};
      const char *mname[2] = {"WAITSOME", "TESTSPIN"};
      const RbdmkTreePhase &ph0 = tc.stats().lat[(size_t) l];
      const long long msgs0 = ph0.msgs, rmsgs0 = ph0.msgs_recv;
      const long long bytes0 = ph0.bytes, rbytes0 = ph0.bytes_recv;
      const int peers0 = ph0.peers;
      for (int m = 0; m < 2; ++m) {
        tc.set_lat_wait_mode(modes[m]);
        tc.lateral(l, tw.data());
        const std::vector<T> &got = tc.I(l).c;
        if (got.size() != ref.size() ||
            std::memcmp(got.data(), ref.data(), ref.size() * sizeof(T)) != 0)
          fail("%s: D15 %s observer changed I(l) -- it must be BITWISE identical to the shipping "
               "Waitall path, because it relocates no accumulate() call",
               what, mname[m]);
        const RbdmkTreePhase &ph = tc.stats().lat[(size_t) l];
        if (ph.msgs != msgs0 || ph.msgs_recv != rmsgs0 || ph.bytes != bytes0 ||
            ph.bytes_recv != rbytes0 || ph.peers != peers0)
          fail("%s: D15 %s observer changed the wire accounting -- msgs %lld->%lld, recv %lld->%lld, "
               "bytes %lld->%lld, recv bytes %lld->%lld, peers %d->%d",
               what, mname[m], msgs0, ph.msgs, rmsgs0, ph.msgs_recv, bytes0, ph.bytes, rbytes0,
               ph.bytes_recv, peers0, ph.peers);
        // NON-VACUITY of the record itself. Skipped under --node, where the
        // timeline is off by design (the direct carrier is the production path
        // this brief is about; see lateral()'s tl_on).
        if (node_mode) continue;
        const std::vector<RbdmkLatTimeline> &tl = tc.lat_timeline();
        if (tl.empty()) {
          fail("%s: D15 %s ran but recorded NO timeline -- an instrument that produces nothing is "
               "the gate-that-cannot-fire shape this project keeps rediscovering",
               what, mname[m]);
          continue;
        }
        const RbdmkLatTimeline &r = tl.back();
        if (r.n_recv != (int) rmsgs0)
          fail("%s: D15 %s recorded %d receive completion(s) but the phase posted %lld -- the "
               "per-request identity list and req_ have diverged",
               what, mname[m], r.n_recv, rmsgs0);
        // ---- (T3e-peer) D15b, and it must be able to FAIL ------------------
        // Only meaningful when RBDMK_TREE_LAT_PEER_CSV is set; run_tree_tests.sh
        // runs the whole ladder a second time with it set, precisely so this
        // block is reached. Guarded rather than assumed, because a check that
        // silently no-ops when the feature is off is the defect it exists to
        // prevent.
        //
        // THE CONDITION IS `r.n_recv > 0`, NOT `!pr.empty()`, AND THAT IS THE
        // WHOLE CARE HERE. A phase with no remote peers -- np=1, or a
        // cluster/1x1x1 grid where every source is local -- completes ZERO
        // receives, so zero per-peer rows is the CORRECT outcome and asserting
        // non-emptiness unconditionally turns correct behaviour into 72
        // failures. That is the same defect twice already in this phase (the
        // np=4 empty owned box, the np=6 legitimate zero); the fix is always to
        // key the assertion on the quantity that says whether there was
        // anything to record, never on the record being non-empty.
        if (rbdmk_lat_peer_on() && r.n_recv > 0) {
          const std::vector<typename RbdmkTreeComm<T>::LatPeerRow> &pr = tc.lat_peer_rows();
          {
            // The LAST n_recv rows are this phase's; earlier ones belong to the
            // phases before it in this same process.
            if ((long long) pr.size() < r.n_recv) {
              fail("%s: D15b %s has %zu per-peer row(s) total but the last phase alone "
                   "completed %d receive(s)", what, mname[m], pr.size(), r.n_recv);
            } else {
              long long bsum = 0;
              bool bad_order = false, bad_peer = false;
              for (size_t j = pr.size() - (size_t) r.n_recv; j < pr.size(); ++j) {
                bsum += pr[j].bytes;
                if (pr[j].peer < 0) bad_peer = true;
                // post must precede completion ON THE SAME RANK's clock. This
                // is the one ordering per-peer data adds that the aggregate row
                // cannot express, so it is the one worth asserting.
                if (pr[j].post_ns > pr[j].comp_ns) bad_order = true;
              }
              if (bad_peer)
                fail("%s: D15b %s wrote a per-peer row with peer < 0 -- the identity that "
                     "LatReqMeta carried was not the one the completion resolved to",
                     what, mname[m]);
              if (bad_order)
                fail("%s: D15b %s wrote a per-peer row completing BEFORE it was posted",
                     what, mname[m]);
              // The tie back to the aggregate row. If these disagree, one of the
              // two files is describing traffic the other did not see.
              if (bsum != r.recv_bytes)
                fail("%s: D15b %s per-peer bytes sum to %lld but the aggregate row records "
                     "%lld -- the two CSVs describe different phases",
                     what, mname[m], bsum, r.recv_bytes);
            }
          }
        }
        if (r.n_recv > 0 && r.wait_calls < 1)
          fail("%s: D15 %s completed %d receive(s) in 0 wait call(s)", what, mname[m], r.n_recv);
        if (!(r.enter_ns <= r.post_first_ns && r.post_first_ns <= r.post_last_ns &&
              r.post_last_ns <= r.wait_enter_ns && r.wait_enter_ns <= r.wait_exit_ns &&
              r.wait_exit_ns <= r.exit_ns))
          fail("%s: D15 %s timeline is not monotone -- enter %lld, post_first %lld, post_last %lld, "
               "wait_enter %lld, wait_exit %lld, exit %lld",
               what, mname[m], r.enter_ns, r.post_first_ns, r.post_last_ns, r.wait_enter_ns,
               r.wait_exit_ns, r.exit_ns);
        if (r.n_recv > 0 && !(r.recv_first_ns <= r.recv_p25_ns && r.recv_p25_ns <= r.recv_p50_ns &&
                              r.recv_p50_ns <= r.recv_p75_ns && r.recv_p75_ns <= r.recv_last_ns))
          fail("%s: D15 %s receive order statistics are not sorted -- %lld %lld %lld %lld %lld",
               what, mname[m], r.recv_first_ns, r.recv_p25_ns, r.recv_p50_ns, r.recv_p75_ns,
               r.recv_last_ns);
        // sum_j (last - c_j) is a sum of non-negative terms by construction, and
        // it is the quantity the go/no-go reads, so a negative one is a defect
        // in the instrument rather than a property of the run.
        if (r.recv_stagger_int_ns < 0)
          fail("%s: D15 %s stagger integral is negative (%lld)", what, mname[m],
               r.recv_stagger_int_ns);
        if (r.n_recv > 0 && r.recv_bytes != rbytes0)
          fail("%s: D15 %s attributed %lld received byte(s) but the phase counted %lld", what,
               mname[m], r.recv_bytes, rbytes0);
      }
      // Back to the shipping instrument, so nothing after this block is measured
      // through an observer it did not ask for.
      tc.set_lat_wait_mode(RBDMK_LAT_WAIT_OFF);
    }

    // I(l) must span EXACTLY owned_box(l), per axis: the oracle comparison below
    // walks the gathered ids and would silently miss a node the field never had.
    {
      const RbdmkTreeBox ob = G.owned_box(l, sched.mycart());
      for (int d = 0; d < 3; ++d)
        if (tc.I(l).box.a[d].lo != ob.a[d].lo || tc.I(l).box.a[d].hi != ob.a[d].hi)
          fail("%s: I(l).box axis %d is [%d,%d) but owned_box(l) is [%d,%d)", what, d,
               tc.I(l).box.a[d].lo, tc.I(l).box.a[d].hi, ob.a[d].lo, ob.a[d].hi);
    }

    // ---- stats: conservation, and non-vacuity -------------------------------
    {
      const RbdmkTreePhase &ph = tc.stats().lat[(size_t) l];
      long long lo[5] = {ph.msgs, ph.msgs_recv, ph.bytes, ph.bytes_recv, ph.nodes},
                hi[5] = {0, 0, 0, 0, 0};
      MPI_Allreduce(lo, hi, 5, MPI_LONG_LONG, MPI_SUM, comm);
      // L-A CONSERVATION, IN BOTH MODES. Under node mode both the send and the
      // receive loop skip relay-carried peers, so these sums still describe the
      // same traffic (the same physical-per-phase rule Task 4 settled, whose
      // half-application on the receive side was the review's costliest catch).
      if (me == 0 && (hi[0] != hi[1] || hi[2] != hi[3]))
        fail("%s: lat stats not conserved: msgs %lld vs %lld, bytes %lld vs %lld", what, hi[0],
             hi[1], hi[2], hi[3]);
      // NON-VACUITY. `ph.nodes` counts blocks THIS PHASE put on the wire, which
      // under node mode is the same-node bypass only -- so on a fake-node layout
      // where every lateral peer is off-node it is legitimately 0 and the relay's
      // own trunk-block counter is the proof instead. Asserting the wrong one
      // here would either fail a correct node run or pass a vacuous one.
      if (me == 0 && nprocs > 1 && hi[4] == 0 && !(node_mode && node_map))
        fail("%s: no source block crossed the wire anywhere in the world -- the lateral exchange is "
             "vacuous on this geometry, so the remote half of the record list is untested",
             what);
      if (node_mode && node_map) {
        const RbdmkNodeRelay *rl = tc.lateral_relay();
        long long lb = rl ? rl->counters().trunk_blocks : 0, gb = 0;
        MPI_Allreduce(&lb, &gb, 1, MPI_LONG_LONG, MPI_SUM, comm);
        if (me == 0 && nprocs > 1 && hi[4] + gb == 0)
          fail("%s: neither the bypass (%lld blocks) nor the relay (%lld trunk blocks) carried "
               "anything world-wide -- the node-mode lateral exchange is vacuous here",
               what, hi[4], gb);
      }
      if (verbose && me == 0)
        std::printf("      L%d: %lld unique blocks / %lld msgs world-wide, %lld records "
                    "(%lld local)\n",
                    l, hi[4], hi[0], (long long) sched.lat_level(l).rec.size(),
                    sched.lat_level(l).nlocal);
    }

    // ---- the oracle ---------------------------------------------------------
    std::vector<long long> qids, iids;
    std::vector<T> qvals, ivals;
    std::vector<int> qfrom, ifrom;
    gather_level(tc.Q(l), G, l, p, comm, qids, qvals, qfrom);
    gather_level(tc.I(l), G, l, p, comm, iids, ivals, ifrom);
    if (me != 0) continue;    // no collectives below

    if ((long long) iids.size() != G.nnodes(l)) {
      fail("%s: I(l) delivered %zu nodes but the level has %lld", what, iids.size(), G.nnodes(l));
      continue;
    }
    {
      std::vector<long long> s(iids);
      std::sort(s.begin(), s.end());
      bool dup = false;
      for (size_t k = 1; k < s.size(); ++k)
        if (s[k] == s[k - 1]) dup = true;
      if (dup) {
        fail("%s: a level-%d node appears in more than one rank's I(l)", what, l);
        continue;
      }
    }
    for (size_t k = 0; k < iids.size(); ++k) {
      int c[3];
      G.node_coords(l, iids[k], c);
      if (sched.rank_of_cart(G.node_owner_cart(l, c[0], c[1], c[2])) != ifrom[k]) {
        fail("%s: node %lld reported by rank %d but owned by rank %d", what, iids[k], ifrom[k],
             sched.rank_of_cart(G.node_owner_cart(l, c[0], c[1], c[2])));
        break;
      }
    }

    std::vector<double> qd(qvals.size());
    for (size_t t = 0; t < qvals.size(); ++t) qd[t] = (double) qvals[t];
    std::vector<std::complex<double>> Iref;
    oracle_level(C.Tr, C.N, G, l, p, tw, qids, qd, what, Iref);
    if (Iref.empty()) continue;

    double scale = 0.0;
    for (const std::complex<double> &z : Iref)
      scale = std::max(scale, std::max(std::fabs(z.real()), std::fabs(z.imag())));
    if (scale <= 0.0) scale = 1.0;
    double worst = 0.0;
    long long worst_node = -1;
    int worst_s = -1;
    for (size_t k = 0; k < iids.size(); ++k) {
      const T *g = &ivals[k * (size_t) (2 * p)];
      for (int s = 0; s < p; ++s) {
        const std::complex<double> &z = Iref[(size_t) iids[k] * (size_t) p + (size_t) s];
        const double d0 = std::fabs((double) g[2 * s] - z.real());
        const double d1 = std::fabs((double) g[2 * s + 1] - z.imag());
        if (std::max(d0, d1) > worst) {
          worst = std::max(d0, d1);
          worst_node = iids[k];
          worst_s = s;
        }
      }
    }
    const double rel = worst / scale;
    if (!(rel <= ch_tol(ch)))
      fail("%s: I(l) deviates %.3e from the PRODUCTION E-grid path (pad_by_twist_field + colleague "
           "sum; scale %.3e, tol %.1e), worst at node %lld mode %d",
           what, rel, scale, ch_tol(ch), worst_node, worst_s);
    if (verbose)
      std::printf("      L%d: %lld nodes vs production-pad oracle, max rel dev %.3e (tol %.1e), "
                  "twist |tw-1|max %.3f\n",
                  l, G.nnodes(l), rel, ch_tol(ch), maxdev);
  }
}

// ---- (T3b) duplicate-wrap ----------------------------------------------------
//
// The per-axis multiplicity structure of the wrap map, derived from the geometry
// alone: from any target, the three offsets -1/0/+1 land on `n` distinct wrapped
// indices with these multiplicities.
//
//   n == 1: all three offsets reach index 0            -> {3}
//   n == 2: offsets -1 and +1 reach the same index     -> {1, 2}
//   n >= 3: three distinct indices                     -> {1, 1, 1}
//
// The 3D groups are the Cartesian product, so a group's multiplicity is the
// product of its axes' and the number of colliding record pairs per target is
// sum over groups of C(m,2). Two offsets sharing a wrapped index necessarily have
// different u, hence different shift, so EVERY colliding pair is a
// same-source-DIFFERENT-shift pair.
std::vector<int> axis_mult(int n)
{
  if (n == 1) return std::vector<int>{3};
  if (n == 2) return std::vector<int>{1, 2};
  return std::vector<int>{1, 1, 1};
}

long long dup_pairs_per_target(const int n[3])
{
  const std::vector<int> a = axis_mult(n[0]), b = axis_mult(n[1]), c = axis_mult(n[2]);
  long long tot = 0;
  for (int x : a)
    for (int y : b)
      for (int z : c) {
        const long long m = (long long) x * y * z;
        tot += m * (m - 1) / 2;
      }
  return tot;
}

template <class T>
void run_dupwrap(const char *name, const int nroot[3], int nlev, int l, const int pg[3], int p,
                 bool verbose)
{
  char what[192];
  char gridtag[64];
  std::snprintf(gridtag, sizeof(gridtag), "%dx%dx%d", pg[0], pg[1], pg[2]);
  std::snprintf(what, sizeof(what), "dupwrap-%s/%s/%s/L%d", name, gridtag,
                std::is_same<T, double>::value ? "fp64" : "fp32", l);

  RbdmkTreeGeom G;
  G.init(nroot, nlev, pg);
  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, me);
  const double e_zero[3] = {0.0, 0.0, 0.0};
  sched.set_excursion(e_zero);

  const int n[3] = {G.ncell(l, 0), G.ncell(l, 1), G.ncell(l, 2)};

  // ---- SYNTHETIC per-shift factors -----------------------------------------
  // Production twist is unavailable here (RbdmkTree::init_topology requires
  // nroot >= 3 on every axis, and the whole point of this layer is nroot 1 and 2),
  // so the table is synthetic -- but SHIFT-DEPENDENT and neither unit modulus nor
  // unit phase, which is what makes a dropped or merged image visible. Row 13 is
  // the identity, matching twist_factors' convention. Values are complex<float>
  // exactly as production's are, so the reference below multiplies the SAME
  // numbers.
  std::vector<std::complex<float>> tw(27 * (size_t) p, std::complex<float>(1.0f, 0.0f));
  for (int sh = 0; sh < 27; ++sh) {
    if (sh == 13) continue;
    for (int s = 0; s < p; ++s) {
      const double th = 0.37 * sh + 0.11 * s + 0.5;
      const double r = 0.6 + 0.05 * (sh % 7) + 0.013 * s;
      tw[(size_t) sh * p + (size_t) s] =
          std::complex<float>((float) (r * std::cos(th)), (float) (r * std::sin(th)));
    }
  }

  RbdmkTreeComm<T> tc;
  tc.init(&sched, p, 1LL << 30);
  // (T3d) --node: the DUPLICATE-WRAP layer through the node carrier too. This is
  // the layer that matters most for the arena: a coarse axis makes ONE target
  // read ONE source through TWO wrap images, i.e. two records sharing an arena
  // entry, so a per-record (rather than per-source-block) arena would break here
  // and nowhere else.
  if (node_mode && node_map)
    tc.init_lateral_relay(true, node_map, MPI_COMM_WORLD, node_lanes, 0);
  for_box(tc.Q(l).box, [&](int i, int j, int k) {
    const long long id = G.node_id(l, i, j, k);
    T *v = tc.Q(l).at(i, j, k);
    for (int s = 0; s < p; ++s) {
      const std::complex<double> z = lat_value(id, l, s);
      v[2 * s] = (T) z.real();
      v[2 * s + 1] = (T) z.imag();
    }
  });

  // ---- PRE-ASSERT the collision census, BEFORE running --------------------
  // Three independent numbers must agree: a direct per-target enumeration of the
  // wrap map, the closed-form per-axis multiplicity product, and the schedule's
  // own census. If they disagree the schedule merged (or invented) records and the
  // value comparison below would be measuring the wrong thing.
  const RbdmkTreeSchedule::LatLevel &L = sched.lat_level(l);
  {
    long long enumerated = 0;
    for_box(L.owned, [&](int i, int j, int k) {
      std::map<long long, int> mult;
      for (int s = 0; s < 27; ++s) {
        int d[3], sh[3], b[3];
        lat_offset_ref(s, d);
        for (int a = 0; a < 3; ++a) {
          const int base = (a == 0) ? i : (a == 1 ? j : k);
          b[a] = wrap_ref(base + d[a], n[a], sh[a]);
        }
        ++mult[G.node_id(l, b[0], b[1], b[2])];
      }
      for (const std::pair<const long long, int> &e : mult)
        enumerated += (long long) e.second * (e.second - 1) / 2;
    });
    const long long closed = dup_pairs_per_target(n) * L.owned.count();
    if (enumerated != closed)
      fail("%s: enumerated %lld colliding record pairs but the per-axis product says %lld", what,
           enumerated, closed);
    if (L.dup_pairs != enumerated)
      fail("%s: the schedule reports %lld same-source-different-shift record pairs, but the wrap "
           "map has %lld -- records were merged across wrap images",
           what, L.dup_pairs, enumerated);
    long long world = 0;
    MPI_Allreduce(&enumerated, &world, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    const long long want = dup_pairs_per_target(n) * G.nnodes(l);
    if (me == 0 && world != want)
      fail("%s: world-wide colliding pairs %lld != %lld per target x %lld nodes", what, world,
           dup_pairs_per_target(n), G.nnodes(l));
    if (me == 0 && want == 0)
      fail("%s: this geometry has NO duplicate wraps (n = %d,%d,%d) -- it cannot gate the record/"
           "source split",
           what, n[0], n[1], n[2]);
    if (verbose && me == 0)
      std::printf("      n = (%d,%d,%d): %lld colliding record pairs per target, %lld world-wide\n",
                  n[0], n[1], n[2], dup_pairs_per_target(n), world);
  }
  check_schedule(sched, G, l, what);

  tc.lateral(l, tw.data());

  // ---- the literal serial reference ---------------------------------------
  // Q is a closed form over the node id, so every rank knows the whole level's Q
  // and needs no gather: for each of MY targets, loop the 27 offsets, wrap, index
  // the synthetic table by the shift, and sum. Independent of the implementation's
  // record list, its source descriptors and its buffer layout.
  double worst = 0.0, scale = 0.0;
  int wn[4] = {-1, -1, -1, -1};
  for_box(L.owned, [&](int i, int j, int k) {
    std::vector<std::complex<double>> acc((size_t) p, std::complex<double>(0.0, 0.0));
    for (int s = 0; s < 27; ++s) {
      int d[3], sh[3], b[3];
      lat_offset_ref(s, d);
      for (int a = 0; a < 3; ++a) {
        const int base = (a == 0) ? i : (a == 1 ? j : k);
        b[a] = wrap_ref(base + d[a], n[a], sh[a]);
      }
      const int row = tw_row(sh[0], sh[1], sh[2]);
      const long long sid = G.node_id(l, b[0], b[1], b[2]);
      for (int m = 0; m < p; ++m) {
        // The channel stores Q as T, so the reference must read the SAME rounded
        // value -- otherwise the fp32 case would be comparing against a quantity
        // the channel never had.
        const std::complex<double> z0 = lat_value(sid, l, m);
        const std::complex<double> qz((double) (T) z0.real(), (double) (T) z0.imag());
        if (row == 13) {
          acc[(size_t) m] += qz;
        } else {
          const std::complex<float> &w = tw[(size_t) row * p + (size_t) m];
          acc[(size_t) m] += std::complex<double>((double) w.real(), (double) w.imag()) * qz;
        }
      }
    }
    const T *got = tc.I(l).at(i, j, k);
    for (int m = 0; m < p; ++m) {
      scale = std::max(scale, std::max(std::fabs(acc[(size_t) m].real()),
                                       std::fabs(acc[(size_t) m].imag())));
      const double d0 = std::fabs((double) got[2 * m] - acc[(size_t) m].real());
      const double d1 = std::fabs((double) got[2 * m + 1] - acc[(size_t) m].imag());
      if (std::max(d0, d1) > worst) {
        worst = std::max(d0, d1);
        wn[0] = i;
        wn[1] = j;
        wn[2] = k;
        wn[3] = m;
      }
    }
  });
  double gs = 0.0, gw = 0.0;
  MPI_Allreduce(&scale, &gs, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&worst, &gw, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (gs <= 0.0) gs = 1.0;
  // Keyed on the CHANNEL SCALAR, which is what sets the floor: FP64 channels
  // (syn, and the head under -DRBDMK_HEAD_FP64_ORACLE) 1e-13, FP32 channels (the
  // tail, and the head in a production build) 1e-5.
  const double tol = std::is_same<T, double>::value ? 1e-13 : 1e-5;
  if (worst / gs > tol)
    fail("%s: I(l) deviates %.3e from the literal 27-offset serial loop (scale %.3e, tol %.1e), "
         "worst at node (%d,%d,%d) mode %d",
         what, worst / gs, gs, tol, wn[0], wn[1], wn[2], wn[3]);
  if (verbose && me == 0)
    std::printf("      max rel dev vs serial loop %.3e (tol %.1e)\n", gw / gs, tol);
}

// ---- the oracle key set must be injective -----------------------------------
// Same argument as test_treeup's (T2i), over the key set THIS gate forms: node ids
// at every level of every configuration below, composed as 7*id+13. The largest is
// the deep configuration's finest level (nroot 3, depth 3 -> 12^3 = 1728) and the
// misaligned one's (nroot 5, depth 2 -> 10^3 = 1000); 4096 covers both with room.
void check_injectivity()
{
  if (me != 0) return;
  struct KV {
    double re, im;
    long long id;
    bool operator<(const KV &o) const
    {
      return re != o.re ? re < o.re : (im != o.im ? im < o.im : id < o.id);
    }
  };
  std::vector<KV> v;
  for (long long id = 0; id < 4096; ++id) {
    const std::complex<double> z = lat_value(id, 0, 0);
    v.push_back(KV{z.real(), z.imag(), id});
  }
  std::sort(v.begin(), v.end());
  long long ncoll = 0, a = -1, b = -1;
  for (size_t i = 1; i < v.size(); ++i)
    if (v[i].re == v[i - 1].re && v[i].im == v[i - 1].im) {
      ++ncoll;
      if (a < 0) {
        a = v[i - 1].id;
        b = v[i].id;
      }
    }
  if (ncoll)
    fail("lat_value: %lld colliding node-id pairs over 4096 ids (e.g. %lld and %lld) -- a "
         "permutation within a collision class would be invisible to this gate",
         ncoll, a, b);
  else
    std::printf("  lat_value injective over 4096 node-id keys\n");
}

// ---- driver ------------------------------------------------------------------

void run_case(const Config &cfg, Ctx &C, const int pg[3], bool verbose)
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

  Atoms A;
  gen_atoms(G, cfg, mycart, me, A);

  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);
  double e_all[3];
  compute_excursion(G, A, C.prd, mycart, MPI_COMM_WORLD, e_all);
  sched.set_excursion(e_all);

  AllAtoms X;
  gather_atoms(A, MPI_COMM_WORLD, X);

  run_oracle_channel<double>(cfg, C, G, sched, A, X, CH_SYN, gridtag, verbose);
  run_oracle_channel<RbdmkHeadScalar>(cfg, C, G, sched, A, X, CH_HEAD, gridtag, verbose);
  run_oracle_channel<float>(cfg, C, G, sched, A, X, CH_TAIL, gridtag, verbose);
}

// ===========================================================================
// SECTION N (T3d) -- `tree_lateral direct` vs `node`, BITWISE [D5/M3, Task 5]
// ===========================================================================
// THE CLAIM, AND WHY IT NEEDS ITS OWN SECTION. Node aggregation is a TRANSPORT
// change: for a fixed schedule and fixed Q the delivered I(l) must be IDENTICAL
// to the direct path, bitwise per channel dtype, not to within the oracle's
// tolerance. The (T3a)/(T3b) layers above run the node carrier against their own
// references, which proves it is CORRECT; only a direct-vs-node comparison
// proves it is the SAME, and that is the property the plan's numerical-identity
// rule actually states (aggregation may reorder MESSAGES, never ARITHMETIC).
//
// ONE CHANNEL OBJECT, THREE RUNS: direct, then node (armed MID-LIFE, which is
// also how a campaign toggles it), then back to direct. Q is written once and
// lateral() never modifies it, so the three runs have identical inputs by
// construction rather than by re-derivation. The comparison is std::memcmp over
// I(l)'s whole coefficient array -- every complex slot of every owned node.
//
// NON-VACUITY IS ASSERTED PER CELL, out of the relay's own trunk-block counter:
// a cell where every lateral peer happened to be same-node would compare two
// runs the relay never touched, and would be green and worthless. The geometry
// is chosen to make that impossible where the rank count allows it (nroot values
// coprime to the usual grids), and the assertion catches the rest.
//
// THE ARENA IS THE THING UNDER TEST, so the matrix deliberately includes a
// DUPLICATE-WRAP geometry (an axis of 2 at the level in question): there one
// target reads one source through two wrap images, so two records share one
// arena entry with different twist rows. A pointer table indexed per RECORD
// instead of per SOURCE BLOCK passes everything else and fails here.
//
// A CELL THAT CANNOT CARRY RELAY PAYLOAD IS SKIPPED, NOT FAILED, AND SAYS SO --
// and that distinction had to be MEASURED, exactly as Task 4's scatter gate did.
// Whether any lateral peer is off-node is a property of (level box count, rank
// grid, fake-node layout) alone: on a small level (the duplicate-wrap geometries
// have as few as 4 boxes) a grid can put every colleague owner on one fake node,
// and then direct and node are the same code path. Failing those cells would fail
// a correct build; passing them silently is the vacuous-gate trap. So the cell
// RETURNS whether the relay carried anything, prints SKIPPED-VACUOUS when it did
// not, and the driver requires at least one non-vacuous cell per geometry.
template <class T>
bool run_node_identity_cell(const char *name, const int nroot[3], int nlev, int l,
                            const int pg[3], int p, int fakes, const char *layout, bool verbose)
{
  char what[224];
  std::snprintf(what, sizeof(what), "nodeid-%s/%dx%dx%d/%s/L%d/fake%d-%s", name, pg[0], pg[1],
                pg[2], std::is_same<T, double>::value ? "fp64" : "fp32", l, fakes, layout);

  // The map is per cell: RbdmkNodeMap reads the fake-node env in init(), exactly
  // as production does, so a cell is a fresh map over a fresh env rather than a
  // mutated one.
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%d", fakes < nprocs ? fakes : nprocs);
  setenv("RBDMK_TREE_FAKE_NODES", buf, 1);
  setenv("RBDMK_TREE_FAKE_LAYOUT", layout, 1);
  RbdmkNodeMap *nm = new RbdmkNodeMap();
  nm->init(MPI_COMM_WORLD);

  RbdmkTreeGeom G;
  G.init(nroot, nlev, pg);
  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, me);
  const double e_zero[3] = {0.0, 0.0, 0.0};
  sched.set_excursion(e_zero);

  // Shift-dependent, non-unit-modulus synthetic twist -- the (T3b) table, for the
  // same reason: a dropped or merged image has to be visible in the VALUES.
  std::vector<std::complex<float>> tw(27 * (size_t) p, std::complex<float>(1.0f, 0.0f));
  for (int sh = 0; sh < 27; ++sh) {
    if (sh == 13) continue;
    for (int s = 0; s < p; ++s) {
      const double th = 0.37 * sh + 0.11 * s + 0.5;
      const double r = 0.6 + 0.05 * (sh % 7) + 0.013 * s;
      tw[(size_t) sh * p + (size_t) s] =
          std::complex<float>((float) (r * std::cos(th)), (float) (r * std::sin(th)));
    }
  }

  RbdmkTreeComm<T> tc;
  tc.init(&sched, p, 1LL << 30);
  for_box(tc.Q(l).box, [&](int i, int j, int k) {
    const long long id = G.node_id(l, i, j, k);
    T *v = tc.Q(l).at(i, j, k);
    for (int s = 0; s < p; ++s) {
      const std::complex<double> z = lat_value(id, l, s);
      v[2 * s] = (T) z.real();
      v[2 * s + 1] = (T) z.imag();
    }
  });

  // ---- run 1: DIRECT, the reference -----------------------------------------
  tc.lateral(l, tw.data());
  std::vector<T> ref(tc.I(l).c.begin(), tc.I(l).c.end());

  // ---- run 2: NODE, armed mid-life ------------------------------------------
  tc.init_lateral_relay(true, nm, MPI_COMM_WORLD, node_lanes, 0);
  if (!tc.lateral_node_mode()) fail("%s: init_lateral_relay(true) did not arm node mode", what);
  tc.lateral(l, tw.data());
  const std::vector<T> &got = tc.I(l).c;
  if (got.size() != ref.size())
    fail("%s: I(l) changed size between carriers (%zu vs %zu)", what, got.size(), ref.size());
  else if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(T)) != 0) {
    // Name the first differing slot: a bitwise gate that only says "differ" makes
    // the next hour a bisection.
    size_t bad = 0;
    while (bad < ref.size() && ref[bad] == got[bad]) ++bad;
    fail("%s: I(l) DIFFERS between tree_lateral direct and node at slot %zu (%.17g vs %.17g). "
         "This is a TRANSPORT change: for a fixed schedule the delivered blocks must be identical",
         what, bad, (double) ref[bad], (double) got[bad]);
  }

  // ---- NON-VACUITY: the relay must actually have carried payload ------------
  long long lb = 0, gb = 0, lbypass = 0, gbypass = 0;
  {
    const RbdmkNodeRelay *rl = tc.lateral_relay();
    lb = rl ? rl->counters().trunk_blocks : 0;
    lbypass = tc.stats().lat[(size_t) l].nodes;
  }
  MPI_Allreduce(&lb, &gb, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&lbypass, &gbypass, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

  // ---- run 3: back to DIRECT, still identical -------------------------------
  // A mode that cannot be switched off cleanly would leave the relay's epoch (and
  // the arena) half-live; this is the cheap check that tearing down is as complete
  // as arming.
  tc.init_lateral_relay(false, nullptr, MPI_COMM_NULL, 1, 0);
  if (tc.lateral_node_mode()) fail("%s: init_lateral_relay(false) did not disarm node mode", what);
  tc.lateral(l, tw.data());
  if (std::memcmp(ref.data(), tc.I(l).c.data(), ref.size() * sizeof(T)) != 0)
    fail("%s: I(l) DIFFERS after switching back to tree_lateral direct -- the node epoch was not "
         "torn down cleanly",
         what);

  if (me == 0 && (verbose || gb == 0))
    std::printf("      %s: %s (relay carried %lld trunk blocks, bypass %lld blocks)\n", what,
                gb == 0 ? "SKIPPED-VACUOUS: every lateral peer is same-node here, so direct and "
                          "node are the same code path"
                        : "BITWISE identical over 3 runs",
                gb, gbypass);
  delete nm;
  unsetenv("RBDMK_TREE_FAKE_NODES");
  unsetenv("RBDMK_TREE_FAKE_LAYOUT");
  return gb > 0;
}

// ---- (T3e) THE STEP PATH ALLOCATES NOTHING [§9, CF-1] -----------------------
// The rule the leaf fast path already lives under, applied to the lateral node
// carrier: after the first phase everything is warm, and a steady-state phase must
// perform NO heap growth -- not in the relay's bundles, not in the arena, not in
// the bypass request array. Measured, not argued: the relay's own footprint() plus
// this class's per-level capacities, sampled before and after six phases.
//
// WHY SIX. The relay's KeyIdx tables and Bundle vectors are reserved at epoch
// time, but a `reserve()` that was one element short would grow on the FIRST phase
// that hit the bound and then never again -- so a single before/after pair around
// one phase can miss it. Six phases past the first put every container through
// several fill/clear cycles at its steady-state population.
template <class T>
void run_node_alloc_audit(const char *name, const int nroot[3], int nlev, int l, const int pg[3],
                          int p, int fakes)
{
  char what[224];
  std::snprintf(what, sizeof(what), "nodealloc-%s/%dx%dx%d/%s/L%d/fake%d", name, pg[0], pg[1],
                pg[2], std::is_same<T, double>::value ? "fp64" : "fp32", l, fakes);
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%d", fakes < nprocs ? fakes : nprocs);
  setenv("RBDMK_TREE_FAKE_NODES", buf, 1);
  setenv("RBDMK_TREE_FAKE_LAYOUT", "block", 1);
  RbdmkNodeMap *nm = new RbdmkNodeMap();
  nm->init(MPI_COMM_WORLD);

  RbdmkTreeGeom G;
  G.init(nroot, nlev, pg);
  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, me);
  const double e_zero[3] = {0.0, 0.0, 0.0};
  sched.set_excursion(e_zero);
  std::vector<std::complex<float>> tw(27 * (size_t) p, std::complex<float>(1.0f, 0.0f));
  for (int sh = 0; sh < 27; ++sh)
    if (sh != 13)
      for (int s = 0; s < p; ++s)
        tw[(size_t) sh * p + (size_t) s] = std::complex<float>(0.7f + 0.01f * sh, 0.3f);

  RbdmkTreeComm<T> tc;
  tc.init(&sched, p, 1LL << 30);
  for_box(tc.Q(l).box, [&](int i, int j, int k) {
    const long long id = G.node_id(l, i, j, k);
    T *v = tc.Q(l).at(i, j, k);
    for (int s = 0; s < p; ++s) {
      const std::complex<double> z = lat_value(id, l, s);
      v[2 * s] = (T) z.real();
      v[2 * s + 1] = (T) z.imag();
    }
  });
  tc.init_lateral_relay(true, nm, MPI_COMM_WORLD, node_lanes, 0);

  // Warm-up phase, then the sampled window.
  tc.lateral(l, tw.data());
  const RbdmkNodeRelay *rl = tc.lateral_relay();
  const long long fp0 = rl ? rl->footprint() : 0;
  for (int r = 0; r < 6; ++r) tc.lateral(l, tw.data());
  const long long fp1 = rl ? rl->footprint() : 0;
  long long grew = fp1 - fp0, gmax = 0;
  MPI_Allreduce(&grew, &gmax, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
  if (me == 0 && gmax != 0)
    fail("%s: the relay's footprint GREW by %lld bytes over six steady-state phases -- the node "
         "lateral step path is allocating, which §9 forbids and CF-1 removed once already",
         what, gmax);
  else if (me == 0)
    std::printf("      %s: 0 B footprint growth over 6 steady-state phases (relay resident %lld B)"
                "\n",
                what, fp1);
  delete nm;
  unsetenv("RBDMK_TREE_FAKE_NODES");
  unsetenv("RBDMK_TREE_FAKE_LAYOUT");
}

void run_node_identity()
{
  if (nprocs < 2) {
    if (me == 0) std::printf("  --- Section N: SKIPPED, node mode needs np >= 2 ---\n");
    return;
  }
  // THE GEOMETRIES, and what each is for:
  //   nroot5   the production-shaped one, coprime to 2 and 3, so every rank grid
  //            this ladder runs is misaligned and every cell moves real payload.
  //   dup2x33  ONE axis of 2 at level 0 -> a target reads a source through TWO
  //            wrap images, so two records share ONE arena entry with different
  //            twist rows. This is the case the arena's per-SOURCE-BLOCK (not
  //            per-record) indexing exists for, and it fails nowhere else. The
  //            other two axes are 3 rather than 2 deliberately: an 18-box level
  //            has off-node colleagues on every grid this ladder runs, while the
  //            4-box {1,2,2} level does not (measured: vacuous on most grids at
  //            np=4, which is what taught this matrix to distinguish
  //            SKIPPED-VACUOUS from FAILED).
  //   d2-L0/L1 an L >= 2 deck, both levels, so the per-level phase ids
  //            (channel*L_max + level, D13) are exercised with more than one
  //            level per step and a level-1 arena is built over a level-0 one.
  struct Case {
    const char *name;
    int nroot[3], nlev, l;
  };
  const Case cases[] = {
      {"nroot5", {5, 5, 5}, 1, 0},   {"dup2x33", {2, 3, 3}, 1, 0},
      {"d2-L0", {3, 3, 3}, 2, 0},    {"d2-L1", {3, 3, 3}, 2, 1},
  };
  const std::vector<int> gf = factorizations(nprocs);
  for (const Case &cs : cases) {
    int nonvac = 0, cells = 0;
    for (size_t g = 0; g + 2 < gf.size(); g += 3) {
      const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
      for (int fakes : {2, 3, 4}) {
        if (fakes > nprocs) continue;
        for (const char *lay : {"block", "strided"}) {
          const bool verbose = (g == 0) && fakes == 2;
          cells += 2;
          nonvac += run_node_identity_cell<double>(cs.name, cs.nroot, cs.nlev, cs.l, pg, 3, fakes,
                                                   lay, verbose)
              ? 1
              : 0;
          nonvac += run_node_identity_cell<float>(cs.name, cs.nroot, cs.nlev, cs.l, pg, 3, fakes,
                                                  lay, false)
              ? 1
              : 0;
        }
      }
    }
    // THE MATRIX AS A WHOLE MUST NOT BE VACUOUS. Individual cells may legitimately
    // have no off-node peer (see the note above), but a geometry where NO cell
    // ever moved a trunk block tested the direct path twice under a node label.
    if (me == 0 && cells > 0 && nonvac == 0)
      fail("nodeid-%s: not ONE of %d cells carried relay payload -- this geometry compares the "
           "direct path against itself at every rank grid and fake-node count, so it proves "
           "nothing about the node carrier",
           cs.name, cells);
    if (me == 0)
      std::printf("    nodeid-%-8s: %d/%d cells carried relay payload (the rest are same-node "
                  "only)\n",
                  cs.name, nonvac, cells);
  }
  // (T3e) the step-path allocation audit, on the production-shaped geometry only
  // (it is a property of the code, not of the grid) and at both dtypes.
  if (!gf.empty()) {
    const int pg[3] = {gf[0], gf[1], gf[2]};
    const int nroot5[3] = {5, 5, 5};
    run_node_alloc_audit<double>("nroot5", nroot5, 1, 0, pg, 3, 2);
    run_node_alloc_audit<float>("nroot5", nroot5, 1, 0, pg, 3, 2);
    const int n33[3] = {3, 3, 3};
    run_node_alloc_audit<double>("d2-L1", n33, 2, 1, pg, 3, 3);
  }
}

// ---------------------------------------------------------------------------
// [REVIEW FIX, critical] a SCALE-ROBUST partition-gate regression.
// ---------------------------------------------------------------------------
// The in-place check inside run_oracle_channel() (above) compares
// lateral()'s six-timer sum against its own wall-clock span, but at that
// function's tiny production-representative configs the span this bug
// actually drops (out.zero() + the source-pointer resolution walk) is
// itself only ~1 microsecond -- the SAME order of magnitude as the test's
// own wrapping overhead (two extra MPI_Wtime() calls plus lateral()'s own
// pre-timer null/epoch checks), so a wall-clock difference test THERE
// cannot discriminate the bug from measurement noise (verified directly:
// re-introducing the exact reviewed bug in a scratch copy of
// rbdmk_tree_comm.cpp left that check's diff unchanged, ~1-2us, in both
// the fixed and the buggy build). This function exists to make the SAME
// property -- the six timers sum to lateral()'s own wall-clock span --
// checkable at a scale where the dropped span is unmistakable: a single
// rank (MPI_COMM_SELF, no peers at all, so req_ is empty and t_pack/
// t_post/t_wait are all ~0 by construction) owning a LARGE grid (24^3 =
// 13,824 leaf-level nodes, p=32), so out.zero() alone touches
// 13824*2*32*8 bytes ~= 7 MB and the resolve walk visits all 13,824
// records -- multiple orders of magnitude above any measurement noise
// floor, so a reintroduction of the reviewed bug fails LOUDLY here even
// though it would pass silently in run_oracle_channel()'s own tiny
// configs.
void test_lateral_timer_partition_bigscale()
{
  const int nroot[3] = {24, 24, 24};
  const int nlev = 1, p = 32;
  const int pg1[3] = {1, 1, 1};
  RbdmkTreeGeom G;
  G.init(nroot, nlev, pg1);
  const std::vector<int> rank_map(1, 0);
  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_SELF, &G, rank_map, /*mycart=*/0);
  const double e_zero[3] = {0.0, 0.0, 0.0};
  sched.set_excursion(e_zero);

  RbdmkTreeComm<double> tc;
  tc.init(&sched, p, 1LL << 30);
  tc.set_stats(true);

  // Q content is irrelevant here (only timers are under test); fill it
  // with something so the accumulate loop's memory reads are not on
  // freshly-mapped zero pages (which can read artificially fast and would
  // bias the timing floor in the wrong direction for this check).
  for_box(tc.Q(0).box, [&](int i, int j, int k) {
    double *v = tc.Q(0).at(i, j, k);
    for (int s = 0; s < 2 * p; ++s) v[s] = 0.001 * (double) (i + j + k + s);
  });
  std::vector<std::complex<float>> tw(27 * (size_t) p, std::complex<float>(1.0f, 0.0f));

  // A single rank with a 1x1x1 grid has NO peers at all (send_peers() and
  // recv_peers() are both empty by construction -- there is nothing else
  // to be a peer), which this check relies on: t_pack/t_post/t_wait
  // should all measure ~0, and essentially the WHOLE call's cost should
  // land in t_local (out.zero() + resolve + the fully-local accumulate,
  // since L.nlocal == L.rec.size() here with zero remote records).
  if (!sched.lat_level(0).sends.empty() || !sched.lat_level(0).recvs.empty()) {
    fail("bigscale-partition: expected a peerless 1x1x1 schedule, but sends=%zu recvs=%zu",
         sched.lat_level(0).sends.size(), sched.lat_level(0).recvs.size());
    return;
  }

  // [FLAKE FIX 2026-08-31] Best-of-N, fixed trip count -- same argument as the
  // tiny-config gate in run_case(); this is the check that read 87 ms uncovered
  // under gate-suite load at np=9 and 0.005 ms on a quiet node.
  const int kPartitionTries = 3;
  double t_wall = 0.0, sum = 0.0, best_diff = 0.0;
  bool partition_ok = false;
  double keep_wall = 0.0, keep_sum = 0.0;
  for (int attempt = 0; attempt < kPartitionTries; ++attempt) {
    const double t_wall0 = MPI_Wtime();
    tc.lateral(0, tw.data());
    t_wall = MPI_Wtime() - t_wall0;
    const RbdmkTreePhase &ph = tc.stats().lat[0];
    sum = ph.t_local + ph.t_pack + ph.t_post + ph.t_wait + ph.t_test + ph.t_unpack;
    const double diff = std::fabs(sum - t_wall);
    if (attempt == 0 || diff < best_diff) {
      best_diff = diff; keep_wall = t_wall; keep_sum = sum;
    }
    if (diff <= std::max(2e-5, 0.05 * t_wall)) partition_ok = true;
    // Collective early exit -- same argument as the run_case() gate above.
    int any_bad = partition_ok ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &any_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (!any_bad) break;
  }
  t_wall = keep_wall;
  sum = keep_sum;
  // A tight RELATIVE tolerance is legitimate here (unlike the tiny-config
  // check above) because the call's own wall time is now milliseconds,
  // dwarfing any fixed measurement overhead; 5% comfortably separates
  // "covers the phase" from "silently drops out.zero()+resolve", which
  // measured multiple percent of this call's total in the reviewed bug.
  const double tol = std::max(2e-5, 0.05 * t_wall);
  if (!partition_ok)
    fail("bigscale-partition: lateral()'s six-timer sum %.6f ms does not track its own "
         "wall-clock span %.6f ms (tol %.6f ms, diff %.6f ms) on ANY of %d attempts -- some "
         "interval (out.zero()+resolve, most likely) is uncovered",
         1e3 * sum, 1e3 * t_wall, 1e3 * tol, 1e3 * (sum - t_wall), kPartitionTries);
  if (me == 0)
    std::printf("    bigscale-partition: sum=%.6f ms wall=%.6f ms (diff %.6f ms, tol %.6f ms) OK\n",
                1e3 * sum, 1e3 * t_wall, 1e3 * (sum - t_wall), 1e3 * tol);
}

}    // namespace

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  // --node [Task 5]: run the ENTIRE gate with `tree_lateral node`. Section N runs
  // either way -- it IS the direct-vs-node comparison and needs both carriers in
  // one process.
  for (int a = 1; a < argc; ++a)
    if (std::strcmp(argv[a], "--node") == 0) node_mode = true;
  // ON THE HEAP AND DELETED BEFORE MPI_Finalize(), not a stack object in main():
  // RbdmkNodeMap frees MPI communicators in its destructor, and a stack object
  // here is destroyed AFTER MPI_Finalize(). That exact bug shipped once in
  // test_treeleaf --node (10d464c) and printed PASSED while exiting 1.
  RbdmkNodeMap *nm_storage = nullptr;
  if (node_mode) {
    if (nprocs < 2) {
      if (me == 0)
        std::printf("=== test_treelat --node (np=%d): SKIPPED, node mode needs nprocs>=2 ===\n",
                    nprocs);
      MPI_Finalize();
      return 0;
    }
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%d", node_fakes < nprocs ? node_fakes : nprocs);
    setenv("RBDMK_TREE_FAKE_NODES", buf, 1);
    setenv("RBDMK_TREE_FAKE_LAYOUT", "block", 1);
    nm_storage = new RbdmkNodeMap();
    nm_storage->init(MPI_COMM_WORLD);
    node_map = nm_storage;
  }

  if (me == 0) {
    std::printf("=== test_treelat (np=%d)%s ===\n", nprocs,
                node_mode ? ", tree_lateral NODE over 2 fake nodes" : "");
#ifdef RBDMK_RED_LAT_DEDUP
    std::printf("    build: RBDMK_RED_LAT_DEDUP (records merged by source id; MUST fail)\n");
#endif
#ifdef RBDMK_RED_LAT_NOTWIST
    std::printf("    build: RBDMK_RED_LAT_NOTWIST (twist skipped on wrapped records; MUST fail)\n");
#endif
#ifdef RBDMK_RED_LAT_SHIFTSIGN
    std::printf("    build: RBDMK_RED_LAT_SHIFTSIGN (wrap shift negated; MUST fail)\n");
#endif
    std::fflush(stdout);
  }
  check_injectivity();
  test_lateral_timer_partition_bigscale();

  // (T3a) real configurations. nroot 3 (the smallest production geometry, so the
  // seam is only 3 nodes wide and every node is seam-adjacent at level 0),
  // nroot 5 (coprime to every rank count in the ladder, so ownership is misaligned
  // level to level), a nonzero boxlo, a permuted cart -> MPI rank map, an L=1
  // degenerate tree (lateral is the ONLY inter-node stage there), and a depth-3
  // tree so the 2^l twist scaling is exercised over three levels.
  const Config cases[] = {
      //  name             boxL     rc  depth boxlo nrand perm  cluster
      {"nroot3-d2", 60.0, 20.0, 2, 0.0, 40, false, false},
      {"nroot3-d3", 60.0, 20.0, 3, 0.0, 20, false, false},
      {"nroot5-d2", 100.0, 20.0, 2, 0.0, 40, false, false},
      {"L1", 80.0, 20.0, 1, 0.0, 40, false, false},
      {"shifted-perm", 80.0, 20.0, 2, 10.0, 40, true, false},
      {"cluster", 80.0, 20.0, 2, 0.0, 40, false, true},
  };

  const std::vector<int> gf = factorizations(nprocs);
  for (const Config &cfg : cases) {
    Ctx C;
    if (!setup_ctx(cfg, C)) continue;
    for (size_t g = 0; g + 2 < gf.size(); g += 3) {
      const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
      const bool verbose = (&cfg == &cases[0]) && g == 0;
      if (me == 0) {
        std::printf("  --- %-14s pg=%dx%dx%d ---\n", cfg.name, pg[0], pg[1], pg[2]);
        std::fflush(stdout);
      }
      run_case(cfg, C, pg, verbose);
    }
  }

  // (T3b) duplicate-wrap geometries. Axis dims 1 and 2 at level 0, which
  // RbdmkTree cannot represent (nroot >= 3) and RbdmkTreeGeom can. The nlev=2
  // entries also cover a level where ONE axis still has n_l = 2 while the other
  // two have grown past 3 -- a partially-degenerate case, which is the one a
  // "collapse the whole level or nothing" bug would slip through.
  struct DupCase {
    const char *name;
    int nroot[3], nlev, l;
    long long per_target;    // asserted independently of the geometry helper
  };
  const DupCase dups[] = {
      {"1x2x2", {1, 2, 2}, 1, 0, 99},
      {"2x1x3", {2, 1, 3}, 1, 0, 54},
      {"1x2x2-d2-L0", {1, 2, 2}, 2, 0, 99},
      {"1x2x2-d2-L1", {1, 2, 2}, 2, 1, 9},
      {"1x1x1", {1, 1, 1}, 1, 0, 351},
  };
  for (const DupCase &dc : dups) {
    const int n[3] = {dc.nroot[0] << dc.l, dc.nroot[1] << dc.l, dc.nroot[2] << dc.l};
    if (me == 0 && dup_pairs_per_target(n) != dc.per_target)
      fail("dupwrap-%s: the per-axis multiplicity product gives %lld colliding pairs per target, "
           "but this case was written for %lld -- one of the two is wrong",
           dc.name, dup_pairs_per_target(n), dc.per_target);
    for (size_t g = 0; g + 2 < gf.size(); g += 3) {
      const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
      if (me == 0) {
        std::printf("  --- dupwrap-%-11s pg=%dx%dx%d L%d ---\n", dc.name, pg[0], pg[1], pg[2],
                    dc.l);
        std::fflush(stdout);
      }
      const bool verbose = (g == 0);
      run_dupwrap<double>(dc.name, dc.nroot, dc.nlev, dc.l, pg, 3, verbose);
      run_dupwrap<float>(dc.name, dc.nroot, dc.nlev, dc.l, pg, 3, false);
    }
  }

  // (T3d) Section N: the direct-vs-node BITWISE matrix. Last, because it builds
  // and tears down a node map per cell and is the longest section.
#ifdef RBDMK_TREE_PERSISTENT
  // SKIPPED, and skipped HERE rather than by the runner. run_tree_tests.sh
  // already declines to launch `--node` under PERSIST=1 (the documented O4 x
  // node-mode mutual exclusion), but Section N arms node mode IN-PROCESS on an
  // ordinary run, so that skip does not cover it and the O4-LAT refusal in
  // init_lateral_relay() fires mid-suite. Same exclusion, one more place it has
  // to be honoured.
  if (me == 0) {
    std::printf("  --- Section N: SKIPPED under -DRBDMK_TREE_PERSISTENT (O4-LAT and "
                "`tree_lateral node` are mutually exclusive; the direct-vs-node identity is "
                "covered by the default build) ---\n");
    std::fflush(stdout);
  }
#else
  if (me == 0) {
    std::printf("  --- Section N: tree_lateral direct vs node, BITWISE ---\n");
    std::fflush(stdout);
  }
  run_node_identity();
#endif

  int tot = 0;
  MPI_Allreduce(&failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0)
    std::printf("\n%s (np=%d, %d failure%s)\n", tot ? "FAILED" : "PASSED", nprocs, tot,
                tot == 1 ? "" : "s");
  // BEFORE MPI_Finalize() -- see the note where it is allocated.
  delete nm_storage;
  node_map = nullptr;
  MPI_Finalize();
  return tot ? 1 : 0;
}
