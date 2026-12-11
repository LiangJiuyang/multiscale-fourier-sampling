// Gate T5 for Task 6 of the tree-based near-field MPI backend
// (specs/2026-08-07-tree-nearfield-mpi): THE WHOLE PIPELINE, end to end, against
// the PRODUCTION SERIAL EVALUATORS.
//
// ---------------------------------------------------------------------------
// WHAT IS UNDER TEST
// ---------------------------------------------------------------------------
//
// Tasks 1-5 each gated one stage against its own reference. This gate runs them
// all, in the order RBDMK::compute() runs them,
//
//     inject_tail / inject_head
//       -> reduce_leaves -> upward
//       -> for every level: twist_factors + lateral
//       -> downward -> scatter_leaves
//       -> eval_from_incoming
//
// and compares the RESULT -- per-atom potential, per-atom force, and the energy
// 1/2 sum_i q_i Phi_i -- against what the PRODUCTION SERIAL EVALUATORS
// (RbdmkNear::eval_level_fast for the head, RbdmkNear::accumulate for the tail,
// use_twist=true, xchg=nullptr) produce for the SAME global atom set and the
// SAME batch on rank 0. That is the only comparison that can fail for a reason
// none of the per-stage gates can see: a stage that is individually correct but
// wired to the wrong neighbour, a channel evaluated with the other channel's
// batch, an atom whose leaf was never delivered.
//
// THE SERIAL SIDE IS THE WHOLE WORLD, NOT RANK 0'S ATOMS. Every rank's atoms are
// gathered and the reference is evaluated over the union, because the near field
// of an atom depends on every charge in its colleague boxes -- comparing a rank's
// atoms against a serial run of only that rank's atoms would compare two
// different physical systems and pass only when the decomposition happened not
// to matter.
//
// ---------------------------------------------------------------------------
// FOUR LAYERS
// ---------------------------------------------------------------------------
//
// (T5a) INTERMEDIATE Q_l -- vs a LITERAL sum_{i in B} q_i exp(-i kappa_l . x_i)
//   built with std::polar in FP64 over the gathered world atoms. Shares nothing
//   with the injector or the upward pass but the coordinates.
//
// (T5b) INTERMEDIATE I_l -- vs the TASK-4 PRODUCTION-PAD ORACLE: the gathered
//   Q_l is scattered onto production's padded E-grid, production's own
//   RbdmkNear::pad_by_twist_field fills the pad, and RbdmkTree::colleagues is
//   summed over it. Oracle and implementation share only the twist TABLE; the
//   "which wrapped colleague gets which twist row" mapping is derived
//   independently on the two sides.
//
// (T5c) INTERMEDIATE leaf J -- vs a LITERAL SERIAL DOWNWARD: block j of the
//   leaf-level J must be, BITWISE, the gathered I_j of the leaf's level-j
//   ancestor (anc_j = leaf >> (lv-j) per axis). Downward only copies, so a
//   tolerance here would hide a permuted block.
//
// (T5d) THE RESULT -- energy, per-atom potential and per-atom force against the
//   production serial evaluators, matched BY GLOBAL ATOM TAG so the comparison
//   does not depend on which rank ended up with which atom. Plus
//   last_eval_visits() == nlocal on every rank (section 8): an atom whose leaf
//   never came back is silently zero in the force otherwise.
//
// ---------------------------------------------------------------------------
// TOLERANCES, AND WHERE THEY COME FROM
// ---------------------------------------------------------------------------
//
// The head channel is FP64 end to end (FP64 injection, FP64 wire, FP64 target
// algebra), so the only thing between it and the serial evaluator is summation
// ORDER: 1e-12 is a structural tolerance, and Task 1 measured 1.6e-16..1.2e-14
// on the same comparison serially.
//
// The tail channel stores its box coefficients and its target-phase chain in
// FP32 -- deliberately, it is the hot array -- so reordering the sum moves the
// answer at the 1e-7 level and no amount of correctness will make it smaller.
//
// THE GATE IS 2x THE MEASURED MULTI-RANK WORST, which is the quantity this file
// actually gates -- not Task 1's serial number. Measured over the whole
// configuration matrix and the whole np ladder (1 3 4 6 7 9 12 27): 4.232e-07,
// at np=6 on L1/1x6x1/both. Twice that, rounded up, is 1e-6.
//
// Task 1's serial FP32 loopback floor (7.42e-08, gate (c) of
// .superpowers/sdd/2026-08-07-tree-nearfield-mpi/task-1-report.md) is printed in
// the banner for reference and is deliberately NOT the derivation. It is 5.7x
// smaller because it contains no decomposition: splitting the leaf sum n ways
// reassociates an FP32 accumulation that a serial run does in one order. A gate
// derived from it would be a gate on a different experiment -- and an earlier
// version of this file did exactly that, claiming "~7x headroom" for a constant
// that in fact had 1.18x.
//
// Nothing here is fitted to an observed value in the sense that matters: the
// rule (2x the measured worst) is stated before the number, the number is a
// named constant, and every run reprints the maximum it saw so the headroom can
// be re-read from a log instead of re-derived.
//
// ---------------------------------------------------------------------------
// CONFIGURATIONS
// ---------------------------------------------------------------------------
//
// L=1 (the degenerate tree: leaf level IS level 0, no upward and no downward
// edge) and L=3 (three near levels, so the multichannel carry, the per-level
// lateral and the ancestor concatenation all have something to do), plus an
// L=2 case with a NONZERO BOXLO and a PERMUTED cart -> MPI rank map. Every
// ordered factorization of the world size is run; np 1 3 4 6 7 9 12 27 covers
// aligned grids, prime grids (a single split axis), and P > n on an axis.
//
// Channel mixes: tail-only, head-only, and both. "Both" is not redundant -- the
// two channels share the tag space on one communicator, so it is the only mix
// that exercises the ordering constraint RbdmkTreeComm documents (every rank
// must invoke the channels in the same order within a step).
//
// THE EXCURSION MARCH (added 2026-08-08 as the margin march, D1; migrated to
// the O1 tight regions 2026-08-09). Every (config, grid) above also runs
// run_excursion_march(), which marches set_excursion() from the excursion the
// atoms require up past the whole-box case, re-creating both channels on every
// rebuild, and requires the delivered per-atom result to be BITWISE invariant.
// The layers above set ONE excursion and never move it, so without this the
// rebuild path -- the only dynamic input the schedule has -- was reachable only
// from a full LAMMPS run. See the block comment above run_excursion_march.

#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include "rbdmk_tree_comm.h"
#include "rbdmk_treegeom.h"
#include "tree_test_util.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

using namespace LAMMPS_NS;
using namespace tree_test;

namespace {

// ---- the gate constants ------------------------------------------------------
// See the tolerance section in this file's header. kFloatFloorT1 is REPORTED,
// not asserted: it is the serial FP32 loopback deviation Task 1 measured, kept
// here so the gate's headroom is visible next to the gate.
const double kFloatFloorT1 = 7.42e-08;
// 2x the measured multi-rank worst, rounded up.
//
// RE-DERIVED FOR THE FP32-UNIFORM HEAD (2026-08-10). The head channel is FP32 in
// a production build, so a HEAD-ONLY mix is an FP32-class case and now lands in
// this tracker instead of the FP64 one. Re-measured over the full np ladder
// (1 3 4 6 7 9 12 27): worst 4.319e-07, against 4.232e-07 with an FP64 head --
// i.e. the class barely moved, because these result gates are dominated by the
// FP32 tail either way. 2x is 8.6e-7, so the EXISTING 1e-6 gate still covers it
// and is NOT loosened; only the recorded measurement is updated.
// Under -DRBDMK_HEAD_FP64_ORACLE the numbers are the pre-conversion ones.
#ifdef RBDMK_HEAD_FP64_ORACLE
const double kFloatMeasuredWorst = 4.232e-07;
#else
const double kFloatMeasuredWorst = 4.319e-07;
#endif
const double kFloatGate = 1e-6;
const double kDoubleGate = 1e-12;
// Structural tolerance for the FP64 intermediate comparisons (Q_l against a
// literal std::polar sum): pure reassociation of a sum of |world| terms.
const double kDoubleStructural = 1e-13;
// The FP32 intermediates carry the injector's squaring chain, which Task 1
// measured at 3.4e-7 relative at l=2 (it doubles per level).
const double kFloatStructural = 1e-5;

// Worst measured deviations over the whole run, printed at the end.
struct Worst {
  double v = 0.0;
  char where[288] = {0};
  void note(double x, const char *w)
  {
    if (x > v) {
      v = x;
      std::snprintf(where, sizeof(where), "%s", w);
    }
  }
};
Worst w_f_result, w_d_result, w_f_inter, w_d_inter;

// Aggregate drop census, printed UNCONDITIONALLY in the summary. Reporting it only for the
// verbose first configuration meant five of six configurations excluded atoms with no line in
// the log saying so -- which is the same thing as not reporting it.
long long g_dropped = 0, g_compared = 0, g_cases_with_drops = 0;

enum Mix { MIX_TAIL, MIX_HEAD, MIX_BOTH };
const char *mix_name(Mix m)
{
  return m == MIX_TAIL ? "tail" : (m == MIX_HEAD ? "head" : "both");
}

template <class F> void for_box(const RbdmkTreeBox &b, F f)
{
  for (int i = b.a[0].lo; i < b.a[0].hi; ++i)
    for (int j = b.a[1].lo; j < b.a[1].hi; ++j)
      for (int k = b.a[2].lo; k < b.a[2].hi; ++k) f(i, j, k);
}

// ---- E-grid field for the (T5b) production oracle ---------------------------
// The storage-agnostic interface pad_by_twist_field works through, backed by a
// dense DOUBLE array over the padded E-grid -- double for BOTH channels, so the
// FP32 channel's tolerance measures the CHANNEL's rounding and not the
// reference's. Same shape as test_treelat.cpp's; kept local because a gate's
// reference must not be shared with another gate's, or the two drift together.
struct EGridField : RbdmkBoxField {
  std::vector<double> v;
  std::vector<unsigned char> occ;
  std::vector<long> touched;
  int p;

  EGridField(long nbox, int p_) :
      v((size_t) nbox * 2 * (size_t) p_, 0.0), occ((size_t) nbox, 0), p(p_)
  {
  }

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

// ---- gathering ---------------------------------------------------------------

// Every rank's owned level-l field, as (node id, 2*width scalars) pairs, on
// rank 0. width comes from the FIELD, because Q/I are p wide and J is (l+1)*p.
template <class T>
void gather_field(const RbdmkNodeFieldT<T> &F, const RbdmkTreeGeom &G, int l, MPI_Comm comm,
                  std::vector<long long> &ids, std::vector<double> &vals, std::vector<int> &from)
{
  const int wsc = 2 * F.width;
  std::vector<long long> myids;
  std::vector<double> myvals;
  for_box(F.box, [&](int i, int j, int k) {
    myids.push_back(G.node_id(l, i, j, k));
    const T *v = F.at(i, j, k);
    for (int s = 0; s < wsc; ++s) myvals.push_back((double) v[s]);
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
  vals.assign((size_t) std::max(tot, 1) * (size_t) std::max(wsc, 1), 0.0);
  from.assign((size_t) std::max(tot, 1), -1);
  MPI_Gatherv(myids.data(), nloc, MPI_LONG_LONG, ids.data(), cnt.data(), disp.data(),
              MPI_LONG_LONG, 0, comm);
  MPI_Gatherv(myvals.data(), nloc * wsc, MPI_DOUBLE, vals.data(), vcnt.data(), vdisp.data(),
              MPI_DOUBLE, 0, comm);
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

// All the world's atoms on rank 0: the serial reference's input.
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

// Per-atom results (tag, pot, 3 force components) from every rank, on rank 0.
void gather_results(const std::vector<long long> &tag, const std::vector<double> &pot,
                    const std::vector<double> &frc, int n, MPI_Comm comm,
                    std::vector<long long> &atag, std::vector<double> &apot,
                    std::vector<double> &afrc)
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
  atag.assign((size_t) std::max(tot, 1), 0);
  apot.assign((size_t) std::max(tot, 1), 0.0);
  afrc.assign((size_t) std::max(tot, 1) * 3, 0.0);
  MPI_Gatherv(tag.data(), n, MPI_LONG_LONG, atag.data(), cnt.data(), d1.data(), MPI_LONG_LONG, 0,
              comm);
  MPI_Gatherv(pot.data(), n, MPI_DOUBLE, apot.data(), cnt.data(), d1.data(), MPI_DOUBLE, 0, comm);
  MPI_Gatherv(frc.data(), 3 * n, MPI_DOUBLE, afrc.data(), c3.data(), d3.data(), MPI_DOUBLE, 0,
              comm);
  if (me == 0) {
    atag.resize((size_t) tot);
    apot.resize((size_t) tot);
    afrc.resize((size_t) tot * 3);
  } else {
    atag.clear();
    apot.clear();
    afrc.clear();
  }
}

// ---- per-configuration physics context ---------------------------------------

struct Ctx {
  RbdmkTree Tr;
  RbdmkKernels K;
  RbdmkNear N;
  std::vector<NearMode> batch, hbatch;
  std::vector<NearMode> empty;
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

// ---- THE ONE PLACE THE TWO PATHS DISAGREE, AND WHY IT IS EXCLUDED ------------
//
// The tree backend derives an atom's cell from the NORMALIZED coordinate
// u = xw[d]/prd[d] fed to RbdmkTreeGeom::cell_of. Cell boundaries are exact
// rationals in [0,1) there, so the answer is exact (that is cell_of's whole
// reason for existing; see its comment, and memory/normalized-coords-for-cell-
// indexing). Production's E-grid derives it from the PHYSICAL
// floor((x + rc)/h_l), which adds rc BEFORE dividing -- and that addition can
// round an x that is an ulp BELOW a cell boundary up to exactly the boundary,
// whenever x and x + rc sit in different binades:
//
//   rc=20:  nextafter(20,0) + 20  ==  40.0  (ulp 3.6e-15 -> 7.1e-15, ties even)
//           nextafter(60,0) + 20  ==  80.0
//           nextafter(80,0) + 20  ==  99.99999999999999   (agrees)
//
// Production then names the NEXT cell -- one whole cell away from where the tree
// puts the same atom. The tree's answer is the correct one; production's is a
// rounding accident in an infinitesimally thin shell below each cell face, and
// it is pre-existing behaviour of the E-grid path that this task does not touch.
//
// It matters here only because gen_atoms DELIBERATELY plants atoms an ulp below
// the subdomain faces (that is what the stray/face population is for), so the
// shell is hit by construction rather than by chance. Such an atom cannot be
// compared: its charge is in a different box on the two sides, so it corrupts
// not only its own potential but its neighbours'.
//
// They are therefore DROPPED FROM BOTH SIDES -- identically, by a purely local
// per-atom predicate, before anything is gathered -- and the count is reported
// and bounded. Dropping is a deliberate, visible exclusion of a known
// pre-existing divergence, not a tolerance: every remaining atom is compared at
// full strength, including every stray and every atom exactly ON a face (those
// agree, because an exact boundary value is exact in both arithmetics).
//
// DISAGREEMENT IS NOT THE EXCLUSION CRITERION -- THE MECHANISM IS. Dropping every
// atom the two binnings disagree about would make this function absorb a
// SYSTEMATIC tree-side binning error (up to the 10% bound) as silently as it
// absorbs the ulp case. So each dropped atom must additionally SATISFY the
// documented mechanism at the level and axis where the two disagree:
//
//   (i)  production names the cell IMMEDIATELY ABOVE the tree's, never any
//        other -- floor() rounding up by one is the only thing the mechanism can
//        do; and
//   (ii) the atom sits within ONE ULP BELOW that shared cell boundary, i.e.
//        nextafter(x, +inf) >= boundary. An atom further from a face has no way
//        to be rounded across it, so a disagreement there is a real bug.
//
// Anything else is reported as a FAILURE with the coordinate, because it would
// mean the tree bins atoms wrongly somewhere in the interior -- exactly what
// this gate exists to catch, and exactly what an unconditional drop would hide.
int drop_ambiguous(const RbdmkTree &Tr, const RbdmkTreeGeom &G, Atoms &A, const double *prd,
                   const char *tag)
{
  std::vector<int> keep;
  keep.reserve((size_t) A.n);
  for (int i = 0; i < A.n; ++i) {
    const double *x = &A.xw[3 * (size_t) i];
    bool ok = true;
    for (int l = 0; l < G.nlev(); ++l) {
      const int npad = 1 << l;
      int dims[3];
      for (int d = 0; d < 3; ++d) dims[d] = Tr.level_dims(l, d);
      const long b = Tr.box_index(l, x);
      const int e[3] = {(int) (b / dims[2] / dims[1]) - npad,
                        (int) ((b / dims[2]) % dims[1]) - npad, (int) (b % dims[2]) - npad};
      for (int d = 0; d < 3; ++d) {
        const int ct = G.cell_of(l, d, x[d] / prd[d]);
        if (e[d] == ct) continue;
        ok = false;
        // The shared boundary the mechanism rounds across: the top of the tree's
        // cell, which is the bottom of production's. Formed the way production
        // forms its grid (multiples of h_l), not from prd/ncell, so the two
        // sides of the comparison below are in the same arithmetic.
        const double bound = (double) (ct + 1) * Tr.h(l);
        const bool one_above = (e[d] == ct + 1);
        const bool ulp_below = (x[d] < bound) && (std::nextafter(x[d], 1e300) >= bound);
        if (!one_above || !ulp_below)
          fail("%s: level %d axis %d atom %d at x=%.17g -- the tree bins it in cell %d and "
               "production in cell %d, but this is NOT the known ulp-below-a-face case "
               "(cell boundary %.17g, one-above=%d, ulp-below=%d). A disagreement away from a "
               "face is a REAL binning divergence, not the rounding accident drop_ambiguous "
               "is allowed to exclude.",
               tag, l, d, i, x[d], ct, e[d], bound, (int) one_above, (int) ulp_below);
      }
    }
    if (ok) keep.push_back(i);
  }
  const int dropped = A.n - (int) keep.size();
  if (dropped == 0) return 0;
  Atoms B;
  B.n = (int) keep.size();
  B.xw.resize((size_t) B.n * 3);
  B.q.resize((size_t) B.n);
  B.tag.resize((size_t) B.n);
  B.cls.resize((size_t) B.n);
  B.planted = A.planted;
  for (int t = 0; t < B.n; ++t) {
    const int i = keep[(size_t) t];
    for (int d = 0; d < 3; ++d) B.xw[3 * (size_t) t + d] = A.xw[3 * (size_t) i + d];
    B.q[(size_t) t] = A.q[(size_t) i];
    B.tag[(size_t) t] = A.tag[(size_t) i];
    B.cls[(size_t) t] = A.cls[(size_t) i];
  }
  A = B;
  return dropped;
}

// ---- (T5b) the production-pad oracle, rank 0 ---------------------------------
// Gathered Q_l (as doubles) -> dense E-grid field -> PRODUCTION
// pad_by_twist_field -> plain 3^3 colleague sum. Iref[node_id*p + s].
void oracle_level(const RbdmkTree &Tr, const RbdmkNear &N, const RbdmkTreeGeom &G, int l, int p,
                  const std::vector<std::complex<float>> &tw, const std::vector<long long> &ids,
                  const std::vector<double> &Qd, const char *what,
                  std::vector<std::complex<double>> &Iref)
{
  Iref.clear();
  const int npad = 1 << l;
  int dim[3];
  for (int d = 0; d < 3; ++d) {
    dim[d] = Tr.level_dims(l, d);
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
        if (cnt != 27 && !warned) {
          fail("%s: level %d interior node (%d,%d,%d) has %d colleagues on the E-grid, not 27",
               what, l, i, j, k, cnt);
          warned = true;
        }
        std::complex<double> *o = &Iref[(size_t) G.node_id(l, i, j, k) * (size_t) p];
        for (int c = 0; c < cnt; ++c) {
          if (!f.has(coll[c])) continue;
          f.read(coll[c], cv.data());
          for (int s = 0; s < p; ++s)
            o[s] += std::complex<double>(cv[(size_t) (2 * s)], cv[(size_t) (2 * s + 1)]);
        }
      }
}

// ---- one channel of the pipeline ---------------------------------------------
//
// Runs inject -> reduce -> upward -> lateral(all levels) -> downward ->
// scatter for ONE channel, and (when `deep`) checks Q_l, I_l and the leaf J on
// the way past. `incoming` comes back filled, ready for eval_from_incoming.
//
// COLLECTIVE THROUGHOUT: every gather below is called by every rank, including
// ranks that own nothing at a level, and the deep checks branch on `me` only
// AFTER the gather.
template <class T>
void check_pipe_metrics(const RbdmkTreeComm<T> &tc, const char *tag, const char *chname,
                        MPI_Comm comm);

// Fill one channel's partials from the atoms. Split out of run_channel so the
// O3 FUSED path can inject BOTH channels before either reduce runs -- one
// transport round carries both payloads, so neither channel can own the round.
//
// WHICH INJECTOR is an EXPLICIT parameter. It used to be
// `if constexpr (std::is_same<T, double>::value)`, which stopped naming the
// channel the moment the head went FP32 and T became `float` for both channels.
// A type that no longer identifies the channel cannot select its injector.
template <class T>
void channel_inject(Ctx &C, const RbdmkTreeGeom &G, const Atoms &A,
                    const std::vector<NearMode> &batch, RbdmkLeafField<T> &partials, bool is_head)
{
  partials.init(G.nlev(), (int) batch.size());
  partials.begin_step();
  if (is_head) {
    if constexpr (std::is_same<T, RbdmkHeadScalar>::value)
      C.N.inject_head(G, A.xw.data(), C.prd, A.q.data(), A.n, batch, partials);
  } else {
    if constexpr (std::is_same<T, float>::value)
      C.N.inject_tail(G, A.xw.data(), C.prd, A.q.data(), A.n, batch, partials);
  }
}

// `fused` = the two leaf rounds are driven by a SHARED transport outside this
// function, so it must not inject, reduce or scatter -- only the interior runs
// here, and the caller checks the metrics after the fused scatter.
template <class T>
void run_channel(Ctx &C, const RbdmkTreeGeom &G, RbdmkTreeComm<T> &tc, const Atoms &A,
                 const AllAtoms &X, const std::vector<NearMode> &batch, const char *chname,
                 const char *tag, bool deep, bool verbose, RbdmkLeafField<T> &incoming,
                 bool fused = false)
{
  const int nlev = G.nlev(), lv = G.near_leaf_level();
  const int p = (int) batch.size();
  MPI_Comm comm = MPI_COMM_WORLD;
  const bool is64 = std::is_same<T, double>::value;
  const double tol_inter = is64 ? kDoubleStructural : kFloatStructural;
  char what[256];

  RbdmkLeafField<T> partials;
  if (!fused) {
    channel_inject<T>(C, G, A, batch, partials, std::strcmp(chname, "head") == 0);
    tc.reduce_leaves(partials);
  }
  tc.upward();

  // ---- (T5a) Q_l vs a literal std::polar sum over the world's atoms ---------
  // Q is gathered ONCE per level here and kept: the (T5b) oracle needs the same
  // array after lateral() runs, and lateral does not touch Q.
  std::vector<std::vector<long long>> qids((size_t) nlev);
  std::vector<std::vector<double>> qvals((size_t) nlev);
  for (int l = 0; deep && l < nlev; ++l) {
    std::vector<int> qfrom;
    gather_field(tc.Q(l), G, l, comm, qids[(size_t) l], qvals[(size_t) l], qfrom);
    if (me != 0) continue;
    std::snprintf(what, sizeof(what), "%s/%s/L%d", tag, chname, l);
    if ((long long) qids[(size_t) l].size() != G.nnodes(l)) {
      fail("%s: Q(l) delivered %zu nodes but the level has %lld", what,
           qids[(size_t) l].size(), G.nnodes(l));
      continue;
    }
    // The literal: bin every world atom into its level-l cell and sum
    // q_i exp(-i kappa_{l,s} . x_i) in FP64.
    std::vector<std::complex<double>> ref((size_t) G.nnodes(l) * (size_t) p,
                                          std::complex<double>(0.0, 0.0));
    const double scale = std::ldexp(1.0, l);
    for (int i = 0; i < X.n; ++i) {
      const double *x = &X.xw[3 * (size_t) i];
      const long long id = G.node_id(l, G.cell_of(l, 0, x[0] / C.prd[0]),
                                     G.cell_of(l, 1, x[1] / C.prd[1]),
                                     G.cell_of(l, 2, x[2] / C.prd[2]));
      for (int s = 0; s < p; ++s) {
        const double kdotx = scale * (batch[(size_t) s].kappa0[0] * x[0] +
                                      batch[(size_t) s].kappa0[1] * x[1] +
                                      batch[(size_t) s].kappa0[2] * x[2]);
        ref[(size_t) id * (size_t) p + (size_t) s] += X.q[(size_t) i] * std::polar(1.0, -kdotx);
      }
    }
    double sc = 0.0;
    for (const std::complex<double> &z : ref)
      sc = std::max(sc, std::max(std::fabs(z.real()), std::fabs(z.imag())));
    if (sc <= 0.0) sc = 1.0;
    double worst = 0.0;
    const std::vector<long long> &qi = qids[(size_t) l];
    const std::vector<double> &qv = qvals[(size_t) l];
    for (size_t t = 0; t < qi.size(); ++t)
      for (int s = 0; s < p; ++s) {
        const std::complex<double> &z = ref[(size_t) qi[t] * (size_t) p + (size_t) s];
        worst = std::max(worst, std::fabs(qv[t * (size_t) (2 * p) + (size_t) (2 * s)] - z.real()));
        worst =
            std::max(worst, std::fabs(qv[t * (size_t) (2 * p) + (size_t) (2 * s + 1)] - z.imag()));
      }
    const double rel = worst / sc;
    (is64 ? w_d_inter : w_f_inter).note(rel, what);
    if (!(rel <= tol_inter))
      fail("%s: Q(l) deviates %.3e from the literal sum_i q_i exp(-i kappa_l . x_i) (scale %.3e, "
           "tol %.1e)",
           what, rel, sc, tol_inter);
    else if (verbose)
      std::printf("      %s Q(%d): %lld nodes vs literal, max rel dev %.3e (tol %.1e)\n", chname, l,
                  G.nnodes(l), rel, tol_inter);
  }

  // ---- lateral, and (T5b) the production-pad oracle -------------------------
  // The gathered I of EVERY level is kept, because (T5c) compares the leaf J's
  // blocks against them.
  std::vector<std::vector<long long>> iids((size_t) nlev);
  std::vector<std::vector<double>> ivals((size_t) nlev);
  for (int l = 0; l < nlev; ++l) {
    std::vector<std::complex<float>> tw;
    C.N.twist_factors(C.Tr, l, batch, tw);
    tc.lateral(l, tw.data());
    if (!deep) continue;

    std::vector<int> ifrom;
    gather_field(tc.I(l), G, l, comm, iids[(size_t) l], ivals[(size_t) l], ifrom);
    if (me != 0) continue;
    std::snprintf(what, sizeof(what), "%s/%s/L%d", tag, chname, l);

    // The oracle can only arbitrate a twist convention if the twist is not ~1.
    double maxdev = 0.0;
    for (int sh = 0; sh < 27; ++sh) {
      if (sh == 13) continue;
      for (int s = 0; s < p; ++s)
        maxdev = std::max(maxdev, (double) std::abs(tw[(size_t) sh * p + (size_t) s] -
                                                    std::complex<float>(1.0f, 0.0f)));
    }
    if (!(maxdev > 0.1)) {
      fail("%s: max_sh max_s |tw - 1| = %.3e <= 0.1 -- the twist is (near) trivial here, so this "
           "case cannot distinguish a wrong shift convention",
           what, maxdev);
      continue;
    }

    std::vector<std::complex<double>> Iref;
    oracle_level(C.Tr, C.N, G, l, p, tw, qids[(size_t) l], qvals[(size_t) l], what, Iref);
    if (Iref.empty()) continue;
    double sc = 0.0;
    for (const std::complex<double> &z : Iref)
      sc = std::max(sc, std::max(std::fabs(z.real()), std::fabs(z.imag())));
    if (sc <= 0.0) sc = 1.0;
    double worst = 0.0;
    const std::vector<long long> &ii = iids[(size_t) l];
    const std::vector<double> &iv = ivals[(size_t) l];
    for (size_t t = 0; t < ii.size(); ++t)
      for (int s = 0; s < p; ++s) {
        const std::complex<double> &z = Iref[(size_t) ii[t] * (size_t) p + (size_t) s];
        worst = std::max(worst, std::fabs(iv[t * (size_t) (2 * p) + (size_t) (2 * s)] - z.real()));
        worst =
            std::max(worst, std::fabs(iv[t * (size_t) (2 * p) + (size_t) (2 * s + 1)] - z.imag()));
      }
    const double rel = worst / sc;
    (is64 ? w_d_inter : w_f_inter).note(rel, what);
    if (!(rel <= tol_inter))
      fail("%s: I(l) deviates %.3e from the PRODUCTION E-grid path (pad_by_twist_field + colleague "
           "sum; scale %.3e, tol %.1e)",
           what, rel, sc, tol_inter);
    else if (verbose)
      std::printf("      %s I(%d): %lld nodes vs production-pad oracle, max rel dev %.3e "
                  "(tol %.1e), |tw-1|max %.3f\n",
                  chname, l, G.nnodes(l), rel, tol_inter, maxdev);
  }

  tc.downward();

  // ---- (T5c) the leaf J against a LITERAL serial downward -------------------
  // Block j of the leaf-level J must be, BITWISE, the gathered I_j of the
  // leaf's level-j ancestor. Downward only copies, so anything else is a
  // permuted or truncated block, never rounding.
  if (deep) {
    std::vector<long long> jids;
    std::vector<double> jvals;
    std::vector<int> jfrom;
    gather_field(tc.J(lv), G, lv, comm, jids, jvals, jfrom);
    if (me == 0) {
      std::snprintf(what, sizeof(what), "%s/%s", tag, chname);
      // node id -> row, per level, so the ancestor lookup is O(1).
      std::vector<std::vector<long long>> where((size_t) nlev);
      bool ok = true;
      for (int j = 0; j < nlev; ++j) {
        where[(size_t) j].assign((size_t) G.nnodes(j), -1);
        for (size_t t = 0; t < iids[(size_t) j].size(); ++t)
          where[(size_t) j][(size_t) iids[(size_t) j][t]] = (long long) t;
        for (long long id = 0; id < G.nnodes(j); ++id)
          if (where[(size_t) j][(size_t) id] < 0) {
            fail("%s: level %d node %lld was never gathered from any owner's I(l) -- the (T5c) "
                 "reference cannot be built",
                 what, j, id);
            ok = false;
            break;
          }
        if (!ok) break;
      }
      long long nbad = 0, ex_leaf = -1;
      int ex_block = -1, ex_slot = -1;
      if (ok)
        for (size_t t = 0; t < jids.size(); ++t) {
          int c[3];
          G.node_coords(lv, jids[t], c);
          const double *g = &jvals[t * (size_t) (2 * (lv + 1) * p)];
          for (int j = 0; j <= lv; ++j) {
            int a[3];
            for (int d = 0; d < 3; ++d) a[d] = c[d] >> (lv - j);
            const long long aid = G.node_id(j, a[0], a[1], a[2]);
            const double *r =
                &ivals[(size_t) j][(size_t) where[(size_t) j][(size_t) aid] * (size_t) (2 * p)];
            for (int s = 0; s < 2 * p; ++s)
              if (g[2 * j * p + s] != r[s]) {
                ++nbad;
                if (ex_leaf < 0) {
                  ex_leaf = jids[t];
                  ex_block = j;
                  ex_slot = s;
                }
              }
          }
        }
      if (nbad)
        fail("%s: leaf J deviates from the literal serial downward in %lld slots (first: leaf "
             "%lld block %d slot %d) -- the ancestor concatenation is wrong",
             what, nbad, ex_leaf, ex_block, ex_slot);
      else if (verbose)
        std::printf("      %s J(%d): %zu leaves x %d blocks bitwise equal to the ancestor walk\n",
                    chname, lv, jids.size(), lv + 1);
    }
  }

  if (!fused) {
    incoming.init(nlev, p);
    tc.scatter_leaves(incoming);
    check_pipe_metrics<T>(tc, tag, chname, comm);
  }
}

// ---- (T5e) THE METRICS ARE COUNTS, AND THEY BALANCE [S17] -------------------
template <class T>
void check_pipe_metrics(const RbdmkTreeComm<T> &tc, const char *tag, const char *chname,
                        MPI_Comm comm)
{
  // ---- (T5e) THE METRICS ARE COUNTS, AND THEY BALANCE [S17] -----------------
  //
  // The per-stage tests each assert conservation for their own stage. This one
  // asserts it for the WHOLE pipeline in one place, after every stage of one
  // channel has run against one configuration -- which is the only place the
  // cross-stage identities are checkable at all:
  //
  //   * sum_ranks(sent) == sum_ranks(recv), per phase, in BOTH messages and
  //     bytes. Self-delivery is excluded on both sides by construction, so the
  //     two columns are the same population counted at its two ends. A mismatch
  //     is a real routing defect, not a statistics bug: it says a message was
  //     posted with a length the other side did not expect.
  //   * the upward and downward edge counts AGREE, level by level, because the
  //     downward plan is the upward plan read backwards over the same ownership.
  //     Nothing in the code enforces that -- the two are counted in two separate
  //     build walks -- so it is a genuine cross-check of both.
  //   * edges_local + edges_remote == 8 * |owned parents|, i.e. the edge count is
  //     the whole edge set and not a subset somebody forgot to increment.
  //   * the producer histogram sums to owned_leaves and its c>=2 tail is exactly
  //     split_leaves, so the distribution §17 asks for is the same measurement
  //     the pre-existing split count already was.
  //   * every leaf this rank owns got at least one producer (bin 0 is empty):
  //     a delivered leaf with zero contributions would mean owned_leaves counted
  //     something reduce_leaves never accumulated.
  {
    const RbdmkTreeStats &S = tc.stats();
    struct Ph { const char *nm; const RbdmkTreePhase *p; };
    std::vector<Ph> phs;
    phs.push_back({"inject", &S.inject});
    static char upnm[16][16], latnm[16][16], dnnm[16][16];
    for (size_t l = 0; l < S.up.size() && l < 16; ++l) {
      std::snprintf(upnm[l], sizeof(upnm[l]), "up%zu", l);
      phs.push_back({upnm[l], &S.up[l]});
    }
    for (size_t l = 0; l < S.lat.size() && l < 16; ++l) {
      std::snprintf(latnm[l], sizeof(latnm[l]), "lat%zu", l);
      phs.push_back({latnm[l], &S.lat[l]});
    }
    for (size_t l = 0; l < S.down.size() && l < 16; ++l) {
      std::snprintf(dnnm[l], sizeof(dnnm[l]), "down%zu", l);
      phs.push_back({dnnm[l], &S.down[l]});
    }
    phs.push_back({"scatter", &S.scatter});

    std::vector<long long> lo, hi;
    for (const Ph &e : phs) {
      lo.push_back(e.p->msgs);
      lo.push_back(e.p->msgs_recv);
      lo.push_back(e.p->bytes);
      lo.push_back(e.p->bytes_recv);
    }
    hi.assign(lo.size(), 0);
    MPI_Allreduce(lo.data(), hi.data(), (int) lo.size(), MPI_LONG_LONG, MPI_SUM, comm);
    if (me == 0)
      for (size_t i = 0; i < phs.size(); ++i) {
        if (hi[4 * i] != hi[4 * i + 1])
          fail("%s/%s: phase %s sent %lld messages world-wide but received %lld -- the schedule is "
               "not symmetric",
               tag, chname, phs[i].nm, hi[4 * i], hi[4 * i + 1]);
        if (hi[4 * i + 2] != hi[4 * i + 3])
          fail("%s/%s: phase %s sent %lld bytes world-wide but received %lld", tag, chname,
               phs[i].nm, hi[4 * i + 2], hi[4 * i + 3]);
      }

    for (size_t l = 0; l < S.up.size(); ++l) {
      const RbdmkTreePhase &u = S.up[l];
      if (l < S.down.size()) {
        const RbdmkTreePhase &d = S.down[l];
        if (u.edges_local != d.edges_local || u.edges_remote != d.edges_remote)
          fail("%s/%s: level %zu upward edges (%lld local, %lld remote) disagree with downward "
               "(%lld, %lld) -- the two plans do not describe the same ownership",
               tag, chname, l, u.edges_local, u.edges_remote, d.edges_local, d.edges_remote);
      }
      if ((u.edges_local + u.edges_remote) % 8 != 0)
        fail("%s/%s: level %zu has %lld child-parent edges, not a multiple of 8 -- some parent's "
             "children were not all counted",
             tag, chname, l, u.edges_local + u.edges_remote);
    }

    long long hsum = 0;
    for (int b = 0; b < RbdmkTreeStats::PROD_BINS; ++b) hsum += S.prod_hist[b];
    if (hsum != S.owned_leaves)
      fail("%s/%s: the producer histogram covers %lld leaves but %lld were delivered to me", tag,
           chname, hsum, S.owned_leaves);
    long long tail2 = 0;
    for (int b = 2; b < RbdmkTreeStats::PROD_BINS; ++b) tail2 += S.prod_hist[b];
    if (tail2 != S.split_leaves)
      fail("%s/%s: the histogram's c>=2 tail is %lld but split_leaves is %lld", tag, chname, tail2,
           S.split_leaves);
    if (S.prod_hist[0] != 0)
      fail("%s/%s: %lld owned leaves have ZERO producers -- a leaf was counted as delivered that "
           "nothing contributed to",
           tag, chname, S.prod_hist[0]);
    if (S.touched_leaves < 0 || S.owned_leaves < 0)
      fail("%s/%s: negative leaf counts (%lld touched, %lld owned)", tag, chname, S.touched_leaves,
           S.owned_leaves);
  }
}

// ---- one (config, grid, mix) case --------------------------------------------

void run_case(const Config &cfg, Ctx &C, const int pg[3], Mix mix, bool deep, bool verbose)
{
  RbdmkTreeGeom G;
  G.init(C.Tr.nroot, C.Tr.L, pg);
  const int nlev = G.nlev();

  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c)
    rank_map[(size_t) c] = cfg.permute_ranks ? (c + 1) % nprocs : c;
  int mycart = -1;
  for (int c = 0; c < nprocs; ++c)
    if (rank_map[(size_t) c] == me) mycart = c;

  char tag[128];
  std::snprintf(tag, sizeof(tag), "%s/%dx%dx%d/%s", cfg.name, pg[0], pg[1], pg[2], mix_name(mix));

  Atoms A;
  gen_atoms(G, cfg, mycart, me, A);
  const int ndrop_loc = drop_ambiguous(C.Tr, G, A, C.prd, tag);
  AllAtoms X;
  gather_atoms(A, MPI_COMM_WORLD, X);
  {
    long long v[2] = {(long long) ndrop_loc, (long long) A.n}, w[2] = {0, 0};
    MPI_Allreduce(v, w, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    g_dropped += w[0];
    g_compared += w[1];
    if (w[0] > 0) ++g_cases_with_drops;
    // A bound, so an exclusion that quietly grew into "compare almost nothing"
    // is a failure and not a silent pass. In practice it is 0-2 atoms in the
    // whole world: only the planted ulp-below-a-face population qualifies, and
    // drop_ambiguous fails outright on anything that is not that.
    if (me == 0 && w[0] * 10 > w[0] + w[1])
      fail("%s: %lld of %lld generated atoms sit in the ulp-below-a-face shell where production's "
           "E-grid binning and the tree's normalized binning disagree -- more than 10%%, so this "
           "configuration is measuring the exclusion rather than the pipeline",
           tag, w[0], w[0] + w[1]);
    // EVERY case that drops anything says so, not just the verbose one.
    if (me == 0 && w[0] > 0)
      std::printf("      %s: %lld atoms compared, %lld DROPPED (ulp-below-a-face shell)\n", tag,
                  w[1], w[0]);
    else if (verbose && me == 0)
      std::printf("      atoms: %lld compared, %lld dropped (ulp-below-a-face shell, see "
                  "drop_ambiguous)\n",
                  w[1], w[0]);
  }

  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);
  double e_all[3];
  compute_excursion(G, A, C.prd, mycart, MPI_COMM_WORLD, e_all);
  sched.set_excursion(e_all);

  const bool do_tail = (mix != MIX_HEAD);
  const bool do_head = (mix != MIX_TAIL);
  const std::vector<NearMode> &batch = do_tail ? C.batch : C.empty;
  const std::vector<NearMode> &hbatch = do_head ? C.hbatch : C.empty;

  // CHANNEL ORDER: tail then head, on every rank, exactly as RBDMK::compute()
  // does it. The two channels share the tag space on one communicator, so this
  // ordering is a correctness requirement and not a style choice.
  RbdmkTreeComm<float> tc_tail;
  RbdmkTreeComm<RbdmkHeadScalar> tc_head;
  RbdmkLeafField<float> in_tail;
  RbdmkLeafField<RbdmkHeadScalar> in_head;
  if (do_tail) {
    tc_tail.init(&sched, (int) C.batch.size(), 1LL << 30);
    run_channel<float>(C, G, tc_tail, A, X, C.batch, "tail", tag, deep, verbose, in_tail);
  }
  if (do_head) {
    tc_head.init(&sched, (int) C.hbatch.size(), 1LL << 30);
    run_channel<RbdmkHeadScalar>(C, G, tc_head, A, X, C.hbatch, "head", tag, deep, verbose,
                                 in_head);
  }

  // ---- (T5d) the result -----------------------------------------------------
  std::vector<double> pot((size_t) std::max(A.n, 1), 0.0), frc((size_t) std::max(A.n, 1) * 3, 0.0);
  C.N.eval_from_incoming(G, A.xw.data(), C.prd, A.q.data(), A.n, batch, hbatch,
                         do_tail ? &in_tail : nullptr, do_head ? &in_head : nullptr, pot.data(),
                         frc.data());
  if (C.N.last_eval_visits() != (long long) A.n)
    fail("%s: last_eval_visits() = %lld but this rank owns %d atoms -- an atom's leaf never came "
         "back from the scatter, and its force is silently zero",
         tag, C.N.last_eval_visits(), A.n);
  // ...AND THE HALF THE VISIT COUNT CANNOT SEE [tree-comm-opt Task 6]. The check
  // above counts LOOP ITERATIONS, which equal A.n whatever the delivered field
  // holds -- so it can never observe the condition its own message names. The
  // evaluator SKIPS an atom whose incoming block is absent and the force is
  // silently short; RED-TREECOMM-PARTICLE proved that guard decorative by breaking
  // the world bridge and watching it stay green. This is the counter that sees it,
  // and asserting it ZERO here is what shows it does not false-positive on a
  // CORRECT full pipeline at every np in the ladder.
  if (C.N.last_eval_missing() != 0)
    fail("%s: last_eval_missing() = %lld on a correct pipeline -- %d owned atoms and at least one "
         "of them got no incoming block at some level of some channel",
         tag, C.N.last_eval_missing(), A.n);

  double Uloc = 0.0;
  for (int i = 0; i < A.n; ++i) Uloc += 0.5 * A.q[(size_t) i] * pot[(size_t) i];
  double U = 0.0;
  MPI_Allreduce(&Uloc, &U, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  std::vector<long long> atag;
  std::vector<double> apot, afrc;
  gather_results(A.tag, pot, frc, A.n, MPI_COMM_WORLD, atag, apot, afrc);

  if (me != 0) return;    // no collectives below

  // ---- the PRODUCTION SERIAL evaluators, same atoms, same batch -------------
  std::vector<double> rpot((size_t) std::max(X.n, 1), 0.0),
      rfrc((size_t) std::max(X.n, 1) * 3, 0.0);
  std::vector<Image> I_E;    // empty: use_twist ignores it
  if (do_head)
    for (int l = 0; l < nlev; ++l)
      C.N.eval_level_fast(l, C.Tr, I_E, X.xw.data(), X.q.data(), X.n, C.hbatch, rpot.data(),
                          rfrc.data(), nullptr, true, nullptr);
  if (do_tail)
    C.N.accumulate(C.Tr, I_E, X.xw.data(), X.n, X.q.data(), C.batch, rpot.data(), rfrc.data(), true,
                   nullptr);

  double Uref = 0.0;
  for (int i = 0; i < X.n; ++i) Uref += 0.5 * X.q[(size_t) i] * rpot[(size_t) i];

  // Match by GLOBAL TAG: which rank ended up with which atom must not matter.
  std::vector<long long> order((size_t) X.n);
  for (int i = 0; i < X.n; ++i) order[(size_t) i] = i;
  std::sort(order.begin(), order.end(),
            [&](long long a, long long b) { return X.tag[(size_t) a] < X.tag[(size_t) b]; });
  auto find_ref = [&](long long t) -> int {
    long long lo = 0, hi = (long long) order.size();
    while (lo < hi) {
      const long long mid = (lo + hi) / 2;
      if (X.tag[(size_t) order[(size_t) mid]] < t) lo = mid + 1;
      else hi = mid;
    }
    if (lo >= (long long) order.size() || X.tag[(size_t) order[(size_t) lo]] != t) return -1;
    return (int) order[(size_t) lo];
  };

  if ((int) atag.size() != X.n) {
    fail("%s: %zu per-atom results gathered but the world has %d atoms", tag, atag.size(), X.n);
    return;
  }

  double spot = 0.0, sfrc = 0.0;
  for (int i = 0; i < X.n; ++i) {
    spot = std::max(spot, std::fabs(rpot[(size_t) i]));
    for (int d = 0; d < 3; ++d) sfrc = std::max(sfrc, std::fabs(rfrc[3 * (size_t) i + d]));
  }
  if (spot <= 0.0) spot = 1.0;
  if (sfrc <= 0.0) sfrc = 1.0;

  double wp = 0.0, wf = 0.0;
  for (size_t t = 0; t < atag.size(); ++t) {
    const int r = find_ref(atag[t]);
    if (r < 0) {
      fail("%s: atom tag %lld was returned by the pipeline but is not in the gathered world set",
           tag, atag[t]);
      return;
    }
    wp = std::max(wp, std::fabs(apot[t] - rpot[(size_t) r]));
    for (int d = 0; d < 3; ++d)
      wf = std::max(wf, std::fabs(afrc[3 * t + (size_t) d] - rfrc[3 * (size_t) r + (size_t) d]));
  }
  const double relp = wp / spot, relf = wf / sfrc;
  const double relU = std::fabs(U - Uref) / (std::fabs(Uref) > 0 ? std::fabs(Uref) : 1.0);

  // WHICH ERROR CLASS. "both" carries the FP32 tail, so it is gated at the float
  // tolerance -- and since the head channel is FP32 in a production build, a
  // HEAD-ONLY mix is an FP32-class case too. It is FP64-only in an
  // -DRBDMK_HEAD_FP64_ORACLE build and nowhere else. Getting this predicate wrong
  // is exactly the mistake task-vec §7.1 records: a control (or here a gate) of
  // the wrong error CLASS.
  const bool fp64_only = (mix == MIX_HEAD) && !RBDMK_HEAD_IS_FP32;
  const double tol = fp64_only ? kDoubleGate : kFloatGate;
  (fp64_only ? w_d_result : w_f_result).note(std::max(std::max(relp, relf), relU), tag);

  if (!(relp <= tol))
    fail("%s: per-atom POTENTIAL deviates %.3e from the production serial evaluators (scale %.3e, "
         "tol %.1e)",
         tag, relp, spot, tol);
  if (!(relf <= tol))
    fail("%s: per-atom FORCE deviates %.3e from the production serial evaluators (scale %.3e, "
         "tol %.1e)",
         tag, relf, sfrc, tol);
  if (!(relU <= tol))
    fail("%s: ENERGY 1/2 sum q_i Phi_i deviates %.3e (%.17g vs %.17g, tol %.1e)", tag, relU, U,
         Uref, tol);
  if (verbose)
    std::printf("      result: %d atoms, pot %.3e force %.3e energy %.3e (tol %.1e)\n", X.n, relp,
                relf, relU, tol);
}

// Marches that rebuilt the schedule at least twice, i.e. that exercised a
// rebuild ON TOP OF an existing one. Summed over the whole (config, grid)
// sweep and asserted nonzero in main -- see run_excursion_march's tail.
int g_march_multi = 0;

// ===========================================================================
// THE EXCURSION MARCH (D1; O1 since 2026-08-09)
// ===========================================================================
//
// WHAT THIS PINS, AND WHY IT EXISTS. The excursion is the ONLY dynamic input to
// RbdmkTreeSchedule: everything else is fixed at setup. Under MD it grows the
// first time an owned atom strays past the built region, RBDMK::compute() calls
// set_excursion(), and a `true` return re-builds every schedule and forces both
// channels to be re-init'd (rbdmk.cpp, init_tree_channels). Nothing in the T5
// matrix above reaches that: run_case sets ONE excursion and never moves it, so
// the rebuild path -- and every state that must not survive it -- was exercised
// only by full LAMMPS runs.
//
// THE PROPERTY. The excursion is a SUPERSET parameter. Growing it can only
// widen producer regions and therefore the peer sets; it can never change WHICH
// rank owns a leaf, which partial belongs to it, or the order the owner sums
// them (peers are visited in ascending MPI rank, and a peer with no data
// contributes nothing). So the delivered result must be invariant under
// coverage growth -- and not "to a tolerance": BITWISE. That is the assertion
// below, because a tolerance here would hide exactly the failures this is
// written for:
//
//   * a producer region that, once the coverage makes it wrap past itself, is
//     mis-canonicalized so a leaf is claimed twice or not at all (the classic
//     "2k+2 ranks per axis" trap -- reached here because the march runs the
//     coverage up to and past the whole-axis case on an axis with P = 3);
//   * a send and a recv schedule that stop being two readings of one predicate
//     once the region wraps, so a partial is dropped or double-counted;
//   * any peer-indexed buffer, mirror list, srcmap or peer list that survives a
//     rebuild and addresses the wrong slot afterwards.
//
// HOW THE MARCH IS SEQUENCED, AND WHAT CHANGED WITH O1. The old march stepped
// an INTEGER margin, so consecutive values alternated rebuild / no-rebuild by
// construction. The tight regions have no integer to step: whether a given
// excursion needs a rebuild depends on where the slab faces sit relative to the
// cell boundaries, which is the whole point of the optimization. The march
// therefore steps the excursion in SUB-CELL increments and predicts each
// rebuild INDEPENDENTLY, from the coverage the schedule reports it was BUILT
// with (covered_cells) versus the coverage the excursion needs
// (rbdmk_tight_cell_range) -- read BEFORE the call, over all slabs of all axes,
// which is also a check that the hysteresis really is global. A set_excursion
// that silently stopped rebuilding, or rebuilt on every call, would otherwise
// make this whole gate vacuous while still passing.
//
// The increments are deliberately fine enough that MOST steps do NOT rebuild:
// under the old margin every second step rebuilt, and a march that always
// rebuilds cannot detect a hysteresis that has stopped working.
//
// D1 CONTEXT (2026-08-08). This gate was added while investigating the
// depth2 / np=6 / 2x1x3 drift failure of Task 8 §11a. That failure turned out
// NOT to be a schedule fault (it is the near field's documented box-binning
// discontinuity: one atom 1.3e-7 A from an exact leaf-cell face, binned into
// different cells by two trajectories that differ by 1.4e-7 A). This gate is
// what makes that conclusion checkable rather than asserted: the three
// schedule hypotheses the investigation had to rule out are exactly the three
// bullets above, and they are now ruled out by CI on every np in the ladder
// instead of by one reading of the code.
void run_excursion_march(const Config &cfg, Ctx &C, const int pg[3], bool verbose)
{
  RbdmkTreeGeom G;
  G.init(C.Tr.nroot, C.Tr.L, pg);
  const int nlev = G.nlev();

  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c)
    rank_map[(size_t) c] = cfg.permute_ranks ? (c + 1) % nprocs : c;
  int mycart = -1;
  for (int c = 0; c < nprocs; ++c)
    if (rank_map[(size_t) c] == me) mycart = c;

  char tag[128];
  std::snprintf(tag, sizeof(tag), "%s/%dx%dx%d/march", cfg.name, pg[0], pg[1], pg[2]);

  Atoms A;
  gen_atoms(G, cfg, mycart, me, A);
  // No drop_ambiguous here: nothing below compares against production's E-grid
  // binning, so the ulp-below-a-face shell is not an exclusion this gate needs.
  // Keeping those atoms is strictly better -- they are the ones nearest a cell
  // face, i.e. the ones a wrong producer region is most likely to strand.

  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);

  double e0[3];
  compute_excursion(G, A, C.prd, mycart, MPI_COMM_WORLD, e0);
  const double c0 = excursion_cells(G, e0);    // the atoms' own excursion, in cells
  const int nleafmax = std::max(G.ncell(G.near_leaf_level(), 0),
                                std::max(G.ncell(G.near_leaf_level(), 1),
                                         G.ncell(G.near_leaf_level(), 2)));
  // The ladder, in LEAF CELLS. It starts at the excursion the atoms actually
  // need (anything smaller strands one and trips the D4 guard, which is that
  // guard's job and is gated separately in test_treereduce --liar), steps in
  // THIRDS of a cell so most steps are absorbed with no rebuild, and ends far
  // enough past the whole-axis canonicalization to reach a wrap that overlaps
  // itself on an axis with P = 3.
  std::vector<double> ladder;
  for (double c = c0; c < c0 + (double) nleafmax + 2.0; c += 1.0 / 3.0) ladder.push_back(c);
  ladder.push_back(c0 + (double) nleafmax + 2.0);

  std::vector<double> base_pot, base_frc;
  long long built_epoch = 0;    // the schedule's epoch before its first build
  bool first = true;
  int nrebuild = 0, nquiet = 0;
#ifdef RBDMK_RED_MARGIN_NO_REINIT
  // RED: init the channels ONCE, against the FIRST schedule, and keep using them
  // across every rebuild -- the "I rebuilt the schedule and forgot the channels"
  // bug. Every stage carries a sched_epoch_ check for exactly this, so the
  // second rebuild must abort. A control that cannot fire is not a control, and
  // this one is also what proves the march really does rebuild.
  RbdmkTreeComm<float> red_tail;
  RbdmkTreeComm<RbdmkHeadScalar> red_head;
  bool red_done = false;
#endif

  // Run one channel's whole pipeline, in RBDMK::compute()'s stage order.
  // WHICH INJECTOR, passed EXPLICITLY. This used to dispatch on
  // `std::is_same<LF, RbdmkLeafField<double>>` -- which stopped distinguishing the
  // two channels the moment the head went FP32 and both fields became
  // RbdmkLeafField<float>. A type that no longer names the channel cannot select
  // its injector, so the caller says which one it means.
  auto run_one = [&](auto &tc, auto &incoming, const std::vector<NearMode> &batch, bool is_head) {
    using LF = typename std::decay<decltype(incoming)>::type;
    LF partials;
    partials.init(nlev, (int) batch.size());
    partials.begin_step();
    // `if constexpr` for COMPILABILITY (in an -DRBDMK_HEAD_FP64_ORACLE build the
    // two channels' field types differ, so a runtime `if` would not compile),
    // `is_head` for the SELECTION.
    bool ok_inject = false;
    if constexpr (std::is_same<LF, RbdmkLeafField<RbdmkHeadScalar>>::value) {
      if (is_head) {
        C.N.inject_head(G, A.xw.data(), C.prd, A.q.data(), A.n, batch, partials);
        ok_inject = true;
      }
    }
    if constexpr (std::is_same<LF, RbdmkLeafField<float>>::value) {
      if (!is_head) {
        C.N.inject_tail(G, A.xw.data(), C.prd, A.q.data(), A.n, batch, partials);
        ok_inject = true;
      }
    }
    if (!ok_inject)
      fail("%s: run_one got a %s channel with the other channel's field type", tag,
           is_head ? "head" : "tail");
    tc.reduce_leaves(partials);
    tc.upward();
    for (int l = 0; l < nlev; ++l) {
      std::vector<std::complex<float>> tw;
      C.N.twist_factors(C.Tr, l, batch, tw);
      tc.lateral(l, tw.data());
    }
    tc.downward();
    tc.scatter_leaves(incoming);
  };

  for (size_t step = 0; step < ladder.size(); ++step) {
    const double cells = ladder[step];
    double e[3];
    excursion_for_cells(G, cells, e);
    for (int d = 0; d < 3; ++d) e[d] = std::max(e[d], e0[d]);

    // The INDEPENDENT prediction, read out of the schedule BEFORE the call: does
    // any slab of any axis need a cell the built coverage does not have? This is
    // the global hysteresis predicate written from its definition, and it is
    // evaluated over every slab -- so a set_excursion that only looked at MY
    // slab (which would break schedule symmetry) disagrees with it here.
    bool want_rebuild = first;
    for (int d = 0; d < 3 && !first; ++d) {
      const int nd = G.ncell(G.near_leaf_level(), d), P = G.procs(d);
      for (int q = 0; q < P; ++q) {
        long long lo = 0, hi = 0, blo = 0, bhi = 0;
        rbdmk_tight_cell_range(nd, P, q, e[d], lo, hi);
        sched.covered_cells(d, q, blo, bhi);
        if (bhi - blo >= (long long) nd) continue;    // already the whole axis
        if (lo < blo || hi > bhi) want_rebuild = true;
      }
    }

    const bool rebuilt = sched.set_excursion(e);
    if (rebuilt != want_rebuild)
      fail("%s: set_excursion(%.4f cells) returned %d but the built coverage %s the needed one -- "
           "the rebuild predicate must be exactly global containment",
           tag, cells, (int) rebuilt, want_rebuild ? "does not contain" : "contains");
    first = false;
    if (rebuilt) {
      ++nrebuild;
      if (sched.epoch() != built_epoch + 1)
        fail("%s: set_excursion(%.4f cells) rebuilt but the epoch went %lld -> %lld", tag, cells,
             built_epoch, sched.epoch());
      built_epoch = sched.epoch();
    } else {
      ++nquiet;
      if (sched.epoch() != built_epoch)
        fail("%s: set_excursion(%.4f cells) returned false but bumped the epoch %lld -> %lld", tag,
             cells, built_epoch, sched.epoch());
    }

    // A rebuild invalidates every peer-indexed buffer in both channels, so the
    // channels are re-created here exactly as RBDMK::init_tree_channels() does.
    // FRESH OBJECTS, not a re-init call, so a buffer that happened to be right
    // only because it was never re-allocated cannot pass.
    RbdmkLeafField<float> in_tail;
    RbdmkLeafField<RbdmkHeadScalar> in_head;
    in_tail.init(nlev, (int) C.batch.size());
    in_head.init(nlev, (int) C.hbatch.size());
#ifdef RBDMK_RED_MARGIN_NO_REINIT
    if (!red_done) {
      red_tail.init(&sched, (int) C.batch.size(), 1LL << 30);
      red_head.init(&sched, (int) C.hbatch.size(), 1LL << 30);
      red_done = true;
    }
    run_one(red_tail, in_tail, C.batch, false);
    run_one(red_head, in_head, C.hbatch, true);
#else
    RbdmkTreeComm<float> tc_tail;
    RbdmkTreeComm<RbdmkHeadScalar> tc_head;
    tc_tail.init(&sched, (int) C.batch.size(), 1LL << 30);
    tc_head.init(&sched, (int) C.hbatch.size(), 1LL << 30);
    run_one(tc_tail, in_tail, C.batch, false);
    run_one(tc_head, in_head, C.hbatch, true);
#endif

    std::vector<double> pot((size_t) std::max(A.n, 1), 0.0),
        frc((size_t) std::max(A.n, 1) * 3, 0.0);
    C.N.eval_from_incoming(G, A.xw.data(), C.prd, A.q.data(), A.n, C.batch, C.hbatch, &in_tail,
                           &in_head, pot.data(), frc.data());
    if (C.N.last_eval_visits() != (long long) A.n)
      fail("%s: excursion %.4f cells: last_eval_visits() = %lld but this rank owns %d atoms", tag,
           cells, C.N.last_eval_visits(), A.n);

    if (step == 0) {
      base_pot = pot;
      base_frc = frc;
      continue;
    }
    // BITWISE. See the header: the margin is a superset parameter and cannot
    // move a single bit of the answer.
    long long nbad = 0;
    double worst = 0.0;
    int firsti = -1;
    for (int i = 0; i < A.n; ++i) {
      bool bad = (pot[(size_t) i] != base_pot[(size_t) i]);
      double w = std::fabs(pot[(size_t) i] - base_pot[(size_t) i]);
      for (int d = 0; d < 3; ++d) {
        const size_t t = 3 * (size_t) i + (size_t) d;
        if (frc[t] != base_frc[t]) bad = true;
        w = std::max(w, std::fabs(frc[t] - base_frc[t]));
      }
      if (bad) {
        ++nbad;
        if (firsti < 0) firsti = i;
        worst = std::max(worst, w);
      }
    }
    long long nbad_all = 0;
    MPI_Allreduce(&nbad, &nbad_all, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (nbad_all != 0)
      fail("%s: excursion %.4f cells (epoch %lld) changed the answer for %lld atoms world-wide "
           "(this rank %lld, first local atom %d, worst |delta| %.6e). The excursion is a "
           "SUPERSET parameter: widening a producer region cannot move a leaf's owner, its "
           "partials, or the order they are summed in, so the result must be BITWISE identical "
           "to %.4f cells'.",
           tag, cells, sched.epoch(), nbad_all, nbad, firsti, worst, c0);
  }

  // NOT "at least two rebuilds HERE" any more, and the reason is a real property
  // of the tight regions rather than a weakened gate. On a coarse axis (the L1
  // config's 4 leaf cells) the atoms' own 1.5-cell excursion already covers the
  // whole axis, and a whole axis never grows again -- so exactly one rebuild is
  // all that exists to exercise. Under the old integer margin the counter kept
  // climbing past the axis and manufactured rebuilds that changed nothing. The
  // "rebuild on top of an existing schedule" requirement is therefore asserted
  // ONCE for the whole sweep (g_march_multi, checked in main), where the finer
  // grids supply it.
  if (nrebuild >= 2) ++g_march_multi;
  // The other half of the point of O1: most sub-cell steps must be ABSORBED. A
  // march that rebuilt on every step would satisfy the invariance assertion
  // above while proving the tight regions gained nothing.
  if (nquiet < 2)
    fail("%s: the march absorbed only %d of %zu excursion steps without rebuilding -- tight "
         "regions are supposed to make the rebuild rare, and a march that always rebuilds cannot "
         "detect a hysteresis that stopped working",
         tag, nquiet, ladder.size());
  if (verbose && me == 0)
    std::printf("      excursion march: %.3f -> %.3f cells in 1/3-cell steps, %d rebuilds / %d "
                "absorbed, result bitwise invariant\n",
                c0, ladder.back(), nrebuild, nquiet);
}

// ===========================================================================
// TASK 7: head/tail configuration matrix (M5, brief-section14 gates)
// ===========================================================================
//
// T5 above fixed head=1 / tail=sample_tail(1,8,...) for every (config, grid,
// mix): it gates the PLUMBING (inject -> reduce -> upward -> lateral ->
// downward -> scatter -> eval), not the head/tail SPLIT itself -- head 1 is
// only ever exercised as "some deterministic modes exist", never swept wide
// or narrow, and never checked for the properties that make the split
// UNBIASED rather than merely plumbed correctly. This section adds:
//
//   - a head-width SWEEP: no head (pure sampling), head 0 (the single m=0
//     mode -- exercises the head's box-factorised evaluator with the
//     smallest possible head), head 2 (partial, non-trivial), and head 4 ==
//     radius (the FULL head, where sample_tail's tail-support is legally
//     empty and p == 0 is the only legal tail size -- see rbdmk.cpp:381-397's
//     "head swallowed M_D+" branch, which this reaches);
//
//   - [F14] the RENORMALISATION gate: sample_tail() renormalises pi over
//     M_D+ \ H(n), not over M_D+ (see its header comment and source at
//     rbdmk_near.cpp:191-224). check_renorm() draws a batch from
//     sample_tail(n, p, seed) and, for each DRAWN mode, checks its pi_pair
//     against an INDEPENDENTLY enumerated half_entry.pi_pair/mass -- reading a
//     value sample_tail actually produced and comparing it to a mass
//     sample_tail never saw. (An earlier version summed pi_pair/mass over the
//     same enumeration that computed mass, which is 1 for any filter and any
//     pi_pair values and reads nothing sample_tail produced; kept as a
//     same-function sanity identity, not the gate itself.);
//
//   - the NO-DOUBLE-COUNT gate: the estimator's unbiasedness (see
//     RbdmkNear::sample_tail's header comment, "E[F] = sum_H f_m + sum_T
//     pi'_m * (f_m/pi'_m) = sum_{M_D+} f_m") depends on the head and tail
//     channels contributing to DISJOINT mode sets, never both to the same
//     mode. Tested by running ONE combined pipeline pass (both channels
//     through the SAME tree, SAME incoming leaf fields), then calling
//     eval_from_incoming a second and third time with only one channel's
//     incoming field non-null -- so the "head-only" and "tail-only" energies
//     come from the SAME distributed run, not a second pipeline invocation --
//     and asserting their FP64 sum reproduces the combined call at 1e-12
//     (pure reassociation of the same two additive contributions);
//
//   - the MODE-SET PARTITION gate: H(n) and the tail-support set (M_D+ \ H(n)
//     precisely as sample_tail's own filter constructs it) must union to
//     M_D+ and intersect in nothing, BY INTEGER MODE TRIPLE -- the structural
//     guarantee the two gates above are unbiased CONSEQUENCES of.
//
// WHY A DIFFERENT eps. T5's near field (eps=1e-6) has radius=16, |M_D+|=10189
// -- "largest legal n" (the full head) there needs >10000 modes per level,
// times (config x grid x head_n): not a tractable matrix. eps=0.1 gives
// radius=4, |M_D+|=243 (measured: H(0)=1, H(1)=14, H(2)=63, H(3)=168,
// H(4)=243==|M_D+|), so the full head is reachable and every case costs
// O(100) modes, not O(10000). RbdmkNear::init depends only on K.c (from eps)
// and K.h0 (== rc); it does not depend on tree depth, so this eps applies
// identically to every geometry below.
//
// WHY ONLY 2 GEOMETRIES. The matrix multiplies (config x grid x head_n); T5
// already covers 6 configs x the whole factorization ladder for the
// PLUMBING. This reuses L1 (depth 1, the degenerate tree with no upward/
// downward edge) and L2-shift (depth 2, nonzero boxlo, permuted rank map)
// from the T5 cases above -- one geometry with the upward/downward edge and
// one without, plus the boxlo/permutation stress T5 already validated is
// orthogonal to the split. The other four T5 configs vary nroot or add
// empty-node clustering, neither of which the head/tail split interacts
// with, so they would multiply runtime without adding coverage of anything
// new to THIS gate.

// Chosen so the full head (n == radius) is O(100) modes; see the rationale
// above. Verified against the production init()/head_size() at the top of
// the Task 7 main() block below (not merely asserted here) in case a future
// change to prolc180's table or RbdmkNear::init moves the radius.
const double kHeadEps = 0.1;
// -1 = no head (pure sampling, "tail only"); 0/2/3 = partial heads (§15F: the
// brief's matrix asks for head 0/3/4/5 by name); 4 == radius (full head).
// head=5 is DELIBERATELY ABSENT: at this eps radius==4, so n=5 exceeds
// |M_D+|'s mode cube (head_size(5) would ask for modes outside M_D+) and is
// not a legal head width for this harness -- see the Task-6 closeout report
// for the eps=1.0e-4 (production) probe that confirms head=5 IS legal there
// (radius=11, head_size(5)=666 << |half|=3562) but is out of scope for this
// file's deliberately-small eps (see "WHY A DIFFERENT eps" above).
const int kHeadWidths[] = {-1, 0, 2, 3, 4};
const int kHeadP = 12;                      // tail batch size, where a tail exists
const uint64_t kHeadSeed = 0xDECAF123ULL;
// A separate draw, sized to reach many of the ~180-242 tail-support modes at
// n=0/2 (see check_renorm): only DRAWN modes can be checked against
// sample_tail's own output, so this wants breadth, not the small per-case
// tail batch kHeadP uses for pipeline runtime.
const int kRenormCheckP = 400;
const uint64_t kRenormCheckSeed = 0xB16B00B5ULL;

// SEPARATE from T5's kFloatGate, on purpose, by the SAME rule T5 derived it
// with (2x the measured multi-rank worst): this matrix's mode content
// (eps=0.1's coarser, higher-variance-per-mode set) and head widths are not
// the ones kFloatGate/kFloatMeasuredWorst were measured over, so reusing
// that constant would be gating a different experiment against a number
// derived from this one's neighbour.
//
// [review r2, Important #2] An EARLIER version of this constant was 3e-6,
// derived from an ENERGY outlier of 1.286e-06 at np=3 (L2-shift/1x1x3/head0)
// while pot/force on that SAME case stayed ~1.5e-7 -- a real effect, but the
// wrong fix: relU was normalised by |Uref| (the NET, partially-cancelled
// energy), so its relative error could legitimately run far above the
// per-atom error that fed it, for reasons having nothing to do with the
// pipeline. Fixed by normalising relU by sum_i |0.5*q_i*rpot_i| instead (the
// sum of magnitudes, not their signed sum) -- see the comment where sUref is
// computed in run_headtail_case. Energy is now COMMENSURATE with pot/force
// (measured worst 1.9e-8, an order of magnitude BELOW pot/force, not above),
// so one gate serves all three metrics, each tracked separately (w_f_ht_pot/
// frc/U below) so a future outlier in any one of them is visible by name
// rather than hidden behind a collapsed max.
//
// Measured over the full np ladder 1 3 4 6 7 9 12 27, ALL THREE metrics,
// AFTER the normalisation fix: worst fp32 is 3.023e-07 (pot, np=12,
// L1/1x1x12/head-1) -- force and energy stayed below that at every np. 2x
// that, rounded up, is 7e-7.
//
// RE-DERIVED FOR THE FP32-UNIFORM HEAD (2026-08-10), and this is the one gate in
// the tree suite that genuinely had to move. With an FP64 head, this matrix's
// head-bearing cases were gated at kDoubleGate (1e-12) and the FP32 number was
// the tail's 3.023e-07. With the head at FP32 they are FP32-class cases measured
// against the PRODUCTION FP64 serial evaluators, so this constant now bounds the
// FP32 head's own error and not just the tail's. Re-measured over the full np
// ladder (1 3 4 6 7 9 12 27), all three metrics, both matrices:
//     pot 9.404e-07 [L1/2x2x3/head4]  force 9.233e-07 [L1/6x2x1/head3]
//     energy 5.439e-08
// 2x the worst (9.404e-07), rounded up on the round-number ladder, is 2e-6.
//
// SANITY AGAINST THE INDEPENDENT PREDICTION, because a re-derived constant that
// nobody cross-checks is just a loosened one: fp32head-experiment.md §3.2
// measured the FP32 head's k-space force error at 2.0e-07 - 3.8e-07 relative
// RMS. The quantity here is a MAX-relative deviation (worst per-atom component
// over the largest component), which for this error class runs a few times the
// RMS -- so 9.2e-07 max-rel is the same number as ~2-3e-07 RMS, i.e. the
// experiment's band, not a new error class. Anything an order above this would
// have been a STOP.
#ifdef RBDMK_HEAD_FP64_ORACLE
const double kFloatMeasuredWorstHT = 3.03e-07;    // measured 3.023e-07; rounded up so an
                                                  // unchanged rerun does not retrigger the
                                                  // staleness NOTE on print rounding alone
const double kFloatGateHT = 7e-7;
#else
const double kFloatMeasuredWorstHT = 9.41e-07;    // measured 9.404e-07, rounded up (see above)
const double kFloatGateHT = 2e-6;
#endif

// Per-metric (review r2: do not collapse pot/force/energy into one scalar --
// a metric with different sensitivity, like energy's cancellation, would
// otherwise hide inside a combined max instead of being visible as itself).
Worst w_f_ht_pot, w_f_ht_frc, w_f_ht_U;
Worst w_d_ht_pot, w_d_ht_frc, w_d_ht_U;
Worst w_regroup;

int mode_maxabs(const NearMode &nm)
{
  return std::max(std::abs(nm.m[0]), std::max(std::abs(nm.m[1]), std::abs(nm.m[2])));
}

// [F14, fixed after review r2] THE RENORMALISATION GATE: bind sample_tail's
// OWN OUTPUT to an independently-computed mass. Draw a batch from
// sample_tail(n, p, seed) and, for each DRAWN mode, look it up in half() by
// integer m-triple and assert
//     drawn.pi_pair == half_entry.pi_pair / mass_test
// within 1e-12, where mass_test is THIS function's own enumeration of the
// tail-support mass (half() filtered to max|m| > n) -- computed completely
// independently of sample_tail's internals, so this reads a value
// sample_tail produced and checks it against a mass sample_tail never saw.
//
// The previous version of this check computed mass from an enumeration and
// then summed pi_pair/mass OVER THAT SAME ENUMERATION: sum_S(p)/sum_S(p) == 1
// for ANY filter S and ANY pi_pair values, so it never read anything
// sample_tail produced and could not have failed for the bug class it was
// meant to catch (dividing by the wrong mass in production). Kept below as
// `sum` -- a basic arithmetic sanity identity, not the renormalisation gate.
void check_renorm(const RbdmkNear &N, int n, const char *tag)
{
  std::map<std::array<int, 3>, double> pi_of;    // half()'s OWN pi_pair, keyed by m-triple
  double mass = 0.0;
  long ntail = 0;
  for (const auto &nm : N.half()) {
    pi_of[std::array<int, 3>{nm.m[0], nm.m[1], nm.m[2]}] = nm.pi_pair;
    if (n >= 0 && mode_maxabs(nm) <= n) continue;
    mass += nm.pi_pair;
    ++ntail;
  }
  if (ntail == 0) {
    if (me == 0)
      std::printf("      %s/head%d: tail-support is empty (head covers M_D+) -- renorm check n/a\n",
                  tag, n);
    return;
  }
  if (!(mass > 0.0)) {
    fail("%s/head%d: tail mass is %.3e (<=0) over %ld modes -- sample_tail's renormalisation is "
         "degenerate",
         tag, n, mass, ntail);
    return;
  }

  // Sanity identity ONLY: sum_{tail-support} (pi_pair/mass) == 1 by
  // construction for this enumeration, regardless of whether sample_tail
  // divides by the right mass elsewhere. Catches a corrupted pi_of/mass
  // computation in THIS function, nothing about production.
  double sum = 0.0;
  for (const auto &nm : N.half()) {
    if (n >= 0 && mode_maxabs(nm) <= n) continue;
    sum += nm.pi_pair / mass;
  }
  const double dev = std::fabs(sum - 1.0);
  if (!(dev <= kDoubleGate))
    fail("%s/head%d: sanity identity sum(pi_pair/mass) over this function's OWN enumeration = "
         "%.17g (dev %.3e from 1, tol %.1e) over %ld unique modes -- this function's own mass "
         "computation is broken (not a check on sample_tail)",
         tag, n, sum, dev, kDoubleGate, ntail);

  // THE ACTUAL GATE: sample_tail's drawn pi_pair vs half_entry.pi_pair/mass.
  std::vector<NearMode> drawn;
  N.sample_tail(n, kRenormCheckP, kRenormCheckSeed, drawn);
  if (drawn.empty()) {
    fail("%s/head%d: sample_tail(n=%d, p=%d) returned an empty batch even though the "
         "tail-support has %ld modes -- cannot check its renormalisation against anything",
         tag, n, n, kRenormCheckP, ntail);
    return;
  }
  double worst = 0.0;
  std::set<std::array<int, 3>> unique_drawn;
  for (const auto &nm : drawn) {
    const std::array<int, 3> key{nm.m[0], nm.m[1], nm.m[2]};
    unique_drawn.insert(key);
    const auto it = pi_of.find(key);
    if (it == pi_of.end()) {
      fail("%s/head%d: sample_tail drew mode (%d,%d,%d), which is not in half() at all", tag, n,
           nm.m[0], nm.m[1], nm.m[2]);
      continue;
    }
    const double expect = it->second / mass;
    worst = std::max(worst, std::fabs(nm.pi_pair - expect));
  }
  if (!(worst <= kDoubleGate))
    fail("%s/head%d: sample_tail's drawn pi_pair deviates %.3e (tol %.1e) from THIS function's "
         "independently computed half_entry.pi_pair/mass -- the renormalisation mass sample_tail "
         "divides by does not match the tail-support's own pi_pair sum",
         tag, n, worst, kDoubleGate);
  else if (me == 0)
    std::printf("      %s/head%d: renorm OK, %zu draws / %zu unique modes match "
               "pi_pair/mass to %.3e (tol %.1e); sanity identity sum(pi'/mass)=%.17g (dev %.3e)\n",
               tag, n, drawn.size(), unique_drawn.size(), worst, kDoubleGate, sum, dev);
}

// Structural no-overlap/full-coverage guarantee behind the estimator's
// unbiasedness: H(n) (head_batch's OWN output) and the tail-support set
// (independently, half() filtered to max|m| > n) must partition M_D+ exactly,
// BY INTEGER MODE TRIPLE.
void check_partition(const RbdmkNear &N, int n, const char *tag)
{
  std::vector<NearMode> hb;
  N.head_batch(n, hb);

  std::set<std::array<int, 3>> head_set;
  for (const auto &nm : hb) {
    const std::array<int, 3> key{nm.m[0], nm.m[1], nm.m[2]};
    if (!head_set.insert(key).second)
      fail("%s/head%d: head_batch returned mode (%d,%d,%d) more than once", tag, n, nm.m[0], nm.m[1],
           nm.m[2]);
  }

  long n_head_indep = 0, n_tail_indep = 0;
  for (const auto &nm : N.half()) {
    const std::array<int, 3> key{nm.m[0], nm.m[1], nm.m[2]};
    const bool should_be_head = (n >= 0 && mode_maxabs(nm) <= n);
    const bool in_head_set = head_set.count(key) != 0;
    if (should_be_head != in_head_set)
      fail("%s/head%d: mode (%d,%d,%d) max|m|=%d disagrees between head_batch's own output "
           "(member=%d) and the independent max|m|<=%d predicate (member=%d) -- H(n) and the tail "
           "support (its complement) are not the partition sample_tail relies on",
           tag, n, nm.m[0], nm.m[1], nm.m[2], mode_maxabs(nm), (int) in_head_set, n,
           (int) should_be_head);
    if (should_be_head) ++n_head_indep; else ++n_tail_indep;
  }

  if ((long) hb.size() != n_head_indep)
    fail("%s/head%d: head_batch returned %zu modes but %ld half()-modes independently satisfy "
         "max|m|<=%d",
         tag, n, hb.size(), n_head_indep, n);
  if (N.head_size(n) != (int) hb.size())
    fail("%s/head%d: head_size(%d)=%d disagrees with head_batch(%d).size()=%zu", tag, n, n,
         N.head_size(n), n, hb.size());
  if (n_head_indep + n_tail_indep != (long) N.half().size())
    fail("%s/head%d: |H|=%ld + |tail-support|=%ld != |M_D+|=%zu -- union is not the whole half set",
         tag, n, n_head_indep, n_tail_indep, N.half().size());
  else if (me == 0)
    std::printf("      %s/head%d: partition OK, |H(%d)|=%ld |tail-support|=%ld |M_D+|=%zu\n", tag, n,
               n, n_head_indep, n_tail_indep, N.half().size());
}

// Builds Tr/K/N for the Task 7 matrix at kHeadEps (NOT the T5 gate's 1e-6), so
// the full head stays O(100) modes. Unlike setup_ctx, this does not preset
// C.batch/C.hbatch: head_n varies per case, so run_headtail_case() builds its
// own via head_batch()/sample_tail()/sample() each time.
bool setup_headtail_ctx(const Config &cfg, Ctx &C)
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
  C.K.init(kHeadEps, cfg.rc, cfg.depth);
  C.N.init(C.K);
  return true;
}

// One (config, grid, head_n) case: builds the head/tail batches for head_n,
// runs every non-empty channel through the SAME tree pipeline run_case uses
// (Task 6's run_channel), and:
//   (1) compares energy + per-atom force against the production serial
//       evaluators (eval_level_fast for the head, accumulate for the tail),
//       same batches, at the SAME tolerances run_case uses (fp64 when the
//       tail is absent -- the full-head case -- fp32 otherwise, since the
//       tail's wire is fp32);
//   (2) when BOTH channels are present, reuses THIS RUN's in_tail/in_head
//       leaf fields (no second pipeline run -- see the file header, "does
//       the no-double-count check really use ONE set of incoming fields") to
//       evaluate each channel alone via eval_from_incoming, and checks the
//       FP64-regrouped sum against the combined call's own pot/force/energy
//       at 1e-12 -- the no-double-count gate.
// `full_head_with_p` spells the FULL-HEAD case the OTHER legal way: head_n ==
// radius with a POSITIVE p. RBDMK::setup() permits it and logs "tail batch p=N
// unused"; sample_tail's own idx.empty() early-out then returns an empty batch
// on every step, so the tail is not a channel even though p > 0. That is the
// configuration in which "is the tail active" and "is p positive" DISAGREE, and
// under O3 the disagreement is fatal rather than wasteful -- a tail registered
// on p > 0 becomes the fused packet's routing primary and is never handed an
// input field. The head-only matrix therefore spells it both ways.
void run_headtail_case(const Config &cfg, Ctx &C, const int pg[3], int head_n, bool verbose,
                       bool full_head_with_p = false)
{
  RbdmkTreeGeom G;
  G.init(C.Tr.nroot, C.Tr.L, pg);
  const int nlev = G.nlev();

  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c)
    rank_map[(size_t) c] = cfg.permute_ranks ? (c + 1) % nprocs : c;
  int mycart = -1;
  for (int c = 0; c < nprocs; ++c)
    if (rank_map[(size_t) c] == me) mycart = c;

  char tag[160];
  std::snprintf(tag, sizeof(tag), "%s/%dx%dx%d/head%d%s", cfg.name, pg[0], pg[1], pg[2], head_n,
                full_head_with_p ? "/p>0" : "");

  Atoms A;
  gen_atoms(G, cfg, mycart, me, A);
  const int ndrop_loc = drop_ambiguous(C.Tr, G, A, C.prd, tag);
  AllAtoms X;
  gather_atoms(A, MPI_COMM_WORLD, X);
  {
    long long v[2] = {(long long) ndrop_loc, (long long) A.n}, w[2] = {0, 0};
    MPI_Allreduce(v, w, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    g_dropped += w[0];
    g_compared += w[1];
    if (w[0] > 0) ++g_cases_with_drops;
    if (me == 0 && w[0] * 10 > w[0] + w[1])
      fail("%s: %lld of %lld atoms sit in the ulp-below-a-face shell -- exceeds the 10%% bound", tag,
           w[0], w[0] + w[1]);
  }

  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);
  double e_all[3];
  compute_excursion(G, A, C.prd, mycart, MPI_COMM_WORLD, e_all);
  sched.set_excursion(e_all);

  std::vector<NearMode> hbatch, tbatch;
  if (head_n >= 0) C.N.head_batch(head_n, hbatch);
  // p=0 at the full head, on purpose: RBDMK::setup() (rbdmk.cpp:381-397)
  // configures p<=0 ONLY when the head covers M_D+, and that is the path
  // this must exercise -- not sample_tail's OWN idx.empty() early-out (which
  // fires regardless of p whenever head_n >= radius). Passing kHeadP here
  // would still return an empty tail via idx.empty() and never touch
  // sample_tail's `p <= 0` guard at all.
  const int p_tail = (head_n == C.N.radius && !full_head_with_p) ? 0 : kHeadP;
  if (head_n < 0) C.N.sample(p_tail, kHeadSeed, tbatch);
  else C.N.sample_tail(head_n, p_tail, kHeadSeed, tbatch);

  const bool do_head = !hbatch.empty();
  const bool do_tail = !tbatch.empty();
  if (!do_head && !do_tail) {
    if (me == 0) fail("%s: both channels are empty (head_n=%d)", tag, head_n);
    return;
  }

  // CHANNEL ORDER: tail then head, matching RBDMK::compute() (see run_case's
  // comment above for why this is a correctness requirement, not style).
  //
  // O3: THIS IS THE FUSED PATH, and it is the whole point of running the
  // Sec 15F matrix here -- every head/tail configuration (tail-only, head 0,
  // head 4, the full head at p==0, and the combined cases) has to keep passing
  // through ONE envelope per edge. A configuration with a single active channel
  // still goes through the transport; it simply has one client, which is the
  // "channel-absent configs degrade to single-block packets" branch of the
  // locked design, exercised here rather than argued.
  RbdmkLeafTransport trans;
  RbdmkTreeComm<float> tc_tail;
  RbdmkTreeComm<RbdmkHeadScalar> tc_head;
  RbdmkLeafField<float> in_tail, part_tail;
  RbdmkLeafField<RbdmkHeadScalar> in_head, part_head;
  trans.reset();
  if (do_tail) tc_tail.init(&sched, (int) tbatch.size(), 1LL << 30, &trans);
  if (do_head) tc_head.init(&sched, (int) hbatch.size(), 1LL << 30, &trans);
  trans.init(&sched, 1LL << 30);
  if (do_tail) {
    channel_inject<float>(C, G, A, tbatch, part_tail, false);
    tc_tail.set_reduce_input(part_tail);
  }
  if (do_head) {
    channel_inject<RbdmkHeadScalar>(C, G, A, hbatch, part_head, true);
    tc_head.set_reduce_input(part_head);
  }
  trans.reduce();
  if (do_tail)
    run_channel<float>(C, G, tc_tail, A, X, tbatch, "tail", tag, false, verbose, in_tail, true);
  if (do_head)
    run_channel<RbdmkHeadScalar>(C, G, tc_head, A, X, hbatch, "head", tag, false, verbose,
                                 in_head, true);
  if (do_tail) {
    in_tail.init(G.nlev(), (int) tbatch.size());
    tc_tail.set_scatter_output(in_tail);
  }
  if (do_head) {
    in_head.init(G.nlev(), (int) hbatch.size());
    tc_head.set_scatter_output(in_head);
  }
  trans.scatter();
  if (do_tail) check_pipe_metrics<float>(tc_tail, tag, "tail", MPI_COMM_WORLD);
  if (do_head) check_pipe_metrics<RbdmkHeadScalar>(tc_head, tag, "head", MPI_COMM_WORLD);

  // ---- (1) combined result -----------------------------------------------
  std::vector<double> pot((size_t) std::max(A.n, 1), 0.0), frc((size_t) std::max(A.n, 1) * 3, 0.0);
  C.N.eval_from_incoming(G, A.xw.data(), C.prd, A.q.data(), A.n, tbatch, hbatch,
                         do_tail ? &in_tail : nullptr, do_head ? &in_head : nullptr, pot.data(),
                         frc.data());
  if (C.N.last_eval_visits() != (long long) A.n)
    fail("%s: last_eval_visits() = %lld but this rank owns %d atoms", tag, C.N.last_eval_visits(),
         A.n);

  double Uloc = 0.0;
  for (int i = 0; i < A.n; ++i) Uloc += 0.5 * A.q[(size_t) i] * pot[(size_t) i];
  double U = 0.0;
  MPI_Allreduce(&Uloc, &U, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

  std::vector<long long> atag;
  std::vector<double> apot, afrc;
  gather_results(A.tag, pot, frc, A.n, MPI_COMM_WORLD, atag, apot, afrc);

  // ---- (2) no-double-count: SAME in_tail/in_head, regrouped --------------
  // Only meaningful when both channels exist -- a single-channel case (no
  // head, or full head with p==0) has nothing to double-count.
  if (do_tail && do_head) {
    const std::vector<NearMode> kNoBatch;
    std::vector<double> pot_t((size_t) std::max(A.n, 1), 0.0),
        frc_t((size_t) std::max(A.n, 1) * 3, 0.0);
    std::vector<double> pot_h((size_t) std::max(A.n, 1), 0.0),
        frc_h((size_t) std::max(A.n, 1) * 3, 0.0);
    C.N.eval_from_incoming(G, A.xw.data(), C.prd, A.q.data(), A.n, tbatch, kNoBatch, &in_tail,
                           nullptr, pot_t.data(), frc_t.data());
    C.N.eval_from_incoming(G, A.xw.data(), C.prd, A.q.data(), A.n, kNoBatch, hbatch, nullptr, &in_head,
                           pot_h.data(), frc_h.data());

    double Uloc_t = 0.0, Uloc_h = 0.0, wp_loc = 0.0, wf_loc = 0.0, scp_loc = 0.0, scf_loc = 0.0;
    for (int i = 0; i < A.n; ++i) {
      Uloc_t += 0.5 * A.q[(size_t) i] * pot_t[(size_t) i];
      Uloc_h += 0.5 * A.q[(size_t) i] * pot_h[(size_t) i];
      const double sum_p = pot_t[(size_t) i] + pot_h[(size_t) i];
      wp_loc = std::max(wp_loc, std::fabs(sum_p - pot[(size_t) i]));
      scp_loc = std::max(scp_loc, std::fabs(pot[(size_t) i]));
      for (int d = 0; d < 3; ++d) {
        const double sum_f = frc_t[3 * (size_t) i + (size_t) d] + frc_h[3 * (size_t) i + (size_t) d];
        wf_loc = std::max(wf_loc, std::fabs(sum_f - frc[3 * (size_t) i + (size_t) d]));
        scf_loc = std::max(scf_loc, std::fabs(frc[3 * (size_t) i + (size_t) d]));
      }
    }
    double sum_in[2] = {Uloc_t, Uloc_h}, sum_out[2] = {0.0, 0.0};
    MPI_Allreduce(sum_in, sum_out, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    const double U_t = sum_out[0], U_h = sum_out[1];
    double max_in[4] = {wp_loc, wf_loc, scp_loc, scf_loc}, max_out[4] = {0.0, 0.0, 0.0, 0.0};
    MPI_Allreduce(max_in, max_out, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double scp = max_out[2] > 0.0 ? max_out[2] : 1.0, scf = max_out[3] > 0.0 ? max_out[3] : 1.0;
    const double relp = max_out[0] / scp, relf = max_out[1] / scf;
    const double relU = std::fabs(U - (U_t + U_h)) / (std::fabs(U) > 0.0 ? std::fabs(U) : 1.0);
    w_regroup.note(std::max(std::max(relp, relf), relU), tag);
    if (!(relp <= kDoubleGate))
      fail("%s: no-double-count: sum of per-atom head-only+tail-only POTENTIAL (from THIS run's "
           "in_tail/in_head) deviates %.3e from the combined call's pot (scale %.3e, tol %.1e)",
           tag, relp, scp, kDoubleGate);
    if (!(relf <= kDoubleGate))
      fail("%s: no-double-count: sum of per-atom head-only+tail-only FORCE deviates %.3e from the "
           "combined call (scale %.3e, tol %.1e)",
           tag, relf, scf, kDoubleGate);
    if (!(relU <= kDoubleGate))
      fail("%s: no-double-count: energy(head-only) + energy(tail-only) = %.17g vs the combined "
           "call's %.17g, deviates %.3e (tol %.1e) -- exact regrouping of the SAME run's two "
           "channels must reproduce the combined energy",
           tag, U_t + U_h, U, relU, kDoubleGate);
    else if (verbose)
      std::printf("      %s: no-double-count OK, pot %.3e force %.3e energy %.3e (tol %.1e)\n", tag,
                  relp, relf, relU, kDoubleGate);
  }

  if (me != 0) return;    // no collectives below

  // ---- production serial evaluators, same atoms, same batches -----------
  std::vector<double> rpot((size_t) std::max(X.n, 1), 0.0), rfrc((size_t) std::max(X.n, 1) * 3, 0.0);
  std::vector<Image> I_E;
  if (do_head)
    for (int l = 0; l < nlev; ++l)
      C.N.eval_level_fast(l, C.Tr, I_E, X.xw.data(), X.q.data(), X.n, hbatch, rpot.data(),
                          rfrc.data(), nullptr, true, nullptr);
  if (do_tail)
    C.N.accumulate(C.Tr, I_E, X.xw.data(), X.n, X.q.data(), tbatch, rpot.data(), rfrc.data(), true,
                   nullptr);

  // sUref (the SUM OF MAGNITUDES, not the signed sum) is what the ENERGY
  // comparison below is normalised by -- review r2 [Important #2]: the net
  // energy Uref can be small from cancellation across atoms of both charge
  // signs even when every per-atom term is O(1), which inflated
  // |U-Uref|/|Uref| far past the per-atom pot/force relative error that
  // actually feeds it (measured 1.29e-6 at np=3 vs ~1.5e-7 for pot/force on
  // the SAME case, L2-shift/1x1x3/head0). Normalising by the sum of
  // magnitudes makes the energy metric commensurate with the per-atom
  // error, the same way spot/sfrc below are already a scale derived FROM
  // the reference rather than from the (possibly small) signed quantity.
  double Uref = 0.0, sUref = 0.0;
  for (int i = 0; i < X.n; ++i) {
    const double term = 0.5 * X.q[(size_t) i] * rpot[(size_t) i];
    Uref += term;
    sUref += std::fabs(term);
  }
  if (sUref <= 0.0) sUref = 1.0;

  std::vector<long long> order((size_t) X.n);
  for (int i = 0; i < X.n; ++i) order[(size_t) i] = i;
  std::sort(order.begin(), order.end(),
            [&](long long a, long long b) { return X.tag[(size_t) a] < X.tag[(size_t) b]; });
  auto find_ref = [&](long long t) -> int {
    long long lo = 0, hi = (long long) order.size();
    while (lo < hi) {
      const long long mid = (lo + hi) / 2;
      if (X.tag[(size_t) order[(size_t) mid]] < t) lo = mid + 1;
      else hi = mid;
    }
    if (lo >= (long long) order.size() || X.tag[(size_t) order[(size_t) lo]] != t) return -1;
    return (int) order[(size_t) lo];
  };

  if ((int) atag.size() != X.n) {
    fail("%s: %zu per-atom results gathered but the world has %d atoms", tag, atag.size(), X.n);
    return;
  }

  double spot = 0.0, sfrc = 0.0;
  for (int i = 0; i < X.n; ++i) {
    spot = std::max(spot, std::fabs(rpot[(size_t) i]));
    for (int d = 0; d < 3; ++d) sfrc = std::max(sfrc, std::fabs(rfrc[3 * (size_t) i + d]));
  }
  if (spot <= 0.0) spot = 1.0;
  if (sfrc <= 0.0) sfrc = 1.0;

  double wp = 0.0, wf = 0.0;
  for (size_t t = 0; t < atag.size(); ++t) {
    const int r = find_ref(atag[t]);
    if (r < 0) {
      fail("%s: atom tag %lld was returned by the pipeline but is not in the gathered world set",
           tag, atag[t]);
      return;
    }
    wp = std::max(wp, std::fabs(apot[t] - rpot[(size_t) r]));
    for (int d = 0; d < 3; ++d)
      wf = std::max(wf, std::fabs(afrc[3 * t + (size_t) d] - rfrc[3 * (size_t) r + (size_t) d]));
  }
  const double relp = wp / spot, relf = wf / sfrc;
  // relU now normalised by sUref (sum of |term|), not |Uref| -- see the
  // comment above sUref's computation. Commensurate with relp/relf, so all
  // three now share ONE tight gate (review r2 [Important #2]) instead of
  // energy needing a separately-inflated tolerance.
  const double relU = std::fabs(U - Uref) / sUref;

  // Full head, p legally 0: no FP32 TAIL in the mix -- but the HEAD is FP32 in a
  // production build, so that alone does not make the case FP64-class. See the
  // same predicate in run_case above.
  const bool fp64_only = !do_tail && !RBDMK_HEAD_IS_FP32;
  const double tol = fp64_only ? kDoubleGate : kFloatGateHT;
  // Per-metric tracking (review r2: "don't collapse three metrics into one
  // scalar") -- each metric gets its OWN Worst so the staleness NOTE below
  // can name which one moved, instead of a combined max hiding it the way it
  // hid the old energy-normalisation bug.
  if (fp64_only) {
    w_d_ht_pot.note(relp, tag);
    w_d_ht_frc.note(relf, tag);
    w_d_ht_U.note(relU, tag);
  } else {
    w_f_ht_pot.note(relp, tag);
    w_f_ht_frc.note(relf, tag);
    w_f_ht_U.note(relU, tag);
  }

  if (!(relp <= tol))
    fail("%s: per-atom POTENTIAL deviates %.3e from the production serial evaluators (scale %.3e, "
         "tol %.1e)",
         tag, relp, spot, tol);
  if (!(relf <= tol))
    fail("%s: per-atom FORCE deviates %.3e from the production serial evaluators (scale %.3e, "
         "tol %.1e)",
         tag, relf, sfrc, tol);
  if (!(relU <= tol))
    fail("%s: ENERGY 1/2 sum q_i Phi_i deviates %.3e (%.17g vs %.17g, scale sum|term|=%.3e, tol "
         "%.1e)",
         tag, relU, U, Uref, sUref, tol);
  if (verbose)
    std::printf("      %s: |H|=%zu |tail|=%zu, pot %.3e force %.3e energy %.3e (tol %.1e)\n", tag,
                hbatch.size(), tbatch.size(), relp, relf, relU, tol);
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
    std::printf("=== test_treepipe (np=%d) ===\n", nprocs);
    std::printf("    gates: fp32 %.1e = 2x the measured multi-rank worst %.3e (Task-1's SERIAL "
                "FP32 loopback floor, for reference only, is %.2e); fp64 %.1e; "
                "intermediates fp32 %.1e / fp64 %.1e\n",
                kFloatGate, kFloatMeasuredWorst, kFloatFloorT1, kDoubleGate, kFloatStructural,
                kDoubleStructural);
    std::fflush(stdout);
  }

  const std::vector<int> gf = factorizations(nprocs);

  const Config cases[] = {
      //  name          boxL     rc  depth boxlo nrand perm  cluster
      {"L1", 80.0, 20.0, 1, 0.0, 40, false, false},
      {"L3", 80.0, 20.0, 3, 0.0, 24, false, false},
      {"L2-shift", 80.0, 20.0, 2, 10.0, 40, true, false},
      {"nroot3-d2", 60.0, 20.0, 2, 0.0, 40, false, false},
      {"nroot5-d2", 100.0, 20.0, 2, 0.0, 40, false, false},
      {"L2-cluster", 80.0, 20.0, 2, 0.0, 40, false, true},
  };
  const Mix mixes[3] = {MIX_TAIL, MIX_HEAD, MIX_BOTH};

  for (const Config &cfg : cases) {
    Ctx C;
    if (!setup_ctx(cfg, C)) continue;
    for (size_t g = 0; g + 2 < gf.size(); g += 3) {
      const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
      if (me == 0) {
        std::printf("  --- %-11s pg=%dx%dx%d ---\n", cfg.name, pg[0], pg[1], pg[2]);
        std::fflush(stdout);
      }
      for (Mix m : mixes) {
        // The intermediate layers gather and re-evaluate the whole level grid on
        // rank 0, which is O(cases x grids x mixes x levels) work in one place.
        // They are run on the FIRST grid of every configuration -- enough to
        // cover every (config, mix, level) once -- while the end-to-end result
        // layer runs on every grid, because that is the layer a decomposition
        // bug shows up in.
        const bool deep = (g == 0);
        const bool verbose = deep && (&cfg == &cases[0]);
        run_case(cfg, C, pg, m, deep, verbose);
      }
      // The margin march (D1). Run on EVERY grid, because what it is for is a
      // producer region that goes wrong once the margin makes it wrap -- which
      // is a property of (grid, n_leaf) and not of the channel mix, so it needs
      // the whole factorization ladder and only one mix (both channels).
      run_excursion_march(cfg, C, pg, g == 0 && &cfg == &cases[0]);
    }
  }

  // =========================================================================
  // TASK 7: head/tail configuration matrix (M5, brief-section14 gates)
  // =========================================================================
  // See the block comment above run_headtail_case() for what this sweeps and
  // why, and why it uses a different eps than the T5 loop above.
  if (me == 0) {
    std::printf("\n=== Task 7: head/tail configuration matrix ===\n");
    std::fflush(stdout);
  }
  {
    RbdmkKernels Khead;
    Khead.init(kHeadEps, 20.0, 1);
    RbdmkNear Nhead;
    Nhead.init(Khead);
    if (me == 0) {
      std::printf("    eps=%.3g radius=%d |M_D+|=%zu  H(0)=%d H(2)=%d H(4)=%d (full)\n", kHeadEps,
                  Nhead.radius, Nhead.half().size(), Nhead.head_size(0), Nhead.head_size(2),
                  Nhead.head_size(4));
      std::fflush(stdout);
    }
    // The "largest-legal-n" case below is n==4; verify that is ACTUALLY the
    // full head for this eps rather than asserting it once in a comment. If a
    // future change to prolc180's table or RbdmkNear::init moves the radius,
    // this fails loudly instead of quietly testing a partial head as if it
    // were the "full head, p=0 legal" case.
    if (Nhead.head_size(4) != (int) Nhead.half().size())
      fail("task7: head_size(4)=%d != |M_D+|=%zu at eps=%.3g -- n=4 is no longer the full head, "
           "so the matrix's largest-legal-n case is not what it claims to be",
           Nhead.head_size(4), Nhead.half().size(), kHeadEps);

    for (int n : kHeadWidths) {
      check_partition(Nhead, n, "task7");
      if (n >= 0 && n < Nhead.radius) check_renorm(Nhead, n, "task7");
    }
  }

  // Two geometries, not all six T5 configs -- see the rationale in the block
  // comment above run_headtail_case().
  const Config hcases[] = {
      //  name          boxL     rc  depth boxlo nrand perm  cluster
      {"L1", 80.0, 20.0, 1, 0.0, 40, false, false},
      {"L2-shift", 80.0, 20.0, 2, 10.0, 40, true, false},
  };

  for (const Config &cfg : hcases) {
    Ctx C;
    if (!setup_headtail_ctx(cfg, C)) continue;
    for (size_t g = 0; g + 2 < gf.size(); g += 3) {
      const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
      if (me == 0) {
        std::printf("  --- %-11s pg=%dx%dx%d ---\n", cfg.name, pg[0], pg[1], pg[2]);
        std::fflush(stdout);
      }
      for (int n : kHeadWidths) {
        const bool verbose = (g == 0) && (&cfg == &hcases[0]);
        run_headtail_case(cfg, C, pg, n, verbose);
        // The full head spelled with a POSITIVE p as well as with p == 0. Both
        // are legal in RBDMK::setup(); only the second is what the pre-O3
        // matrix covered, and the first is the one whose "p > 0 but no tail
        // channel" shape the fused transport has to get right.
        if (n == C.N.radius) run_headtail_case(cfg, C, pg, n, verbose, true);
      }
    }
  }

  // The excursion march is only a rebuild gate if SOME march rebuilt on top of
  // an existing schedule -- see the tail of run_excursion_march for why this is
  // a sweep-level assertion and not a per-march one. EXEMPT AT np=1, where the
  // one slab per axis covers the whole axis from the very first build and there
  // is no coverage left anywhere for a second rebuild to add: the state simply
  // does not exist at one rank, which is also why the RED is asserted at np=6.
  if (nprocs > 1 && g_march_multi == 0)
    fail("no excursion march in the whole sweep rebuilt the schedule twice -- the rebuild-on-top-"
         "of-a-rebuild path was never exercised, and RBDMK_RED_MARGIN_NO_REINIT cannot fire");

  int tot = 0;
  MPI_Allreduce(&failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0) {
    std::printf("  excursion marches with >= 2 rebuilds: %d\n", g_march_multi);
    std::printf("\n  measured worst deviations:\n");
    std::printf("    result   fp32 %.3e  [%s]\n", w_f_result.v, w_f_result.where);
    std::printf("    result   fp64 %.3e  [%s]\n", w_d_result.v, w_d_result.where);
    std::printf("    interm.  fp32 %.3e  [%s]\n", w_f_inter.v, w_f_inter.where);
    std::printf("    interm.  fp64 %.3e  [%s]\n", w_d_inter.v, w_d_inter.where);
    // Per-metric (review r2): pot/force/energy tracked and printed
    // separately rather than collapsed into one "worst of the three" scalar.
    std::printf("    head/tail fp32 pot    %.3e  [%s]\n", w_f_ht_pot.v, w_f_ht_pot.where);
    std::printf("    head/tail fp32 force  %.3e  [%s]\n", w_f_ht_frc.v, w_f_ht_frc.where);
    std::printf("    head/tail fp32 energy %.3e  [%s]\n", w_f_ht_U.v, w_f_ht_U.where);
    std::printf("    head/tail fp64 pot    %.3e  [%s]\n", w_d_ht_pot.v, w_d_ht_pot.where);
    std::printf("    head/tail fp64 force  %.3e  [%s]\n", w_d_ht_frc.v, w_d_ht_frc.where);
    std::printf("    head/tail fp64 energy %.3e  [%s]\n", w_d_ht_U.v, w_d_ht_U.where);
    std::printf("    no-double-count  max  %.3e  [%s]\n", w_regroup.v, w_regroup.where);
    // THE DROP CENSUS, ALWAYS -- an exclusion nobody can see in the log is an
    // exclusion nobody audits.
    std::printf("  atom census: %lld compared, %lld dropped in the ulp-below-a-face shell "
                "(%lld of the cases run dropped anything; each drop was asserted to satisfy the "
                "one-above + ulp-below predicate)\n",
                g_compared, g_dropped, g_cases_with_drops);
    // The gate's own rule, checked against the run: 2x the measured worst. If a run ever
    // exceeds the constant this was derived from, the constant is stale even though the gate
    // still passes -- say so rather than let it drift.
    if (w_f_result.v > kFloatMeasuredWorst)
      std::printf("  NOTE: fp32 result worst %.3e exceeds the recorded kFloatMeasuredWorst "
                  "%.3e -- re-derive kFloatGate as 2x the new measurement (currently %.1e)\n",
                  w_f_result.v, kFloatMeasuredWorst, kFloatGate);
    // Named per metric (review r2), so a NOTE says WHICH of pot/force/energy
    // moved rather than a combined max that could be any of the three.
    if (w_f_ht_pot.v > kFloatMeasuredWorstHT)
      std::printf("  NOTE: head/tail fp32 POT worst %.3e exceeds the recorded "
                  "kFloatMeasuredWorstHT %.3e -- re-derive kFloatGateHT as 2x the new measurement "
                  "(currently %.1e)\n",
                  w_f_ht_pot.v, kFloatMeasuredWorstHT, kFloatGateHT);
    if (w_f_ht_frc.v > kFloatMeasuredWorstHT)
      std::printf("  NOTE: head/tail fp32 FORCE worst %.3e exceeds the recorded "
                  "kFloatMeasuredWorstHT %.3e -- re-derive kFloatGateHT as 2x the new measurement "
                  "(currently %.1e)\n",
                  w_f_ht_frc.v, kFloatMeasuredWorstHT, kFloatGateHT);
    if (w_f_ht_U.v > kFloatMeasuredWorstHT)
      std::printf("  NOTE: head/tail fp32 ENERGY worst %.3e exceeds the recorded "
                  "kFloatMeasuredWorstHT %.3e -- re-derive kFloatGateHT as 2x the new measurement "
                  "(currently %.1e)\n",
                  w_f_ht_U.v, kFloatMeasuredWorstHT, kFloatGateHT);
    std::printf("\n%s (np=%d, %d failure%s)\n", tot ? "FAILED" : "PASSED", nprocs, tot,
                tot == 1 ? "" : "s");
  }
  MPI_Finalize();
  return tot ? 1 : 0;
}
