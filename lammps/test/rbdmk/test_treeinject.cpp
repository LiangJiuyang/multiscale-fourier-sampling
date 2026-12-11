// Gate for Task 1 of the tree-based near-field MPI backend
// (specs/2026-08-07-tree-nearfield-mpi): SERIAL leaf injection + single-pass
// target evaluation. No MPI here -- Task 2 adds the distributed exchange, and
// this file's job is to pin down the mathematics first, on one rank, where a
// disagreement can only be the extraction and not the routing.
//
// The four gates, and why each exists:
//
//   (a) SOURCE.  Inject every atom, then for every near level l sum the leaf
//       blocks over the descendant leaves of each level-l box and compare
//       against a literal `sum_{i in B} q_i exp(-i kappa_l . x_i)` built with
//       std::polar in FP64, ROUNDED TO EACH CHANNEL'S WIRE DTYPE. This is the
//       only check that the injected source phase is the production source phase;
//       it shares nothing with the injector but the coordinates. Tail 1e-5 (it is
//       an FP32 squaring chain), head 5e-7 in a production build (the head channel
//       is FP32 too) and 1e-12 under -DRBDMK_HEAD_FP64_ORACLE. Both head constants
//       are derived from measurement at the assertion.
//
//   (b) TARGET WEIGHTS.  Fill the incoming leaf blocks from a CLOSED FORM --
//       not from injection, not from any aggregation -- and compare
//       eval_from_incoming against a literal application of
//       a_level(a0,l)*pairFactor/(p*pi_pair). Injection cannot mask a folding
//       error here because injection is not in the picture at all. This is the
//       gate that would catch a dropped pairFactor or an a_level applied at
//       the wrong level.
//
//   (c) LOOPBACK.  inject -> literal colleague sum on the INTERIOR grid with
//       production twist_factors -> eval, versus the production serial
//       evaluators (eval_level_fast + accumulate, use_twist=true,
//       xchg=nullptr) on the same atoms and the same batch. The colleague-sum
//       oracle here is written from the twist identity Q(B + L n) = tw(n) Q(B)
//       directly; it calls no tree-backend code. The deviation is RECORDED
//       (it becomes a project constant); the assertion is only a 1e-4 sanity
//       bound, because the binding FP32 floor is measured in Task 6 against
//       one-rank legacy.
//
//   (d) VISITS/AUDIT.  last_eval_visits() == n always; under
//       -DRBDMK_TREE_EVAL_AUDIT the per-atom hit bitmap and the
//       per-(level,channel) contribution counters must all be exactly right.
//       And -- the part that makes (d) worth anything -- a build with
//       -DRBDMK_TREE_EVAL_RED_DOUBLE deliberately evaluates one atom twice and
//       the audit MUST report failure. An audit that cannot fail is not an
//       audit.
//
// Grid conventions, the one thing easy to get wrong here. The production
// evaluators live on the E-grid: (nroot+2)*2^l boxes per axis, index
// floor((y+rc)/h_l), with the periodic halo materialised as pad boxes filled
// by the phase twist. The tree backend lives on the INTERIOR grid: nroot*2^l
// RbdmkTreeGeom cells, with the twist applied at colleague aggregation
// instead. The two are related by i_E = i_interior + 2^l on every axis. This
// test's oracle works on the interior grid and reproduces the pad by hand:
// stepping off the low end means the source is the interior cell +ninner away
// with shift n=-1, which is exactly what pad_by_twist_field does
// (i0 < npad -> j0 = i0 + ninner, n0 = -1).

#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include "rbdmk_treegeom.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace LAMMPS_NS;

namespace {

int failures = 0;

// Deterministic PRNG, so a failure is reproducible.
inline double rnd(uint64_t &s)
{
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return (double) (s >> 11) * (1.0 / 9007199254740992.0);
}

void check(bool ok, const char *what, double got, double tol)
{
  std::printf("    %-46s %10.3e  (tol %7.1e)  %s\n", what, got, tol, ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

// ---- geometry helpers, written from the interface contract ------------------
// u = xw[d]/prd[d] feeding cell_of. The test builds xw in [0,prd) directly, so
// this never sees a boxlo and never wraps.

int cell_at(const RbdmkTreeGeom &G, int l, int d, double xd, double prd_d)
{
  return G.cell_of(l, d, xd / prd_d);
}

long long leaf_of(const RbdmkTreeGeom &G, const double *x, const double *prd)
{
  const int lv = G.near_leaf_level();
  return G.node_id(lv, cell_at(G, lv, 0, x[0], prd[0]), cell_at(G, lv, 1, x[1], prd[1]),
                   cell_at(G, lv, 2, x[2], prd[2]));
}

long long box_at(const RbdmkTreeGeom &G, int l, const double *x, const double *prd)
{
  return G.node_id(l, cell_at(G, l, 0, x[0], prd[0]), cell_at(G, l, 1, x[1], prd[1]),
                   cell_at(G, l, 2, x[2], prd[2]));
}

// Decode a canonical leaf id into its integer cell coordinates.
void leaf_coords(const RbdmkTreeGeom &G, long long id, int c[3])
{
  const int lv = G.near_leaf_level();
  const int ny = G.ncell(lv, 1), nz = G.ncell(lv, 2);
  c[2] = (int) (id % nz);
  c[1] = (int) ((id / nz) % ny);
  c[0] = (int) (id / nz / ny);
}

// Upward pass, done literally: sum every ACTIVE leaf's level-l slice into its
// level-l ancestor. Ancestor index is a right shift because RbdmkTreeGeom's
// parent_index is i>>1 and the levels are uniform.
template <class T>
void leaves_to_level(const RbdmkTreeGeom &G, const RbdmkLeafField<T> &F, int l, int p,
                     std::vector<std::complex<T>> &Q)
{
  const int lv = G.near_leaf_level();
  const long nb = (long) G.ncell(l, 0) * G.ncell(l, 1) * G.ncell(l, 2);
  Q.assign((size_t) nb * p, std::complex<T>(0, 0));
  const int sh = lv - l;
  for (long long id : F.occupied()) {
    int c[3];
    leaf_coords(G, id, c);
    const long long b = G.node_id(l, c[0] >> sh, c[1] >> sh, c[2] >> sh);
    const std::complex<T> *blk = F.find(id, l);
    for (int s = 0; s < p; ++s) Q[(size_t) b * p + s] += blk[s];
  }
}

// Colleague aggregation on the INTERIOR grid with the periodic twist applied
// to the wrapped offsets -- the oracle for gate (c). Written from the twist
// identity, sharing nothing with the tree backend: for a colleague index that
// falls off the low end of an axis the source is the interior cell +ninner
// away and the shift on that axis is -1 (pad_by_twist_field's
// `i0 < npad -> j0 = i0 + ninner, n0 = -1`), and symmetrically at the high
// end. The identity shift is never multiplied in, exactly as production leaves
// tw[13] = (1,0) unapplied.
//
// Precision mirrors production per channel rather than being uniformly FP64:
// production stores the tail's box coefficients as complex<float> and does the
// twist multiply in double before narrowing on the way back in (DenseFloatField
// / SlotDoubleField::add), so T=float reproduces that and T=double is exact.
template <class T>
void colleague_twist(const RbdmkTree &Tr, const RbdmkTreeGeom &G, const RbdmkNear &N, int l,
                     const std::vector<NearMode> &batch, const std::vector<std::complex<T>> &Q,
                     std::vector<std::complex<T>> &A)
{
  const int p = (int) batch.size();
  const int nc[3] = {G.ncell(l, 0), G.ncell(l, 1), G.ncell(l, 2)};
  std::vector<std::complex<float>> tw;
  N.twist_factors(Tr, l, batch, tw);
  A.assign(Q.size(), std::complex<T>(0, 0));
  for (int i0 = 0; i0 < nc[0]; ++i0)
    for (int i1 = 0; i1 < nc[1]; ++i1)
      for (int i2 = 0; i2 < nc[2]; ++i2) {
        std::complex<T> *a = &A[(size_t) G.node_id(l, i0, i1, i2) * p];
        for (int d0 = -1; d0 <= 1; ++d0)
          for (int d1 = -1; d1 <= 1; ++d1)
            for (int d2 = -1; d2 <= 1; ++d2) {
              int j[3] = {i0 + d0, i1 + d1, i2 + d2};
              int nsh[3] = {0, 0, 0};
              for (int d = 0; d < 3; ++d) {
                if (j[d] < 0) {
                  j[d] += nc[d];
                  nsh[d] = -1;
                } else if (j[d] >= nc[d]) {
                  j[d] -= nc[d];
                  nsh[d] = 1;
                }
              }
              const std::complex<T> *src = &Q[(size_t) G.node_id(l, j[0], j[1], j[2]) * p];
              if (nsh[0] == 0 && nsh[1] == 0 && nsh[2] == 0) {
                for (int s = 0; s < p; ++s) a[s] += src[s];
              } else {
                const int shi = ((nsh[0] + 1) * 3 + (nsh[1] + 1)) * 3 + (nsh[2] + 1);
                const std::complex<float> *w = &tw[(size_t) shi * p];
                for (int s = 0; s < p; ++s) {
                  const double wr = (double) w[s].real(), wi = (double) w[s].imag();
                  const double sr = (double) src[s].real(), si = (double) src[s].imag();
                  a[s] += std::complex<T>((T) (wr * sr - wi * si), (T) (wr * si + wi * sr));
                }
              }
            }
      }
}

// Scatter a level-l interior-grid field down to every leaf's level-l slice.
template <class T>
void level_to_leaves(const RbdmkTreeGeom &G, int l, int p, const std::vector<std::complex<T>> &A,
                     const std::vector<long long> &leaves, RbdmkLeafField<T> &F)
{
  const int lv = G.near_leaf_level();
  const int sh = lv - l;
  for (long long id : leaves) {
    int c[3];
    leaf_coords(G, id, c);
    const long long b = G.node_id(l, c[0] >> sh, c[1] >> sh, c[2] >> sh);
    std::complex<T> *blk = F.block(id, l);
    for (int s = 0; s < p; ++s) blk[s] = A[(size_t) b * p + s];
  }
}

// The closed form gate (b) fills incoming blocks with. Deterministic in
// (leaf, level, mode, channel) and unrelated to any physics, so nothing about
// the source side can accidentally make a wrong weight look right.
std::complex<double> closed_form(long leaf, int l, int s, int ch)
{
  const double a = 0.37 * (double) (leaf % 97) + 0.11 * l + 0.023 * s + 1.7 * ch;
  const double r = 0.5 + 0.25 * std::sin(0.13 * (double) leaf + 0.7 * s + 0.9 * l + 0.31 * ch);
  return std::complex<double>(r * std::cos(a), r * std::sin(a));
}

// max |a-b| over the array, normalised by max |b| (so a value that should be
// zero and is not still counts).
double rel_max(const std::vector<double> &a, const std::vector<double> &b)
{
  double scale = 0.0;
  for (double v : b) scale = std::max(scale, std::fabs(v));
  if (scale <= 0.0) scale = 1.0;
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]) / scale);
  return worst;
}

template <class T>
double rel_max_c(const std::vector<std::complex<T>> &a, const std::vector<std::complex<T>> &b)
{
  double scale = 0.0;
  for (const auto &v : b)
    scale = std::max(scale, std::max(std::fabs((double) v.real()), std::fabs((double) v.imag())));
  if (scale <= 0.0) scale = 1.0;
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::fabs((double) a[i].real() - (double) b[i].real()) / scale);
    worst = std::max(worst, std::fabs((double) a[i].imag() - (double) b[i].imag()) / scale);
  }
  return worst;
}

// ---- configurations ---------------------------------------------------------

struct Config {
  const char *name;
  double boxL;
  double rc;
  int depth;
  int natoms;
};

enum Mix { TAIL_ONLY, HEAD_ONLY, BOTH };
const char *mix_name(Mix m)
{
  return m == TAIL_ONLY ? "tail-only(p=8)" : (m == HEAD_ONLY ? "head-only(n=2)" : "both");
}

struct Deviation {
  std::string tag;
  double pot, force;
};
std::vector<Deviation> loopback;

void run_config(const Config &cfg, Mix mix)
{
  std::printf("  --- %s / %s ---\n", cfg.name, mix_name(mix));

  RbdmkTree Tr;
  double box[3] = {cfg.boxL, cfg.boxL, cfg.boxL};
  const int nroot = (int) std::lround(cfg.boxL / cfg.rc);
  const long want = (long) nroot * nroot * nroot * (1L << (3 * cfg.depth));
  Tr.init_topology(box, cfg.rc, (int) want, 1);
  if (Tr.L != cfg.depth) {
    std::printf("    FAIL: got depth %d, wanted %d\n", Tr.L, cfg.depth);
    ++failures;
    return;
  }

  RbdmkKernels K;
  K.init(1e-6, cfg.rc, cfg.depth);
  RbdmkNear N;
  N.init(K);

  RbdmkTreeGeom G;
  const int pg[3] = {1, 1, 1};
  G.init(Tr.nroot, Tr.L, pg);
  const double prd[3] = {cfg.boxL, cfg.boxL, cfg.boxL};
  const int L = G.nlev();

  // Batches. head n=2 needs radius >= 2 to be a real split; the mode radius is
  // derived from the kernel, so check rather than assume.
  const int head_n = 2;
  std::vector<NearMode> batch, hbatch;
  if (mix == TAIL_ONLY) {
    N.sample(8, 0xC0FFEEULL, batch);
  } else if (mix == HEAD_ONLY) {
    N.head_batch(head_n, hbatch);
  } else {
    N.head_batch(head_n, hbatch);
    N.sample_tail(head_n, 8, 0xC0FFEEULL, batch);
  }
  if (mix != TAIL_ONLY && hbatch.empty()) {
    std::printf("    FAIL: empty head batch (radius %d)\n", N.radius);
    ++failures;
    return;
  }
  if (mix != HEAD_ONLY && batch.empty()) {
    std::printf("    FAIL: empty tail batch\n");
    ++failures;
    return;
  }
  const int p = (int) batch.size();
  const int ph = (int) hbatch.size();

  // Atoms, wrapped into [0,prd) by construction.
  uint64_t seed = 0xA5A5A5ULL + (uint64_t) cfg.natoms + (uint64_t) mix * 7919ULL;
  const int n = cfg.natoms;
  std::vector<double> xw(3 * (size_t) n), q((size_t) n);
  for (int i = 0; i < n; ++i) {
    for (int d = 0; d < 3; ++d) xw[3 * (size_t) i + d] = rnd(seed) * cfg.boxL;
    q[i] = (i % 2 ? 1.0 : -1.0) * (0.5 + rnd(seed));
  }

  // ---- injection ------------------------------------------------------------
  RbdmkLeafField<float> src_tail;
  RbdmkLeafField<RbdmkHeadScalar> src_head;
  src_tail.init(L, p);
  src_head.init(L, ph);
  src_tail.begin_step();
  src_head.begin_step();
  if (p > 0) N.inject_tail(G, xw.data(), prd, q.data(), n, batch, src_tail);
  if (ph > 0) N.inject_head(G, xw.data(), prd, q.data(), n, hbatch, src_head);

  // The set of leaves the atoms occupy, derived here rather than read off the
  // field, so gate (a) can also check that occupied() is exactly that set.
  std::vector<long long> leaves;
  {
    std::vector<char> seen;
    const long nlf = G.nnodes(G.near_leaf_level());
    seen.assign((size_t) nlf, 0);
    for (int i = 0; i < n; ++i) {
      const long long id = leaf_of(G, &xw[3 * (size_t) i], prd);
      if (!seen[(size_t) id]) {
        seen[(size_t) id] = 1;
        leaves.push_back(id);
      }
    }
  }
  if (p > 0 && (long) src_tail.occupied().size() != (long) leaves.size()) {
    std::printf("    FAIL: tail occupied() %zu vs %zu atom leaves\n", src_tail.occupied().size(),
                leaves.size());
    ++failures;
  }
  if (ph > 0 && (long) src_head.occupied().size() != (long) leaves.size()) {
    std::printf("    FAIL: head occupied() %zu vs %zu atom leaves\n", src_head.occupied().size(),
                leaves.size());
    ++failures;
  }

  // ---- gate (a): per-level box sums vs a literal std::polar reference -------
  for (int l = 0; l < L; ++l) {
    const double scale = std::ldexp(1.0, l);
    const long nb = (long) G.ncell(l, 0) * G.ncell(l, 1) * G.ncell(l, 2);
    if (p > 0) {
      std::vector<std::complex<float>> got;
      leaves_to_level(G, src_tail, l, p, got);
      std::vector<std::complex<float>> ref((size_t) nb * p, std::complex<float>(0, 0));
      std::vector<std::complex<double>> refd((size_t) nb * p, std::complex<double>(0, 0));
      for (int i = 0; i < n; ++i) {
        const double *x = &xw[3 * (size_t) i];
        const long b = box_at(G, l, x, prd);
        for (int s = 0; s < p; ++s) {
          const double kdotx = scale * (batch[s].kappa0[0] * x[0] + batch[s].kappa0[1] * x[1] +
                                        batch[s].kappa0[2] * x[2]);
          refd[(size_t) b * p + s] += q[i] * std::polar(1.0, -kdotx);
        }
      }
      for (size_t k = 0; k < refd.size(); ++k)
        ref[k] = std::complex<float>((float) refd[k].real(), (float) refd[k].imag());
      const double e = rel_max_c(got, ref);
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "(a) tail Q_l vs literal, l=%d", l);
      check(e <= 1e-5, lbl, e, 1e-5);
    }
    if (ph > 0) {
      // The head channel's wire dtype is RbdmkHeadScalar -- FP32 in production,
      // FP64 under -DRBDMK_HEAD_FP64_ORACLE -- so the literal oracle is summed in
      // DOUBLE and then rounded to the channel's dtype, exactly the way the tail's
      // oracle above is. Comparing an FP32 field against an un-rounded FP64 sum
      // would report the dtype as an error.
      std::vector<std::complex<RbdmkHeadScalar>> got;
      leaves_to_level(G, src_head, l, ph, got);
      std::vector<std::complex<RbdmkHeadScalar>> ref((size_t) nb * ph,
                                                     std::complex<RbdmkHeadScalar>(0, 0));
      std::vector<std::complex<double>> refd((size_t) nb * ph, std::complex<double>(0, 0));
      for (int i = 0; i < n; ++i) {
        const double *x = &xw[3 * (size_t) i];
        const long b = box_at(G, l, x, prd);
        for (int s = 0; s < ph; ++s) {
          const double kdotx = scale * (hbatch[s].kappa0[0] * x[0] + hbatch[s].kappa0[1] * x[1] +
                                        hbatch[s].kappa0[2] * x[2]);
          refd[(size_t) b * ph + s] += q[i] * std::polar(1.0, -kdotx);
        }
      }
      for (size_t k = 0; k < refd.size(); ++k)
        ref[k] = std::complex<RbdmkHeadScalar>((RbdmkHeadScalar) refd[k].real(),
                                               (RbdmkHeadScalar) refd[k].imag());
      const double e = rel_max_c(got, ref);
      char lbl[96];
      std::snprintf(lbl, sizeof(lbl), "(a) head Q_l vs literal, l=%d", l);
      // DERIVED FROM MEASUREMENT, PER BUILD. The quantity is a max-relative (not
      // RMS) deviation of a per-box sum over ~natoms/nbox atoms from an
      // independent double sum rounded to the channel's dtype.
      //   ORACLE (FP64 head) 1e-12: unchanged from before the FP32 conversion.
      //     MEASURED there: 1.18e-14 worst over the four geometries x three
      //     channel mixes x every level -- i.e. still ~2 orders inside the bound,
      //     and unchanged from the pre-conversion binary.
      //   DEFAULT (FP32 head) 5e-7: MEASURED worst 1.700e-07 over the same 4x3
      //     cells and every level (the per-level spread is narrow: 9.15e-08 to
      //     1.70e-07, and it does NOT grow with level, which is the thing worth
      //     checking -- the double phase recurrence is why). GATE = 5e-7, i.e.
      //     2.9x the measured worst, the next round number above the house 2x rule.
#ifdef RBDMK_HEAD_FP64_ORACLE
      const double htol = 1e-12;
#else
      const double htol = 5e-7;
#endif
      check(e <= htol, lbl, e, htol);
    }
  }

  // ---- gate (b): target-only weight oracle ---------------------------------
  {
    RbdmkLeafField<float> in_tail;
    RbdmkLeafField<RbdmkHeadScalar> in_head;
    in_tail.init(L, p);
    in_head.init(L, ph);
    in_tail.begin_step();
    in_head.begin_step();
    for (long long id : leaves)
      for (int l = 0; l < L; ++l) {
        if (p > 0) {
          std::complex<float> *b = in_tail.block(id, l);
          for (int s = 0; s < p; ++s) {
            const std::complex<double> v = closed_form(id, l, s, 0);
            b[s] = std::complex<float>((float) v.real(), (float) v.imag());
          }
        }
        if (ph > 0) {
          // Rounded to the head channel's dtype on the store, like the tail above.
          std::complex<RbdmkHeadScalar> *b = in_head.block(id, l);
          for (int s = 0; s < ph; ++s) {
            const std::complex<double> v = closed_form(id, l, s, 1);
            b[s] = std::complex<RbdmkHeadScalar>((RbdmkHeadScalar) v.real(),
                                                 (RbdmkHeadScalar) v.imag());
          }
        }
      }

    std::vector<double> pot((size_t) n, 0.0), frc(3 * (size_t) n, 0.0);
    N.eval_from_incoming(G, xw.data(), prd, q.data(), n, batch, hbatch, p > 0 ? &in_tail : nullptr,
                         ph > 0 ? &in_head : nullptr, pot.data(), frc.data());

    // Independent literal weight application. std::polar for the target phase,
    // the folded weight written out in full.
    std::vector<double> lpot((size_t) n, 0.0), lfrc(3 * (size_t) n, 0.0);
    for (int i = 0; i < n; ++i) {
      const double *x = &xw[3 * (size_t) i];
      const long long id = leaf_of(G, x, prd);
      for (int l = 0; l < L; ++l) {
        const double scale = std::ldexp(1.0, l);
        for (int ch = 0; ch < 2; ++ch) {
          const std::vector<NearMode> &bt = (ch == 0) ? batch : hbatch;
          const int np = (int) bt.size();
          if (np == 0) continue;
          for (int s = 0; s < np; ++s) {
            const NearMode &nm = bt[s];
            if (nm.pi_pair <= 0.0) continue;
            std::complex<double> A = closed_form(id, l, s, ch);
            // BOTH wires are FP32 in a production build; round the oracle the same
            // way each channel's storage does, per channel, so the dtype is never
            // reported as an error. (Under -DRBDMK_HEAD_FP64_ORACLE the head cast
            // below is the identity.)
            if (ch == 0)
              A = std::complex<double>((double) (float) A.real(), (double) (float) A.imag());
            else
              A = std::complex<double>((double) (RbdmkHeadScalar) A.real(),
                                       (double) (RbdmkHeadScalar) A.imag());
            const double kl[3] = {scale * nm.kappa0[0], scale * nm.kappa0[1],
                                  scale * nm.kappa0[2]};
            const double kdotx = kl[0] * x[0] + kl[1] * x[1] + kl[2] * x[2];
            const std::complex<double> Z =
                RbdmkNear::a_level(nm.a0, l) * std::polar(1.0, kdotx) * A;
            const bool is_zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
            const double w = (is_zero ? 1.0 : 2.0) / ((double) np * nm.pi_pair);
            lpot[(size_t) i] += w * Z.real();
            for (int d = 0; d < 3; ++d)
              lfrc[3 * (size_t) i + d] += q[i] * w * Z.imag() * kl[d];
          }
        }
      }
    }
    // The tail's target phase is the production FP32 squaring chain; the oracle
    // uses FP64 std::polar, so the floor here is the chain, not the weights.
    // DERIVED FROM MEASUREMENT, PER CHANNEL AND PER BUILD.
    //   tail present: 2e-5, UNCHANGED -- the floor there is the production FP32
    //     squaring chain for the target phase against the oracle's FP64
    //     std::polar, not the weights, and it is a standing project constant.
    //     (MEASURED after the FP32-head conversion: worst 2.35e-07, so the head
    //     going FP32 did not move this row at all.)
    //   head only, ORACLE build: 1e-12, unchanged. MEASURED 1.61e-15 worst.
    //   head only, DEFAULT build: 1e-6 -- the head's target algebra is now FP32
    //     against an FP64 std::polar oracle, i.e. exactly the situation the tail
    //     row is in. MEASURED worst 2.838e-07 (potential) / 1.836e-07 (force)
    //     over the four geometries. GATE = 1e-6, i.e. 3.5x the measured worst.
#ifdef RBDMK_HEAD_FP64_ORACLE
    const double tol = (p > 0) ? 2e-5 : 1e-12;
#else
    const double tol = (p > 0) ? 2e-5 : 1e-6;
#endif
    // The RED build evaluates one atom twice ON PURPOSE, so its pot/force are
    // wrong by construction; only gate (d) is meaningful there.
    (void) tol;
#ifndef RBDMK_TREE_EVAL_RED_DOUBLE
    check(rel_max(pot, lpot) <= tol, "(b) weight oracle: potential", rel_max(pot, lpot), tol);
    check(rel_max(frc, lfrc) <= tol, "(b) weight oracle: force", rel_max(frc, lfrc), tol);
#endif
  }

  // ---- gate (c): full serial loopback vs the production evaluators ----------
  {
    // Production reference: same atoms, same batches, twist path, no exchange.
    std::vector<double> rpot((size_t) n, 0.0), rfrc(3 * (size_t) n, 0.0);
    std::vector<Image> I_E;    // empty: use_twist ignores it
    if (ph > 0)
      for (int l = 0; l < L; ++l)
        N.eval_level_fast(l, Tr, I_E, xw.data(), q.data(), n, hbatch, rpot.data(), rfrc.data(),
                          nullptr, true, nullptr);
    if (p > 0)
      N.accumulate(Tr, I_E, xw.data(), n, q.data(), batch, rpot.data(), rfrc.data(), true,
                   nullptr);

    // Tree path: upward sum, colleague aggregation with the twist, scatter,
    // single-pass eval.
    RbdmkLeafField<float> in_tail;
    RbdmkLeafField<RbdmkHeadScalar> in_head;
    in_tail.init(L, p);
    in_head.init(L, ph);
    in_tail.begin_step();
    in_head.begin_step();
    for (int l = 0; l < L; ++l) {
      if (p > 0) {
        std::vector<std::complex<float>> Q, A;
        leaves_to_level(G, src_tail, l, p, Q);
        colleague_twist(Tr, G, N, l, batch, Q, A);
        level_to_leaves(G, l, p, A, leaves, in_tail);
      }
      if (ph > 0) {
        std::vector<std::complex<RbdmkHeadScalar>> Q, A;
        leaves_to_level(G, src_head, l, ph, Q);
        colleague_twist(Tr, G, N, l, hbatch, Q, A);
        level_to_leaves(G, l, ph, A, leaves, in_head);
      }
    }
    std::vector<double> tpot((size_t) n, 0.0), tfrc(3 * (size_t) n, 0.0);
    N.eval_from_incoming(G, xw.data(), prd, q.data(), n, batch, hbatch, p > 0 ? &in_tail : nullptr,
                         ph > 0 ? &in_head : nullptr, tpot.data(), tfrc.data());

    const double ep = rel_max(tpot, rpot), ef = rel_max(tfrc, rfrc);
    (void) ep;
    (void) ef;
#ifndef RBDMK_TREE_EVAL_RED_DOUBLE
    check(ep <= 1e-4, "(c) loopback vs production: potential", ep, 1e-4);
    check(ef <= 1e-4, "(c) loopback vs production: force", ef, 1e-4);
    loopback.push_back({std::string(cfg.name) + "/" + mix_name(mix), ep, ef});
#endif

    // ---- gate (d): visits + audit ------------------------------------------
    const long long visits = N.last_eval_visits();
#ifdef RBDMK_TREE_EVAL_RED_DOUBLE
    // RED build: the evaluator deliberately visits one atom twice. The audit
    // must NOTICE. A green here in the RED build would mean the audit is
    // decorative.
    const bool tripped = (visits != (long long) n) && !N.last_eval_audit().ok();
    std::printf("    %-46s visits=%lld (n=%d) audit_ok=%d  %s\n", "(d) RED double-eval trips audit",
                visits, n, (int) N.last_eval_audit().ok(), tripped ? "ok" : "FAIL");
    if (!tripped) ++failures;
#else
    check(visits == (long long) n, "(d) last_eval_visits() == n", (double) (visits - n), 0.5);
#ifdef RBDMK_TREE_EVAL_AUDIT
    const RbdmkEvalAudit &au = N.last_eval_audit();
    check(au.ok(), "(d) audit bitmap + per-(level,channel) counters", au.ok() ? 0.0 : 1.0, 0.5);
#endif
#endif
  }

  // ---- epoch semantics: a second step touching fewer leaves must SHRINK
  // occupied(). The whole point of begin_step() is that it resets the ACTIVE id
  // set rather than accumulating history across steps: occupied() is what a
  // comm layer turns into a send list, so a stale id from last step is a
  // message carrying last step's charge.
  if (p > 0) {
    const size_t before = src_tail.occupied().size();
    const long long bytes_before = src_tail.bytes();
    const int nfew = std::max(1, n / 8);
    src_tail.begin_step();
    if (!src_tail.occupied().empty()) {
      std::printf("    FAIL: begin_step() left %zu active leaves\n", src_tail.occupied().size());
      ++failures;
    }
    if (src_tail.find(leaves[0], 0) != nullptr) {
      std::printf("    FAIL: find() sees a leaf that begin_step() deactivated\n");
      ++failures;
    }
    N.inject_tail(G, xw.data(), prd, q.data(), nfew, batch, src_tail);
    const size_t after = src_tail.occupied().size();
    const bool ok = after < before && after > 0;
    std::printf("    %-46s %zu -> %zu  %s\n", "(e) begin_step shrinks occupied()", before, after,
                ok ? "ok" : "FAIL");
    if (!ok) ++failures;
    // The memory guard's contract: bytes() covers at least the live blocks.
    // (It is NOT monotone across begin_step -- the flat array is reused but the
    // hash sheds its nodes -- so this is the invariant, not "never shrinks".)
    const long long live =
        src_tail.nactive() * src_tail.width() * (long long) sizeof(std::complex<float>);
    if (src_tail.bytes() < live || bytes_before <= 0) {
      std::printf("    FAIL: bytes() %lld < live %lld (before %lld)\n", src_tail.bytes(), live,
                  bytes_before);
      ++failures;
    }
    // slot order: occupied()[k] must be the leaf in slot k, i.e. re-finding an
    // id must land on the block the injector wrote.
    for (size_t k = 0; k < src_tail.occupied().size(); ++k)
      if (src_tail.find(src_tail.occupied()[k], 0) == nullptr) {
        std::printf("    FAIL: occupied()[%zu] not findable\n", k);
        ++failures;
        break;
      }
  }
}

// RED for the geometry guard. eval_from_incoming and the injectors derive
// their slot offsets from the FIELD's (nlev, p) but index with the BATCH's
// size, so a mismatched field reads/writes the wrong mode slots and runs off
// the end of the last active leaf -- silently, and invisibly to the audit,
// which counts blocks found rather than their width. The guard aborts; proving
// it aborts needs a subprocess, so the test re-execs itself with a flag.
// mode 0 = tail eval, 1 = head eval, 2 = tail inject (the write side, where a
// missing guard corrupts memory rather than merely reading it).
void run_mismatch(int mode)
{
  RbdmkTree Tr;
  double bx[3] = {80.0, 80.0, 80.0};
  Tr.init_topology(bx, 20.0, 4 * 4 * 4 * 8 * 8, 1);    // nroot 4, L=2
  RbdmkKernels K;
  K.init(1e-6, 20.0, 2);
  RbdmkNear N;
  N.init(K);
  RbdmkTreeGeom G;
  const int pg[3] = {1, 1, 1};
  G.init(Tr.nroot, Tr.L, pg);
  const double prd[3] = {80.0, 80.0, 80.0};
  std::vector<NearMode> batch, hbatch;
  N.sample(8, 1ULL, batch);
  N.head_batch(2, hbatch);
  const int n = 4;
  std::vector<double> xw(3 * n, 1.0), q((size_t) n, 1.0), pot((size_t) n, 0.0),
      frc(3 * (size_t) n, 0.0);

  RbdmkLeafField<float> jt;
  RbdmkLeafField<RbdmkHeadScalar> jh;
  // Deliberately WRONG widths: one mode short of the batch.
  jt.init(G.nlev(), (int) batch.size() - 1);
  jh.init(G.nlev(), (int) hbatch.size() - 1);
  jt.begin_step();
  jh.begin_step();
  if (mode == 2) {
    N.inject_tail(G, xw.data(), prd, q.data(), n, batch, jt);
  } else if (mode == 0) {
    for (long long id : {0LL, 1LL}) { jt.block(id, 0); jt.block(id, 1); }
    N.eval_from_incoming(G, xw.data(), prd, q.data(), n, batch, {}, &jt, nullptr, pot.data(),
                         frc.data());
  } else {
    for (long long id : {0LL, 1LL}) { jh.block(id, 0); jh.block(id, 1); }
    N.eval_from_incoming(G, xw.data(), prd, q.data(), n, {}, hbatch, nullptr, &jh, pot.data(),
                         frc.data());
  }
  std::printf("      mode %d returned WITHOUT aborting\n", mode);    // must not be reached
}

}    // namespace

int main(int argc, char **argv)
{
  if (argc > 2 && std::string(argv[1]) == "--mismatch") {
    run_mismatch(std::atoi(argv[2]));
    return 0;    // guard did not fire -> the parent sees a clean exit and FAILS
  }

  const Config configs[] = {
      // name      boxL    rc  depth  natoms
      {"depth1", 80.0, 20.0, 1, 300},    // nroot 4, L=1  (the L=1 case)
      {"depth2", 80.0, 20.0, 2, 300},    // nroot 4, L=2
      {"nroot8", 80.0, 10.0, 1, 300},    // nroot 8, L=1
      {"L3", 80.0, 20.0, 3, 300},        // nroot 4, L=3  (the L=3 case)
  };
  const Mix mixes[] = {TAIL_ONLY, HEAD_ONLY, BOTH};

  std::printf("=== test_treeinject (serial) ===\n");
#ifdef RBDMK_TREE_EVAL_AUDIT
  std::printf("    build: RBDMK_TREE_EVAL_AUDIT\n");
#endif
#ifdef RBDMK_TREE_EVAL_RED_DOUBLE
  std::printf("    build: RBDMK_TREE_EVAL_RED_DOUBLE (audit MUST trip)\n");
#endif
  for (const Config &c : configs)
    for (Mix m : mixes) run_config(c, m);

  // ---- (f) RED: a leaf field whose width disagrees with the batch must ABORT,
  // not quietly read/write the wrong mode slots.
  std::printf("  --- (f) geometry guard ---\n");
  for (int mode = 0; mode < 3; ++mode) {
    std::string cmd = std::string("'") + argv[0] + "' --mismatch " + std::to_string(mode) +
                      " >/dev/null 2>&1";
    const int rc = std::system(cmd.c_str());
    const bool aborted = (rc != 0);
    std::printf("    %-46s rc=%d  %s\n",
                mode == 2 ? "(f) inject_tail aborts on width mismatch"
                          : (mode == 0 ? "(f) eval aborts on tail width mismatch"
                                       : "(f) eval aborts on head width mismatch"),
                rc, aborted ? "ok" : "FAIL");
    if (!aborted) ++failures;
  }

  std::printf("\n  measured gate-(c) loopback deviation (project constants):\n");
  double wp = 0.0, wf = 0.0;
  for (const Deviation &d : loopback) {
    std::printf("    %-28s pot %9.3e   force %9.3e\n", d.tag.c_str(), d.pot, d.force);
    wp = std::max(wp, d.pot);
    wf = std::max(wf, d.force);
  }
  std::printf("    %-28s pot %9.3e   force %9.3e\n", "WORST", wp, wf);

  std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
