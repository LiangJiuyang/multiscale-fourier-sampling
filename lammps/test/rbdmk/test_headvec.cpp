// PAIRED NUMERICS GATE for the vectorized near-field head kernels
// (.superpowers/sdd/2026-08-10-tree-comm-opt, task-vec).
//
// WHAT IT MEASURES, AND WHY IT IS NOT A TOLERANCE TEST.
//
// Vectorizing reorders arithmetic, so bitwise identity with the scalar kernels
// is NOT the standard and is not claimed. What IS claimed is that the reordering
// is a ROUNDING-LEVEL difference and nothing else -- i.e. that the difference
// sits at the channel's own floor and does not grow with the problem. This file
// measures that floor and prints it, and only then asserts a bound derived from
// the measurement (documented per row below).
//
// WHY IT RUNS BOTH PATHS IN ONE PROCESS. RbdmkNear::set_vec_mode() switches the
// head kernel between the legacy scalar code and the vectorized code at runtime,
// so both sides see the SAME atoms, the SAME batch, the SAME incoming
// coefficients and the same everything else. Two binaries, or two runs, could
// not promise that about an importance-sampled estimator.
//
// THE THREE ROWS, in the order a failure should be read:
//   (1) inject_head, leaf-block coefficients. The most direct comparison there
//       is: the injected Q_{l,s} both ways. Per slot the arithmetic is
//       identical, so the only difference is that the vectorized path sums a
//       leaf's atoms in an SoA scratch and adds to the block once, instead of
//       one += per atom. This is a plain summation-order difference and lands at
//       ~1e-16 relative.
//   (2) eval_from_incoming, potential and force. Adds two more reorderings: w0
//       folded into A once per (leaf, level) rather than multiplied per (atom,
//       mode), and each atom's mode sum carried in a register instead of a
//       memory accumulator. Still FP64 end to end.
//   (3) the same at mode 1 (the PORTABLE inner kernels) against mode 2 (the
//       AVX-512 ones). These are written to be algebraically identical
//       expression by expression, so this row is the tightest of the three and
//       is the one that would catch an intrinsic transcribed wrongly -- a
//       swapped fnmadd/fmadd shows up here at O(1), not at 1e-16.
//
// Run: test/rbdmk/run_headvec.sh   (it also runs the AVX-512-disabled build, so
// the portable kernels are exercised on their own and not only as a fallback
// nobody takes).

#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_simd.h"
#include "rbdmk_tree.h"
#include "rbdmk_treegeom.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace LAMMPS_NS;

namespace {

int failures = 0;

inline double rnd(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return (double) (s >> 11) * (1.0 / 9007199254740992.0);
}

void check(bool ok, const char* what, double got, double tol) {
  std::printf("    %-52s %10.3e  (tol %7.1e)  %s\n", what, got, tol, ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

// Relative RMS of a - b, normalized by ||b||. The gate quantity throughout the
// project's numerics reports.
double rel_rms(const std::vector<double>& a, const std::vector<double>& b) {
  double d = 0.0, n = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double e = a[i] - b[i];
    d += e * e;
    n += b[i] * b[i];
  }
  return n > 0.0 ? std::sqrt(d / n) : std::sqrt(d);
}

double rel_rms_c(const std::vector<std::complex<double>>& a,
                 const std::vector<std::complex<double>>& b) {
  double d = 0.0, n = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const std::complex<double> e = a[i] - b[i];
    d += std::norm(e);
    n += std::norm(b[i]);
  }
  return n > 0.0 ? std::sqrt(d / n) : std::sqrt(d);
}

struct Case {
  const char* name;
  double rc;
  int depth;
  int nroot;
  int head_n;
  int natom;
  int ptail;
};

// One (inject, eval) pass at a given vec mode. Returns the injected head
// coefficients, and the potential/force from the single-pass evaluator.
//
// The incoming field J is the INJECTED field itself. That is not the physical
// colleague aggregate -- eval_from_incoming's physics is gated in
// test_treeinject.cpp, which is the right place for it. Here J only has to be
// (a) the correct shape and (b) IDENTICAL on both sides of the comparison, and
// injecting it is the cheapest way to get coefficients with realistic magnitudes
// and a realistic active-leaf set.
void run_pass(int mode, const RbdmkNear& N, const RbdmkTreeGeom& G, const double* xw,
              const double* prd, const double* q, int n, const std::vector<NearMode>& batch,
              const std::vector<NearMode>& hbatch, std::vector<std::complex<double>>& coef,
              std::vector<double>& pot, std::vector<double>& frc) {
  RbdmkNear::set_vec_mode(mode);
  const int L = G.nlev(), ph = (int) hbatch.size(), pt = (int) batch.size();
  const bool head_on = ph > 0, tail_on = pt > 0;

  RbdmkLeafField<RbdmkHeadScalar> jh;
  RbdmkLeafField<float> jt;
  if (head_on) {
    jh.init(L, ph);
    jh.begin_step();
    N.inject_head(G, xw, prd, q, n, hbatch, jh);
  }
  if (tail_on) {
    jt.init(L, pt);
    jt.begin_step();
    N.inject_tail(G, xw, prd, q, n, batch, jt);
  }

  // Snapshot the coefficients in ACTIVE-SLOT order, which is the order atoms
  // first touched their leaves -- identical between the two paths only if the
  // leaf sets are, so a mismatch in leaf assignment shows up as an O(1) row (1)
  // rather than hiding. Both channels widened to double so one comparator serves.
  coef.clear();
  if (head_on)
    for (size_t k = 0; k < jh.occupied().size(); ++k)
      for (int l = 0; l < L; ++l) {
        const std::complex<RbdmkHeadScalar>* b = jh.find(jh.occupied()[k], l);
        for (int s = 0; s < ph; ++s)
          coef.push_back(std::complex<double>((double) b[s].real(), (double) b[s].imag()));
      }
  if (tail_on)
    for (size_t k = 0; k < jt.occupied().size(); ++k)
      for (int l = 0; l < L; ++l) {
        const std::complex<float>* b = jt.find(jt.occupied()[k], l);
        for (int s = 0; s < pt; ++s)
          coef.push_back(std::complex<double>((double) b[s].real(), (double) b[s].imag()));
      }

  pot.assign((size_t) n, 0.0);
  frc.assign(3 * (size_t) n, 0.0);
  N.eval_from_incoming(G, xw, prd, q, n, batch, hbatch, tail_on ? &jt : nullptr,
                       head_on ? &jh : nullptr, pot.data(), frc.data());
  if (N.last_eval_visits() != (long long) n) {
    std::printf("    FAIL: visits %lld != n %d at mode %d\n", N.last_eval_visits(), n, mode);
    ++failures;
  }
  RbdmkNear::set_vec_mode(-1);
}

void run_case(const Case& c) {
  RbdmkTree Tr;
  double box[3] = {c.nroot * c.rc, c.nroot * c.rc, c.nroot * c.rc};
  const long want = (long) c.nroot * c.nroot * c.nroot * (1L << (3 * c.depth));
  Tr.init_topology(box, c.rc, (int) want, 1);
  if (Tr.L != c.depth) {
    std::printf("    FAIL: %s got depth %d wanted %d\n", c.name, Tr.L, c.depth);
    ++failures;
    return;
  }
  RbdmkKernels K;
  K.init(1e-6, c.rc, c.depth);
  RbdmkNear N;
  N.init(K);
  RbdmkTreeGeom G;
  const int pg[3] = {1, 1, 1};
  G.init(Tr.nroot, Tr.L, pg);
  const double prd[3] = {box[0], box[1], box[2]};

  std::vector<NearMode> hbatch, batch;
  N.head_batch(c.head_n, hbatch);
  N.sample_tail(c.head_n, c.ptail, 0xC0FFEEULL, batch);
  if (hbatch.empty()) {
    std::printf("    FAIL: %s empty head batch (radius %d)\n", c.name, N.radius);
    ++failures;
    return;
  }
  if (batch.empty()) {
    std::printf("    FAIL: %s empty tail batch (radius %d)\n", c.name, N.radius);
    ++failures;
    return;
  }

  uint64_t seed = 0x9E3779B97F4A7C15ULL ^ (uint64_t) c.natom;
  std::vector<double> xw(3 * (size_t) c.natom), q((size_t) c.natom);
  for (int i = 0; i < c.natom; ++i) {
    for (int d = 0; d < 3; ++d) xw[3 * (size_t) i + d] = rnd(seed) * prd[d];
    q[(size_t) i] = (i & 1) ? 0.4238 : -0.8476;
  }

  std::printf("  --- %s: rc=%g nroot=%d depth=%d  head %d -> |H|=%zu  tail p=%zu  atoms=%d"
              "  leaves=%lld ---\n",
              c.name, c.rc, c.nroot, c.depth, c.head_n, hbatch.size(), batch.size(), c.natom,
              G.nnodes(G.near_leaf_level()));

  // WHAT THIS GATE ISOLATES, NOW THAT THERE ARE TWO BUILDS.
  //
  // vec MODE (0/1/2) isolates the arithmetic ORDER; the BUILD (default vs
  // -DRBDMK_HEAD_FP64_ORACLE) isolates the head channel's PRECISION. All three
  // modes are at RbdmkHeadScalar, so every row below is a same-precision
  // reordering comparison in whichever build is running -- which is why the head
  // tolerance is a per-build constant and not one loosened number covering both.
  //
  // The FP32-vs-FP64 question -- how much the FP32 head moves the physics -- is
  // NOT this file's job and cannot be asked inside one binary. It is measured by
  // running the same production deck under the two builds
  // (test/rbdmk/lammps/run_head_prec.sh) and is reported in the task report
  // against fp32head-experiment.md §5.
  const std::vector<NearMode> none;
  struct Chan {
    const char* label;
    bool head, tail;
    double tol;
  };
  // ---- HEAD tolerance: DERIVED FROM MEASUREMENT, PER BUILD -------------------
  //
  // ORACLE build (FP64 head), 1e-11: an FP64-vs-FP64 reordering. A leaf holds
  //   ~natom/nleaf atoms and a mode sum runs over |H| terms, both O(1e2-1e3), so
  //   the reordering floor is at most a few hundred ulp ~ 1e-13 relative. 1e-11 is
  //   two orders of headroom over that and 5+ orders below anything a
  //   transcription bug could make (a swapped sign is an O(1) error).
  //   MEASURED (this file, ORACLE build, worst of 5 geometries): coefficients
  //   1.56e-16, potential 1.46e-16, force 2.39e-16 -- 5 orders inside the bound,
  //   and IDENTICAL row by row to the pre-FP32-conversion binary at ca43a1b.
  //
  // DEFAULT build (FP32 head), 2.5e-07: the SAME reordering, at FP32. It is
  //   larger by exactly the precision ratio and for exactly the reasons the FP64
  //   row lists -- reassociated leaf sums, w0 folded once per (leaf, level)
  //   instead of per (atom, mode), the mode sum carried in a register, and
  //   fused multiply-adds in the intrinsics where the portable kernels leave the
  //   contraction to the compiler. In FP64 that last item alone is 2.1e-16; scaled
  //   by eps_f32/eps_f64 = 5.4e8 it is ~1.1e-07, which is what is measured.
  //   MEASURED (this file, DEFAULT build, worst of 5 geometries, over the
  //   avx512-vs-legacy, portable-vs-legacy AND avx512-vs-portable pairings):
  //     inject coefficients 1.07e-07 · potential 7.15e-08 · force 1.21e-07
  //   GATE = 2 x the worst measured (1.21e-07) rounded up = 2.5e-07, i.e. the
  //   house 2x rule. It is 6+ orders below an O(1) transcription bug, so it still
  //   discriminates that; what it can no longer separate -- and this is the honest
  //   cost of FP32, recorded rather than papered over -- is one reordering from
  //   another, because at FP32 they are all the same 1e-07.
#ifdef RBDMK_HEAD_FP64_ORACLE
  const double head_tol = 1e-11;
  const double both_tol = 1e-8;
#else
  const double head_tol = 2.5e-7;
  // `both channels` is DOMINATED BY THE HEAD once the head is FP32 (measured
  // worst 1.04e-07 coefficients / 7.13e-08 force), so it takes the head's bound.
  // That does weaken this row as a tail check -- which is why the TAIL-only row
  // below keeps its own 1e-8 and is the row that gates the tail.
  const double both_tol = 2.5e-7;
#endif
  //  THE TAIL CHANNEL NOW CARRIES TWO BOUNDS, AND THE SPLIT IS THE POINT.
  //
  //  HISTORY, because the tight one was TIGHTENED ON PURPOSE and must not be
  //  quietly widened. The tail gate first carried 1e-6, justified by "the chain
  //  is FP32, so ~1e-7". At 1e-6 it PASSED a version of the tail whose injected
  //  coefficients differed from the scalar chain by 4.47e-08 -- one avoidable
  //  kernel, the 16-lane square-renormalize (see rbdmk_simd.h). With that kernel
  //  scalar, the coefficients came out BITWISE identical and the force floor was
  //  6.7e-11 - 3.2e-10. A 1e-6 bound cannot tell those two states apart, so it
  //  was not gating the thing that mattered, and it became 1e-8: 30x headroom
  //  over the measured floor, and it WOULD fail the vectorized-renormalize
  //  variant. That reasoning is unchanged and 1e-8 survives below.
  //
  //  WHAT THE ICPX MIGRATION FOUND (2026-08-11). Under gcc all THREE tail paths
  //  agreed to 6.3e-10, so one bound served all three pairings. Under icpx they
  //  split into two groups, measured, worst of 5 geometries x 3 arms:
  //      avx512 vs legacy   (mode 2 vs mode 0)   2.53e-16   -- still BITWISE
  //      portable vs *      (any pairing with mode 1)   6.92e-08
  //  The legacy chain and the AVX-512 intrinsics still produce the same bits;
  //  the PORTABLE kernels do not, because they are plain C++ loops and icpx
  //  contracts them into FMAs differently from the way the intrinsics spell the
  //  same arithmetic (-ffp-contract=on under -fp-model=precise). 6.92e-08 is
  //  ~1 float ulp relative -- the FP32 floor, not a defect.
  //
  //  SO THE 1e-8 IS KEPT WHERE IT STILL BITES AND WIDENED ONLY WHERE IT CANNOT.
  //  The regression the tightening exists to catch (4.47e-08 on injected
  //  coefficients from the square-renormalize kernel) lives in the AVX-512
  //  kernels, and the avx512-vs-legacy pairing is exactly where it shows -- that
  //  pairing keeps 1e-8 and still fails at 4.47e-08. Only the pairings that
  //  involve the portable path get the FP32 bound.
  //      TAIL_TIGHT     1e-8      avx512 vs legacy, when the two are distinct
  //      TAIL_PORTABLE  1.4e-07   2 x the measured 6.92e-08, the house 2x rule
  //
  //  THE CONDITION MATTERS: in a -DRBDMK_NO_AVX512 build (and on a CPU without
  //  AVX-512) mode 2 RESOLVES TO mode 1, so "avx512 vs legacy" IS a
  //  portable-vs-legacy comparison and must take the wider bound. Applying the
  //  tight bound by the pairing's NAME rather than by what it actually compares
  //  would fail the portable arm on correct code -- which is what the first
  //  version of this change did, and the noavx512 and scalar arms are what
  //  caught it.
  //
  //  A COST, STATED RATHER THAN HIDDEN: under gcc all three pairings measured
  //  <= 6.3e-10, so the portable pairings there are now gated 200x looser than
  //  the code achieves. gcc is compiles-only, the gate still passes, and the
  //  alternative -- a per-compiler tolerance -- would put the toolchain into the
  //  numerics, which is worse.
  const double TAIL_TIGHT = 1e-8;
  const double TAIL_PORTABLE = 1.4e-7;
  // Are the avx512 kernels a DISTINCT code path in this binary? If not, mode 2
  // is mode 1 and every pairing is a portable pairing.
  const bool avx512_distinct = rbdmk_avx512_supported() && RbdmkNear::vec_mode() == 2;

  const Chan chans[] = {{RBDMK_HEAD_IS_FP32 ? "HEAD only (FP32)" : "HEAD only (FP64 ORACLE)", true,
                         false, head_tol},
                        {"TAIL only (FP32 chain)", false, true, TAIL_PORTABLE},
                        {"both channels", true, true, both_tol}};
  for (const Chan& ch : chans) {
    const std::vector<NearMode>& hb = ch.head ? hbatch : none;
    const std::vector<NearMode>& tb = ch.tail ? batch : none;
    std::vector<std::complex<double>> cf0, cf1, cf2;
    std::vector<double> p0, p1, p2, f0, f1, f2;
    run_pass(0, N, G, xw.data(), prd, q.data(), c.natom, tb, hb, cf0, p0, f0);
    run_pass(1, N, G, xw.data(), prd, q.data(), c.natom, tb, hb, cf1, p1, f1);
    run_pass(2, N, G, xw.data(), prd, q.data(), c.natom, tb, hb, cf2, p2, f2);
    if (cf0.size() != cf2.size() || cf0.size() != cf1.size()) {
      std::printf("    FAIL: %s coefficient count differs (%zu / %zu / %zu)\n", ch.label,
                  cf0.size(), cf1.size(), cf2.size());
      ++failures;
      continue;
    }
    const double T = ch.tol;
    // TWO DERIVED BOUNDS, one per pairing class. Both reduce to T in the cases
    // that existed before the icpx migration, so no channel is silently widened.
    //
    // Tv -- the avx512-vs-legacy pairing. Gets the TIGHT tail bound, but ONLY in
    //       the tail-only channel and ONLY when the two really are different
    //       code paths (in a -DRBDMK_NO_AVX512 build mode 2 IS mode 1).
    // Tp -- any pairing that involves the PORTABLE path, in any channel that
    //       CONTAINS the FP32 tail. Under icpx the portable kernels contract to
    //       FMAs differently from the way the intrinsics spell the same
    //       arithmetic, which is ~1 float ulp of the tail's own magnitude; a
    //       bound below the FP32 floor there fails correct code.
    //       THE ORACLE BUILD NEEDS THIS TOO, and that is not a relaxation of an
    //       FP64 constant: with an FP64 head, `both channels` is dominated by
    //       the FP32 TAIL, so its 1e-8 was never bounding an FP64 quantity in
    //       those pairings. Measured there, worst of 5 geometries: 5.551e-08
    //       against a 1e-8 bound. The FP64 constants that DO gate FP64 paths --
    //       head-only's 1e-11 and the avx512-vs-legacy pairings -- are untouched
    //       and still pass at 1.2e-16 - 2.0e-16.
    const double Tp = (ch.tail && T < TAIL_PORTABLE) ? TAIL_PORTABLE : T;
    // WHEN THE AVX-512 KERNELS ARE NOT A DISTINCT PATH, "avx512 vs legacy" IS
    // "portable vs legacy" AND TAKES Tp -- in EVERY channel, not just the
    // tail-only one. Getting this wrong is what the noavx512 and scalar arms
    // caught twice while this split was being written: first by applying the
    // tight tail bound to a portable comparison, then by leaving the ORACLE
    // build's `both channels` at 1e-8 for the same pairing. The bound has to
    // follow WHAT IS ACTUALLY BEING COMPARED, never the pairing's name.
    const double Tv = !avx512_distinct         ? Tp
                      : (!ch.head && ch.tail)  ? TAIL_TIGHT
                                               : T;
    std::printf("   [%s]\n", ch.label);
    check(rel_rms_c(cf2, cf0) < Tv, "inject coefficients: avx512 vs legacy", rel_rms_c(cf2, cf0),
          Tv);
    check(rel_rms_c(cf1, cf0) < Tp, "inject coefficients: portable vs legacy", rel_rms_c(cf1, cf0),
          Tp);
    check(rel_rms_c(cf2, cf1) < Tp, "inject coefficients: avx512 vs portable", rel_rms_c(cf2, cf1),
          Tp);
    check(rel_rms(p2, p0) < Tv, "eval potential: avx512 vs legacy", rel_rms(p2, p0), Tv);
    check(rel_rms(f2, f0) < Tv, "eval force: avx512 vs legacy", rel_rms(f2, f0), Tv);
    check(rel_rms(f1, f0) < Tp, "eval force: portable vs legacy", rel_rms(f1, f0), Tp);
    check(rel_rms(f2, f1) < Tp, "eval force: avx512 vs portable", rel_rms(f2, f1), Tp);
  }
}

}    // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);    // so an abort does not eat the diagnosis
  std::printf("=== test_headvec: paired numerics, vectorized head vs legacy scalar head ===\n");
  std::printf("    head channel scalar = %s  (build: %s)\n", RBDMK_HEAD_IS_FP32 ? "float" : "double",
              RBDMK_HEAD_IS_FP32 ? "production FP32-uniform" : "-DRBDMK_HEAD_FP64_ORACLE");
  std::printf("    AVX-512 kernels %s on this CPU; resolved default mode = %d\n",
              rbdmk_avx512_supported() ? "AVAILABLE" : "NOT available", RbdmkNear::vec_mode());
  // THE TRANSCENDENTAL BACKEND, PRINTED SO AN ARM CAN BE ASSERTED AGAINST ITS
  // LABEL. The near TAIL's sincos is a compile-time choice (fused SVML,
  // separate SVML, or scalar libm) that no runtime probe can see, and a row
  // published under the wrong backend is not a hypothetical: `CXX=icpx
  // ./run_farvec.sh` measured libmvec for a whole campaign while its rows said
  // SVML, and the banner had been saying `libmvec-x16` the entire time with
  // nothing comparing it to the label. run_headvec.sh now parses this line and
  // FAILS an arm whose backend is not the one its name claims.
  std::printf("    near-tail sincos=%s\n", rbdmk_near_sincos_name());

  // The cases vary the three things that could break the run decomposition or
  // the lane chunking: the head radius (run lengths), the tree depth (the level
  // loop), and the atom count per leaf (partial chunks -- 1000/512 leaves ~= 2
  // atoms per leaf makes almost EVERY chunk partial, which is the case a
  // full-chunk-only implementation would pass by accident).
  const Case cases[] = {
      {"head4-d2-dense", 10.0, 2, 4, 4, 4000, 20},
      {"head2-d2-dense", 10.0, 2, 4, 2, 4000, 20},
      {"head4-d1-sparse", 10.0, 1, 8, 4, 1000, 20},
      {"head4-d2-tiny", 10.0, 2, 3, 4, 37, 20},
      {"head1-d3", 10.0, 3, 3, 1, 3000, 20},
  };
  for (const Case& c : cases) run_case(c);

  std::printf(failures ? "FAILURES: %d\n" : "ALL PASS (%d failures)\n", failures);
  return failures ? 1 : 0;
}
