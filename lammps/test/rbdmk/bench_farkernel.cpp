// bench_farkernel.cpp -- the microbenchmark behind the FP32 + AVX-512 far field
// and behind its RBE-exact restructure
// (.superpowers/sdd/2026-08-10-tree-comm-opt, task-far32 then task-farrbe;
// src/KSPACE/rbdmk_simd.h's FAR-FIELD KERNELS section).
//
// WHY THIS FILE EXISTS AS A FILE. Same precedent as bench_headkernel.cpp and
// bench_leafiface.cpp: a claim that authorises code has to ship with the
// instrument that produced it, re-runnable against a future compiler or a
// different CPU that might make the claim false.
//
// WHAT IT MEASURES NOW. [OWNER OVERRIDE 2026-08-12] made the far field rbe.cpp's
// kernel: TWO fused passes with opposite lane axes, everything in registers
// between the phase and the store, all-FP32 end to end. There are no longer four
// kernels to decompose -- that decomposition (phase 0.86 + sincos 0.69 + sf 0.15
// + apply 0.85 = 2.31 ns/(mode*atom) at the locked point, rbebench-report.md
// §12.2) is exactly what the restructure deleted. So this file measures:
//
//   sincos    the transcendental, standalone, in every backend the build has:
//             scalar libm; the FP64 8-lane pair the ORIGINAL far field used
//             (through rbdmk_sincos, so it is a true before-number and not a
//             reconstruction); libmvec x16 under gcc; SVML separate x16 and SVML
//             FUSED x16 under icpx. This row is unchanged by the restructure and
//             is what tells you whether the build got the backend it thinks.
//   pass 1    rbdmk_far_sfpass_* -- structure factors, MODE-LANE, atom-outer.
//   pass 2    rbdmk_far_applypass_* -- potential + force, ATOM-LANE, mode-outer.
//             Both in ns per (mode*atom), scalar and AVX-512.
//   retired   rbdmk_far_phase_scalar (the double-reduced phase) and
//             rbdmk_far_sf_scalar (the FP64 structure-factor accumulator): the two
//             rules the override retired, priced in ns/atom so the trade has a
//             COST next to test_farvec rows C and D's ACCURACY. A rule retired
//             without its measurement left standing cannot be revisited.
//   the pass  the whole far field both ways -- the FP64 oracle
//             RbdmkFar::accumulate and the FP32 fused pair -- because the sum of
//             the kernel rows is not a pass (it misses the loop overheads and the
//             mode-table build) and the pass is what the solver pays.
//
// THE QUOTABLE COLUMN is `TOTAL fused far field`: (pass 1 + pass 2) / (pF*n),
// which is the same normalization rbebench-report.md §12.1 uses for RBE's
// 0.94 ns/(mode*atom) -- RBE's Kspace is its own two passes plus an Allreduce of
// 2*P floats, and RBDMK's far channel is its own two passes plus an Allreduce of
// 2*pF floats, so the two numbers are directly comparable.
//
// BEFORE/AFTER FOR THE RESTRUCTURE IS TAKEN BY BUILDING THIS FILE AT BOTH
// COMMITS, not by keeping the old kernels alive: the four-kernel shape is gone
// from the header, and a bench that carried private copies of deleted kernels
// would be measuring code nothing ships. `git worktree add` the parent commit,
// run run_farkernel_bench.sh in each, compare the pass rows.
//
// EVERY VARIANT IS CHECKED, NOT JUST TIMED. Each prints a relative RMS against
// its own scalar reference, so a "fast" variant that computes the wrong thing
// cannot be reported as a win. A microbenchmark without that is a random number
// generator.
//
// BUILD/RUN: test/rbdmk/run_farkernel_bench.sh. It is NOT wired into
// run_tests.sh: it is an instrument, not a gate, and it is timing-sensitive, so
// it must not be able to fail a correctness run.
//
// Usage: bench_farkernel [natoms] [pF] [reps]      (default 51345 100 10)
//        51345 is the L=80 SPC/E deck's atom count and pF=100 the LOCKED
//        operating point's far batch (rbebench-report.md §12.1), so the
//        ns/(mode*atom) column is directly comparable to that report's tables.

#include "rbdmk_far.h"
#include "rbdmk_kernels.h"
#include "rbdmk_simd.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace LAMMPS_NS;

namespace {

double now_us() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

uint64_t rs = 0x9E3779B97F4A7C15ULL;
double urand() {
  rs ^= rs >> 12;
  rs ^= rs << 25;
  rs ^= rs >> 27;
  return (double) ((rs * 0x2545F4914F6CDD1DULL) >> 11) / 9007199254740992.0;
}

int n = 51345, pF = 100, reps = 10;

// DEAD-CODE SINK, and it is not decoration. The structure-factor kernels return
// their result through pointers, and after a timing loop nothing reads it -- so
// gcc -O3 is entitled to delete the whole loop, and in the -DRBDMK_NO_AVX512 arm
// of the first run of this file it DID: that row printed 0.0 us / 0.000 ns while
// the identical loop in the plain arm printed 56.1 us. A microbenchmark that can
// report zero for a kernel it did not run is worse than no benchmark. Every
// timing loop now feeds its result here.
volatile double g_sink = 0.0;
inline void sink(double a, double b) { g_sink += a + b; }

// Kernel-row printer. `per` is ns per ELEMENT for the sincos and retired-rule
// rows and ns per (mode*atom) for the pass rows -- the header of each block says
// which, and the column label says which unit it is printing.
void row(const char* tag, double us_total, long elems, const char* unit, double err,
         const char* errwhat) {
  const double ns = us_total * 1000.0 / (double) elems;
  if (err >= 0.0)
    std::printf("  %-30s %10.1f us   %7.3f %-14s %s rel=%.3e\n", tag, us_total, ns, unit, errwhat,
                err);
  else
    std::printf("  %-30s %10.1f us   %7.3f %s\n", tag, us_total, ns, unit);
}

double rel_rms_f(const std::vector<float>& a, const std::vector<float>& b) {
  double d = 0.0, nn = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double e = (double) a[i] - (double) b[i];
    d += e * e;
    nn += (double) b[i] * (double) b[i];
  }
  return nn > 0.0 ? std::sqrt(d / nn) : std::sqrt(d);
}

double rel_rms_d(const std::vector<double>& a, const std::vector<double>& b) {
  double d = 0.0, nn = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double e = a[i] - b[i];
    d += e * e;
    nn += b[i] * b[i];
  }
  return nn > 0.0 ? std::sqrt(d / nn) : std::sqrt(d);
}

}    // namespace

int main(int argc, char** argv) {
  if (argc > 1) n = std::atoi(argv[1]);
  if (argc > 2) pF = std::atoi(argv[2]);
  if (argc > 3) reps = std::atoi(argv[3]);
  const int L = (int) RBDMK_FAR_LANES;
  const int pFpad = ((pF + L - 1) / L) * L;
  const long mode_atoms = (long) pF * (long) n;

  std::printf("bench_farkernel  n=%d  pF=%d (padded to %d)  reps=%d\n"
              "                 far sincos backend: %s   avx512 kernels: %s\n",
              n, pF, pFpad, reps, rbdmk_far_sincos_name(),
              rbdmk_avx512_supported() ? "yes" : "NO");

  // ---- an L=80-shaped cell ------------------------------------------------
  const double edge = 80.0, V = edge * edge * edge;
  RbdmkKernels K;
  K.init(1e-4, 4.0, 5);
  double box[3] = {edge, edge, edge};
  RbdmkFar F;
  F.init(box, K);
  std::vector<FarMode> batch;
  F.sample(pF, 0xFA5701ULL, batch);

  std::vector<double> x(3 * (size_t) n), q((size_t) n);
  std::vector<double> X0d((size_t) n), X1d((size_t) n), X2d((size_t) n);
  std::vector<float> X0((size_t) n), X1((size_t) n), X2((size_t) n), qf((size_t) n);
  double qs = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int d = 0; d < 3; ++d) x[3 * (size_t) i + d] = urand() * edge;
    q[(size_t) i] = (i % 3 == 0 ? -0.8476 : 0.4238);
    qs += q[(size_t) i];
  }
  q[(size_t) n - 1] -= qs;
  for (int i = 0; i < n; ++i) {
    X0d[(size_t) i] = x[3 * (size_t) i];
    X1d[(size_t) i] = x[3 * (size_t) i + 1];
    X2d[(size_t) i] = x[3 * (size_t) i + 2];
    X0[(size_t) i] = (float) X0d[(size_t) i];
    X1[(size_t) i] = (float) X1d[(size_t) i];
    X2[(size_t) i] = (float) X2d[(size_t) i];
    qf[(size_t) i] = (float) q[(size_t) i];
  }

  // Padded FP32 mode tables, exactly as RbdmkFar::build_mode_table makes them.
  std::vector<float> kxm((size_t) pFpad, 0.0f), kym((size_t) pFpad, 0.0f),
      kzm((size_t) pFpad, 0.0f);
  for (int s = 0; s < pF; ++s) {
    kxm[(size_t) s] = (float) batch[(size_t) s].k[0];
    kym[(size_t) s] = (float) batch[(size_t) s].k[1];
    kzm[(size_t) s] = (float) batch[(size_t) s].k[2];
  }
  const double kx = batch[0].k[0], ky = batch[0].k[1], kz = batch[0].k[2];

  double t;

  // =======================================================================
  std::printf("\n-- SINCOS of one phase, standalone (ns per element) --\n");
  // =======================================================================
  {
    std::vector<float> ph((size_t) n), cs((size_t) n), sn((size_t) n), csr((size_t) n),
        snr((size_t) n);
    std::vector<double> phd((size_t) n), csd((size_t) n), snd((size_t) n);
    for (int i = 0; i < n; ++i) {
      // A raw phase, which is what production now feeds the transcendental: not
      // pre-reduced into [-pi, pi]. SVML and libmvec both reduce internally, and
      // the COST of that reduction is part of what this row is measuring, so
      // handing them an already-small argument would flatter both.
      ph[(size_t) i] =
          std::fma((float) kz, X2[(size_t) i], std::fma((float) ky, X1[(size_t) i],
                                                        (float) kx * X0[(size_t) i]));
      phd[(size_t) i] = (double) ph[(size_t) i];
    }
    rbdmk_far_sincos16_scalar(ph.data(), csr.data(), snr.data(), n);
    t = now_us();
    for (int r = 0; r < reps; ++r) rbdmk_far_sincos16_scalar(ph.data(), cs.data(), sn.data(), n);
    row("scalar libm", (now_us() - t) / reps, n, "ns/elem", 0.0, "vs self");

    // The ORIGINAL far field's transcendental, measured through the very function
    // it called (rbdmk_sincos, FP64) so this is a before-number, not a
    // reconstruction of one.
    rbdmk_sincos(phd.data(), csd.data(), snd.data(), n);
    t = now_us();
    for (int r = 0; r < reps; ++r) rbdmk_sincos(phd.data(), csd.data(), snd.data(), n);
    {
      std::vector<float> cf((size_t) n);
      for (int i = 0; i < n; ++i) cf[(size_t) i] = (float) csd[(size_t) i];
      row("FP64 pair  <-- ORIGINAL", (now_us() - t) / reps, n, "ns/elem", rel_rms_f(cf, csr),
          "cos vs scalar");
    }

    rbdmk_far_sincos16_vec(ph.data(), cs.data(), sn.data(), n);
    {
      const double e = rel_rms_f(cs, csr);
      t = now_us();
      for (int r = 0; r < reps; ++r) rbdmk_far_sincos16_vec(ph.data(), cs.data(), sn.data(), n);
      char tag[64];
      std::snprintf(tag, sizeof tag, "%s x16", rbdmk_far_sincos_name());
      row(tag, (now_us() - t) / reps, n, "ns/elem", e, "cos vs scalar");
    }
  }

  // =======================================================================
  std::printf("\n-- THE TWO RETIRED RULES, priced (ns per element) --\n");
  // =======================================================================
  // Accuracy is test_farvec rows C and D. This is the other half of the trade.
  {
    std::vector<float> ph((size_t) n), cs((size_t) n), sn((size_t) n);
    rbdmk_far_phase_scalar(X0d.data(), X1d.data(), X2d.data(), kx, ky, kz, n, ph.data());
    t = now_us();
    for (int r = 0; r < reps; ++r)
      rbdmk_far_phase_scalar(X0d.data(), X1d.data(), X2d.data(), kx, ky, kz, n, ph.data());
    row("double-reduced phase (FP64)", (now_us() - t) / reps, n, "ns/elem", -1.0, "");
    rbdmk_far_sincos16_scalar(ph.data(), cs.data(), sn.data(), n);
    double ar, ai;
    rbdmk_far_sf_scalar(qf.data(), cs.data(), sn.data(), n, &ar, &ai);
    t = now_us();
    for (int r = 0; r < reps; ++r) {
      rbdmk_far_sf_scalar(qf.data(), cs.data(), sn.data(), n, &ar, &ai);
      sink(ar, ai);
    }
    row("FP64 sf accumulate", (now_us() - t) / reps, n, "ns/elem", -1.0, "");
    std::printf("    (both are STANDALONE kernel costs over an n-long table -- the shape the\n"
                "     fused passes deleted. They are the floor on what re-adopting either rule\n"
                "     would cost, not an estimate of it: re-adopting either also re-introduces\n"
                "     the n-long cs/sn table those rows read, which is the actual expense.)\n");
  }

  // =======================================================================
  std::printf("\n-- PASS 1: structure factors, MODE-LANE (ns per mode*atom) --\n");
  // =======================================================================
  double t_sf_best = 0.0;
  {
    std::vector<float> sfr((size_t) pFpad), sfi((size_t) pFpad);
    std::vector<float> sfrr((size_t) pFpad), sfir((size_t) pFpad);
    rbdmk_far_sfpass_scalar(X0.data(), X1.data(), X2.data(), qf.data(), n, kxm.data(), kym.data(),
                            kzm.data(), pFpad, sfrr.data(), sfir.data());
    t = now_us();
    for (int r = 0; r < reps; ++r) {
      rbdmk_far_sfpass_scalar(X0.data(), X1.data(), X2.data(), qf.data(), n, kxm.data(),
                              kym.data(), kzm.data(), pFpad, sfr.data(), sfi.data());
      sink((double) sfr[0], (double) sfi[0]);
    }
    const double us_scalar = (now_us() - t) / reps;
    row("scalar (16-wide emulation)", us_scalar, mode_atoms, "ns/mode*atom", 0.0, "vs self");
    t_sf_best = us_scalar;
#ifdef RBDMK_HAVE_AVX512_TARGET
    if (rbdmk_avx512_supported()) {
      rbdmk_far_sfpass_avx512(X0.data(), X1.data(), X2.data(), qf.data(), n, kxm.data(),
                              kym.data(), kzm.data(), pFpad, sfr.data(), sfi.data());
      const double e = rel_rms_f(sfr, sfrr);
      t = now_us();
      for (int r = 0; r < reps; ++r) {
        rbdmk_far_sfpass_avx512(X0.data(), X1.data(), X2.data(), qf.data(), n, kxm.data(),
                                kym.data(), kzm.data(), pFpad, sfr.data(), sfi.data());
        sink((double) sfr[0], (double) sfi[0]);
      }
      const double us_v = (now_us() - t) / reps;
      row("avx512 x16 (16 modes/lane)", us_v, mode_atoms, "ns/mode*atom", e, "sfr vs scalar");
      t_sf_best = us_v;
    }
#endif
  }

  // =======================================================================
  std::printf("\n-- PASS 2: potential + force, ATOM-LANE (ns per mode*atom) --\n");
  // =======================================================================
  double t_ap_best = 0.0;
  {
    std::vector<float> Ar((size_t) pF), Ai((size_t) pF);
    for (int s = 0; s < pF; ++s) {
      Ar[(size_t) s] = 3.7f / (float) (s + 1);
      Ai[(size_t) s] = -1.9f / (float) (s + 2);
    }
    std::vector<double> pot((size_t) n), force(3 * (size_t) n);
    std::vector<double> potr((size_t) n, 0.0), forcer(3 * (size_t) n, 0.0);
    rbdmk_far_applypass_scalar(X0.data(), X1.data(), X2.data(), qf.data(), n, kxm.data(),
                               kym.data(), kzm.data(), Ar.data(), Ai.data(), pF, potr.data(),
                               forcer.data());
    pot.assign((size_t) n, 0.0);
    force.assign(3 * (size_t) n, 0.0);
    t = now_us();    // caller zeroing outside the timed loop; see the pass block below
    for (int r = 0; r < reps; ++r)
      rbdmk_far_applypass_scalar(X0.data(), X1.data(), X2.data(), qf.data(), n, kxm.data(),
                                 kym.data(), kzm.data(), Ar.data(), Ai.data(), pF, pot.data(),
                                 force.data());
    const double us_scalar = (now_us() - t) / reps;
    row("scalar (16-wide emulation)", us_scalar, mode_atoms, "ns/mode*atom", 0.0, "vs self");
    t_ap_best = us_scalar;
#ifdef RBDMK_HAVE_AVX512_TARGET
    if (rbdmk_avx512_supported()) {
      pot.assign((size_t) n, 0.0);
      force.assign(3 * (size_t) n, 0.0);
      rbdmk_far_applypass_avx512(X0.data(), X1.data(), X2.data(), qf.data(), n, kxm.data(),
                                 kym.data(), kzm.data(), Ar.data(), Ai.data(), pF, pot.data(),
                                 force.data());
      const double e = rel_rms_d(force, forcer);
      t = now_us();
      for (int r = 0; r < reps; ++r)
        rbdmk_far_applypass_avx512(X0.data(), X1.data(), X2.data(), qf.data(), n, kxm.data(),
                                   kym.data(), kzm.data(), Ar.data(), Ai.data(), pF, pot.data(),
                                   force.data());
      const double us_v = (now_us() - t) / reps;
      row("avx512 x16 (16 atoms/lane)", us_v, mode_atoms, "ns/mode*atom", e, "force vs scalar");
      t_ap_best = us_v;
    }
#endif
  }

  // =======================================================================
  std::printf("\n-- THE WHOLE PASS, ns per (mode*atom) -- THIS IS THE QUOTABLE COLUMN --\n");
  // =======================================================================
  // rbebench-report.md §12.1 measures rbe.cpp at 0.938-0.940 ns/(mode*atom) on
  // BOTH decks (size-invariant to 0.2 %, which is what validates the
  // normalization) and the pre-restructure RBDMK far channel at 2.312 (§12.2).
  // The FP64 row below is this node's version of the ORIGINAL number and is what
  // the FP32 rows must be read against on THIS machine -- not against 3.96 or
  // 2.312, which were other machines and other compilers.
  {
    std::vector<double> pot((size_t) n), force(3 * (size_t) n);
    std::vector<double> pot64((size_t) n), f64(3 * (size_t) n);
    std::vector<float> sf(2 * (size_t) pF);

    pot64.assign((size_t) n, 0.0);
    f64.assign(3 * (size_t) n, 0.0);
    F.accumulate(x.data(), q.data(), n, batch, V, pot64.data(), f64.data());
    // THE CALLER'S ZEROING IS OUTSIDE THE TIMED LOOP, and that is a correction to
    // how this file measured before. `pot.assign(n,0) + force.assign(3n,0)` is a
    // 1.6 MB memset at n=51 345, which at these speeds is ~0.2 ns/(mode*atom) of
    // pure memset attributed to the far kernel -- 20 % of RBE's whole target. And
    // it is not the far field's cost to carry: rbdmk.cpp zeroes pot/force ONCE per
    // step for BOTH channels, so charging it here would count it twice and would
    // make the number not comparable to rbebench-report.md §12.1's RBE column.
    // The accumulators grow over the reps, which is harmless for timing.
    pot.assign((size_t) n, 0.0);
    force.assign(3 * (size_t) n, 0.0);
    t = now_us();
    for (int r = 0; r < reps; ++r)
      F.accumulate(x.data(), q.data(), n, batch, V, pot.data(), force.data());
    row("FP64 accumulate <-- ORIGINAL", (now_us() - t) / reps, mode_atoms, "ns/mode*atom", -1.0,
        "");

    for (int vm : {0, 2}) {
      if (vm == 2 && !rbdmk_avx512_supported()) continue;
      RbdmkFar::set_vec_mode(vm);
      // THE SOLVER'S OWN SHAPE, both calls: structure_factors_f (pass 1) then
      // accumulate_f with the reduced sf (pass 2). That is what rbdmk.cpp does
      // under MPI, and it is the shape the ns/(mode*atom) column must price --
      // calling accumulate_f alone would hide pass 1 behind an `if (!sf_in)`.
      F.structure_factors_f(x.data(), q.data(), n, batch, sf.data());
      pot.assign((size_t) n, 0.0);
      force.assign(3 * (size_t) n, 0.0);
      F.accumulate_f(x.data(), q.data(), n, batch, V, pot.data(), force.data(), sf.data());
      const double e = rel_rms_d(force, f64);
      t = now_us();    // caller zeroing outside, as above
      for (int r = 0; r < reps; ++r) {
        F.structure_factors_f(x.data(), q.data(), n, batch, sf.data());
        F.accumulate_f(x.data(), q.data(), n, batch, V, pot.data(), force.data(), sf.data());
      }
      row(vm == 2 ? "FP32 FUSED avx512 <-- SHIPS" : "FP32 FUSED portable",
          (now_us() - t) / reps, mode_atoms, "ns/mode*atom", e, "force vs FP64");
      RbdmkFar::set_vec_mode(-1);
    }
    std::printf("  %-30s %10s     %7.3f ns/mode*atom   (pass1 %.3f + pass2 %.3f)\n",
                "kernels only, best arms", "", (t_sf_best + t_ap_best) * 1000.0 / (double) mode_atoms,
                t_sf_best * 1000.0 / (double) mode_atoms,
                t_ap_best * 1000.0 / (double) mode_atoms);
  }
  std::printf("\nRBE's target for the SHIPS row: 0.938-0.940 ns/(mode*atom)"
              " (rbebench-report.md §12.1).\n"
              "The pre-restructure RBDMK far channel was 2.312 at the same locked point"
              " (§12.2).\n");
  return 0;
}
