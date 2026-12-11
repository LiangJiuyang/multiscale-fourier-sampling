// Near-field TAIL transcendental micro-bench: the fused vs separate SVML sincos
// decision, measured on the near tail's own shape rather than inherited from the
// far field's number.
//
// WHY IT IS A SEPARATE FILE FROM bench_farkernel.cpp. That bench measures the FAR
// channel's whole pass -- phase, structure factor, apply -- and reports the
// transcendental as one line inside it. The question here is narrower and the
// answer had to be independent: the far field's 1.44x was measured on ITS array
// lengths and ITS call pattern, and the near tail calls rbdmk_sincos_f once per
// atom with n = p (the mode count, 20-100 in production) rather than once per
// mode over all atoms. A ratio measured at one length is not a ratio at another,
// so this file measures the shape that ships.
//
// THE THREE ARMS ARE COMPILED INTO ONE BINARY, ON PURPOSE, and they are hand-
// written copies of the two rbdmk_sincos_f bodies rather than calls into it.
// That is the one place this file duplicates source, and it buys the property
// that matters: the arms differ ONLY in the entry point, in the same object, at
// the same optimization level, on the same data, interleaved. Selecting between
// them with -DRBDMK_NO_FUSED_SINCOS across two binaries would put a link and a
// build between the two numbers.
//
// MEASURED 2026-08-12, icpx 2025.0.4, the locked production semantics flags
// (-march=x86-64-v4 -qopt-zmm-usage=high -fp-model=precise), 5 interleaved
// passes, MINIMUM reported, ns/element.  `ool` is the OUT-OF-LINE fused shape,
// which is what ships (see rbdmk_simd.h: the boundary is what makes the fused
// form correct in the near tail).  Nodes idle, loads recorded in the report.
//
//   node          n      scalar   separate   fused   fused-ool   ool/separate
//   Cascade Lake    20   7.5043    1.0222   0.7357    0.7497        1.363x
//   (ccmlin078)     40   7.2712    0.7229   0.5009    0.5079        1.423x
//                  100   7.1505    0.6668   0.4527    0.4594        1.452x
//                 4096   7.0393    0.6595   0.4483    0.4535        1.454x
//   Ice Lake        20   5.7335    1.0556   0.8027    0.8056        1.310x
//   (worker6060)    40   5.8286    0.7181   0.5518    0.5516        1.302x
//                  100   5.7189    0.6587   0.4633    0.4623        1.425x
//                 4096   5.6446    0.6235   0.4521    0.4520        1.379x
//   Genoa           20   4.9073    0.7854   0.5375    0.5381        1.459x
//   (worker7395)    40   3.8963    0.5801   0.3870    0.3901        1.487x
//                  100   3.8781    0.5210   0.3490    0.3495        1.491x
//                 4096   3.8559    0.5157   0.3831    0.3836        1.344x
//
// THE OUT-OF-LINE BOUNDARY IS ESSENTIALLY FREE, which is the number this table
// was extended to produce.  Worst case is n = 20 on Cascade Lake, where it gives
// back 1.9 % of the win (1.363x against the inlined shape's 1.389x); on Ice Lake
// and Genoa it is inside the run-to-run spread at every length, and at n = 40 and
// n = 4096 on Ice Lake the out-of-line arm is nominally FASTER, which is how you
// know that difference is noise.  So correctness here costs approximately nothing
// and the 1.30-1.49x is collectable.
//
//     max|err| vs the scalar-libm reference: separate 5.96e-08 - 1.192e-07,
//     fused and fused-ool 8.94e-08 - 1.788e-07 (1.0 and 1.5 float ulp), and the
//     two fused arms agree with each other exactly -- they are the same
//     arithmetic behind a different call boundary.
//
// The fused form wins on every node class at every length and is 1.5x LOOSER in
// the last place.  That is why the near-channel floors were re-derived across the
// adoption rather than assumed to hold: a 1.5x move in the transcendental's own
// error is inside the FP32 pipeline floor's noise, but "inside" is a measurement,
// not a hope.  Re-derived 2026-08-12 (run_headvec.sh, all five arms, -O0 through
// -O3): the TAIL-only avx512-vs-legacy row is 0.000e+00 under the fused form, i.e.
// BITWISE identical to the legacy chain, exactly as under the separate one.  The
// PORTABLE pairings do move, and the honest worst is 7.11 % of themselves
// (head4-d2-tiny, both channels, eval force portable-vs-legacy: 6.144e-08 ->
// 5.707e-08) with 4.07x of headroom left to the gate ceiling; over all 5
// geometries the median move is 0.00 % and the moves go both directions, which is
// a floor jittering at its own FP32 granularity rather than drifting.  Tightest
// headroom anywhere in the shipping arm is 2.03x.  No gate constant changed.
// (An earlier version of this note said "< 0.6 %" -- that was ONE geometry
// generalized to five.)
//
// A CAVEAT THIS TABLE CANNOT SEE, and the LAMMPS pilot did: in rbdmk_near.cpp the
// SEPARATE form lowers to the UNSUFFIXED __svml_sinf16/__svml_cosf16 -- SVML's
// CPUID-dispatch ifaces, i.e. an indirect call through a function pointer -- while
// the fused-ool form reaches __svml_sincosf16_z0 DIRECTLY.  In this bench both
// arms are pinned (`nm` shows __svml_sinf16_z0 and __svml_sincosf16_z0), so the
// ratios above measure the arithmetic only and UNDERSTATE the in-tree win.  The
// pilot measured 8.1 % off the whole Kspace at the locked operating point, ~4x
// what these ratios alone predict.
//
// The MINIMUM is reported rather than the median because this measures a kernel
// with no work-dependent branching: every pass computes the identical thing, so
// the spread is interference and the minimum is the least-contaminated estimate.
// (Where a run's COST can legitimately vary -- the LAMMPS-level cells -- the
// campaign harness uses medians and a control column instead.)
//
//   icpx -std=c++17 -O3 -march=x86-64-v4 -qopt-zmm-usage=high -fp-model=precise \
//        bench_nearsincos.cpp -o /tmp/nearsincos && /tmp/nearsincos
//
// or, sourcing the locked set rather than retyping it, run_nearsincos_bench.sh.
//
// NOT AN ACCURACY GATE. The error column is a sanity check with one reference and
// one interval; the gates that decide whether the near channel is correct are
// run_headvec.sh and the tree suites, against the FP64 oracle.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#if defined(__AVX512F__) && defined(__INTEL_LLVM_COMPILER)
#include <immintrin.h>
#define NEARSINCOS_HAVE_SVML 1
#endif

// LENGTHS SWEPT, not one length. This file's own header argues that "a ratio
// measured at one length is not a ratio at another" and then measured only 4096 --
// which is the FAR field's array length, not the near tail's. The near tail calls
// rbdmk_sincos_f once per atom with n = p, the mode count, which is 20-100 in
// production. At n = 20 there is exactly one masked 16-lane call plus the mask
// setup, so per-call overhead is a first-order term and the out-of-line boundary's
// cost can only be seen here. 4096 is kept as the long-array reference and because
// every previously published row in this table was measured at it.
static const int NS[] = {20, 40, 100, 4096};
static const int NMAX = 4096;

#ifdef NEARSINCOS_HAVE_SVML
// The FUSED shape: exactly rbdmk_sincos_f's default body.
extern "C" void sc_fused(const float* ph, float* cs, float* sn, int n) {
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    __m512 x = _mm512_loadu_ps(ph + k);
    __m512 c; const __m512 s = _mm512_sincos_ps(&c, x);
    _mm512_storeu_ps(sn + k, s); _mm512_storeu_ps(cs + k, c);
  }
  if (k < n) {
    const __mmask16 m = (__mmask16)((1u << (n - k)) - 1u);
    __m512 x = _mm512_maskz_loadu_ps(m, ph + k);
    __m512 c; const __m512 s = _mm512_sincos_ps(&c, x);
    _mm512_mask_storeu_ps(sn + k, m, s); _mm512_mask_storeu_ps(cs + k, m, c);
  }
}
// THE SHAPE THAT ACTUALLY SHIPS SINCE 2026-08-12: the fused intrinsic reached
// through an out-of-line, never-inlined boundary, called from a loop the way the
// near tail calls it. The boundary is not a style choice -- it is what makes the
// fused form correct there (a caller float live in a vector register across the
// INLINED call is destroyed; see rbdmk_simd.h), so the price of it belongs in this
// table next to the price of the shape it replaced.
//
// WHY THIS ARM IS NOT REDUNDANT WITH `sc_fused` ABOVE. The arms in this file are
// already `extern "C"` and already called through a function pointer, so from
// main()'s point of view every arm is out-of-line and `sc_fused` measures the
// intrinsic with its own loop inlined INSIDE the arm. This arm adds the boundary
// the shipping code has: the per-16-lane work sits behind a call that the arm's
// own loop cannot inline, which is one extra call per invocation in the near
// tail's real geometry (n = p = 20-100, i.e. one boundary crossing per atom).
__attribute__((noinline)) static void sc_bounded_core(const float* ph, float* cs, float* sn,
                                                     int n) {
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    __m512 x = _mm512_loadu_ps(ph + k);
    __m512 c; const __m512 s = _mm512_sincos_ps(&c, x);
    _mm512_storeu_ps(sn + k, s); _mm512_storeu_ps(cs + k, c);
  }
  if (k < n) {
    const __mmask16 m = (__mmask16)((1u << (n - k)) - 1u);
    __m512 x = _mm512_maskz_loadu_ps(m, ph + k);
    __m512 c; const __m512 s = _mm512_sincos_ps(&c, x);
    _mm512_mask_storeu_ps(sn + k, m, s); _mm512_mask_storeu_ps(cs + k, m, c);
  }
}
extern "C" void sc_fused_outofline(const float* ph, float* cs, float* sn, int n) {
  sc_bounded_core(ph, cs, sn, n);
}
// The SEPARATE shape: exactly rbdmk_sincos_f's -DRBDMK_NO_FUSED_SINCOS_NEAR body,
// and what the near tail called from 2026-08-11 to 2026-08-12.
extern "C" void sc_separate(const float* ph, float* cs, float* sn, int n) {
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    __m512 x = _mm512_loadu_ps(ph + k);
    _mm512_storeu_ps(sn + k, _mm512_sin_ps(x));
    _mm512_storeu_ps(cs + k, _mm512_cos_ps(x));
  }
  if (k < n) {
    const __mmask16 m = (__mmask16)((1u << (n - k)) - 1u);
    __m512 x = _mm512_maskz_loadu_ps(m, ph + k);
    _mm512_mask_storeu_ps(sn + k, m, _mm512_sin_ps(x));
    _mm512_mask_storeu_ps(cs + k, m, _mm512_cos_ps(x));
  }
}
#endif

// The retained portable control, and the reference the error column is read
// against.
extern "C" void sc_scalar(const float* ph, float* cs, float* sn, int n) {
  for (int k = 0; k < n; ++k) { cs[k] = std::cos(ph[k]); sn[k] = std::sin(ph[k]); }
}

typedef void (*fn_t)(const float*, float*, float*, int);

static double bench(fn_t f, const float* ph, float* cs, float* sn, int n, int reps) {
  f(ph, cs, sn, n);    // warm the code and the pages; not timed
  auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) f(ph, cs, sn, n);
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::nano>(t1 - t0).count() / (double) (reps * n);
}

int main(int argc, char** argv) {
  // reps is scaled per length so every row times a comparable amount of work:
  // 20000 passes over 4096 elements and 20000 passes over 20 elements are three
  // orders of magnitude apart, and the short one would be pure timer noise.
  const int reps4096 = argc > 1 ? atoi(argv[1]) : 20000;
  std::vector<float> ph(NMAX), cs(NMAX), sn(NMAX), ref_c(NMAX), ref_s(NMAX);

  struct Arm { const char* name; fn_t f; };
  std::vector<Arm> arms;
  arms.push_back(Arm{"scalar-libm       ", sc_scalar});
#ifdef NEARSINCOS_HAVE_SVML
  arms.push_back(Arm{"svml-separate-x16 ", sc_separate});
  arms.push_back(Arm{"svml-fused-x16    ", sc_fused});
  arms.push_back(Arm{"svml-fused-x16-ool", sc_fused_outofline});
#else
  // SAY SO rather than print a one-row table that looks like a result. This
  // bench's whole question needs SVML; under gcc (compiles-only per the icpx
  // directive) there is nothing here to compare.
  std::printf("  NOTE: built without icpx+AVX-512 SVML, so only the scalar\n"
              "        control exists. The fused-vs-separate question this\n"
              "        bench exists to answer cannot be asked in this build.\n");
#endif
  const size_t na = arms.size();

  std::printf("  %-18s %6s %10s  %11s  %s\n", "arm", "n", "ns/elem", "vs separate",
              "max|err| vs scalar libm");
  for (size_t ni = 0; ni < sizeof NS / sizeof NS[0]; ++ni) {
    const int n = NS[ni];
    const int reps = (int) ((long long) reps4096 * 4096 / n);
    // ALREADY-REDUCED phases, which is rbdmk_sincos_f's documented precondition:
    // the caller reduces kappa.y to [-pi,pi] in double first, because the raw dot
    // product reaches several hundred radians and float32 would carry ~1e-4 rad
    // there. Feeding this bench unreduced arguments would measure SVML's
    // large-argument path, which the near tail never takes.
    for (int i = 0; i < n; ++i) ph[i] = (float) (-3.14159265 + 6.2831853 * (i + 0.5) / n);
    sc_scalar(ph.data(), ref_c.data(), ref_s.data(), n);

    std::vector<double> best(na, 1e30), maxerr(na, 0.0);
    for (int pass = 0; pass < 5; ++pass)
      for (size_t a = 0; a < na; ++a) {
        double t = bench(arms[a].f, ph.data(), cs.data(), sn.data(), n, reps);
        if (t < best[a]) best[a] = t;
        for (int i = 0; i < n; ++i) {
          double e = std::fabs(cs[i] - ref_c[i]) + std::fabs(sn[i] - ref_s[i]);
          if (e > maxerr[a]) maxerr[a] = e;
        }
      }
    // The ratio column is against the SEPARATE arm when it exists, because that
    // is the thing the fused form replaced.
    const double denom = (na > 1) ? best[1] : best[0];
    for (size_t a = 0; a < na; ++a)
      std::printf("  %-18s %6d %10.4f  %10.3fx  %.3e\n", arms[a].name, n, best[a],
                  denom / best[a], maxerr[a]);
    std::printf("\n");
  }
  return 0;
}
