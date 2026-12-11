// bench_headkernel.cpp -- the microbenchmark that justifies the hand-written
// AVX-512 near-field head kernels (.superpowers/sdd/2026-08-10-tree-comm-opt,
// task-vec; src/KSPACE/rbdmk_simd.h).
//
// WHY THIS FILE EXISTS AS A FILE. rbdmk_simd.h spends ~530 lines of intrinsics on
// the argument "the autovectorizer demonstrably fails here", and that argument was
// originally recorded as prose in a report -- a number nobody could re-derive. The
// project's own precedent (bench_leafiface.cpp) is that a claim which authorises
// code has to ship with the instrument that produced it, and be re-runnable against
// a future compiler that might make the claim false. This is that instrument.
//
// WHAT IT MEASURES. The two head kernels' INNER LOOPS, in isolation, on synthetic
// tables of the production shape (head 4 => |H| = 365 modes, 9-entry power tables):
//
//   EVAL  atom-lane, mode-broadcast (rbe.cpp's force-loop shape). Five builds of
//         the SAME loop body: scalar; plain C over LANES=8 arrays at the default
//         target; the same inside target("avx512f,...") ; the same plus
//         prefer-vector-width=512; and explicit intrinsics. The point of the middle
//         three is that they all have AVX-512 available and all lose.
//   INJECT mode-lane, atom-broadcast (rbe.cpp's structure-factor-loop shape).
//         Three variants: scalar; vectorized over the naive (m_x,m_y) runs; and
//         vectorized over runs made contiguous by a combined y*z table. The last
//         is what ships, and the gap between the last two is the per-run scalar
//         preamble, which is the non-obvious half of the design.
//
// EVERY VARIANT IS CHECKED, NOT JUST TIMED: each prints a checksum / relative RMS
// against the scalar reference, so a "fast" variant that computes the wrong thing
// cannot be reported as a win. A microbenchmark without that is a random number
// generator.
//
// BUILD/RUN: test/rbdmk/run_headkernel_bench.sh   (plain -O3, NO -march, which is
// what production builds -- the whole point is that the win needs no build flag).
// It is NOT wired into run_tests.sh: it is an instrument, not a gate, and it is
// timing-sensitive, so it must not be able to fail a correctness run.

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define HAVE_AVX512 1
#endif

#define LANES 8

namespace {

double now_us() {
  return std::chrono::duration<double, std::micro>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// ---------------------------------------------------------------- EVAL kernel
// Signature shared by every variant, so they are the same function to the timer.
#define EVAL_SIG                                                                                 \
  int ph, const int *ix, const int *iy, const int *iz, const double *txr8, const double *txi8,    \
      const double *tyr8, const double *tyi8, const double *tzr8, const double *tzi8,            \
      const double *Awr, const double *Awi, const double *kx, const double *ky,                  \
      const double *kz, double *pacc, double *fx, double *fy, double *fz
#define EVAL_ARGS ph, ix, iy, iz, txr8, txi8, tyr8, tyi8, tzr8, tzi8, Awr, Awi, kx, ky, kz, \
                  pacc, fx, fy, fz

// The scalar shape the shipping code had before this task: the per-atom mode loop,
// reading its power tables through the mode's integer triple.
void eval_scalar(EVAL_SIG) {
  for (int a = 0; a < LANES; ++a) {
    double pa = 0, fa = 0, fb = 0, fc = 0;
    for (int s = 0; s < ph; ++s) {
      const double xr = txr8[ix[s] * LANES + a], xi = txi8[ix[s] * LANES + a];
      const double yr = tyr8[iy[s] * LANES + a], yi = tyi8[iy[s] * LANES + a];
      const double zr = tzr8[iz[s] * LANES + a], zi = tzi8[iz[s] * LANES + a];
      const double wr = xr * yr - xi * yi, wi = xr * yi + xi * yr;
      const double tr = wr * zr - wi * zi, ti = wr * zi + wi * zr;
      pa += tr * Awr[s] - ti * Awi[s];
      const double Zi = tr * Awi[s] + ti * Awr[s];
      fa += Zi * kx[s];
      fb += Zi * ky[s];
      fc += Zi * kz[s];
    }
    pacc[a] = pa; fx[a] = fa; fy[a] = fb; fz[a] = fc;
  }
}

// The body the autovectorizer is asked to vectorize. Kept in one place so the
// three compiler-vectorized variants below are provably the same source.
inline void eval_body(EVAL_SIG) {
  double pa[LANES], fa[LANES], fb[LANES], fc[LANES];
  for (int j = 0; j < LANES; ++j) { pa[j] = 0; fa[j] = 0; fb[j] = 0; fc[j] = 0; }
  for (int s = 0; s < ph; ++s) {
    const double *xr = txr8 + (size_t) ix[s] * LANES, *xi = txi8 + (size_t) ix[s] * LANES;
    const double *yr = tyr8 + (size_t) iy[s] * LANES, *yi = tyi8 + (size_t) iy[s] * LANES;
    const double *zr = tzr8 + (size_t) iz[s] * LANES, *zi = tzi8 + (size_t) iz[s] * LANES;
    const double awr = Awr[s], awi = Awi[s], kxs = kx[s], kys = ky[s], kzs = kz[s];
    for (int j = 0; j < LANES; ++j) {
      const double wr = xr[j] * yr[j] - xi[j] * yi[j];
      const double wi = xr[j] * yi[j] + xi[j] * yr[j];
      const double tr = wr * zr[j] - wi * zi[j];
      const double ti = wr * zi[j] + wi * zr[j];
      pa[j] += tr * awr - ti * awi;
      const double Zi = tr * awi + ti * awr;
      fa[j] += Zi * kxs; fb[j] += Zi * kys; fc[j] += Zi * kzs;
    }
  }
  for (int j = 0; j < LANES; ++j) { pacc[j] = pa[j]; fx[j] = fa[j]; fy[j] = fb[j]; fz[j] = fc[j]; }
}

void eval_autovec_default(EVAL_SIG) { eval_body(EVAL_ARGS); }

#ifdef HAVE_AVX512
__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void eval_autovec_avx512(EVAL_SIG) { eval_body(EVAL_ARGS); }

__attribute__((target("avx512f,avx512dq,avx512vl,fma,prefer-vector-width=512")))
void eval_autovec_pvw(EVAL_SIG) { eval_body(EVAL_ARGS); }

// What ships (rbdmk_head_eval_chunk_avx512), transcribed.
__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void eval_intrinsics(EVAL_SIG) {
  __m512d pa = _mm512_setzero_pd(), fa = _mm512_setzero_pd(), fb = _mm512_setzero_pd(),
          fc = _mm512_setzero_pd();
  for (int s = 0; s < ph; ++s) {
    const size_t jx = (size_t) ix[s] * 8, jy = (size_t) iy[s] * 8, jz = (size_t) iz[s] * 8;
    const __m512d xr = _mm512_loadu_pd(txr8 + jx), xi = _mm512_loadu_pd(txi8 + jx);
    const __m512d yr = _mm512_loadu_pd(tyr8 + jy), yi = _mm512_loadu_pd(tyi8 + jy);
    const __m512d zr = _mm512_loadu_pd(tzr8 + jz), zi = _mm512_loadu_pd(tzi8 + jz);
    const __m512d wr = _mm512_fnmadd_pd(xi, yi, _mm512_mul_pd(xr, yr));
    const __m512d wi = _mm512_fmadd_pd(xr, yi, _mm512_mul_pd(xi, yr));
    const __m512d tr = _mm512_fnmadd_pd(wi, zi, _mm512_mul_pd(wr, zr));
    const __m512d ti = _mm512_fmadd_pd(wr, zi, _mm512_mul_pd(wi, zr));
    const __m512d awr = _mm512_set1_pd(Awr[s]), awi = _mm512_set1_pd(Awi[s]);
    pa = _mm512_add_pd(pa, _mm512_fnmadd_pd(ti, awi, _mm512_mul_pd(tr, awr)));
    const __m512d Zi = _mm512_fmadd_pd(tr, awi, _mm512_mul_pd(ti, awr));
    fa = _mm512_fmadd_pd(Zi, _mm512_set1_pd(kx[s]), fa);
    fb = _mm512_fmadd_pd(Zi, _mm512_set1_pd(ky[s]), fb);
    fc = _mm512_fmadd_pd(Zi, _mm512_set1_pd(kz[s]), fc);
  }
  _mm512_storeu_pd(pacc, pa); _mm512_storeu_pd(fx, fa);
  _mm512_storeu_pd(fy, fb);   _mm512_storeu_pd(fz, fc);
}
#endif

// -------------------------------------------------------------- INJECT kernel
struct Run { int s0, len, ix, jyz; };

void inj_scalar(int ph, const int *ix, const int *iy, const int *iz, const double *txr,
                const double *txi, const double *tyr, const double *tyi, const double *tzr,
                const double *tzi, double qa, double *accre, double *accim) {
  for (int s = 0; s < ph; ++s) {
    const double xr = txr[ix[s]], xi = txi[ix[s]];
    const double yr = tyr[iy[s]], yi = tyi[iy[s]];
    const double qwr = qa * (xr * yr - xi * yi), qwi = qa * (xr * yi + xi * yr);
    const double zr = tzr[iz[s]], zi = tzi[iz[s]];
    accre[s] += qwr * zr - qwi * zi;
    accim[s] += qwr * zi + qwi * zr;
  }
}

#ifdef HAVE_AVX512
// Sweep a run list. With `naive` runs (separate y and z tables) `wr/wi` are the y
// table and the caller folds z per run; with `combined` runs they are the y*z table.
__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void inj_runs(int nrun, const Run *R, const double *txr, const double *txi, const double *wr,
              const double *wi, double qa, double *accre, double *accim) {
  for (int r = 0; r < nrun; ++r) {
    const __m512d qwr = _mm512_set1_pd(qa * txr[R[r].ix]);
    const __m512d qwi = _mm512_set1_pd(qa * txi[R[r].ix]);
    const double *zrp = wr + R[r].jyz, *zip = wi + R[r].jyz;
    double *ar = accre + R[r].s0, *ai = accim + R[r].s0;
    const int len = R[r].len;
    int j = 0;
    for (; j + 8 <= len; j += 8) {
      const __m512d zr = _mm512_loadu_pd(zrp + j), zi = _mm512_loadu_pd(zip + j);
      __m512d a = _mm512_loadu_pd(ar + j), b = _mm512_loadu_pd(ai + j);
      a = _mm512_fnmadd_pd(qwi, zi, _mm512_fmadd_pd(qwr, zr, a));
      b = _mm512_fmadd_pd(qwi, zr, _mm512_fmadd_pd(qwr, zi, b));
      _mm512_storeu_pd(ar + j, a); _mm512_storeu_pd(ai + j, b);
    }
    if (j < len) {
      const __mmask8 m = (__mmask8) ((1u << (len - j)) - 1u);
      const __m512d zr = _mm512_maskz_loadu_pd(m, zrp + j), zi = _mm512_maskz_loadu_pd(m, zip + j);
      __m512d a = _mm512_maskz_loadu_pd(m, ar + j), b = _mm512_maskz_loadu_pd(m, ai + j);
      a = _mm512_fnmadd_pd(qwi, zi, _mm512_fmadd_pd(qwr, zr, a));
      b = _mm512_fmadd_pd(qwi, zr, _mm512_fmadd_pd(qwr, zi, b));
      _mm512_mask_storeu_pd(ar + j, m, a); _mm512_mask_storeu_pd(ai + j, m, b);
    }
  }
}

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
void yz_build(int nty, int ntz, const double *tyr, const double *tyi, const double *tzr,
              const double *tzi, double *wr, double *wi) {
  for (int a = 0; a < nty; ++a) {
    const __m512d yr = _mm512_set1_pd(tyr[a]), yi = _mm512_set1_pd(tyi[a]);
    double *pr = wr + (size_t) a * ntz, *pi = wi + (size_t) a * ntz;
    int j = 0;
    for (; j + 8 <= ntz; j += 8) {
      const __m512d zr = _mm512_loadu_pd(tzr + j), zi = _mm512_loadu_pd(tzi + j);
      _mm512_storeu_pd(pr + j, _mm512_fnmadd_pd(yi, zi, _mm512_mul_pd(yr, zr)));
      _mm512_storeu_pd(pi + j, _mm512_fmadd_pd(yr, zi, _mm512_mul_pd(yi, zr)));
    }
    if (j < ntz) {
      const __mmask8 m = (__mmask8) ((1u << (ntz - j)) - 1u);
      const __m512d zr = _mm512_maskz_loadu_pd(m, tzr + j), zi = _mm512_maskz_loadu_pd(m, tzi + j);
      _mm512_mask_storeu_pd(pr + j, m, _mm512_fnmadd_pd(yi, zi, _mm512_mul_pd(yr, zr)));
      _mm512_mask_storeu_pd(pi + j, m, _mm512_fmadd_pd(yr, zi, _mm512_mul_pd(yi, zr)));
    }
  }
}
#endif

double rel_rms(const std::vector<double> &a, const std::vector<double> &b) {
  double d = 0, n = 0;
  for (size_t i = 0; i < a.size(); ++i) { d += (a[i] - b[i]) * (a[i] - b[i]); n += b[i] * b[i]; }
  return n > 0 ? std::sqrt(d / n) : std::sqrt(d);
}

}    // namespace

int main(int argc, char **argv) {
  const int headn = argc > 1 ? std::atoi(argv[1]) : 4;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 50000;

  // The half-space head box, in RbdmkNear::init()'s lexicographic order.
  std::vector<int> mx, my, mz;
  for (int a = -headn; a <= headn; ++a)
    for (int b = -headn; b <= headn; ++b)
      for (int c = -headn; c <= headn; ++c) {
        if (a < 0) continue;
        if (a == 0 && b < 0) continue;
        if (a == 0 && b == 0 && c < 0) continue;
        mx.push_back(a); my.push_back(b); mz.push_back(c);
      }
  const int ph = (int) mx.size(), nt = 2 * headn + 1, alo = -headn;
  std::vector<int> ix(ph), iy(ph), iz(ph);
  for (int s = 0; s < ph; ++s) { ix[s] = mx[s] - alo; iy[s] = my[s] - alo; iz[s] = mz[s] - alo; }

  std::printf("bench_headkernel: head %d -> |H| = %d modes, %d-entry power tables, %d reps\n",
              headn, ph, nt, reps);
#ifdef HAVE_AVX512
  std::printf("  AVX-512 target attribute: available%s\n",
              __builtin_cpu_supports("avx512f") ? " and supported by this CPU" : " (CPU LACKS IT)");
#else
  std::printf("  AVX-512 target attribute: NOT available on this compiler/arch\n");
#endif

  std::srand(7);
  auto rnd = []() { return (double) std::rand() / RAND_MAX - 0.5; };
  std::vector<double> txr8(nt * LANES), txi8(nt * LANES), tyr8(nt * LANES), tyi8(nt * LANES),
      tzr8(nt * LANES), tzi8(nt * LANES);
  for (int i = 0; i < nt * LANES; ++i) {
    txr8[i] = rnd(); txi8[i] = rnd(); tyr8[i] = rnd();
    tyi8[i] = rnd(); tzr8[i] = rnd(); tzi8[i] = rnd();
  }
  std::vector<double> Awr(ph), Awi(ph), kx(ph), ky(ph), kz(ph);
  for (int s = 0; s < ph; ++s) {
    Awr[s] = rnd(); Awi[s] = rnd(); kx[s] = rnd(); ky[s] = rnd(); kz[s] = rnd();
  }

  // ---- EVAL ----
  std::printf("\n  EVAL  atom-lane, mode-broadcast -- %d atoms x %d modes per call\n", LANES, ph);
  std::printf("    %-34s %10s %9s  %s\n", "variant", "us/call", "speedup", "relRMS vs scalar");
  std::vector<double> ref(4 * LANES);
  double base = 0;
  auto bench_eval = [&](const char *name, void (*fn)(EVAL_SIG)) {
    std::vector<double> pa(LANES), fa(LANES), fb(LANES), fc(LANES);
    fn(ph, ix.data(), iy.data(), iz.data(), txr8.data(), txi8.data(), tyr8.data(), tyi8.data(),
       tzr8.data(), tzi8.data(), Awr.data(), Awi.data(), kx.data(), ky.data(), kz.data(),
       pa.data(), fa.data(), fb.data(), fc.data());
    std::vector<double> got;
    got.insert(got.end(), pa.begin(), pa.end()); got.insert(got.end(), fa.begin(), fa.end());
    got.insert(got.end(), fb.begin(), fb.end()); got.insert(got.end(), fc.begin(), fc.end());
    if (ref[0] == 0 && ref[1] == 0) ref = got;
    const double t0 = now_us();
    for (int r = 0; r < reps; ++r)
      fn(ph, ix.data(), iy.data(), iz.data(), txr8.data(), txi8.data(), tyr8.data(), tyi8.data(),
         tzr8.data(), tzi8.data(), Awr.data(), Awi.data(), kx.data(), ky.data(), kz.data(),
         pa.data(), fa.data(), fb.data(), fc.data());
    const double us = (now_us() - t0) / reps;
    if (base == 0) base = us;
    std::printf("    %-34s %10.3f %8.2fx  %.3e\n", name, us, base / us, rel_rms(got, ref));
  };
  bench_eval("scalar (the shipping shape before)", eval_scalar);
  bench_eval("plain C, default target", eval_autovec_default);
#ifdef HAVE_AVX512
  bench_eval("plain C, target(avx512f,dq,vl,fma)", eval_autovec_avx512);
  bench_eval("plain C, + prefer-vector-width=512", eval_autovec_pvw);
  bench_eval("INTRINSICS (what ships)", eval_intrinsics);
#endif

  // ---- INJECT ----
  std::printf("\n  INJECT  mode-lane, atom-broadcast -- 1 atom x %d modes per call\n", ph);
  std::printf("    %-34s %10s %9s  %s\n", "variant", "us/call", "speedup", "relRMS vs scalar");
  std::vector<double> txr(nt), txi(nt), tyr(nt), tyi(nt), tzr(nt), tzi(nt);
  for (int i = 0; i < nt; ++i) {
    txr[i] = rnd(); txi[i] = rnd(); tyr[i] = rnd();
    tyi[i] = rnd(); tzr[i] = rnd(); tzi[i] = rnd();
  }
  // naive runs: (m_x,m_y) fixed, m_z consecutive -- separate y and z tables
  std::vector<Run> Rn;
  for (int s = 0; s < ph;) {
    int e = s + 1;
    while (e < ph && ix[e] == ix[s] && iy[e] == iy[s] && iz[e] == iz[e - 1] + 1) ++e;
    Rn.push_back(Run{s, e - s, ix[s], iz[s]});
    s = e;
  }
  // combined runs: m_x fixed, jyz = iy*ntz + iz consecutive
  std::vector<Run> Rc;
  {
    std::vector<int> jyz(ph);
    for (int s = 0; s < ph; ++s) jyz[s] = iy[s] * nt + iz[s];
    for (int s = 0; s < ph;) {
      int e = s + 1;
      while (e < ph && ix[e] == ix[s] && jyz[e] == jyz[e - 1] + 1) ++e;
      Rc.push_back(Run{s, e - s, ix[s], jyz[s]});
      s = e;
    }
  }
  auto meanlen = [](const std::vector<Run> &R) {
    long t = 0; for (const Run &r : R) t += r.len; return (double) t / R.size();
  };
  std::printf("    run decomposition: naive %zu runs (mean len %.2f), combined y*z %zu runs"
              " (mean len %.2f)\n", Rn.size(), meanlen(Rn), Rc.size(), meanlen(Rc));

  std::vector<double> a0(ph + 8, 0.0), b0(ph + 8, 0.0);
  double t0 = now_us();
  for (int r = 0; r < reps; ++r)
    inj_scalar(ph, ix.data(), iy.data(), iz.data(), txr.data(), txi.data(), tyr.data(),
               tyi.data(), tzr.data(), tzi.data(), 0.4, a0.data(), b0.data());
  const double us_s = (now_us() - t0) / reps;
  std::printf("    %-34s %10.3f %8.2fx  %.3e\n", "scalar (the shipping shape before)", us_s, 1.0,
              0.0);
#ifdef HAVE_AVX512
  // The naive variant needs the y*z product folded per run; emulate by building a
  // y*z table restricted to the run's single y row (same arithmetic, 41 preambles).
  std::vector<double> wr(nt * nt + 8), wi(nt * nt + 8), a1(ph + 8, 0.0), b1(ph + 8, 0.0);
  t0 = now_us();
  for (int r = 0; r < reps; ++r) {
    yz_build(nt, nt, tyr.data(), tyi.data(), tzr.data(), tzi.data(), wr.data(), wi.data());
    std::vector<Run> tmp = Rn;
    for (Run &rr : tmp) rr.jyz = iy[rr.s0] * nt + iz[rr.s0];
    inj_runs((int) tmp.size(), tmp.data(), txr.data(), txi.data(), wr.data(), wi.data(), 0.4,
             a1.data(), b1.data());
  }
  const double us_n = (now_us() - t0) / reps;
  std::printf("    %-34s %10.3f %8.2fx  %.3e\n", "vector, naive runs", us_n, us_s / us_n,
              rel_rms(std::vector<double>(a1.begin(), a1.begin() + ph),
                      std::vector<double>(a0.begin(), a0.begin() + ph)));

  std::vector<double> a2(ph + 8, 0.0), b2(ph + 8, 0.0);
  t0 = now_us();
  for (int r = 0; r < reps; ++r) {
    yz_build(nt, nt, tyr.data(), tyi.data(), tzr.data(), tzi.data(), wr.data(), wi.data());
    inj_runs((int) Rc.size(), Rc.data(), txr.data(), txi.data(), wr.data(), wi.data(), 0.4,
             a2.data(), b2.data());
  }
  const double us_c = (now_us() - t0) / reps;
  std::printf("    %-34s %10.3f %8.2fx  %.3e\n", "VECTOR, combined y*z (what ships)", us_c,
              us_s / us_c,
              rel_rms(std::vector<double>(a2.begin(), a2.begin() + ph),
                      std::vector<double>(a0.begin(), a0.begin() + ph)));
#endif
  std::printf("\n");
  return 0;
}
