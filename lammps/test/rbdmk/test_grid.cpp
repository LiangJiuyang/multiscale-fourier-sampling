// test_grid.cpp -- RbdmkESKernel + RbdmkGridGeom (hybrid DMK Phase 1, Task 1) and the per-box
// pipeline RbdmkGridLevel gated against eval_level_fast over the full half set (Task 2).
// CHECK_EQ / CHECK_REL are check.h's (added for this test); CHECK is CHECK_TRUE.
//
// THREE ASSERTIONS DIFFER FROM THE TASK BRIEF, each because the brief's value is numerically
// wrong (measured on ccmlin078, 2026-10-08; see task-1-report.md):
//  1. ft(k,n) is the CONTINUOUS FT; the trapezoidal sum over integer samples differs from it by
//     aliasing (1.2e-8 rel at k=0 ... 1.4e-5 at k=9, w=9). ft is checked against two independent
//     quadratures of the same continuous integral instead (z-space composite Simpson at 1e-9,
//     Gauss-Legendre in theta at 1e-12), and the discrete sum against Poisson summation
//     sum_j phi(j) e^{-2 pi i k j/n} = sum_p ft(k + p n, n), which pins the grid-unit convention.
//  2. The Horner fit at w=9, sigma=1.263 gives fit_err 6.18e-9 and fit_err_d 3.21e-7 -- the
//     prototype's own logs report kfit=6.2e-09 for this (w, sigma) -- so the bounds are 1e-8 / 5e-7.
//  3. P/h = pi nf / c (P = 2 pi/dkappa0, dkappa0 = 2c/(nf h0), h0 = rc = h(0)), i.e.
//     P = 3h * nf/(3c/pi) ~ 3.29 h, not 3h * (3c/pi)/nf.
#include "rbdmk_grid.h"
#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include "check.h"
#include "data_file_util.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include <stdexcept>
using namespace LAMMPS_NS;
using datafile::Config;
using datafile::parse_data_file;

#define CHECK(c) CHECK_TRUE(c)

// N-point Gauss-Legendre nodes/weights on [-1,1] (Newton on P_N).
static void gauss_legendre(int N, std::vector<double>& x, std::vector<double>& wt) {
  x.resize(N); wt.resize(N);
  for (int i = 0; i < N; ++i) {
    double z = std::cos(M_PI * (i + 0.75) / (N + 0.5)), dp = 1;
    for (int it = 0; it < 100; ++it) {
      double p1 = 1, p0 = 0;
      for (int j = 1; j <= N; ++j) { const double pm = p0; p0 = p1; p1 = ((2 * j - 1) * z * p0 - (j - 1) * pm) / j; }
      dp = N * (z * p1 - p0) / (z * z - 1);
      const double z1 = z; z = z1 - p1 / dp;
      if (std::fabs(z - z1) < 1e-16) break;
    }
    x[i] = z; wt[i] = 2 / ((1 - z * z) * dp * dp);
  }
}

static void test_kernel_ft() {
  RbdmkESKernel K; K.init(9, 1.263);
  const int n = 24;
  std::vector<double> gx, gw; gauss_legendre(80, gx, gw);
  for (int k : {0, 1, 5, 9}) {
    // (a) independent quadrature of int phi(z) cos(2 pi k z/n) dz, z = (w/2) sin(theta), GL in theta
    const double a = 0.5 * K.w;
    double g = 0;
    for (size_t i = 0; i < gx.size(); ++i) {
      const double th = 0.25 * M_PI * (gx[i] + 1);
      g += 0.25 * M_PI * gw[i] * std::exp(K.beta * (std::cos(th) - 1)) * std::cos(2 * M_PI * k * a * std::sin(th) / n) * a * std::cos(th);
    }
    CHECK_REL(K.ft(k, n), 2 * g, 1e-12);
    // (a') plain z-space composite Simpson of exact(z) cos(2 pi k z/n) over [-w/2, w/2]
    const int M = 40000;
    const double hz = K.w / (double) M;
    double sz = 0;
    for (int i = 0; i <= M; ++i) {
      const double z = -a + i * hz;
      const double wt = (i == 0 || i == M) ? 1.0 : ((i & 1) ? 4.0 : 2.0);
      sz += wt * K.exact(z) * std::cos(2 * M_PI * k * z / n);
    }
    CHECK_REL(K.ft(k, n), sz * hz / 3.0, 1e-9);
    // (b) Poisson summation: the trapezoidal FT of the integer samples is the aliased sum of ft
    double s = 0;
    for (int j = -8; j <= 8; ++j) s += K.exact(j) * std::cos(2 * M_PI * k * j / n);
    double alias = 0;
    for (int p = -200; p <= 200; ++p) alias += K.ft(k + p * n, n);
    CHECK_REL(alias, s, 1e-9);
  }
  CHECK(K.fit_err < 1e-8);          // Horner fit of the kernel (6.18e-9 measured)
  CHECK(K.fit_err_d < 5e-7);        // and of its derivative (3.21e-7 measured)
}

// The padded SIMD evaluators: lane j = phi(i0 + j - u), lanes >= w are zero, i0 = ceil(u - w/2).
static void test_kernel_pad() {
  for (int w : {7, 9, 12}) {
    RbdmkESKernel K; K.init(w, 1.263);
    double dmax = 0;
    for (int k = 0; k <= 1000; ++k) dmax = std::fmax(dmax, std::fabs(K.exact_d(-0.5 * w + w * k / 1000.0)));
    for (double u : {0.0, 0.37, 5.5, 13.999, -2.25, 101.6180339}) {
      int i0 = 0, i1 = 0, i2 = 0, i3 = 0;
      const auto v16 = K.eval_pad<16, double>(u, i0);
      const auto f16 = K.eval_pad<16, float>(u, i1);
      VecT<double, 16>::type dv, ddv;
      K.eval_pad_d<16, double>(u, i2, dv, ddv);
      CHECK_EQ(i0, (int) std::ceil(u - 0.5 * w));
      CHECK_EQ(i1, i0);
      CHECK_EQ(i2, i0);
      for (int j = 0; j < 16; ++j) {
        const double z = i0 + j - u;
        if (j < w) {
          // At z = -w/2 exactly (u - w/2 integer) exact() returns 0 by its |t| >= 1 convention,
          // while the fitted polynomial gives the interior limit e^{-beta}: the ES kernel's
          // truncation jump, the same in the prototype. Compare against that limit there.
          // fit_err is sampled strictly inside the intervals, so the endpoint gets 5x (w=9:
          // 1.5e-8 measured vs fit_err 6.2e-9).
          const bool edge = std::fabs(2 * z / w) >= 1.0;
          const double ref = edge ? std::exp(-K.beta) : K.exact(z);
          const double tol = (edge ? 5 : 2) * K.fit_err;
          CHECK_CLOSE(v16[j], ref, tol + 1e-15);
          CHECK_CLOSE(f16[j], ref, tol + 1e-6);
          // eval_pad_d's value lanes vs eval_pad's: same Horner, different instantiations, which
          // icpx contracts into FMAs differently -- a 1-ulp-class tolerance, not bit identity.
          CHECK_REL(dv[j], v16[j], 4e-16);
          if (std::fabs(2 * z / w) < 0.98) CHECK_CLOSE(ddv[j], K.exact_d(z), 2 * K.fit_err_d * dmax + 1e-15);
        } else {
          CHECK_EQ(v16[j], 0.0);
          CHECK_EQ(f16[j], 0.0);
          CHECK_EQ(ddv[j], 0.0);
        }
      }
      if (w <= 8) {
        const auto v8 = K.eval_pad<8, double>(u, i3);
        CHECK_EQ(i3, i0);
        for (int j = 0; j < 8; ++j) CHECK_REL(v8[j], v16[j], 4e-16);   // 8- vs 16-lane: 1 ulp class (icpx FMA)
      }
    }
  }
}

static void test_geom() {
  RbdmkKernels kern; kern.init(1e-3, 20.0, 1);
  RbdmkNear near; near.init(kern);
  RbdmkTree T; const double box[3] = {80, 80, 80}; T.init_topology(box, 20.0, 51345, 200);
  RbdmkGridGeom G; double sig; G.init(T, near, 0, 1.263, sig);
  const int nf = (int) std::ceil(3.0 * kern.c / M_PI);
  CHECK_EQ(G.r, near.radius);                   // 9 at eps 1e-3
  CHECK_EQ(G.r, 9);
  CHECK_EQ(G.n, rbdmk_next_smooth((int) std::ceil(1.263 * (2 * G.r + 1))));   // 24
  CHECK_EQ(G.n, 24);
  CHECK_REL(sig, 24.0 / 19.0, 1e-15);
  CHECK_REL(G.P, 2 * M_PI / near.dkappa0, 1e-14);
  CHECK_REL(G.P / G.h, M_PI * nf / kern.c, 1e-12);   // P = 3h * nf/(3c/pi)  (~3.29 h at eps 1e-3)
  CHECK_REL(G.hg, G.P / G.n, 1e-15);
  CHECK_EQ(G.nbox, 64);
  CHECK_EQ(rbdmk_next_smooth(25), 28);
  CHECK_EQ(rbdmk_next_smooth(24), 24);
  CHECK_EQ(rbdmk_next_smooth(31), 32);

  // level 1: nint = nroot*2, h halves, P halves
  RbdmkGridGeom G1; double sig1; G1.init(T, near, 1, 1.263, sig1);
  CHECK_EQ(G1.nint[0], 8); CHECK_EQ(G1.nint[2], 8); CHECK_EQ(G1.nbox, 512);
  CHECK_REL(G1.h, 10.0, 1e-15);
  CHECK_REL(G1.P, 0.5 * G.P, 1e-15);

  // box_of: interior coordinates are floor(x/h) on the tree's own binning; row-major x-outermost
  int b3[3];
  const double x0[3] = {1.0, 25.0, 79.0};
  CHECK_EQ(G.box_of(T, x0, b3), (0 * 4 + 1) * 4 + 3);
  CHECK_EQ(b3[0], 0); CHECK_EQ(b3[1], 1); CHECK_EQ(b3[2], 3);
  const double x1[3] = {45.0, 5.0, 61.0};
  CHECK_EQ(G1.box_of(T, x1, b3), (4 * 8 + 0) * 8 + 6);
  CHECK_EQ(b3[0], 4); CHECK_EQ(b3[1], 0); CHECK_EQ(b3[2], 6);

  // origin: the prototype's floor(b h/hg) - w/2 - 1, and the stencil of any atom in box b
  // (grid coordinate u in [b h/hg, (b+1) h/hg)) starts at or after it.
  const int w = 9;
  for (int b = 0; b < 4; ++b) {
    CHECK_EQ(G.origin(b, w), (int) std::floor(b * G.h / G.hg) - w / 2 - 1);
    const double u = b * G.h / G.hg;
    CHECK(G.origin(b, w) <= (int) std::ceil(u - 0.5 * w));
  }
}

// ================================================================== Task 2: RbdmkGridLevel
// Two deviations from the brief's text, both forced by C++ rather than by numbers:
//  - level_errors' template parameters are <TF, TT>: the brief's <TF, T> is shadowed by its own
//    `RbdmkTree T` local (ill-formed), so the precision parameter is renamed.
//  - the forced-depth override is the brief's three fields, and is checked against what
//    bench_fftbox.cpp's main does for --forcedepth (init_topology with a synthesized N and
//    n_per_leaf 1) -- the two must give the same L, hL and leaf_dims.
struct LevelErr { double pot_rms, pot_max, f_rms, f_max; };
static LevelErr compare(const std::vector<double>& pr, const std::vector<double>& fr,
                        const std::vector<double>& pg, const std::vector<double>& fg) {
  double dp2 = 0, rp2 = 0, dpm = 0, df2 = 0, rf2 = 0, dfm = 0; const int N = (int) pr.size();
  for (int i = 0; i < N; ++i) {
    const double d = pg[i] - pr[i]; dp2 += d * d; rp2 += pr[i] * pr[i]; dpm = std::max(dpm, std::fabs(d));
    double dd = 0, rr = 0;
    for (int a = 0; a < 3; ++a) { const double e = fg[3*i+a] - fr[3*i+a]; dd += e*e; rr += fr[3*i+a]*fr[3*i+a]; }
    df2 += dd; rf2 += rr; dfm = std::max(dfm, std::sqrt(dd));
  }
  return {std::sqrt(dp2 / rp2), dpm / std::sqrt(rp2 / N), std::sqrt(df2 / rf2), dfm / std::sqrt(rf2 / N)};
}
template <typename TF, typename TT>
static LevelErr level_errors(const char* data, double eps, int nz, int npl, int force_depth, int l, int w, double sigma) {
  Config cfg; CHECK(parse_data_file(data, cfg));
  RbdmkKernels kern; RbdmkTree T; T.init_topology(cfg.box, cfg.box[0] / nz, cfg.N, npl);
  if (force_depth >= 0) {
    T.L = force_depth; T.hL = T.rc / (1 << T.L); for (int d = 0; d < 3; ++d) T.leaf_dims[d] = T.nroot[d] << T.L;
    // bench_fftbox.cpp main, --forcedepth: the same tree through init_topology
    RbdmkTree S; long prod = 1;
    for (int d = 0; d < 3; ++d) prod *= std::llround(cfg.box[d] / T.rc);
    const long synth = force_depth == 0 ? 1L : std::llround(prod * std::pow(2.0, 3.0 * force_depth - 1.5));
    S.init_topology(cfg.box, T.rc, (int) synth, 1);
    CHECK_EQ(S.L, T.L); CHECK_EQ(S.hL, T.hL);
    for (int d = 0; d < 3; ++d) CHECK_EQ(S.leaf_dims[d], T.leaf_dims[d]);
  }
  kern.init(eps, T.rc, T.L); RbdmkNear near; near.init(kern);
  // reference: full half set through the FP64 image halo (the spike's (R))
  std::vector<NearMode> full = near.half();   // accessor exists: RbdmkNear::half()
  for (auto& m : full) m.pi_pair = 1.0 / full.size();
  std::vector<Image> I_E; T.build_images(cfg.x.data(), cfg.N, I_E);
  std::vector<double> pr(cfg.N, 0), fr(3 * cfg.N, 0), pg(cfg.N, 0), fg(3 * cfg.N, 0);
  near.eval_level_fast(l, T, I_E, cfg.x.data(), cfg.q.data(), cfg.N, full, pr.data(), fr.data());
  RbdmkGridLevel<TF, TT> G; G.setup(T, near, l, w, sigma);
  G.evaluate(T, cfg.x.data(), cfg.q.data(), cfg.N, pg.data(), fg.data());
  if (eps == 1e-4) { CHECK_EQ(G.geom().r, 11); CHECK_EQ(G.geom().n, 30); }   // Review Focus 5
  if (eps == 1e-3) { CHECK_EQ(G.geom().r, 9); CHECK_EQ(G.geom().n, 24); }
  std::printf("  [%s L=%d l=%d eps=%g r=%d n=%d sigma=%.3f w=%d nbox=%d atoms/box=%.1f |M_D+|=%d grid %.3f s]\n", data + std::string(data).rfind('/') + 1,
              T.L, l, eps, G.geom().r, G.geom().n, G.sigma(), w, G.nbox(), (double) cfg.N / G.nbox(), G.nhalf(),
              [&] { double s = 0; for (int k = 0; k < RbdmkGridStages::S_NSTAGE; ++k) s += G.stage_seconds(k); return s; }());
  return compare(pr, fr, pg, fg);
}
// Phase 2 interface check: coef_half() must equal the direct structure factor of the box's own atoms,
// A_m(b) = sum_{j in b} q_j exp(-i kappa_{l,m} . x_j), for every mode of near.half(), to the FFT precision.
//
// DEVIATION FROM THE BRIEF (numerically wrong value, measured on ccmlin078 2026-10-08): the brief
// asserted 1e-9 * max|A| at the oracle kernel (w=10, sigma=1.263) "exact to ~1e-10 here". It is not:
// at sigma = 1.263 the ES kernel's truncation error is ~exp(-pi w sqrt(1-1/sigma)) ~ 6e-7, and the
// measured max |diff| is 1.24e-5 = 1.84e-6 max|A| (2.4e-7 sum|q|), the same class as the oracle
// level gate's 3e-6 -- for the m_z >= 0 and the conjugated m_z < 0 modes alike (8.4e-6 vs 1.24e-5),
// so it is the kernel, not the half()-order map. The check therefore runs twice:
//   (a) the oracle kernel w=10, sigma=1.263 at the oracle precision class, 1e-5 max|A|;
//   (b) w=12, sigma=2.0 (n=40), where the deconvolved FFT IS exact to the brief's 1e-9 max|A|
//       (measured 3.4e-10; the floor there is the Horner fit, fit_err 1.6e-10) -- the brief's bound
//       kept on a configuration where it holds, so a map error cannot hide under kernel error.
static void test_coef_half_direct(const char* data, int w, double sigma, double tol) {
  Config cfg; CHECK(parse_data_file(data, cfg));
  RbdmkTree T; T.init_topology(cfg.box, cfg.box[0] / 4, cfg.N, 200);
  if (T.L == 0) { T.L = 2; T.hL = T.rc / 4; for (int d = 0; d < 3; ++d) T.leaf_dims[d] = T.nroot[d] << 2; }
  RbdmkKernels kern; kern.init(1e-3, T.rc, T.L); RbdmkNear near; near.init(kern);
  const std::vector<NearMode>& half = near.half();
  RbdmkGridLevel<double, double> G; G.setup(T, near, 0, w, sigma);
  CHECK_EQ(G.nhalf(), (int) half.size());
  G.bin(T, cfg.x.data(), cfg.N);
  const int b = 0;                                   // box 0 (must be non-empty in these configs)
  G.forward_box(b, cfg.x.data(), cfg.q.data());
  std::vector<std::complex<double>> got(half.size()); G.coef_half(b, got.data());
  int bc[3]; double maxerr = 0, norm = 0; int nin = 0, nneg = 0;
  for (size_t s = 0; s < half.size(); ++s) {
    std::complex<double> ref(0, 0);
    for (int i = 0; i < cfg.N; ++i) {
      if (G.geom().box_of(T, &cfg.x[3 * i], bc) != b) continue;
      if (s == 0) ++nin;
      const double ph = -(half[s].kappa0[0] * cfg.x[3*i] + half[s].kappa0[1] * cfg.x[3*i+1] + half[s].kappa0[2] * cfg.x[3*i+2]);
      ref += cfg.q[i] * std::complex<double>(std::cos(ph), std::sin(ph));
    }
    if (half[s].m[2] < 0) ++nneg;
    maxerr = std::max(maxerr, std::abs(got[s] - ref)); norm = std::max(norm, std::abs(ref));
  }
  std::printf("coef_half vs direct (w=%d sigma=%.3f n=%d): box 0 holds %d atoms, %d of %zu half modes have m_z<0; "
              "max |diff| %.3e, max |A| %.3e, rel %.2e (bound %.0e)\n",
              w, sigma, G.geom().n, nin, nneg, half.size(), maxerr, norm, maxerr / norm, tol);
  CHECK(nin > 0); CHECK(nneg > 0);                   // the conj() branch is exercised
  CHECK(maxerr <= tol * norm);
}
static void test_level_vs_reference() {
  const char* L40 = "/mnt/ceph/users/xgao1/rbdmk/configs/L40/spce_L40.cfg1.data";
  const char* L80 = "/mnt/ceph/users/xgao1/rbdmk/configs/L80/spce_L80.cfg1.data";
  const char* L160 = "/mnt/ceph/users/xgao1/rbdmk/configs/L160/spce_L160.cfg1.data";
  test_coef_half_direct(L40, 10, 1.263, 1e-5);    // (a) oracle kernel: its truncation class
  test_coef_half_direct(L40, 12, 2.0, 1e-9);      // (b) converged kernel: the brief's 1e-9
  // oracle precision: both levels of a forced depth-2 tree (h = 10 and 5 A; 100 and 12.5 atoms/box)
  for (int l = 0; l < 2; ++l) {
    LevelErr e = level_errors<double, double>(L40, 1e-3, 4, 200, 2, l, 10, 1.263);
    std::printf("L40 dd l=%d pot %.2e/%.2e force %.2e/%.2e\n", l, e.pot_rms, e.pot_max, e.f_rms, e.f_max);
    CHECK(e.pot_max <= 1e-5); CHECK(e.f_max <= 1e-5);
  }
  // production precision at the same geometry
  for (int l = 0; l < 2; ++l) {
    LevelErr e = level_errors<float, float>(L40, 1e-3, 4, 200, 2, l, 9, 1.263);
    std::printf("L40 ff l=%d pot %.2e/%.2e force %.2e/%.2e\n", l, e.pot_rms, e.pot_max, e.f_rms, e.f_max);
    CHECK(e.pot_max <= 1.5e-4); CHECK(e.f_max <= 8e-5); CHECK(e.f_rms <= 2e-5);
  }
  // PRODUCTION precision at production occupancy (ruling I8): L=160 level 0 = 6,418 atoms/box (the measured
  // FP32 floor's worst case), level 1 = 802 atoms/box; reference costs ~7 us/atom = ~3 s per level. Print every number.
  for (int l = 0; l < 2; ++l) {
    LevelErr e = level_errors<float, float>(L160, 1e-3, 4, 200, -1, l, 9, 1.263);
    std::printf("L160 ff l=%d pot %.2e/%.2e force %.2e/%.2e\n", l, e.pot_rms, e.pot_max, e.f_rms, e.f_max);
    CHECK(e.pot_max <= 1.5e-4); CHECK(e.f_max <= 8e-5); CHECK(e.f_rms <= 2e-5);
  }
  // eps 1e-4: radius 11, n_g must come out 30 (Review Focus 5) -- oracle AND production classes, L=80 level 0
  { LevelErr e = level_errors<double, double>(L80, 1e-4, 4, 200, -1, 0, 10, 1.263);
    std::printf("L80 dd eps1e-4 pot %.2e/%.2e force %.2e/%.2e\n", e.pot_rms, e.pot_max, e.f_rms, e.f_max);
    CHECK(e.pot_max <= 1e-5); CHECK(e.f_max <= 1e-5); }
  { LevelErr e = level_errors<float, float>(L80, 1e-4, 4, 200, -1, 0, 9, 1.263);
    std::printf("L80 ff eps1e-4 pot %.2e/%.2e force %.2e/%.2e\n", e.pot_rms, e.pot_max, e.f_rms, e.f_max);
    CHECK(e.pot_max <= 1.5e-4); CHECK(e.f_max <= 8e-5); CHECK(e.f_rms <= 2e-5); }
}

// ================================================================== final review Important 2
// n >= nloc (ruling Final-2). Before the fix RbdmkGridLevel::setup aborted whenever the local block
// nloc = ceil(h/hg) + w + 4 exceeded n = next_smooth(ceil(sigma_req (2r+1))) -- on legal input:
// eps 1e-2 (both classes), 3e-3 / 5e-3 (oracle w = 10). Now n is the smallest smooth n >= both.
//  (a) geometry table over eps x w: nloc(n) <= n always; n unchanged wherever the old n already
//      satisfied it; at eps 1e-3 (w 9 and 10) n == 24 and at eps 1e-4 n == 30 (pinned);
//  (b) eps 1e-2 production (<float,float>, w 9) and eps 3e-3 oracle (<double,double>, w 10) --
//      both previously aborted -- evaluate L=80 level 0 against eval_level_fast within the bound
//      of their precision class (production 1.5e-4 / 8e-5 / 2e-5, oracle 1e-5 / 1e-5).
static void test_nloc_rule() {
  const double box[3] = {80, 80, 80};
  std::printf("n >= nloc rule (L=80 box, rc 20, level 0):\n   eps     w  r  n_old nloc_old  n_new nloc_new  sigma\n");
  for (double eps : {3e-2, 1e-2, 5e-3, 3e-3, 1e-3, 1e-4})
    for (int w : {9, 10}) {
      RbdmkTree T; T.init_topology(box, 20.0, 51345, 200);
      RbdmkKernels kern; kern.init(eps, T.rc, T.L); RbdmkNear near; near.init(kern);
      RbdmkGridGeom G0; double s0; G0.init(T, near, 0, 1.263, s0);        // no local-block rule
      RbdmkGridGeom G1; double s1; G1.init(T, near, 0, 1.263, s1, w);     // the rule
      const int nl0 = G0.nloc_for(G0.n, w), nl1 = G1.nloc_for(G1.n, w);
      std::printf("  %-7g %2d %2d  %4d  %4d%s   %4d  %4d     %.3f\n", eps, w, G1.r, G0.n, nl0,
                  nl0 > G0.n ? " (was ABORT)" : "            ", G1.n, nl1, s1);
      CHECK(nl1 <= G1.n);
      CHECK_EQ(G1.n, rbdmk_next_smooth(G1.n));
      CHECK(G1.n >= G0.n);
      if (nl0 <= G0.n) CHECK_EQ(G1.n, G0.n);                               // unchanged where it was legal
      CHECK_REL(s1, (double) G1.n / (2 * G1.r + 1), 1e-15);
      if (eps == 1e-3) CHECK_EQ(G1.n, 24);
      if (eps == 1e-4) CHECK_EQ(G1.n, 30);
      if ((eps == 1e-2) || (eps == 3e-3 && w == 10)) CHECK(nl0 > G0.n);  // these were the aborts
    }
}
template <typename TF, typename TT>
static LevelErr level_errors(const char* data, double eps, int nz, int npl, int force_depth, int l, int w, double sigma);
static void test_nloc_evaluate() {
  const char* L80 = "/mnt/ceph/users/xgao1/rbdmk/configs/L80/spce_L80.cfg1.data";
  { LevelErr e = level_errors<float, float>(L80, 1e-2, 4, 200, -1, 0, 9, 1.263);
    std::printf("L80 ff eps1e-2 (was ABORT) pot %.2e/%.2e force %.2e/%.2e\n", e.pot_rms, e.pot_max, e.f_rms, e.f_max);
    CHECK(e.pot_max <= 1.5e-4); CHECK(e.f_max <= 8e-5); CHECK(e.f_rms <= 2e-5); }
  { LevelErr e = level_errors<double, double>(L80, 3e-3, 4, 200, -1, 0, 10, 1.263);
    std::printf("L80 dd eps3e-3 (was ABORT) pot %.2e/%.2e force %.2e/%.2e\n", e.pot_rms, e.pot_max, e.f_rms, e.f_max);
    CHECK(e.pot_max <= 1e-5); CHECK(e.f_max <= 1e-5); }
}

// ================================================================== Task 3: edge cases
// Synthetic neutral configs: positions chosen to hit the dangerous places.
static void synth(std::vector<double>& x, std::vector<double>& q, const double box[3], double rc, int nper, unsigned seed) {
  x.clear(); q.clear();
  std::mt19937_64 rng(seed); std::uniform_real_distribution<double> U(0.0, 1.0);
  const int nr[3] = {(int) std::lround(box[0] / rc), (int) std::lround(box[1] / rc), (int) std::lround(box[2] / rc)};
  auto push = [&](double a, double b, double c, double qq) { x.push_back(a); x.push_back(b); x.push_back(c); q.push_back(qq); };
  int sgn = 1;
  for (int i = 0; i < nr[0]; ++i) for (int j = 0; j < nr[1]; ++j) for (int k = 0; k < nr[2]; ++k) {
    for (int a = 0; a < nper; ++a) { push((i + U(rng)) * rc, (j + U(rng)) * rc, (k + U(rng)) * rc, sgn); sgn = -sgn; }
    push(i * rc, j * rc, k * rc, sgn); sgn = -sgn;                                  // exactly on a root-cube corner
  }
  for (int d = 0; d < 3; ++d) { double p[3] = {0.37 * box[0], 0.61 * box[1], 0.23 * box[2]}; p[d] = box[d] - 1e-13;
    push(p[0], p[1], p[2], sgn); sgn = -sgn; }                                       // an ulp below the top face
  double qs = 0; for (double v : q) qs += v; q.back() -= qs;                         // exact neutrality
}
static void test_faces_wrap_empty_noncubic() {
  const double box[3] = {60, 80, 100};              // nroot = 3 x 4 x 5 at rc = 20 (Review Focus 3)
  std::vector<double> x, q; synth(x, q, box, 20.0, 40, 20261008u);
  RbdmkTree T; T.init_topology(box, 20.0, (int) q.size(), 4);   // npl 4 -> depth >= 1
  RbdmkKernels kern; kern.init(1e-3, T.rc, T.L); RbdmkNear near; near.init(kern);
  std::vector<NearMode> full = near.half(); for (auto& m : full) m.pi_pair = 1.0 / full.size();
  std::vector<Image> I_E; T.build_images(x.data(), (int) q.size(), I_E);
  const int N = (int) q.size();
  for (int l = 0; l < T.L; ++l) {
    std::vector<double> pr(N, 0), fr(3*N, 0), pg(N, 0), fg(3*N, 0);
    near.eval_level_fast(l, T, I_E, x.data(), q.data(), N, full, pr.data(), fr.data());
    RbdmkGridLevel<double, double> G; G.setup(T, near, l, 10, 1.263);
    G.evaluate(T, x.data(), q.data(), N, pg.data(), fg.data());     // must not abort on face atoms
    LevelErr e = compare(pr, fr, pg, fg);
    CHECK(e.pot_max <= 1e-5); CHECK(e.f_max <= 1e-5);
    // energy identity: 1/2 sum q pot agrees to the same tolerance
    double Ur = 0, Ug = 0; for (int i = 0; i < N; ++i) { Ur += 0.5*q[i]*pr[i]; Ug += 0.5*q[i]*pg[i]; }
    CHECK_REL(Ug, Ur, 1e-5);
    std::printf("faces/non-cubic 60x80x100 N=%d L=%d l=%d pot %.2e/%.2e force %.2e/%.2e  U grid %.10e ref %.10e rel %.2e\n",
                N, T.L, l, e.pot_rms, e.pot_max, e.f_rms, e.f_max, Ug, Ur, std::fabs(Ug - Ur) / std::fabs(Ur));
  }
  // Atom EXACTLY at box[d]: production wraps xw into [0,prd) BEFORE the grid sees it, so the module contract is
  // "input already wrapped": x = box[d] wrapped = 0 must bin to box 0 (checked via box_of), and an UNWRAPPED
  // x = box[d] must be rejected loudly (box_of returns -1 / evaluate aborts with a message), never silently binned.
  //
  // TOLERANT RULE (controller ruling after Task 3): production's wrap maps x = -1e-17 to xw == prd EXACTLY, so
  // x == box[d] (and a just-below value that floor-rounds up to nint) now wraps to box 0 -- the atom is then at
  // x - box[d] -- and only x < 0 or x > box[d] is rejected. The Task 3 assertion box_of(x = box) == -1 became == 0.
  { double xx[3] = {0.0, 1.0, 1.0}; int bc[3], wm = -1; RbdmkGridGeom G0; double sg; G0.init(T, near, 0, 1.263, sg);
    CHECK_EQ(G0.box_of(T, xx, bc), 0);
    xx[0] = box[0]; CHECK_EQ(G0.box_of(T, xx, bc, &wm), 0); CHECK_EQ(wm, 1); CHECK_EQ(bc[0], 0);
    xx[0] = std::nextafter(box[0], 0.0); CHECK_EQ(G0.box_of(T, xx, bc, &wm), (G0.nint[0] - 1) * G0.nint[1] * G0.nint[2]);
    CHECK_EQ(bc[0], G0.nint[0] - 1); CHECK_EQ(wm, 0);
    xx[0] = box[0] + 1e-9; CHECK_EQ(G0.box_of(T, xx, bc), -1);
    xx[0] = -1e-17; CHECK_EQ(G0.box_of(T, xx, bc), -1);
    xx[0] = 1.0; xx[2] = box[2]; CHECK_EQ(G0.box_of(T, xx, bc, &wm), 0); CHECK_EQ(wm, 4); }
  // ...and a wrapped atom is EVALUATED as the atom at x - box[d]: the config with one atom moved from x = 0 to x = box
  // on every axis gives the same pot/force (bitwise: x - box is exactly 0 here). Without the coordinate wrap the
  // spread stencil would land a whole box away from box 0's block and abort.
  { std::vector<double> xa(x), xb(x); const int N = (int) q.size(); int i0 = -1;
    for (int i = 0; i < N; ++i) if (x[3*i] == 0.0 && x[3*i+1] == 0.0 && x[3*i+2] == 0.0) { i0 = i; break; }
    CHECK(i0 >= 0);
    if (i0 >= 0) for (int d = 0; d < 3; ++d) xb[3*i0 + d] = box[d];
    for (int l = 0; l < T.L; ++l) {
      std::vector<double> pa(N, 0), fa(3*N, 0), pb(N, 0), fb(3*N, 0);
      RbdmkGridLevel<double, double> G; G.setup(T, near, l, 10, 1.263);
      G.evaluate(T, xa.data(), q.data(), N, pa.data(), fa.data());
      G.evaluate(T, xb.data(), q.data(), N, pb.data(), fb.data());
      LevelErr e = compare(pa, fa, pb, fb);
      std::printf("wrapped atom at x=box (l=%d): pot %.2e force %.2e vs the same atom at x=0\n", l, e.pot_max, e.f_max);
      CHECK_EQ(e.pot_max, 0.0); CHECK_EQ(e.f_max, 0.0);
    } }
  // bin() names the atom (Task 3 review minor). Final review Important 2: the module THROWS
  // std::runtime_error("rbdmk grid: ...") instead of std::abort() (RBDMK maps it to error->one),
  // so the old fork/death test is now an in-process catch: evaluate with atom 1 at x > box must
  // throw, and the message must name atom 1.
  { std::vector<double> xd = {1.0, 1.0, 1.0, box[0] + 1.0, 2.0, 2.0}, qd = {1.0, -1.0}, pd(2, 0), fd(6, 0);
    RbdmkGridLevel<double, double> G; G.setup(T, near, 0, 10, 1.263);
    std::string msg; bool threw = false;
    try { G.evaluate(T, xd.data(), qd.data(), 2, pd.data(), fd.data()); }
    catch (const std::runtime_error& e) { threw = true; msg = e.what(); }
    std::printf("bin outside-box: %s, message names atom 1: %s  [%s]\n", threw ? "threw" : "DID NOT THROW",
                msg.find("atom 1 ") != std::string::npos ? "yes" : "NO", msg.c_str());
    CHECK(threw); CHECK(msg.find("atom 1 ") != std::string::npos); CHECK(msg.rfind("rbdmk grid: ", 0) == 0); }
  // ...and the other user-reachable fatal paths throw too: kernel width outside [2,16], a level
  // outside [0,L), and RbdmkESKernel::init on its own.
  { auto throws = [](auto&& f) { try { f(); } catch (const std::runtime_error&) { return true; } return false; };
    RbdmkGridLevel<double, double> G;
    CHECK(throws([&] { G.setup(T, near, 0, 17, 1.263); }));
    CHECK(throws([&] { G.setup(T, near, 0, 1, 1.263); }));
    CHECK(throws([&] { G.setup(T, near, T.L, 10, 1.263); }));
    CHECK(throws([&] { G.setup(T, near, -1, 10, 1.263); }));
    CHECK(throws([&] { RbdmkESKernel K; K.init(20, 1.263); }));
    CHECK(!throws([&] { G.setup(T, near, 0, 10, 1.263); }));    // the object is reusable after a throw
    std::printf("w/level/kernel-width refusals throw std::runtime_error: ok\n"); }
  // N = 0: evaluate must be a no-op (no FFT, no abort) -- Review Focus 2.
  { RbdmkGridLevel<double, double> G; G.setup(T, near, 0, 10, 1.263); G.evaluate(T, nullptr, nullptr, 0, nullptr, nullptr); }
  // nz = 3 and nz = 8 at eps 1e-3 (ruling I12): the grid derives from the tree, not from nz = 4.
  for (int nz : {3, 8}) {
    const double b2[3] = {nz * 10.0, nz * 10.0, nz * 10.0};
    std::vector<double> x2, q2; synth(x2, q2, b2, 10.0, 30, 7u + nz);
    RbdmkTree T2; T2.init_topology(b2, 10.0, (int) q2.size(), 4);
    RbdmkKernels k2; k2.init(1e-3, T2.rc, T2.L); RbdmkNear n2; n2.init(k2);
    std::vector<NearMode> f2 = n2.half(); for (auto& m : f2) m.pi_pair = 1.0 / f2.size();
    std::vector<Image> I2; T2.build_images(x2.data(), (int) q2.size(), I2);
    const int N2 = (int) q2.size(); std::vector<double> pr(N2, 0), fr(3*N2, 0), pg(N2, 0), fg(3*N2, 0);
    n2.eval_level_fast(0, T2, I2, x2.data(), q2.data(), N2, f2, pr.data(), fr.data());
    RbdmkGridLevel<double, double> G; G.setup(T2, n2, 0, 10, 1.263);
    G.evaluate(T2, x2.data(), q2.data(), N2, pg.data(), fg.data());
    LevelErr e = compare(pr, fr, pg, fg); std::printf("nz=%d pot %.2e force %.2e\n", nz, e.pot_max, e.f_max);
    CHECK(e.pot_max <= 1e-5); CHECK(e.f_max <= 1e-5);
  }
  // Isotropic scaling (ruling I11, spec rev 3 §4): U(s x; s box) = U(x; box)/s exactly in the continuum; for the
  // grid route it holds only if period, spacing, deconvolution and twists all scale with the box. Rebuild everything
  // at s = 1.01 (coordinates, box, rc) and check pot -> pot/s, force -> force/s^2 to the oracle tolerance.
  //
  // DEVIATION FROM THE BRIEF (measured on ccmlin078, 2026-10-08; task-3-report.md): the brief rebuilt the mode
  // table with RbdmkNear::init at s, and that fails at pot 2.89e-04 / force 4.37e-04 -- for the REFERENCE
  // eval_level_fast too (2.89e-04 / 4.38e-04), so it is not the grid. RbdmkNear::init truncates the PSWF
  // spectrum with psit(t >= 1) = 0 while psi0(c,1)/psi0(c,0) = 7.7e-4 != 0, and t = |kappa| h / c is exactly 1
  // on the |m|^2 = nf^2/4 (h0 term) and |m|^2 = nf^2 (h1 term) shells, so roundoff at s = 1.01 flips them: the
  // 6 (3,4,0)-type modes change a0 by 2.5e-3 relative and 6 (6,8,0)-type modes appear (2070 -> 2076). The same
  // rebuild is exact at s = 2 and 1.25 (no flip) and fails again at s = 0.75. Production NPT keeps the mode set
  // and scales it with RbdmkNear::rescale -- the derivative the virial = U/3 identity is about -- so the gate
  // below rebuilds tree, kernels and grid at s and takes the mode table from near.rescale(s): measured
  // 6.45e-15 / 5.78e-15. The init() rebuild is still run and printed, and its difference from rescale() is
  // asserted to live ONLY on those two shells, so any other non-scaling term in the table would fail here.
  { const double s = 1.01; double bs[3] = {s * box[0], s * box[1], s * box[2]};
    std::vector<double> xs(x); for (double& v : xs) v *= s;
    RbdmkTree Ts; Ts.init_topology(bs, s * 20.0, (int) q.size(), 4);
    RbdmkKernels ks; ks.init(1e-3, Ts.rc, Ts.L); RbdmkNear ni; ni.init(ks);    // the brief's rebuild
    RbdmkNear ns = near; ns.rescale(s);                                         // production's NPT path
    CHECK_EQ(Ts.L, T.L); CHECK_REL(ns.dkappa0, ni.dkappa0, 1e-15);
    const int N = (int) q.size(); std::vector<double> p1(N, 0), f1(3*N, 0), p2(N, 0), f2v(3*N, 0), p3(N, 0), f3(3*N, 0);
    RbdmkGridLevel<double, double> G1; G1.setup(T, near, 0, 10, 1.263); G1.evaluate(T, x.data(), q.data(), N, p1.data(), f1.data());
    RbdmkGridLevel<double, double> G2; G2.setup(Ts, ns, 0, 10, 1.263); G2.evaluate(Ts, xs.data(), q.data(), N, p2.data(), f2v.data());
    RbdmkGridLevel<double, double> G3; G3.setup(Ts, ni, 0, 10, 1.263); G3.evaluate(Ts, xs.data(), q.data(), N, p3.data(), f3.data());
    for (double& v : p2) v *= s; for (double& v : f2v) v *= s * s;
    for (double& v : p3) v *= s; for (double& v : f3) v *= s * s;
    LevelErr e = compare(p1, f1, p2, f2v); std::printf("scaling s=%.2f pot %.2e force %.2e\n", s, e.pot_max, e.f_max);
    CHECK(e.pot_max <= 1e-5); CHECK(e.f_max <= 1e-5);
    CHECK(e.pot_max <= 1e-12); CHECK(e.f_max <= 1e-12);    // measured 6.45e-15 / 5.78e-15: the scaling is EXACT
    LevelErr ei = compare(p1, f1, p3, f3);
    std::printf("scaling s=%.2f with RbdmkNear::init at s (brief's form; NOT gated, band-edge flip): pot %.2e force %.2e, "
                "|M_D+| %zu -> %zu\n", s, ei.pot_max, ei.f_max, near.half().size(), ni.half().size());
    // init(s) vs rescale(s): every mode off the two t = 1 shells agrees to roundoff, in set and in a0.
    const int nf = (int) std::ceil(3.0 * kern.c / M_PI);
    auto on_shell = [&](const int* m) { const int m2 = m[0]*m[0] + m[1]*m[1] + m[2]*m[2]; return 4 * m2 == nf * nf || m2 == nf * nf; };
    double amax = 0; for (const auto& m : ns.half()) amax = std::max(amax, std::fabs(m.a0));
    int noff = 0, nmatch = 0;
    for (const auto& a : ni.half()) {
      const NearMode* b = nullptr;
      for (const auto& c : ns.half()) if (c.m[0] == a.m[0] && c.m[1] == a.m[1] && c.m[2] == a.m[2]) { b = &c; break; }
      if (on_shell(a.m)) continue;
      if (!b || std::fabs(a.a0 - b->a0) > 1e-13 * amax) ++noff; else ++nmatch;
    }
    for (const auto& b : ns.half()) {
      bool found = false; for (const auto& a : ni.half()) if (a.m[0] == b.m[0] && a.m[1] == b.m[1] && a.m[2] == b.m[2]) { found = true; break; }
      if (!found && !on_shell(b.m)) ++noff;
    }
    CHECK_EQ(noff, 0); CHECK(nmatch > 2000); }
  // Empty boxes: 2 atoms only, in one root cube (Review Focus 2) -- every other box empty, level still exact.
  { std::vector<double> x2 = {1.0, 1.0, 1.0, 3.0, 2.0, 1.5}, q2 = {1.0, -1.0};
    RbdmkTree T2; T2.init_topology(box, 20.0, 2, 1);           // depth from the formula, L >= 0
    if (T2.L == 0) { T2.L = 1; T2.hL = T2.rc / 2; for (int d = 0; d < 3; ++d) T2.leaf_dims[d] = T2.nroot[d] << 1; }
    RbdmkKernels k2; k2.init(1e-3, T2.rc, T2.L); RbdmkNear n2; n2.init(k2);
    std::vector<NearMode> f2 = n2.half(); for (auto& m : f2) m.pi_pair = 1.0 / f2.size();
    std::vector<Image> I2; T2.build_images(x2.data(), 2, I2);
    std::vector<double> pr(2, 0), fr(6, 0), pg(2, 0), fg(6, 0);
    n2.eval_level_fast(0, T2, I2, x2.data(), q2.data(), 2, f2, pr.data(), fr.data());
    RbdmkGridLevel<double, double> G; G.setup(T2, n2, 0, 10, 1.263);
    G.evaluate(T2, x2.data(), q2.data(), 2, pg.data(), fg.data());
    LevelErr e = compare(pr, fr, pg, fg);
    std::printf("empty boxes (2 atoms, L=%d, nbox=%d): pot %.2e force %.2e\n", T2.L, G.nbox(), e.pot_max, e.f_max);
    CHECK(e.pot_max <= 1e-5); CHECK(e.f_max <= 1e-5); }
}

int main() {
  test_kernel_ft(); test_kernel_pad(); test_geom();
  test_level_vs_reference();
  test_nloc_rule(); test_nloc_evaluate();
  test_faces_wrap_empty_noncubic();
  if (g_failures) { std::printf("test_grid: %d FAILURES\n", g_failures); return 1; }
  std::printf("test_grid: PASS\n"); return 0;
}
