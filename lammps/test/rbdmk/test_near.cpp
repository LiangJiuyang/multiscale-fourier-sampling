#include "check.h"
#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include "math_pswf.h"
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <vector>
using namespace LAMMPS_NS;
using namespace LAMMPS_NS::MathPSWF;

static const double PI = 3.14159265358979323846;

// Independent recomputation of the c2 moment used for the m=0 limit:
//   c2 = int_0^1 psi0(x) x^2 dx / int_0^1 psi0(x) dx   (composite Simpson).
static double moment_c2(double c) {
  const int N = 4000;
  double h = 1.0 / N, num = 0, den = 0;
  for (int i = 0; i <= N; ++i) {
    double x = i * h;
    double w = (i == 0 || i == N) ? 1.0 : ((i & 1) ? 4.0 : 2.0);
    double f = prolate0_eval(c, x);
    num += w * f * x * x;
    den += w * f;
  }
  return num / den;
}

int main() {
  const double eps = 1e-8;
  const double h0 = 4.0;
  RbdmkKernels K;
  K.init(eps, h0, 5);
  const double c = K.c;
  const double h1 = h0 / 2.0;

  RbdmkNear N;
  N.init(K);

  const auto& half = N.half();
  CHECK_TRUE(half.size() > 0);

  // ---- Test 1: dyadic level scaling a_level(a0,l) == a0 * 2^l ----
  {
    double a0 = -0.37;
    for (int l = 0; l < 6; ++l) CHECK_CLOSE(RbdmkNear::a_level(a0, l), a0 * std::pow(2.0, l), 1e-15);
  }

  // ---- Test 4a: half-space + finiteness + m=0-present-once ----
  {
    int nzero = 0;
    double pisum = 0.0;
    std::map<std::array<int, 3>, int> seen;
    for (const auto& nm : half) {
      // finite
      CHECK_TRUE(std::isfinite(nm.a0));
      CHECK_TRUE(std::isfinite(nm.pi_pair));
      CHECK_TRUE(nm.pi_pair >= 0.0);
      // half-space: m==0 OR first nonzero component > 0
      bool zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
      bool halfp = (nm.m[0] > 0) || (nm.m[0] == 0 && nm.m[1] > 0) ||
                   (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] > 0);
      CHECK_TRUE(zero || halfp);
      if (zero) ++nzero;
      // no duplicates
      std::array<int, 3> key{nm.m[0], nm.m[1], nm.m[2]};
      CHECK_TRUE(seen.find(key) == seen.end());
      seen[key] = 1;
      // kappa0 == dkappa0 * m
      CHECK_CLOSE(nm.kappa0[0], N.dkappa0 * nm.m[0], 1e-13);
      CHECK_CLOSE(nm.kappa0[1], N.dkappa0 * nm.m[1], 1e-13);
      CHECK_CLOSE(nm.kappa0[2], N.dkappa0 * nm.m[2], 1e-13);
      pisum += nm.pi_pair;
    }
    // exactly one m=0 mode
    CHECK_TRUE(nzero == 1);
    // finite set within box radius
    CHECK_TRUE((int) half.size() <= (2 * N.radius + 1) * (2 * N.radius + 1) * (2 * N.radius + 1));
    // ---- Test 4b: sum pi_pair == 1 ----
    CHECK_CLOSE(pisum, 1.0, 1e-12);
  }

  // ---- Test 2: a0 at a known kappa matches the explicit formula ----
  {
    const double g0 = prolate0_eval(c, 0.0);
    const double dk = N.dkappa0;
    const double pref = (dk * dk * dk) / std::pow(2.0 * PI, 3);
    for (const auto& nm : half) {
      double km = std::sqrt(nm.kappa0[0] * nm.kappa0[0] + nm.kappa0[1] * nm.kappa0[1] +
                            nm.kappa0[2] * nm.kappa0[2]);
      double expect;
      if (km == 0.0) {
        // m=0 continuous limit: 4pi * pref * 0.5*(h1^2-h0^2) * psi~''(0)/c^2,
        // psi~''(0)/c^2 = -c2  (moment identity).
        double c2 = moment_c2(c);
        expect = 4.0 * PI * pref * 0.5 * (h1 * h1 - h0 * h0) * (-c2);
      } else {
        auto psit = [&](double s) { return s >= 1.0 ? 0.0 : prolate0_eval(c, s) / g0; };
        expect = 4.0 * PI * pref * (psit(km * h1 / c) - psit(km * h0 / c)) / (km * km);
      }
      // Corner modes where km*h1/c (or km*h0/c) lands right at the psi~_0
      // cutoff argument ~= 1 hit PSWF roundoff in prolate0_eval: the closed-form
      // expect is an exact 0 (from the psit() hard cutoff at s>=1), while the
      // actual a0 evaluates a tiny residual (observed ~3.68e-13 under
      // gcc-13.3.0 -O2, compiler/opt-dependent) instead of an exact 0. This is
      // roundoff in the corner-mode evaluation, not a logic error in a0, so
      // loosen the absolute floor to stay robust across compilers/opt levels.
      CHECK_CLOSE(nm.a0, expect, 1e-11 + 1e-11 * std::fabs(expect));
    }
  }

  // ---- Test 3: DESIGN VALIDATION -- full symmetric trapezoidal sum ----
  //   D_0^trap(r) = sum_{m in M_D} a_{0,m} e^{i kappa0.r}  ~=  K.Dl(0,|r|).
  // Uses the full (both +/-m, m=0 once) set from build_full().
  {
    std::vector<NearMode> full;
    N.build_full(full);
    // full set: m=0 once, and both signs of every nonzero half mode
    CHECK_TRUE(full.size() == 2 * half.size() - 1);

    double dirs[4][3] = {{1, 0, 0}, {1, 1, 0}, {1, 1, 1}, {0.3, 0.7, 0.6}};
    double maxerr = 0.0;
    for (auto& d : dirs) {
      double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      double u[3] = {d[0] / n, d[1] / n, d[2] / n};
      for (double rr = 0.05; rr <= 2.0001; rr += 0.05) {
        double r = rr * h0;
        double D = K.Dl(0, r);
        double s = 0.0;
        for (const auto& nm : full)
          s += nm.a0 * std::cos((nm.kappa0[0] * u[0] + nm.kappa0[1] * u[1] + nm.kappa0[2] * u[2]) * r);
        double e = std::fabs(s - D);
        if (e > maxerr) maxerr = e;
      }
    }
    printf("[test3] D_0 trapezoidal reproduction max abs error = %.4e (tol %.1e)\n", maxerr, 1e-6);
    CHECK_TRUE(maxerr <= 1e-6);
  }

  // ---- sample(): reproducible multinomial over M_D+ ----
  {
    std::vector<NearMode> b1, b2, b3;
    N.sample(200, 777ULL, b1);
    N.sample(200, 777ULL, b2);
    N.sample(200, 778ULL, b3);
    CHECK_TRUE((int) b1.size() == 200);
    // same seed -> identical batch
    bool same = (b1.size() == b2.size());
    for (size_t i = 0; same && i < b1.size(); ++i)
      same = same && b1[i].m[0] == b2[i].m[0] && b1[i].m[1] == b2[i].m[1] && b1[i].m[2] == b2[i].m[2];
    CHECK_TRUE(same);
    // different seed -> (very likely) different batch
    bool diff = false;
    for (size_t i = 0; i < b1.size() && i < b3.size(); ++i)
      if (b1[i].m[0] != b3[i].m[0] || b1[i].m[1] != b3[i].m[1] || b1[i].m[2] != b3[i].m[2]) diff = true;
    CHECK_TRUE(diff);
    // every drawn mode belongs to the half set
    for (const auto& nm : b1) {
      bool found = false;
      for (const auto& h : half)
        if (h.m[0] == nm.m[0] && h.m[1] == nm.m[1] && h.m[2] == nm.m[2]) { found = true; break; }
      CHECK_TRUE(found);
    }
  }

  // ---- Task 12: eval_level() vs brute-force plane-wave-over-colleagues ----
  // l=0, a small n=6 system in a box=[12,12,12] (rc=4.0=K.h0, nroot=3^3,
  // matching RbdmkFar/RbdmkTree test conventions). Fixed batch: N.sample(6)
  // plus explicit m=0 and a couple of nonzero half() modes, so both the
  // self-pair (factor=1) and paired (factor=2) branches are exercised.
  //
  // Reference: an INDEPENDENT brute-force double loop (target i x colleague
  // image a, no box-coefficient binning) over the SAME trapezoidal
  // plane-wave kernel and the SAME colleague set eval_level uses --
  // per the Task-11-review aliasing note, this is deliberately NOT compared
  // against the analytic Dl (true-kernel accuracy is a later task); it only
  // checks that eval_level's box-coefficient aggregation reproduces the
  // direct pairwise sum exactly.
  {
    RbdmkTree T;
    double box[3] = {12.0, 12.0, 12.0};
    const int n = 6;
    T.init_topology(box, 4.0, n, 200);    // ratio<=1 -> L=0 (root cubes only)
    CHECK_TRUE(T.L == 0);

    double x[3 * n] = {
        2.0, 2.0, 2.0,
        6.0, 6.0, 6.0,
        10.0, 10.0, 10.0,
        2.0, 6.0, 10.0,
        9.5, 1.0, 5.5,
        0.5, 0.5, 0.5,
    };
    double q[n] = {1.0, -0.5, 0.3, -0.2, 0.4, -1.0};

    std::vector<Image> I_E;
    T.build_images(x, n, I_E);
    CHECK_TRUE(!I_E.empty());

    // Fixed batch: a size-6 multinomial sample, plus explicit m=0 and two
    // nonzero half() modes (deduped is fine -- eval_level/brute force must
    // agree regardless of duplicates).
    std::vector<NearMode> batch;
    N.sample(6, 4242ULL, batch);
    const NearMode* zero_mode = nullptr;
    for (const auto& nm : half)
      if (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0) { zero_mode = &nm; break; }
    CHECK_TRUE(zero_mode != nullptr);
    batch.push_back(*zero_mode);    // exercise the self-pair (factor=1) branch
    int nonzero_added = 0;
    for (const auto& nm : half) {
      if (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0) continue;
      batch.push_back(nm);
      if (++nonzero_added >= 2) break;
    }
    CHECK_TRUE((int) batch.size() >= 3);

    const int l = 0;

    // (a) eval_level
    std::vector<double> pot_a(n, 0.0), force_a(3 * n, 0.0);
    N.eval_level(l, T, I_E, x, q, n, batch, pot_a.data(), force_a.data());

    // (b) brute force: direct target x colleague-image double loop, no
    // box-coefficient binning.
    std::vector<double> pot_b(n, 0.0), force_b(3 * n, 0.0);
    const int p = (int) batch.size();
    const double scale = std::ldexp(1.0, l);
    for (int i = 0; i < n; ++i) {
      double xi[3] = {x[3 * i], x[3 * i + 1], x[3 * i + 2]};
      long B = T.box_index(l, xi);
      long coll[27];
      int cnt = 0;
      T.colleagues(l, B, coll, cnt);

      for (const auto& im : I_E) {
        long Sb = T.box_index(l, im.y);
        bool in_coll = false;
        for (int c = 0; c < cnt; ++c)
          if (coll[c] == Sb) { in_coll = true; break; }
        if (!in_coll) continue;
        double qa = q[im.atom];

        for (const auto& nm : batch) {
          if (nm.pi_pair <= 0.0) continue;
          double kappa[3] = {scale * nm.kappa0[0], scale * nm.kappa0[1], scale * nm.kappa0[2]};
          double al = RbdmkNear::a_level(nm.a0, l);
          double ph = kappa[0] * (xi[0] - im.y[0]) + kappa[1] * (xi[1] - im.y[1]) +
                      kappa[2] * (xi[2] - im.y[2]);
          std::complex<double> Z = al * qa * std::complex<double>(std::cos(ph), std::sin(ph));
          bool is_zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
          double pairFactor = is_zero ? 1.0 : 2.0;
          double factor = pairFactor / (double) p / nm.pi_pair;

          pot_b[i] += factor * Z.real();
          double coeff = q[i] * factor * Z.imag();
          force_b[3 * i + 0] += coeff * kappa[0];
          force_b[3 * i + 1] += coeff * kappa[1];
          force_b[3 * i + 2] += coeff * kappa[2];
        }
      }
    }

    double max_pot_err = 0.0, max_force_err = 0.0;
    for (int i = 0; i < n; ++i) {
      max_pot_err = std::max(max_pot_err, std::fabs(pot_a[i] - pot_b[i]));
      CHECK_CLOSE(pot_a[i], pot_b[i], 1e-11);
    }
    for (int i = 0; i < 3 * n; ++i) {
      max_force_err = std::max(max_force_err, std::fabs(force_a[i] - force_b[i]));
      CHECK_CLOSE(force_a[i], force_b[i], 1e-11);
    }
    printf("[Task12] eval_level vs brute-force: max|dpot|=%.3e max|dforce|=%.3e\n", max_pot_err,
           max_force_err);
  }

  // ---- Task 13: phase-squaring recurrence (Implementation remark 3) ----
  // Pure math sanity check, independent of RbdmkNear: repeatedly squaring +
  // renormalizing z^{(0)} = exp(-i kappa0.y) must reproduce the closed-form
  // exp(-i * 2^l * kappa0.y) to 1e-12 at every level l, since kappa_l =
  // 2^l*kappa0 => exp(i kappa_l.r) = (exp(i kappa0.r))^(2^l).
  {
    double kappa0[3] = {0.7, -0.4, 1.1};
    double y[3] = {1.234, -0.789, 2.345};
    double ph0 = -(kappa0[0] * y[0] + kappa0[1] * y[1] + kappa0[2] * y[2]);
    std::complex<double> z(std::cos(ph0), std::sin(ph0));
    double maxerr = 0.0;
    for (int l = 0; l <= 6; ++l) {
      double scale = std::pow(2.0, l);
      double ph = -(scale * kappa0[0] * y[0] + scale * kappa0[1] * y[1] + scale * kappa0[2] * y[2]);
      std::complex<double> expect(std::cos(ph), std::sin(ph));
      double e = std::abs(z - expect);
      maxerr = std::max(maxerr, e);
      CHECK_CLOSE(z.real(), expect.real(), 1e-12);
      CHECK_CLOSE(z.imag(), expect.imag(), 1e-12);

      z = z * z;
      double m = std::abs(z);
      if (m > 0.0) z /= m;
      CHECK_CLOSE(std::abs(z), 1.0, 1e-14);
    }
    printf("[Task13] phase-squaring recurrence max abs error = %.3e (tol 1e-12)\n", maxerr);
  }

  // ---- Task 13: accumulate() (dyadic phase-squaring chain) vs
  //      Sum_l eval_level(l,...) (from-scratch phases each level) ----
  // System sized so tree depth L>=2 (in fact L==3 here), so the chain
  // exercises >=2 squaring steps. Fixed batch incl m=0 and m!=0 modes (same
  // pattern as the Task 12 test above).
  {
    RbdmkTree T;
    double box[3] = {12.0, 12.0, 12.0};
    const int n = 2000;
    T.init_topology(box, 4.0, n, 1);
    CHECK_TRUE(T.L >= 2);
    printf("[Task13] tree depth L = %d (n=%d)\n", T.L, n);

    // Deterministic low-discrepancy (Weyl-sequence) positions in [0,box) +
    // alternating-sign charges of varying magnitude.
    std::vector<double> x(3 * n), q(n);
    for (int j = 0; j < n; ++j) {
      double fx = std::fmod(j * 0.414213562373095, 1.0);
      double fy = std::fmod(j * 0.732050807568877, 1.0);
      double fz = std::fmod(j * 0.236067977499790, 1.0);
      x[3 * j + 0] = box[0] * fx;
      x[3 * j + 1] = box[1] * fy;
      x[3 * j + 2] = box[2] * fz;
      q[j] = ((j % 2 == 0) ? 1.0 : -1.0) * (0.2 + 0.001 * (double) (j % 13));
    }

    std::vector<Image> I_E;
    T.build_images(x.data(), n, I_E);
    CHECK_TRUE(!I_E.empty());

    // Fixed batch: a multinomial sample + explicit m=0 + two nonzero half()
    // modes, so both the self-pair (factor=1) and paired (factor=2) branches
    // are exercised (same construction as the Task 12 test above).
    std::vector<NearMode> batch;
    N.sample(9, 90210ULL, batch);
    const NearMode* zero_mode = nullptr;
    for (const auto& nm : half)
      if (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0) { zero_mode = &nm; break; }
    CHECK_TRUE(zero_mode != nullptr);
    batch.push_back(*zero_mode);
    int nonzero_added = 0;
    for (const auto& nm : half) {
      if (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0) continue;
      batch.push_back(nm);
      if (++nonzero_added >= 2) break;
    }
    CHECK_TRUE((int) batch.size() >= 3);

    // (a) accumulate(): the phase-squaring chain.
    std::vector<double> pot_chain(n, 0.0), force_chain(3 * n, 0.0);
    N.accumulate(T, I_E, x.data(), n, q.data(), batch, pot_chain.data(), force_chain.data());

    // (b) Sum_l eval_level(l,...): from-scratch phases every level.
    std::vector<double> pot_sum(n, 0.0), force_sum(3 * n, 0.0);
    for (int l = 0; l < T.L; ++l)
      N.eval_level(l, T, I_E, x.data(), q.data(), n, batch, pot_sum.data(), force_sum.data());

    // accumulate() is the PRODUCTION path and runs its phases/box coefficients in
    // FP32 (single precision is sufficient for this estimator -- see the note in
    // rbdmk_near.cpp); eval_level() is the FP64 oracle. So this check no longer
    // measures an implementation difference at FP64 roundoff -- it QUANTIFIES the
    // FP32 penalty. Observed max|d| ~6e-7 on values of order 1, i.e. ~5e-7
    // relative == float32 epsilon, as designed. Tolerance 1e-5 keeps ~20x margin
    // while still catching a real algorithmic bug (which gives O(0.1-1) errors).
    const double tol32 = 1e-5;
    double max_pot_err = 0.0, max_force_err = 0.0;
    for (int i = 0; i < n; ++i) {
      max_pot_err = std::max(max_pot_err, std::fabs(pot_chain[i] - pot_sum[i]));
      CHECK_CLOSE(pot_chain[i], pot_sum[i], tol32);
    }
    for (int i = 0; i < 3 * n; ++i) {
      max_force_err = std::max(max_force_err, std::fabs(force_chain[i] - force_sum[i]));
      CHECK_CLOSE(force_chain[i], force_sum[i], tol32);
    }
    printf("[Task13] accumulate(FP32) vs Sum_l eval_level(FP64): max|dpot|=%.3e "
           "max|dforce|=%.3e (tol %.0e = FP32 penalty, not a bug)\n",
           max_pot_err, max_force_err, tol32);
  }

  // ---- Task 14 Step 1: near-field fixed-batch FD force sign check ----------
  // Mirrors Task 10 Step 1 (far field), but for the near field's phase-
  // squaring chain accumulate(). For ONE fixed batch (same seed/modes at
  // every evaluation below), U(config) = 1/2 * sum_i q_i * Phihat^D_i
  // (potential only, from accumulate()) is an exact analytic function of the
  // config, so a central finite difference at fixed batch must reproduce
  // accumulate()'s force to O(delta^2).
  //
  // CRITICAL: perturbing atom i's position can move it relative to the
  // tree's box grid (box_index bins by floor((y+rc)/h(l))) or relative to the
  // periodic image-halo threshold (build_images' E-domain test), both of
  // which are DISCONTINUOUS in x_i -- a real, expected DMK property when a
  // particle crosses a box/halo boundary (see Task 18 concern in the report).
  // We therefore (a) rebuild I_E via build_images() at every perturbed config
  // (same as the real kspace compute() would), and (b) choose all atom
  // coordinates with a safe margin (>=0.15, vs delta=1e-5) from every
  // relevant discontinuity: box-grid boundaries at multiples of h(l) for
  // l=0..T.L-1 (multiples of 1.0 here, the finest tested level, which also
  // covers the coarser multiples of 2.0/4.0), AND the image-halo thresholds
  // at x=rc=4.0 and x=box-rc=8.0 on every axis (box=12, rc=4). None of the
  // chosen coordinates below is within 0.15 of {0,1,2,...,12} mod 1.0, nor of
  // {4.0, 8.0} on any axis -- so no boundary is crossed by the +-delta probe.
  {
    RbdmkTree T;
    double box[3] = {12.0, 12.0, 12.0};
    // Force tree depth L>=2 via a topology-only npart/n_per_leaf hint --
    // init_topology's npart/n_per_leaf only feed the depth heuristic (see
    // rbdmk_tree.h), decoupled from the actual n atoms placed below.
    T.init_topology(box, 4.0, 2000, 1);
    CHECK_TRUE(T.L >= 2);
    printf("[Task14] FD test tree depth L = %d\n", T.L);

    const int n = 8;
    double x0[3 * n] = {
        1.23, 5.67, 9.81,
        7.34, 1.58, 3.46,
        4.72, 9.29, 6.15,
        10.61, 3.83, 7.37,
        2.44, 6.19, 0.66,
        8.55, 0.77, 4.28,
        5.83, 10.42, 2.59,
        3.16, 7.71, 11.34,
    };
    double q[n] = {1.0, -1.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75};    // neutral

    std::vector<NearMode> fixed_batch;
    N.sample(48, 777ULL, fixed_batch);
    CHECK_TRUE(!fixed_batch.empty());

    auto U_of = [&](const double* xx) -> double {
      std::vector<Image> I_E_p;
      T.build_images(xx, n, I_E_p);
      std::vector<double> pot(n, 0.0), force_unused(3 * n, 0.0);
      // FP64 oracle path (sum over eval_level), NOT the FP32 production
      // accumulate(): this test validates the GRADIENT IDENTITY F = -grad U,
      // which is a property of the algorithm, not of the arithmetic precision.
      // With an FP32 potential the central-difference floor is ~eps_U/delta ~
      // 5e-7/1e-5 = 5e-2, which would swamp the check; the FP32 path's own
      // deviation is bounded separately by the chain-vs-oracle test above.
      for (int l = 0; l < T.L; ++l)
        N.eval_level(l, T, I_E_p, xx, q, n, fixed_batch, pot.data(), force_unused.data());
      double u = 0.0;
      for (int i = 0; i < n; ++i) u += q[i] * pot[i];
      return 0.5 * u;
    };

    std::vector<Image> I_E0;
    T.build_images(x0, n, I_E0);
    std::vector<double> pot0(n, 0.0), force0(3 * n, 0.0);
    for (int l = 0; l < T.L; ++l)
      N.eval_level(l, T, I_E0, x0, q, n, fixed_batch, pot0.data(), force0.data());

    const double delta = 1e-5;
    double fd_max_abs_err = 0.0;
    for (int i = 0; i < n; ++i) {
      for (int a = 0; a < 3; ++a) {
        double xp[3 * n], xm[3 * n];
        std::copy(x0, x0 + 3 * n, xp);
        std::copy(x0, x0 + 3 * n, xm);
        xp[3 * i + a] += delta;
        xm[3 * i + a] -= delta;
        double Up = U_of(xp);
        double Um = U_of(xm);
        double Ffd = -(Up - Um) / (2.0 * delta);
        double Fana = force0[3 * i + a];
        double tol = 1e-4 * (1.0 + std::fabs(Fana));
        CHECK_CLOSE(Fana, Ffd, tol);
        fd_max_abs_err = std::max(fd_max_abs_err, std::fabs(Fana - Ffd));
      }
    }
    printf("[Task14] near FD force check (FP64 oracle path): max|Fana-Ffd|=%.3g over %d (atom,axis) pairs\n",
           fd_max_abs_err, 3 * n);
  }

  // ---- Task 14 Step 2/3 shared setup: fixed config + tree (L>=2) ----------
  RbdmkTree T14;
  double box14[3] = {12.0, 12.0, 12.0};
  T14.init_topology(box14, 4.0, 2000, 1);
  CHECK_TRUE(T14.L >= 2);
  const int n14 = 6;
  double x14[3 * n14] = {
      2.0, 2.0, 2.0,
      6.0, 6.0, 6.0,
      10.0, 10.0, 10.0,
      2.0, 6.0, 10.0,
      9.5, 1.0, 5.5,
      0.5, 0.5, 0.5,
  };
  double q14[n14] = {1.0, -0.5, 0.3, -0.2, 0.4, -1.0};    // neutral
  std::vector<Image> I_E14;
  T14.build_images(x14, n14, I_E14);
  CHECK_TRUE(!I_E14.empty());

  // ---- Task 14 Step 2: statistical mean / unbiasedness of accumulate() ----
  // Fix the config above. Draw many INDEPENDENT batches (p=8) with the REAL
  // importance sampler and average the resulting Phihat^D_i over batches.
  // Reference: the DETERMINISTIC full near sum Sum_l Sum_{m in M_D} F^D_{l,i}(m)
  // -- reproduced via accumulate() with batch = N.half() (the full half-set,
  // used exactly once each) and pi_pair OVERRIDDEN to uniform 1/|half| (with
  // p==|half|), so accumulate's (1/p)*pairFactor/pi_pair reweight collapses
  // to exactly pairFactor (2 for m!=0, 1 for m==0) -- i.e. the plain
  // deterministic sum over the full symmetric mode set via 2*Re (same trick
  // as Task 10/Task 9's far-field exact-sum reference, and consistent with
  // build_full()'s validated D_0 reconstruction in Test 3 above).
  {
    std::vector<NearMode> exact_batch = N.half();
    CHECK_TRUE(!exact_batch.empty());
    double uniform_pi = 1.0 / (double) exact_batch.size();
    for (auto& nm : exact_batch) nm.pi_pair = uniform_pi;
    double ref_pot[n14] = {0.0};
    double dummy_force[3 * n14] = {0.0};
    N.accumulate(T14, I_E14, x14, n14, q14, exact_batch, ref_pot, dummy_force);

    // Two checkpoints (1e3, 1e4) suffice to demonstrate ~1/sqrt(nb) shrinkage
    // without the 1e5 tier (near-field accumulate() is costlier per call than
    // the far-field analog -- unordered_map box binning per level -- so we
    // keep total batches to 1e4 to hold runtime to a few seconds).
    const int p = 8;
    const uint64_t base_seed = 0xD00D1234ULL;
    const int checkpoints[2] = {1000, 10000};
    const int nb_max = checkpoints[1];

    double mean[n14] = {0.0};
    double M2[n14] = {0.0};
    double snap_mean[2][n14];
    double snap_std[2][n14];
    int cp = 0;

    for (int b = 0; b < nb_max; ++b) {
      std::vector<NearMode> batch;
      N.sample(p, base_seed + (uint64_t) b, batch);
      double pot[n14] = {0.0};
      double force_unused[3 * n14] = {0.0};
      N.accumulate(T14, I_E14, x14, n14, q14, batch, pot, force_unused);

      int cnt = b + 1;
      for (int i = 0; i < n14; ++i) {
        double d1 = pot[i] - mean[i];
        mean[i] += d1 / (double) cnt;
        double d2 = pot[i] - mean[i];
        M2[i] += d1 * d2;
      }

      if (cp < 2 && cnt == checkpoints[cp]) {
        for (int i = 0; i < n14; ++i) {
          snap_mean[cp][i] = mean[i];
          snap_std[cp][i] = std::sqrt(M2[i] / (double) (cnt - 1));
        }
        ++cp;
      }
    }
    CHECK_TRUE(cp == 2);

    for (int c = 0; c < 2; ++c) {
      double nb = (double) checkpoints[c];
      for (int i = 0; i < n14; ++i) {
        double tol = 4.0 * snap_std[c][i] / std::sqrt(nb);
        CHECK_CLOSE(snap_mean[c][i], ref_pot[i], tol);
      }
    }

    double err[2];
    for (int c = 0; c < 2; ++c) {
      double ss = 0.0;
      for (int i = 0; i < n14; ++i) {
        double d = snap_mean[c][i] - ref_pot[i];
        ss += d * d;
      }
      err[c] = std::sqrt(ss / (double) n14);
    }
    printf("[Task14] statistical mean: RMS err(nb=1e3)=%.3g  err(nb=1e4)=%.3g\n", err[0], err[1]);
    CHECK_TRUE(err[1] < err[0]);
    CHECK_TRUE(err[1] < 0.6 * err[0]);
  }

  // ---- Task 14 Step 3: variance / cross-level covariance probe ------------
  // Informational + loose check. For the SAME fixed config/tree, draw nb3
  // independent batches (p3 modes each) and evaluate eval_level(l,...) for
  // EVERY level l=0..T14.L-1 on the SAME batch per draw (mirroring how
  // accumulate() reuses one batch across all levels via phase squaring).
  // From the resulting per-level sample series for one target atom, form the
  // empirical per-level variances sigma_l^2 and cross-level covariances C_lr,
  // and the empirical total variance Var(Sum_l pot_l). Print sigma_l/C_lr
  // (informational -- this is the quantity of interest per the paper's
  // near-field variance decomposition). Assert only the variance-of-sum
  // identity Var(total) ~= Sum_l sigma_l^2 + 2*Sum_{l<r} C_lr to ~10%
  // (bilinearity of covariance makes this exact in the population; the
  // tolerance absorbs finite-nb sampling noise in the covariance estimates).
  {
    const int L = T14.L;
    const int i0 = 0;

    // Informational: single-batch variance of the TOTAL potential vs p.
    {
      const int nb_p = 1000;
      const uint64_t seed_p = 0xABCD9999ULL;
      int ps[4] = {4, 8, 16, 32};
      printf("[Task14] single-batch Var(Phihat^D_%d) vs p (informational):\n", i0);
      for (int pk = 0; pk < 4; ++pk) {
        int pp = ps[pk];
        double mean_p = 0.0, M2_p = 0.0;
        for (int b = 0; b < nb_p; ++b) {
          std::vector<NearMode> batch;
          N.sample(pp, seed_p + (uint64_t) (1000003 * pk + b), batch);
          double pot[n14] = {0.0};
          double force_unused[3 * n14] = {0.0};
          N.accumulate(T14, I_E14, x14, n14, q14, batch, pot, force_unused);
          int cnt = b + 1;
          double d1 = pot[i0] - mean_p;
          mean_p += d1 / (double) cnt;
          double d2 = pot[i0] - mean_p;
          M2_p += d1 * d2;
        }
        double var_p = M2_p / (double) (nb_p - 1);
        printf("  p=%3d  mean=%.5g  var=%.5g  std=%.5g\n", pp, mean_p, var_p, std::sqrt(var_p));
      }
    }

    // Per-level covariance matrix (p3 fixed, larger nb3 for the assert).
    const int p3 = 8;
    const int nb3 = 5000;
    const uint64_t base_seed3 = 0xC0FFEE1234ULL;

    std::vector<std::vector<double>> samples(L, std::vector<double>(nb3, 0.0));
    std::vector<double> total_samples(nb3, 0.0);

    for (int b = 0; b < nb3; ++b) {
      std::vector<NearMode> batch;
      N.sample(p3, base_seed3 + (uint64_t) b, batch);
      double tot = 0.0;
      for (int l = 0; l < L; ++l) {
        double pot[n14] = {0.0};
        double force_unused[3 * n14] = {0.0};
        N.eval_level(l, T14, I_E14, x14, q14, n14, batch, pot, force_unused);
        samples[l][b] = pot[i0];
        tot += pot[i0];
      }
      total_samples[b] = tot;
    }

    std::vector<double> mean_l(L, 0.0);
    for (int l = 0; l < L; ++l) {
      double s = 0.0;
      for (double v : samples[l]) s += v;
      mean_l[l] = s / (double) nb3;
    }
    std::vector<std::vector<double>> C(L, std::vector<double>(L, 0.0));
    for (int l = 0; l < L; ++l)
      for (int r = 0; r < L; ++r) {
        double s = 0.0;
        for (int b = 0; b < nb3; ++b) s += (samples[l][b] - mean_l[l]) * (samples[r][b] - mean_l[r]);
        C[l][r] = s / (double) (nb3 - 1);
      }

    double sum_decomp = 0.0;
    for (int l = 0; l < L; ++l) sum_decomp += C[l][l];
    for (int l = 0; l < L; ++l)
      for (int r = l + 1; r < L; ++r) sum_decomp += 2.0 * C[l][r];

    double mean_tot = 0.0;
    for (double v : total_samples) mean_tot += v;
    mean_tot /= (double) nb3;
    double var_tot = 0.0;
    for (double v : total_samples) var_tot += (v - mean_tot) * (v - mean_tot);
    var_tot /= (double) (nb3 - 1);

    printf("[Task14] per-level sigma_l (atom %d, p=%d, nb=%d):\n", i0, p3, nb3);
    for (int l = 0; l < L; ++l) printf("  sigma_%d = %.5g\n", l, std::sqrt(C[l][l]));
    printf("[Task14] cross-level covariance matrix C_lr:\n");
    for (int l = 0; l < L; ++l) {
      printf("  ");
      for (int r = 0; r < L; ++r) printf("% .5g ", C[l][r]);
      printf("\n");
    }
    double rel = std::fabs(var_tot - sum_decomp) / std::max(1e-12, std::fabs(var_tot));
    printf("[Task14] Var(total)=%.6g   Sum sigma^2 + 2*Sum_{l<r} C_lr = %.6g   rel diff = %.3g\n",
           var_tot, sum_decomp, rel);
    CHECK_TRUE(rel < 0.10);
  }

  REPORT();
}
