#include "rbdmk_pair_simd.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using namespace LAMMPS_NS;

// Independent scalar pair oracle, including masks/special factors, plus an
// analytic energy-gradient check.  This does not need a LAMMPS instance.
static double polynomial(const double *c, int n, double x)
{
  const double x2 = x * x;
  const int ke = (n - 1) & ~1;
  double e = c[ke];
  for (int k = ke - 2; k >= 0; k -= 2) e = e * x2 + c[k];
  if (n == 1) return e;
  const int ko = (n - 2) | 1;
  double o = c[ko];
  for (int k = ko - 2; k >= 1; k -= 2) o = o * x2 + c[k];
  return e + x * o;
}

static void scalar(const RbdmkPairInput8 &in, int count, double cut, double qq,
                   const double *fc, int nf, const double *ec, int ne,
                   bool energy, RbdmkPairOutput8 &out)
{
  out = RbdmkPairOutput8{};
  const double inv_cut = 1.0 / cut;
  for (int k = 0; k < count; ++k) {
    const double rsq = in.dx[k] * in.dx[k] + in.dy[k] * in.dy[k] + in.dz[k] * in.dz[k];
    if (!(rsq < in.cutsq[k])) continue;
    out.active |= 1u << k;
    const double r2inv = 1.0 / rsq;
    double forcecoul = 0.0, ecoul = 0.0, forcelj = 0.0, evdwl = 0.0;
    if (rsq < cut * cut) {
      out.coul_active |= 1u << k;
      const double r = std::sqrt(rsq);
      const double x = 2.0 * r * inv_cut - 1.0;
      const double prefactor = qq * in.qj[k] / r;
      forcecoul = prefactor * polynomial(fc, nf, x);
      if (in.special_coul[k] < 1.0) forcecoul -= (1.0 - in.special_coul[k]) * prefactor;
      if (energy) {
        ecoul = prefactor * polynomial(ec, ne, x);
        if (in.special_coul[k] < 1.0) ecoul -= (1.0 - in.special_coul[k]) * prefactor;
      }
    }
    if (rsq < in.cut_ljsq[k]) {
      const double r6inv = r2inv * r2inv * r2inv;
      forcelj = r6inv * (in.lj1[k] * r6inv - in.lj2[k]) * in.special_lj[k];
      if (energy)
        evdwl = (r6inv * (in.lj3[k] * r6inv - in.lj4[k]) - in.offset[k]) *
            in.special_lj[k];
    }
    out.fpair[k] = (forcecoul + forcelj) * r2inv;
    if (energy) {
      out.forcecoul[k] = forcecoul;
      out.ecoul[k] = ecoul;
      out.evdwl[k] = evdwl;
    }
  }
}

static double max_scaled_error = 0.0;
static int failures = 0;
static void check_close(double actual, double expected, const char *what, double tol = 5e-13)
{
  const double err = std::fabs(actual - expected) / std::max(1.0, std::fabs(expected));
  max_scaled_error = std::max(max_scaled_error, err);
  if (!std::isfinite(actual) || err > tol) {
    if (failures < 8)
      std::fprintf(stderr, "%s: %.17g versus %.17g (error %.3g)\n", what, actual, expected, err);
    ++failures;
  }
}

#ifdef RBDMK_PAIR_HAVE_AVX512
template <bool ENERGY>
static void run_case(const RbdmkPairInput8 &input, int count, double cut, double qq,
                     const double *fc, int nf, const double *ec, int ne)
{
  RbdmkPairOutput8 actual{}, expected{};
  rbdmk_pair_compute8<ENERGY>(input, count, cut * cut, 1.0 / cut, qq, fc, nf, ec, ne, actual);
  scalar(input, count, cut, qq, fc, nf, ec, ne, ENERGY, expected);
  if (actual.active != expected.active || actual.coul_active != expected.coul_active) ++failures;
  for (int k = 0; k < 8; ++k) {
    check_close(actual.fpair[k], expected.fpair[k], "fpair");
    check_close(actual.forcecoul[k], expected.forcecoul[k], "forcecoul");
    check_close(actual.ecoul[k], expected.ecoul[k], "ecoul");
    check_close(actual.evdwl[k], expected.evdwl[k], "evdwl");
  }
  if (nf == 9 && ne == 10) {
    RbdmkPairOutput8 specialized{};
    rbdmk_pair_compute8<ENERGY, 9, 10>(input, count, cut * cut, 1.0 / cut,
                                     qq, fc, nf, ec, ne, specialized);
    for (int k = 0; k < 8; ++k) {
      check_close(specialized.fpair[k], expected.fpair[k], "specialized fpair");
      check_close(specialized.ecoul[k], expected.ecoul[k], "specialized ecoul");
    }
  }

  // Repeated j values and local/ghost ownership: use the same ordered writes
  // as the Pair caller, and verify Newton on/off force sums and scatter.
  const int jindex[8] = {1, 2, 1, 3, 2, 1, 4, 2};
  for (int newton = 0; newton <= 1; ++newton) {
    double got[5][3]{}, want[5][3]{};
    for (int k = 0; k < count; ++k) {
      if (!(expected.active & (1u << k))) continue;
      const double delta[3] = {input.dx[k], input.dy[k], input.dz[k]};
      for (int d = 0; d < 3; ++d) {
        const double fa = delta[d] * actual.fpair[k];
        const double fe = delta[d] * expected.fpair[k];
        got[0][d] += fa;
        want[0][d] += fe;
        if (newton || jindex[k] < 3) {
          got[jindex[k]][d] -= fa;
          want[jindex[k]][d] -= fe;
        }
      }
    }
    for (int a = 0; a < 5; ++a)
      for (int d = 0; d < 3; ++d) check_close(got[a][d], want[a][d], "ordered scatter");
    if (newton)
      for (int d = 0; d < 3; ++d) {
        double sum = 0.0;
        for (int a = 0; a < 5; ++a) sum += got[a][d];
        check_close(sum, 0.0, "Newton momentum", 1e-11);
      }
  }
}

static void gradient_check()
{
  RbdmkPairInput8 in{};
  double fc[9]{}, ec[10]{};
  fc[0] = 1.0;
  // E(r) = qq * (1/r - 1/cut), whose force polynomial is one.
  ec[0] = 0.5;
  ec[1] = -0.5;
  const double cut = 10.0, qq = -7.0;
  for (int k = 0; k < 8; ++k) {
    const double sigma = 1.0 + 0.05 * k, eps = 0.1 + 0.02 * k;
    const double sigma6 = std::pow(sigma, 6);
    in.dx[k] = 2.0 + 0.7 * k;
    in.cutsq[k] = in.cut_ljsq[k] = cut * cut;
    in.qj[k] = 0.2 * (k + 1);
    in.special_coul[k] = (k % 4) / 3.0;
    in.special_lj[k] = (k % 3) / 2.0;
    in.lj1[k] = 48.0 * eps * sigma6 * sigma6;
    in.lj2[k] = 24.0 * eps * sigma6;
    in.lj3[k] = 4.0 * eps * sigma6 * sigma6;
    in.lj4[k] = 4.0 * eps * sigma6;
    in.offset[k] = 0.001 * k;
  }
  RbdmkPairOutput8 center{}, plus{}, minus{};
  rbdmk_pair_compute8<true, 9, 10>(in, 8, cut * cut, 1.0 / cut, qq, fc, 9, ec, 10, center);
  const double step = 1e-5;
  RbdmkPairInput8 positive = in, negative = in;
  for (int k = 0; k < 8; ++k) {
    positive.dx[k] += step;
    negative.dx[k] -= step;
  }
  rbdmk_pair_compute8<true, 9, 10>(positive, 8, cut * cut, 1.0 / cut, qq, fc, 9, ec, 10, plus);
  rbdmk_pair_compute8<true, 9, 10>(negative, 8, cut * cut, 1.0 / cut, qq, fc, 9, ec, 10, minus);
  for (int k = 0; k < 8; ++k) {
    const double gradient_force = -(plus.ecoul[k] + plus.evdwl[k] - minus.ecoul[k] - minus.evdwl[k]) /
        (2.0 * step);
    check_close(center.fpair[k] * in.dx[k], gradient_force, "energy gradient", 2e-9);
  }
}
#endif

int main()
{
  if (!rbdmk_pair_avx512_supported()) {
    std::puts("SKIP: AVX-512 unavailable");
    return 77;
  }
#ifdef RBDMK_PAIR_HAVE_AVX512
  RbdmkPairInput8 input{};
  double fc[16], ec[16];
  for (int k = 0; k < 16; ++k) {
    fc[k] = (k & 1 ? -1.0 : 1.0) / (k + 1.0);
    ec[k] = (k & 1 ? 1.0 : -1.0) / (k + 2.0);
  }
  for (int scenario = 0; scenario < 24; ++scenario) {
    for (int k = 0; k < 8; ++k) {
      const int type = (k + scenario) % 3;
      input.dx[k] = 0.8 + 0.91 * k + 0.37 * scenario;
      input.dy[k] = 0.08 * (k - 3);
      input.dz[k] = -0.06 * (k + 1);
      input.cut_ljsq[k] = (type == 0 ? 25.0 : type == 1 ? 100.0 : 169.0);
      input.cutsq[k] = std::max(100.0, input.cut_ljsq[k]);
      input.qj[k] = type == 2 ? 0.0 : (k & 1 ? -0.8476 : 0.4238);
      input.special_coul[k] = (k % 4) * 0.5;    // includes >1, matching scalar convention
      input.special_lj[k] = (k % 4) / 3.0;
      input.lj1[k] = type == 0 ? 120.0 : 0.0;
      input.lj2[k] = type == 0 ? 30.0 : 0.0;
      input.lj3[k] = input.lj1[k] / 12.0;
      input.lj4[k] = input.lj2[k] / 6.0;
      input.offset[k] = 0.007 * type;
    }
    if (scenario == 0) {
      // Strict cutoff, both adjacent representable distances, and zeroed
      // inactive lanes; these also exercise the all-masked count=0 case.
      input.dx[0] = 10.0;
      input.dx[1] = std::nextafter(10.0, 0.0);
      input.dx[2] = std::nextafter(10.0, 20.0);
      for (int k = 0; k < 3; ++k) input.dy[k] = input.dz[k] = 0.0;
      input.dx[7] = input.dy[7] = input.dz[7] = 0.0;
      input.cutsq[7] = input.cut_ljsq[7] = 0.0;
    }
    for (int count = 0; count <= 8; ++count)
      for (int nf = 1; nf <= 14; ++nf) {
        const int ne = nf + 1;
        run_case<false>(input, count, 10.0, 332.06371 * -0.8476, fc, nf, ec, ne);
        run_case<true>(input, count, 10.0, 332.06371 * -0.8476, fc, nf, ec, ne);
      }
  }
  gradient_check();
  {
    // Zero scratch in an entirely masked batch must not perform 1/0 or sqrt
    // invalid operations.  This also covers an initially empty tail pack.
    RbdmkPairInput8 empty{};
    RbdmkPairOutput8 result{};
    std::feclearexcept(FE_ALL_EXCEPT);
    rbdmk_pair_compute8<true, 9, 10>(empty, 8, 100.0, 0.1, 1.0,
                                     fc, 9, ec, 10, result);
    if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO) || result.active) ++failures;
    for (int k = 0; k < 8; ++k) check_close(result.fpair[k], 0.0, "fully masked batch");
  }
  std::printf("%s pair SIMD: %d failures, max scaled error %.3g\n",
              failures ? "FAIL" : "PASS", failures, max_scaled_error);
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
#else
  return 77;
#endif
}
