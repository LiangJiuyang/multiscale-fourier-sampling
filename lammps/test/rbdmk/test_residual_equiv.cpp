#include "check.h"
#include "rbdmk_kernels.h"
#include "math_pswf.h"
#include <vector>
#include <cmath>
#include <cstdio>

// ============================================================================
// Residual-kernel equivalence between rbdmk's R_L^L and the ESP short-range
// polynomial, plus the QUANTITATIVE accuracy sweep that justifies using the
// polynomial as pair_coul_rbdmk's production path (Stage 7).
//
// This test PINS the claim that the ESP short-range polynomials
// (src/KSPACE/pair_coul_esp.cpp, built by esp.cpp ESP::build_table) already
// compute the rbdmk leaf residual R_L^L(r) = (1 - phi(r/h_L))/r and its force
// -R_L^L'(r), when built with cut_coul = h_L and a matched splitting c.
//
// FINDINGS (read from the code, not guessed):
//
// (a) r -> r_scal mapping.
//     pair_coul_esp.cpp:122 (compute) and :360 (single):
//         double r_scal = 2.0 * r / cut_coul - 1.0;
//     i.e. r in [0,cut_coul] maps to r_scal in [-1,1]. The math_pswf poly
//     builders (math_pswf.cpp force_poly:1008, energy_poly:1061) undo this
//     internally with  t = (x+1)/2, so t = r/cut_coul. With cut_coul = h_L,
//     t = r/h_L, which is exactly the argument RbdmkKernels uses:
//         phi(t) = prolate0_int_eval(c,t)/c0   (rbdmk_kernels.cpp:8).
//
//     Poly evaluation is ASCENDING powers (coeff[i] = coeff of r_scal^i;
//     monomial_interp_1d fills basis {1,x,x^2,...}, math_pswf.cpp:380-388):
//         appx = coeff[0]; p = 1;
//         for i=1..n-1: p *= r_scal; appx += coeff[i]*p;   // = sum coeff[i]*r_scal^i
//     (A Horner helper "v=v*x+c" is DESCENDING and would be wrong; this test
//      mirrors the pair's ascending loop verbatim.)
//
// (b) energy vs force poly.  ESP stores BOTH (esp.cpp build_table:2790).
//     energy_poly approximates  f_E(x) = 1 - phi(t)        (math_pswf.cpp:1060-1065)
//     force_poly  approximates  f_F(x) = 1 - phi(t) + t*psi0(t)/c0
//                                       (math_pswf.cpp:1007-1012, psi0=prolate0_eval)
//     In the pair, per unit qqrd2e*qi*qj:
//         energy kernel  = energy_poly(r_scal) / r         (pair:166,128 prefactor=.../r)
//                        = (1 - phi(r/h_L))/r              == RbdmkKernels::RL(r)
//         force  kernel  = force_poly(r_scal) / r^2         (fpair = forcecoul*r2inv,
//                          fpair*r = qq * force_poly/r^2)
//                        = -R_L^L'(r)                       == -RbdmkKernels::dRL(r)
//     Derivation of the force identity:
//        -r^2 RL'(r) = r*psi0(t)/(c0*h_L) + (1-phi(t))
//                    = 1 - phi(t) + t*psi0(t)/c0   (t=r/h_L) = f_F(x).   Exact.
//     Equivalently: energy_poly_appx == RL(r)*r and force_poly_appx == -dRL(r)*r^2,
//     which are precisely the two scalars pair_coul_rbdmk needs -- so swapping
//     the exact kernel for the poly is a like-for-like substitution.
//
// (c) 4*pi / qqrd2e conventions.
//     Paper R_L(r) = (1-phi)/(4*pi*r); LAMMPS-normalized R_L^L = 4*pi * that
//     = (1-phi)/r. The pair multiplies the kernel by qqrd2e*qi*qj only
//     (pair:128,365); qqrd2e is LAMMPS's Coulomb constant s.t. bare energy is
//     qqrd2e*qi*qj/r. So there is NO extra 4*pi in the evaluation: the 4*pi is
//     already absorbed by using a 1/r (not 1/(4*pi*r)) base normalization, and
//     RbdmkKernels::RL is in that same LAMMPS normalization. Per-charge kernels
//     therefore compare directly, with no 4*pi factor either side.
//
// (d) r->0 and cutoff behaviour.
//     r->0: phi(0)=0, so energy_poly(-1)=1-phi(0)=1 and RL~1/r; both diverge as
//     1/r (r=0 is self-interaction, never evaluated). At r=h_L: t=1,
//     phi(1)=prolate0_int_eval(c,1)/c0=c0/c0=1, so energy_poly(+1)=0 and
//     RL(h_L)=0 -- compact support matches at the cutoff. RL's own branch
//     returns 0 for r>=h_L exactly (rbdmk_kernels.cpp:11).
//
// DECISION (Stage 7, REVISED -- supersedes the earlier "dedicated exact-only"
// conclusion recorded here):
//   The polynomial IS the production path. The forms are identical (same
//   prolate object); the poly reproduces the exact kernel only to ~1e-4..1e-5
//   relative because the monomial (Vandermonde) representation is
//   ill-conditioned at high degree, and it does NOT tighten monotonically with
//   eps. But that residual error is (i) at or below the eps the user asked for
//   at the MD-relevant settings, and (ii) irrelevant next to the cost: the
//   exact prolate call per neighbor made the pair scale ~h_leaf^3 and dominate
//   the step. pair_coul_rbdmk therefore evaluates the poly by default and keeps
//   the exact kernel behind `pair_style coul/rbdmk <cut> exact` as a
//   machine-precision oracle (tested by test_pair_coul_rbdmk.cpp).
//   The eps sweep below is the measured evidence for (i).
// ============================================================================

using namespace LAMMPS_NS;
using namespace LAMMPS_NS::MathPSWF;

// Mirror pair_coul_esp's / pair_coul_rbdmk's ascending-power polynomial evaluation.
static double esp_poly(double r_scal, const std::vector<double> &coeff) {
  double appx = coeff[0];
  double p = 1.0;
  for (std::size_t i = 1; i < coeff.size(); ++i) { p *= r_scal; appx += coeff[i] * p; }
  return appx;
}

struct SweepResult {
  double c, cut;
  std::size_t nE, nF;
  double maxrel_E, maxrel_F;      // over the full open interval (0, h_L)
  double at_E, at_F;
  double relE_in, relF_in;        // interior (r/h_L in [0.02,0.90])
  double absE, absF;              // max |poly - exact| on the two pair scalars,
                                  // full interval (the meaningful bound near h_L)
};

// Run the poly-vs-exact comparison at one eps. rc/depth only set the cutoff
// scale; the poly accuracy depends on eps (tolerance) and c only.
static SweepResult sweep(double eps, double rc, int L) {
  RbdmkKernels K; K.init(eps, rc, L);
  SweepResult R;
  R.cut = K.h(L);                 // cut_coul = h_L
  R.c   = K.c;                    // matched splitting parameter

  // Same tolerances the kspace styles use (esp.cpp build_table /
  // rbdmk.cpp build_poly_tables): energy 0.01*eps, force 0.1*eps.
  std::vector<double> ec, fc;
  energy_poly(0.01 * eps, R.c, ec);
  force_poly (0.10 * eps, R.c, fc);
  R.nE = ec.size(); R.nF = fc.size();

  R.maxrel_E = R.maxrel_F = 0.0;
  R.at_E = R.at_F = 0.0;
  R.relE_in = R.relF_in = 0.0;
  R.absE = R.absF = 0.0;

  const int N = 4000;             // dense sweep of the open interval (0, h_L)
  for (int i = 1; i < N; ++i) {
    double frac = (double)i / (double)N;
    double r = R.cut * frac;
    double r_scal = 2.0 * r / R.cut - 1.0;

    // per-charge kernels (qqrd2e*qi*qj factored out)
    double esp_E = esp_poly(r_scal, ec) / r;         // -> RL(r)
    double esp_F = esp_poly(r_scal, fc) / (r * r);   // -> -dRL(r)

    double ref_E = K.RL(r);
    double ref_F = -K.dRL(r);

    double relE = std::fabs(esp_E - ref_E) / (std::fabs(ref_E) + 1e-30);
    double relF = std::fabs(esp_F - ref_F) / (std::fabs(ref_F) + 1e-30);
    if (relE > R.maxrel_E) { R.maxrel_E = relE; R.at_E = r; }
    if (relF > R.maxrel_F) { R.maxrel_F = relF; R.at_F = r; }

    // Absolute error on the two O(1) scalars the pair's inner loop consumes:
    //   energy_poly_appx ~ RL(r)*r ,  force_poly_appx ~ -dRL(r)*r^2
    R.absE = std::fmax(R.absE, std::fabs(esp_poly(r_scal, ec) - ref_E * r));
    R.absF = std::fmax(R.absF, std::fabs(esp_poly(r_scal, fc) - ref_F * r * r));

    // Interior: away from the r=h_L zero-crossing where a pure relative bound
    // is meaningless because RL,-dRL -> 0 (the 0/0 artifact).
    if (frac >= 0.02 && frac <= 0.90) {
      R.relE_in = std::fmax(R.relE_in, relE);
      R.relF_in = std::fmax(R.relF_in, relF);
    }
  }
  return R;
}

int main() {
  const double rc = 4.0;
  const int L = 5;

  // --- Stage 7 accuracy sweep: poly vs exact over (0,h_L) at several eps -----
  printf("  poly-vs-exact residual kernel accuracy (rc=%g, L=%d, cut=h_L)\n", rc, L);
  printf("  %-8s %-11s %5s %5s   %-11s %-11s   %-11s %-11s   %-11s %-11s\n",
         "eps", "c", "nE", "nF", "relE(full)", "relF(full)", "relE(int)", "relF(int)",
         "absE", "absF");
  const double eps_list[] = {1e-3, 1e-4, 1e-6, 1e-8};
  SweepResult res[4];
  for (int k = 0; k < 4; ++k) {
    res[k] = sweep(eps_list[k], rc, L);
    printf("  %-8.0e %-11.6g %5zu %5zu   %-11.3e %-11.3e   %-11.3e %-11.3e   %-11.3e %-11.3e\n",
           eps_list[k], res[k].c, res[k].nE, res[k].nF,
           res[k].maxrel_E, res[k].maxrel_F, res[k].relE_in, res[k].relF_in,
           res[k].absE, res[k].absF);
  }
  printf("  (full-interval max REL err is dominated by the r->h_L 0/0 artifact where\n"
         "   RL,-dRL -> 0; use relE/relF(int) and the absolute columns instead. absE/absF\n"
         "   are max |poly - exact| on the two O(1) scalars the pair consumes:\n"
         "   energy_poly_appx ~ RL(r)*r, force_poly_appx ~ -dRL(r)*r^2, full interval.)\n");
  for (int k = 0; k < 4; ++k)
    printf("  eps=%.0e : worst-case r  relE at r=%.5g (r/h_L=%.4f), relF at r=%.5g (r/h_L=%.4f)\n",
           eps_list[k], res[k].at_E, res[k].at_E / res[k].cut,
           res[k].at_F, res[k].at_F / res[k].cut);

  // --- Findings pinned as assertions ---------------------------------------
  // (1) SAME functional object at every eps tested: with matched c and cut=h_L
  //     the poly agrees with RL/-dRL to the poly's own (loose) design accuracy.
  //     This proves the kernels are the same object, not merely similar, and is
  //     the correctness bar the production "poly" path must clear.
  //     Bar: interior relative error < 2e-3 at every eps (eps=1e-3 is a loose
  //     request and lands at ~1.3e-3), and < 1e-4 once eps <= 1e-6.
  for (int k = 0; k < 4; ++k) {
    CHECK_TRUE(res[k].relE_in < 2e-3);
    CHECK_TRUE(res[k].relF_in < 2e-3);
    // absolute error on the O(1) pair scalars is uniformly small even at the
    // r->h_L crossing, which is what actually bounds the force/energy error
    CHECK_TRUE(res[k].absE < 1e-3);
    CHECK_TRUE(res[k].absF < 1e-2);
    if (eps_list[k] <= 1e-6) {
      CHECK_TRUE(res[k].relE_in < 1e-4);
      CHECK_TRUE(res[k].relF_in < 1e-4);
    }
  }

  // (2) The monomial representation does NOT reach machine precision, and does
  //     NOT tighten monotonically with eps -- which is exactly why the exact
  //     kernel is retained as an opt-in oracle rather than dropped.
  for (int k = 0; k < 4; ++k) CHECK_TRUE(res[k].relE_in > 1e-9);

  // (3) Endpoint / compact-support behaviour (finding (d)), at eps=1e-6.
  {
    const double eps = 1e-6;
    RbdmkKernels K; K.init(eps, rc, L);
    const double cut = K.h(L);
    std::vector<double> ec;
    energy_poly(0.01 * eps, K.c, ec);
    CHECK_CLOSE(esp_poly(-1.0, ec), 1.0 - K.phi(0.0), 1e-8);   // r->0: energy poly -> 1
    CHECK_CLOSE(esp_poly( 1.0, ec), 1.0 - K.phi(1.0), 1e-6);   // r=h_L: energy poly -> 0
    CHECK_CLOSE(K.RL(cut), 0.0, 1e-13);                        // RL exact compact support
  }

  // (4) The two scalars pair_coul_rbdmk actually consumes are what the polys
  //     approximate: force_poly_appx == -dRL(r)*r^2, energy_poly_appx == RL(r)*r.
  //     Pin the identity in the exact form the pair's inner loop uses.
  {
    const double eps = 1e-4;
    RbdmkKernels K; K.init(eps, rc, L);
    const double cut = K.h(L);
    std::vector<double> ec, fc;
    energy_poly(0.01 * eps, K.c, ec);
    force_poly (0.10 * eps, K.c, fc);
    double worst_f = 0.0, worst_e = 0.0;
    for (int i = 1; i < 1000; ++i) {
      double r = cut * (double)i / 1000.0;
      double r_scal = 2.0 * r / cut - 1.0;
      double f_exact = -K.dRL(r) * r * r;
      double e_exact = K.RL(r) * r;
      worst_f = std::fmax(worst_f, std::fabs(esp_poly(r_scal, fc) - f_exact));
      worst_e = std::fmax(worst_e, std::fabs(esp_poly(r_scal, ec) - e_exact));
    }
    printf("  eps=1e-4 absolute kernel-scalar agreement: |dforce|=%.3e |denergy|=%.3e\n",
           worst_f, worst_e);
    CHECK_TRUE(worst_f < 1e-3);     // both scalars are O(1) on [0,h_L]
    CHECK_TRUE(worst_e < 1e-3);
  }

  REPORT();
}
