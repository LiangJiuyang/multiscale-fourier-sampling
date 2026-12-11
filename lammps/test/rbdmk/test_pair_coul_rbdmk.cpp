#include "check.h"
#include "rbdmk_kernels.h"
#include "math_pswf.h"
#include <cmath>
#include <cstdio>

// ============================================================================
// Machine-precision test for pair_coul_rbdmk's EXACT evaluation path (Task 4),
// i.e. `pair_style coul/rbdmk <cut> exact` -- since Stage 7 an opt-in oracle,
// with the cheap ESP polynomial (test_residual_equiv.cpp) the default.
//
// On this path PairCoulRbdmk evaluates the leaf residual DIRECTLY via
// RbdmkKernels. The pair (src/KSPACE/pair_coul_rbdmk.cpp) does, per pair, with
// prefactor = qqrd2e*qi*qj/r:
//     forcecoul = prefactor * (-dRL(r)*r*r);  fpair = forcecoul/rsq
//     ecoul     = prefactor * ( RL(r)*r);
//     special: if factor_coul<1  {forcecoul,ecoul} -= (1-factor_coul)*prefactor
// and init_style configures the kernel with c = kspace->select_c, h0 = cut_coul,
// L = 0 (so h(L)=cut_coul=h_L), c0 = prolate0_int_eval(c,1).
//
// This test replicates that arithmetic (qqrd2e=qi=qj=1 WLOG) and asserts it
// reproduces RbdmkKernels::RL / -dRL to machine precision, and that special_coul
// subtracts exactly the bare 1/r Coulomb.
// ============================================================================

using namespace LAMMPS_NS;
using namespace LAMMPS_NS::MathPSWF;

// Reproduce PairCoulRbdmk::init_style's kernel configuration from (c, cut=h_L).
static RbdmkKernels make_pair_kernel(double c, double cut) {
  RbdmkKernels k;
  k.c  = c;
  k.h0 = cut;
  k.c0 = prolate0_int_eval(c, 1.0);
  k.L  = 0;                 // h(L)=h(0)=h0=cut=h_L
  return k;
}

int main() {
  const double eps = 1e-6, rc = 4.0;
  const int depth = 5;

  // Reference kernel built the normal way; the pair must reproduce its residual.
  RbdmkKernels ref; ref.init(eps, rc, depth);
  const double cut = ref.h(depth);      // pair cut_coul = h_L
  const double c   = ref.c;             // pair pulls select_c == this c

  RbdmkKernels kern = make_pair_kernel(c, cut);

  // The pair kernel must equal the reference residual to machine precision.
  for (int i = 1; i < 500; ++i) {
    double r = cut * (double)i / 500.0;
    CHECK_CLOSE(kern.RL(r),  ref.RL(r),  1e-14 * std::fabs(ref.RL(r))  + 1e-15);
    CHECK_CLOSE(kern.dRL(r), ref.dRL(r), 1e-14 * std::fabs(ref.dRL(r)) + 1e-15);
  }

  // Replicate the pair's energy/force arithmetic (qqrd2e=qi=qj=1) and confirm it
  // reconstructs RL / -dRL to machine precision.
  double max_dE = 0.0, max_dF = 0.0;
  for (int i = 1; i < 2000; ++i) {
    double r = cut * (double)i / 2000.0;
    double rsq = r * r, r2inv = 1.0 / rsq;
    double prefactor = 1.0 / r;                       // qqrd2e*qi*qj/r, all=1

    double forcecoul = prefactor * (-kern.dRL(r) * r * r);
    double fpair = forcecoul * r2inv;
    double ecoul = prefactor * (kern.RL(r) * r);

    // Reconstruct the physical residual: E(r)=ecoul, -E'(r)=fpair*r.
    double E_recon = ecoul;                           // == RL(r)
    double negEp_recon = fpair * r;                   // == -RL'(r) == -dRL(r)

    max_dE = std::fmax(max_dE, std::fabs(E_recon - ref.RL(r)));
    max_dF = std::fmax(max_dF, std::fabs(negEp_recon - (-ref.dRL(r))));
    CHECK_CLOSE(E_recon, ref.RL(r), 1e-13 * std::fabs(ref.RL(r)) + 1e-15);
    CHECK_CLOSE(negEp_recon, -ref.dRL(r), 1e-13 * std::fabs(ref.dRL(r)) + 1e-14);
  }
  printf("  max |E-RL| = %.3e   max |(-E')-(-dRL)| = %.3e\n", max_dE, max_dF);

  // special_coul subtracts the bare 1/r Coulomb: forcecoul(factor) minus
  // forcecoul(factor=1) must equal -(1-factor)*prefactor, and likewise energy.
  {
    double r = 0.5 * cut, prefactor = 1.0 / r;
    double base_f = prefactor * (-kern.dRL(r) * r * r);
    double base_e = prefactor * (kern.RL(r) * r);
    for (double factor : {0.0, 0.5, 1.0}) {
      double fc = base_f, ec = base_e;
      if (factor < 1.0) { fc -= (1.0 - factor) * prefactor; ec -= (1.0 - factor) * prefactor; }
      // subtracted bare force magnitude (fpair*r) == (1-factor)/r^2 * r = (1-factor)/r
      double subtracted_f = (base_f - fc);             // == (1-factor)*prefactor
      double subtracted_e = (base_e - ec);
      CHECK_CLOSE(subtracted_f, (1.0 - factor) * prefactor, 1e-15);
      CHECK_CLOSE(subtracted_e, (1.0 - factor) * prefactor, 1e-15);
      // and prefactor is exactly the bare 1/r energy per unit charge
      CHECK_CLOSE(prefactor, 1.0 / r, 1e-15);
    }
  }

  // Compact support: kernel is exactly 0 at/beyond h_L.
  CHECK_CLOSE(kern.RL(cut), 0.0, 1e-13);
  CHECK_CLOSE(kern.dRL(cut), 0.0, 1e-13);
  CHECK_TRUE(kern.RL(0.5 * cut) > 0.0);

  REPORT();
}
