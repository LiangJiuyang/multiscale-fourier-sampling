/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(coul/rbdmk,PairCoulRbdmk);
// clang-format on
#else

#ifndef LMP_PAIR_COUL_RBDMK_H
#define LMP_PAIR_COUL_RBDMK_H

#include "pair.h"
#include "rbdmk_kernels.h"

namespace LAMMPS_NS {

// Evaluate sum_{k=0}^{n-1} c[k]*x^k as two INDEPENDENT Horner chains in x^2:
//     P(x) = E(x^2) + x*O(x^2),  E over even k, O over odd k
//
// The ascending-power form this replaces (rp *= x; acc += c[k]*rp) carries two
// serial FP dependency chains of length n-1. At ~4-cycle latency and n=11 (the
// term count at eps=1e-4) that is a ~40-cycle critical path per neighbour pair,
// and SPC/E water at 1 g/cm^3 has ~10M in-cutoff pairs per step. Profiling put
// 81.4% of all cycles in the fused pair compute at IPC 2.13 with only 0.8%
// cache misses -- latency-bound, not memory-bound. Splitting halves the chain
// depth and lets the two halves issue in parallel.
//
// This reorders the summation, so results differ from the ascending form in the
// last bits (the polynomial itself only approximates the residual to ~eps=1e-4,
// so this is far below the approximation error). Both pair styles call THIS
// function, so coul/rbdmk and lj/cut/coul/rbdmk stay identical to each other.
static inline double rbdmk_poly_eval(const double *c, int n, double x)
{
  const double x2 = x * x;
  const int ke = (n - 1) & ~1;    // highest even index <= n-1
  double e = c[ke];
  for (int k = ke - 2; k >= 0; k -= 2) e = e * x2 + c[k];
  if (n < 2) return e;
  const int ko = (n - 2) | 1;     // highest odd index <= n-1
  double o = c[ko];
  for (int k = ko - 2; k >= 1; k -= 2) o = o * x2 + c[k];
  return e + x * o;
}

// Short-range pair for the rbdmk kspace style: evaluates the deterministic leaf
// residual R_L^L(r) = (1 - phi(r/h_L))/r and its force -R_L^L'(r).
//
//   pair_style coul/rbdmk <cutoff=h_L> [poly|exact]      (default: poly)
//
// "poly" (DEFAULT, production): evaluates the ESP short-range monomial
//   polynomials built by RBDMK::build_poly_tables() (the same kernel object --
//   see test/rbdmk/test_residual_equiv.cpp). One ascending-power Horner-free
//   loop per neighbor instead of a full prolate evaluation; this is the only
//   affordable option at large h_leaf, where the exact path dominates run time.
// "exact" (opt-in oracle): evaluates RbdmkKernels::RL / -dRL directly (machine
//   precision). Kept for tests, tight-eps work, and as the reference that
//   defines what the polynomial approximates.
//
// The two paths are identical apart from how the two scalars
//   force_kernel = -R_L'(r)*r^2   and   energy_kernel = R_L(r)*r
// are obtained; prefactor, special_coul handling and cut_coul wiring are shared.
class PairCoulRbdmk : public Pair {
 public:
  PairCoulRbdmk(class LAMMPS *);
  ~PairCoulRbdmk() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  void write_restart(FILE *) override;
  void read_restart(FILE *) override;
  void write_restart_settings(FILE *) override;
  void read_restart_settings(FILE *) override;
  double single(int, int, int, int, double, double, double, double &) override;
  void *extract(const char *, int &) override;

 protected:
  double cut_coul, cut_coulsq, qdist;

  // NPT (kspace_style rbdmk with a box-size fix). kspace rbdmk rescales cut_coul = h_leaf
  // with the box every step (through extract("cut_coul")) and sets cut_coul_margin so the
  // list cutoff init_one() returns covers the growth. refresh_cut() re-derives what
  // depends on cut_coul at the top of each compute().
  double cut_coul_margin;
  void refresh_cut();

  // SCALED-SPLIT VIRIAL. kspace rbdmk ties the split (h_leaf) to the box, so the pressure
  // is -dU/dV with h_leaf ~ V^(1/3): for the Coulomb residual that is its energy, not
  // sum r.F. The difference, per pair e_coul - r.F_coul = -h dE/dh, is tallied into the
  // diagonal of the virial. Without it the h-dependence cancels between pair and kspace in
  // the energy but NOT in the virial. On only when the kspace style is rbdmk.
  int scaled_virial;
  double vcorr;    // this call's global correction, sum of (e_coul - r.F_coul)
  void tally_scaled_virial(int i, int j, int nlocal, int newton_pair, double ecoul,
                           double rdotf)
  {
    const double c = ecoul - rdotf;
    if (vflag_global || vflag_fdotr) {    // fdotr mode clears vflag_global (Pair::ev_setup)
      if (newton_pair) vcorr += c;
      else {
        if (i < nlocal) vcorr += 0.5 * c;
        if (j < nlocal) vcorr += 0.5 * c;
      }
    }
    if (vflag_atom) {
      const double v = c / 6.0;
      if (newton_pair || i < nlocal) for (int k = 0; k < 3; ++k) vatom[i][k] += v;
      if (newton_pair || j < nlocal) for (int k = 0; k < 3; ++k) vatom[j][k] += v;
    }
  }
  // As a HYBRID SUBSTYLE the correction would be lost: PairHybrid strips VIRIAL_FDOTR from
  // the substyle's vflag and computes one F.r virial itself, so the substyle sees neither
  // vflag_global nor vflag_fdotr. A substyle therefore sets no_virial_fdotr_compute, which
  // PairHybrid::flags() propagates, forcing per-pair tallies (and vflag_global) there.
  // Standalone, F.r stays: it is cheaper, and the correction rides on vflag_fdotr.
  // Called from settings()/read_restart_settings(), which hybrid runs BEFORE flags(),
  // while force->pair is already the hybrid object.
  void mark_if_hybrid_substyle();

  // Call BEFORE virial_fdotr_compute(): it clears vflag_fdotr on exit (pair.cpp).
  void finish_scaled_virial()
  {
    if ((vflag_global || vflag_fdotr) && scaled_virial)
      for (int k = 0; k < 3; ++k) virial[k] += vcorr / 3.0;
  }
  double *cut_respa;
  double g_ewald;
  double **scale;
  RbdmkKernels kern;    // configured in init_style from the kspace c and cut_coul=h_L

  // evaluation mode: 1 = ESP polynomial (default), 0 = exact prolate kernel
  int poly_flag;

  // ESP short-range polynomial tables, borrowed (NOT owned) from force->kspace
  // in init_style; RBDMK owns/frees them. Only used when poly_flag != 0.
  double *force_poly_coeff, *energy_poly_coeff;
  int num_of_force_poly, num_of_energy_poly;

  virtual void allocate();
};

}    // namespace LAMMPS_NS

#endif
#endif
