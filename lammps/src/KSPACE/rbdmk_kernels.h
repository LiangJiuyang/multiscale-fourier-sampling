#ifndef LMP_RBDMK_KERNELS_H
#define LMP_RBDMK_KERNELS_H

#include <initializer_list>    // pulled in for translation units that range-for over brace-lists

namespace LAMMPS_NS {

// LAMMPS-normalized PSWF real-space kernels for the rbdmk kspace style.
// Base kernel is bare Coulomb 1/r (LAMMPS normalization = paper kernels * 4*pi).
struct RbdmkKernels {
  double c, c0, h0;
  int L;

  void init(double eps, double rc, int depth);    // sets c via prolc180, c0, h0=rc, L=depth
  double h(int l) const;                          // 2^{-l} * h0
  double phi(double t) const;                      // prolate0_int_eval(c,t)/c0
  double W0(double r) const;                       // LAMMPS-normalized: phi(r/h0)/r
  double Dl(int l, double r) const;                // (phi(r/h(l+1))-phi(r/h(l)))/r
  double RL(double r) const;                       // (1-phi(r/h(L)))/r ; 0 for r>=h(L)
  double W0_self() const;                          // prolate0_eval(c,0)/(c0*h0)
  double full(double r) const;                     // W0 + sum Dl + RL  (should equal 1/r)

  // Radial derivatives d/dr of the above (force kernels).
  double dW0(double r) const;                      // d/dr W0(r)
  double dDl(int l, double r) const;                // d/dr Dl(l,r)
  double dRL(double r) const;                       // d/dr RL(r) ; 0 for r>=h(L)
  double dfull(double r) const;                     // dW0 + sum dDl + dRL  (should equal -1/r^2)
};

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_KERNELS_H
