#include "rbdmk_kernels.h"
#include "math_pswf.h"
#include <cmath>
using namespace LAMMPS_NS::MathPSWF;
namespace LAMMPS_NS {
void RbdmkKernels::init(double eps,double rc,int depth){ prolc180(eps,c); c0=prolate0_int_eval(c,1.0); h0=rc; L=depth; }
double RbdmkKernels::h(int l) const { return h0*std::ldexp(1.0,-l); }
double RbdmkKernels::phi(double t) const { return prolate0_int_eval(c,t)/c0; } // phi(t>=1)=1
double RbdmkKernels::W0(double r) const { return phi(r/h0)/r; }
double RbdmkKernels::Dl(int l,double r) const { return (phi(r/h(l+1))-phi(r/h(l)))/r; }
double RbdmkKernels::RL(double r) const { double t=r/h(L); return t>=1.0?0.0:(1.0-phi(t))/r; }
double RbdmkKernels::W0_self() const { return prolate0_eval(c,0.0)/(c0*h0); }
double RbdmkKernels::full(double r) const { double s=W0(r)+RL(r); for(int l=0;l<L;++l) s+=Dl(l,r); return s; }

// Radial derivatives d/dr, using d/dr phi(r/h) = psi_0^c(r/h)/(c0*h).
double RbdmkKernels::dW0(double r) const {
  double hh=h0;
  return prolate0_eval(c,r/hh)/(c0*hh*r) - phi(r/hh)/(r*r);
}
double RbdmkKernels::dDl(int l,double r) const {
  double ha=h(l+1), hb=h(l);
  return (prolate0_eval(c,r/ha)/(c0*ha) - prolate0_eval(c,r/hb)/(c0*hb))/r
       - (phi(r/ha)-phi(r/hb))/(r*r);
}
double RbdmkKernels::dRL(double r) const {
  double hl=h(L); double t=r/hl;
  if(t>=1.0) return 0.0;
  return -prolate0_eval(c,t)/(c0*hl*r) - (1.0-phi(t))/(r*r);
}
double RbdmkKernels::dfull(double r) const { double s=dW0(r)+dRL(r); for(int l=0;l<L;++l) s+=dDl(l,r); return s; }
}
