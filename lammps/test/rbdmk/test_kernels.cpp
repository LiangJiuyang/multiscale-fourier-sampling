#include "check.h"
#include "rbdmk_kernels.h"
using namespace LAMMPS_NS;
int main(){
  RbdmkKernels K; K.init(1e-8, 4.0, 5);            // eps, rc, L
  // Telescoping identity W0+sum(Dl)+RL == 1/r. In exact arithmetic this is
  // exact; numerically it holds only to the deterministic split tolerance eps:
  // RL's compact-support branch (t>=1 -> 0) assumes phi(r/h_L)=1 exactly, but
  // W0+sum(Dl) evaluates to phi(r/h_L)=1+delta where delta is math_pswf's
  // prolate-integral truncation error (~eps past t=1). So the floor is ~eps,
  // not machine precision. Observed worst ~3e-10 at eps=1e-8; 1e-7 keeps ample
  // discriminating power (a real sign/scale bug gives O(0.1-1) errors).
  for(double r : {0.05,0.3,0.9,1.7,3.1}) CHECK_CLOSE(K.full(r), 1.0/r, 1e-7);
  // Residual compact support: RL(r)=0 for r>=h_L
  CHECK_CLOSE(K.RL(1.001*K.h(5)), 0.0, 1e-13);
  CHECK_TRUE(K.RL(0.5*K.h(5)) > 0.0);
  // Self value = limit of W0(r) as r->0
  CHECK_CLOSE(K.W0(1e-6), K.W0_self(), 1e-3);

  // Force kernel telescoping: d/dr full == d/dr (1/r) == -1/r^2. Same
  // deterministic split floor as full()==1/r above (see comment there): where
  // r/h_L>=1, dRL's compact-support branch assumes phi(r/h_L)=1 exactly while
  // dW0+sum(dDl) carries math_pswf's ~eps truncation error, and differentiation
  // amplifies it a bit further. Observed worst ~1.3e-8 at eps=1e-8 (r=0.3, the
  // point closest to h_L=0.125 among r/h_L>=1 samples); r=0.05 (inside compact
  // support, r/h_L<1) is exact to 0. 1e-6 keeps ample margin above the floor
  // while still catching a real sign/scale bug (O(0.1-1) errors).
  for(double r : {0.05,0.3,0.9,1.7,3.1}) CHECK_CLOSE(K.dfull(r), -1.0/(r*r), 1e-6);
  // dRL via finite difference
  { double r=0.4*K.h(5),e=1e-6; CHECK_CLOSE(K.dRL(r), (K.RL(r+e)-K.RL(r-e))/(2*e), 1e-4); }

  REPORT();
}
