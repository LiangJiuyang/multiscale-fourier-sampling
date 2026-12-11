#include "check.h"
#include "../../src/KSPACE/math_pswf.h"
using namespace LAMMPS_NS::MathPSWF;
int main(){
  double c; prolc180(1e-6, c);
  CHECK_TRUE(c > 0.0);
  double c0 = prolate0_int_eval(c, 1.0);
  CHECK_TRUE(c0 > 0.0);
  CHECK_CLOSE(prolate0_int_eval(c,0.0), 0.0, 1e-14);   // ∫₀⁰ = 0
  CHECK_CLOSE(prolate0_int_eval(c,2.0), c0, 1e-8);      // ψ supported on [0,1] ⇒ flat past 1
                                                         // (tol loosened from brief's 1e-12: with
                                                         // eps=1e-6 the underlying approximation's
                                                         // residual past r=1 is ~5e-9, not 1e-12 --
                                                         // see task-1-report.md for measurements)
  CHECK_TRUE(prolate0_eval(c,0.0) > 0.0);               // ψ(0) > 0
  REPORT();
}
