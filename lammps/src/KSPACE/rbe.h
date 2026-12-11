/* RBE requires the Intel compiler: it uses the AVX-512 SVML intrinsic
   _mm512_sincos_ps, which GCC does not provide. Guarding the whole style keeps
   gcc builds of this tree compiling (they simply have no `rbe` kspace style);
   build with icpx to get it. The standalone variance tool
   test/rbdmk/bench/force_variance.cpp has a portable scalar RBE port and is
   unaffected. */
#if defined(__INTEL_LLVM_COMPILER)
#ifdef KSPACE_CLASS

KSpaceStyle(rbe,Rbe)

#else

#ifndef LMP_RBE_H
#define LMP_RBE_H

#include "kspace.h"
#include<iostream>
#include <fstream>
#include <sstream>

namespace LAMMPS_NS {
	
class Rbe : public KSpace {
public:
  Rbe(class LAMMPS *);
  virtual ~Rbe();
  void settings(int, char**) override;
  void init() override;
  void setup() override;
  void compute(int, int) override;
  double memory_usage() override;
  void slabcorr();

protected:
  double alpha, alpha_sqrt; //
  int P;                    //
  double S;
  double pi,pi_sqrt;
  double volume;
  std::streamoff pointer; 
  std::ifstream infile;
  int lx,ly,lz;
  int Step;
  int me;
  int (*K_All)[3];
  float *Time;
  int RankID; //
  double S1_X, S1_Y, S1_Z;
  float** K_Sample;
};
}
#endif
#endif


#endif  /* __INTEL_LLVM_COMPILER */
