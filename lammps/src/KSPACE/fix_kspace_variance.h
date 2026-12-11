/* -*- c++ -*- ----------------------------------------------------------
   In-run stochastic k-space force-variance diagnostic.  See the .cpp for
   what it measures and why it is a fix rather than a compute.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(kspace/variance,FixKspaceVariance);
// clang-format on
#else

#ifndef LMP_FIX_KSPACE_VARIANCE_H
#define LMP_FIX_KSPACE_VARIANCE_H

#include "fix.h"

namespace LAMMPS_NS {

class FixKspaceVariance : public Fix {
 public:
  FixKspaceVariance(class LAMMPS *, int, char **);
  ~FixKspaceVariance() override;
  int setmask() override;
  void init() override;
  void post_force(int) override;
  double compute_scalar() override;
  double compute_vector(int) override;

 private:
  int nreal;              // stochastic realizations per snapshot
  double sigma2_last;     // most recent snapshot
  double sigma2_sum;      // running mean over snapshots
  bigint nsnap;

  int nmax;               // allocated per-atom capacity
  double *mean, *m2;      // Welford accumulators, 3*nlocal
  double **fsave;         // saved atom->f

  void grow(int);
};

}    // namespace LAMMPS_NS
#endif
#endif
