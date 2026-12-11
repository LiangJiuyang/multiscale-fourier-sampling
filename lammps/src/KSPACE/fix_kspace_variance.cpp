/* ----------------------------------------------------------------------
   fix kspace/variance -- in-run stochastic k-space force-error estimator.

   Usage:  fix ID group kspace/variance Nevery Nreal

   WHAT IT MEASURES, and in whose convention.  Every Nevery steps it re-evaluates
   the k-space solver Nreal times on the CURRENT configuration and reports

       sigma^2 = (1/(3N)) * sum_{i,a} Var_r( F^kspace_{i,a} )

   i.e. the sample variance across realizations, per Cartesian component, averaged
   over all 3N components.  That is exactly the convention of the offline tool
   test/rbdmk/bench/force_variance.cpp (its Welford::mean_variance), and it is
   preserved rather than reinvented because every archived c = sigma^2 * p in this
   project is quoted in it.  Forces arrive already carrying qqrd2e/dielectric, so no
   rescaling is applied here.

   Note this is a variance across realizations, NOT a difference from a deterministic
   reference.  For an unbiased estimator the two coincide, and the offline tool uses
   the reference only for a separate bias check.

   WHY A FIX AND NOT A COMPUTE.  The re-evaluation is collective (the solvers do
   Allreduce internally, and RBDMK asserts that all ranks drew the same batch), so it
   must run on every rank unconditionally and in lockstep.  A compute is evaluated
   lazily and only when something references it, which is the wrong lifecycle for a
   collective side-effecting call.  post_force also sees exactly the configuration the
   production k-space call saw.

   WHY IT WORKS FOR TWO SOLVERS WITH NO CHANGE TO EITHER:
     - rbdmk draws its batch from a pure function of (update->ntimestep, a hardcoded
       salt), and holds NO RNG state.  Re-calling compute() at one timestep therefore
       returns the IDENTICAL batch.  Independent realizations are obtained by varying
       update->ntimestep, which this fix saves and restores.
     - rbe ignores update->ntimestep entirely and advances its own internal counter on
       every compute() call, so its realizations are independent for free.  Its libc
       rand() state is NOT restorable, so an instrumented rbe run is not bit-identical
       to an uninstrumented one -- statistically equivalent, but say so in any report.
------------------------------------------------------------------------- */

#include "fix_kspace_variance.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "kspace.h"
#include "memory.h"
#include "update.h"

#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixKspaceVariance::FixKspaceVariance(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), nreal(0), sigma2_last(0.0), sigma2_sum(0.0), nsnap(0), nmax(0),
    mean(nullptr), m2(nullptr), fsave(nullptr)
{
  if (narg != 5) error->all(FLERR, "Illegal fix kspace/variance command");

  nevery = utils::inumeric(FLERR, arg[3], false, lmp);
  nreal = utils::inumeric(FLERR, arg[4], false, lmp);

  if (nevery <= 0) error->all(FLERR, "fix kspace/variance: Nevery must be > 0");
  // Two realizations is the minimum from which a variance can be formed at all; the
  // estimator's own relative standard error is sqrt(2/(Nreal-1)), so small Nreal is
  // legal but imprecise, and that is the caller's business to know.
  if (nreal < 2) error->all(FLERR, "fix kspace/variance: Nreal must be >= 2");

  scalar_flag = 1;
  vector_flag = 1;
  size_vector = 2;
  global_freq = nevery;
  extscalar = 0;
  extvector = 0;
}

/* ---------------------------------------------------------------------- */

FixKspaceVariance::~FixKspaceVariance()
{
  memory->destroy(mean);
  memory->destroy(m2);
  memory->destroy(fsave);
}

/* ---------------------------------------------------------------------- */

int FixKspaceVariance::setmask()
{
  return POST_FORCE;
}

/* ---------------------------------------------------------------------- */

void FixKspaceVariance::init()
{
  if (force->kspace == nullptr)
    error->all(FLERR, "fix kspace/variance requires a kspace_style");
}

/* ---------------------------------------------------------------------- */

void FixKspaceVariance::grow(int n)
{
  if (n <= nmax) return;
  nmax = n;
  memory->destroy(mean);
  memory->destroy(m2);
  memory->destroy(fsave);
  memory->create(mean, 3 * nmax, "kspace/variance:mean");
  memory->create(m2, 3 * nmax, "kspace/variance:m2");
  memory->create(fsave, nmax, 3, "kspace/variance:fsave");
}

/* ---------------------------------------------------------------------- */

void FixKspaceVariance::post_force(int /*vflag*/)
{
  if (update->ntimestep % nevery) return;

  const int nlocal = atom->nlocal;
  double **f = atom->f;
  grow(nlocal > 0 ? nlocal : 1);

  // --- save everything the re-evaluation will clobber -------------------------
  // atom->f for OWNED atoms only: both solvers write owned atoms and neither needs a
  // reverse communication for the k-space force.
  for (int i = 0; i < nlocal; i++) {
    fsave[i][0] = f[i][0];
    fsave[i][1] = f[i][1];
    fsave[i][2] = f[i][2];
  }
  const bigint step_save = update->ntimestep;
  KSpace *ks = force->kspace;
  const double energy_save = ks->energy;
  double virial_save[6];
  for (int k = 0; k < 6; k++) virial_save[k] = ks->virial[k];

  for (int k = 0; k < 3 * nlocal; k++) mean[k] = m2[k] = 0.0;

  // --- Nreal independent realizations ----------------------------------------
  for (int r = 0; r < nreal; r++) {
    // The salt.  rbdmk's batch is a pure function of the timestep, so without this
    // every realization would be bit-identical and the variance identically zero.
    // The offset is the same on every rank, so rbdmk's cross-rank batch-identity
    // assertion still holds.  rbe ignores ntimestep and is unaffected.
    //
    // KVAR_RED_NO_SALT is a RED CONTROL, not a feature.  Built with it, this line
    // vanishes and sigma^2 for rbdmk MUST collapse to exactly zero.  If it does not,
    // the fix is measuring something other than the batch randomness -- and the 1/P
    // test could then be passing for the wrong reason.  run_kvar.sh T4 requires it.
#ifndef KVAR_RED_NO_SALT
    update->ntimestep = step_save + (bigint) (r + 1) * (bigint) 1099511627776;    // 2^40
#endif

    for (int i = 0; i < nlocal; i++) f[i][0] = f[i][1] = f[i][2] = 0.0;

    // (0,0): no energy, no virial.  rbdmk hard-errors on any virial request.
    ks->compute(0, 0);

    // Welford, per component
    const double cnt = r + 1;
    for (int i = 0; i < nlocal; i++) {
      for (int a = 0; a < 3; a++) {
        const int k = 3 * i + a;
        const double d = f[i][a] - mean[k];
        mean[k] += d / cnt;
        m2[k] += d * (f[i][a] - mean[k]);
      }
    }
  }

  // --- restore ----------------------------------------------------------------
  update->ntimestep = step_save;
  for (int i = 0; i < nlocal; i++) {
    f[i][0] = fsave[i][0];
    f[i][1] = fsave[i][1];
    f[i][2] = fsave[i][2];
  }
  ks->energy = energy_save;
  for (int k = 0; k < 6; k++) ks->virial[k] = virial_save[k];

  // --- reduce ------------------------------------------------------------------
  double local_m2 = 0.0;
  for (int k = 0; k < 3 * nlocal; k++) local_m2 += m2[k];
  double global_m2 = 0.0;
  MPI_Allreduce(&local_m2, &global_m2, 1, MPI_DOUBLE, MPI_SUM, world);

  const double ncomp = 3.0 * (double) atom->natoms;
  sigma2_last = global_m2 / (double) (nreal - 1) / ncomp;
  sigma2_sum += sigma2_last;
  nsnap++;
}

/* ---------------------------------------------------------------------- */

double FixKspaceVariance::compute_scalar()
{
  return sigma2_last;
}

/* ----------------------------------------------------------------------
   [0] running mean of sigma^2 over snapshots -- the quantity to quote, since a
       single snapshot carries a relative standard error of sqrt(2/(Nreal-1))
   [1] number of snapshots contributing to it
------------------------------------------------------------------------- */

double FixKspaceVariance::compute_vector(int n)
{
  if (n == 0) return nsnap ? sigma2_sum / (double) nsnap : 0.0;
  return (double) nsnap;
}
