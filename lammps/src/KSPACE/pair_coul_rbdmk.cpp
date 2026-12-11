/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   rbdmk short-range residual pair. Derived from pair_coul_esp.

   The residual is the SAME functional object ESP's short-range pair evaluates,
   so by default ("poly", see settings()) this style uses ESP's cheap monomial
   polynomial -- built by RBDMK::build_poly_tables() into the KSpace base-class
   force_poly_coeff/energy_poly_coeff arrays -- exactly as pair_coul_esp does.
   The optional "exact" keyword selects DIRECT evaluation of the rbdmk leaf
   residual kernel RbdmkKernels::RL / -dRL (exact prolate evaluation), retained
   as a machine-precision oracle for tests and tight-eps work.

   Kernel/force/energy mapping (per pair, factoring out qqrd2e*qi*qj):
     energy  E(r)      = RL(r) = (1 - phi(r/h_L))/r        [phi = prolate0 int]
     fpair             = -RL'(r)/r,  so forcecoul = fpair*rsq = -RL'(r)*r
                       = (-dRL(r))*r
   Implemented with the ESP structure: prefactor = qqrd2e*qi*qj/r (the bare
   1/r), forcecoul = prefactor * force_kernel with force_kernel = -dRL(r)*r*r,
   ecoul = prefactor * energy_kernel with energy_kernel = RL(r)*r. The ESP
   polynomials satisfy (proven analytically, measured in
   test/rbdmk/test_residual_equiv.cpp):
     force_poly_appx(r_scal) == -dRL(r)*r*r ,  energy_poly_appx(r_scal) == RL(r)*r
   with r_scal = 2*r/cut_coul - 1, so the poly and exact paths differ only in how
   those two scalars are obtained. special_coul
   subtracts the bare 1/r Coulomb via (1-factor_coul)*prefactor exactly as the
   kspace solver double-counts the full 1/r for excluded/scaled pairs.

   cut_coul is set to h_L (the leaf halfwidth) and c to the kspace splitting c,
   so the residual has compact support [0, h_L] and matches the k-space side.
------------------------------------------------------------------------- */

#include "pair_coul_rbdmk.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "kspace.h"
#include "math_pswf.h"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

PairCoulRbdmk::PairCoulRbdmk(LAMMPS *lmp) : Pair(lmp), cut_respa(nullptr), scale(nullptr)
{
  ewaldflag = pppmflag = 1;
  espflag = 1;
  ftable = nullptr;
  qdist = 0.0;
  cut_coul_margin = 0.0;
  scaled_virial = 0;
  vcorr = 0.0;

  poly_flag = 1;    // default: ESP polynomial (cheap); "exact" opts out
  force_poly_coeff = energy_poly_coeff = nullptr;
  num_of_force_poly = num_of_energy_poly = 0;
}

/* ---------------------------------------------------------------------- */

PairCoulRbdmk::~PairCoulRbdmk()
{
  if (copymode) return;

  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
    memory->destroy(scale);
  }
  if (ftable) free_tables();
}

/* ---------------------------------------------------------------------- */

void PairCoulRbdmk::compute(int eflag, int vflag)
{
  int i, j, ii, jj, inum, jnum, itype, jtype;
  double qtmp, xtmp, ytmp, ztmp, delx, dely, delz, ecoul, fpair;
  double prefactor;
  double r, r2inv, forcecoul, factor_coul;
  int *ilist, *jlist, *numneigh, **firstneigh;
  double rsq;

  ecoul = 0.0;
  ev_init(eflag, vflag);
  refresh_cut();
  vcorr = 0.0;
  const int vcorr_flag = scaled_virial && (vflag_global || vflag_fdotr || vflag_atom);

  double **x = atom->x;
  double **f = atom->f;
  double *q = atom->q;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  double *special_coul = force->special_coul;
  int newton_pair = force->newton_pair;
  double qqrd2e = force->qqrd2e;

  inum = list->inum;
  ilist = list->ilist;
  numneigh = list->numneigh;
  firstneigh = list->firstneigh;

  // loop over neighbors of my atoms

  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    qtmp = q[i];
    xtmp = x[i][0];
    ytmp = x[i][1];
    ztmp = x[i][2];
    itype = type[i];
    jlist = firstneigh[i];
    jnum = numneigh[i];

    for (jj = 0; jj < jnum; jj++) {
      j = jlist[jj];
      factor_coul = special_coul[sbmask(j)];
      j &= NEIGHMASK;

      delx = xtmp - x[j][0];
      dely = ytmp - x[j][1];
      delz = ztmp - x[j][2];
      rsq = delx * delx + dely * dely + delz * delz;
      jtype = type[j];

      if (rsq < cut_coulsq) {
        r2inv = 1.0 / rsq;
        r = sqrt(rsq);

        // force_kernel = -RL'(r)*r^2, via the ESP polynomial (default) or the
        // exact prolate kernel. r_scal maps r in [0,h_L] onto [-1,1]; the poly
        // is stored in ASCENDING powers of r_scal (pair_coul_esp.cpp:118-127).
        double force_kernel;
        if (poly_flag) {
          force_kernel =
              rbdmk_poly_eval(force_poly_coeff, num_of_force_poly, 2.0 * r / cut_coul - 1.0);
        } else {
          force_kernel = -kern.dRL(r) * r * r;
        }

        prefactor = qqrd2e * qtmp * q[j] / r;         // bare 1/r prefactor
        forcecoul = prefactor * force_kernel;             // = qq/r * (-RL'(r)*r^2)
        if (factor_coul < 1.0) forcecoul -= (1.0 - factor_coul) * prefactor;

        fpair = forcecoul * r2inv;

        f[i][0] += delx * fpair;
        f[i][1] += dely * fpair;
        f[i][2] += delz * fpair;
        if (newton_pair || j < nlocal) {
          f[j][0] -= delx * fpair;
          f[j][1] -= dely * fpair;
          f[j][2] -= delz * fpair;
        }

        if (eflag || vcorr_flag) {
          // energy_kernel = RL(r)*r, same two paths as above
          double energy_kernel;
          if (poly_flag) {
            energy_kernel =
                rbdmk_poly_eval(energy_poly_coeff, num_of_energy_poly, 2.0 * r / cut_coul - 1.0);
          } else {
            energy_kernel = kern.RL(r) * r;
          }
          ecoul = prefactor * energy_kernel;          // = qq/r * (RL(r)*r) = qq*RL(r)
          if (factor_coul < 1.0) ecoul -= (1.0 - factor_coul) * prefactor;
        }

        if (evflag) ev_tally(i, j, nlocal, newton_pair, 0.0, ecoul, fpair, delx, dely, delz);
        if (vcorr_flag) tally_scaled_virial(i, j, nlocal, newton_pair, ecoul, forcecoul);
      }
    }
  }

  finish_scaled_virial();
  if (vflag_fdotr) virial_fdotr_compute();
}

/* ----------------------------------------------------------------------
   allocate all arrays
------------------------------------------------------------------------- */

void PairCoulRbdmk::allocate()
{
  allocated = 1;
  int n = atom->ntypes;

  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  for (int i = 1; i <= n; i++)
    for (int j = i; j <= n; j++) setflag[i][j] = 0;

  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");

  memory->create(scale, n + 1, n + 1, "pair:scale");
}

/* ----------------------------------------------------------------------
   global settings
------------------------------------------------------------------------- */

void PairCoulRbdmk::settings(int narg, char **arg)
{
  mark_if_hybrid_substyle();
  // pair_style coul/rbdmk <cutoff> [poly|exact]     (default: poly)
  if (narg < 1 || narg > 2)
    error->all(FLERR, "Illegal pair_style coul/rbdmk command: expected "
                      "<cutoff> [poly|exact]");

  cut_coul = utils::numeric(FLERR, arg[0], false, lmp);

  poly_flag = 1;
  if (narg == 2) {
    if (strcmp(arg[1], "poly") == 0)
      poly_flag = 1;
    else if (strcmp(arg[1], "exact") == 0)
      poly_flag = 0;
    else
      error->all(FLERR, "Illegal pair_style coul/rbdmk keyword '{}': expected 'poly' or 'exact'",
                 arg[1]);
  }
}

/* ----------------------------------------------------------------------
   set coeffs for one or more type pairs
------------------------------------------------------------------------- */

void PairCoulRbdmk::coeff(int narg, char **arg)
{
  if (narg != 2) error->all(FLERR, "Incorrect args for pair coefficients" + utils::errorurl(21));
  if (!allocated) allocate();

  int ilo, ihi, jlo, jhi;
  utils::bounds(FLERR, arg[0], 1, atom->ntypes, ilo, ihi, error);
  utils::bounds(FLERR, arg[1], 1, atom->ntypes, jlo, jhi, error);

  int count = 0;
  for (int i = ilo; i <= ihi; i++) {
    for (int j = MAX(jlo, i); j <= jhi; j++) {
      scale[i][j] = 1.0;
      setflag[i][j] = 1;
      count++;
    }
  }

  if (count == 0) error->all(FLERR, "Incorrect args for pair coefficients" + utils::errorurl(21));
}

/* ----------------------------------------------------------------------
   init specific to this pair style
------------------------------------------------------------------------- */

void PairCoulRbdmk::init_style()
{
  if (!atom->q_flag) error->all(FLERR, "Pair style coul/rbdmk requires atom attribute q");

  neighbor->add_request(this);

  cut_coulsq = cut_coul * cut_coul;
  scaled_virial = (force->kspace_style && utils::strmatch(force->kspace_style, "^rbdmk")) ? 1 : 0;

  // ensure use of KSpace long-range solver

  if (force->kspace == nullptr) error->all(FLERR, "Pair style requires a KSpace style");

  // Configure the residual kernel directly from the kspace splitting c and
  // cut_coul = h_L. Set L=0 with h0=cut_coul so h(L)=cut_coul=h_L; c0 is the
  // prolate integral normalization. (No polynomial coeffs are pulled from the
  // kspace style -- see the reuse-vs-dedicated decision in the class comment.)
  kern.c = force->kspace->select_c;
  kern.h0 = cut_coul;
  kern.c0 = MathPSWF::prolate0_int_eval(kern.c, 1.0);
  kern.L = 0;

  // Borrow the ESP short-range polynomial tables from the kspace style (the
  // kspace style owns/frees them). KSpace::init() runs before Pair::init_style()
  // (Force::init, src/force.cpp), so they are already built here.
  if (poly_flag) {
    force_poly_coeff = force->kspace->force_poly_coeff;
    energy_poly_coeff = force->kspace->energy_poly_coeff;
    num_of_force_poly = force->kspace->num_of_force_poly;
    num_of_energy_poly = force->kspace->num_of_energy_poly;

    if (force_poly_coeff == nullptr || energy_poly_coeff == nullptr ||
        num_of_force_poly <= 0 || num_of_energy_poly <= 0)
      error->all(FLERR,
                 "Pair style coul/rbdmk 'poly' mode requires a KSpace style that builds the "
                 "short-range residual polynomials (force/energy_poly_coeff); the current "
                 "kspace_style provides none. Use kspace_style rbdmk, or select the "
                 "'exact' keyword: pair_style coul/rbdmk {} exact",
                 cut_coul);
  }

  if (comm->me == 0) {
    if (poly_flag)
      utils::logmesg(lmp, "  coul/rbdmk residual: ESP polynomial (cut_coul={:.8g}, nF={}, nE={})\n",
                     cut_coul, num_of_force_poly, num_of_energy_poly);
    else
      utils::logmesg(lmp, "  coul/rbdmk residual: exact prolate kernel (cut_coul={:.8g})\n",
                     cut_coul);
  }
}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

double PairCoulRbdmk::init_one(int i, int j)
{
  scale[j][i] = scale[i][j];
  return cut_coul * (1.0 + cut_coul_margin) + 2.0 * qdist;
}

/* ----------------------------------------------------------------------
   re-derive what depends on cut_coul (kspace rbdmk rescales it under NPT)
------------------------------------------------------------------------- */

void PairCoulRbdmk::mark_if_hybrid_substyle()
{
  no_virial_fdotr_compute = (force->pair != this) ? 1 : 0;
}

/* ---------------------------------------------------------------------- */

void PairCoulRbdmk::refresh_cut()
{
  cut_coulsq = cut_coul * cut_coul;
  kern.h0 = cut_coul;
}

/* ----------------------------------------------------------------------
  proc 0 writes to restart file
------------------------------------------------------------------------- */

void PairCoulRbdmk::write_restart(FILE *fp)
{
  write_restart_settings(fp);

  for (int i = 1; i <= atom->ntypes; i++)
    for (int j = i; j <= atom->ntypes; j++) {
      fwrite(&setflag[i][j], sizeof(int), 1, fp);
      if (setflag[i][j]) fwrite(&scale[i][j], sizeof(double), 1, fp);
    }
}

/* ----------------------------------------------------------------------
  proc 0 reads from restart file, bcasts
------------------------------------------------------------------------- */

void PairCoulRbdmk::read_restart(FILE *fp)
{
  read_restart_settings(fp);

  allocate();

  int i, j;
  int me = comm->me;
  for (i = 1; i <= atom->ntypes; i++)
    for (j = i; j <= atom->ntypes; j++) {
      if (me == 0) utils::sfread(FLERR, &setflag[i][j], sizeof(int), 1, fp, nullptr, error);
      MPI_Bcast(&setflag[i][j], 1, MPI_INT, 0, world);
      if (setflag[i][j]) {
        if (me == 0) utils::sfread(FLERR, &scale[i][j], sizeof(double), 1, fp, nullptr, error);
        MPI_Bcast(&scale[i][j], 1, MPI_DOUBLE, 0, world);
      }
    }
}

/* ----------------------------------------------------------------------
  proc 0 writes to restart file
------------------------------------------------------------------------- */

void PairCoulRbdmk::write_restart_settings(FILE *fp)
{
  fwrite(&cut_coul, sizeof(double), 1, fp);
  fwrite(&poly_flag, sizeof(int), 1, fp);
  fwrite(&offset_flag, sizeof(int), 1, fp);
  fwrite(&mix_flag, sizeof(int), 1, fp);
  fwrite(&ncoultablebits, sizeof(int), 1, fp);
  fwrite(&tabinner, sizeof(double), 1, fp);
}

/* ----------------------------------------------------------------------
  proc 0 reads from restart file, bcasts
------------------------------------------------------------------------- */

void PairCoulRbdmk::read_restart_settings(FILE *fp)
{
  mark_if_hybrid_substyle();
  if (comm->me == 0) {
    utils::sfread(FLERR, &cut_coul, sizeof(double), 1, fp, nullptr, error);
    utils::sfread(FLERR, &poly_flag, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &offset_flag, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &mix_flag, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &ncoultablebits, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &tabinner, sizeof(double), 1, fp, nullptr, error);
  }
  MPI_Bcast(&cut_coul, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(&poly_flag, 1, MPI_INT, 0, world);
  MPI_Bcast(&offset_flag, 1, MPI_INT, 0, world);
  MPI_Bcast(&mix_flag, 1, MPI_INT, 0, world);
  MPI_Bcast(&ncoultablebits, 1, MPI_INT, 0, world);
  MPI_Bcast(&tabinner, 1, MPI_DOUBLE, 0, world);
}

/* ---------------------------------------------------------------------- */

double PairCoulRbdmk::single(int i, int j, int /*itype*/, int /*jtype*/, double rsq,
                             double factor_coul, double /*factor_lj*/, double &fforce)
{
  double r2inv, r, prefactor;
  double forcecoul, phicoul;

  // cutsq may carry the NPT list headroom (init_one), so callers of single() can hand in
  // pairs beyond the residual cutoff; the residual is zero there, as in compute().
  refresh_cut();
  if (rsq >= cut_coulsq) {
    fforce = 0.0;
    return 0.0;
  }

  r2inv = 1.0 / rsq;
  r = sqrt(rsq);

  double force_kernel, energy_kernel;
  if (poly_flag) {
    double r_scal = 2.0 * r / cut_coul - 1.0;

    force_kernel = rbdmk_poly_eval(force_poly_coeff, num_of_force_poly, r_scal);
    energy_kernel = rbdmk_poly_eval(energy_poly_coeff, num_of_energy_poly, r_scal);
  } else {
    force_kernel = -kern.dRL(r) * r * r;
    energy_kernel = kern.RL(r) * r;
  }

  prefactor = force->qqrd2e * atom->q[i] * atom->q[j] / r;
  forcecoul = prefactor * force_kernel;
  if (factor_coul < 1.0) forcecoul -= (1.0 - factor_coul) * prefactor;
  fforce = forcecoul * r2inv;

  phicoul = prefactor * energy_kernel;
  if (factor_coul < 1.0) phicoul -= (1.0 - factor_coul) * prefactor;

  return phicoul;
}

/* ---------------------------------------------------------------------- */

void *PairCoulRbdmk::extract(const char *str, int &dim)
{
  if (strcmp(str, "cut_coul") == 0) {
    dim = 0;
    return (void *) &cut_coul;
  }
  if (strcmp(str, "cut_coul_margin") == 0) {
    dim = 0;
    return (void *) &cut_coul_margin;
  }
  if (strcmp(str, "scale") == 0) {
    dim = 2;
    return (void *) scale;
  }
  return nullptr;
}
