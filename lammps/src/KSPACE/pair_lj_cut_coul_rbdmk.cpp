/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* Fused LJ + rbdmk residual. See pair_lj_cut_coul_rbdmk.h for why this exists
   (the hybrid/overlay double neighbour-list traversal) and for the control
   measurement that attributes the cost. The Coulomb arithmetic is copied
   from PairCoulRbdmk::compute.  The optional SIMD path preserves its
   double-precision formulas and ordered Newton writes. */

#include "pair_lj_cut_coul_rbdmk.h"
#include "rbdmk_pair_simd.h"
#include "rbdmk_pair_tiles.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "kspace.h"
#include "memory.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

PairLJCutCoulRbdmk::PairLJCutCoulRbdmk(LAMMPS *lmp) : PairCoulRbdmk(lmp)
{
  cut_lj = cut_ljsq = nullptr;
  epsilon = sigma = nullptr;
  lj1 = lj2 = lj3 = lj4 = offset = nullptr;
  cut_lj_global = 0.0;
  const char *simd_env = std::getenv("RBDMK_PAIR_SIMD");
  if (simd_env && std::strcmp(simd_env, "0") != 0 && std::strcmp(simd_env, "1") != 0)
    error->one(FLERR, "RBDMK_PAIR_SIMD must be 0 or 1");
  pair_simd_enabled = rbdmk_pair_avx512_supported() &&
      (!simd_env || std::strcmp(simd_env, "0") != 0);
  const char *pack_env = std::getenv("RBDMK_PAIR_PACK");
  if (pack_env && std::strcmp(pack_env, "0") != 0 && std::strcmp(pack_env, "1") != 0)
    error->one(FLERR, "RBDMK_PAIR_PACK must be 0 or 1");
  pair_pack_enabled = pack_env && std::strcmp(pack_env, "1") == 0;
  const char *tile_mode = std::getenv("RBDMK_PAIR_TILES");
  if (tile_mode && std::strcmp(tile_mode, "0") && std::strcmp(tile_mode, "1"))
    error->all(FLERR, "Invalid RBDMK_PAIR_TILES");
  if (tile_mode && !std::strcmp(tile_mode, "1")) tiles_ = std::make_unique<RbdmkPairTiles>();
  pair_kernel_reported = false;
}

/* ---------------------------------------------------------------------- */

PairLJCutCoulRbdmk::~PairLJCutCoulRbdmk()
{
  if (allocated) {
    memory->destroy(cut_lj);
    memory->destroy(cut_ljsq);
    memory->destroy(epsilon);
    memory->destroy(sigma);
    memory->destroy(lj1);
    memory->destroy(lj2);
    memory->destroy(lj3);
    memory->destroy(lj4);
    memory->destroy(offset);
  }
}

/* ---------------------------------------------------------------------- */

void PairLJCutCoulRbdmk::init_style()
{
  PairCoulRbdmk::init_style();
  if (!tiles_) return;
  tiles_->valid = false;
  tiles_->occasional = pair_simd_enabled && poly_flag && force->pair == this &&
      sizeof(tagint) == 4 && atom->tag_enable && atom->map_style && atom->molecular == 1 &&
      atom->ntypes == 2 && !domain->triclinic && !neighbor->exclude && !neighbor->includegroup &&
      force->newton_pair;
  if (tiles_->occasional) {
    neighbor->find_request(this)->apply_flags(NeighConst::REQ_OCCASIONAL);
    if (comm->me == 0) utils::logmesg(lmp, "RBDMK geometric Verlet packets requested\n");
  }
}

void PairLJCutCoulRbdmk::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  refresh_cut();
  vcorr = 0.0;
  const bool use_simd = poly_flag && pair_simd_enabled &&
      num_of_force_poly > 0 && num_of_energy_poly > 0;
  if (!pair_kernel_reported) {
    if (comm->me == 0)
      utils::logmesg(lmp, "RBDMK Pair kernel: {}\n",
                    use_simd ? (pair_pack_enabled ? "avx512-x8-pack" : "avx512-x8") : "scalar");
    pair_kernel_reported = true;
  }
  if (tiles_ && neighbor->ago == 0) tiles_->valid = false;
#ifdef RBDMK_PAIR_HAVE_AVX512
  static const bool trace = std::getenv("RBDMK_DEBUG_FLAGS") != nullptr;
  if (trace && comm->me == 0)
    utils::logmesg(lmp, "TILE probe step={} e={} v={} ev={} simd={} poly={} newton={} ago={}\n",
                   update->ntimestep, eflag, vflag, evflag, int(use_simd), num_of_force_poly,
                   force->newton_pair, neighbor->ago);
  if (tiles_ && use_simd && !eflag && !vflag && !evflag && eval_tiles()) {
    if (!tiles_->enabled && comm->me == 0) utils::logmesg(lmp, "RBDMK tiled pair force active\n");
    tiles_->enabled = true;
    return;
  }
#endif
  if (tiles_ && tiles_->occasional) neighbor->build_one(list);
  if (poly_flag) {
#ifdef RBDMK_PAIR_HAVE_AVX512
    if (use_simd) {
      const bool need_energy = eflag ||
          (scaled_virial && (vflag_global || vflag_fdotr || vflag_atom));
      if (pair_pack_enabled) {
        if (need_energy)
          eval_simd<true, true>(eflag);
        else
          eval_simd<false, true>(eflag);
      } else {
        if (need_energy)
          eval_simd<true>(eflag);
        else
          eval_simd<false>(eflag);
      }
    } else
#endif
    eval<1>(eflag, vflag);
  } else
    eval<0>(eflag, vflag);
  finish_scaled_virial();
  if (vflag_fdotr) virial_fdotr_compute();
}

/* ----------------------------------------------------------------------
   single fused pass: LJ and the rbdmk Coulomb residual share one neighbour
   walk, one distance evaluation and one force scatter
------------------------------------------------------------------------- */

template <int POLY> void PairLJCutCoulRbdmk::eval(int eflag, int /*vflag*/)
{
  int i, j, ii, jj, inum, jnum, itype, jtype;
  double qtmp, xtmp, ytmp, ztmp, delx, dely, delz, evdwl, ecoul, fpair;
  double rsq, r, r2inv, r6inv, forcecoul, forcelj, factor_coul, factor_lj;
  double prefactor;
  int *ilist, *jlist, *numneigh, **firstneigh;

  double **x = atom->x;
  double **f = atom->f;
  double *q = atom->q;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  double *special_coul = force->special_coul;
  double *special_lj = force->special_lj;
  int newton_pair = force->newton_pair;
  double qqrd2e = force->qqrd2e;

  // hoisted out of the inner loop: members reload every iteration otherwise,
  // because the f[][] stores may alias `this`
  const double inv_cut_coul = 1.0 / cut_coul;
  const double ccsq = cut_coulsq;
  const int vcorr_flag = scaled_virial && (vflag_global || vflag_fdotr || vflag_atom);
  const int nF = num_of_force_poly;
  const int nE = num_of_energy_poly;
  const double *const fcoef = force_poly_coeff;
  const double *const ecoef = energy_poly_coeff;

  inum = list->inum;
  ilist = list->ilist;
  numneigh = list->numneigh;
  firstneigh = list->firstneigh;

  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    qtmp = q[i];
    xtmp = x[i][0];
    ytmp = x[i][1];
    ztmp = x[i][2];
    itype = type[i];
    jlist = firstneigh[i];
    jnum = numneigh[i];

    // accumulate the i-force in registers; one store per i instead of per pair
    double fxtmp = 0.0, fytmp = 0.0, fztmp = 0.0;

    for (jj = 0; jj < jnum; jj++) {
      j = jlist[jj];
      factor_lj = special_lj[sbmask(j)];
      factor_coul = special_coul[sbmask(j)];
      j &= NEIGHMASK;

      delx = xtmp - x[j][0];
      dely = ytmp - x[j][1];
      delz = ztmp - x[j][2];
      rsq = delx * delx + dely * dely + delz * delz;
      jtype = type[j];

      if (rsq < cutsq[itype][jtype]) {
        r2inv = 1.0 / rsq;

        // ---- rbdmk Coulomb residual (identical to PairCoulRbdmk::compute) ----
        forcecoul = 0.0;
        prefactor = 0.0;
        r = 0.0;
        if (rsq < ccsq) {
          r = sqrt(rsq);
          double force_kernel;
          if (POLY) {
            // ESP polynomial in r_scal = 2r/cut_coul - 1, split-Horner (see
            // rbdmk_poly_eval in pair_coul_rbdmk.h for why)
            force_kernel = rbdmk_poly_eval(fcoef, nF, 2.0 * r * inv_cut_coul - 1.0);
          } else {
            force_kernel = -kern.dRL(r) * r * r;
          }
          prefactor = qqrd2e * qtmp * q[j] / r;
          forcecoul = prefactor * force_kernel;
          if (factor_coul < 1.0) forcecoul -= (1.0 - factor_coul) * prefactor;
        }

        // ---- Lennard-Jones ----
        forcelj = 0.0;
        r6inv = 0.0;
        if (rsq < cut_ljsq[itype][jtype]) {
          r6inv = r2inv * r2inv * r2inv;
          forcelj = r6inv * (lj1[itype][jtype] * r6inv - lj2[itype][jtype]);
          forcelj *= factor_lj;
        }

        fpair = (forcecoul + forcelj) * r2inv;

        fxtmp += delx * fpair;
        fytmp += dely * fpair;
        fztmp += delz * fpair;
        if (newton_pair || j < nlocal) {
          f[j][0] -= delx * fpair;
          f[j][1] -= dely * fpair;
          f[j][2] -= delz * fpair;
        }

        evdwl = ecoul = 0.0;
        if ((eflag || vcorr_flag) && rsq < ccsq) {
          double energy_kernel;
          if (POLY) {
            energy_kernel = rbdmk_poly_eval(ecoef, nE, 2.0 * r * inv_cut_coul - 1.0);
          } else {
            energy_kernel = kern.RL(r) * r;
          }
          ecoul = prefactor * energy_kernel;
          if (factor_coul < 1.0) ecoul -= (1.0 - factor_coul) * prefactor;
          if (vcorr_flag) tally_scaled_virial(i, j, nlocal, newton_pair, ecoul, forcecoul);
        }
        if (eflag) {
          if (rsq < cut_ljsq[itype][jtype]) {
            evdwl = r6inv * (lj3[itype][jtype] * r6inv - lj4[itype][jtype]) - offset[itype][jtype];
            evdwl *= factor_lj;
          }
        }

        if (evflag) ev_tally(i, j, nlocal, newton_pair, evdwl, ecoul, fpair, delx, dely, delz);
      }
    }

    f[i][0] += fxtmp;
    f[i][1] += fytmp;
    f[i][2] += fztmp;
  }
}

#ifdef RBDMK_PAIR_HAVE_AVX512
/* ----------------------------------------------------------------------
   SIMD arithmetic with scalar, neighbor-order force/energy/virial updates.
   Only the polynomial path is dispatched here; the exact kernel stays in
   eval<0>.  Fixed-width scratch is reused for every batch of this call.
------------------------------------------------------------------------- */

template <bool ENERGY, bool PACK>
RBDMK_PAIR_TGT_AVX512 void PairLJCutCoulRbdmk::eval_simd(int eflag)
{
  double **const x = atom->x;
  double **const f = atom->f;
  double *const q = atom->q;
  int *const type = atom->type;
  const int nlocal = atom->nlocal;
  const int newton_pair = force->newton_pair;
  const double *const special_coul = force->special_coul;
  const double *const special_lj = force->special_lj;
  const double qqrd2e = force->qqrd2e;
  const double inv_cut_coul = 1.0 / cut_coul;
  const double ccsq = cut_coulsq;
  const bool vcorr_flag = scaled_virial && (vflag_global || vflag_fdotr || vflag_atom);
  const int nF = num_of_force_poly;
  const int nE = num_of_energy_poly;
  const double *const fcoef = force_poly_coeff;
  const double *const ecoef = energy_poly_coeff;
  const bool common_poly = nF == 9 && nE == 10;
  const bool tally_flag = evflag;
  const int inum = list->inum;
  const int *const ilist = list->ilist;
  const int *const numneigh = list->numneigh;
  int **const firstneigh = list->firstneigh;

  RbdmkPairInput8 input{};
  RbdmkPairOutput8 output;
  int indices[8];
  const __m512d coul_table = PACK ? _mm512_maskz_loadu_pd(0x0f, special_coul) : _mm512_setzero_pd();
  const __m512d lj_table = PACK ? _mm512_maskz_loadu_pd(0x0f, special_lj) : _mm512_setzero_pd();
  for (int ii = 0; ii < inum; ++ii) {
    const int i = ilist[ii];
    const int itype = type[i];
    const double xi = x[i][0], yi = x[i][1], zi = x[i][2];
    const double qqrd2e_qi = qqrd2e * q[i];
    const int *const jlist = firstneigh[i];
    const int jnum = numneigh[i];
    RbdmkPairRows8 rows;
    if (PACK)
      rows = rbdmk_pair_rows8<ENERGY>(atom->ntypes, cutsq[itype], cut_ljsq[itype],
                                     lj1[itype], lj2[itype], lj3[itype], lj4[itype], offset[itype]);
    double fxi = 0.0, fyi = 0.0, fzi = 0.0;

    for (int jj = 0; jj < jnum; jj += 8) {
      const int count = jnum - jj < 8 ? jnum - jj : 8;
      const __mmask8 present = static_cast<__mmask8>((1u << count) - 1u);
      __m256i entries, index_vector;
      if (PACK) {
        entries = _mm256_maskz_loadu_epi32(present, jlist + jj);
        index_vector = _mm256_and_si256(entries, _mm256_set1_epi32(NEIGHMASK));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(indices), index_vector);
      }
      for (int lane = 0; lane < count; ++lane) {
        const int neighbor_entry = PACK ? 0 : jlist[jj + lane];
        const int j = PACK ? indices[lane] : neighbor_entry & NEIGHMASK;
        if (!PACK) indices[lane] = j;
        input.dx[lane] = xi - x[j][0];
        input.dy[lane] = yi - x[j][1];
        input.dz[lane] = zi - x[j][2];
        if (!PACK) {
          const int special = sbmask(neighbor_entry);
          const int jtype = type[j];
          input.cutsq[lane] = cutsq[itype][jtype];
          input.cut_ljsq[lane] = cut_ljsq[itype][jtype];
          input.qj[lane] = q[j];
          input.special_coul[lane] = special_coul[special];
          input.special_lj[lane] = special_lj[special];
          input.lj1[lane] = lj1[itype][jtype];
          input.lj2[lane] = lj2[itype][jtype];
          if (ENERGY) {
            input.lj3[lane] = lj3[itype][jtype];
            input.lj4[lane] = lj4[itype][jtype];
            input.offset[lane] = offset[itype][jtype];
          }
        }
      }
      if (PACK) {
        RbdmkPairVectorInput8 vector;
        vector.dx = _mm512_load_pd(input.dx);
        vector.dy = _mm512_load_pd(input.dy);
        vector.dz = _mm512_load_pd(input.dz);
        rbdmk_pair_metadata8<ENERGY, SBBITS>(entries, index_vector, present, type, q,
                                           rows, coul_table, lj_table, vector);
        if (common_poly)
          rbdmk_pair_compute_vec8<ENERGY, 9, 10>(vector, count, ccsq, inv_cut_coul, qqrd2e_qi,
                                               fcoef, nF, ecoef, nE, output);
        else
          rbdmk_pair_compute_vec8<ENERGY>(vector, count, ccsq, inv_cut_coul, qqrd2e_qi,
                                        fcoef, nF, ecoef, nE, output);
      } else {
        if (common_poly)
          rbdmk_pair_compute8<ENERGY, 9, 10>(input, count, ccsq, inv_cut_coul, qqrd2e_qi,
                                           fcoef, nF, ecoef, nE, output);
        else
          rbdmk_pair_compute8<ENERGY>(input, count, ccsq, inv_cut_coul, qqrd2e_qi,
                                    fcoef, nF, ecoef, nE, output);
      }

      for (int lane = 0; lane < count; ++lane) {
        if (!(output.active & (1u << lane))) continue;
        const int j = indices[lane];
        const double delx = input.dx[lane], dely = input.dy[lane], delz = input.dz[lane];
        const double fpair = output.fpair[lane];
        const double fx = delx * fpair, fy = dely * fpair, fz = delz * fpair;
        fxi += fx;
        fyi += fy;
        fzi += fz;
        if (newton_pair || j < nlocal) {
          f[j][0] -= fx;
          f[j][1] -= fy;
          f[j][2] -= fz;
        }
        if (ENERGY && vcorr_flag && (output.coul_active & (1u << lane)))
          tally_scaled_virial(i, j, nlocal, newton_pair, output.ecoul[lane],
                              output.forcecoul[lane]);
        if (tally_flag)
          ev_tally(i, j, nlocal, newton_pair, eflag ? output.evdwl[lane] : 0.0,
                   output.ecoul[lane], fpair, delx, dely, delz);
      }
    }
    f[i][0] += fxi;
    f[i][1] += fyi;
    f[i][2] += fzi;
  }
}
#endif

/* ---------------------------------------------------------------------- */

void PairLJCutCoulRbdmk::allocate()
{
  PairCoulRbdmk::allocate();    // setflag, cutsq, scale
  int n = atom->ntypes;

  memory->create(cut_lj, n + 1, n + 1, "pair:cut_lj");
  memory->create(cut_ljsq, n + 1, n + 1, "pair:cut_ljsq");
  memory->create(epsilon, n + 1, n + 1, "pair:epsilon");
  memory->create(sigma, n + 1, n + 1, "pair:sigma");
  memory->create(lj1, n + 1, n + 1, "pair:lj1");
  memory->create(lj2, n + 1, n + 1, "pair:lj2");
  memory->create(lj3, n + 1, n + 1, "pair:lj3");
  memory->create(lj4, n + 1, n + 1, "pair:lj4");
  memory->create(offset, n + 1, n + 1, "pair:offset");
}

/* ---------------------------------------------------------------------- */

void PairLJCutCoulRbdmk::settings(int narg, char **arg)
{
  mark_if_hybrid_substyle();
  // pair_style lj/cut/coul/rbdmk <cut_lj> [<cut_coul>] [poly|exact]
  if (narg < 1 || narg > 3)
    error->all(FLERR,
               "Illegal pair_style lj/cut/coul/rbdmk command: expected "
               "<cut_lj> [<cut_coul>] [poly|exact]");

  int iarg = 0;
  cut_lj_global = utils::numeric(FLERR, arg[iarg++], false, lmp);
  cut_coul = cut_lj_global;

  // optional cut_coul, only if the next token is not the poly/exact keyword
  if (iarg < narg && strcmp(arg[iarg], "poly") != 0 && strcmp(arg[iarg], "exact") != 0)
    cut_coul = utils::numeric(FLERR, arg[iarg++], false, lmp);

  poly_flag = 1;
  if (iarg < narg) {
    if (strcmp(arg[iarg], "poly") == 0)
      poly_flag = 1;
    else if (strcmp(arg[iarg], "exact") == 0)
      poly_flag = 0;
    else
      error->all(FLERR,
                 "Illegal pair_style lj/cut/coul/rbdmk keyword '{}': expected 'poly' or 'exact'",
                 arg[iarg]);
    iarg++;
  }
  if (iarg != narg)
    error->all(FLERR, "Illegal pair_style lj/cut/coul/rbdmk command: too many arguments");

  // reset per-type LJ cutoffs already set by an earlier pair_coeff
  if (allocated) {
    for (int i = 1; i <= atom->ntypes; i++)
      for (int j = i; j <= atom->ntypes; j++)
        if (setflag[i][j]) cut_lj[i][j] = cut_lj_global;
  }
}

/* ---------------------------------------------------------------------- */

void PairLJCutCoulRbdmk::coeff(int narg, char **arg)
{
  if (narg < 4 || narg > 5)
    error->all(FLERR, "Incorrect args for pair coefficients" + utils::errorurl(21));
  if (!allocated) allocate();

  int ilo, ihi, jlo, jhi;
  utils::bounds(FLERR, arg[0], 1, atom->ntypes, ilo, ihi, error);
  utils::bounds(FLERR, arg[1], 1, atom->ntypes, jlo, jhi, error);

  double epsilon_one = utils::numeric(FLERR, arg[2], false, lmp);
  double sigma_one = utils::numeric(FLERR, arg[3], false, lmp);

  double cut_lj_one = cut_lj_global;
  if (narg == 5) cut_lj_one = utils::numeric(FLERR, arg[4], false, lmp);

  int count = 0;
  for (int i = ilo; i <= ihi; i++) {
    for (int j = MAX(jlo, i); j <= jhi; j++) {
      epsilon[i][j] = epsilon_one;
      sigma[i][j] = sigma_one;
      cut_lj[i][j] = cut_lj_one;
      scale[i][j] = 1.0;
      setflag[i][j] = 1;
      count++;
    }
  }

  if (count == 0) error->all(FLERR, "Incorrect args for pair coefficients" + utils::errorurl(21));
}

/* ---------------------------------------------------------------------- */

double PairLJCutCoulRbdmk::init_one(int i, int j)
{
  if (setflag[i][j] == 0) {
    epsilon[i][j] = mix_energy(epsilon[i][i], epsilon[j][j], sigma[i][i], sigma[j][j]);
    sigma[i][j] = mix_distance(sigma[i][i], sigma[j][j]);
    cut_lj[i][j] = mix_distance(cut_lj[i][i], cut_lj[j][j]);
  }

  double cut = MAX(cut_lj[i][j], cut_coul * (1.0 + cut_coul_margin));
  cut_ljsq[i][j] = cut_lj[i][j] * cut_lj[i][j];

  lj1[i][j] = 48.0 * epsilon[i][j] * pow(sigma[i][j], 12.0);
  lj2[i][j] = 24.0 * epsilon[i][j] * pow(sigma[i][j], 6.0);
  lj3[i][j] = 4.0 * epsilon[i][j] * pow(sigma[i][j], 12.0);
  lj4[i][j] = 4.0 * epsilon[i][j] * pow(sigma[i][j], 6.0);

  if (offset_flag && (cut_lj[i][j] > 0.0)) {
    double ratio = sigma[i][j] / cut_lj[i][j];
    offset[i][j] = 4.0 * epsilon[i][j] * (pow(ratio, 12.0) - pow(ratio, 6.0));
  } else
    offset[i][j] = 0.0;

  epsilon[j][i] = epsilon[i][j];
  sigma[j][i] = sigma[i][j];
  cut_lj[j][i] = cut_lj[i][j];
  cut_ljsq[j][i] = cut_ljsq[i][j];
  lj1[j][i] = lj1[i][j];
  lj2[j][i] = lj2[i][j];
  lj3[j][i] = lj3[i][j];
  lj4[j][i] = lj4[i][j];
  offset[j][i] = offset[i][j];
  scale[j][i] = scale[i][j];

  return cut;
}

/* ---------------------------------------------------------------------- */

void PairLJCutCoulRbdmk::write_restart(FILE *fp)
{
  write_restart_settings(fp);
  int i, j;
  for (i = 1; i <= atom->ntypes; i++)
    for (j = i; j <= atom->ntypes; j++) {
      fwrite(&setflag[i][j], sizeof(int), 1, fp);
      if (setflag[i][j]) {
        fwrite(&epsilon[i][j], sizeof(double), 1, fp);
        fwrite(&sigma[i][j], sizeof(double), 1, fp);
        fwrite(&cut_lj[i][j], sizeof(double), 1, fp);
      }
    }
}

/* ---------------------------------------------------------------------- */

void PairLJCutCoulRbdmk::read_restart(FILE *fp)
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
        if (me == 0) {
          utils::sfread(FLERR, &epsilon[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &sigma[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &cut_lj[i][j], sizeof(double), 1, fp, nullptr, error);
        }
        MPI_Bcast(&epsilon[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&sigma[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&cut_lj[i][j], 1, MPI_DOUBLE, 0, world);
      }
    }
}

/* ---------------------------------------------------------------------- */

void PairLJCutCoulRbdmk::write_restart_settings(FILE *fp)
{
  fwrite(&cut_lj_global, sizeof(double), 1, fp);
  fwrite(&cut_coul, sizeof(double), 1, fp);
  fwrite(&offset_flag, sizeof(int), 1, fp);
  fwrite(&mix_flag, sizeof(int), 1, fp);
  fwrite(&poly_flag, sizeof(int), 1, fp);
}

/* ---------------------------------------------------------------------- */

void PairLJCutCoulRbdmk::read_restart_settings(FILE *fp)
{
  mark_if_hybrid_substyle();
  if (comm->me == 0) {
    utils::sfread(FLERR, &cut_lj_global, sizeof(double), 1, fp, nullptr, error);
    utils::sfread(FLERR, &cut_coul, sizeof(double), 1, fp, nullptr, error);
    utils::sfread(FLERR, &offset_flag, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &mix_flag, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &poly_flag, sizeof(int), 1, fp, nullptr, error);
  }
  MPI_Bcast(&cut_lj_global, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(&cut_coul, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(&offset_flag, 1, MPI_INT, 0, world);
  MPI_Bcast(&mix_flag, 1, MPI_INT, 0, world);
  MPI_Bcast(&poly_flag, 1, MPI_INT, 0, world);
}

/* ---------------------------------------------------------------------- */

double PairLJCutCoulRbdmk::single(int i, int j, int itype, int jtype, double rsq,
                                  double factor_coul, double factor_lj, double &fforce)
{
  refresh_cut();    // kspace rbdmk may have rescaled cut_coul since the last compute()
  double r2inv = 1.0 / rsq;
  double eng = 0.0;
  double forcecoul = 0.0, forcelj = 0.0;

  if (rsq < cut_coulsq) {
    // delegate the Coulomb half to the parent so the two styles cannot drift
    double fcoul;
    double ecoul = PairCoulRbdmk::single(i, j, itype, jtype, rsq, factor_coul, 1.0, fcoul);
    forcecoul = fcoul * rsq;    // parent returns fforce = forcecoul*r2inv
    eng += ecoul;
  }

  if (rsq < cut_ljsq[itype][jtype]) {
    double r6inv = r2inv * r2inv * r2inv;
    forcelj = r6inv * (lj1[itype][jtype] * r6inv - lj2[itype][jtype]);
    double philj = r6inv * (lj3[itype][jtype] * r6inv - lj4[itype][jtype]) - offset[itype][jtype];
    forcelj *= factor_lj;
    eng += factor_lj * philj;
  }

  fforce = (forcecoul + forcelj) * r2inv;
  return eng;
}

#ifdef RBDMK_PAIR_HAVE_AVX512
RBDMK_PAIR_TGT_AVX512 bool PairLJCutCoulRbdmk::eval_tiles()
{
  if (!force->newton_pair || atom->ntypes != 2 || num_of_force_poly != 9) return false;
  for (int i = 1; i <= 2; ++i)
    for (int j = 1; j <= 2; ++j)
      if (cutsq[i][j] != cut_coulsq || cut_ljsq[i][j] != cut_coulsq ||
          ((i != 1 || j != 1) && (lj1[i][j] != 0 || lj2[i][j] != 0)))
        return false;
  auto &t = *tiles_;
  const int nl = atom->nlocal, n = nl + atom->nghost;
  // A force-only step can first acquire its packets just after a scheduled
  // rebuild. Check displacements against the positions used for these packets.
  if (t.valid && t.occasional && t.nlocal == nl && t.natoms == n) {
    const double limit = 0.25 * neighbor->skin * neighbor->skin;
    for (int j = 0; j < n; ++j) {
      const auto &x0 = t.reference[j];
      const double *r = atom->x[j];
      const double dx = r[0] - x0[0], dy = r[1] - x0[1], dz = r[2] - x0[2];
      if (dx * dx + dy * dy + dz * dz >= limit) {
        t.valid = false;
        break;
      }
    }
  }
  if (!t.valid || t.nlocal != nl || t.natoms != n) {
    if (t.occasional) {
      if (neighbor->exclude || neighbor->includegroup || domain->triclinic ||
          neighbor->special_flag[1] != 2 || neighbor->special_flag[2] != 2 ||
          neighbor->special_flag[3] != 2)
        return false;
      for (int k = 0; k < 3; ++k)
        if (domain->periodicity[k] && 2 * (cut_coul + neighbor->skin) >= domain->prd[k])
          return false;
      t.geometry(nl, n, atom->x, atom->tag, atom->nspecial, atom->special,
                 cut_coul + neighbor->skin, atom);
    } else
      t.build(nl, n, atom->x, list->inum, list->ilist, list->numneigh, list->firstneigh);
  }
  if (!t.unique) return false;
  constexpr int J = RbdmkPairTiles::J;
  using V = __m512;
  const V zero = _mm512_setzero_ps(), one = _mm512_set1_ps(1.f);
  for (size_t b = 0; b < t.blocks.size(); ++b) {
    auto &blk = t.blocks[b];
    blk.oxy = 0;
    for (int k = 0; k < J; ++k) {
      int s = b * J + k;
      if (s < n) {
        const int j = t.order[s];
        const double *x = atom->x[j];
        blk.x[k] = float(x[0] - blk.center[0]);
        blk.y[k] = float(x[1] - blk.center[1]);
        blk.z[k] = float(x[2] - blk.center[2]);
        blk.q[k] = atom->q[j];
        blk.oxy |= unsigned(atom->type[j] == 1) << k;
      } else {
        blk.x[k] = blk.y[k] = blk.z[k] = 0;
        blk.q[k] = 0;
      }
    }
    _mm512_store_ps(blk.fx, zero);
    _mm512_store_ps(blk.fy, zero);
    _mm512_store_ps(blk.fz, zero);
  }
  const double *coef = force_poly_coeff;
  const int nf = num_of_force_poly;
  const V l1 = _mm512_set1_ps(lj1[1][1]), l2 = _mm512_set1_ps(lj2[1][1]);
  const V cut = _mm512_set1_ps(cut_coulsq);
  // The span bounds site coordinates about packet centers. Include motion
  // up to the Verlet skin and the rounding in the center shift. Recheck
  // every ambiguous squared distance with the original double coordinates.
  const double err = 16. * std::numeric_limits<float>::epsilon() *
      (t.coordinate_span + neighbor->skin + cut_coul + 5.);
  const V edge_tolerance = _mm512_set1_ps(2. * cut_coul * err + err * err);
  const V half = _mm512_set1_ps(.5f), three = _mm512_set1_ps(3.f);
  // Express the residual in the normalized squared radius by separating
  // the even and odd powers. This evaluates the same degree-eight polynomial.
  double poly[9] = {};
  poly[0] = coef[8];
  for (int degree = 1; degree <= 8; ++degree) {
    for (int k = degree; k > 0; --k) poly[k] = 2. * poly[k - 1] - poly[k];
    poly[0] = coef[8 - degree] - poly[0];
  }
  for (int k = 1; k < 9; k += 2) poly[k] /= cut_coul;
  const V invcut2 = _mm512_set1_ps(1. / cut_coulsq);
  for (int g = 0; g < int(t.offsets.size()) - 1; ++g) {
    auto &central = t.blocks[g / (J / 4)];
    const int first = (g % (J / 4)) * 4;
    V fx[4] = {zero, zero, zero, zero}, fy[4] = {zero, zero, zero, zero},
      fz[4] = {zero, zero, zero, zero};
    for (int k = t.offsets[g]; k < t.offsets[g + 1]; ++k) {
      const auto &tile = t.tiles[k];
      auto &b = t.blocks[tile.j];
      const V x = _mm512_load_ps(b.x), y = _mm512_load_ps(b.y), z = _mm512_load_ps(b.z);
      const V ox = _mm512_set1_ps(float(central.center[0] - b.center[0]));
      const V oy = _mm512_set1_ps(float(central.center[1] - b.center[1]));
      const V oz = _mm512_set1_ps(float(central.center[2] - b.center[2]));
      const V q = _mm512_load_ps(b.q);
      V jx = _mm512_load_ps(b.fx), jy = _mm512_load_ps(b.fy), jz = _mm512_load_ps(b.fz);
      for (int a = 0; a < 4; ++a) {
        if (!tile.mask[a]) continue;
        const int c = first + a;
        const V dx = _mm512_add_ps(ox, _mm512_sub_ps(_mm512_set1_ps(central.x[c]), x));
        const V dy = _mm512_add_ps(oy, _mm512_sub_ps(_mm512_set1_ps(central.y[c]), y));
        const V dz = _mm512_add_ps(oz, _mm512_sub_ps(_mm512_set1_ps(central.z[c]), z));
        const V rsq = _mm512_fmadd_ps(dx, dx, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dz, dz)));
        __mmask16 active = _mm512_mask_cmp_ps_mask(tile.mask[a], rsq, cut, _CMP_LT_OQ);
        // Resolve distances within the single-precision rounding interval in double.
        auto edge = _mm512_mask_cmp_ps_mask(tile.mask[a], _mm512_abs_ps(_mm512_sub_ps(rsq, cut)),
                                            edge_tolerance, _CMP_LT_OQ);
        while (edge) {
          const int lane = __builtin_ctz((unsigned) edge);
          edge &= edge - 1;
          const auto *xi = atom->x[t.order[g * 4 + a]], *xj = atom->x[t.order[tile.j * J + lane]];
          const double rx = xi[0] - xj[0], ry = xi[1] - xj[1], rz = xi[2] - xj[2];
          if (rx * rx + ry * ry + rz * rz < cut_coulsq)
            active |= 1u << lane;
          else
            active &= ~(1u << lane);
        }
        if (!active) continue;
        const V safe = _mm512_mask_mov_ps(one, active, rsq);
        V ri = _mm512_rsqrt14_ps(safe);
        ri = _mm512_mul_ps(_mm512_mul_ps(half, ri),
                           _mm512_fnmadd_ps(safe, _mm512_mul_ps(ri, ri), three));
        const V v = _mm512_mul_ps(safe, invcut2), v2 = _mm512_mul_ps(v, v);
        const V even0 = _mm512_fmadd_ps(v, _mm512_set1_ps(poly[2]), _mm512_set1_ps(poly[0]));
        const V even1 = _mm512_fmadd_ps(v, _mm512_set1_ps(poly[6]), _mm512_set1_ps(poly[4]));
        const V even =
            _mm512_fmadd_ps(v2, _mm512_fmadd_ps(v2, _mm512_set1_ps(poly[8]), even1), even0);
        const V odd0 = _mm512_fmadd_ps(v, _mm512_set1_ps(poly[3]), _mm512_set1_ps(poly[1]));
        const V odd1 = _mm512_fmadd_ps(v, _mm512_set1_ps(poly[7]), _mm512_set1_ps(poly[5]));
        const V odd = _mm512_fmadd_ps(v2, odd1, odd0);
        const V r2i = _mm512_mul_ps(ri, ri);
        V f = _mm512_mul_ps(_mm512_fmadd_ps(even, ri, odd),
                            _mm512_mul_ps(_mm512_set1_ps(force->qqrd2e * central.q[c]), q));
        if (central.oxy & (1u << c)) {
          const V r6 = _mm512_mul_ps(_mm512_mul_ps(r2i, r2i), r2i);
          f = _mm512_mask_add_ps(f, b.oxy, f, _mm512_mul_ps(r6, _mm512_fmsub_ps(l1, r6, l2)));
        }
        f = _mm512_maskz_mul_ps(active, f, r2i);
        fx[a] = _mm512_fmadd_ps(f, dx, fx[a]);
        fy[a] = _mm512_fmadd_ps(f, dy, fy[a]);
        fz[a] = _mm512_fmadd_ps(f, dz, fz[a]);
        jx = _mm512_fnmadd_ps(f, dx, jx);
        jy = _mm512_fnmadd_ps(f, dy, jy);
        jz = _mm512_fnmadd_ps(f, dz, jz);
      }
      _mm512_store_ps(b.fx, jx);
      _mm512_store_ps(b.fy, jy);
      _mm512_store_ps(b.fz, jz);
    }
    for (int a = 0; a < 4 && g * 4 + a < nl; ++a) {
      central.fx[first + a] += _mm512_reduce_add_ps(fx[a]);
      central.fy[first + a] += _mm512_reduce_add_ps(fy[a]);
      central.fz[first + a] += _mm512_reduce_add_ps(fz[a]);
    }
  }
  for (int s = 0; s < n; ++s) {
    const auto &b = t.blocks[s / J];
    const int a = s % J, i = t.order[s];
    atom->f[i][0] += b.fx[a];
    atom->f[i][1] += b.fy[a];
    atom->f[i][2] += b.fz[a];
  }
  // Intramolecular exclusions retain the original Coulomb correction.
  for (const auto &pair : t.special) {
    const int i = pair.i, j = pair.j;
    double dr[3];
    for (int a = 0; a < 3; ++a) dr[a] = atom->x[i][a] - atom->x[j][a];
    const double rsq = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
    if (rsq >= cut_coulsq) continue;
    const double r = std::sqrt(rsq), rc = 1. / rsq, r6 = rc * rc * rc;
    const int it = atom->type[i], jt = atom->type[j];
    double kernel = rbdmk_poly_eval(coef, nf, 2. * r / cut_coul - 1.);
    if (force->special_coul[pair.kind] < 1.) kernel -= 1. - force->special_coul[pair.kind];
    const double f = rc *
        (force->qqrd2e * atom->q[i] * atom->q[j] * kernel / r +
         r6 * (lj1[it][jt] * r6 - lj2[it][jt]) * force->special_lj[pair.kind]);
    for (int a = 0; a < 3; ++a) {
      atom->f[i][a] += dr[a] * f;
      atom->f[j][a] -= dr[a] * f;
    }
  }
  return true;
}
#endif
