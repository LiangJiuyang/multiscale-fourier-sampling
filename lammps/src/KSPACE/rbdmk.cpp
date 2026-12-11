#include "rbdmk_near.h"
#include "rbdmk_cheb_proxy.h"
#ifdef RBDMK_HAS_LEAF_PROXY
#include <mpi.h>
#if defined(MPI_VERSION) && MPI_VERSION >= 3 && !defined(MPI_STUBS)
#define RBDMK_HAS_NODE_STENCIL
#include "rbdmk_node_stencil.h"
#endif
#endif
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
   RBDMK : public KSpace -- direct random-batch reciprocal-sum long-range
   Coulomb solver (no FFT). This file implements the class skeleton:
   settings/init guards + pair-consistency wiring, setup() topology build,
   and a MINIMAL compute() stub (energy=0). Full far+near+self assembly is
   Task 16.
------------------------------------------------------------------------- */

#include "rbdmk.h"
#include "rbdmk_grid_mpi.h"    // RbdmkGridLevel: complete here only (rbdmk.h forward-declares it)

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "math_pswf.h"
#include "memory.h"
#include "fix.h"
#include "modify.h"
#include "rbdmk_simd.h"    // rbdmk_far_sincos_name() for the far-channel banner
#include "pair.h"
#include "update.h"

#include <algorithm>    // std::max in the head-split report
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>     // std::fprintf -- the C2b stderr copy of the bridge abort
#include <cstdlib>    // std::abs(int) for the head box test
#include <cstring>    // strcmp for the optional 'head' keyword
#include <exception>
#include <map>
#include <sstream>    // RBDMK_TREE_MODES key=value parsing (D1)
#include <string>
#include <vector>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

RBDMK::RBDMK(LAMMPS *lmp) :
    KSpace(lmp), h_leaf(0.0), me(0), nprocs(1), eps(0.0), rc(0.0), rc_user_(0.0),
    npt_margin_(0.05), n_per_leaf(0), pF(0), p(0), L(0), volume(0.0)
{
  // Direct real/reciprocal split coupled to a coul/rbdmk residual pair. Flag
  // matching to that pair (which sets ewaldflag=pppmflag=espflag=1) is handled
  // by KSpace::pair_check(): with only espflag set here, the ewald/pppm checks
  // are skipped, so the pair is accepted.
  espflag = 1;

  box[0] = box[1] = box[2] = 0.0;

  me = comm->me;
  nprocs = comm->nprocs;
}

/* ---------------------------------------------------------------------- */

RBDMK::~RBDMK()
{
#ifdef RBDMK_HAS_NODE_STENCIL
  rbdmk_node_stencils().erase(this);
#endif
  // Short-range residual polynomial tables (base-class members, see kspace.h);
  // freed here exactly as ESP::~ESP does for its own copies.
  if (force_poly_coeff) memory->destroy(force_poly_coeff);
  if (energy_poly_coeff) memory->destroy(energy_poly_coeff);
}

/* ----------------------------------------------------------------------
   Build the ESP short-range monomial polynomial tables for the leaf residual.

   The rbdmk leaf residual R_L(r) = (1 - phi(r/h_L))/r is the SAME functional
   object ESP evaluates in its short-range pair, so ESP's polynomial-table
   recipe applies verbatim (esp.cpp ESP::build_table):
     force_poly (tol = 0.1 *eps) approximates  -R_L'(r)*r^2  in r_scal
     energy_poly(tol = 0.01*eps) approximates   R_L(r) *r    in r_scal
   with r_scal = 2*r/h_L - 1. Both depend ONLY on eps (through the tolerance)
   and on select_c -- NOT on the cutoff -- so this can be built as soon as
   select_c is known, and the pair style just rescales r by its cut_coul=h_L.
------------------------------------------------------------------------- */

void RBDMK::build_poly_tables()
{
  // idempotent: init() may run once per `run` command
  if (force_poly_coeff) memory->destroy(force_poly_coeff);
  if (energy_poly_coeff) memory->destroy(energy_poly_coeff);
  force_poly_coeff = energy_poly_coeff = nullptr;

  std::vector<double> poly_coeff;

  MathPSWF::force_poly(0.1 * accuracy_relative, select_c, poly_coeff);
  num_of_force_poly = poly_coeff.size();
  memory->create(force_poly_coeff, num_of_force_poly, "RBDMK:force_poly_coeff");
  for (int i = 0; i < num_of_force_poly; i++) force_poly_coeff[i] = poly_coeff[i];
  if (me == 0) utils::logmesg(lmp, "  Force poly size: {}\n", num_of_force_poly);

  poly_coeff.clear();
  MathPSWF::energy_poly(0.01 * accuracy_relative, select_c, poly_coeff);
  num_of_energy_poly = poly_coeff.size();
  memory->create(energy_poly_coeff, num_of_energy_poly, "RBDMK:energy_poly_coeff");
  for (int i = 0; i < num_of_energy_poly; i++) energy_poly_coeff[i] = poly_coeff[i];
  if (me == 0) utils::logmesg(lmp, "  Energy poly size: {}\n", num_of_energy_poly);
}

/* ----------------------------------------------------------------------
   kspace_style rbdmk <eps> <r_c> <n_per_leaf> <pF> <p>
------------------------------------------------------------------------- */

void RBDMK::settings(int narg, char **arg)
{
  if (narg < 5)
    error->all(FLERR, "Illegal kspace_style rbdmk command: expected at least 5 arguments");

  eps = utils::numeric(FLERR, arg[0], false, lmp);
  rc = utils::numeric(FLERR, arg[1], false, lmp);
  rc_user_ = rc;
  n_per_leaf = utils::inumeric(FLERR, arg[2], false, lmp);
  pF = utils::inumeric(FLERR, arg[3], false, lmp);
  p = utils::inumeric(FLERR, arg[4], false, lmp);

  head_n = -1;                       // default: pure sampling, bit-for-bit as before
  exch_mode = EXCH_AUTO;             // default: a POLICY; the first setup() resolves it once
                                     // per kspace_style. See resolve_exchange_mode().

  // Optional keyword pairs, in any order. A loop rather than a fixed narg so `head` and
  // `exchange` can be combined without the arity check becoming a truth table.
  int iarg = 5;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "head") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "kspace_style rbdmk: 'head' needs a value");
      head_n = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      if (head_n < 0)
        error->all(FLERR, "kspace_style rbdmk: head n must be >= 0 (omit 'head' to disable)");
      iarg += 2;
    } else if (strcmp(arg[iarg], "exchange") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "kspace_style rbdmk: 'exchange' needs a value");
      if (strcmp(arg[iarg + 1], "auto") == 0) exch_mode = EXCH_AUTO;
      else if (strcmp(arg[iarg + 1], "halo") == 0) exch_mode = EXCH_HALO;
      else if (strcmp(arg[iarg + 1], "allreduce") == 0) exch_mode = EXCH_ALLREDUCE;
      else if (strcmp(arg[iarg + 1], "images") == 0) exch_mode = EXCH_IMAGES;
      else if (strcmp(arg[iarg + 1], "tree") == 0) exch_mode = EXCH_TREE;
      // `adaptive` is what `auto` USED to mean and still falls back to. It became spellable
      // when `auto` gained the tree resolution (M9): an A/B control, or a run on a
      // decomposition too thin for the strict halo that nonetheless wants the legacy path,
      // has to be able to ask for it by name instead of relying on `auto` not choosing.
      else if (strcmp(arg[iarg + 1], "adaptive") == 0) exch_mode = EXCH_ADAPTIVE;
      else
        error->all(FLERR, "kspace_style rbdmk: exchange must be auto, adaptive, halo, "
                          "allreduce, images or tree");
      iarg += 2;
      // ---- D1: the tree transport modes ------------------------------------
      // Three orthogonal keywords plus the lane count, defaults = the shipping
      // behaviour. They are accepted whatever `exchange` resolves to (they are
      // inert on every non-tree backend) so that a campaign deck can carry them
      // unconditionally, and they are VALIDATED below rather than silently
      // ignored when the mode they name is not implemented yet.
    } else if (strcmp(arg[iarg], "tree_scatter") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "kspace_style rbdmk: 'tree_scatter' needs a value");
      if (strcmp(arg[iarg + 1], "direct") == 0) tree_scatter_mode_ = TRANSPORT_DIRECT;
      else if (strcmp(arg[iarg + 1], "node") == 0) tree_scatter_mode_ = TRANSPORT_NODE;
      else error->all(FLERR, "kspace_style rbdmk: tree_scatter must be direct or node");
      iarg += 2;
    } else if (strcmp(arg[iarg], "tree_lateral") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "kspace_style rbdmk: 'tree_lateral' needs a value");
      if (strcmp(arg[iarg + 1], "direct") == 0) tree_lateral_mode_ = TRANSPORT_DIRECT;
      else if (strcmp(arg[iarg + 1], "node") == 0) tree_lateral_mode_ = TRANSPORT_NODE;
      else error->all(FLERR, "kspace_style rbdmk: tree_lateral must be direct or node");
      iarg += 2;
    } else if (strcmp(arg[iarg], "tree_ranks") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "kspace_style rbdmk: 'tree_ranks' needs a value");
      if (strcmp(arg[iarg + 1], "world") == 0) tree_ranks_mode_ = TREE_RANKS_WORLD;
      else if (strcmp(arg[iarg + 1], "owners") == 0) tree_ranks_mode_ = TREE_RANKS_OWNERS;
      else error->all(FLERR, "kspace_style rbdmk: tree_ranks must be world or owners");
      iarg += 2;
    } else if (strcmp(arg[iarg], "tree_lanes") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "kspace_style rbdmk: 'tree_lanes' needs a value");
      tree_lanes_ = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      if (tree_lanes_ < 1)
        error->all(FLERR, "kspace_style rbdmk: tree_lanes must be >= 1 (1 = one lane per node)");
      iarg += 2;
    } else if (strcmp(arg[iarg], "near") == 0) {
      // hybrid DMK Phase 1: `exact` replaces the sampled near field (head + tail) by the
      // per-box FFT grid channel over the full mode set; `sampled` is the default.
      if (iarg + 2 > narg) error->all(FLERR, "kspace_style rbdmk: 'near' needs a value");
      if (strcmp(arg[iarg + 1], "exact") == 0) near_exact_ = true;
      else if (strcmp(arg[iarg + 1], "sampled") == 0) near_exact_ = false;
      else error->all(FLERR, "kspace_style rbdmk: near must be exact or sampled");
      iarg += 2;
    } else if (strcmp(arg[iarg], "npt_margin") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "kspace_style rbdmk: 'npt_margin' needs a value");
      npt_margin_ = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (npt_margin_ < 0.0 || npt_margin_ >= 1.0)
        error->all(FLERR, "kspace_style rbdmk: npt_margin must satisfy 0 <= f < 1");
      iarg += 2;
    } else {
      error->all(FLERR, "kspace_style rbdmk: unknown keyword '{}'", arg[iarg]);
    }
  }
  check_tree_modes_supported();

  if (eps <= 0.0 || eps >= 1.0)
    error->all(FLERR, "kspace_style rbdmk: eps must satisfy 0 < eps < 1");
  if (rc <= 0.0) error->all(FLERR, "kspace_style rbdmk: r_c must be positive");
  if (n_per_leaf <= 0) error->all(FLERR, "kspace_style rbdmk: n_per_leaf must be positive");
  if (pF <= 0) error->all(FLERR, "kspace_style rbdmk: pF must be positive");
  // p is the TAIL batch. It may legitimately be 0 only when the head swallows the whole
  // mode set, which setup() checks once the mode set exists, or under `near exact`, which
  // samples nothing; here p == 0 with neither is still an error, and p < 0 always is.
  if (p < 0) error->all(FLERR, "kspace_style rbdmk: p must be >= 0");
  if (p == 0 && head_n < 0 && !near_exact_)
    error->all(FLERR, "kspace_style rbdmk: p must be positive");
  if (near_exact_ && head_n >= 0)
    error->all(FLERR, "kspace_style rbdmk: 'near exact' evaluates every mode; omit 'head'");

  // record for the base class's accuracy machinery / diagnostics
  accuracy_relative = eps;
}

/* ----------------------------------------------------------------------
   called once before run
------------------------------------------------------------------------- */

void RBDMK::init()
{
  if (me == 0) utils::logmesg(lmp, "RBDMK initialization ...\n");

  // ---- geometry / attribute guards ----

  if (!atom->q_flag) error->all(FLERR, "KSpace style rbdmk requires atom attribute q");

  if (domain->triclinic)
    error->all(FLERR, "KSpace style rbdmk supports only orthorhombic (non-triclinic) boxes");

  if (domain->dimension == 2) error->all(FLERR, "KSpace style rbdmk requires a 3d simulation");

  if (domain->nonperiodic > 0)
    error->all(FLERR, "KSpace style rbdmk requires fully periodic boundaries");

  // MULTI-RANK (specs/2026-08-04-rbdmk-mpi-design.md). The serial-only guard that stood here
  // is gone: S1 (far field + energy reduction), S2/S3a (phase twist) and S3b (the near-field
  // box-coefficient exchange) are all in, and G4 compares n ranks against one.
  //
  // What remains rank-restricted is narrow and explicit rather than blanket:
  if (nprocs > 1 && exch_mode == EXCH_IMAGES)
    error->all(FLERR,
               "kspace_style rbdmk: 'exchange images' is the pre-MPI serial path (periodic "
               "image particles, no exchange) and is valid on one rank only; got {} ranks. "
               "Use 'exchange halo'.",
               nprocs);

  // A tiled (recursive-bisection) decomposition has no procgrid/procneigh face structure for
  // the three-pass exchange to walk, and its cuts move during a run. Rejected rather than
  // approximated.
  if (nprocs > 1 && comm->layout == Comm::LAYOUT_TILED)
    error->all(FLERR,
               "kspace_style rbdmk requires a brick decomposition: the near-field exchange is "
               "an axis-by-axis pass over the 6 face neighbours, which comm_style tiled does "
               "not provide. Use comm_style brick.");


  // ---- box ----

  box[0] = domain->prd[0];
  box[1] = domain->prd[1];
  box[2] = domain->prd[2];

  // ---- r_c in effect (NPT) ----
  // Four cases, in order:
  //  (a) THIS solver already rescaled the box in an earlier run (npt_tracking_): the frozen
  //      topology wins whenever the box is an isotropic multiple of it -- even if the box
  //      has drifted back onto a multiple of the kspace_style r_c, which would otherwise
  //      silently re-pick nroot mid-trajectory.
  //  (b) the box is commensurate with the kspace_style r_c: that r_c, bit-for-bit as before
  //      (every fixed-box run, and change_box between plain runs).
  //  (c) a fresh solver on a box an NPT run left behind (read_restart, or read_data with
  //      the rescaled residual cutoff given to the pair): the residual pair cutoff is the
  //      EVIDENCE. box/cut_coul = nroot*2^L must be integral per axis, and the split
  //      (nroot, L) must reproduce L through the depth formula; the admissible split closest
  //      to the kspace_style r_c is taken. Never a guess from round(box/r_c), which picks
  //      the wrong nroot once the box has moved by half a root cube.
  //  (d) otherwise r_c = rc_user_ and setup()'s init_topology() reports the incommensurate
  //      box exactly as before.
  setup_full_done_ = false;
  {
    auto commensurate = [&](const double w) {
      for (int d = 0; d < 3; ++d) {
        const double n = box[d] / w, nr = std::round(n);
        if (nr < 1.0 || std::fabs(n - nr) > 1e-9 * nr) return false;
      }
      return true;
    };
    auto iso_multiple = [&](const int n[3], double &w) {
      w = box[0] / n[0];
      for (int d = 0; d < 3; ++d)
        if (std::fabs(box[d] / (n[d] * w) - 1.0) > 1e-9) return false;
      return true;
    };
    auto depth_of = [&](const int n[3]) {    // mirrors the L formula below
      const double ratio = (double) atom->natoms /
          ((double) n[0] * (double) n[1] * (double) n[2] * (double) n_per_leaf);
      return ratio <= 1.0 ? 0 : std::max(0, (int) std::ceil((1.0 / 3.0) * std::log2(ratio)));
    };

    rc = rc_user_;
    double w = 0.0;
    if (npt_tracking_ && nroot_sticky_[0] > 0 && iso_multiple(nroot_sticky_, w)) {    // (a)
      rc = w;
      if (me == 0)
        utils::logmesg(lmp, "  RBDMK: continuing the NPT trajectory on topology "
                            "nroot=({},{},{}); r_c follows the box: r_c={:.10g} (kspace_style "
                            "value {:g})\n",
                       nroot_sticky_[0], nroot_sticky_[1], nroot_sticky_[2], rc, rc_user_);
    } else if (!commensurate(rc_user_) && force->pair) {    // (c); (b) needs no action
      int dcut = 0;
      auto *pc = (double *) force->pair->extract("cut_coul", dcut);
      const double cut = pc ? *pc : 0.0;
      long m[3];
      bool ok = cut > 0.0;
      for (int d = 0; ok && d < 3; ++d) {
        const double x = box[d] / cut;
        m[d] = std::lround(x);
        if (m[d] < 3 || std::fabs(x - (double) m[d]) > 1e-9 * (double) m[d]) ok = false;
      }
      int best[3] = {0, 0, 0};
      double wbest = 0.0;
      for (int Lc = 0; ok && Lc < 30; ++Lc) {
        const long div = 1L << Lc;
        int n[3];
        bool split = true;
        for (int d = 0; d < 3; ++d) {
          if (m[d] % div != 0 || m[d] / div < 3) split = false;
          n[d] = (int) (m[d] / div);
        }
        if (!split) break;    // larger Lc only divides further
        double wc;
        if (depth_of(n) == Lc && iso_multiple(n, wc) &&
            (wbest == 0.0 || std::fabs(std::log(wc / rc_user_)) < std::fabs(std::log(wbest / rc_user_)))) {
          wbest = wc;
          for (int d = 0; d < 3; ++d) best[d] = n[d];
        }
      }
      if (wbest > 0.0) {
        rc = wbest;
        if (me == 0)
          error->warning(FLERR,
                         "KSpace style rbdmk: box ({:.10g} {:.10g} {:.10g}) is not commensurate "
                         "with r_c={:g}; the residual pair cutoff {:.10g} identifies topology "
                         "nroot=({},{},{}), so r_c follows the box: r_c={:.10g}. Expected when "
                         "continuing an NPT trajectory from a restart/data file.",
                         box[0], box[1], box[2], rc_user_, cut, best[0], best[1], best[2], rc);
      }
    }
  }

  // ---- neutrality guard ----
  // qsum_qsq() computes qsum/qsqsum (and only WARNS on non-neutrality since the
  // base default warn_nonneutral==1); enforce our own hard threshold here.

  scale = 1.0;
  qqrd2e = force->qqrd2e;
  qsum_qsq();
  if (fabs(qsum) > 1.0e-4)
    error->all(FLERR, "KSpace style rbdmk requires a charge-neutral system (|qsum| < 1e-4), "
                      "net charge = {:.8g}",
               qsum);

  // ---- depth L from the tree formula (mirrors RbdmkTree::init_topology) ----
  // L = max(0, ceil((1/3) log2(N / (prod nroot * n_per_leaf)))).
  // nroot[d] = round(box[d]/rc); commensurability itself is enforced in setup()
  // when init_topology() runs (this pre-compute only needs the depth to size
  // the kernels and h_leaf, and matches init_topology's own arithmetic).

  long nroot_prod = 1;
  for (int d = 0; d < 3; ++d) {
    long ni = (long) std::lround(box[d] / rc);
    if (ni < 1) ni = 1;    // avoid a zero product; setup() reports the real error
    nroot_prod *= ni;
  }
  double ratio = (double) atom->natoms / ((double) nroot_prod * (double) n_per_leaf);
  if (ratio <= 1.0)
    L = 0;
  else {
    L = (int) std::ceil((1.0 / 3.0) * std::log2(ratio));
    if (L < 0) L = 0;
  }

  // ---- PSWF kernels + exposed splitting c and leaf halfwidth ----

  kernels.init(eps, rc, L);
  select_c = kernels.c;         // read by PairCoulRbdmk::init_style()
  h_leaf = kernels.h(L);        // == 2^-L * rc == tree.hL

  // ---- short-range residual polynomial tables (ESP recipe) ----
  // Depend only on eps and select_c (not on the cutoff), so they can be built
  // here; pair_coul_rbdmk's default "poly" mode evaluates them per neighbor.
  build_poly_tables();

  // ---- pair-consistency: residual cutoff must equal h_leaf ----
  // See the class comment: KSpace::init() runs before Pair::init_style()
  // (Force::init, src/force.cpp), but cut_coul is already set by
  // PairCoulRbdmk::settings() at input-parse time, so this extract is valid.

  if (force->pair == nullptr) error->all(FLERR, "KSpace style rbdmk requires a pair style");

  int dim = 0;
  auto *p_cut = (double *) force->pair->extract("cut_coul", dim);
  if (p_cut == nullptr)
    error->all(FLERR, "KSpace style rbdmk is incompatible with the pair style "
                      "(no cut_coul); use pair_style coul/rbdmk <h_leaf>");
  // Every rbdmk residual style, not just the one pointer PairHybrid::extract returns: with
  // several coul/rbdmk substyles (different type pairs) each owns a cut_coul and a list
  // cutoff, and all of them must follow the box. Dedup because pair_match() returns the
  // single match for any nsub when there is only one.
  std::vector<Pair *> rbdmk_pairs;
  for (int n = 1;; ++n) {    // ends at the first null or repeated match
    Pair *ps = force->pair_match("rbdmk", 0, n);
    if (ps == nullptr || std::find(rbdmk_pairs.begin(), rbdmk_pairs.end(), ps) != rbdmk_pairs.end())
      break;
    rbdmk_pairs.push_back(ps);
  }
  pair_cuts_.clear();
  for (Pair *ps : rbdmk_pairs) {
    int d2 = 0;
    auto *c = (double *) ps->extract("cut_coul", d2);
    if (c) pair_cuts_.push_back(c);
  }
  if (pair_cuts_.empty()) pair_cuts_.push_back(p_cut);
  // r_c tracking the box moves h_leaf off the pair_style value; the pairs follow it.
  if (rc != rc_user_)
    for (double *c : pair_cuts_) *c = h_leaf;
  double pair_cut = *p_cut;
  if (fabs(pair_cut - h_leaf) > 1.0e-9)
    error->all(FLERR,
               "KSpace style rbdmk: residual pair cutoff ({:.12g}) must equal the leaf "
               "halfwidth h_leaf ({:.12g}); set pair_style coul/rbdmk {:.12g}",
               pair_cut, h_leaf, h_leaf);

  // rRESPA with a box-size fix: fix_nh rescales k-space from pre_force_respa at the outer
  // level, after inner-level pair substyles have already used the previous box's h_leaf.
  if (box_size_fix_present() && utils::strmatch(update->integrate_style, "^respa"))
    error->all(FLERR, "KSpace style rbdmk: box-size changes (fix npt/nph/...) are not "
                      "supported with run_style respa; use run_style verlet");

  // ---- neighbour-list headroom for a growing box ----
  // Under a box-size fix h_leaf changes every step, but the pair's list cutoff is fixed
  // at init. The pair returns cut_coul*(1+margin) from init_one(), so the list covers any
  // h_leaf up to h_list_; setup_rescale() refuses to go past it rather than drop pairs.
  // Shrinking needs no headroom. No such fix -> margin 0 and the list is exactly as before.
  {
    const double margin = box_size_fix_present() ? npt_margin_ : 0.0;
    int nmargin = 0;
    for (Pair *ps : rbdmk_pairs) {
      int d2 = 0;
      auto *p_margin = (double *) ps->extract("cut_coul_margin", d2);
      if (p_margin) {
        *p_margin = margin;
        ++nmargin;
      }
    }
    if (nmargin == 0 && margin > 0.0)
      error->all(FLERR, "KSpace style rbdmk: a fix changes the box size, and the pair style "
                        "cannot widen its list cutoff (no cut_coul_margin); use pair_style "
                        "coul/rbdmk or lj/cut/coul/rbdmk");
    h_list_ = h_leaf * (1.0 + margin);
  }

  if (me == 0)
    utils::logmesg(lmp, "  RBDMK: eps={:g} r_c={:g} L={} h_leaf={:.8g} c={:.6g} pF={} p={}\n", eps,
                   rc, L, h_leaf, select_c, pF, p);
}

/* ----------------------------------------------------------------------
   Does any fix change the box SIZE (fix npt/nph/press/berendsen/box/relax/deform...)?
   Read from the fixes themselves: domain->box_change_size is only computed in
   Domain::init(), which runs after KSpace::init().
------------------------------------------------------------------------- */

bool RBDMK::box_size_fix_present() const
{
  for (const auto &fix : modify->get_fix_list())
    if (fix->box_change & Fix::BOX_CHANGE_SIZE) return true;
  return false;
}

/* ----------------------------------------------------------------------
   Leaf cells per rank -- the one geometric ratio the `auto` rule is a function of.

   RbdmkTreeGeom's leaf level is the FINEST NEAR level, nlev-1 = L-1, and it has
   nroot[d] << (L-1) cells per axis. That is the grid whose cells are injected, reduced to
   owners and scattered back, i.e. the object whose count per rank sets the tree's per-rank
   surface-to-volume ratio. NOT RbdmkTree::leaf_dims, which is nroot[d]*2^L -- one binary level
   finer -- and would silently report 8x too many leaves here.
------------------------------------------------------------------------- */

double RBDMK::tree_leaves_per_rank() const
{
  if (tree.L < 1) return 0.0;
  const int sh = tree.L - 1;
  const double ncells = (double) ((long long) (tree.nroot[0] << sh) * (tree.nroot[1] << sh) *
                                  (tree.nroot[2] << sh));
  return ncells / (double) nprocs;
}

/* ----------------------------------------------------------------------
   THE `auto` RESOLUTION RULE (M9). Pure: same inputs, same answer, on every rank.

   Its answer is AUTHORITATIVE EXACTLY ONCE: in the first setup() after the kspace_style
   command, which stores it in exch_resolved_ and never revises it. Later setup() calls still
   evaluate it, but only to report that the preference has moved (the frozen choice is kept) and
   to catch the one case where the frozen choice has become illegal. Anything other than
   EXCH_AUTO passes straight through -- an explicit `exchange tree` is still honoured on a
   geometry this rule would have declined, which is what makes the measurement A/Bs possible.

   ---- LEGALITY (three hard gates, none of them a performance judgement) ----

   * comm->layout != LAYOUT_UNIFORM. D3: the tree's send/recv symmetry rests on every rank
     computing every OTHER rank's producer region from (procgrid, excursion) alone, which a
     load-balanced brick invalidates silently rather than loudly. `exchange tree` ERRORS on
     this; `auto` must instead fall back, because a `balance` command in an input deck is not
     a user mistake.
   * tree.L < 1. n_per_leaf >= natoms drives the depth formula to L = 0: there are no near
     levels, the near field is legitimately empty and both backends do nothing [F13]. The
     legacy path is the cheaper way to do nothing (no treegeom, no schedule, no channels), and
     leaves-per-rank is undefined there anyway.
   * nprocs == 1. Two reasons, and the SECOND alone decides it. (a) At one rank the tree was a
     PREVIOUSLY MEASURED 1.34x slowdown -- it self-schedules rather than short-circuiting,
     which is the developer/oracle mode its floor is measured in, and 97% of that cost was the
     serial inject/eval kernels, not MPI [task-9 fix round, §9]. THAT NUMBER HAS NOT BEEN
     RE-MEASURED SINCE THE KERNEL PROGRAM AND MAY HAVE THE WRONG SIGN [I11, 2026-08-13]: the
     vectorization task sped up the two kernels that were 97% of the 1.34x by 1.98x and 3.10x,
     and np=1 Kspace went 141.3 -> 82.0 (gcc) -> 41.5 (icpx) against the archived legacy 104.7.
     So (a) is a stale ordering claim, not a live one, and the decision now rests entirely on
     (b). Re-measuring it is a minutes-long job (Task 10 cell D) and it does not change a
     default: whichever way it comes out, (b) still pins nprocs == 1 to the legacy backend.
     (b) Every serial gate in
     test/rbdmk -- and every 1-rank `auto` reference in run_boxlo.sh, run_tree_dyn.sh and
     run_g4.sh -- is a bit-identity baseline that must not move under a default change.

   ---- THE PERFORMANCE RULE: leaves per rank <= kAutoTreeMaxLeavesPerRank ----

   The campaign was read for "which single quantity orders the measured auto/tree ratios", not
   for "how do I special-case the one cell that lost". Leaves per rank is that quantity, and it
   orders them across three different boxes and an 8x range in atom count. `auto/tree` below is
   Kspace ms/step, MAX over ranks, median of 5 interleaved passes; > 1 means the tree is faster.
   Sources: 2026-08-09-leafopt-results.md §7.3 (L=80 strong, sweep A), §7.5 (weak, sweep B),
   §7.6 / Q17 (L=160, sweep C).

   "SHIPPING binary" IS WHAT THIS USED TO SAY AND IT IS NOW LITERALLY FALSE [I11, 2026-08-13].
   The table was taken on the pre-vectorization gcc-class binary. Production is icpx with the
   locked flag set, and the two near-field kernels this table's tree column is dominated by are
   1.98x and 3.10x faster than they were when it was measured -- which moves the tree side of
   every ratio and therefore the crossover itself. The threshold's EVIDENCE BASE IS
   INVALIDATED; the threshold's VALUE is unchanged because nothing re-derived it. This is a
   performance risk only -- both arms compute the same estimator and both are gated for
   identity -- but the caveat block below lists depth, box and rank grid and does not mention
   this, which is the omission that matters most.

     leaves/rank | live auto/tree                  | frozen auto/tree          | where
     ------------+---------------------------------+---------------------------+-----------------
        42.67    | 0.899  <-- TREE LOSES, separated| 0.974                     | L=160 np=96
        21.33    | 1.130  (clouds OVERLAP)         | 0.938                     | L=160 np=192
        16.00    | 1.064                           | 0.902                     | L=80  np=32
        10.67    | 1.529                           | 1.027                     | L=160 np=384
         8.00    | 1.292                           | 0.971                     | L=80  np=64
         5.33    | 1.608 1.690 1.783 1.487 1.768 1.388 | 1.148 1.334 1.227 ... | A/B/C, three boxes
         2.67    | 2.221                           | 1.188                     | L=80  np=192
         1.78    | 2.600                           | 1.486                     | L=80  np=288
         1.33    | 2.549                           | 1.028                     | L=80  np=384
         0.89    | 2.694                           | 1.414                     | L=80  np=576
         0.67    | 1.825                           | 0.977                     | L=80  np=768

   The live column is monotone in leaves/rank over the whole measured range apart from
   near-ties, and it crosses 1.0 between 21.33 and 42.67. The phase-1 single-node A/B extends
   the SAME curve down the other side, which is how we know the crossing is a law and not the
   one campaign cell that happened to lose [test/rbdmk/lammps/log.scale.{live,frozen}.{auto,
   tree}.*, 5 reps each, all clouds separated below np=96]:

     leaves/rank |  512   64    32    18.96   16     8      5.33
     live        | 0.742 0.802 0.870  0.932  0.986  1.241  1.445
     frozen      | 0.745 0.809 0.844  0.920  0.900  0.971  0.966

   Those are the PRE-leaf-opt binary (the tree is ~8% better after it: 0.986 -> 1.064 at 16,
   1.241 -> 1.292 at 8, 1.445 -> 1.608 at 5.33), and they cross 1.0 between 16 and 8 leaves per
   rank. Cross-check the two tables against each other: interpolating the phase-1 live curve to
   42.67 leaves/rank gives ~0.83-0.85, plus the ~8% leaf-opt gain gives ~0.90 -- and the L=160
   np=96 cell, a DIFFERENT box with 8x the atoms and 8x the leaves, measures 0.899. The "L=160
   np=96 exception" is therefore not an exception at all; it is the only campaign cell that was
   sampled above the crossover, and the low-rank half of the same curve was already on disk.

   WHY 12, AND WHY NOT 16. The threshold is placed in the measured GAP, not on a measured
   point: 10.67 is the largest leaves/rank at which the tree wins live (1.529) AND is not
   slower frozen (1.027), and 16 is the smallest at which it is marginal live (1.064) and
   clearly slower frozen (0.902). Anything in (10.67, 16) is equally consistent with the data;
   12 is inside it. Choosing 16 instead would buy +6% live and cost -11% frozen at that one
   point, which is not a trade the data supports taking by default. `frozen` (velocities
   exactly zero) is not a physical run -- it is the control that isolates the excursion term --
   so `live` is the condition the default optimizes and `frozen` is the one it must not badly
   regress.

   AND `auto` IS NOW A NUMERICAL-PATH SELECTOR AS WELL AS A TRANSPORT SELECTOR [I10,
   2026-08-13]. Before this branch both arms ran the same scalar near-field kernels, so
   crossing this threshold changed only how bytes moved. After it, the tree arm runs the
   vectorized kernels (rbdmk_vec_mode() is referenced only from compute_near_tree) and the
   adaptive arm does not -- so a user who crosses the threshold by changing rank count or box
   size, with no keyword change, silently switches near-field kernel implementation and sees
   forces move at the ~1e-7 FP32 level. Bounded, gated (run_g4.sh's TREE floor, run_mdreplay.sh
   at the FP32 class, the 200-step SHAKE mdreg cell) and not an error -- but it is a
   reproducibility surprise and it belongs next to the threshold rather than in a report.

   WHAT THIS RULE IS NOT CALIBRATED ON, stated so the next person does not over-trust it:
   every campaign cell is L=1 (a single near level; the upward/lateral/downward passes are
   gated but not exercised), the boxes are SPC/E water at 51k-411k atoms, the rank grids
   are all LAMMPS' own factorization -- §16D's forced-grid sweep never ran -- and, as above,
   the whole table predates the kernel program. For L >= 2 the rule
   is an extrapolation, and a conservative one: the legacy backend degrades WORSE with depth
   (its coarse levels fall back to a whole-grid reduce, which is O(grid)) while the tree is
   O(surface) at every level by construction, so if the extrapolation is wrong it is wrong in
   the direction of under-using the tree.
------------------------------------------------------------------------- */

int RBDMK::resolve_exchange_mode() const
{
  if (exch_mode != EXCH_AUTO) return exch_mode;
  // HALO BACKEND DISABLED FOR `auto` (2026-09-13, owner request). The three guards below are
  // VALIDITY guards, not a performance choice: the tree backend cannot run serially (needs a
  // multi-rank brick), does nothing when there is no near level, and errors on a non-uniform
  // (load-balanced) layout -- in each of those cases `auto` must still fall back to the legacy
  // adaptive/halo path. What was removed is the fourth, PERFORMANCE test
  // (tree_leaves_per_rank() > kAutoTreeMaxLeavesPerRank -> ADAPTIVE): the halo backend is no
  // longer selected for being cheaper at low ranks/large leaves. Tree is correctness-equivalent
  // (step-0 PE/Ecoul/Elong identical to the halo backend to all printed digits, verified on
  // pm L=160 np=16 2026-09-13), so `auto` now uses the tree everywhere it is VALID. Explicit
  // `exchange adaptive`/`halo` remain spellable as A/B controls; only auto-selection changed.
  if (nprocs == 1) return EXCH_ADAPTIVE;
  if (tree.L < 1) return EXCH_ADAPTIVE;
  if (comm->layout != Comm::LAYOUT_UNIFORM) return EXCH_ADAPTIVE;
  return EXCH_TREE;
}

/* ----------------------------------------------------------------------
   called before each run: build the static topology / mode sets
------------------------------------------------------------------------- */

void RBDMK::setup()
{
  // ---- DYNAMIC BOXES: the pre-2026-09-23 rationale (refused), kept for the record -------
  //
  // TWO independent reasons, either of which is sufficient:
  //
  //   1. THERE IS NO VIRIAL. compute() computes none, writes none, and errors on any nonzero
  //      vflag (see the guard there). A barostat integrates the box from the pressure, so
  //      running one against a k-space style with no virial is not "slightly wrong", it is
  //      driving the box from a pressure that is missing its entire long-range term.
  //   2. THE GEOMETRY IS REBUILT, NOT EVOLVED. Every box-derived quantity here -- `volume`,
  //      the far-field mode set and its k = 2*pi*m/box, the tree's nroot/L/hL/leaf_dims, the
  //      per-level schedules -- is captured in THIS function. The box-changing fixes call
  //      KSpace::setup() themselves on every step they move the box (fix_nh.cpp:963-964,1087;
  //      fix_deform.cpp:873,879,906; fix_box_relax.cpp:573; fix_press_berendsen.cpp:343;
  //      fix_press_langevin.cpp:516), so those quantities would NOT go stale -- they would be
  //      DISCARDED AND REBUILT once per timestep, which is worse and quieter. A rebuilt far
  //      mode set changes which modes exist mid-trajectory; a rebuilt tree re-bins boundary
  //      atoms; init_topology() itself would abort the moment box[d]/rc left the integers.
  //      None of that is a supported trajectory.
  //
  // WHY THIS PREDICATE AND NOT `domain->box_change`. `box_change` is the OR of three things
  // (domain.cpp:176-177), and the third is box_change_DOMAIN -- "a fix moves the SUBDOMAIN
  // cuts", which is `fix balance` (fix_balance.cpp:47, BOX_CHANGE_DOMAIN only). A moving
  // decomposition with a FIXED box is explicitly supported here: `run / balance / run` is one
  // trajectory, the resolution-freeze block below exists precisely to make it safe, and
  // in.reflip gates it. Refusing on plain `box_change` would break that supported workflow.
  // The predicate below is exactly "the BOX's size or shape moves":
  //   box_change_size  <- any fix asserting BOX_CHANGE_X|Y|Z   (fix.h:47, domain.cpp:152)
  //                       => fix npt/nph (fix_nh.cpp:561-576), fix deform (fix_deform.cpp:
  //                       255-260), fix box/relax, fix press/berendsen, fix press/langevin
  //   box_change_shape <- BOX_CHANGE_YZ|XZ|XY -- triclinic drivers, also refused at init()
  //   deform_flag      <- "a fix deform exists" (domain.cpp:181-186), belt-and-braces: it is
  //                       set by style name, so a fix deform whose dimflags are all off (or a
  //                       future variant that sets its box_change bits differently) is still
  //                       caught by name rather than by inference.
  //
  // NOT the `change_box` COMMAND. That sets no fix flag -- it edits the box between runs and
  // calls setup() once (domain.cpp:532) -- so it passes this guard, which is correct and is
  // what in.boxchange exercises.
  //
  // WHY setup() AND NOT init(). domain->box_change_* is computed in Domain::init(), which
  // LAMMPS::init() runs AFTER Force::init() -> KSpace::init() (lammps.cpp:979-981). Read in
  // RBDMK::init() the flags are last run's values -- zero on the first `run`, i.e. a guard
  // that cannot fire on the only run that matters. setup() is called from Verlet::setup()
  // (verlet.cpp:151) after LAMMPS::init() has completed, so the flags are live here.
  //
  // RELATION TO THE vflag GUARD IN compute(). This one fires EARLIER and names the actual
  // problem; that one stays as the backstop and does NOT lose coverage, because the two cover
  // different sets: a barostat is caught here, whereas an ordinary NVE/NVT run that merely
  // PRINTS pressure (default `thermo_style one` does) changes no box, passes this guard, and
  // is caught only there. red_boxchange.sh asserts both halves.
// 2026-09-23 (NPT): box SIZE changes are now supported, isotropically only -- see
  // setup_rescale(). Reason 1 above is gone (compute() tallies the virial) and reason 2 is
  // answered by NOT rebuilding: after the first full setup() of a run, a box-size fix's
  // per-step setup() calls take the rescale path, which keeps the fractional topology and
  // scales the lengths. Shape changes (triclinic drivers) and fix deform stay refused.
  //
  // `near exact` (ruling C2): the per-level FFT grids are built for ONE box and have no rescale
  // path, so every box-changing fix is refused by name -- HERE, before the setup_rescale() early
  // return below, so a rescale can never reach stale grids.
  if (near_exact_ && (box_size_fix_present() || domain->deform_flag || domain->box_change_shape))
    error->all(FLERR, "kspace_style rbdmk 'near exact': the FFT grids are built for one box; "
                      "NPT/NPH, fix deform and box changes are not supported in this version");
  if (setup_full_done_ && domain->box_change_size && !domain->box_change_shape &&
      !domain->deform_flag) {
    setup_rescale();
    return;
  }
#ifndef RBDMK_RED_BOXCHANGE_NOGUARD
  if (domain->box_change_shape || domain->deform_flag)
    error->all(FLERR,
               "KSpace style rbdmk supports box SIZE changes only as an isotropic rescale "
               "(fix npt/nph iso, fix press/berendsen iso, ...): it is incompatible with fix "
               "deform and with any fix that changes the box SHAPE (tilt factors). The "
               "k-space topology is fixed in fractional coordinates and can follow a uniform "
               "scaling of the box, not a deformation of it.");
#endif

  // volume from the (orthorhombic) box
  box[0] = domain->prd[0];
  box[1] = domain->prd[1];
  box[2] = domain->prd[2];
  volume = box[0] * box[1] * box[2];

  // Build the periodic tree topology. init_topology() throws std::exception on
  // non-commensurate box (box[d]/rc not integer) or nroot[d] < 3; wrap it.
  try {
    tree.init_topology(box, rc, (int) atom->natoms, n_per_leaf);
  } catch (std::exception &e) {
    error->all(FLERR, "KSpace style rbdmk topology error: {} [box {:.10g} {:.10g} {:.10g}, r_c "
                      "{:.10g}]. If this box was left by an NPT run (restart/data file), rbdmk "
                      "identifies the topology from the residual pair cutoff: after read_restart "
                      "do not re-issue pair_style (the restart carries the rescaled cutoff), or "
                      "give pair_style the rescaled h_leaf = box/(nroot*2^L).",
               e.what(), box[0], box[1], box[2], rc);
  }

  // ---- RESOLVE `exchange auto`: ONCE PER kspace_style, NOT once per setup() (M9) --------
  // Here and nowhere else, because this is the first point at which every input to the rule
  // exists (tree.L needs init_topology above) and it is still before ANY of the geometry the
  // decision selects has been built. From this line on, the near field reads exch_resolved_.
  //
  // WHY THE STICKY FLAG, AND WHY "once per setup()" WOULD HAVE BEEN THE WRONG FREEZE.
  // setup() runs at the start of EVERY `run` command, and successive `run` commands continue
  // ONE trajectory: `run 100 / balance ... / run 100` is not two trajectories, it is one with a
  // decomposition change in the middle. Re-resolving here would therefore be exactly the
  // mid-trajectory backend flip the freeze exists to prevent -- the two backends bin
  // cell-boundary atoms differently at certain binades (D1/D2, both correctly in their own
  // index frame; measured cost of a flip, 1.98e-3 force RMS rel) -- just at a `run`-command
  // cadence instead of a step cadence. The hazard is the flip, not its period. So the FIRST
  // resolution stands for the life of this kspace_style; a new `kspace_style` command builds a
  // new RBDMK object and starts a new trajectory's worth of decisions with it.
  //
  // Every later setup() still RE-CHECKS, and the two failure modes are not the same:
  //   * the frozen choice is now ILLEGAL (tree on a decomposition that stopped being uniform).
  //     Not a preference question -- the tree's schedules would address slabs that no longer
  //     exist -- so it is a collective ERROR, the same class as the per-step detector in
  //     exchange_for_step().
  //   * the frozen choice is still legal but the rule would now pick the other one. KEPT, and
  //     said out loud. Keeping it is the safe direction: it costs at most performance, whereas
  //     switching costs trajectory continuity.
  {
#ifdef RBDMK_RED_AUTO_RERESOLVE
    // RED for the STICKY flag itself, and the only one of the three whose symptom is SILENCE.
    // Pretending every setup() is the first restores the behaviour "resolve once per setup()"
    // -- which satisfies the letter of "freeze the resolution" and still lets the backend flip
    // between two `run` commands of ONE trajectory. Nothing errors under this injection; the
    // evidence is that the log carries a SECOND resolution decision. in.reflip mode B then
    // switches ADAPTIVE -> TREE and mode A switches TREE -> ADAPTIVE, both mid-trajectory,
    // both silently. red_auto.sh requires exactly that to happen here and not to happen in the
    // shipping binary.
    exch_resolved_valid_ = false;
#endif
    const int fresh = resolve_exchange_mode();
    if (!exch_resolved_valid_) {
      exch_resolved_ = fresh;
      exch_resolved_valid_ = true;
      if (me == 0 && exch_mode == EXCH_AUTO) {
        // Say what was chosen AND the number it was chosen on. A default that changes which
        // backend a user's run uses must not be silent about having done so, and "leaves/rank"
        // is the whole rule -- a reader can check the decision without reading this source.
        if (tree.L < 1)
          utils::logmesg(lmp, "  RBDMK 'exchange auto' -> ADAPTIVE (legacy halo/reduce): L=0, "
                              "the near field has no levels for the tree backend to "
                              "distribute\n");
        // NO NUMBER IN THIS LINE [I11, 2026-08-13]. It used to read "a measured 1.34x
        // overhead there", which is a stale figure this very branch invalidated -- and unlike
        // the comment above, this string is printed into EVERY serial `exchange auto` user's
        // log. A user-facing performance number that the code's own authors know may have the
        // wrong sign is worse than no number, so the line now states the REASON the choice is
        // pinned (bit-identity of every serial baseline), which is true and permanent.
        else if (nprocs == 1)
          utils::logmesg(lmp, "  RBDMK 'exchange auto' -> ADAPTIVE (legacy halo/reduce): one "
                              "rank (the serial baselines every gate compares against are "
                              "pinned to this backend)\n");
        else if (comm->layout != Comm::LAYOUT_UNIFORM)
          utils::logmesg(lmp, "  RBDMK 'exchange auto' -> ADAPTIVE (legacy halo/reduce): the "
                              "brick decomposition is NON-UNIFORM, which the tree's leaf "
                              "schedules cannot address\n");
        else
          utils::logmesg(lmp,
                         "  RBDMK 'exchange auto' -> {}: {:.2f} leaf cells per rank ({} leaves "
                         "/ {} ranks); halo backend DISABLED for auto (2026-09-13), tree used "
                         "wherever valid (multi-rank, uniform brick, >=1 near level)\n",
                         exch_resolved_ == EXCH_TREE ? "TREE" : "ADAPTIVE (legacy halo/reduce)",
                         tree_leaves_per_rank(),
                         (long long) (tree_leaves_per_rank() * (double) nprocs + 0.5), nprocs);
      }
    } else {
      // COLLECTIVE: comm->layout is globally identical, so every rank takes the same branch.
      // ONLY for `exchange auto`. Under an explicit `exchange tree` the user pinned the
      // backend themselves, nothing was "resolved", and this message's advice ("pin the
      // backend with 'exchange adaptive'") would be answering a question they did not ask.
      // That case falls through to the EXCH_TREE branch's own guard below, which states the
      // actual precondition and is the accurate message for a pinned tree.
      if (exch_mode == EXCH_AUTO && exch_resolved_ == EXCH_TREE &&
          comm->layout != Comm::LAYOUT_UNIFORM)
        error->all(FLERR,
                   "kspace_style rbdmk: the decomposition became NON-UNIFORM between `run` "
                   "commands (step {}), and the near-field backend resolved for this "
                   "kspace_style is the tree, whose leaf schedules derive every rank's producer "
                   "region from procgrid alone. The resolution is frozen for the life of the "
                   "kspace_style on purpose -- successive `run` commands continue ONE "
                   "trajectory, and the tree and legacy backends bin atoms sitting exactly on a "
                   "leaf-cell boundary differently (both correctly, in their own index frames), "
                   "so quietly switching here would move those atoms' forces discontinuously "
                   "mid-trajectory. Put the balance/processors command before the FIRST `run`, "
                   "or pin the backend with 'exchange adaptive'.",
                   (long) update->ntimestep);
      if (fresh != exch_resolved_ && me == 0) {
        auto nm = [](int m) { return m == EXCH_TREE ? "TREE" : "ADAPTIVE (legacy halo/reduce)"; };
        utils::logmesg(lmp,
                       "  RBDMK 'exchange auto': the resolution rule would now choose {} "
                       "({:.2f} leaf cells per rank, threshold {:.2f}), but this kspace_style "
                       "already resolved to {} and KEEPS it -- successive `run` commands are one "
                       "trajectory and the two backends are not interchangeable within one. "
                       "Re-issuing `kspace_style` re-resolves, but do that only when you are "
                       "STARTING A NEW TRAJECTORY: between two runs of one trajectory it "
                       "reintroduces exactly the leaf-face force discontinuity this freeze "
                       "exists to prevent.\n",
                       nm(fresh), tree_leaves_per_rank(), kAutoTreeMaxLeavesPerRank,
                       nm(exch_resolved_));
      }
    }
    // THE PER-STEP DETECTOR'S BASELINE: the backend this run starts on. Re-taken at every
    // setup() even though it can only ever equal exch_resolved_ -- that is the point. The
    // detector asks "has the backend been re-decided under the running trajectory", which is a
    // question about code, not about the decomposition, and it is the only per-step question
    // here that has an invariant answer.
    //
    // THE LIMIT OF THAT COVERAGE, so a reader does not overclaim it. Because the pin is re-taken
    // HERE, the detector can only see a re-resolution that happens OUTSIDE setup() -- a stray
    // per-step reassignment of exch_resolved_, which is the defect class it is for. A
    // re-resolution occurring INSIDE a setup() call is masked by this very line and is caught
    // only by red_auto.sh's log-counting control (-DRBDMK_RED_AUTO_RERESOLVE), not at runtime.
    // The sticky flag above is what actually prevents that case; this pin does not.
    //
    // How often setup() can re-run therefore matters, and THE ANSWER IS "MORE OFTEN THAN THE
    // INTEGRATOR CALL SITES SUGGEST" [corrected 2026-08-15; the previous text asserted the
    // opposite and was wrong].
    //
    // The integrator call sites are the setup()/setup_minimal() of Verlet, Respa and Min
    // (verlet.cpp:151,213; respa.cpp:435,504; min.cpp:311,393), i.e. once per `run`. It is
    // TRUE that verlet.cpp's per-step box_change branch (:278) refreshes only the domain and
    // comm and leaves KSpace alone. It is FALSE to conclude from that that KSpace::setup() is
    // not re-called per step under a barostat: the BOX-CHANGING FIXES CALL IT THEMSELVES, and
    // they do so every step they move the box --
    //
    //   fix_nh.cpp:963-964      FixNH::nve_x wrapper: `remap(); if (kspace_flag)
    //                           force->kspace->setup();` -- fix npt / nph, EVERY step
    //   fix_nh.cpp:1087         the same for RESPA (FixNH::pre_force_respa)
    //   fix_deform.cpp:906      FixDeform::update_box(), "redo KSpace coeffs since box changed"
    //   fix_deform.cpp:873,879  the RESPA paths of the same
    //   fix_box_relax.cpp:573   during minimization
    //   fix_press_berendsen.cpp:343, fix_press_langevin.cpp:516
    //   domain.cpp:532          the `change_box` COMMAND (between runs, not per step)
    //
    // So under a barostat this function -- and with it tree.init_topology(), far.init() and the
    // whole mode-set/schedule rebuild -- runs once per timestep. That is not a staleness
    // problem (nothing is left stale), it is a CONTINUITY problem: the geometry would be
    // rebuilt from scratch rather than evolved, and the resolution freeze above is one of
    // several pieces of state that a per-step setup() is not designed for. The box-changing
    // fixes are therefore REFUSED outright at the top of this function; see that guard for the
    // full reasoning and for why `fix balance` (BOX_CHANGE_DOMAIN, no geometry change) is
    // deliberately NOT refused. What reaches this line is a box that is fixed for the run.
    //
    // Mid-trajectory re-entry is still possible through setup_minimal() (rerun, fix sgcmc,
    // MDI, PRD) and through `change_box` between two `run` commands (in.boxchange covers the
    // latter), and the sticky flag covers those.
    exch_resolved_pin_ = exch_resolved_;
    // The rule's answer as of this setup(). Production reads it nowhere; it exists so that
    // -DRBDMK_RED_SNAPSHOT_DETECTOR can restore the detector's ORIGINAL (defective) comparison
    // in two lines and prove in.reflip's mode-C gate is not vacuous. See that injection in
    // exchange_for_step(), and the Task-4 LatSrc::shift precedent for the pattern.
    exch_rule_snapshot_ = fresh;
  }
  // Far/near mode sets (static; per-step sampling+accumulation is Task 16).
  //
  // NPT continuation (r_c tracking the box, see init()): the tables are built at the
  // kspace_style geometry (nroot*rc_user_) and RESCALED to this box, never init()'d here.
  // A fresh init() at a rescaled h0 re-applies the membership cuts to roundoff-perturbed
  // arguments and does flip boundary modes (test_npt_rescale: 3574 vs 3562 near modes at
  // s=1.0123), which would change the mode set -- and with it which modes a given step's
  // seed draws -- between two `run` commands of one trajectory.
  if (rc != rc_user_) {
    RbdmkKernels Ku = kernels;
    Ku.h0 = rc_user_;
    double bu[3];
    for (int d = 0; d < 3; ++d) bu[d] = tree.nroot[d] * rc_user_;
    far.init(bu, Ku);
    near.init(Ku);
    far.rescale(box, rc / rc_user_);
    near.rescale(rc / rc_user_);
  } else {
    far.init(box, kernels);
    near.init(kernels);
  }

  if (me == 0)
    utils::logmesg(lmp,
                   "  RBDMK topology: nroot=({},{},{}) L={} hL={:.8g} leaf_dims=({},{},{}) "
                   "far_modes={} near_modes(half)={}\n",
                   tree.nroot[0], tree.nroot[1], tree.nroot[2], tree.L, tree.hL, tree.leaf_dims[0],
                   tree.leaf_dims[1], tree.leaf_dims[2], (long) far.active().size(),
                   (long) near.half().size());

  // The far channel's precision, kernel path and transcendental backend, printed
  // because none of the three is visible from the input script and all three move
  // the numbers. `sincos` in particular differs between a gcc and an icpx build of
  // the SAME source (libmvec vs SVML), and rbebench-report.md §2 is a whole section
  // about a campaign that nearly quoted a 3.25x-handicapped baseline because a
  // build-flag-dependent lane width was assumed instead of read.
  // The kernel path and the sincos backend are reported ONLY when the FP32 pair is
  // the one being called. In an ORACLE build the far channel runs
  // RbdmkFar::accumulate, which uses neither -- printing "kernels=avx512-x16
  // sincos=libmvec-x16" there would name two things this run does not execute, and
  // a banner that describes code it is not running is worse than no banner.
  if (me == 0) {
    if (RBDMK_FAR_IS_FP32)
      utils::logmesg(lmp, "  RBDMK far channel: FP32 (production) kernels={} sincos={}\n",
                     RbdmkFar::vec_mode() >= 2 ? "avx512-x16" : "portable",
                     rbdmk_far_sincos_name());
    else
      utils::logmesg(lmp, "  RBDMK far channel: FP64 (ORACLE build; -DRBDMK_FAR_FP64_ORACLE) "
                          "kernels=fp64-x8 sincos=rbdmk_sincos\n");
  }

  // ---- near-field exchange policy, reported because it is not obvious from the input ----
  // Which levels can use the face-neighbour halo depends on the decomposition, and the
  // fallback is a silent factor in both cost and communication volume. A run should say what
  // it actually did rather than leave it to be inferred.
  // EXCH_TREE is excluded: it has no per-level halo/reduce choice to report and no whole-grid
  // reduce to price -- its communication is O(surface) at every level by construction. Running
  // this preflight for it would not merely print something meaningless, it could ERROR OUT on
  // the whole-grid-reduce size guard for a geometry the tree handles fine.
  if (nprocs > 1 && exch_resolved_ != EXCH_IMAGES && exch_resolved_ != EXCH_TREE) {
    double ext[3], extmin[3];
    for (int d = 0; d < 3; ++d) ext[d] = domain->subhi[d] - domain->sublo[d];
    MPI_Allreduce(ext, extmin, 3, MPI_DOUBLE, MPI_MIN, world);
    const double min_ext = std::min(extmin[0], std::min(extmin[1], extmin[2]));
    std::string policy;
    const long pmax = std::max((long) p, (long) hbatch_.size());
    for (int l = 0; l < tree.L; ++l) {
      // The halo is complete at every level now (k hops), so what a reader needs is the REACH
      // -- how many rank hops the exchange spans, which is what its cost scales with. Reported
      // at zero excursion; the per-step report below gives the live figure once atoms move.
      const bool halo = (exch_resolved_ != EXCH_ALLREDUCE);
      const int khop = (int) std::ceil(2.0 * tree.h(l) / min_ext - 1e-9);
      policy += (l ? " " : "");
      policy += halo ? fmt::format("l{}=halo({} hop{})", l, khop < 1 ? 1 : khop,
                                   khop > 1 ? "s" : "")
                     : fmt::format("l{}=reduce", l);
      // The reduce policy is O(grid), which is why it is only meant for coarse levels. Priced
      // HERE, collectively, before a run rather than as an out-of-memory in the middle of one:
      // a fine level of a deep tree reaching it would ask for gigabytes per rank.
      if (!halo) {
        const double gb = (double) tree.level_dims(l, 0) * tree.level_dims(l, 1) *
                          tree.level_dims(l, 2) * 2.0 * (double) pmax * 8.0 / 1e9;
        if (gb > 2.0)
          error->all(FLERR,
                     "kspace_style rbdmk: level {} would fall back to a whole-grid reduce of "
                     "{:.1f} GB per rank ({} boxes x {} modes). That policy is for the coarse "
                     "levels; a fine level reaching it means the subdomains are too small for "
                     "a face-neighbour exchange there (need {:.4g}, narrowest is {:.4g}). Use "
                     "fewer ranks or a smaller r_c.",
                     l, gb,
                     (long) tree.level_dims(l, 0) * tree.level_dims(l, 1) * tree.level_dims(l, 2),
                     pmax, 2.0 * tree.h(l), min_ext);
      }
    }
    if (me == 0)
      utils::logmesg(lmp,
                     "  RBDMK near-field exchange: procgrid=({},{},{}) narrowest subdomain "
                     "{:.4g}, per level [{}]\n",
                     comm->procgrid[0], comm->procgrid[1], comm->procgrid[2], min_ext, policy);
  }

  stray_reported_ = false;    // one report per run
  tree_exc_reported_ = false;

  // ---- deterministic head: built ONCE, the mode set is position independent ----
  hbatch_.clear();
  if (head_n >= 0) {
    near.head_batch(head_n, hbatch_);
    const long nH = (long) hbatch_.size();
    const long nM = (long) near.half().size();
    if (nH == 0)
      error->all(FLERR, "kspace_style rbdmk: head n selects no modes");
    if (nH == nM) {
      // The head swallowed M_D+: the near field is fully deterministic and there is
      // nothing left to sample. Legal, and the only case where p == 0 is meaningful.
      if (me == 0)
        utils::logmesg(lmp, "  RBDMK head: n={} covers all {} near modes -- near field is "
                            "EXACT, tail batch p={} unused\n", head_n, nM, p);
    } else {
      if (p <= 0)
        error->all(FLERR, "kspace_style rbdmk: p must be positive unless the head covers "
                          "the whole near-field mode set");
      // Report the tail's probability mass: it is what the 1/pi' renormalisation
      // divides by, so a vanishing mass is the signature of a head chosen so large
      // that the tail is numerically irrelevant (use a fully exact head instead).
      double mass = 0.0;
      for (const auto &nm : near.half()) {
        const int mm = std::max(std::abs(nm.m[0]), std::max(std::abs(nm.m[1]), std::abs(nm.m[2])));
        if (mm > head_n) mass += nm.pi_pair;
      }
      if (me == 0)
        utils::logmesg(lmp, "  RBDMK head: n={} |H|={} ({:.1f}% of {}) exact per step; "
                            "tail p={} sampled, tail pi mass={:.4g}\n",
                       head_n, nH, 100.0 * (double) nH / (double) nM, nM, p, mass);
    }
  }
  // THE TAIL-CHANNEL PREDICATE, evaluated once, right where the two facts it
  // depends on are both in hand. See rbdmk.h at `tail_active_` for why neither
  // `p > 0` nor a per-step `!nbatch.empty()` can stand in for it.
  tail_active_ = (p > 0) && !near_exact_ &&
      !(head_n >= 0 && (long) hbatch_.size() == (long) near.half().size());

  // ---- `near exact`: one FFT grid channel per near level (hybrid DMK Phase 1) ----------
  // Built here, after near.init() and the tree topology it reads. hbatch_ is empty (head is
  // refused with near exact) and compute() draws no tail batch, so the head/tail evaluators
  // and their twist tables are never touched. The far field is unchanged.
  grid_.clear();
  if (near_exact_) {
    std::string ng;
    // FFTW planning, allocation and MPI schedule checks may fail on one rank.
    // error->one aborts the communicator without waiting for peers that may
    // already be inside the grid's setup collectives.
    try {
      for (int l = 0; l < tree.L; ++l) {
        grid_.emplace_back(new RbdmkGridProd);
        grid_.back()->setup(world, tree, near, l, grid_w_, grid_sigma_);
        // sigma: the ACTUAL oversampling n/(2r+1) the kernel is built for (final review Minor 2);
        // it exceeds sigma_req by the smooth-size round-up, and at large eps by the n >= nloc rule.
        ng += fmt::format("{}l{}:{}^3 sigma {:.3f} ({} boxes)", l ? " " : "", l,
                          grid_.back()->grid().geom().n, grid_.back()->grid().sigma(), grid_.back()->grid().nbox());
      }
    } catch (const std::exception &e) {
      error->one(FLERR, "kspace_style rbdmk 'near exact': {}", e.what());
    }
    for (int d = 0; d < 3; ++d) grid_box_[d] = domain->prd[d];
    if (me == 0)
      utils::logmesg(lmp,
                     "  RBDMK near field: EXACT MPI box-owner grid channel, w={} sigma_req {:.3f}, n_g per level = "
                     "[{}], {}{}{}\n",
                     grid_w_, grid_sigma_, tree.L ? ng : std::string("no near levels (L=0)"),
                     RBDMK_GRID_IS_FP32 ? "FP32" : "FP64 (ORACLE build; -DRBDMK_GRID_FP64_ORACLE)",
                     tree.L ? fmt::format(", |M_D+|={} per level", (long) near.half().size())
                            : std::string(""),
                     p > 0 ? fmt::format(", tail batch p={} unused", p) : std::string(""));
  }

  // ---- §17 instrumentation switch, read ONCE -------------------------------
  // getenv in setup() rather than in compute(): a per-step getenv is a libc call on the hot
  // path for a diagnostic nobody has switched on, and the answer cannot change mid-run.
  // Accepts anything but "0"/"" so that RBDMK_TREE_STATS=1 and =yes both work.
  //
  // MOVED HERE, ahead of the tree near-field block below (it used to run
  // AFTER it). init_tree_channels() -- called from that block -- wires
  // `tree_stats_` into leaftrans_/treecomm_tail_/treecomm_head_ via
  // set_stats(); with the OLD order, the very first `run` command of a
  // process saw init_tree_channels() wire in tree_stats_'s untouched
  // default (`false`) before this block ever read the env var, silently
  // disabling every D11 classification site and the §19 census for that
  // run's whole first epoch. Reading the env var FIRST removes the bug at
  // its root instead of patching around it with a second, redundant
  // set_stats() call after the fact. Both places this exact ordering bug was
  // found and fixed are recorded in
  // docs/superpowers/reports/2026-08-10-tree-comm-opt-results.md; the working
  // ledger that has the blow-by-blow is not part of the repository.
  {
    const char *e = std::getenv("RBDMK_TREE_STATS");
    tree_stats_ = (e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0);
    // getenv() reads the *local* environment: an mpirun without -x across nodes, or a
    // heterogeneous launcher wrapper, can leave one rank seeing the var and another not.
    // tree_stats_report()/print_reduced() below issue Allreduces gated on this flag, so a
    // split decision hangs the whole run at the end. Make it collective here, once, in
    // setup() -- zero hot-path cost -- so "export it anywhere" reliably means "on everywhere".
    // Keep the dump's process-lifetime environment cache, but discover it here so
    // all ranks agree whether force-only steps need a global diagnostic energy.
    // Share the existing setup collective; never branch on the local path alone.
    static const char *const kdump = std::getenv("RBDMK_KDUMP");
    kdump_prefix_ = kdump;
    const auto disabled = [](const char *name) {
      const char *v = std::getenv(name);
      return v && std::strcmp(v, "0") == 0;
    };
    const auto invalid_switch = [](const char *name) {
      const char *v = std::getenv(name);
      return v && std::strcmp(v, "0") != 0 && std::strcmp(v, "1") != 0;
    };
    // Disabling an optimization anywhere disables it everywhere. This protects the
    // collective schedule even if a launcher exports different environments to ranks.
    int flags[7] = {tree_stats_ ? 1 : 0, (kdump && *kdump) ? 1 : 0,
                    RbdmkNear::cache_reuse() == 0, disabled("RBDMK_TREE_OVERLAP"),
                    disabled("RBDMK_TREE_REDUCE_MERGE"),
                    RbdmkNear::head_run_eval() == 0,
                    invalid_switch("RBDMK_TREE_OVERLAP") ||
                        invalid_switch("RBDMK_TREE_REDUCE_MERGE") ||
                        invalid_switch("RBDMK_REUSE_CACHES") ||
                        invalid_switch("RBDMK_HEAD_RUN_EVAL")};
    MPI_Allreduce(MPI_IN_PLACE, flags, 7, MPI_INT, MPI_LOR, world);
    if (flags[6])
      error->all(FLERR, "RBDMK_REUSE_CACHES, RBDMK_TREE_OVERLAP, RBDMK_TREE_REDUCE_MERGE, "
                        "and RBDMK_HEAD_RUN_EVAL must be 0 or 1 on every rank");
    tree_stats_ = flags[0];
    kdump_any_ = flags[1];
    RbdmkNear::set_cache_reuse(flags[2] ? 0 : 1);
    tree_overlap_ = !flags[3];
    tree_reduce_merge_ = !flags[4];
    RbdmkNear::set_head_run_eval(flags[5] ? 0 : 1);
    if (me == 0 && !near_exact_ && exch_resolved_ == EXCH_TREE)
      utils::logmesg(lmp,
                     "  RBDMK stage controls: reuse={} overlap={} merge={}\n",
                     RbdmkNear::cache_reuse(), tree_overlap_ ? 1 : 0,
                     tree_reduce_merge_ ? 1 : 0);
    if (me == 0 && !near_exact_ && exch_resolved_ == EXCH_TREE)
      utils::logmesg(lmp, "  RBDMK head controls: run_eval={}\n", RbdmkNear::head_run_eval());
    tstat_steps_ = 0;
    t_far_ = t_inject_ = t_reduce_ = t_upward_ = t_twist_ = 0.0;
    t_lateral_ = t_lat_pack_ = t_lat_wait_ = t_lat_o2i_ = t_lat_post_ = 0.0;
    t_downward_ = t_scatter_ = t_eval_ = 0.0;
    if (tree_stats_ && me == 0 && exch_resolved_ == EXCH_TREE)
      utils::logmesg(lmp, "  RBDMK tree: RBDMK_TREE_STATS is set -- per-phase metrics and MAX-"
                          "over-ranks timers will be printed at the end of each run\n");

    // D14/[C22] [tree-comm-opt Task 2]: RBDMK_TREE_STATS_VERBOSE, same
    // read-once/LOR-agree pattern as RBDMK_TREE_STATS -- gates the (big)
    // node-pair matrices only.
    const char *ev = std::getenv("RBDMK_TREE_STATS_VERBOSE");
    tree_stats_verbose_ = (ev != nullptr && ev[0] != '\0' && std::strcmp(ev, "0") != 0);
    int vflag = tree_stats_verbose_ ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &vflag, 1, MPI_INT, MPI_LOR, world);
    tree_stats_verbose_ = vflag;
    // D14/[C22]: (re-)arm the matrix reset for the NEXT init_tree_channels()
    // call -- which, for the common case, is the one setup() is about to
    // make a few lines below. See node_matrix_reset_pending_'s doc (rbdmk.h)
    // for why this must NOT simply be "always re-init in init_tree_channels()".
    node_matrix_reset_pending_ = tree_stats_verbose_;
    if (tree_stats_verbose_ && me == 0 && exch_resolved_ == EXCH_TREE)
      utils::logmesg(lmp, "  RBDMK tree: RBDMK_TREE_STATS_VERBOSE is set -- node-pair traffic "
                          "matrices will be gathered and printed at the end of each run\n");

    // D14 [R8]: clock calibration runs HERE, strictly before the warm-up
    // steps that precede any timed window -- its barriers are therefore
    // never adjacent to the benchmark communication the no-barrier-before-
    // comm rule protects. Gated on tree_stats_ (this is a stats-only
    // diagnostic) and on the tree backend actually being in use (a halo or
    // adaptive run has no tree timelines to calibrate for).
    // D1 [C9]: the tree transport modes' campaign override, read ONCE here (the
    // same read-once/agree-collectively discipline as the two flags above) and
    // strictly BEFORE the tree block below, which is where init_tree_channels()
    // wires the relay from tree_scatter_mode_. Reading it after that block is
    // the exact ordering bug the RBDMK_TREE_STATS comment above documents twice.
    read_tree_modes_env();

    if (tree_stats_ && !near_exact_ && exch_resolved_ == EXCH_TREE) {
      // [REVIEW FIX] the calibration banner is routed through THIS run's
      // logfile-or-screen -- the same stream tree_stats_report()'s own
      // banners use -- not bare stdout: a campaign cell launches LAMMPS
      // with `-screen none`, which stdout ignores entirely, so the
      // previous behavior silently discarded this banner on every cell
      // that matters (every stats-on production run) while it kept
      // "working" on an interactive terminal, which is exactly the shape
      // of bug that is invisible until someone goes looking for the
      // number in a log and it is not there.
      rbdmk_tree_calibrate_clock(world, clock_calib_, logfile ? logfile : screen);
    } else {
      clock_calib_ = RbdmkClockCalib();
    }

    // D15 [plans/lateral.md Step 1]: RBDMK_TREE_LAT_TIMELINE. Same read-once
    // discipline as the two flags above, but agreed with MAX/MIN rather than
    // LOR, because this one is not a bit: it selects HOW MANY MPI calls
    // lateral() makes to drain its requests (one Waitall, a Waitsome loop, or a
    // Testsome spin). Ranks disagreeing about that would not deadlock -- the
    // post-condition is the same either way -- but they would be running
    // different instruments under one label, and the campaign's own paired
    // OFF/ON comparison would be meaningless. A REFUSAL, not a silent
    // reconciliation: if the max and the min differ, the environment is
    // inconsistent across ranks and the operator has to fix it.
    {
      int m = (int) rbdmk_lat_wait_mode();
      int mmax = m, mmin = m;
      MPI_Allreduce(MPI_IN_PLACE, &mmax, 1, MPI_INT, MPI_MAX, world);
      MPI_Allreduce(MPI_IN_PLACE, &mmin, 1, MPI_INT, MPI_MIN, world);
      if (mmax != mmin)
        error->all(FLERR, "RBDMK_TREE_LAT_TIMELINE differs across ranks ({} vs {}) -- every rank "
                          "must select the same lateral wait instrument, or the ranks run "
                          "different numbers of MPI calls under one label", mmin, mmax);
      if (mmax != 0 && me == 0) {
        // THE BANNER MUST NAME EVERY WAY lateral() TURNS THE OBSERVER OFF, not
        // just two of them. It previously announced "lateral drains its
        // requests through the D15 observer" under `tree_lateral node` and in
        // the two §16 A/B experiment builds, where lateral()'s own `tl_on` is
        // false -- so the log said the instrument was running, the run then
        // printed "SECTION-D15 ... (no records)", and the operator had to
        // reverse-engineer which of the two was lying.
        const char *inert = nullptr;
        if (!tree_stats_) inert = "it needs RBDMK_TREE_STATS=1 (for the clock calibration)";
        else if (exch_resolved_ != EXCH_TREE) inert = "it needs `exchange tree`";
        else if (tree_lateral_mode_ != TRANSPORT_DIRECT)
          inert = "`tree_lateral node` is active, and D15 instruments the DIRECT carrier only";
#if defined(RBDMK_TREE_LAT_IMMEDIATE) || defined(RBDMK_TREE_LAT_TESTPROGRESS)
        inert = "this is a RBDMK_TREE_LAT_IMMEDIATE/TESTPROGRESS build, which moves the Waitall";
#endif
        if (inert)
          utils::logmesg(lmp, "  RBDMK tree: RBDMK_TREE_LAT_TIMELINE={} is set but the D15 "
                              "timeline is INERT here -- {}\n", mmax, inert);
        else
          utils::logmesg(lmp, "  RBDMK tree: RBDMK_TREE_LAT_TIMELINE={} -- lateral drains its "
                              "requests through the D15 {} observer; accumulation order is "
                              "unchanged\n", mmax,
                         mmax == 2 ? "TESTSPIN (cross-check, perturbing)" : "WAITSOME");
      }
    }
  }

  for (auto &g : grid_) g->profile(tree_stats_);

  // ---- tree near-field backend --------------------------------------------------------
  // LAST in setup(), because the head channel is sized by hbatch_ and hbatch_ is built
  // immediately above. Everything here is skipped unless `exchange tree` was requested.
  tree_ready_ = false;
  if (!near_exact_ && exch_resolved_ == EXCH_TREE) {
    // D3: the tree's send/recv symmetry rests on every rank being able to compute every OTHER
    // rank's producer region from (procgrid, excursion) alone -- which assumes the uniform
    // slabs LAYOUT_UNIFORM guarantees. A load-balanced brick has the same procgrid and
    // different cuts, so the assumption fails silently rather than loudly: a rank would
    // advertise leaves it does not hold and never be sent leaves it does. Rejected.
    // (comm_style tiled is already rejected in init(), for the legacy exchange's reasons.)
    if (comm->layout != Comm::LAYOUT_UNIFORM)
      error->all(FLERR,
                 "kspace_style rbdmk 'exchange tree' requires a UNIFORM brick decomposition: "
                 "the tree's leaf schedules derive every rank's producer region from procgrid "
                 "alone, which a load-balanced (non-uniform) brick invalidates. Use "
                 "'exchange halo', or drop the balance/processors weighting.");

    build_rank_map();

    if (tree.L == 0) {
      // Legal and not an error [F13]: with n_per_leaf >= natoms the depth formula gives L = 0,
      // there are no near levels, the near field is empty, and the far field carries
      // everything. The tree backend simply has nothing to distribute.
      if (me == 0)
        utils::logmesg(lmp, "  RBDMK 'exchange tree': L=0, the near field has no levels -- the "
                            "tree backend is a no-op this run and only the far field runs\n");
    } else {
      treegeom_.init(tree.nroot, tree.L, comm->procgrid);
      const int mycart = (comm->myloc[0] * comm->procgrid[1] + comm->myloc[1]) *
              comm->procgrid[2] +
          comm->myloc[2];
      // ---- PER-`run` STATE THAT WAS NOT PER-`run` [I18, I19] ----------------
      // Both of these are DIAGNOSTIC-ONLY and both were accumulating or colliding
      // across `run` commands while the code next to them asserted they could not.
      //
      // I19: tree_split_ms_ / tree_split_calls_ are `+=`/`++`ed in
      // init_tree_channels() and nothing reset them. The banner below states "AND
      // THE CALL COUNT IS ALWAYS 1 HERE, by construction ... it is there so a
      // future non-idempotent version cannot claim this number as a per-run
      // total" -- and that sentence was FALSE on the second `run`. MEASURED
      // (in.boxchange, np=12, `lateral node` + `owners`): run 1 printed
      // "0.029 ms ... over 1 epoch call(s)", run 2 printed "0.134 ms ... over 2
      // epoch call(s)" for a run whose own cost was 0.105 ms. §8's published
      // 0.5 ms/geometry figure is not corrupted, because treecomm_sec8.py takes
      // the FIRST regex match -- but any multi-run deck fed to that parser
      // mis-attributes silently. Reset here, in setup(), which is the scope the
      // banner claims.
      //
      // I18: the §19 lateral census's within-run de-duplication keys on the
      // schedule epoch, which restarts at 0 every `run`, so it printed on run 1
      // and never again. See RbdmkTreeComm<T>::reset_report_dedup() for the
      // measurement and for why the deeper half of I18 -- epoch_ itself not being
      // monotone -- is documented at its site instead of changed here.
      tree_split_ms_ = 0.0;
      tree_split_calls_ = 0;
      treecomm_tail_.reset_report_dedup();
      treecomm_head_.reset_report_dedup();
      treesched_.init(world, &treegeom_, rank_map_, mycart);
      // A channel cannot be init'd against a schedule with no region coverage (its buffers
      // are sized by the peer lists the coverage produces), so the schedule gets its floor
      // here. ZERO, not a guess at the run's excursion: the tight regions already carry the
      // face-coincidence cell wherever a slab face sits on a leaf-cell boundary, so a run
      // whose atoms stray only a fraction of a cell never rebuilds at all.
      const double e_zero[3] = {0.0, 0.0, 0.0};
      treesched_.set_excursion(e_zero);
      init_tree_channels();
      tree_ready_ = true;
#ifdef RBDMK_RED_TREE_NOT_READY
      // RED for compute()'s "resolved to tree but not initialized" pin. That pin guards a state
      // no legal path reaches -- which is exactly why it needs a control: without one, a future
      // edit could make it unreachable-for-the-wrong-reason and nothing would notice. Drop the
      // flag the pin reads while leaving the tree fully built, so the ONLY thing under test is
      // whether the pin fires. MUST abort with "resolved but not initialized".
      tree_ready_ = false;
#endif

      // The channel line reports what is actually REGISTERED with the fused leaf
      // transport, not what `p` and `head_n` were asked for: in the full-head
      // configuration p is positive and the tail is still not a channel, and a
      // line that said "tail p=20" there would describe a block that is not on
      // the wire.
      if (me == 0)
        utils::logmesg(lmp,
                       "  RBDMK near-field exchange: TREE backend, procgrid=({},{},{}), {} near "
                       "level{} (leaf level {}, {}x{}x{} cells), {} fused leaf channel(s): "
                       "tail {} head {}\n",
                       comm->procgrid[0], comm->procgrid[1], comm->procgrid[2], tree.L,
                       tree.L == 1 ? "" : "s", treegeom_.near_leaf_level(),
                       treegeom_.ncell(treegeom_.near_leaf_level(), 0),
                       treegeom_.ncell(treegeom_.near_leaf_level(), 1),
                       treegeom_.ncell(treegeom_.near_leaf_level(), 2), leaftrans_.nclients(),
                       tail_active_ ? fmt::format("p={}", p) : "ABSENT (head covers M_D+)",
                       hbatch_.empty() ? std::string("ABSENT")
                                       : fmt::format("|H|={}", (long) hbatch_.size()));

      // ---- D1: the transport-mode banner ---------------------------------
      // Its OWN line, not a suffix on the line above, because every campaign
      // script and every gate runner greps for it: "which carrier did this cell
      // actually run" has to be a fact readable out of the log, exactly like
      // the backend-resolution line. Printed on every tree run, defaults
      // included, so the absence of the line never has to be interpreted.
      if (me == 0)
        utils::logmesg(lmp,
                       "  RBDMK tree modes: tree_scatter={} tree_lateral={} tree_ranks={} "
                       "tree_lanes={} nodes={}{}\n",
                       tree_scatter_mode_ == TRANSPORT_NODE ? "node" : "direct",
                       tree_lateral_mode_ == TRANSPORT_NODE ? "node" : "direct",
                       tree_ranks_mode_ == TREE_RANKS_OWNERS ? "owners" : "world", tree_lanes_,
                       nodemap_built_ ? nodemap_.nnodes() : 0,
                       nodemap_built_ && nodemap_.fake()
                           ? fmt::format(" (FAKE nodes, layout={})", nodemap_.layout())
                           : std::string(""));
      // ---- M10: the measured verdict, at the site someone enabling it reads --
      // M10's decision #3 was to document the demoted modes as EXPERIMENTAL --
      // MEASURED SLOWER. It was recorded in the reports and never landed here,
      // which is where a maintainer or user actually meets the keyword [I6].
      // Printed ONLY when a non-default mode is active, so a default run gains
      // no output (the C1 lesson), and through the run's own stream.
      //
      // Numbers are median LOOP vs the same cell's DIRECT arm, production icpx
      // on Genoa, campaigns 6870697 (2/4/8 nodes) and 6870701 (8/16/32):
      // paired, interleaved, order-alternating within one allocation. Forces are
      // bitwise identical to DIRECT across a real node boundary in every arm --
      // these modes are CORRECT and SLOWER, which is why they still compile.
      if (me == 0 && (tree_scatter_mode_ == TRANSPORT_NODE ||
                      tree_lateral_mode_ == TRANSPORT_NODE || tree_lanes_ > 1))
        utils::logmesg(lmp,
                       "  RBDMK tree modes: EXPERIMENTAL -- MEASURED SLOWER. Node aggregation "
                       "delivered its structural reduction (inter-node messages to 0.22x, bytes "
                       "to ~0.38x) and still cost wall time at every scale measured: median LOOP "
                       "1.07/1.40/1.51x DIRECT at 2/4/8 nodes for scatter+lateral, 1.32x lateral "
                       "alone at 8; lanes do not rescue it (K=2/4/8 ~ K=1). The cost is arrival "
                       "SKEW, not message count. Kept for diagnosis and reproducibility, not "
                       "performance -- see docs/superpowers/reports/2026-08-10-tree-comm-opt-"
                       "results.md\n");
      // ---- D8: what the mode actually cost, and what it bought --------------
      // Its OWN line, greppable, and printed under `owners` only -- the §8
      // question "how many ranks remain in tree_comm?" is answered by every run
      // that uses the mode rather than by a separate measurement, and the SETUP
      // time is here because it is a collective the mode adds and a cost with no
      // number attached is a caveat, not a measurement.
      //
      // "tree_comm setup", NOT "MPI_Comm_split" [Task 6 review item 2]: the timer
      // brackets the whole set_tree_ranks_owners() call, which is the predicate
      // sweep over every cart, the local membership table, the split ITSELF and
      // the verification Allgather that checks the table against MPI's numbering.
      // Naming only the split would under-attribute the other three.
      //
      // AND THE CALL COUNT IS ALWAYS 1 HERE, by construction: this banner prints
      // from setup(), when exactly one epoch call has happened. It is not a
      // measure of how many epochs re-split (they do not -- the call is
      // idempotent); it is there so a future non-idempotent version cannot claim
      // this number as a per-run total.
      //
      // THAT SENTENCE WAS FALSE UNTIL 2026-08-13 [I19] and it is worth keeping the
      // correction next to it, because the failure was that the guard sentence and
      // the code disagreed and the sentence was believed. Neither counter was ever
      // reset, so run 2 printed run 1 + run 2 (measured: 0.029 ms / 1 call, then
      // 0.134 ms / 2 calls for a run that cost 0.105 ms). Both are now zeroed in
      // setup(), above, so the number really is the per-run total the sentence
      // claims -- and if a future version does become non-idempotent, the count
      // will now say so instead of being drowned by the previous run's.
      if (me == 0 && tree_ranks_mode_ == TREE_RANKS_OWNERS && tree_ready_)
        utils::logmesg(lmp,
                       "  RBDMK tree_comm: {} of {} ranks own tree work ({:.1f} %), "
                       "tree_comm setup {:.3f} ms (predicate + split + verify) over {} epoch "
                       "call(s)\n",
                       treesched_.tree_size(), treesched_.ncart(),
                       100.0 * (double) treesched_.tree_size() /
                           (double) (treesched_.ncart() > 0 ? treesched_.ncart() : 1),
                       tree_split_ms_, tree_split_calls_);
    }
  }

  // Reference geometry for setup_rescale() = the geometry the far/near tables were built
  // at: this box on a plain run, the kspace_style geometry on an NPT continuation. Every
  // later box is measured against it, never against the previous step's, so no drift
  // accumulates within a run or across runs.
  for (int d = 0; d < 3; ++d) {
    box_ref_[d] = (rc != rc_user_) ? tree.nroot[d] * rc_user_ : box[d];
    nroot_sticky_[d] = tree.nroot[d];
  }
  rc_ref_ = (rc != rc_user_) ? rc_user_ : rc;
  setup_full_done_ = true;
}

/* ----------------------------------------------------------------------
   Per-step re-entry from a box-size fix (fix_nh.cpp remap -> KSpace::setup()).

   The box moved; the topology does not. With s = box/box_ref (one s for all three axes --
   anything else is refused), r_c -> s*r_c and every length-carrying table follows exactly:
   kernel h0, tree box/rc/hL, far k (1/s) and w (s^2), near kappa (1/s) and a0 (1/s), the
   head batch rebuilt from the rescaled near set, the cell volume, and the residual pair's
   cut_coul. Integer data -- nroot, L, leaf_dims, both mode sets, pi_pair, the tree
   schedules and channels -- are untouched, so the random batch at a given step is the same
   draw it would be at any box, and the fractional-coordinate problem is literally
   unchanged. The resulting energy is exactly U(s x; s box) = U(x; box)/s, which is what
   makes the virial in compute() the exact -dU/dV of the energy the forces come from.

   Cheap and collective-free: O(#far modes + #near modes) copies, one per box change.
------------------------------------------------------------------------- */

void RBDMK::setup_rescale()
{
  box[0] = domain->prd[0];
  box[1] = domain->prd[1];
  box[2] = domain->prd[2];

  const double s = box[0] / box_ref_[0];
  for (int d = 1; d < 3; ++d)
    if (std::fabs(box[d] / box_ref_[d] - s) > 1e-10 * s)
      error->all(FLERR,
                 "KSpace style rbdmk: the box was rescaled ANISOTROPICALLY (step {}: scale "
                 "factors {:.12g} {:.12g} {:.12g} relative to the start of the run). rbdmk "
                 "keeps a cubic-leaf tree whose root cubes tile the box, so it supports only "
                 "a uniform scaling of all three axes: use fix npt/nph with 'iso' (or 'couple "
                 "xyz' with identical settings on x, y and z).",
                 (long) update->ntimestep, s, box[1] / box_ref_[1], box[2] / box_ref_[2]);

  rc = rc_ref_ * s;
  kernels.h0 = rc;    // c and L are scale-free
  npt_tracking_ = true;
  h_leaf = kernels.h(L);
  if (h_leaf > h_list_ * (1.0 + 1e-12))
    error->all(FLERR,
               "KSpace style rbdmk: the box grew so that h_leaf={:.8g} now exceeds the {:.8g} "
               "(= h_leaf at run start x (1+npt_margin)) that the residual pair's neighbour "
               "list is guaranteed to cover (box scale {:.6g} relative to the rbdmk reference "
               "geometry). Split the run into shorter `run` commands (each re-sizes the list), "
               "or raise the headroom: kspace_style rbdmk ... npt_margin <f> (now {:g}).",
               h_leaf, h_list_, s, npt_margin_);
  volume = box[0] * box[1] * box[2];

  try {
    tree.init_topology(box, rc, (int) atom->natoms, n_per_leaf);
  } catch (std::exception &e) {
    error->all(FLERR, "KSpace style rbdmk topology error on box rescale: {}", e.what());
  }
  for (int d = 0; d < 3; ++d)
    if (tree.nroot[d] != nroot_sticky_[d] || tree.L != L)
      error->all(FLERR, "KSpace style rbdmk: box rescale changed the topology (internal error)");

  far.rescale(box, s);
  near.rescale(s);
  if (head_n >= 0) near.head_batch(head_n, hbatch_);

  for (double *c : pair_cuts_) *c = h_leaf;
}

/* ----------------------------------------------------------------------
   comm->grid2proc flattened. Needed in TWO places -- setup(), where the tree schedule is
   built, and exchange_for_step(), where the legacy exchanges are re-pointed at the current
   decomposition every step -- so it lives in one function rather than being duplicated with
   the risk of the two flattenings drifting apart. The flattening
   (i*procgrid[1] + j)*procgrid[2] + k is not arbitrary: it is exactly
   RbdmkTreeGeom::rank_id, so cart indices in the tree schedule and grid coordinates in the
   legacy exchange index the same array.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   D1: refuse a parsed-but-unimplemented mode combination, by name.
   Called from settings() (deck keywords) and from setup() (after the
   RBDMK_TREE_MODES override), so neither route can smuggle one in.
------------------------------------------------------------------------- */

void RBDMK::check_tree_modes_supported()
{
  // Parsing these now is deliberate (campaign decks carry the whole mode tuple
  // from the start); ACCEPTING them would be a silent measurement of the wrong
  // thing, which is the failure mode this project has been bitten by often
  // enough to spell the refusal out.
  // `tree_lateral node` IS implemented (Task 5 / D5) and `tree_ranks owners` IS
  // implemented (Task 6 / D8): both refusals that stood here are gone, and both
  // paths are armed in init_tree_channels() below. THE FUNCTION IS KEPT, empty of
  // refusals, deliberately: it is called from both mode-selection routes (deck
  // keywords and the RBDMK_TREE_MODES override), so the next
  // parsed-before-implemented mode has one obvious place to be refused from, and
  // red_node.sh's mode-plumbing block keeps driving it.
}

/* ----------------------------------------------------------------------
   D1 [C9]: the campaign env override, parsed per rank and then EQUALITY-checked
   collectively. Read ONCE per setup(), never per step.

   Syntax: comma- or space-separated key=value pairs, keys
     scatter={direct|node}  lateral={direct|node}  ranks={world|owners}
     lanes=<K>
   Anything else is a hard error on the rank that sees it -- a typo in a
   campaign cell's environment must not resolve to "the default", because the
   whole point of the cell is that it is NOT the default.

   WHY MIN/MAX AND NOT LOR. getenv() reads the LOCAL environment, and an mpirun
   without -x (or a launcher wrapper, or a stale export on one node) can leave
   ranks disagreeing. For the single-bit RBDMK_TREE_STATS an LOR is enough --
   "somebody asked for stats" is the whole question. For a multi-valued knob it
   is not: an LOR over "did anyone set it" would happily let half the world run
   `node` and half `direct`, which is a hang at the first relay phase (the
   receive graph is epoch-static and two-sided) or, worse, a silently mixed
   measurement. So the resolved tuple is packed and reduced BOTH ways, and any
   component whose MIN differs from its MAX aborts before any communication.
------------------------------------------------------------------------- */

void RBDMK::read_tree_modes_env()
{
  tree_modes_env_ = false;
  const char *e = std::getenv("RBDMK_TREE_MODES");
  if (e && e[0] != '\0') {
    tree_modes_env_ = true;
    std::string spec(e);
    for (char &c : spec)
      if (c == ',' || c == ';' || c == '\t') c = ' ';
    std::istringstream is(spec);
    std::string tok;
    while (is >> tok) {
      const size_t eq = tok.find('=');
      if (eq == std::string::npos)
        error->all(FLERR, "RBDMK_TREE_MODES: '{}' is not a key=value pair (expected e.g. "
                          "\"scatter=node,lanes=4\")", tok);
      const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
      if (k == "scatter" || k == "lateral") {
        int m;
        if (v == "direct") m = TRANSPORT_DIRECT;
        else if (v == "node") m = TRANSPORT_NODE;
        else
          error->all(FLERR, "RBDMK_TREE_MODES: {}={} -- must be direct or node", k, v);
        if (k == "scatter") tree_scatter_mode_ = m; else tree_lateral_mode_ = m;
      } else if (k == "ranks") {
        if (v == "world") tree_ranks_mode_ = TREE_RANKS_WORLD;
        else if (v == "owners") tree_ranks_mode_ = TREE_RANKS_OWNERS;
        else error->all(FLERR, "RBDMK_TREE_MODES: ranks={} -- must be world or owners", v);
      } else if (k == "lanes") {
        tree_lanes_ = std::atoi(v.c_str());
        if (tree_lanes_ < 1) error->all(FLERR, "RBDMK_TREE_MODES: lanes={} -- must be >= 1", v);
      } else {
        error->all(FLERR, "RBDMK_TREE_MODES: unknown key '{}' (scatter, lateral, ranks, lanes)", k);
      }
    }
  }

  // ---- the D1 collective EQUALITY check, on the RESOLVED tuple --------------
  // Note it runs whether or not the env var was seen: a var set on SOME ranks
  // only is exactly the case that must abort, and the rank that did not see it
  // has nothing to notice locally. The env-seen flag is part of the tuple, so
  // "half the world was overridden" is caught even when both halves happen to
  // resolve to the same modes -- that is a broken launch, and reporting it is
  // worth more than silently running the coincidentally-identical config.
  int mine[5] = {tree_scatter_mode_, tree_lateral_mode_, tree_ranks_mode_, tree_lanes_,
                 tree_modes_env_ ? 1 : 0};
  int lo[5], hi[5];
  MPI_Allreduce(mine, lo, 5, MPI_INT, MPI_MIN, world);
  MPI_Allreduce(mine, hi, 5, MPI_INT, MPI_MAX, world);
  static const char *names[5] = {"scatter", "lateral", "ranks", "lanes", "RBDMK_TREE_MODES-seen"};
  for (int i = 0; i < 5; ++i)
    if (lo[i] != hi[i])
      error->all(FLERR,
                 "RBDMK_TREE_MODES: the ranks DISAGREE about '{}' (this rank {}, world range "
                 "[{}..{}]). getenv() reads the local environment, so export it through the "
                 "launcher (mpirun -x RBDMK_TREE_MODES=...) -- a split mode decision would hang "
                 "the first relay phase or silently mix two transports in one measurement.",
                 names[i], mine[i], lo[i], hi[i]);

  check_tree_modes_supported();

  if (tree_modes_env_ && me == 0)
    utils::logmesg(lmp,
                   "  RBDMK tree: *** RBDMK_TREE_MODES OVERRIDE ACTIVE *** '{}' -> tree_scatter={} "
                   "tree_lateral={} tree_ranks={} tree_lanes={} (the kspace_style keywords were "
                   "overridden; this is a CAMPAIGN knob, not a production one)\n",
                   e, tree_scatter_mode_ == TRANSPORT_NODE ? "node" : "direct",
                   tree_lateral_mode_ == TRANSPORT_NODE ? "node" : "direct",
                   tree_ranks_mode_ == TREE_RANKS_OWNERS ? "owners" : "world", tree_lanes_);
}

void RBDMK::init_tree_channels()
{
  // A GUARD, NOT A TUNING KNOB. It aborts a run whose schedules would ask for an absurd
  // per-rank footprint (a degenerate coverage spanning the whole grid, which is what a broken
  // excursion produces) before the allocator does it less informatively, and it aborts
  // COLLECTIVELY (the cap is compared against an Allreduced maximum). 2 GB is far above
  // anything a healthy configuration reaches -- the leaf payload is
  // O(touched leaves * nlev * p) -- so it never binds in practice.
  const long long mem_cap = 2LL << 30;

  // ---- D2 (tree-comm-opt): node identity, built ONCE ------------------------
  // Rank<->node/socket membership is a property of the machine, not of the
  // coverage set_excursion() rebuilds, so it is derived exactly once (the
  // first time init_tree_channels() runs) rather than on every epoch
  // transition. Threaded into the transport and both channels right after,
  // so D11's classification sites see a non-null map from their very first
  // step -- with RBDMK_TREE_STATS off this costs nothing beyond the one-time
  // Allgathers inside RbdmkNodeMap::init() (a few small collectives, not a
  // per-step one).
  if (!nodemap_built_) {
    // [C1] Both maps' banners go to THE RUN'S STREAM, never to bare stdout, and
    // the physical-mode line is gated on the same flag as every other RBDMK
    // diagnostic. `logfile ? logfile : screen` is the one stream a campaign cell
    // keeps (its RUN() is `-screen none >/dev/null 2>&1`), which is precisely why
    // the previous stdout banner appeared zero times in the whole archive. FAKE
    // mode prints regardless of the flag -- see RbdmkNodeMap::set_report().
    nodemap_.set_report(logfile ? logfile : screen, tree_stats_);
    nodemap_tree_.set_report(logfile ? logfile : screen, tree_stats_);
    nodemap_.init(world);
    nodemap_built_ = true;
  }

  // ---- D8: THE REDUCED TREE COMMUNICATOR, AT THE EPOCH ENTRY POINT ---------
  // Called on EVERY epoch (this function IS the epoch transition), and
  // IDEMPOTENT: the D8 predicate reads (nroot, nlev, procgrid) and nothing the
  // coverage can move, so the first call splits and every later one returns
  // without a collective. RbdmkTreeSchedule::init() -- the only place the
  // geometry can change -- drops the split, so it can never be inherited across
  // geometries. The measured cost of the one split is reported in the banner
  // below, because "MPI_Comm_split is collective and not free" is a claim worth a
  // number rather than a caveat.
  {
    const double t0 = MPI_Wtime();
    treesched_.set_tree_ranks_owners(tree_ranks_mode_ == TREE_RANKS_OWNERS);
    tree_split_ms_ += 1000.0 * (MPI_Wtime() - t0);
    ++tree_split_calls_;
  }
  // The per-universe NodeMap view [D8/R3]. COLLECTIVE OVER tree_comm_ ONLY, so it
  // is guarded by membership -- a non-tree rank never calls it, which is exactly
  // the property that makes it safe for such a rank to skip the lateral stage.
  //
  // CACHED ON THE SPLIT GENERATION, NEVER ON THE COMMUNICATOR HANDLE
  // [Task 6 review, BLOCKING -- this was a reproducible hang].
  //
  // The first version compared a stored `MPI_Comm` against
  // `treesched_.tree_comm()`, i.e. it keyed on the handle VALUE. Two `run`
  // commands with a `change_box` between them re-init the geometry, which frees
  // and re-splits tree_comm_ -- and OpenMPI RECYCLES the handle value, so ranks
  // that were already members saw a "matching" handle and SKIPPED init_subset()
  // while a rank newly becoming a member (empty cache) entered it. init_subset()
  // is COLLECTIVE over tree_comm_, so that is a HANG, not a wrong answer: one rank
  // inside MPI_Comm_split, the rest already past it. Reproduced in <30 s at np=12;
  // it is now the `boxchange` cell of run_g4.sh's treecommid case, and the §3.1
  // predicate-changed safeguards cannot see it because the predicate changed
  // LEGITIMATELY with the geometry -- they guard the split, this guards what is
  // DERIVED from it.
  //
  // The generation is monotone and bumped inside the split itself on every rank of
  // `world`, so "the generation differs" is one decision every member makes the
  // same way -- including a member with no cached generation at all.
  //
  // Built only when something will USE it -- the lateral relay is its only
  // consumer -- so `tree_ranks owners` with both carriers direct adds exactly ONE
  // collective (the split itself) and not two.
  if (tree_lateral_mode_ == TRANSPORT_NODE && treesched_.tree_ranks_owners() &&
      treesched_.tree_comm() != MPI_COMM_NULL &&
      nodemap_tree_gen_ != treesched_.tree_comm_gen()) {
    nodemap_tree_.init_subset(treesched_.tree_comm(), nodemap_, treesched_.tree_members());
    nodemap_tree_gen_ = treesched_.tree_comm_gen();
  }
  // D14/[C22]: (re-)initialize the node-pair matrix accumulator, but ONLY
  // on the first init_tree_channels() call since the RBDMK_TREE_STATS_
  // VERBOSE block last armed node_matrix_reset_pending_ -- i.e. once per
  // `run` command, never on a mid-run epoch rebuild (see that flag's own
  // doc, rbdmk.h, for why a rebuild must NOT zero an already-accumulating
  // matrix). tree_stats_report() reads and prints the accumulated total at
  // that run's end; the NEXT run's setup() re-arms the flag.
  if (node_matrix_reset_pending_) {
    // [REVIEW FIX] BOUND the matrix. RbdmkNodePairMatrix allocates 4
    // nnodes^2 `long long` arrays -- 32*nnodes^2 bytes, PER RANK (every
    // rank holds a full nnodes x nnodes matrix even though it only ever
    // WRITES its own row/column, see that struct's own doc). nnodes is
    // normally the physical node count (small), but RBDMK_TREE_FAKE_NODES
    // (test-only) lets it be set to ANYTHING up to nprocs -- a campaign
    // np=768 run with RBDMK_TREE_STATS_VERBOSE=1 and fake nodes left on
    // by accident would silently ask every one of 768 ranks for ~19 MB
    // (32*768*768) with no error and no warning. A FIXED cap (64 --
    // comfortably above any real cluster this project runs on, per the
    // plan's own §0 8-node/genoa anchor), deliberately NOT
    // env-overridable: `nn` (nodemap_.nnodes()) is already guaranteed
    // IDENTICAL on every rank (RbdmkNodeMap::init()'s own Allgather), and
    // the refusal decision below must ALSO be identical on every rank --
    // this is a COLLECTIVE decision (rbdmk_tree_report_node_matrix()'s
    // MPI_Reduce calls hang if some ranks think verbose is on and others
    // do not) -- so an env-var override would need the SAME collective
    // agreement check D1 requires for every other multi-valued knob in
    // this codebase, which is more machinery than a safety cap warrants.
    // Above the cap, verbose is REFUSED for this run (loud, rank 0, once)
    // rather than silently allocated, and the matrix pointer wired into
    // the transport/channels below (tree_stats_verbose_ is now false) is
    // null, same as verbose never having been requested at all.
    const long long nn = (long long) nodemap_.nnodes();
    const long long max_nn = 64;
    if (nn > max_nn) {
      if (me == 0)
        utils::logmesg(lmp,
                       "  RBDMK tree: RBDMK_TREE_STATS_VERBOSE REFUSED -- {} nodes exceeds the "
                       "fixed {}-node cap on the node-pair matrices (4*nnodes^2 long longs per "
                       "rank -- {:.1f} MB/rank at this node count); the node-pair matrices are "
                       "OFF for this run\n",
                       nn, max_nn, 32.0 * (double) nn * (double) nn / (1024.0 * 1024.0));
      tree_stats_verbose_ = false;
    } else {
      node_matrix_.init(nodemap_.nnodes(), nodemap_.my_node());
    }
    node_matrix_reset_pending_ = false;
  }

  // ---- O3: ONE leaf transport for BOTH channels ----------------------------
  // Channel presence is STATIC for the whole run (`p` and `hbatch_` are fixed in
  // setup(), and both are global by construction), so the fused packet's layout
  // can be decided once, here, and never re-examined per step. The registration
  // ORDER is the wire order -- tail first, head second -- and it is
  // the same on every rank because these two predicates are; init() Allreduces
  // the resulting (channel count, block widths) tuple anyway, because a layout
  // disagreement would misroute every payload with every length still adding up.
  //
  // ORDERING IS LOAD-BEARING: reset() drops the previous epoch's registrations,
  // each channel's init() registers itself and sizes its OWN tree-interior
  // buffers, and the transport's init() -- the one collective epoch transition --
  // runs last, when it knows every channel's per-leaf width.
  //
  // The tail is registered on `tail_active_`, NOT on `p > 0`: the two differ in
  // the legal full-head configuration, where a `p > 0` registration would both
  // pad every envelope with a block no atom ever fills and leave the routing
  // primary with no input field on step 1.
  leaftrans_.reset();
  // D11/D2: wire the node map and the stats flag into the transport and both
  // channels. Idempotent and cheap (a pointer store and a bool store), so it
  // is redone on every call rather than guarded -- reset() above does not
  // clear either, but there is no reason to rely on that surviving a future
  // change to reset()'s contents.
  leaftrans_.set_nodemap(&nodemap_);
  leaftrans_.set_stats(tree_stats_);
  // [Task 4 review FIX 3] The §19 censuses print through THIS run's
  // logfile-or-screen, like every other banner here -- not bare stdout, which a
  // `-screen none` campaign cell never captures. Wired on rank 0 only (the
  // printers are rank-0-guarded anyway) and BEFORE the channels' init(), because
  // RbdmkTreeComm<T>::init() auto-reports the lateral census as it runs.
  leaftrans_.set_report_stream(me == 0 ? (logfile ? logfile : screen) : nullptr);
  leaftrans_.set_clock_calib(&clock_calib_);
  leaftrans_.set_matrix(tree_stats_verbose_ ? &node_matrix_ : nullptr);
  treecomm_tail_.set_nodemap(&nodemap_);
  treecomm_tail_.set_stats(tree_stats_);
  treecomm_tail_.set_clock_calib(&clock_calib_);
  treecomm_tail_.set_matrix(tree_stats_verbose_ ? &node_matrix_ : nullptr);
  treecomm_tail_.set_report_stream(me == 0 ? (logfile ? logfile : screen) : nullptr);
  treecomm_tail_.set_channel_label("tail channel (float)");
  treecomm_head_.set_nodemap(&nodemap_);
  treecomm_head_.set_stats(tree_stats_);
  treecomm_head_.set_clock_calib(&clock_calib_);
  treecomm_head_.set_matrix(tree_stats_verbose_ ? &node_matrix_ : nullptr);
  treecomm_head_.set_report_stream(me == 0 ? (logfile ? logfile : screen) : nullptr);
  // The label names the precision the binary was BUILT with, so a log can never
  // be misread as the other build's: FP32 is production, FP64 is the non-default
  // oracle backend (-DRBDMK_HEAD_FP64_ORACLE; rbdmk_simd.h).
  treecomm_head_.set_channel_label(RBDMK_HEAD_IS_FP32 ? "head channel (fp32)"
                                                      : "head channel (fp64 ORACLE)");
  if (tail_active_) {
    treecomm_tail_.init(&treesched_, p, mem_cap, &leaftrans_);
    leaf_tail_.init(tree.L, p);
    in_tail_.init(tree.L, p);
  }
  if (!hbatch_.empty()) {
    treecomm_head_.init(&treesched_, (int) hbatch_.size(), mem_cap, &leaftrans_);
    leaf_head_.init(tree.L, (int) hbatch_.size());
    in_head_.init(tree.L, (int) hbatch_.size());
  }
  if (leaftrans_.nclients() > 0) leaftrans_.init(&treesched_, mem_cap);

  // ---- D4/M2: the scatter node relay's EPOCH -------------------------------
  // AFTER leaftrans_.init(), and that order is load-bearing: every relay edge's
  // registered bound is derived from the scatter edges' bound_bytes/bound_leaves
  // that init() just computed, so registering before it would size the relay
  // against the PREVIOUS epoch's coverage. Collective, once per epoch, like
  // everything else here; the same memory cap the leaf transport uses.
  //
  // Called on EVERY epoch transition, including the mid-run rebuild
  // set_excursion() triggers -- which is why the relay's drain contract is
  // asserted inside set_epoch() (a rebuild while requests are in flight is
  // exactly what would corrupt the epoch-static receive graph).
  //
  // D8: the scatter relay's universe is ALWAYS the world transport's
  // communicator; `tree_ranks owners` (Task 6) reduces the TREE stages only.
  if (leaftrans_.nclients() > 0)
    leaftrans_.init_scatter_relay(tree_scatter_mode_ == TRANSPORT_NODE, &nodemap_, tree_lanes_,
                                 mem_cap);

  // ---- D5/M3: the LATERAL node relay's EPOCH, one per channel --------------
  // AFTER each channel's own init(), for the same load-bearing reason the scatter
  // relay comes after leaftrans_.init(): every relay edge's registered bound is
  // derived from the LATERAL schedule this epoch, and the per-level plan indexes
  // buffers (latrbuf_) that init() has just sized. Collective, once per epoch,
  // including the mid-run rebuild set_excursion() triggers -- which is why the
  // relay's drain contract is asserted inside set_epoch().
  //
  // ONE RELAY PER CHANNEL, not one shared: lateral is a PER-CHANNEL stage (each
  // channel has its own p, its own Q and its own level buffers), unlike the fused
  // leaf wire where one round serves both. Each channel's relay dups its own
  // communicators, so the two channels' phases live in different contexts and
  // could not alias even before the channel*L_max + level phase-id split.
  //
  // D8/R3: the universe is `world` TODAY because the lateral stage's p2p runs on
  // the schedule's communicator, which is world. `tree_ranks owners` (Task 6)
  // moves the stage to tree_comm_ and must pass tree_comm_ here in the same
  // change -- init_lateral_relay() refuses a universe that is not congruent with
  // the stage's communicator, so the two cannot silently come apart.
  //
  // D8/R3, AND THIS IS THE ONE PLACE THE TWO MODES COMPOSE. The universe is the
  // communicator the lateral stage's p2p actually runs on -- world under
  // `tree_ranks world`, tree_comm_ under `owners` -- and the node map must be the
  // matching per-universe VIEW, or lane_rank() could name a rank that is outside
  // the universe and therefore never calls the relay at all (a deadlock, not a
  // wrong answer). init_lateral_relay() refuses a universe not congruent with
  // s_->stage_comm(), and RbdmkNodeRelay::set_epoch() refuses a map not congruent
  // with the universe, so the three cannot come apart silently.
  //
  // A NON-TREE RANK TEARS THE RELAY DOWN instead of arming it (node_mode=false),
  // because it will not reach lateral() at all: arming it would register an epoch
  // whose Stage-G/D receives nobody ever drains.
  {
    const bool lat_node = tree_lateral_mode_ == TRANSPORT_NODE;
    const bool member = !treesched_.skip_tree_stages();
    MPI_Comm luniv = treesched_.stage_comm();
    const RbdmkNodeMap *lnm = treesched_.tree_ranks_owners() ? &nodemap_tree_ : &nodemap_;
    if (tail_active_)
      treecomm_tail_.init_lateral_relay(lat_node && member, lnm, luniv, tree_lanes_, mem_cap);
    if (!hbatch_.empty())
      treecomm_head_.init_lateral_relay(lat_node && member, lnm, luniv, tree_lanes_, mem_cap);
  }
}

/* ---------------------------------------------------------------------- */

void RBDMK::build_rank_map()
{
  rank_map_.resize((size_t) comm->procgrid[0] * comm->procgrid[1] * comm->procgrid[2]);
  for (int i = 0; i < comm->procgrid[0]; ++i)
    for (int j = 0; j < comm->procgrid[1]; ++j)
      for (int k = 0; k < comm->procgrid[2]; ++k)
        rank_map_[((size_t) i * comm->procgrid[1] + j) * comm->procgrid[2] + k] =
            comm->grid2proc[i][j][k];
}

/* ----------------------------------------------------------------------
   splitmix64 finalizer: derive an independent, well-mixed 64-bit seed from
   the timestep and a stream-selecting salt. Distinct salts for far vs near
   give statistically independent batches per step (total-variance additivity);
   resampling every step (fresh ntimestep) follows the RBE precedent.
------------------------------------------------------------------------- */

static inline uint64_t rbdmk_seed(uint64_t step, uint64_t salt)
{
  uint64_t z = step + salt + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/* ----------------------------------------------------------------------
   The near-field box-coefficient exchange for this step, or nullptr when there is nothing to
   exchange (one rank, or the pre-MPI image path).

   Re-pointed at the decomposition EVERY STEP rather than cached at setup(): subdomain bounds
   are not guaranteed to hold still for a whole run, and a stale sublo/subhi would make the
   exchange send the wrong slabs -- which shows up as a slightly wrong force, not as a crash.
   The refresh is a handful of loads; the one collective is the precondition check below.

   That check is COLLECTIVE for the reason described in init(): extents differ between ranks,
   so a per-rank test would have some ranks call error->all while the rest walked into the
   exchange, hanging instead of reporting. It is repeated per step because the thing it guards
   (the decomposition) is what can change.
------------------------------------------------------------------------- */

RBDMK::StepExchangeContext RBDMK::exchange_for_step(double excursion_local,
                                                    const double exc_norm_local[3])
{
  StepExchangeContext ctx;
  // THE RESOLUTION IS READ, NEVER RECOMPUTED. setup() decided it; see rbdmk.h.
  ctx.resolved = exch_resolved_;

  // ---- the frozen-resolution check (M9) -------------------------------------------------
  // WHAT THIS OWNS, precisely: "the backend serving this run is still the one setup() froze".
  // Nothing legitimate writes exch_resolved_ after the first setup(), so a difference from the
  // pin means code re-decided the backend under a running trajectory -- the D1/D2 force
  // discontinuity (rbdmk.h). That is a code-defect detector, and it is the ONLY thing a
  // per-step check can honestly assert here.
  //
  // WHAT IT DELIBERATELY DOES *NOT* DO ANY MORE, and why the first version was wrong.
  // It used to compare the RULE's fresh answer against the rule's answer at setup(). That
  // quantity drifts for entirely legitimate reasons: `fix balance` changing comm->layout mid-run
  // moves the rule's answer to ADAPTIVE whether or not anything is wrong. In the state where
  // setup() correctly KEPT a frozen ADAPTIVE while the rule preferred TREE (in.reflip mode B),
  // a perfectly legal mid-run rebalance then made fresh(ADAPTIVE) != snapshot(TREE) and aborted
  // a healthy run. The rule's answer is a function of mutable state; the backend in use is not.
  // Only the second one is an invariant, so only the second one is checked.
  //
  // NOTHING IS LOST BY NARROWING IT. The dangerous case -- the TREE serving a run whose
  // decomposition stopped being uniform -- is caught unconditionally a few lines below, by the
  // EXCH_TREE branch's own layout re-check, which names the actual problem instead of inferring
  // it from a rule mismatch. The converse (ADAPTIVE while the rule now prefers TREE) is not a
  // hazard at all: ADAPTIVE is legal on every layout.
  //
  // COLLECTIVE (error->all) with no reduction of its own: exch_resolved_ and its pin are set
  // from globally identical inputs in a collective setup(), so every rank reaches the same
  // verdict on the same step. error->one would let one rank abort while the others walked into
  // the next collective and hung.
  //
  // Cost: one integer comparison on the step path.
  {
#ifdef RBDMK_RED_AUTO_REFLIP
    // RED: re-decide the backend under the running trajectory, which is the defect this guard
    // exists for and which no legal LAMMPS input can produce on demand. Injected in BOTH
    // directions by red_auto.sh, because a guard written as "did it change" and one written as
    // "did we lose the tree" are different guards and only one of them is correct.
    if (update->ntimestep > update->beginstep)
      exch_resolved_ = (exch_resolved_pin_ == EXCH_TREE) ? EXCH_ADAPTIVE : EXCH_TREE;
#endif
#ifdef RBDMK_RED_SNAPSHOT_DETECTOR
    // RED for the DEFECT THIS CHECK USED TO HAVE, kept so the in.reflip mode-C gate below is
    // demonstrably non-vacuous: restore the fresh-rule-vs-setup-snapshot comparison, which
    // false-positives on a legal mid-run `fix balance` in the mode-B state. Under this
    // injection mode C MUST abort; on the shipping binary it must not. This is the only reason
    // exch_rule_snapshot_ still exists (cf. the Task-4 precedent for LatSrc::shift: a member
    // kept solely so an injection is two lines, documented, never read by production).
    if (resolve_exchange_mode() != exch_rule_snapshot_)
      error->all(FLERR,
                 "kspace_style rbdmk: [RED_SNAPSHOT_DETECTOR] the resolution RULE's answer "
                 "moved during the run (step {}).",
                 (long) update->ntimestep);
#endif
    if (exch_resolved_ != exch_resolved_pin_) {
      auto name = [](int m) {
        switch (m) {
          case EXCH_TREE: return "tree";
          case EXCH_ADAPTIVE: return "adaptive (legacy halo/reduce)";
          case EXCH_HALO: return "halo";
          case EXCH_ALLREDUCE: return "allreduce";
          case EXCH_IMAGES: return "images";
          default: return "auto";
        }
      };
      error->all(FLERR,
                 "kspace_style rbdmk: the near-field backend was re-decided mid-run (step {}): "
                 "this run started on '{}' and something has changed it to '{}'. That is an "
                 "internal error, not a user one -- the resolution is frozen for the life of "
                 "the kspace_style because the tree and legacy backends bin atoms sitting "
                 "exactly on a leaf-cell boundary differently (both correctly, in their own "
                 "index frames), so switching between them inside one trajectory would move "
                 "those atoms' forces discontinuously.",
                 (long) update->ntimestep, name(exch_resolved_pin_), name(exch_resolved_));
    }
  }

  ctx.excursion_global = excursion_local;
  for (int d = 0; d < 3; ++d) ctx.excursion_norm[d] = exc_norm_local[d];

  // Nothing to exchange, and -- unchanged from before this refactor -- NO COLLECTIVE AT ALL:
  // the image path and the one-rank legacy paths must stay exactly as cheap and exactly as
  // bit-identical as they were. EXCH_TREE is deliberately NOT short-circuited at one rank: it
  // self-schedules there, which is the developer/oracle mode the one-rank tree floor is
  // measured in, and it wants the same Allreduce every other rank count gets.
  if (exch_resolved_ == EXCH_IMAGES) return ctx;
  if (nprocs == 1 && exch_resolved_ != EXCH_TREE) return ctx;

  // The narrowest subdomain over ALL ranks and axes. Global, so every rank makes the same
  // per-level policy decision below without a second collective to agree on it.
  // One reduction for both: the narrowest subdomain (as a negated max, so a single MPI_MAX
  // serves) and the largest distance any owned atom lies outside its own subdomain. Global,
  // so every rank makes the same per-level policy decision without a second collective.
  // PER AXIS, so the hop count is not inflated by a narrow axis elsewhere. Negated so a single
  // MPI_MAX serves for both the minima and the excursion.
  //
  // Slots 4..6 carry the tree's per-axis NORMALIZED excursion (rbdmk.h explains why it is a
  // separate measurement); MPI_MAX is the right reduction for it too, and folding it in here
  // keeps the plan's "the existing per-step excursion Allreduce is the ONLY per-step
  // collective" property literally true -- it is still one Allreduce, three doubles wider.
  const bool merge_digest = tree_reduce_merge_ && !near_exact_ &&
      exch_resolved_ == EXCH_TREE && nprocs > 1;
  double loc[9], glb[9];
  for (int d = 0; d < 3; ++d) loc[d] = -(domain->subhi[d] - domain->sublo[d]);
  loc[3] = excursion_local;
  for (int d = 0; d < 3; ++d) loc[4 + d] = exc_norm_local[d];
  if (merge_digest) {
    // batch_digest is a uint32 exactly represented in a double. Both extrema
    // therefore have exactly the same semantics as the standalone integer gate:
    // every rank agrees on pass/fail, including the d-a,d,d+a counterexample.
    const double digest = batch_digest();
    loc[7] = digest;
    loc[8] = -digest;
  }
  MPI_Allreduce(loc, glb, merge_digest ? 9 : 7, MPI_DOUBLE, MPI_MAX, world);
  if (merge_digest) {
    if (glb[7] != -glb[8])
      batch_identity_failure((long long) loc[7], (long long) -glb[8], (long long) glb[7]);
    ctx.batch_identity_checked = true;
  }
  double ext_min[3];
  for (int d = 0; d < 3; ++d) ext_min[d] = -glb[d];
  const double excursion = glb[3];
  ctx.excursion_global = excursion;
  for (int d = 0; d < 3; ++d) ctx.excursion_norm[d] = glb[4 + d];
  const double min_ext = std::min(ext_min[0], std::min(ext_min[1], ext_min[2]));

  // Refreshed EVERY STEP, not cached at setup(): the exchange needs to address a rank TWO
  // hops away (which procneigh cannot express) and a decomposition may change during a run.
  // The tree schedule has its own setup-time rank map and rejects nonuniform
  // layouts below. Rebuilding the legacy map each step contributes no input to it.
  if (RbdmkNear::cache_reuse() == 0 || exch_resolved_ != EXCH_TREE) build_rank_map();

  // The tree backend takes nothing else from here. It has no legacy exchange object to
  // configure, no per-level halo/reduce policy to decide, and no 2*h_l precondition -- its
  // reach is the region coverage, which compute() derives from ctx.excursion_norm above. What it
  // DOES need is the layout re-check: setup() cannot see a mid-run `balance`, and the tree's
  // schedules assume uniform slabs (see setup()'s guard for why).
  if (!near_exact_ && exch_resolved_ == EXCH_TREE) {
    if (comm->layout != Comm::LAYOUT_UNIFORM)
      error->all(FLERR,
                 "kspace_style rbdmk 'exchange tree': the decomposition became non-uniform "
                 "during the run (step {}). The tree's leaf schedules derive every rank's "
                 "producer region from procgrid alone, which a load-balanced brick "
                 "invalidates. Use 'exchange halo'.",
                 (long) update->ntimestep);
    return ctx;
  }

  if (excursion > 0.0 && !stray_reported_ && me == 0) {
    stray_reported_ = true;
    std::string pol;
    for (int l = 0; l < tree.L; ++l) {
      const int khop = (int) std::ceil(2.0 * (tree.h(l) + excursion) / min_ext - 1e-9);
      pol += (l ? " " : "");
      pol += (exch_resolved_ == EXCH_ALLREDUCE)
                 ? fmt::format("l{}=reduce", l)
                 : fmt::format("l{}=halo({} hop{})", l, khop < 1 ? 1 : khop,
                               khop > 1 ? "s" : "");
    }
    utils::logmesg(lmp,
                   "  RBDMK: owned atoms stray up to {:.4g} A outside their subdomains "
                   "(step {}); exchange reach now [{}]\n",
                   excursion, (long) update->ntimestep, pol);
  }

  if (exch_resolved_ == EXCH_ALLREDUCE) {
    allred_.init(world, &tree);
    ctx.legacy = &allred_;
    return ctx;
  }

  // Subdomain bounds ANCHORED AT boxlo, to match xw_. The exchange turns these into E-grid
  // box ranges through RbdmkTree::box_range, which -- like every other index in the near
  // field -- reads a coordinate in [0, prd), not a LAMMPS physical one. Passing the raw
  // domain->sublo made the two frames agree only for a box whose origin is 0; subtracting
  // boxlo is a bitwise no-op there and the correct thing everywhere else. It is the same
  // anchoring compute() applies to xw_ (see the wrap loop there), applied to the one other
  // place a physical coordinate enters the near field.
  double sublo_a[3], subhi_a[3];
  for (int d = 0; d < 3; ++d) {
    sublo_a[d] = domain->sublo[d] - domain->boxlo[d];
    subhi_a[d] = domain->subhi[d] - domain->boxlo[d];
  }

  if (exch_resolved_ == EXCH_HALO) {
    try {
      halo_.init(world, &tree, comm->procgrid, comm->myloc, rank_map_.data(), sublo_a, subhi_a,
                 ext_min, excursion);
    } catch (std::exception &e) {
      error->all(FLERR, "kspace_style rbdmk near-field exchange: {}", e.what());
    }
    for (int l = 0; l < tree.L; ++l)
      if (!halo_.legal_for_level(l))
        error->all(FLERR,
                   "kspace_style rbdmk 'exchange halo': level {} needs subdomains of at least "
                   "2*h_l = {:.4g} but the narrowest is {:.4g}. Use 'exchange adaptive', which "
                   "reduces the coarse levels instead, or fewer ranks. (NOT 'exchange auto': "
                   "since M9 that is a policy which may resolve to the tree backend, so it is "
                   "no longer a way to ASK for the per-level fallback.)",
                   l, 2.0 * (tree.h(l) + excursion), min_ext);
    ctx.legacy = &halo_;
    return ctx;
  }
  try {
    auto_.init(world, &tree, comm->procgrid, comm->myloc, rank_map_.data(), sublo_a, subhi_a,
               ext_min, excursion);
  } catch (std::exception &e) {
    error->all(FLERR, "kspace_style rbdmk near-field exchange: {}", e.what());
  }
  ctx.legacy = &auto_;
  return ctx;
}

/* ----------------------------------------------------------------------
   G1, batch identity. Every rank must draw the SAME batch: rbdmk_seed is counter-based on the
   timestep, so they do, and nothing broadcasts them. The estimator is not merely inaccurate
   but WRONG if that ever stops holding -- different ranks would be evaluating different
   kernels and summing the results -- and the failure is invisible in the output, so it is
   asserted rather than trusted.

   Returned as a double holding an exactly represented 32-bit integer. The tree excursion
   reduction can carry digest and -digest under MPI_MAX, replacing the standalone integer
   min/max guard without losing collective agreement on its failure path. A SUM check is
   unsafe: the rank with digest d would pass for d-a,d,d+a while its peers failed.
------------------------------------------------------------------------- */

double RBDMK::batch_digest() const
{
  uint64_t h = 0xcbf29ce484222325ULL;    // FNV-1a
  auto mix = [&h](uint64_t v) {
    h ^= v;
    h *= 0x100000001b3ULL;
  };
  auto mixd = [&](double v) {
    uint64_t b;
    std::memcpy(&b, &v, sizeof(b));
    mix(b);
  };
  mix((uint64_t) fbatch_.size());
  for (const FarMode &fm : fbatch_) {
    for (int d = 0; d < 3; ++d) mix((uint64_t) (int64_t) fm.m[d]);
    for (int d = 0; d < 3; ++d) mixd(fm.k[d]);
    mixd(fm.w);
    mixd(fm.pi_pair);
  }
  mix((uint64_t) nbatch_.size());
  for (const NearMode &nm : nbatch_) {
    for (int d = 0; d < 3; ++d) mix((uint64_t) (int64_t) nm.m[d]);
    for (int d = 0; d < 3; ++d) mixd(nm.kappa0[d]);
    mixd(nm.a0);
    mixd(nm.pi_pair);
  }
  uint32_t digest = (uint32_t) (h ^ (h >> 32));
#ifdef RBDMK_RED_BATCH_DIGEST
  // Test-only fault: disagree on one bit while retaining exact uint32 conversion.
  // Both the merged and standalone extrema guards must make EVERY rank fail.
  if (me == 0 && nprocs > 1) {
    digest ^= UINT32_C(1);
    static bool reported = false;
    if (!reported) {
      std::fprintf(stderr, "RBDMK RED-BATCH-DIGEST: rank 0 digest bit flipped\n");
      std::fflush(stderr);
      reported = true;
    }
  }
#endif
  return (double) digest;
}

void RBDMK::batch_identity_failure(long long digest, long long minimum, long long maximum)
{
  // Every rank sees the same extrema and enters this path. stderr remains visible
  // even when a nonzero rank has neither a logfile nor screen output.
  std::fprintf(stderr,
               "RBDMK BATCH-IDENTITY FATAL [rank %d]: DIFFERENT random batches at step %ld "
               "(digests %lld..%lld; this rank %lld)\n",
               me, (long) update->ntimestep, minimum, maximum, digest);
  std::fflush(stderr);
  error->all(FLERR,
             "KSpace style rbdmk: ranks drew DIFFERENT random batches at step {} (digests "
             "range over {}..{}; this rank {}). Every rank must draw the same batch -- "
             "rbdmk_seed is counter-based on the timestep precisely so that no broadcast "
             "is needed -- and the estimator is wrong, not merely noisy, otherwise.",
             (long) update->ntimestep, minimum, maximum, digest);
}

/* ----------------------------------------------------------------------
   compute long-range contribution -- full far + near + self assembly.

   Per-atom quantities are LAMMPS-normalized (no qqrd2e): the engine pieces
   return the potential Phi_hat_i and force F_hat_i = -q_i grad Phi_hat_i for
   the drawn batch. Energy is the standard electrostatic 1/2 sum,
     U = 1/2 sum_i q_i Phi_hat_i  -  1/2 (2^L W0_self) sum_i q_i^2,
   the self term removing each charge's spurious self-interaction through the
   reconstructed smooth part (far's W0 plus near's sum_l D_l), whose r=0 value
   is 2^L * W0_self (see the level-scaling comment at the self-correction
   below). Both U and F are then scaled by qqrd2e*scale, matching ewald.cpp's
   qscale convention (the 1/2 lives here explicitly since Phi_hat_i is the
   full per-atom potential; in ewald the 1/2 is folded into ug[k]).
------------------------------------------------------------------------- */

void RBDMK::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);

  // THE BACKSTOP, and it still has coverage of its own after the dynamic-box guard in setup().
  // That guard catches barostats and fix deform earlier and by name; this one catches the case
  // it structurally cannot see -- a FIXED box whose run merely REQUESTS the virial (default
  // `thermo_style one` prints press; any compute pressure / stress/atom; fix ave/time over
  // them). No box changes there, so setup()'s predicate is false and this is the only thing
  // standing between the user and a silently zero-filled k-space virial (KSpace::ev_setup
  // zeroes virial[] at kspace.cpp:273 and rbdmk never writes it). Message text unchanged on
  // purpose: test/rbdmk/bench/in.mdacc:21 quotes it.
  // Per-atom virial has no homogeneity shortcut (the U/3 identity below is global), so it
  // stays refused rather than approximated.
  if (vflag_atom)
    error->all(FLERR, "KSpace style rbdmk: per-atom virial (compute stress/atom etc.) is not "
                      "supported; the global virial is");

  // `near exact`: the grids are valid only for the box setup() built them for. A box change
  // BETWEEN runs (change_box, replicate, rerun snapshots, ...) re-enters setup(), which rebuilds
  // the grids (run_gridtest.sh Gate C case 9), and setup() refuses every box-size fix it can see;
  // this is the backstop for a box that changes INSIDE a run with no setup() in between.
  if (near_exact_) {
    for (int d = 0; d < 3; ++d)
      if (domain->prd[d] != grid_box_[d])
        error->all(FLERR, "kspace_style rbdmk 'near exact': the box changed during a run without "
                          "a k-space setup() (a box-changing fix that slipped the setup() guard, "
                          "or a custom fix); the FFT grids support a fixed box only");
  }

  // ---- owned atoms ----
  // Under MPI these are this rank's atoms only. They are both the sources (their charge enters
  // the box coefficients, which the exchange then completes) and the targets (every force this
  // rank writes is for an atom it owns), so no ghost particles are needed by the k-space part.
  double **x = atom->x;
  double *q = atom->q;
  int nlocal = atom->nlocal;

  // A rank may legitimately own nothing (vacuum, or a clustered configuration). It must still
  // reach every collective below -- the far-field Allreduce, the near field's per-level
  // exchange, the energy reduction -- so only the single-rank case may return early.
  if (nlocal == 0 && nprocs == 1) {
    energy = 0.0;
    return;
  }

  // Coordinates ANCHORED AT boxlo and WRAPPED into [0,box) per axis:
  //
  //     xw = (x - boxlo)  mod  prd     in [0, prd)
  //
  // THE boxlo SUBTRACTION IS NOT COSMETIC [R4]. Every index the near field forms is a
  // position measured from the low corner of the cell -- RbdmkTree::box_index computes
  // floor((y + rc)/h_l) and RbdmkTreeGeom::cell_of takes u = y/prd in [0,1) -- so a
  // coordinate carrying an arbitrary origin lands in the wrong box, or off the E-grid
  // entirely, on any box that does not start at 0. Wrapping alone (the previous
  // `xi - box*floor(xi/box)`) does put the value in [0, box), but it puts the SEAM at
  // x = box rather than at x = boxlo, so the cell an atom lands in is wrong by
  // boxlo/h_l cells. For boxlo == 0 the subtraction is a bitwise no-op and every legacy
  // backend produces exactly the bits it did before.
  //
  // tree.build_images() assumes the input already lies inside the cell (it forms images by
  // +/- one box shift and tests membership in E = [-rc, box+rc)); it does NOT pre-wrap.
  // far/near phases are periodic, and a rigid translation of every coordinate by boxlo
  // cancels between a source phase exp(-i k.x) and a target phase exp(+i k.x), so both
  // reciprocal estimators are unaffected by the anchoring beyond the binning.
  //
  // scratch buffers are MEMBERS (see rbdmk.h): resize/assign on an already-sized
  // vector keeps the existing allocation, so steps after the first do no malloc.
  xw_.resize(3 * nlocal);
  std::vector<double> &xw = xw_;
  for (int i = 0; i < nlocal; ++i) {
    for (int a = 0; a < 3; ++a) {
      const double xi = x[i][a] - domain->boxlo[a];
      xw[3 * i + a] = xi - box[a] * std::floor(xi / box[a]);
    }
  }

  // ---- how far owned atoms have strayed outside their subdomains ----
  //
  // LAMMPS migrates atoms and applies PBC only on RENEIGHBOUR steps; in between, verlet.cpp
  // runs forward_comm() alone (neighbor.cpp says as much: owned atoms may have moved outside
  // their processor domain). So on most steps some owned atoms sit outside [sublo,subhi), and
  // one that has crossed the periodic seam wraps to the FAR SIDE of the box above.
  //
  // Coordinates stay wrapped into [0,box): moving a strayed target to the image nearest its
  // own subdomain would put it in the pad, and at level 0 the pad is exactly ONE box wide, so
  // one of its colleagues would fall off the grid entirely. What the stray costs instead is
  // that the boxes a rank reads are no longer the boxes near its subdomain -- handled by
  // deriving the halo fill from the actual target boxes (rbdmk_near.cpp, target_box_bounds)
  // and by classifying the exchange's send slabs on EXTENDED indices (rbdmk_comm.cpp), so a
  // wrapped-around box is shipped to the neighbour across the seam rather than the one behind.
  //
  // The excursion itself still has to be measured: it widens the exchange's slabs and it
  // decides, per level, whether a face-neighbour exchange is complete at all.
  double excursion_local = 0.0;
  double exc_norm_local[3] = {0.0, 0.0, 0.0};
  if (!near_exact_ && nprocs > 1 && exch_resolved_ != EXCH_TREE) {
    for (int i = 0; i < nlocal; ++i)
      for (int a = 0; a < 3; ++a) {
        // Distance from the atom to its subdomain interval, MINIMISED OVER PERIODIC IMAGES.
        // Reducing the two one-sided gaps independently does not work: an atom just below
        // x=0 owned by the rank at x=0 wraps to box-eps, whose gap above subhi is nearly a
        // subdomain width, and taking the larger of the two reports that instead of eps.
        const double lo = domain->sublo[a], hi = domain->subhi[a];
        double best = 1e300;
        for (int n = -1; n <= 1; ++n) {
          const double y = x[i][a] + n * box[a];
          const double gap = std::max(0.0, std::max(lo - y, y - hi));
          best = std::min(best, gap);
        }
        excursion_local = std::max(excursion_local, best);
      }
  } else if (!near_exact_ && nprocs > 1) {
    // THE TREE'S EXCURSION, MEASURED IN THE FRAME ITS COVERAGE IS DERIVED IN [O1].
    // Same quantity, same periodic-image minimisation, two deliberate differences:
    //
    //   * NORMALIZED, from u = xw/prd -- literally the value RbdmkNear hands to cell_of to
    //     bin this atom. No second conversion can disagree with the binning.
    //   * measured against the RATIONAL slab faces p/P, which is what
    //     RbdmkTreeSchedule::set_excursion turns into cells, rather than against
    //     domain->sublo. LAMMPS forms sublo as boxlo + prd*xsplit and that reconstruction is
    //     correctly rounded, not exact; the old whole-cell margin hid the difference inside
    //     a spare cell, and the tight regions have no spare cell to hide it in. Measuring
    //     against p/P makes the discrepancy part of e itself, so the coverage's one-ulp pad
    //     is provably sufficient instead of merely generous.
    //
    // PER AXIS, because the cell count differs per axis: a scalar max would charge the
    // finest axis's cells for the coarsest axis's stray.
    double flo[3], fhi[3];
    for (int a = 0; a < 3; ++a) {
      flo[a] = (double) comm->myloc[a] / (double) comm->procgrid[a];
      fhi[a] = (double) (comm->myloc[a] + 1) / (double) comm->procgrid[a];
    }
    for (int i = 0; i < nlocal; ++i)
      for (int a = 0; a < 3; ++a) {
        const double u = xw[3 * i + a] / box[a];
        double best = 1e300;
        for (int n = -1; n <= 1; ++n) {
          const double y = u + n;
          const double gap = std::max(0.0, std::max(flo[a] - y, y - fhi[a]));
          best = std::min(best, gap);
        }
        exc_norm_local[a] = std::max(exc_norm_local[a], best);
      }
    // Reporting only (the Angstrom figure in the log lines); the schedule reads the
    // normalized vector.
    for (int a = 0; a < 3; ++a)
      excursion_local = std::max(excursion_local, exc_norm_local[a] * box[a]);
  }

  // Draw before the excursion reduction so its exact MAX operation can also check
  // the two digest extrema. Coordinates, geometry, and any box rescale are already final.
  const uint64_t step = (uint64_t) update->ntimestep;
  const uint64_t seed_far = rbdmk_seed(step, 0xA5A5A5A5A5A5A5A5ULL);
  const uint64_t seed_near = rbdmk_seed(step, 0x5B5B5B5B5B5B5B5BULL);
  std::vector<FarMode> &fbatch = fbatch_;
  std::vector<NearMode> &nbatch = nbatch_;
  far.sample(pF, seed_far, fbatch);
  // Repeated draws have identical phases and importance probabilities.
  // The existing operator normalizes by its input length. Compensate for
  // the compacted length while retaining the multiplicity of every draw.
  if (!fbatch.empty()) {
    const size_t draws = fbatch.size();
    std::map<std::array<int, 3>, size_t> seen;
    std::vector<int> multiplicity;
    for (size_t i = 0; i < draws; ++i) {
      const auto &m = fbatch[i].m;
      auto result = seen.emplace(std::array<int, 3>{m[0], m[1], m[2]}, seen.size());
      const size_t slot = result.first->second;
      if (result.second) {
        fbatch[slot] = fbatch[i];
        multiplicity.push_back(0);
      }
      ++multiplicity[slot];
    }
    fbatch.resize(multiplicity.size());
    const double scale = double(fbatch.size()) / draws;
    for (size_t j = 0; j < fbatch.size(); ++j) fbatch[j].w *= scale * multiplicity[j];
  }

  // The tail is sampled from the head complement with renormalized probabilities.
  if (near_exact_)
    nbatch.clear();
  else if (head_n >= 0)
    near.sample_tail(head_n, p, seed_near, nbatch);
  else
    near.sample(p, seed_near, nbatch);

  // Built AFTER the coordinates, because the per-level halo/reduce choice and every range in
  // the exchange depend on how far atoms have strayed.
  const StepExchangeContext ctx = near_exact_ ? StepExchangeContext{} :
      exchange_for_step(excursion_local, exc_norm_local);
  RbdmkBoxExchange *xchg = ctx.legacy;
  // tree_ready_ is false when the near field has no levels at all (tree.L == 0); the loops
  // below then run zero iterations and the near field is correctly empty, so this degenerates
  // into "far field only" without a special case.
  const bool use_tree = (ctx.resolved == EXCH_TREE) && tree_ready_;
  // Pin the invariant that "resolved to tree" implies "tree is ready to serve it". Without it
  // the legacy evaluator loops below would run with xchg == nullptr -- per-rank partial
  // coefficients, silently wrong forces, no error. tree.L == 0 is exempt: then the near field
  // is legitimately empty and tree_ready_ == false is the CORRECT state, not a bug.
  //
  // Added in the Task 6/9 fix wave against a state nothing could reach, in anticipation of M9.
  // M9 has now landed and BOTH resolutions reach this line every step: `exchange auto` reaches
  // it as EXCH_TREE whenever the leaves-per-rank rule selects the tree (run_g4.sh's g4a cases
  // do exactly that), and as EXCH_ADAPTIVE otherwise. The pin's own FAILURE branch is still
  // unreachable by construction -- setup() sets tree_ready_ on precisely the condition tested
  // here -- so it has a compile-time control instead: -DRBDMK_RED_TREE_NOT_READY (setup(),
  // above) clears the flag with the tree fully built, and test/rbdmk/lammps/red_auto.sh
  // requires this error to fire.
  if (ctx.resolved == EXCH_TREE && !tree_ready_ && tree.L >= 1)
    error->all(FLERR, "kspace_style rbdmk: tree backend resolved but not initialized (internal "
                       "error)");

  // ---- accumulate per-atom potential + force (LAMMPS-normalized) ----
  pot_.assign(nlocal, 0.0);
  force_.assign(3 * nlocal, 0.0);
  std::vector<double> &pot = pot_;
  std::vector<double> &force = force_;

  // Far: importance-sampled reciprocal sum.
  //
  // DISTRIBUTED (S1 of specs/2026-08-04-rbdmk-mpi-design.md): the structure factor
  // Sf_s = sum_j q_j exp(-i k_s.x_j) is a sum over ALL charges, so each rank holds only a
  // partial. Two passes with one MPI_Allreduce of 2*pF doubles between them -- the far
  // field's entire parallel cost, independent of N, because periodicity is carried by the
  // reciprocal lattice and no images are involved. Equivalence to the single-pass form is
  // gated in test/rbdmk/test_far_split.cpp (partial-vs-reduced agree to 7e-16; feeding a
  // rank-LOCAL sf instead is 84% wrong, which is what that gate exists to catch).
  //
  // Serial keeps the single pass: it computes the phases once for both the Sf sum and the
  // apply, which the split would otherwise duplicate.
  MPI_Request far_request = MPI_REQUEST_NULL;
  const bool overlap_far = tree_overlap_ && use_tree && nprocs > 1;
  const double t_far0 = tree_stats_ ? MPI_Wtime() : 0.0;
  if (nprocs > 1) {
    const int pF_n = (int) fbatch.size();
    sf_local_.assign((size_t) 2 * pF_n, (RbdmkFarScalar) 0);
    sf_global_.assign((size_t) 2 * pF_n, (RbdmkFarScalar) 0);
    rbdmk_far_sf(far, xw.data(), q, nlocal, fbatch, sf_local_.data());

    // Gate G1, batch identity. A SUM of digests compared against nprocs*own_digest looks
    // cheaper (it rides in the reduction below) but its failure path deadlocks: with three
    // digests d-a, d, d+a the sum is 3d, so the middle rank passes and walks into the next
    // collective while the other two stop in error->all's barrier. Min and max are decided
    // identically on every rank, so every rank agrees on pass or fail.
    if (!ctx.batch_identity_checked) {
      const long long d = (long long) batch_digest();
      long long dloc[2] = {d, -d}, dglb[2];
      MPI_Allreduce(dloc, dglb, 2, MPI_LONG_LONG, MPI_MAX, world);
      if (dglb[0] != -dglb[1])
        batch_identity_failure(d, -dglb[1], dglb[0]);
    }

    // WIRE DTYPE. The payload is 2*pF entries of RbdmkFarScalar -- FP32 in a
    // production build, so HALF the bytes the FP64 far field sent. The datatype is
    // derived from the same compile-time flag as the buffer (RBDMK_FAR_IS_FP32),
    // never written out by hand, because a datatype that disagreed with the buffer
    // is the one bug here that MPI would not catch.
    //
    // SUMMING FP32 PARTIALS ACROSS RANKS is a real question and it was measured, not
    // assumed: test_far_split.cpp's np-emulating split gate reproduces the single-pass
    // answer to the floors printed there, test_farvec.cpp row E takes the same
    // comparison to 12 EMULATED ranks against the FP64 oracle far field
    // (1.15e-07..1.54e-07, flat), and test/rbdmk/run_mpi_tests.sh exercises 4 REAL
    // ranks. (An earlier draft of this comment cited a `run_farmpi.sh`; no such script
    // was ever written, and the emulated-plus-4-real figure above is what actually
    // exists.) The
    // local sum -- the one that is atom-count long and cancels by ~sqrt(n) -- is
    // accumulated in DOUBLE inside the kernel and only narrowed on the store here
    // (rbdmk_far_sf_scalar states why), so what MPI_SUM adds is at most `nprocs`
    // already-well-conditioned partials, not n cancelling terms.
    if (overlap_far) {
      // Both buffers remain untouched until complete_far_request(), immediately
      // before near evaluation. Tree injection and transport are independent of Sf.
      // Any epoch-rebuild collectives still follow this call in the same order on
      // every rank; the outstanding collective never changes the tree schedule.
      MPI_Iallreduce(sf_local_.data(), sf_global_.data(), 2 * pF_n,
                     RBDMK_FAR_IS_FP32 ? MPI_FLOAT : MPI_DOUBLE, MPI_SUM, world, &far_request);
    } else {
      MPI_Allreduce(sf_local_.data(), sf_global_.data(), 2 * pF_n,
                    RBDMK_FAR_IS_FP32 ? MPI_FLOAT : MPI_DOUBLE, MPI_SUM, world);
      rbdmk_far_apply(far, xw.data(), q, nlocal, fbatch, volume, pot.data(), force.data(),
                      sf_global_.data());
    }
  } else {
    rbdmk_far_apply(far, xw.data(), q, nlocal, fbatch, volume, pot.data(), force.data(),
                    (const RbdmkFarScalar *) nullptr);
  }
  if (tree_stats_) t_far_ += MPI_Wtime() - t_far0;

  // Near: dyadic difference-kernel chain.
  //
  // Sources are this rank's OWNED atoms and the periodic halo is filled by the phase twist
  // (S2/S3a) -- exp(-i kappa.x_i) is the conjugate of the target phase the evaluator already
  // builds, so the halo costs one complex multiply per (box, level, mode) instead of the
  // 3.375x source inflation build_images() produces at nroot=4. Under MPI the per-rank box
  // coefficients are PARTIAL, and `xchg` sums them before the twist reads them.
  //
  // 'exchange images' keeps the pre-MPI path (image particles, single rank) reachable, so the
  // twist can be A/B'd against the path it was gated on. It is not the default: one code path
  // for serial and parallel is worth more than the small serial difference between them.
  const bool use_twist = (exch_resolved_ != EXCH_IMAGES);
  std::vector<Image> &I_E = I_E_;
  if (use_twist || near_exact_)
    I_E.clear();
  else
    tree.build_images(xw.data(), nlocal, I_E);   // clear() now retains capacity

  // Deterministic head first, then the sampled tail; the two contributions are additive
  // and together reconstruct the full mode sum in the mean. The head goes through
  // eval_level_fast per level rather than accumulate(): the head is a BOX, so it
  // factorises, and that is what buys 0.261 ms/mode instead of 0.840. accumulate()
  // shares phases across levels but cannot factorise within a level, so it is the right
  // route for the scattered tail and the wrong one for the head.
  //
  // The head takes the exchange too. The design note's "the head is just a batch, it flows
  // through 3a-3d identically" is true of the mathematics but was not true of the code: the
  // head goes through eval_level_fast, a separate evaluator with its own box-coefficient
  // storage, so it needed its own twist and its own exchange call.
  //
  // Exact-near uses independent box-owner MPI transport over the full mode set;
  // sampled tree/halo math remains unchanged.
  if (near_exact_) {
    // The grid module throws std::runtime_error on bad input (an atom outside the box: lost or
    // NaN coordinates); only the rank holding that atom sees it, hence error->one.
    try {
      for (int l = 0; l < (int) grid_.size(); ++l)
        grid_[l]->evaluate(tree, xw.data(), q, nlocal, pot.data(), force.data());
    } catch (const std::exception &e) {
      error->one(FLERR, "kspace_style rbdmk 'near exact': {}", e.what());
    }
  } else if (use_tree) {
    compute_near_tree(ctx, xw.data(), q, nlocal, nbatch, pot.data(), force.data(),
                       overlap_far ? &far_request : nullptr);
  } else {
    if (!hbatch_.empty())
      for (int l = 0; l < tree.L; ++l)
        near.eval_level_fast(l, tree, I_E, xw.data(), q, nlocal, hbatch_, pot.data(),
                             force.data(), nullptr, use_twist, xchg);

    if (!nbatch.empty())
      near.accumulate(tree, I_E, xw.data(), nlocal, q, nbatch, pot.data(), force.data(),
                      use_twist, xchg);
  }

  // ---- self correction (energy only, no force) ----
  // The smooth part reconstructed by far+near contains a self-interaction
  // (i=i, r=0) of 2^L * W0_self() per q^2, not just W0_self():
  //   far reconstructs W0, whose r=0 self value is W0(0) = W0_self();
  //   near reconstructs sum_{l=0}^{L-1} D_l, and each level's r=0 self is
  //     D_l(0) = phi'(0)/h_l = 2^l * W0_self()  (h_l = 2^-l * h0),
  //     summing to (2^L - 1) * W0_self();
  //   total smooth self = W0_self() + (2^L - 1)*W0_self() = 2^L * W0_self().
  // The near field's colleague set includes the target's own box (and images
  // include the original atom), so this self term is present in the
  // estimator's mean and must be removed at its full 2^L-scaled weight.
  const double w0self_L = std::ldexp(kernels.W0_self(), tree.L);

  // ---- assemble energy: U = 1/2 sum q_i Phi_i - 1/2 (2^L W0_self) sum q_i^2 ----
  const double qscale = qqrd2e * scale;

  double U = 0.0;
  // LAMMPS's global tally flags are collective. Per-atom energy is assembled
  // independently below and does not require a global sum. The diagnostic flag
  // is agreed in setup(), including when only one rank enables its local dump.
  if (eflag_global || vflag_global || kdump_any_) {
    for (int i = 0; i < nlocal; ++i) U += 0.5 * q[i] * pot[i];
    for (int i = 0; i < nlocal; ++i) U -= 0.5 * w0self_L * q[i] * q[i];

    // U is a sum over owned atoms. Forces are already complete on each target's
    // owner; force-only steps need neither this reduction nor a reverse exchange.
    if (nprocs > 1) {
      double Uall = 0.0;
      MPI_Allreduce(&U, &Uall, 1, MPI_DOUBLE, MPI_SUM, world);
      U = Uall;
    }
  }

  if (eflag_global) energy = qscale * U;

  // GLOBAL VIRIAL. With r_c tied to the box (setup_rescale), U(s x; s box) = U(x; box)/s
  // exactly, sample by sample -- the far/near batches are fixed integer modes and every
  // weight carries its scale. Hence -3V dU/dV at fixed scaled coordinates = U: the k-space
  // virial trace IS this step's k-space energy, from the same batch as the forces (the RBE
  // NPT estimator, Liang et al. 2021 eq. 4.18, with p~ = p). It is split evenly over the
  // diagonal: only the trace is defined (isotropic scaling), so pxx/pyy/pzz individually
  // are not a stress-tensor measurement. U is already reduced over ranks, and every rank
  // must hold the global value: compute_pressure adds kspace->virial WITHOUT a reduction
  // (compute_pressure.cpp, "not summed across procs"), as PPPM's Allreduce'd virial is.
  if (vflag_global) {
    const double w = qscale * U / 3.0;
    virial[0] += w;
    virial[1] += w;
    virial[2] += w;
  }

  // ---- write forces: f_i += qqrd2e * F_hat_i (F_hat already carries -q_i) ----
  double **f = atom->f;
  for (int i = 0; i < nlocal; ++i)
    for (int a = 0; a < 3; ++a) f[i][a] += qscale * force[3 * i + a];

  // ---- k-space force/energy dump, for BUILD-vs-BUILD precision A/Bs ----------
  //
  // WHY THIS EXISTS AND WHY IT IS COMPILED UNCONDITIONALLY. The head channel's
  // precision is a BUILD property now (RbdmkHeadScalar; production FP32 vs
  // -DRBDMK_HEAD_FP64_ORACLE), so the question "how much does the FP32 head move
  // the physics" can only be asked by running the SAME deck under two binaries --
  // it cannot be asked inside one process the way the vec-mode A/B can. LAMMPS's
  // own `dump` carries the TOTAL force, whose k-space part is a minority, so the
  // relative RMS it would report is not comparable with the k-space relRMS the
  // fp32head experiment tabulated. This writes exactly that quantity:
  // qscale*force_ in LAMMPS force units, plus qscale*U, at %.17e.
  //
  // It is compiled into BOTH sides of every A/B on purpose -- a diagnostic present
  // in one binary and not the other is itself a difference between the binaries --
  // and with the variable unset it is one branch per step on a path that already
  // has several. The path is cached in setup(), alongside the collective agreement
  // that ensures U is global even on steps with neither energy nor virial tallies.
  {
    if (kdump_prefix_ && *kdump_prefix_) {
      char fn[512];
      std::snprintf(fn, sizeof(fn), "%s.r%d.s%lld", kdump_prefix_, me,
                    (long long) update->ntimestep);
      FILE *df = std::fopen(fn, "w");
      if (df) {
        std::fprintf(df, "# rbdmk kspace dump: natoms=%d head=%s%s energy=%.17e\n", nlocal,
                     RBDMK_HEAD_IS_FP32 ? "fp32" : "fp64-oracle",
                     near_exact_ ? (RBDMK_GRID_IS_FP32 ? " grid=fp32" : " grid=fp64-oracle") : "",
                     qscale * U);
        for (int i = 0; i < nlocal; ++i)
          std::fprintf(df, "%lld %.17e %.17e %.17e\n", (long long) atom->tag[i],
                       qscale * force[3 * i + 0], qscale * force[3 * i + 1],
                       qscale * force[3 * i + 2]);
        std::fclose(df);
      }
    }
  }

  // ---- per-atom energy (includes self correction), matching ewald.cpp ----
  if (eflag_atom) {
    for (int i = 0; i < nlocal; ++i)
      eatom[i] += qscale * (0.5 * q[i] * pot[i] - 0.5 * w0self_L * q[i] * q[i]);
  }

  // ---- §17 report, at the end of the LAST step of this `run` ----------------------------
  //
  // HERE AND NOT IN THE DESTRUCTOR. The report is collective (two Allreduces) and writes to
  // the log, so it needs a point where every rank is present, the log is open, and `world` is
  // alive. The last compute() of a run is all three by construction; ~RBDMK is only the first
  // two, and only because LAMMPS::destroy() happens to run before the logfile is closed --
  // a property of ~LAMMPS's statement order, not of any interface. It also means a deck with
  // three `run` commands (in.mdreg) gets three blocks rather than one merged one, which is the
  // more useful granularity: the accumulators reset per run.
  //
  // update->laststep is set by `run` before setup(), and is identical on every rank, so the
  // branch is collective. A `run 0` has laststep == firststep and reports its single setup
  // evaluation, which is the frozen-configuration case the A/B uses.
  if (tree_stats_ && near_exact_ && (bigint) update->ntimestep == update->laststep) {
    static const char *names[] = {"particle-route", "spread+forwardFFT", "spectra-exchange",
                                 "aggregate+inverseFFT+interp", "force-return"};
    for (size_t l = 0; l < grid_.size(); ++l) {
      double local[5], maximum[5];
      const double n = (double) grid_[l]->calls();
      for (int k = 0; k < 5; ++k) local[k] = n > 0 ? grid_[l]->seconds(k) / n : 0.0;
      MPI_Allreduce(local, maximum, 5, MPI_DOUBLE, MPI_MAX, world);
      if (me == 0)
        for (int k = 0; k < 5; ++k)
          utils::logmesg(lmp, "RBDMK_GRID_PROFILE level={} stage={} max_ms_per_call={:.9g} calls={}\n",
                         l, names[k], 1000 * maximum[k], grid_[l]->calls());
      grid_[l]->reset_times();
    }
  }

  if (tree_stats_ && use_tree && tstat_steps_ > 0 &&
      (bigint) update->ntimestep == update->laststep)
    tree_stats_report();
}

/* ----------------------------------------------------------------------
   The §17 metric tables and the per-phase MAX-over-ranks timer block.

   COLLECTIVE. Called from the last compute() of a run, on every rank.

   WHY MAX AND NOT MEAN over ranks: a step waits on its slowest rank, so the mean
   of a phase is a number no step ever experienced. This is the same convention
   run_scale.sh applies to LAMMPS's own Kspace line (column $7, the max), and the
   two are meant to be read together.

   The times are SUMS over the steps of this run, reduced with MPI_MAX, then
   divided by the step count -- so a column is "the worst rank's average step",
   not "the average of the worst steps". The per-rank sum is what makes the MAX
   meaningful: MAX of a per-step value would pick a different rank every step.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   The tree near-field backend (specs/2026-08-07-tree-nearfield-mpi), lifted out of
   compute(). It replaces the two legacy evaluator loops. The optional far_request is
   drained and applied before near particle evaluation, preserving far-then-near
   accumulation while the independent tree work overlaps the far reduction.

   `pot` and `force` are compute()'s accumulators (pot_/force_), written through, not
   returned; `xw` is the boxlo-anchored wrapped coordinate array and `nbatch` this
   step's tail batch. Everything else it needs -- the geometry, the schedule, both
   channels, both leaf fields, the twist tables, the head batch -- is member state,
   because it is state that outlives the step.
------------------------------------------------------------------------- */

void RBDMK::complete_far_request(MPI_Request &request, const double *xw, const double *q,
                                int nlocal, double *pot, double *force)
{
  const double t0 = tree_stats_ ? MPI_Wtime() : 0.0;
  MPI_Wait(&request, MPI_STATUS_IGNORE);
  rbdmk_far_apply(far, xw, q, nlocal, fbatch_, volume, pot, force, sf_global_.data());
  // Only exposed wait plus application is charged to far. The independent tree
  // work between posting and waiting is already counted by its own phase timers.
  if (tree_stats_) t_far_ += MPI_Wtime() - t0;
}

void RBDMK::compute_near_tree(const StepExchangeContext &ctx, const double *xw, const double *q,
                              int nlocal, const std::vector<NearMode> &nbatch, double *pot,
                              double *force, MPI_Request *far_request)
{
  // ---- the tree backend (specs/2026-08-07-tree-nearfield-mpi) -------------------------
  // Replaces the two evaluator loops below and NOTHING ELSE: the far field, the self term,
  // the energy reduction and the force write are shared.
  //
  // THE EXCURSION, AND THE TIGHT PER-FACE COVERAGE IT BUYS [O1]. The one thing that can put
  // an owned atom outside its rank's producer region is the stray: LAMMPS migrates atoms
  // only on reneighbour steps, so between them an owned atom can sit up to `e` outside its
  // own subdomain. That distance -- per axis, normalized, measured in the binning frame
  // against the rational slab faces (see the measurement loop above) -- is handed to the
  // schedule AS IS. It is NOT rounded up to whole leaf cells here, and that deletion is the
  // point of this task: `ceil(e/h)+1` turned a 3e-5-cell excursion into 2-3 whole cells per
  // face, which on a small leaf grid is the whole axis, and the measured consequence was
  // the np=768 live collapse. The schedule now derives the cell coverage from the real
  // interval, so a sub-cell excursion costs 0-1 cells per face.
  //
  // The input is ALLREDUCED (see StepExchangeContext), so set_excursion's rebuild-or-not
  // decision is bit-identical on every rank and the schedules stay symmetric with no
  // negotiation.
  //
  // AT ONE RANK the excursion is vacuous, and deliberately so: the measurement loop above is
  // skipped at nprocs == 1 (a serial run has one subdomain and nothing can leave it), so
  // ctx.excursion_norm is 0 -- which is irrelevant, because with P = 1 on every axis the
  // producer region is already the WHOLE axis and no leaf can fall outside it. Nothing here
  // needs a special case for that.
  const int lv_leaf = treegeom_.near_leaf_level();
  const double h_leafcell = rc / (double) (1 << lv_leaf);
  // set_excursion rebuilds only when the needed coverage ESCAPED the built coverage, and a
  // rebuild invalidates every peer-indexed buffer in both channels -- the comm layer refuses
  // to run against a stale one rather than addressing the wrong slots. Its input is already
  // Allreduced, so this branch is taken by every rank or by none, which is what makes the
  // re-init (itself collective, through the memory guard) safe.
  //
  // REPORTED, and not only for the reader's benefit. The stray/coverage machinery is the one
  // part of this backend that a `run 0` structurally cannot reach -- LAMMPS applies PBC and
  // migrates atoms only on reneighbour steps, so an owned atom is outside its subdomain only
  // once a run is underway. The tree branch of exchange_for_step() returns before the legacy
  // "atoms stray" report, so without these lines a drift gate leaves NO evidence in the log
  // that the excursion path ever executed, and a run in which it silently never fired would
  // be indistinguishable from one in which it did. run_g4.sh's NSTEPS>0 tree cases require
  // one of them to appear.
  //
  // TWO lines, not one, precisely because the fix makes the rebuild RARE: under tight
  // regions a sub-cell excursion is absorbed with no rebuild at all, so "coverage grew" can
  // no longer stand in for "the excursion path ran". The first-nonzero-excursion line
  // reports the absorption with the same numbers, and is itself the §21.1 evidence in a
  // production log.
  const int extra_before[3] = {treesched_.coverage_extra(0), treesched_.coverage_extra(1),
                               treesched_.coverage_extra(2)};
  const bool rebuilt = treesched_.set_excursion(ctx.excursion_norm);
  const double e_cells[3] = {ctx.excursion_norm[0] * treegeom_.ncell(lv_leaf, 0),
                             ctx.excursion_norm[1] * treegeom_.ncell(lv_leaf, 1),
                             ctx.excursion_norm[2] * treegeom_.ncell(lv_leaf, 2)};
  if (rebuilt) {
    init_tree_channels();
    if (me == 0)
      utils::logmesg(lmp,
                     "  RBDMK tree: coverage grew on {} slab(s), max extra cells/face "
                     "{}/{}/{} -> {}/{}/{} (excursion {:.4g} A = {:.4g}/{:.4g}/{:.4g} leaf "
                     "cells of {:.4g} A) at step {}; schedules and both channels rebuilt\n",
                     treesched_.grown_slabs(), extra_before[0], extra_before[1],
                     extra_before[2], treesched_.coverage_extra(0),
                     treesched_.coverage_extra(1), treesched_.coverage_extra(2),
                     ctx.excursion_global, e_cells[0], e_cells[1], e_cells[2], h_leafcell,
                     (long) update->ntimestep);
  }
  if (!tree_exc_reported_ && ctx.excursion_global > 0.0) {
    tree_exc_reported_ = true;
    if (me == 0 && !rebuilt)
      utils::logmesg(lmp,
                     "  RBDMK tree: coverage unchanged at first nonzero excursion {:.4g} A = "
                     "{:.4g}/{:.4g}/{:.4g} leaf cells of {:.4g} A (step {}); tight per-face "
                     "regions absorbed it with extra cells/face {}/{}/{}\n",
                     ctx.excursion_global, e_cells[0], e_cells[1], e_cells[2], h_leafcell,
                     (long) update->ntimestep, treesched_.coverage_extra(0),
                     treesched_.coverage_extra(1), treesched_.coverage_extra(2));
  }

  // Grouping belongs to one force invocation only: coordinates and geometry cannot
  // change between injection and evaluation. RAII clears the scope on every C++ exit.
  struct NearInvocationScope {
    RbdmkNear &near;
    explicit NearInvocationScope(RbdmkNear &n) : near(n) { near.begin_force_invocation(); }
    ~NearInvocationScope() { near.end_force_invocation(); }
  } invocation(near);

  // Epoch reset [R1]: the ACTIVE leaf set becomes empty while the storage stays. A leaf
  // that held charge last step and holds none this step must not appear in occupied(),
  // because occupied() is what the comm layer turns into a send list.
  leaf_tail_.begin_step();
  leaf_head_.begin_step();

  // THE ACTIVITY PREDICATE MUST BE THE REGISTRATION PREDICATE [O3]. `ch_tail`
  // was `!nbatch.empty()`, which is a per-step reading of a decision the fused
  // transport made once at setup(): with the head covering all of M_D+ the
  // tail batch is empty on every step while `p` is positive, so the two
  // spellings disagree exactly where it is fatal -- the registered routing
  // primary would never be handed an input field. They are one predicate now,
  // and the equality is CHECKED rather than assumed, because a future change
  // to sample_tail that emptied the batch for some other reason would
  // otherwise reintroduce the same divergence silently.
  const bool ch_tail = tail_active_;
  const bool ch_head = !hbatch_.empty();
  if (ch_tail == nbatch.empty())
    error->all(FLERR,
               "kspace_style rbdmk 'exchange tree': the tail channel is registered as {} but "
               "this step's tail batch has {} modes. The fused leaf packet's layout is fixed at "
               "setup(), so a channel that exists must produce a batch every step and one that "
               "does not must never produce one.",
               ch_tail ? "ACTIVE" : "INACTIVE", nbatch.size());
  // Two MPI_Wtime calls per step, and only when the diagnostic is on. See rbdmk.h for what
  // each accumulator is defined to contain -- in particular that this one is the PARTICLE
  // side of the injection and not the producer->owner exchange, which reduce_leaves owns.
  const double ti0 = tree_stats_ ? MPI_Wtime() : 0.0;
#ifdef RBDMK_RED_TREECOMM_PARTICLE
  // ============================ RED-TREECOMM-PARTICLE ======================
  // §9 VERBATIM, INVERTED: "a particle rank outside tree_comm may still own
  // atoms... particle rank -> leaf representative must continue to work across
  // MPI_COMM_WORLD". This RED breaks exactly that bridge and nothing else -- a
  // rank that owns no TREE work stops INJECTING its atoms' leaf partials, while
  // every message of the epoch-static leaf schedule still goes out (empty, which
  // is a legal and separately tested state). Nothing hangs, nothing complains at
  // transport level; the rank's own atoms simply get no near field.
  //
  // It must be caught by the pre-existing production guard at the bottom of this
  // function ("the near-field evaluator visited N of this rank's M owned atoms"),
  // which is the §9 bridge's real detector and which no gate had ever made fire
  // through this route. THE BANNER NAMES THE ATOM COUNT so a vacuous injection (a
  // non-tree rank that happens to own no atoms) is visible instead of passing as
  // "the RED did not fire": the runner requires a nonzero one.
  const bool red_particle_skip = treesched_.skip_tree_stages();
  if (red_particle_skip) {
    if (nlocal > 0)
      std::fprintf(stderr,
                   "RBDMK RED-TREECOMM-PARTICLE: rank %d is not a tree rank and owns %d atoms -- "
                   "SKIPPING their leaf injection, i.e. breaking the world bridge the reduced "
                   "communicator must not touch\n",
                   me, nlocal);
    else
      std::fprintf(stderr,
                   "RBDMK RED-TREECOMM-PARTICLE: *** NOT INJECTED *** rank %d is not a tree rank "
                   "but owns ZERO atoms, so skipping its injection removes nothing\n",
                   me);
    std::fflush(stderr);
  }
  if (ch_tail && !red_particle_skip)
    near.inject_tail(treegeom_, xw, box, q, nlocal, nbatch, leaf_tail_);
  if (ch_head && !red_particle_skip)
    near.inject_head(treegeom_, xw, box, q, nlocal, hbatch_, leaf_head_);
#else
#ifdef RBDMK_HAS_LEAF_PROXY
  std::optional<RbdmkChebLease> proxy;
  if (ch_tail && ch_head && RbdmkChebProxy::requested()) {
    proxy.emplace(RbdmkChebProxy::requested());
    near.inject_proxy(proxy->get(), treegeom_, xw, box, q, nlocal, hbatch_, nbatch, leaf_head_,
                      leaf_tail_);
    if (!me && update->ntimestep == update->firststep && logfile)
      std::fprintf(logfile,
                   "RBDMK Chebyshev equivalent charges: %d first-kind nodes per axis, %d cells per "
                   "side in x\n",
                   RbdmkChebProxy::requested(), treegeom_.ncell(treegeom_.near_leaf_level(), 0));
  }
  const bool joint = proxy.has_value() || (ch_tail && ch_head &&
                                           near.inject_joint(treegeom_, xw, box, q, nlocal, nbatch,
                                                             hbatch_, leaf_tail_, leaf_head_));
#else
  const bool joint =
      ch_tail && ch_head &&
      near.inject_joint(treegeom_, xw, box, q, nlocal, nbatch, hbatch_, leaf_tail_, leaf_head_);
#endif
  if (ch_tail && !joint) near.inject_tail(treegeom_, xw, box, q, nlocal, nbatch, leaf_tail_);
  if (ch_head && !joint) near.inject_head(treegeom_, xw, box, q, nlocal, hbatch_, leaf_head_);
#endif
  if (tree_stats_) t_inject_ += MPI_Wtime() - ti0;

  // CHANNEL ORDER IS A CORRECTNESS REQUIREMENT, not a style choice: both channels use the
  // same MPI tags on the same communicator, which is safe only because each stage completes
  // its MPI_Waitall before returning AND every rank invokes the channels in the same order.
  // The predicates above are collective by construction -- the batches are drawn from a
  // counter-based seed and gate G1 asserts every rank drew the same ones -- so `ch_tail`
  // and `ch_head` are identical on every rank.
  //
  // Ranks owning NO atoms still walk every line below: injection is empty, but every stage
  // is collective and a rank that skipped them would hang the world. That is why the early
  // return at the top of compute() is restricted to nprocs == 1.
  //
  // THE TIMED FORM IS THE SAME SEQUENCE. When tree_stats_ is false every `? MPI_Wtime() : 0`
  // collapses to a constant and every `+=` is skipped, so the calls below run back to back
  // exactly as they did before this instrumentation existed. The stage boundaries are the
  // function calls themselves; the lateral sub-split is read out of the phase counters the
  // comm layer already filled, NOT re-timed here, because a Wtime pair around a pack that
  // the comm layer also times would measure two different things under one name.
  //
  // O3: THE TWO LEAF ROUNDS ARE FUSED. Both channels name their partial field
  // and ONE transport round carries both payloads in one envelope per edge --
  // which is why the reduce moved out of the per-channel block below and the
  // scatter moved out to after it. The interiors stay strictly per channel
  // (they exchange different node fields at different widths and there is
  // nothing to share), so the sequence is:
  //     fused reduce -> tail interior -> head interior -> fused scatter
  // instead of the old (tail reduce..scatter) then (head reduce..scatter).
  // With one active channel the transport has one client and this IS the old
  // sequence.
  bool handled_node = false;
#ifdef RBDMK_HAS_NODE_STENCIL
  static const bool use_node_stencil = [] {
    const char *env = std::getenv("RBDMK_NODE_STENCIL");
    return env && std::strcmp(env, "1") == 0;
  }();
  if (use_node_stencil && proxy && nprocs == 96) {
    auto &node=rbdmk_node_stencils()[this];
    if (!node) node=std::make_unique<RbdmkNodeStencil>();
    if (node->eligible(world,treegeom_,leaf_head_,leaf_tail_)) {
      for (int l=0;l<tree.L;++l) {
        near.twist_factors(tree,l,hbatch_,twh_);
        near.twist_factors(tree,l,nbatch,twt_);
        node->twists(l,twh_,twt_);
      }
      node->transport(leaf_head_,leaf_tail_,in_head_,in_tail_);
      handled_node=true;
      if (me==0 && update->ntimestep==update->firststep && logfile)
        std::fprintf(logfile,"M-RBE shared-node separable stencil active\n");
    }
  }
#endif
  if (!handled_node) {
    {
      const double t0 = tree_stats_ ? MPI_Wtime() : 0.0;
      if (ch_tail) treecomm_tail_.set_reduce_input(leaf_tail_);
      if (ch_head) treecomm_head_.set_reduce_input(leaf_head_);
      leaftrans_.reduce();
      if (tree_stats_) t_reduce_ += MPI_Wtime() - t0;
    }
    if (ch_tail) {
      double t0 = tree_stats_ ? MPI_Wtime() : 0.0;
      treecomm_tail_.upward();
      if (tree_stats_) t_upward_ += MPI_Wtime() - t0;
      for (int l = 0; l < tree.L; ++l) {
        t0 = tree_stats_ ? MPI_Wtime() : 0.0;
        near.twist_factors(tree, l, nbatch, twt_);
        if (tree_stats_) { t_twist_ += MPI_Wtime() - t0; t0 = MPI_Wtime(); }
        // D15: `t0` is now the exit of twist_factors, which is the phase
        // IMMEDIATELY PRECEDING lateral in wall-clock time -- and is pure local
        // compute, so it cannot itself create arrival skew, only carry it.
        if (tree_stats_) treecomm_tail_.set_prev_phase_exit_ns(rbdmk_calibrated_ns(t0, clock_calib_));
        treecomm_tail_.lateral(l, twt_.data());
        if (tree_stats_) {
          t_lateral_ += MPI_Wtime() - t0;
          const RbdmkTreePhase &lp = treecomm_tail_.stats().lat[(size_t) l];
          t_lat_pack_ += lp.t_pack;
          t_lat_wait_ += lp.t_wait;
          t_lat_o2i_ += lp.t_local + lp.t_unpack;
          t_lat_post_ += lp.t_post + lp.t_test;
        }
      }
      t0 = tree_stats_ ? MPI_Wtime() : 0.0;
      treecomm_tail_.downward();
      if (tree_stats_) t_downward_ += MPI_Wtime() - t0;
    }
    if (ch_head) {
      double t0 = tree_stats_ ? MPI_Wtime() : 0.0;
      treecomm_head_.upward();
      if (tree_stats_) t_upward_ += MPI_Wtime() - t0;
      for (int l = 0; l < tree.L; ++l) {
        t0 = tree_stats_ ? MPI_Wtime() : 0.0;
        near.twist_factors(tree, l, hbatch_, twh_);
        if (tree_stats_) { t_twist_ += MPI_Wtime() - t0; t0 = MPI_Wtime(); }
        if (tree_stats_) treecomm_head_.set_prev_phase_exit_ns(rbdmk_calibrated_ns(t0, clock_calib_));
        treecomm_head_.lateral(l, twh_.data());
        if (tree_stats_) {
          t_lateral_ += MPI_Wtime() - t0;
          const RbdmkTreePhase &lp = treecomm_head_.stats().lat[(size_t) l];
          t_lat_pack_ += lp.t_pack;
          t_lat_wait_ += lp.t_wait;
          t_lat_o2i_ += lp.t_local + lp.t_unpack;
          t_lat_post_ += lp.t_post + lp.t_test;
        }
      }
      t0 = tree_stats_ ? MPI_Wtime() : 0.0;
      treecomm_head_.downward();
      if (tree_stats_) t_downward_ += MPI_Wtime() - t0;
    }
    {
      const double t0 = tree_stats_ ? MPI_Wtime() : 0.0;
      if (ch_tail) treecomm_tail_.set_scatter_output(in_tail_);
      if (ch_head) treecomm_head_.set_scatter_output(in_head_);
      leaftrans_.scatter();
      if (tree_stats_) t_scatter_ += MPI_Wtime() - t0;
    }
  }
  if (tree_stats_) ++tstat_steps_;

  // Apply far first exactly as in the blocking path. Tree transport only touched
  // leaf fields, so neither per-particle accumulator contains near contributions yet.
  if (far_request) complete_far_request(*far_request, xw, q, nlocal, pot, force);

  // ONE particle loop for BOTH channels [F5], against the delivered incoming payloads.
  const double te0 = tree_stats_ ? MPI_Wtime() : 0.0;
#ifdef RBDMK_HAS_LEAF_PROXY
  if (proxy)
    near.eval_proxy(proxy->get(), in_head_, in_tail_, q, pot, force);
  else
#endif
    near.eval_from_incoming(treegeom_, xw, box, q, nlocal, nbatch, hbatch_,
                            ch_tail ? &in_tail_ : nullptr, ch_head ? &in_head_ : nullptr, pot,
                            force);
  if (tree_stats_) t_eval_ += MPI_Wtime() - te0;

  // Section 8. An atom whose leaf never came back from the scatter is not an error the
  // evaluator can see -- it simply contributes nothing and its force is silently short the
  // whole near field. error->one, not error->all: the shortfall is rank-local (only the
  // ranks that lost a leaf can detect it), and error->all from a subset would deadlock.
  if (near.last_eval_visits() != (long long) nlocal)
    error->one(FLERR,
               "kspace_style rbdmk 'exchange tree': the near-field evaluator visited {} of "
               "this rank's {} owned atoms at step {}. An atom's leaf was never delivered by "
               "scatter_leaves, so its near field is silently zero. This is a routing "
               "failure, not a tolerance.",
               near.last_eval_visits(), nlocal, (long) update->ntimestep);
  // ...AND THE HALF THE VISIT COUNT COULD NEVER SEE [Task 6]. The loop above
  // visits every atom unconditionally, so the check just made cannot observe the
  // condition it names: the evaluator SKIPS an atom whose incoming block is
  // absent, leaving the visit count at nlocal and the force silently short.
  // RED-TREECOMM-PARTICLE (a deliberately broken world bridge under `tree_ranks
  // owners`, which is the mode that makes "is a non-tree rank still a leaf
  // producer?" a live question) injected exactly that and the guard above stayed
  // green. THIS is the guard for it: a missing block at ANY level of EITHER
  // channel. Same error->one reasoning -- the shortfall is rank-local, and
  // error->all from a subset would deadlock.
  //
  // COUNTED IN BOTH EVALUATORS SINCE 2026-08-13 [C2]. Task 6 instrumented only the
  // legacy scalar path, while the default RBDMK_NEAR_VEC is 2, so for the whole of
  // the merged branch last_eval_missing() was identically 0 in production and this
  // abort could not fire. MEASURED, red_node.sh row 3's injection at np=27,
  // `tree_ranks owners`, DEFAULT configuration: before the fix exit 0 with forces
  // that DIFFER from the reference and zero guard hits; after it, 22 of 27 ranks
  // abort here with identical per-rank counts in both evaluators (rank 3: 3866
  // missed lookups over 1933 owned atoms, scalar and vectorized alike).
  //
  // AND THE MESSAGE GOES TO stderr FIRST [C2b]. error->one routes through
  // utils::logmesg on THIS rank's screen/logfile, and lammps.cpp gives a non-zero
  // rank `screen = stdout` only when no -screen flag was passed. Every campaign
  // cell runs `-screen none` (test/rbdmk/slurm/common.sh RUN()), so on a non-zero
  // rank this diagnosis -- which IS the entire content of the failure -- would
  // reach nothing at all, and the job would die with a bare non-zero rc. The
  // fprintf is unconditional and costs nothing on the healthy path, because the
  // branch is not taken there.
  if (near.last_eval_missing() != 0) {
    std::fprintf(stderr,
                 "RBDMK NEAR-FIELD BRIDGE FATAL [rank %d]: NO INCOMING BLOCK for %lld "
                 "(atom, level, channel) lookups out of %d owned atoms at step %ld. "
                 "Those atoms' leaves were never delivered back by scatter_leaves; their "
                 "near field is silently zero. Routing failure, not a tolerance.\n",
                 comm->me, near.last_eval_missing(), nlocal, (long) update->ntimestep);
    std::fflush(stderr);
  }
  if (near.last_eval_missing() != 0)
    error->one(FLERR,
               "kspace_style rbdmk 'exchange tree': the near-field evaluator found NO INCOMING "
               "BLOCK for {} (atom, level, channel) lookups out of this rank's {} owned atoms at "
               "step {}. Those atoms' leaves were never delivered back by scatter_leaves -- their "
               "near field is silently zero. This is a routing failure (the particle->leaf->"
               "particle bridge, plan §9), not a tolerance.",
               near.last_eval_missing(), nlocal, (long) update->ntimestep);
}

/* ---------------------------------------------------------------------- */

void RBDMK::tree_stats_report()
{
  const double n = (double) tstat_steps_;
  // Order matters only in that the print below reads the same order back.
  // 14, not 13: `lat post` is new. See t_lat_post_'s declaration for why it was
  // missing and why that mattered -- it is lateral's largest component after the
  // wait and was visible only inside the residual line below.
  double loc[14] = {t_inject_,  t_reduce_,   t_upward_,   t_twist_,    t_lateral_,
                    t_lat_post_, t_lat_pack_, t_lat_wait_, t_lat_o2i_, t_downward_, t_scatter_,
                    t_eval_,    t_far_,
                    t_inject_ + t_reduce_ + t_upward_ + t_twist_ + t_lateral_ + t_downward_ +
                        t_scatter_ + t_eval_};
  double mx[14], sm[14];
  MPI_Allreduce(loc, mx, 14, MPI_DOUBLE, MPI_MAX, world);
  MPI_Allreduce(loc, sm, 14, MPI_DOUBLE, MPI_SUM, world);

  if (me == 0) {
    FILE *out[2] = {screen, logfile};
    for (int f = 0; f < 2; ++f) {
      if (!out[f]) continue;
      static const char *nm[14] = {"leaf inject",  "reduce_leaves", "upward",   "twist tables",
                                   "lateral",      "  lat post",    "  lat pack", "  lat wait",
                                   "  lat O2I",
                                   "downward",     "scatter",       "particle eval",
                                   "far field",    "TREE TOTAL"};
      std::fprintf(out[f],
                   "\nRBDMK tree phase timers  (%lld steps, %d ranks; ms/step, MAX over ranks -- "
                   "a step waits on its slowest rank)\n",
                   (long long) tstat_steps_, nprocs);
      std::fprintf(out[f], "  %-16s %12s %12s %8s\n", "phase", "max ms/step", "mean ms/step",
                   "max/mean");
      for (int i = 0; i < 14; ++i) {
        const double mean = sm[i] / (double) nprocs / n;
        std::fprintf(out[f], "  %-16s %12.4f %12.4f %8.2f%s\n", nm[i], 1e3 * mx[i] / n,
                     1e3 * mean, mean > 0 ? (mx[i] / n) / mean : 0.0,
                     i == 3 ? "   (batch gather; geometry phases cached; NOT part of `lateral`)" :
                     i == 5 ? "   (the Irecv/Isend calls themselves; O4-LAT attacks this)" :
                     i == 8 ? "   (post+pack+wait+O2I account for `lateral`)" :
                     i == 12 ? "   (not a tree phase; shown for scale)" : "");
      }
      // Now over FOUR parts, not three. The old three-part residual silently
      // WAS `lat post` -- see t_lat_post_'s declaration -- so this line changes
      // from "the term nobody named" to what it always claimed to be: a
      // rounding check that should now read ~0.
      const double resid = mx[4] - (mx[5] + mx[6] + mx[7] + mx[8]);
      std::fprintf(out[f],
                   "  lateral residual (max over ranks of lateral, minus the maxima of its four "
                   "parts): %.4f ms/step   (should be ~0 now that `lat post` is named; it is a "
                   "max-of-maxima slack, not a missing term)\n",
                   1e3 * resid / n);
    }
  }

  // D11 ACCOUNTING GATE for inject/scatter [FATAL BUG note, found by this
  // task's own diagnosis run]: RbdmkTreeStats::print_reduced() deliberately
  // no longer checks these two phases (see its own comment for why -- the
  // O3 fusion per-channel byte attribution in RbdmkTreeComm<T>::
  // leaf_round_done() redefines `bytes`/`data_bytes` on the PER-CHANNEL
  // copies away from the true wire total, which breaks the locality-sum
  // invariant against THOSE copies every time more than one channel is
  // actually fused -- i.e. every real production run with both channels
  // active, never in test_treenode.cpp's own single-channel fixtures). The
  // correct check runs HERE, ONCE (leaftrans_ is the one shared transport
  // for both channels), against the un-attributed phase directly.
  if (nodemap_built_) {
    leaftrans_.phase(true).check_locality_accounting("inject");
    leaftrans_.phase(false).check_locality_accounting("scatter");
  }

  // The §17 count tables, one per channel: the two have different p (tail p vs head |H|) and
  // therefore different byte volumes over the SAME schedule, which is the comparison §16E asks
  // for. Merging them would hide exactly that.
  //
  // D11: `&nodemap_` unlocks the §15 per-benchmark scalars (aggregate inter-node
  // traffic, max-per-node injection) inside print_reduced() -- see that function's
  // header comment.
  FILE *fp = (me == 0) ? (logfile ? logfile : screen) : nullptr;
  if (!nbatch_.empty())
    treecomm_tail_.stats().print_reduced(fp, world, "tail channel (float)",
                                         treecomm_tail_.footprint(), &nodemap_, &clock_calib_);
  if (!hbatch_.empty())
    treecomm_head_.stats().print_reduced(
        fp, world, RBDMK_HEAD_IS_FP32 ? "head channel (fp32)" : "head channel (fp64 ORACLE)",
        treecomm_head_.footprint(), &nodemap_, &clock_calib_);
  if (me == 0 && fp) std::fflush(fp);

  // D15 [plans/lateral.md Step 1]: SECTION-D15, per channel. COLLECTIVE (one
  // Gather + one Gatherv + one Reduce each), once per run, never per step. A
  // no-op on every rank when RBDMK_TREE_LAT_TIMELINE is unset, and the mode was
  // agreed across ranks in setup() so the predicate is uniform here. Per
  // channel and not merged, for the same reason print_reduced() is: the two
  // carry different p over the same schedule, and all-in-one 19.5 measures them
  // in DIFFERENT regimes at 32 nodes -- head transfer-bound, tail still
  // arrival-bound.
  if (!nbatch_.empty()) treecomm_tail_.report_lat_timeline(fp, world, "tail channel (float)");
  if (!hbatch_.empty())
    treecomm_head_.report_lat_timeline(
        fp, world, RBDMK_HEAD_IS_FP32 ? "head channel (fp32)" : "head channel (fp64 ORACLE)");

  // §15/[R6] THE COMPLETE INTER-NODE TOTAL, across every carrier [Task 4 review
  // FIX 2]. print_reduced()'s own SECTION15 line can only sum the phases of the
  // RbdmkTreeStats it was called on, and under `tree_scatter node` the leaf
  // scatter's inter-node traffic is in the RELAY's phases instead -- so that
  // line is a component, not the total, and reading it as the total
  // under-reported node mode's inter-node bytes by ~3x. This prints the complete
  // figure with both components broken out. Collective; every rank calls it.
  {
    const RbdmkTreeStats *st[2] = {nbatch_.empty() ? nullptr : &treecomm_tail_.stats(),
                                   hbatch_.empty() ? nullptr : &treecomm_head_.stats()};
    // [Task 5] EVERY relay, each with its OWN phases-per-step. The fused scatter
    // runs one relay phase per step; a lateral relay runs one per LEVEL per step,
    // so its run-total inter-node bytes have to be scaled by nlev to become a
    // per-step figure. This is the third place the §15 line could have gone wrong
    // in the same way twice before, so the rates are passed explicitly.
    // The phase rate is the channel's OWN level count, read off its stats' lat
    // vector (which init() sizes to n_lat_levels()) rather than re-derived from
    // tree.L -- one fewer place for the two to disagree.
    const int ltail = nbatch_.empty() ? 1 : (int) treecomm_tail_.stats().lat.size();
    const int lhead = hbatch_.empty() ? 1 : (int) treecomm_head_.stats().lat.size();
    const RbdmkNodeRelay *rl[3] = {leaftrans_.scatter_relay(),
                                   nbatch_.empty() ? nullptr : treecomm_tail_.lateral_relay(),
                                   hbatch_.empty() ? nullptr : treecomm_head_.lateral_relay()};
    const int pps[3] = {1, ltail > 0 ? ltail : 1, lhead > 0 ? lhead : 1};
    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "tree_scatter %s + tree_lateral %s (channels + relays)",
                  tree_scatter_mode_ == TRANSPORT_NODE ? "node" : "direct",
                  tree_lateral_mode_ == TRANSPORT_NODE ? "node" : "direct");
    rbdmk_tree_report_section15_total(fp, world, st, 2, rl, pps, 3, lbl);
  }

  // D14/[C22]: the node-pair matrices, RUN END, once -- gathered/printed/
  // [C22]-gated here regardless of `fp` (rank 0's own stdout/logfile
  // selection happens inside the report function itself, same as the §19
  // census calls just below). A no-op when verbose was never turned on
  // (node_matrix_.nnodes stays 0).
  rbdmk_tree_report_node_matrix(fp, world, node_matrix_,
                                "tree comm (both channels, fused leaf wire)");

  // D4/§19 [Task 4]: the relay's PACK/FORWARD/DELIVER decomposition, run end,
  // once, from the same non-per-step point and for the same reason. Only when
  // the relay actually carried this run's scatter -- in direct mode there is no
  // relay object at all, and printing an all-zero table would invite reading it
  // as "aggregation cost nothing".
  //
  // THE GATE IS THE MODE, NEVER THE POINTER [Task 6]. tree_scatter_mode_ /
  // tree_lateral_mode_ are collectively agreed (D1's MIN/MAX check), so gating on
  // them is world-wide; gating on the local relay POINTER is not, and under
  // `tree_ranks owners` a non-tree rank's lateral relay is legitimately null while
  // its peers' are not -- which made these three world collectives mismatch and
  // abort the run at the end with MPI_ERR_TRUNCATE. The printer takes a pointer
  // and treats null as zeros for exactly this reason.
  if (leaftrans_.scatter_node_mode())
    rbdmk_tree_report_relay_stages(fp, world, leaftrans_.scatter_relay(),
                                   "scatter node relay (fused leaf wire)");
  // [Task 5 / T5-5] The lateral relays print through the SAME printer, once each,
  // with their own label -- it already takes one, so a second and third call is
  // all a second and third relay needs. Same gating rule: only when the relay
  // actually carried this run's lateral, so an all-zero table cannot be read as
  // "aggregation cost nothing".
  // ...and for the lateral relays the mode is `tree_lateral_mode_` itself, NOT
  // treecomm_*.lateral_node_mode(): the latter is the per-rank ARMED state, which
  // is exactly what differs between a tree rank and a non-tree rank under D8.
  if (!nbatch_.empty() && tree_lateral_mode_ == TRANSPORT_NODE)
    rbdmk_tree_report_relay_stages(fp, world, treecomm_tail_.lateral_relay(),
                                   "lateral node relay (tail channel, per level per step)");
  if (!hbatch_.empty() && tree_lateral_mode_ == TRANSPORT_NODE)
    rbdmk_tree_report_relay_stages(fp, world, treecomm_head_.lateral_relay(),
                                   "lateral node relay (head channel, per level per step)");

  // D10/§19: the collective half of scatter()'s consumer-fan-out census.
  // MUST run from a non-per-step point (check_leaf_collectives.py's
  // structural gate forbids any MPI collective inside scatter() itself) --
  // this is that point. A no-op when nothing is pending.
  leaftrans_.report_scatter_fanout();
  // [C6] Lateral's build-time-static ratio census is NOT called here any
  // more: RbdmkTreeComm<T>::init() now auto-reports it once per genuinely
  // new epoch (see that function's own doc), which is what makes a run
  // with more than one epoch report ALL of them instead of only the one
  // current when this end-of-run function happens to be reached.

  // D11: RBDMK_TREE_STATS_PERRANK extends the per-rank print() (as opposed to the
  // MAX/SUM reductions above), so §3's per-rank requirement is met literally --
  // every rank writes its OWN counters, not a reduction of them. One file per
  // rank, appended across `run` blocks, so a multi-`run` deck's per-rank trace
  // stays in one place instead of overwriting itself. Off by default (this is a
  // per-rank FILE WRITE, unlike the cheap counters it dumps) -- opt in explicitly.
  {
    const char *pr = std::getenv("RBDMK_TREE_STATS_PERRANK");
    if (pr != nullptr && pr[0] != '\0' && std::strcmp(pr, "0") != 0) {
      char path[256];
      std::snprintf(path, sizeof(path), "rbdmk_tree_stats_perrank.%d.log", me);
      FILE *pf = std::fopen(path, "a");
      if (pf) {
        std::fprintf(pf, "\n=== RBDMK tree per-rank stats, rank %d, step %lld ===\n", me,
                     (long long) update->ntimestep);
        if (!nbatch_.empty()) treecomm_tail_.stats().print(pf, me);
        if (!hbatch_.empty()) treecomm_head_.stats().print(pf, me);
        std::fclose(pf);
      }
    }
  }

  tstat_steps_ = 0;
  t_far_ = t_inject_ = t_reduce_ = t_upward_ = t_twist_ = 0.0;
  t_lateral_ = t_lat_pack_ = t_lat_wait_ = t_lat_o2i_ = t_lat_post_ = 0.0;
  t_downward_ = t_scatter_ = t_eval_ = 0.0;
}

/* ---------------------------------------------------------------------- */

double RBDMK::memory_usage()
{
  double bytes = KSpace::memory_usage();
  bytes += (double) far.active().size() * sizeof(FarMode);
  bytes += (double) near.half().size() * sizeof(NearMode);
  // The tree near-field backend's resident buffers. They dominate everything above when the
  // tree is the active exchange -- megabytes per rank of node fields, level buffers and leaf
  // envelopes against kilobytes of mode tables -- so leaving them out made LAMMPS' per-proc
  // memory line understate this style by orders of magnitude. Both terms are zero when the
  // tree was never built (empty vectors), so no readiness gate is needed.
  //
  // footprint() charges the SHARED leaf wire to the primary channel only, which is exactly why
  // the two channels can be added: the sum is the truth (see RbdmkTreeComm<T>::footprint).
  bytes += (double) (treecomm_tail_.footprint() + treecomm_head_.footprint());
  bytes += (double) (leaf_tail_.bytes() + in_tail_.bytes() + leaf_head_.bytes() +
                     in_head_.bytes());
  return bytes;
}
