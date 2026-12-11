/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(lj/cut/coul/rbdmk,PairLJCutCoulRbdmk);
// clang-format on
#else

#ifndef LMP_PAIR_LJ_CUT_COUL_RBDMK_H
#define LMP_PAIR_LJ_CUT_COUL_RBDMK_H

#include "pair_coul_rbdmk.h"
#include "rbdmk_pair_simd.h"    // RBDMK_PAIR_TGT_AVX512 for eval_simd below

#include <memory>

namespace LAMMPS_NS {

// Fused LJ + rbdmk-residual pair style -- the rbdmk analogue of
// lj/cut/coul/long.
//
//   pair_style lj/cut/coul/rbdmk <cut_lj> [<cut_coul>] [poly|exact]
//   pair_coeff <i> <j> <eps> <sigma> [<cut_lj>]
//
// WHY THIS EXISTS. Running rbdmk on a molecular system previously required
//     pair_style hybrid/overlay lj/cut <rc> coul/rbdmk <rc>
// which walks the neighbour list TWICE -- once per sub-style -- paying the
// j-load, the delx/dely/delz difference, the rsq cutoff test and the f[j]
// scatter twice over. Measured on SPC/E water (1 g/cm^3, 10 A cutoff, ~420
// neighbours/atom) that doubling cost 1.97x in the Pair section, and Pair is
// ~90% of the step, so it dominated everything else in the solver.
//
// A control run isolates the cause: the SAME PPPM physics expressed as
//     lj/cut/coul/long          -> Pair 1.095 s / 40 steps
//     hybrid/overlay lj/cut coul/long -> Pair 1.924 s / 40 steps
// i.e. 1.76x of the 1.97x is the double traversal itself and only ~12% is the
// rbdmk residual kernel being dearer than coul/long. Fusing recovers that 1.76x.
//
// The scalar Coulomb half uses the arithmetic of PairCoulRbdmk::compute.
// The optional AVX-512 path uses the same double-precision polynomial, exact
// sqrt/division and special_coul convention.  Newton writes are ordered scalar
// operations, so repeated neighbor indices are safe.  RBDMK_PAIR_SIMD=0 keeps
// the scalar oracle available in the same binary.  RBDMK_PAIR_PACK=1 selects
// masked metadata gathers and small type-table permutes; its default is zero
// so the original x8 packing remains the performance/correctness oracle.
// init_style()
// is inherited unchanged, which is what wires up the kernel and borrows the
// polynomial tables from the kspace style.
//
// The poly/exact selection is a TEMPLATE parameter rather than an in-loop
// branch: poly_flag is a member, and the compiler cannot prove it invariant
// across the f[i][k] / f[j][k] stores (they may alias `this`), so the test was
// being re-executed for every neighbour.
struct RbdmkPairTiles;
class PairLJCutCoulRbdmk : public PairCoulRbdmk {
 public:
  PairLJCutCoulRbdmk(class LAMMPS *);
  ~PairLJCutCoulRbdmk() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  double init_one(int, int) override;
  void write_restart(FILE *) override;
  void read_restart(FILE *) override;
  void write_restart_settings(FILE *) override;
  void read_restart_settings(FILE *) override;
  double single(int, int, int, int, double, double, double, double &) override;

 protected:
  double cut_lj_global;
  double **cut_lj, **cut_ljsq;
  double **epsilon, **sigma;
  double **lj1, **lj2, **lj3, **lj4, **offset;
  std::unique_ptr<RbdmkPairTiles> tiles_;
  bool eval_tiles();
  void init_style() override;
  bool pair_simd_enabled;
  bool pair_pack_enabled;
  bool pair_kernel_reported;

  void allocate() override;
  template <int POLY> void eval(int eflag, int vflag);
#ifdef RBDMK_PAIR_HAVE_AVX512
  // The target attribute must be on this FIRST declaration: GCC ignores it on the
  // out-of-class definition of a member template and then rejects the AVX-512
  // intrinsics in eval_simd ("target specific option mismatch") in any build without
  // -mavx512f. icpx, the production compiler, accepted the out-of-class placement.
  template <bool ENERGY, bool PACK = false> RBDMK_PAIR_TGT_AVX512 void eval_simd(int eflag);
#else
  template <bool ENERGY, bool PACK = false> void eval_simd(int eflag);
#endif
};

}    // namespace LAMMPS_NS

#endif
#endif
