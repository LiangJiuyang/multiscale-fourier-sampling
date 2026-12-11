/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef KSPACE_CLASS
// clang-format off
KSpaceStyle(rbdmk,RBDMK);
// clang-format on
#else

#ifndef LMP_RBDMK_H
#define LMP_RBDMK_H

#include "kspace.h"

#include "rbdmk_comm.h"
#include "rbdmk_far.h"
#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_nodemap.h"
#include "rbdmk_tree.h"
#include "rbdmk_tree_comm.h"
#include "rbdmk_treegeom.h"

#include <complex>
#include <memory>
#include <vector>

namespace LAMMPS_NS {

// Random-batch Dual-space Multilevel Kernel (RBDMK) long-range Coulomb solver.
//
// This is the DIRECT random-batch reciprocal-sum style (no FFT / no Grid3d /
// no remap): the far field is an importance-sampled reciprocal sum (see
// RbdmkFar) and the near field is the dyadic difference-kernel chain over the
// periodic tree (see RbdmkNear/RbdmkTree). The deterministic leaf residual
// R_L(r) is evaluated by the companion short-range pair style coul/rbdmk.
//
// kspace_style rbdmk <eps> <r_c> <n_per_leaf> <pF> <p> [head <n>]
//   eps          splitting/PSWF accuracy (0 < eps < 1); sets c via prolc180
//   r_c          root-cube width; box[d] MUST equal an integer (>=3) * r_c
//   n_per_leaf   target particles per leaf (feeds the depth formula)
//   pF           far-field batch size (modes drawn per step)   [Task 16]
//   p            near-field batch size (modes drawn per step)   [Task 16]
//   head <n>     OPTIONAL deterministic low-|m| head: every near-field mode with
//                max_d|m_d| <= n is evaluated EXACTLY every step and only the
//                remaining tail is sampled with batch size p. Omitted or n < 0
//                reproduces the pure-sampling estimator bit-for-bit.
//   near exact|sampled
//                OPTIONAL near-field channel (default sampled = everything above).
//                `exact` evaluates EVERY near level over its FULL mode set M_D+ with
//                the per-box FFT grid channel (RbdmkGridLevel, rbdmk_grid.h; hybrid
//                DMK Phase 1): no near sampling, no head, p unused (p = 0 legal).
//                The far field (pF) is unchanged. Phase 1 limits, each refused by
//                name: fixed orthorhombic periodic box, no box-changing fix.
//                MPI uses a separate box-owner transport, not the sampled tree.
//
// WHY A HEAD. The near-field variance coefficient is concentrated at low |kappa|.
// Making a low-index box deterministic collapses it: measured on SPC/E water at
// 160 A / depth 2, gamma falls 3986 -> 1235 -> 443 -> 117.5 -> 22.8 -> 3.1 for
// n = 0,3,4,5,6,7, while |H(n)| = ((2n+1)^3-1)/2 grows only as n^3. Because the
// head is selected in INTEGER mode space it is level independent, so one
// structure-factor pass serves every level.
//
// COST. A head mode costs 0.261 ms through eval_level_fast's factorised
// power-table route against 0.840 ms for a sampled mode. Optimising
// |H(n)|*0.261 + (gamma(n)/sigma^2)*0.840 over n, the optimum walks up with the
// accuracy target -- n=3 at sigma^2=17, n=5 at 1.0, n=7 at 0.1 -- and the cost of
// the optimum grows only as (1/sigma^2)^0.25 against 1.0 for pure sampling. That
// exponent, not any single n, is the reason this switch exists.
//
// PAIR CONSISTENCY: the residual pair cutoff must equal h_leaf = 2^-L * r_c.
// The user sets `pair_style coul/rbdmk <h_leaf>` with the SAME h_leaf this
// class computes. init() verifies this: LAMMPS runs KSpace::init() before
// Pair::init()/init_style() (Force::init, src/force.cpp), but the pair's
// cut_coul is already set at input-parse time by PairCoulRbdmk::settings(),
// so force->pair->extract("cut_coul") is valid here. h_leaf is also exposed
// publicly as a fallback in case a future pair wants to read it directly.
//
// NPT / PRESSURE (2026-09-23). The global virial is supported, and with it fix
// npt/nph/press/berendsen/box/relax with ISOTROPIC box scaling ('iso', or 'couple xyz'
// with identical x/y/z settings). Anisotropic scaling, tilt changes and fix deform are
// refused by name. Design: the topology is fixed in fractional coordinates -- nroot, L
// and both integer mode sets are frozen, and r_c, h_leaf, k, kappa scale with the box
// (setup_rescale()). The rbdmk energy is then homogeneous of degree -1, per random
// sample, so the pressure -dU/dV at fixed scaled coordinates is exactly
//   k-space virial trace = U_kspace (this step's batch -- the RBE-NPT estimator of
//                          Liang et al. 2021 eq. 4.18 with the force batch),
//   residual pair        = sum over pairs of e_coul (pair coul/rbdmk tallies
//                          r.F + (e - r.F), the scaled-split term),
// validated against a finite difference of the total energy. Only the TRACE is defined:
// the k-space part is split evenly over pxx/pyy/pzz, which are therefore not individual
// stress components. Per-atom virial is refused. Keyword `npt_margin f` (default 0.05)
// is the fractional list-cutoff headroom the residual pair gets when a box-size fix is
// present; a run whose box grows past it stops with an error. run_style respa is refused
// with a box-size fix. After an NPT run r_c keeps following the box on later `run`
// commands (nroot is sticky for the life of the kspace_style). A fresh kspace_style on a
// box an NPT run left behind (restart/data file) identifies the topology from the residual
// pair cutoff (box/cut_coul = nroot*2^L), never by rounding box/r_c: keep the restart's
// pair settings, or give pair_style the rescaled h_leaf.
// The near-field grid channel's precision is a BUILD property, like the head's: FP32 grids in
// production, FP64 under -DRBDMK_GRID_FP64_ORACLE (which also widens the ES kernel to w=10).
//
// FORWARD-DECLARED, NOT INCLUDED (final review, Important 1): this header reaches force.cpp and
// lammps.cpp through style_kspace.h, and rbdmk_grid.h pulls <fftw3.h> and the VecT helpers with
// it -- a non-FFTW build of core LAMMPS failed on that. rbdmk.cpp includes rbdmk_grid.h; every
// member touching grid_ (and ~RBDMK, which destroys the unique_ptrs) is defined there, so the
// incomplete type is never needed here. An alias of a forward-declared specialisation is legal.
template <typename TF, typename T> class RbdmkGridLevel;
template <typename TF, typename T> class RbdmkGridMPI;
#ifdef RBDMK_GRID_FP64_ORACLE
typedef RbdmkGridMPI<double, double> RbdmkGridProd;
#define RBDMK_GRID_IS_FP32 0
#else
typedef RbdmkGridMPI<float, float> RbdmkGridProd;
#define RBDMK_GRID_IS_FP32 1
#endif

class RBDMK : public KSpace {
 public:
  RBDMK(class LAMMPS *);
  ~RBDMK() override;
  void settings(int, char **) override;
  void init() override;
  void setup() override;
  void compute(int, int) override;
  double memory_usage() override;

  // Exposed for pair-style consistency (see class comment): h_leaf = 2^-L*r_c.
  double h_leaf;

 protected:
  // Build the ESP-recipe short-range residual polynomial tables into the
  // KSpace base-class members force_poly_coeff / energy_poly_coeff (kspace.h);
  // consumed by pair_coul_rbdmk's default "poly" evaluation mode.
  void build_poly_tables();

  // Near-field box-coefficient exchange policy (kspace_style keyword `exchange`).
  //   AUTO      DEFAULT, and the only value that is a POLICY rather than a backend: it RESOLVES,
  //             in the FIRST setup() after the kspace_style command, to either TREE or ADAPTIVE,
  //             and that answer is then STICKY for the life of this solver object -- later
  //             setup() calls re-CHECK it but never re-DECIDE it, because successive `run`
  //             commands continue one trajectory. See resolve_exchange_mode() in rbdmk.cpp for
  //             the rule and the measurements behind it, and setup() for the freeze. Never
  //             appears in exch_resolved_ or in StepExchangeContext::resolved.
  //   ADAPTIVE  the legacy face-neighbour family, and what `auto` meant before the M9 flip:
  //             halo at levels where a face-neighbour exchange is complete (subdomains
  //             >= 2*h_l), whole-grid reduce at the coarse levels where it is not. Without the
  //             per-level fallback the rank count would be capped at nroot/2 per axis -- 8 ranks
  //             in the nz=4 water geometry. Spellable explicitly BECAUSE `auto` no longer
  //             reliably means it: it is the object every published legacy A/B in this project
  //             was measured on (run_scale.sh, run_leafab.sh and the multi-node campaign all
  //             name `auto`), and an A/B control that silently becomes the thing it is a
  //             control FOR is worse than no control.
  //
  //             NOTE, accurate as of the k-hop halo: RbdmkHaloExchange::legal_for_level()
  //             returns true unconditionally, so the per-level reduce fallback does not engage
  //             on any geometry reachable today and ADAPTIVE and HALO currently take the same
  //             decisions through different objects (measured: identical force RMS to every
  //             printed digit in run_g4.sh's depth0/1/2/nroot8/grow cases). They are kept
  //             distinct because the fallback machinery is what makes the cap-free rank count
  //             a property of the code rather than of one exchange implementation.
  //   HALO      force the halo at every level. Errors out if that is not complete, so it is
  //             for measurement, not for production runs.
  //   ALLREDUCE whole-grid reduce everywhere. Correct but O(nbox*p): the oracle the halo is
  //             gated against at the same rank count.
  //   IMAGES    the pre-MPI serial path (periodic images instead of the phase twist, no
  //             exchange). Single rank only. Kept reachable so the twist can be A/B'd against
  //             the path it was gated on without a separate build.
  //   TREE      the tree-based near-field backend (specs/2026-08-07-tree-nearfield-mpi): no
  //             box-coefficient exchange at all. Leaf coefficients are injected on the
  //             INTERIOR grid, reduced to their owners, carried up the tree, combined
  //             laterally with the periodic twist, carried back down and scattered to the
  //             ranks that produced them, and every target is then evaluated in ONE particle
  //             loop. Communication is O(surface), not O(grid), and no level has a rank-count
  //             cap. Valid at any rank count INCLUDING one, where every schedule is
  //             self-directed -- that is the developer/oracle mode this backend's one-rank
  //             floor is measured in.
  enum { EXCH_AUTO, EXCH_HALO, EXCH_ALLREDUCE, EXCH_IMAGES, EXCH_TREE, EXCH_ADAPTIVE };

  // ---- D1: the three orthogonal tree TRANSPORT modes, plus the lane count ---
  // (docs/superpowers/plans/2026-08-10-tree-comm-opt.md, D1). These select the
  // CARRIER for a tree phase's traffic and nothing else: every mode delivers the
  // same logical content, in the same order, with the same arithmetic -- which
  // is what the plan's bitwise transport-identity gate asserts. Defaults are the
  // shipping behaviour, so a deck that names none of them runs the pre-Task-4
  // code with a guard-only diff.
  //   TRANSPORT_DIRECT  one message per (producer rank -> consumer rank), the
  //                     O2/O3 envelope protocol as shipped.
  //   TRANSPORT_NODE    the same logical envelopes carried by RbdmkNodeRelay's
  //                     three-stage pipeline (D4): #(source rank -> destination
  //                     NODE) trunk packets with payload deduplicated per node.
  //                     Same-node traffic stays on the direct path [R5].
  enum { TRANSPORT_DIRECT = 0, TRANSPORT_NODE = 1 };
  // tree_ranks: which communicator the tree's own stages run on (D8). `owners`
  // is Task 6; parsing it now keeps campaign decks forward-compatible, and
  // asking for it before it exists is an ERROR, never a silent downgrade.
  enum { TREE_RANKS_WORLD = 0, TREE_RANKS_OWNERS = 1 };
  int tree_scatter_mode_ = TRANSPORT_DIRECT;    // kspace_style `tree_scatter`
  int tree_lateral_mode_ = TRANSPORT_DIRECT;    // kspace_style `tree_lateral`
  int tree_ranks_mode_ = TREE_RANKS_WORLD;      // kspace_style `tree_ranks`
  int tree_lanes_ = 1;                          // kspace_style `tree_lanes`
  // True when RBDMK_TREE_MODES overrode the deck's keywords (banner only).
  bool tree_modes_env_ = false;
  // Refuse, collectively and by name, any mode combination that is parsed but
  // not implemented yet -- so a campaign cell that asks for Task 5's or Task
  // 6's mode fails loudly instead of quietly measuring Task 4's. Called from
  // settings() (deck keywords) and again from setup() (after the env override).
  void check_tree_modes_supported();
  // D1's campaign env override: RBDMK_TREE_MODES="scatter=node,lanes=4".
  // Parsed on EVERY rank and then EQUALITY-checked collectively -- pack the
  // resolved mode enums + K into an int vector, MPI_Allreduce MIN and MAX,
  // abort on any component mismatch BEFORE any communication [C9]. The
  // RBDMK_TREE_STATS LOR pattern is NOT sufficient for a multi-valued knob:
  // LOR agrees that SOMEBODY set it, not on WHAT they set.
  void read_tree_modes_env();

  // What exchange_for_step() decided for THIS step. It returns a struct rather than a bare
  // pointer because the tree backend needs the excursion (to size its regions) and has no
  // legacy exchange object at all, and because the resolution itself is now a per-step
  // decision worth naming.
  struct StepExchangeContext {
    // The legacy box-coefficient exchange, or null. Null on one rank, under EXCH_IMAGES,
    // and under EXCH_TREE -- the tree backend replaces this object rather than configuring it.
    RbdmkBoxExchange *legacy = nullptr;
    // The largest distance any owned atom in the WORLD lies outside its own subdomain,
    // minimized over periodic images. ALLREDUCED, hence identical on every rank. Valid on
    // every call (it is the rank-local value when no reduction is needed, i.e. one rank or
    // EXCH_IMAGES). Under EXCH_TREE it is DERIVED from excursion_norm below (see there) and
    // is reporting-only.
    double excursion_global = 0.0;
    // The same quantity PER AXIS and NORMALIZED to the box (e/prd[d]), measured against the
    // RATIONAL slab faces p/P rather than against domain->sublo, and in the u = xw/prd frame
    // the binning itself uses. ALLREDUCED per axis.
    //
    // WHY A SECOND, DIFFERENT MEASUREMENT AND NOT A DIVISION OF THE FIRST [O1]. The tree's
    // producer coverage is now TIGHT: it is the cell range of the real interval
    // [p/P - e, (p+1)/P + e] widened by one ulp, so the ulp of slop between LAMMPS's actual
    // sublo and the uniform slab p/P the schedule assumes is no longer absorbed by a spare
    // whole cell. Measuring the excursion in exactly the frame and against exactly the faces
    // the coverage is derived from removes that discrepancy at the source instead of padding
    // for it: the two sides then differ by at most the one ulp the pad is specified to cover.
    // Only populated under EXCH_TREE (nothing else reads it).
    double excursion_norm[3] = {0.0, 0.0, 0.0};
    // The exact batch-digest min/max check was carried by the excursion MAX reduction.
    // False for paths that do not enter that reduction, so the far stage keeps its guard.
    bool batch_identity_checked = false;
    // The backend actually used this step -- a COPY of exch_resolved_, which the FIRST setup()
    // after the kspace_style command decided and which is sticky from then on, across steps AND
    // across `run` commands (M9). EXCH_AUTO never appears here; the legacy face-neighbour
    // family appears as EXCH_ADAPTIVE (it used to be labelled EXCH_HALO, which was a lie about
    // which object served the step and became an actively confusing one once `halo` and `auto`
    // could resolve differently).
    //
    // WHY IT IS FROZEN -- NOT PER STEP, AND NOT PER RUN EITHER. The tree's leaf binning (cell_of on
    // normalized coordinates) and the legacy E-grid's binning (floor((x+rc)/h_l)) provably
    // disagree for atoms sitting at certain cell-boundary binades -- a real, backend-independent
    // artifact of the two index frames, established twice (D1/D2, and written up in
    // docs/superpowers/reports/2026-08-03-rbdmk-all-in-one.md §16.3), not a
    // defect in either. Both answers are correct for their own coordinates, so switching backend
    // BETWEEN two steps of one trajectory would move such an atom's near-field contribution
    // discontinuously: a force jump with no physical cause. `run 100 / balance ... / run 100`
    // is ONE trajectory, so a per-`run` re-decision is the same hazard at a coarser cadence --
    // which is why the freeze is per kspace_style and not per setup(). exchange_for_step()
    // checks every step that the backend has not been re-decided under it, and aborts
    // collectively if it has; setup() polices the `run` boundary.
    int resolved = EXCH_ADAPTIVE;
  };

  int me, nprocs;

  // parsed settings
  double eps;         // splitting accuracy
  double rc;          // root-cube width r_c IN EFFECT (== rc_user_ unless the box was rescaled)
  double rc_user_;    // r_c as given on the kspace_style line
  double npt_margin_; // 'npt_margin': fractional headroom on the residual pair's list cutoff
  int n_per_leaf;     // target particles per leaf
  int pF;             // far-field batch size
  int p;              // near-field tail batch size
  int head_n;         // deterministic head box radius in integer mode space; <0 = off
  // ---- `near exact`: the per-box FFT grid channel (hybrid DMK Phase 1) ----
  // One RbdmkGridProd per near level, built in setup() (non-copyable/non-movable, hence
  // unique_ptr); grid_box_ is the box they were built for, checked every compute().
  bool near_exact_ = false;
  int grid_w_ = RBDMK_GRID_IS_FP32 ? 9 : 10;    // ES kernel width (10 in the FP64 oracle build)
  double grid_sigma_ = 1.263; // requested oversampling
  std::vector<std::unique_ptr<RbdmkGridProd>> grid_;
  double grid_box_[3] = {0.0, 0.0, 0.0};
  int exch_mode;      // what the USER asked for: one of the EXCH_* above (may be EXCH_AUTO)

  // What exch_mode RESOLVED to. Written exactly once, by the FIRST setup() after the
  // kspace_style command, and never again -- not on a later setup() and not mid-run.
  // Equal to exch_mode for every value except EXCH_AUTO, which resolves to EXCH_TREE or
  // EXCH_ADAPTIVE. Every near-field dispatch site reads THIS, not exch_mode. See
  // StepExchangeContext::resolved above for why it must not move within a trajectory.
  int exch_resolved_ = EXCH_ADAPTIVE;

  // False until the FIRST setup() resolves exch_resolved_; true forever after, for the life of
  // this RBDMK object. A `kspace_style` command constructs a new object (Force::create_kspace),
  // so "for the life of the object" is exactly "until the user asks for a new solver" -- which
  // is the only point at which re-deciding the backend is not a mid-trajectory flip. See
  // setup() for why once-per-setup() would NOT have been a sufficient freeze.
  bool exch_resolved_valid_ = false;

  // The backend this run started on: a copy of exch_resolved_ re-taken at every setup(). The
  // per-step detector in exchange_for_step() compares exch_resolved_ against it, i.e. it asks
  // "has the backend been re-decided under the running trajectory" -- a question about code,
  // with an invariant answer. It deliberately does NOT ask whether the RULE's answer has moved:
  // that quantity changes legitimately whenever `fix balance` touches comm->layout, and
  // checking it aborted healthy runs (see the detector's comment).
  int exch_resolved_pin_ = EXCH_ADAPTIVE;

  // What resolve_exchange_mode() returned at the most recent setup(). PRODUCTION READS THIS
  // NOWHERE. It exists so -DRBDMK_RED_SNAPSHOT_DETECTOR can restore the detector's original,
  // defective fresh-rule-vs-snapshot comparison in two lines and thereby prove in.reflip's
  // mode-C gate is not vacuous. Same pattern, and same justification, as LatSrc::shift.
  int exch_rule_snapshot_ = EXCH_ADAPTIVE;

  // The `auto` -> tree rule's one measured constant: the largest number of tree LEAF CELLS per
  // MPI rank at which the campaign establishes the tree as the faster backend. Derivation,
  // sources and the full measured table are in resolve_exchange_mode() in rbdmk.cpp -- do not
  // change this number without re-running the A/B it comes from.
  static constexpr double kAutoTreeMaxLeavesPerRank = 12.0;

  // Leaf cells (RbdmkTreeGeom's near-leaf level, i.e. nroot[d] << (L-1) per axis) divided by
  // the rank count. Meaningless and returns 0 when tree.L < 1; callers gate on that first.
  double tree_leaves_per_rank() const;

  // The resolution rule itself, pure: reads exch_mode, nprocs, comm->layout and tree, and
  // returns the backend that WOULD be chosen from the current state. Its answer is authoritative
  // exactly once -- in the first setup(), which stores it in exch_resolved_. Later setup() calls
  // still evaluate it, but only to report that the preference has moved (the frozen choice is
  // kept) and to police the one case where the frozen choice has become ILLEGAL.
  int resolve_exchange_mode() const;

  // derived
  int L;              // uniform tree depth
  double box[3];      // orthorhombic box lengths
  double volume;      // cell volume

  // ---- isotropic box scaling (NPT) ----
  // The topology is fixed in FRACTIONAL coordinates: nroot, L and both integer mode
  // sets are frozen at the last full setup(), and r_c, h_leaf, k, kappa scale with the
  // box. Every term of the energy is then homogeneous of degree -1 under x -> s*x,
  // box -> s*box, so -dU/dV at fixed scaled coordinates is U/(3V): the global virial
  // is U/3 on each diagonal (compute()), and pair coul/rbdmk tallies the matching
  // scaled-split virial for the residual. See setup_rescale().
  bool setup_full_done_ = false;      // a full setup() has run since the last init()
  const char *kdump_prefix_ = nullptr; // local diagnostic path, cached during full setup
  bool kdump_any_ = false;           // any rank needs global energy for its diagnostic
  double box_ref_[3] = {0.0, 0.0, 0.0};    // box at that full setup(): rescale reference
  double rc_ref_ = 0.0;               // rc at that full setup()
  int nroot_sticky_[3] = {0, 0, 0};   // nroot of the last full setup(); survives init()
  bool npt_tracking_ = false;         // setup_rescale() has run: r_c follows the box from now
                                      // on, for the life of this kspace_style
  double h_list_ = 0.0;               // largest h_leaf the pair's neighbour list covers
  std::vector<double *> pair_cuts_;   // cut_coul of EVERY rbdmk residual (sub)style
  void setup_rescale();
  bool box_size_fix_present() const;

  // LAMMPS-independent engine pieces (unit-tested standalone)
  RbdmkKernels kernels;
  RbdmkTree tree;
  RbdmkFar far;
  RbdmkNear near;

  // Distributed near field (specs/2026-08-04-rbdmk-mpi-design.md, S3b). Re-pointed at the
  // current decomposition every step by exchange_for_step(), because subdomain bounds are not
  // guaranteed to survive a run.
  // comm->grid2proc flattened; rebuilt each step with the rest of the exchange geometry.
  std::vector<int> rank_map_;
  RbdmkAutoExchange auto_;
  RbdmkHaloExchange halo_;
  RbdmkAllreduceExchange allred_;

  // Returns the exchange decision for this step, after COLLECTIVELY re-checking the
  // decomposition-dependent preconditions. See StepExchangeContext above.
  StepExchangeContext exchange_for_step(double excursion_local, const double exc_norm_local[3]);

  // comm->grid2proc flattened to (i*procgrid[1] + j)*procgrid[2] + k -- the SAME flattening
  // RbdmkTreeGeom::rank_id uses, which is what lets the tree schedule's cart space and the
  // legacy exchange's grid coordinates share one array. Built in setup() (the tree comm
  // objects need it at init time) and refreshed every step by exchange_for_step(), because a
  // decomposition is not guaranteed to hold still for a whole run.
  void build_rank_map();

  // ---- tree near-field backend (specs/2026-08-07-tree-nearfield-mpi) ----
  // All of this is inert unless `exchange tree` was requested. tree_ready_ is false when the
  // near field has no levels at all (tree.L == 0, i.e. n_per_leaf >= natoms): that is a legal
  // configuration, not an error -- the near field is legitimately empty and the far field
  // still runs -- so setup() records it instead of aborting.
  RbdmkTreeGeom treegeom_;
  RbdmkTreeSchedule treesched_;    // shared topology: scalar- and p-independent
  // The leaf wire, shared by both channels [O3]. One envelope per directed edge
  // per phase per step carries BOTH channels' payloads in segregated blocks, so
  // the leaf message count is a function of the topology and not of the channel
  // count. With only one active channel it is the Task 3 protocol unchanged, and
  // the fused call sequence below collapses to the old one -- ask
  // `leaftrans_.nclients()` if you need to know which, rather than caching the
  // answer in a second member that can go stale against it.
  RbdmkLeafTransport leaftrans_;
  // IS THE SAMPLED TAIL A CHANNEL AT ALL, decided ONCE in setup() [O3].
  //
  // It cannot be decided per step from `nbatch.empty()`, and it cannot be
  // decided from `p > 0` either, because those two disagree in a LEGAL
  // configuration: when the head covers all of M_D+ there is no complement to
  // sample, so `sample_tail` returns an empty batch on EVERY step even though
  // `p` is positive (setup() logs exactly that as "tail batch p=N unused"). A
  // registration keyed on `p > 0` would then put a dead 2*nlev*p-wide block in
  // every fused envelope AND leave the routing primary without an input field.
  //
  // The predicate is therefore the one setup() already evaluates for its own
  // message: the tail exists iff p > 0 AND the head did not swallow the whole
  // near-field mode set. It is a function of (p, head_n, the mode table) only,
  // so it is identical on every rank and constant for the run -- which is what
  // the fused packet's static-layout rule requires.
  bool tail_active_ = false;
  RbdmkTreeComm<float> treecomm_tail_;
  // BOTH channels at FP32 in a production build [OWNER OVERRIDE 2026-08-10]:
  // RbdmkHeadScalar is `float` unless the binary was built with
  // -DRBDMK_HEAD_FP64_ORACLE, so a default build never instantiates a
  // double-precision head channel at all -- there is no runtime branch to take
  // and nothing to accidentally call. rbdmk_simd.h states the policy, the
  // precision rule, and where the (mandatory) double phase reduction lives.
  RbdmkTreeComm<RbdmkHeadScalar> treecomm_head_;
  // D2 (tree-comm-opt): node identity, built ONCE (on the FIRST call to
  // init_tree_channels(), guarded by nodemap_built_) -- unlike the tree
  // schedule, which set_excursion() may rebuild every epoch, rank<->node/
  // socket membership is a property of the machine, not of the coverage,
  // and does not need re-deriving on every rebuild. Threaded into
  // leaftrans_/treecomm_tail_/treecomm_head_ right after it is built.
  RbdmkNodeMap nodemap_;
  bool nodemap_built_ = false;
  // D8/R3 (tree-comm-opt Task 6): the PER-UNIVERSE view of nodemap_ over
  // tree_comm_, which is what the lateral relay's node map must be under
  // `tree_ranks owners` (membership INTERSECT the universe; lanes and deputies
  // from the universe only, so a rank that never calls the relay can never be
  // chosen as a lane). Built only on tree members, only under `owners`, and cached
  // on the SPLIT GENERATION it was built from -- never on the tree_comm_ handle
  // value, which is not an identity across free/re-split because MPI recycles
  // handle values (Task 6 review: that was a reproducible hang across a
  // change_box; see init_tree_channels() and
  // RbdmkTreeSchedule::tree_comm_gen()). -1 means "never built".
  RbdmkNodeMap nodemap_tree_;
  long long nodemap_tree_gen_ = -1;
  // D8: the measured cost of the mode's one added collective. Accumulated over
  // the epoch calls (see init_tree_channels(): only the first one splits) and
  // printed in the banner, so "MPI_Comm_split is not free" is a number in every
  // log rather than a caveat in a report.
  double tree_split_ms_ = 0.0;
  int tree_split_calls_ = 0;
  // Per-step leaf fields. leaf_* are the PARTIALS this rank injects, in_* are the accumulated
  // incoming payloads the scatter delivers back. Members, not locals, for the reason the
  // scratch block below documents: their hash buckets and flat arrays survive begin_step().
  RbdmkLeafField<float> leaf_tail_, in_tail_;
  RbdmkLeafField<RbdmkHeadScalar> leaf_head_, in_head_;
  // Twist tables, 27*p complex<float> each. REBUILT EVERY LEVEL EVERY STEP for the tail --
  // twist_factors depends on the batch, and the tail batch is redrawn every step -- and every
  // level every step for the head too, which is redundant (the head batch is fixed) but costs
  // 27*|H| complex multiplies against a level that costs |H| per atom, and one rule ("the
  // table belongs to the level and the batch") is worth more than the saving.
  std::vector<std::complex<float>> twt_, twh_;
  bool tree_ready_ = false;

  // ---- §17 instrumentation (env RBDMK_TREE_STATS=1, read ONCE in setup()) ----
  //
  // OFF IS A NO-OP. Every accumulation below sits inside `if (tree_stats_)`, so
  // with the variable unset the instrumented build executes the same instructions
  // the uninstrumented one did: no MPI_Wtime calls, no adds, no branch that was not
  // already there for the tree/legacy split. The counters INSIDE RbdmkTreeComm are
  // a different matter -- they were always unconditional and are already paid for.
  //
  // WALL TIMERS, PER PHASE, ACCUMULATED OVER THE RUN. Each member is this rank's
  // SUM over the steps of one `run`; the reduction to MAX over ranks happens once,
  // in the print, because MAX-per-step would need a collective per step. Per-step
  // figures in the table are these divided by tstat_steps_.
  //
  // WHICH TIMER MEANS WHAT (the split is the point -- a "lateral" number that
  // silently included the twist-table rebuild, or a "wait" that included packing,
  // would be the wrong measurement under a right-looking name):
  //   t_inject   the PARTICLE-side injectors, near.inject_tail/inject_head only.
  //   t_reduce   RbdmkTreeComm::reduce_leaves, the producer->owner exchange.
  //   t_upward   RbdmkTreeComm::upward, whole stage, both channels.
  //   t_twist    near.twist_factors -- rebuilt per level per step, and NOT part of
  //              the lateral stage even though it sits in the same loop.
  //   t_lateral  RbdmkTreeComm::lateral, whole stage, summed over levels. The three
  //              below are its INTERNAL split, taken from the phase counters, and
  //              t_lat_pack + t_lat_wait + t_lat_o2i should account for essentially
  //              all of t_lateral -- the table prints the residual so that a claim
  //              like "it is all wait" can be checked rather than assumed.
  //   t_lat_pack   packing + posting the sends (stats.lat[l].t_pack).
  //   t_lat_wait   the MPI_Waitall alone (stats.lat[l].t_wait).
  //   t_lat_o2i    the O2I arithmetic: local half + remote half
  //                (stats.lat[l].t_local + .t_unpack), which is where the twist
  //                multiplies actually happen. The local half ALSO covers the
  //                zeroing of I(l) and the one-pass resolution of the source
  //                pointers, because those sit inside the same timed region in
  //                rbdmk_tree_comm.cpp -- they are O(nodes) memsets and pointer
  //                writes against O(27*nodes*p) complex multiplies, so the label
  //                is honest, but it is not a pure multiply count.
  //   t_downward RbdmkTreeComm::downward, whole stage.
  //   t_scatter  RbdmkTreeComm::scatter_leaves, whole stage.
  //   t_eval     near.eval_from_incoming, the ONE particle loop.
  //   t_far      the far field's local work plus exposed reduction wait. With overlap,
  //              the independent tree work between post and wait is counted only above.
  bool tree_stats_ = false;
  // Runtime A/B controls, collectively agreed in setup(). Default to the new schedule;
  // exporting either as 0 on any rank safely disables it on every rank.
  bool tree_overlap_ = true;
  bool tree_reduce_merge_ = true;
  // D14/[C22] [tree-comm-opt Task 2]: RBDMK_TREE_STATS_VERBOSE, read the same
  // way as RBDMK_TREE_STATS (once in setup(), LOR-agreed collectively) --
  // gates the node-pair matrices ONLY (they are big: nnodes^2 longs x4).
  // D14's clock calibration runs whenever tree_stats_ is on, independent of
  // this flag; it is cheap (a few reps of point-to-point pings, once per
  // setup()) and its own diagnostic value (first-post skew) does not need
  // the matrices.
  bool tree_stats_verbose_ = false;
  RbdmkClockCalib clock_calib_;
  RbdmkNodePairMatrix node_matrix_;
  // D14/[C22]: set whenever the RBDMK_TREE_STATS_VERBOSE block (setup(),
  // once per `run` command) decides verbose is on; cleared the first time
  // init_tree_channels() actually (re-)initializes node_matrix_. THIS is
  // what makes the matrix a PER-`run` total and not a per-EPOCH one:
  // init_tree_channels() runs once from setup() AND again, mid-run, from
  // compute() on every set_excursion() rebuild (see this class's own doc
  // at init_tree_channels()) -- without this flag, a mid-run rebuild would
  // re-init() (zero) the matrix and silently drop every message it had
  // already accumulated that run.
  bool node_matrix_reset_pending_ = false;
  long long tstat_steps_ = 0;
  double t_far_ = 0, t_inject_ = 0, t_reduce_ = 0, t_upward_ = 0, t_twist_ = 0;
  // t_lat_post_ added 2026-08-14: the phase table accumulated pack/wait/O2I and
  // claimed in its own footnote that those "should account for `lateral`". They
  // do not -- t_post (the Irecv/Isend calls themselves) was in none of them, and
  // on an np=8 run it is 0.2631 of 0.8318 ms/step, ~32% of the phase and its
  // LARGEST single component after the wait. It was visible only as the
  // "lateral residual" line, which reads like a rounding check rather than the
  // headline term it is. Report 9.5 measures that term at 0.5-0.9 us per posted
  // message and O4-LAT attacks it, so it needs a name.
  double t_lateral_ = 0, t_lat_pack_ = 0, t_lat_wait_ = 0, t_lat_o2i_ = 0, t_lat_post_ = 0;
  double t_downward_ = 0, t_scatter_ = 0, t_eval_ = 0;
  void tree_stats_report();
  // (Re)size both channels against the CURRENT treesched_. Called from setup() and again from
  // compute() whenever set_excursion() reports that it rebuilt the schedule: a rebuild
  // invalidates every peer-indexed buffer inside RbdmkTreeComm (a new coverage can produce the
  // same peer COUNT with a different peer SET), and the comm layer refuses to run rather than
  // silently address stale slots. The rebuild decision is driven by an already-Allreduced
  // excursion, so it is identical on every rank and this collective re-init cannot split the
  // world.
  void init_tree_channels();

  // The whole tree near field for one step: excursion -> schedule -> inject -> fused reduce ->
  // per-channel interior -> fused scatter -> one particle evaluation. Called from compute() in
  // place of the two legacy evaluator loops, and ONLY from there; it is a named block, not a
  // reusable service. It writes through `pot`/`force` (compute()'s accumulators) and returns
  // nothing -- the energy assembly, the self term and the force write stay in compute() where
  // every backend shares them.
  void compute_near_tree(const StepExchangeContext &ctx, const double *xw, const double *q,
                         int nlocal, const std::vector<NearMode> &nbatch, double *pot,
                         double *force, MPI_Request *far_request = nullptr);

  // Drain the independent far reduction and apply it before the near particle loop,
  // retaining the original far-then-near floating-point accumulation order.
  void complete_far_request(MPI_Request &request, const double *xw, const double *q,
                            int nlocal, double *pot, double *force);

  // Reported ONCE per run, the first step on which any owned atom is found outside its
  // subdomain. Without it there is no way to tell from a log whether a test actually exercised
  // the strayed-atom path or merely never produced one -- which is how the first version of
  // the G4 gate passed while testing only in-cell atoms.
  bool stray_reported_ = false;

  // The same, for the tree backend's excursion path, which the legacy report above cannot
  // cover: exchange_for_step() returns before it under EXCH_TREE. Reported once, on the first
  // step with a nonzero excursion, whether or not the coverage had to grow -- "the tight
  // regions absorbed it" is exactly as much of a result as a rebuild, and a log with neither
  // line means the strayed-atom path was never exercised at all (which is what the G4 gate
  // asserts against).
  bool tree_exc_reported_ = false;

  // Batch-identity gate G1: a 32-bit digest of the drawn far+near batches. Every rank must
  // draw bit-identical batches (rbdmk_seed is counter-based on the timestep, so they do) and
  // the whole estimator is silently wrong if that ever stops holding.
  double batch_digest() const;
  void batch_identity_failure(long long digest, long long minimum, long long maximum);

  // ---- persistent per-step scratch ----
  // These were function-locals in compute(), so every step malloc'd, page-faulted
  // and freed ~8.4 MB at N=51345 -- and I_E_ (the periodic image halo, ~173k
  // Image = 5.5 MB) was grown from EMPTY by push_back, so it also reallocated and
  // memcpy'd its way up through ~18 doublings each step. Measured: the
  // p-independent floor of the Kspace section at L=80 was 20.45 ms/step, larger
  // than PPPM's entire k-space solve, while the actual sampling cost only
  // ~0.24 ms per pF and ~0.84 ms per pN.
  //
  // Holding them as members keeps the capacity across steps: resize()/assign()
  // on an already-large vector reuses the buffer, and build_images()'s existing
  // out.clear() finally does what it was written to do. The topology is static
  // (init_topology at setup), so nothing here needs to be rebuilt -- only refilled.
  std::vector<double> xw_;       // wrapped coordinates, 3N
  std::vector<double> pot_;      // per-atom potential, N
  std::vector<double> force_;    // per-atom force accumulator, 3N
  std::vector<Image> I_E_;       // periodic image halo
  std::vector<FarMode> fbatch_;
  std::vector<NearMode> nbatch_;
  // Far-field structure factors, 2*pF entries each (partial then reduced). Members so the
  // per-step Allreduce buffers are not reallocated every step.
  //
  // RbdmkFarScalar is the FAR CHANNEL'S dtype (rbdmk_far.h): float in a production
  // build, double under -DRBDMK_FAR_FP64_ORACLE. So this buffer, the kernels that fill
  // it and the MPI datatype in compute() are all one decision and cannot drift apart --
  // an FP32 far field with an MPI_DOUBLE reduction would read 2x the bytes it owns.
  std::vector<RbdmkFarScalar> sf_local_, sf_global_;
  // The head mode set is FIXED (it depends only on eps/nz, not on positions), so it
  // is built once in setup() and reused every step -- rebuilding it per step would
  // reintroduce exactly the per-step allocation churn documented above.
  std::vector<NearMode> hbatch_;
};

}    // namespace LAMMPS_NS

#endif
#endif
