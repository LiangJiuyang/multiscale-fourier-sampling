// Gate for Task 4 (docs/superpowers/plans/2026-08-06-pdmk-nodeowner-impl.md, 4b-4d): the WHOLE
// static node-owner pipeline -- P1, P2, O2I, P3, sequenced by RbdmkNodeComm::run() -- checked
// against an independent serial reference, with strayed atoms in the MAIN sweep rather than in a
// test of their own.
//
// WHY A SECOND MPI GATE, GIVEN test_nodep2.cpp. That file checks every owned and ghost SLOT on its
// own, deliberately before O2I existed, because a 27-point sum is the wrong instrument for finding
// a ghost with the right value and the wrong phase. This file is the opposite instrument and needs
// to be: it checks the aggregate a caller actually consumes, end to end, including the two passes
// (P1, P3) that move data between ranks that do NOT own a node and the ones that do. Neither
// subsumes the other; a P2 bug shows up here as a diffuse error over every node, and a P1/P3
// routing bug is invisible there.
//
// ---------------------------------------------------------------------------------------------
// THE PHYSICS THIS FILE DEFINES (energy/force evaluation is NOT part of rbdmk_nodecomm, so the
// formula is stated here and computed identically on both sides; what is under test is DELIVERY
// and INDEXING, not a kernel this module owns):
//
//   x^w_i        atom i's CURRENT position wrapped into [0,L) on every axis. Everything phase-like
//                uses the wrapped position, which is what makes the periodic twist meaningful:
//                the value of the same node seen one box length away is exp(-i kappa . (s.L))
//                times the value seen at home, and that is exactly RbdmkNodeComm's twist table.
//   A(i)         the node x^w_i falls in, id = ((c0*n1)+c1)*n2+c2, c_d = floor(x^w_id / h).
//   Q_m(A)       = sum over atoms with A(i)==A of  q_i * exp(-i kappa_m . x^w_i).
//   I_m(A)       = sum over the 27 offsets delta of  [prod_d twist_d(nshift_d)] * Q_m(wrap(A+delta)),
//                  twist_d(+1) = exp(-i kappa_md L_d), twist_d(-1) = its conjugate, twist_d(0)=1.
//                  The translation operator T is identically 1 (plan Task 4).
//   E_i          = q_i * Re[ sum_m w_m * I_m(A(i)) * exp(+i kappa_m . x^w_i) ]
//   F_i,d        = -dE_i/dx_d with I held fixed (node membership is piecewise constant in x, so
//                  this is the exact derivative of the expression above)
//                = q_i * sum_m w_m * kappa_m,d * Im[ I_m(A(i)) * exp(+i kappa_m . x^w_i) ]
//                  (from Re[i*u] = -Im[u]).
//   w_m          a fixed positive per-mode weight, distinct per mode, defined in mode_weight().
//
// The MPI path computes E_i and F_i from C.incoming(touch_index(A(i))); the reference computes
// them from its own I table. Node ASSIGNMENT (position -> node id) is caller-side and therefore
// shared by both -- rbdmk_nodecomm never sees a position -- and that is stated rather than hidden:
// the property this file gates about strayed atoms is not "the node is computed right", it is
// "the node of a strayed atom is reachable through its OWNER's schedule", which is checked
// directly by counting touch-index lookup misses (must be 0) and would fire loudly if
// rbdmk_build_touch's expansion were wrong.
//
// ---------------------------------------------------------------------------------------------
// THE INDEPENDENT SERIAL REFERENCE (plan 4c) calls NOTHING from rbdmk_nodecomm and NOTHING from
// rbdmk_nodeown. It re-derives, in FP64 from the GLOBAL atom list:
//   - node membership          floor(x^w/h) here, not RbdmkNodeGrid
//   - the node id              node_id() here, not RbdmkNodeGrid::id
//   - the periodic wrap/shift  twrap()/tshift() here, not RbdmkNodeGrid::wrap/nshift
//   - the twist                std::cos/sin of -s*kappa_d*L_d directly, not
//                              rbdmk_twist_axis_fp64's fmod-reduced table
//   - Q and I                  a plain triple loop over every node of the whole grid
// THAT DUPLICATION IS DELIBERATE AND MUST NOT BE REFACTORED AWAY. If the reference called the
// production wrap, a sign error there would cancel between the code under test and the thing
// testing it -- the single most likely way this gate could pass while the answer is wrong.
//
// AND THE REFERENCE IGNORES owner_rank ENTIRELY. It works from x_current alone. That is the
// property under test: which rank happens to own an atom must not change the answer.
//
// ---------------------------------------------------------------------------------------------
// STRAYED ATOMS ARE IN THE MAIN SWEEP (plan 4b). Every configuration generates, and COUNTS, five
// classes, and asserts each is non-empty -- a class with zero atoms is an untested class, not a
// pass (Task 3's class-coverage counters, same idiom):
//   static     x_current == x_rebuild exactly; the node does not change.
//   interior   x_current and x_rebuild lie in DIFFERENT ranks' subdomains, no periodic wrap.
//              Constructed at every interior cut of every axis with pg[d] >= 2. THE ONE CLASS WITH
//              A CAPABILITY PREDICATE: at pg == 1x1x1 there is no interior processor boundary to
//              cross, so the assertion flips to "must be zero" there, exactly like test_nodep2's
//              two-sided sparse-axis assertion, which makes the sweep its own control.
//   seam1/2/3  the periodic seam crossed on exactly one / two (edge) / three (corner) axes.
// Every displacement satisfies ||x_current - x_rebuild||_2 <= max_excursion (GC 7), asserted per
// atom with a live counter, and the schedule is built with that same max_excursion. Atoms that
// merely move without changing rank or wrapping are counted as "other" and are not asserted on.
//
// ---------------------------------------------------------------------------------------------
// COMPARISON ORDER (plan 4d): Q per node, then I per node, then per-atom energy and force, each
// with its OWN worst error on the per-configuration line so a failure localises. Six numbers:
//   Q     owned slots     Qown_[s] vs reference Q[owned[s]]           -- P1 delivery + accumulate
//   Qc    extended cells  cell_vec(u) vs phase*reference Q[wrapped]   -- P2 (localises a ghost)
//   I     owned slots     result_vec(s) vs reference I[owned[s]]      -- O2I
//   Iin   touch entries   incoming(k) vs reference I[touch[k]]        -- P3 delivery
//   E, F  local atoms     from incoming() vs from the reference       -- indexing, end to end
// Reported as worst |difference| divided by the worst |reference| of the same quantity over the
// whole configuration (both reduced with MPI_MAX first, then divided, so the ratio is global and
// not a per-rank artefact). FP64 build gates at 1e-12, the default float-wire build at 1e-5.
//
// ---------------------------------------------------------------------------------------------
// RED CONTROLS (GC 9). Two kinds, as in test_nodep2.cpp.
//
//   (a) Is the CHECKER sensitive at all? Two live floors per configuration, both derived from the
//       reference and neither from the production path:
//         twist sensitivity   max |I - I_with_every_twist_forced_to_1| must exceed 1e-3, or the
//                             geometry has stopped producing seam crossings and the twist has
//                             stopped being tested -- which looks exactly like a pass.
//         remote production   the number of LOCAL atoms whose node is owned by a DIFFERENT rank
//                             must be positive whenever np > 1. This is the quantity the two
//                             route REDs bite on; if it were zero, P1 and P3 would be moving
//                             nothing and dropping a route would be undetectable.
//
//   (b) Are P1/O2I/P3 doing the work? Three standing compile-time controls in
//       src/KSPACE/rbdmk_nodecomm.cpp (three rows of the plan's Task 5 table, implemented here
//       because they are properties of the code this task adds):
//         -DRBDMK_RED_DROP_PRODUCER  one P1 producer omitted -- the first non-self route's
//                                    received partials are discarded. Needs a node with >= 2
//                                    touching ranks.
//         -DRBDMK_RED_DROP_CONSUMER  one P3 consumer omitted -- the first non-self route's
//                                    received results are discarded. Needs a target node touched
//                                    by a non-owner rank.
//         -DRBDMK_RED_NO_P2          the owner<->owner stage skipped. Needs an owned target node
//                                    whose stencil reaches a node owned by another rank -- or,
//                                    at np=1, simply the periodic wrap, which is also a ghost.
//       The three twist REDs owned by Task 3 (-DRBDMK_RED_NO_TWIST, -DRBDMK_RED_TWIST_SIGN,
//       -DRBDMK_RED_TWIST_ONE_AXIS) also fire here, and the two schedule REDs
//       (-DRBDMK_RED_ROUTE_TRANSPOSE, -DRBDMK_RED_RING_SWAP) fire in rbdmk_nodeown.cpp. Each must
//       make this file exit non-zero; see red_nodecomm.sh for the mechanised check and
//       docs/superpowers/reports/2026-08-06-pdmk-nodeowner-step12.md Sec4 for the recorded
//       firing configuration and blind spot of each.
//
//       RECORDED BLIND SPOTS (documented, not passes -- plan Task 5's "rank counts or
//       decompositions where a RED cannot fire are documented"). Task 5 inherits these rows, so
//       the STRUCTURAL CONDITION is stated, not just the world size it happened to show up at:
//
//         DROP_PRODUCER, DROP_CONSUMER   need at least one NON-SELF route, i.e. np >= 2. Blind at
//                                        np = 1, where the only route is the self route and these
//                                        two controls act on the message paths.
//         RBDMK_RED_RING_SWAP            needs an axis with **>= 3 active owner blocks**. The
//                                        injection swaps prev_pos = (pos-1+m)%m with
//                                        next_pos = (pos+1)%m (rbdmk_nodeown.cpp), and AT m == 2
//                                        THOSE TWO ARE THE SAME VALUE, so the swap is the
//                                        identity -- the control is blind on every axis with
//                                        m <= 2, not merely on ax_self axes. Consequence in this
//                                        file's sweep: blind at np = 1 and np = 2 entirely, and
//                                        at np = 4 it fires only on the three grids with a
//                                        coordinate of 4 (1x1x4, 1x4x1, 4x1x1) and not on
//                                        1x2x2 / 2x1x2 / 2x2x1, i.e. 36 of 72 configurations.
//         RBDMK_RED_ROUTE_TRANSPOSE      needs **procgrid[1] > 1**, and nothing else. The injected
//                                        index is (oc1*pg1 + oc0)*pg2 + oc2 against the correct
//                                        (oc0*pg1 + oc1)*pg2 + oc2, whose difference is
//                                        (pg1-1)*(oc1-oc0)*pg2 -- identically zero when pg1 == 1,
//                                        whatever pg0 and pg2 are. Measured exactly that way:
//                                        every grid with pg[1] > 1 fails (including 2x2x2, where
//                                        pg[0] == pg[1]) and every grid with pg[1] == 1 passes --
//                                        12/36 at np=2, 36/72 at np=4, 72/120 at np=8, 144/216 at
//                                        np=12. An earlier revision of this comment guessed the
//                                        condition was pg[0] != pg[1]; measuring it contradicted
//                                        that, which is why it is measured and not reasoned about.
//
//       NO_P2 and the three twist controls fire at np = 1 as well, because the periodic wrap is a
//       ghost fill even there.
//
//   (c) The four controls THIS task (Task 5) owns, about the strayed-atom / schedule-expansion
//       machinery -- the other six rows of the plan's table were each built by an earlier task for
//       its own gate and are only carried through here (see (a)/(b) above):
//         -DRBDMK_RED_NO_DELTA          rbdmk_nodeown.cpp: max_excursion forced to 0 inside
//                                       rbdmk_build_touch. Detected by an internal
//                                       processor-boundary crossing smaller than the true
//                                       max_excursion (the `interior` class) -- the producing
//                                       rank's touch set shrinks to its own un-expanded interval
//                                       and no longer reaches the node the atom strayed into, a
//                                       touch-index miss (tag TOUCH_MISS). Needs an axis with
//                                       nproc >= 2 for there to be an interior boundary.
//         -DRBDMK_RED_NO_WRAP           rbdmk_nodeown.cpp: the expanded slab tested against a node
//                                       directly, without wrapping it into [0,L) first. Detected by
//                                       a periodic-face crossing (`seam1/2/3`) whose OWNER sits near
//                                       one end of a >= 2-rank axis and needs the wrapped touch of
//                                       the node at the OTHER end to still find the atom -- also a
//                                       touch-index miss (tag TOUCH_MISS). Blind whenever every
//                                       axis has exactly one rank (np = 1): the whole-axis special
//                                       case is untouched by this injection and dominates.
//         -DRBDMK_RED_NODE_FROM_OWNER   test-harness injection, here in node_coord_from_owner():
//                                       an atom's node is clamped into the axis-aligned block its
//                                       OWNER rank (by rebuild-time position) currently owns,
//                                       instead of read from its actual current position. There is
//                                       nothing in rbdmk_nodecomm/rbdmk_nodeown to corrupt for this
//                                       one -- the file header states plainly that module never
//                                       sees a position. Caught by the EXISTING Q/I/Iin comparisons
//                                       (tag Q, cascading to I/Iin), not a new assertion: the
//                                       atom's charge lands in the owner's block instead of its
//                                       true node, so the true node's Q comes out short and the
//                                       owner's own node gets an unearned extra. Needs a strayed
//                                       atom AND an owner whose block is a proper subset of the
//                                       axis -- blind at np = 1, where a lone rank's block already
//                                       spans the whole axis and clamping is a no-op.
//         -DRBDMK_RED_EAGER_MIGRATE     test-harness injection, in producer_rank_of() and the
//                                       `claims` decision built on it in run_config's `loc`-building
//                                       loop. FAITHFUL MODEL (task-5 fix round; a review caught an
//                                       earlier revision that moved the atom's DATA along with the
//                                       producer DECISION, which was self-consistent and completely
//                                       undetectable -- Q/Qc/I/Iin/E/F all stayed at FP64 roundoff):
//                                       the decision (which rank the CURRENT position says should
//                                       produce) is now evaluated against where the atom's DATA
//                                       actually lives (a.owner_rank, unmoved, exactly as in real
//                                       LAMMPS between reneighbour steps) -- when they disagree,
//                                       NEITHER rank produces the atom and its contribution is
//                                       silently lost. TWO independent detectors, per the task-5
//                                       fix-round review: (1) the ordinary Q/I/E/F comparisons (tag
//                                       Q and cascading), now genuinely tripped because a real
//                                       contribution went missing; and (2) CLAIM_PARTITION, a
//                                       realised-delivery-partition check -- every rank reports
//                                       which atom ids it actually put in its own `loc`
//                                       (claim_here[], Allreduced into claim_count[]), and every
//                                       atom must be claimed by EXACTLY ONE rank and that rank must
//                                       be its true owner (claim_from_owner[] == 1) -- which is
//                                       exactly "the OLD owner receives the incoming vector and owns
//                                       the per-atom output slot" observed through the delivery path
//                                       itself, not through re-deriving the injected decision
//                                       function (which is what the deleted `producer_mismatch`
//                                       counter did, and which the review showed was tautological:
//                                       disabling the REAL detector left it as the only thing firing,
//                                       and it fires on every crossing regardless of whether
//                                       anything downstream is actually broken). Needs an interior
//                                       or seam crossing that actually changes rank-of-position,
//                                       i.e. np >= 2 -- blind at np = 1, where rank-of-position is
//                                       constant and `claims` never disagrees with a.owner_rank.
//       Each is accepted only against a NAMED configuration observed to fire; see
//       test/rbdmk/red_nodecomm.sh and the Task 5 report for the exact np/grid/geometry recorded
//       for every one of the ten controls, inherited and Task-5-owned alike, AND the specific
//       tag(s) (see CHECK_TAG, near the top of this file) red_nodecomm.sh now requires for each --
//       a nonzero exit is no longer sufficient on its own (task-5 fix round).
//
// ALLOCATION (GC 10, acceptance-14). Global operator new/delete are replaced with a counting pair
// and the SECOND run() call is asserted to perform zero C++ allocations. Honest scope, unchanged
// from test_nodep2.cpp: it counts operator new, so it covers every allocation this project's code
// can make (every buffer is a std::vector) but NOT malloc called directly from inside Open MPI's C
// implementation. The claim gated is "RbdmkNodeComm::run allocates nothing".
//
// COVERAGE SWEEP. For the world size it is launched with, this file enumerates EVERY ordered
// factorisation of nproc into a 3D process grid (ordered, because the three P2 passes are not
// symmetric), crosses it with six node geometries -- nroot {4,6,5} and {3,4,7} at levels 0, 1 and
// 2, rc = 1 -- and with uniform and monotone-skewed cuts. The plan's named grids 1x1x1, 2x1x1,
// 2x2x1, 2x2x2, 3x2x2 and 4x3x2 are produced at np = 1, 2, 4, 8, 12 and 24 respectively; every np
// also produces a grid containing a 1, and np >= 4 produces a sparse axis (pg[d] > n[d], smallest
// n[d] in the sweep being 3 from nroot={3,4,7} at level 0). DOCUMENTED BLIND SPOT: np = 6 produces
// NONE of the six named grids, because none of them has 6 as its product -- it still runs its own
// six factorisations, and the named-grid counter is asserted to be zero there rather than skipped.
// Which named grids and which classes actually ran is COUNTED at runtime and printed, never
// claimed in a comment.

#include "check.h"
#include "rbdmk_nodecomm.h"
#include "rbdmk_nodeown.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

using namespace LAMMPS_NS;

// ---------------------------------------------------------------------------------------------
// Counting global operator new/delete. See test_nodep2.cpp for the -Wmismatched-new-delete note:
// operator new here returns malloc'd storage and every delete overload frees it, which is a
// correctly matched pair GCC's per-call-site check cannot see.
// ---------------------------------------------------------------------------------------------
static long g_allocs = 0;
static bool g_alloc_watch = false;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"

void* operator new(std::size_t n) {
  if (g_alloc_watch) ++g_allocs;
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void* operator new[](std::size_t n) {
  if (g_alloc_watch) ++g_allocs;
  void* p = std::malloc(n ? n : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

#pragma GCC diagnostic pop

namespace {

const double TWOPI = 6.283185307179586476925287;

int g_me = 0, g_np = 1;
int g_configs = 0;

// Task 6 (run_nodeown_tests.sh's EXTENDED suite, R2 Sec11 "multiple random mode batches"): kappa
// and the mode weights were, before this, a SINGLE fixed deterministic sequence -- every run of
// this binary exercised exactly the same phase content, so a defect that only shows up for some
// kappa values (a degenerate ratio, a coincidental cancellation) had exactly one chance to be hit.
// g_mode_seed shifts BOTH sequences by a large per-seed offset in make_kappa/mode_weight below,
// read once in main() from RBDMK_MODE_SEED (unset or "0" reproduces today's exact numbers -- this
// is a widening of coverage, not a change to what seed 0 means). One binary invocation is one
// "batch"; the extended suite runs this binary at a few different seeds to get "multiple" of them.
long g_mode_seed = 0;

// ---------------------------------------------------------------------------------------------
// Machine-readable per-assertion tags (task-5 fix round, review finding "the runner cannot tell
// which assertion fired"). Every CHECK_TRUE in run_config below is replaced with CHECK_TAG(cond,
// tag), which does exactly what CHECK_TRUE does (same FAIL line, same g_failures increment) and
// ADDITIONALLY appends `tag` to g_fired_tags whenever `cond` is false. g_fired_tags is reset to
// empty at the top of every run_config call and folded into that configuration's PASS/FAIL
// summary line at the end (" | tags:..."), so a driver script can grep ONE line per configuration
// for the set of assertions that actually tripped, rather than inferring "something failed" from
// a nonzero exit code alone -- which is exactly the gap the reviewer's experiment on
// RBDMK_RED_EAGER_MIGRATE exposed (disabling the WRONG assertion still exited non-zero, via an
// unrelated one, and nothing in the runner's output could have told the difference).
//
// Every assertion this tags is rank-invariant (same comment as the block below), so every rank
// computes the identical tag set for a given configuration; rank 0's local g_fired_tags is
// therefore globally representative without any extra communication.
std::string g_fired_tags;
// `cond` is evaluated twice (once here, once inside CHECK_TRUE) rather than cached in a temporary,
// so that CHECK_TRUE's own #cond stringification in the printed FAIL line is unaffected -- every
// condition passed to this macro is a cheap, side-effect-free comparison, so the double evaluation
// costs nothing that matters in a test.
#define CHECK_TAG(cond, tag) \
  do { \
    if (!(cond)) { \
      if (!g_fired_tags.empty()) g_fired_tags += ","; \
      g_fired_tags += (tag); \
    } \
    CHECK_TRUE(cond); \
  } while (0)

// ---- the independent reference's own primitives ---------------------------------------------
// Deliberate duplicates of RbdmkNodeGrid::wrap / nshift / id (see the file header).
int twrap(int i, int n) {
  int m = i % n;
  return m < 0 ? m + n : m;
}
int tshift(int i, int n) { return i < 0 ? -1 : (i >= n ? 1 : 0); }
long node_id(const int w[3], const int n[3]) { return ((long) w[0] * n[1] + w[1]) * n[2] + w[2]; }

uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  uint64_t z = x;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
double u01(uint64_t h) { return (double) (h >> 11) * (1.0 / 9007199254740992.0); }

// Non-axis-aligned wavevectors, all three components nonzero, kappa_d*L_d = 2*pi*alpha with
// alpha = 1.15 + 0.7*frac(k*phi) on the golden-ratio low-discrepancy sequence, k = 3*mode+axis.
// Distinct for every (mode, axis), never an integer and never within 0.15 of one, so |twist-1|
// >= 0.92 on every axis of every mode: no axis factor can be dropped, swapped for another axis's,
// or conjugated without moving the answer, and no two modes share a phase relationship.
void make_kappa(int nmode, const double L[3], std::vector<double>& kappa) {
  const double PHI = 0.6180339887498949;
  kappa.assign((size_t) 3 * nmode, 0.0);
  for (int m = 0; m < nmode; ++m)
    for (int d = 0; d < 3; ++d) {
      // g_mode_seed's offset is an INTEGER shift of k along the same irrational sequence, which
      // preserves both properties the file header's guarantee depends on: frac((k+shift)*phi) is
      // still equidistributed (phi is irrational, the sequence has no period), so alpha is still
      // in [1.15, 1.85] and still >= 0.15 from the nearest integer, for ANY integer k. Distinct
      // seeds land on different, but equally well-behaved, points of the same sequence.
      const long k = 3L * m + d + 3L * nmode * g_mode_seed;
      double f = (double) k * PHI;
      f -= std::floor(f);
      kappa[3 * m + d] = TWOPI * (1.15 + 0.7 * f) / L[d];
    }
}

// Per-mode real weight in the energy sum. Distinct and O(1), on a second low-discrepancy
// sequence so it is uncorrelated with kappa: a weight that happened to be constant would let a
// permutation of the mode index pass.
double mode_weight(int m) {
  // Same integer-shift argument as make_kappa's g_mode_seed comment: shifting m by a per-seed
  // offset stays on the same irrational (1/phi^2) rotation, so f is still equidistributed in
  // [0,1) and w_m is still in [0.4, 1.2] and still distinct per mode within one seed.
  const long mm = (long) m + 977L * g_mode_seed;
  double f = (double) mm * 0.7548776662466927;    // 1/phi^2, a different irrational rotation
  f -= std::floor(f);
  return 0.4 + 0.8 * f;
}

// ---- cut arrays ------------------------------------------------------------------------------
// CUT_SKEWED is the plan's "non-uniform cuts": monotone, strictly ascending, and NOT aligned with
// node boundaries, which is what makes ordinary (non-strayed) atoms land in nodes owned by a
// neighbouring rank and therefore makes P1/P3 carry real traffic even before anything strays.
enum CutStyle { CUT_UNIFORM = 0, CUT_SKEWED = 1 };

std::vector<double> make_cuts(int nproc, double L, CutStyle style) {
  std::vector<double> cut((size_t) nproc + 1);
  for (int i = 0; i <= nproc; ++i) {
    const double f = (double) i / (double) nproc;
    cut[(size_t) i] = (style == CUT_SKEWED) ? L * (f + 0.2 * f * (1.0 - f)) : L * f;
  }
  return cut;
}

struct Geom {
  const char* name;
  int nroot[3];
  int level;
};

// ---------------------------------------------------------------------------------------------
// The plan's test-atom model (4b), verbatim. owner_rank comes from x_rebuild; x_current
// determines the node and may lie outside the owner's subdomain, and may lie outside [0,L)
// entirely (it is stored UNWRAPPED so the seam classification below can see the crossing).
// ---------------------------------------------------------------------------------------------
struct TestAtom {
  long id;
  int owner_rank;
  double x_rebuild[3];
  double x_current[3];
  double charge;
};

enum AtomClass { CL_STATIC = 0, CL_INTERIOR, CL_SEAM1, CL_SEAM2, CL_SEAM3, CL_OTHER, NCLASS };
const char* CLASS_NAME[NCLASS] = {"static", "interior", "seam1", "seam2", "seam3", "other"};
const char* CLASS_SHORT[NCLASS] = {"st", "ix", "s1", "s2", "s3", "ot"};
long g_class_total[NCLASS] = {0, 0, 0, 0, 0, 0};

// Processor-grid coordinate of a coordinate on axis d, from the cut array alone. Requires
// x in [0,L); callers that might have a wrapped-out coordinate must wrap it first.
int coord_of_pos(double x, const std::vector<double>& cut, int nproc) {
  int r = 0;
  while (r + 1 < nproc && x >= cut[(size_t) (r + 1)]) ++r;
  return r;
}

int rank_of_pos(const double x[3], const std::vector<double> cut[3], const int pg[3],
                const std::vector<int>& rmap) {
  const int c0 = coord_of_pos(x[0], cut[0], pg[0]);
  const int c1 = coord_of_pos(x[1], cut[1], pg[1]);
  const int c2 = coord_of_pos(x[2], cut[2], pg[2]);
  return rmap[(size_t) (c0 * pg[1] + c1) * pg[2] + c2];
}

// Inverse of run_config's identity flattening (rmap[(i*pg[1]+j)*pg[2]+k] = (i*pg[1]+j)*pg[2]+k),
// used both for this rank's own myloc and (below) for decoding an atom's owner_rank into a
// per-axis coordinate. Valid ONLY because this file always builds that identity map -- a general
// (non-identity) rank_of_gridcoord would need an actual inverse table, which is what
// test_nodesched.cpp's non-identity coverage is for, not this one.
void coord_of_rank(int r, const int pg[3], int c[3]) {
  c[0] = r / (pg[1] * pg[2]);
  c[1] = (r / pg[2]) % pg[1];
  c[2] = r % pg[2];
}

// ---------------------------------------------------------------------------------------------
// STANDING RED CONTROL: -DRBDMK_RED_NODE_FROM_OWNER (plan Task 5's table, row 3). Injected HERE,
// not in rbdmk_nodeown.cpp/rbdmk_nodecomm.cpp, because there is nothing in that module to corrupt
// -- the file header states it plainly: "node ASSIGNMENT (position -> node id) is caller-side...
// rbdmk_nodecomm never sees a position". This models a caller (the LAMMPS integration layer this
// module does not include) that infers an atom's node from the axis-aligned block its OWNER rank
// (by rebuild-time position) currently owns, instead of from the atom's actual CURRENT position --
// clamping the true per-axis node coordinate into the owner's own [blo,bhi] whenever they diverge.
// A no-op whenever c[] already lies inside the owner's block, which is always true when the owner
// rank's processor cut spans the WHOLE axis (nproc==1 there), hence BLIND at np=1 on every axis:
// with one rank per axis the owner's block IS the whole grid on that axis and there is nothing
// outside it to clamp away from. Detected by a strayed atom (interior or seam class) whose true
// node, after moving, falls outside the block the atom's OWNER still owns -- caught not by a new
// assertion but by the existing Q/I/Iin comparisons: the atom's charge is deposited (via the
// touch index computed from the clamped, wrong node) into the OWNER's own block instead of the
// node it actually occupies, so the true node's Q comes out short and the clamped node's Q comes
// out with an extra, unearned contribution -- both already-asserted (tag "Q", see CHECK_TAG below).
// ---------------------------------------------------------------------------------------------
#ifdef RBDMK_RED_NODE_FROM_OWNER
void node_coord_from_owner(int owner_rank, const RbdmkOwnerAxis ax[3], const int pg[3], int c[3]) {
  int oc[3];
  coord_of_rank(owner_rank, pg, oc);
  for (int d = 0; d < 3; ++d) {
    const int pos = ax[d].pos_of_rank(oc[d]);
    if (pos < 0) continue;    // owner owns nothing on this axis; nothing to clamp into
    if (c[d] < ax[d].blo[pos]) c[d] = ax[d].blo[pos];
    else if (c[d] > ax[d].bhi[pos]) c[d] = ax[d].bhi[pos];
  }
}
#endif

// ---------------------------------------------------------------------------------------------
// STANDING RED CONTROL: -DRBDMK_RED_EAGER_MIGRATE (plan Task 5's table, row 4). Also a
// test-harness injection, per the same reasoning as NODE_FROM_OWNER above: rbdmk_nodecomm and
// rbdmk_nodeown never assign atom ownership at all, so a bug about WHEN ownership is reassigned
// can only live in the caller. The correct model (TestAtom::owner_rank, set once from
// x_rebuild) holds an atom at its OLD owner between schedule rebuilds -- the entire point of the
// static node-owner design and its strayed-atom handling.
//
// This function returns only the DECISION -- which rank the current position says should be
// responsible -- not by itself the producer. Under the RED it computes that decision from the
// atom's CURRENT position, exactly as if a reneighbour had already happened. FIRST REVISION OF
// THIS CONTROL (superseded, task-5 fix round): run_config used this decision directly to pick
// which rank's `loc` the atom landed in, silently moving the atom's DATA along with the decision.
// That is self-consistent -- nothing downstream can tell the difference -- and it was measured to
// leave Q, Qc, I, Iin, E and F all at FP64 roundoff. A review caught this: the only thing that
// fired was a since-deleted counter that re-derived this very function and compared it to
// owner_rank, with no communication and no delivery path involved -- tautological, not a control.
//
// THE FIX (still here): run_config's `claims` decision (see the loop building `loc`) now keeps the
// atom's DATA where it actually lives in a real LAMMPS integration between reneighbour steps --
// a.owner_rank -- and only lets a rank produce the atom if THAT rank's own decision (via this
// function) agrees with where the data is. When they disagree (the atom crossed a boundary), NO
// rank produces it: the would-be new producer does not have the data, and the true data holder has
// deferred to a decision that says it is no longer responsible. The contribution is silently lost,
// which is what real eager migration actually does and is observable in Q (see the fix-round
// report). This function is unchanged; only how its return value is USED changed.
// ---------------------------------------------------------------------------------------------
int producer_rank_of(const TestAtom& a, const std::vector<double> cut[3], const int pg[3],
                     const std::vector<int>& rmap, const double L[3]) {
#ifdef RBDMK_RED_EAGER_MIGRATE
  double xw[3];
  for (int d = 0; d < 3; ++d) {
    double t = std::fmod(a.x_current[d], L[d]);
    if (t < 0.0) t += L[d];
    xw[d] = t;
  }
  return rank_of_pos(xw, cut, pg, rmap);
#else
  (void) cut;
  (void) pg;
  (void) rmap;
  (void) L;
  return a.owner_rank;
#endif
}

// Wrap into [0,L) and give the node coordinate. Caller-side by nature: rbdmk_nodecomm never sees
// a position, so this one function serves both the MPI path and the reference (see the file
// header's note on what that does and does not leave untested).
void node_coord(const double x[3], const double L[3], double h, const int n[3], double xw[3],
                int c[3]) {
  for (int d = 0; d < 3; ++d) {
    double t = std::fmod(x[d], L[d]);
    if (t < 0.0) t += L[d];
    xw[d] = t;
    int ci = (int) std::floor(t / h);
    if (ci < 0) ci = 0;
    if (ci >= n[d]) ci = n[d] - 1;    // only reachable through floating-point at t just under L
    c[d] = ci;
  }
}

int classify(const TestAtom& a, const double L[3], const std::vector<double> cut[3],
             const int pg[3], const std::vector<int>& rmap) {
  int nseam = 0;
  bool moved = false;
  for (int d = 0; d < 3; ++d) {
    if (a.x_current[d] != a.x_rebuild[d]) moved = true;
    if (a.x_current[d] < 0.0 || a.x_current[d] >= L[d]) ++nseam;
  }
  if (!moved) return CL_STATIC;
  if (nseam == 1) return CL_SEAM1;
  if (nseam == 2) return CL_SEAM2;
  if (nseam == 3) return CL_SEAM3;
  const int r0 = rank_of_pos(a.x_rebuild, cut, pg, rmap);
  const int r1 = rank_of_pos(a.x_current, cut, pg, rmap);
  return (r0 != r1) ? CL_INTERIOR : CL_OTHER;
}

// ---------------------------------------------------------------------------------------------
// The atom set. Identical on every rank (pure function of the configuration, no communication),
// so the reference is identical everywhere and a disagreement is never an initialisation artefact.
// Every displacement is inside the L2 ball of radius max_exc, which is GC 7's contract and the
// precondition rbdmk_build_touch's L-infinity expansion is built to cover.
// ---------------------------------------------------------------------------------------------
void gen_atoms(const std::vector<double> cut[3], const int pg[3], const std::vector<int>& rmap,
               const double L[3], double max_exc, uint64_t seed, int nrandom,
               std::vector<TestAtom>& A) {
  A.clear();
  A.reserve((size_t) nrandom + 128);
  uint64_t s = seed;
  auto U = [&]() {
    s = splitmix64(s);
    return u01(s);
  };
  auto push = [&](const double xr[3], const double dx[3]) {
    TestAtom a;
    a.id = (long) A.size();
    a.charge = 2.0 * U() - 1.0;
    for (int d = 0; d < 3; ++d) {
      a.x_rebuild[d] = xr[d];
      a.x_current[d] = xr[d] + dx[d];
    }
    a.owner_rank = rank_of_pos(a.x_rebuild, cut, pg, rmap);
    A.push_back(a);
  };
  // A coordinate comfortably inside the box on axis d, used for the axes a constructed atom is
  // NOT meant to cross. 0.1*L .. 0.9*L, so a zero displacement there can never wrap.
  auto inside = [&](int d) { return 0.1 * L[d] + 0.8 * L[d] * U(); };

  // 1. Bulk random atoms with random displacements uniformly directed and of magnitude in
  //    [0, max_exc]. These are the population; the constructed atoms below only guarantee the
  //    named classes are non-empty, they are not the bulk of the test.
  for (int t = 0; t < nrandom; ++t) {
    double xr[3], dx[3], v[3];
    double nn = 0.0;
    for (int d = 0; d < 3; ++d) xr[d] = U() * L[d] * 0.999999;
    for (int d = 0; d < 3; ++d) {
      v[d] = 2.0 * U() - 1.0;
      nn += v[d] * v[d];
    }
    nn = std::sqrt(nn);
    if (nn < 1e-12) nn = 1.0;
    const double mag = max_exc * U();
    for (int d = 0; d < 3; ++d) dx[d] = v[d] / nn * mag;
    push(xr, dx);
  }

  // 2. STATIC: no displacement at all. The null case the plan names.
  for (int t = 0; t < 12; ++t) {
    double xr[3];
    const double dx[3] = {0.0, 0.0, 0.0};
    for (int d = 0; d < 3; ++d) xr[d] = U() * L[d] * 0.999999;
    push(xr, dx);
  }

  // 3. SEAM crossings on exactly 1, 2 and 3 axes. del is chosen so the WORST case (three axes at
  //    once) still satisfies ||dx||_2 = del*sqrt(3) = 0.693*max_exc <= max_exc.
  const double del = 0.4 * max_exc;
  auto seam_axis = [&](double* xr, double* dx, int d, int sgn) {
    if (sgn == 0) {
      xr[d] = 0.5 * del;    // steps out through the low face
      dx[d] = -del;
    } else {
      xr[d] = L[d] - 0.5 * del;    // steps out through the high face
      dx[d] = +del;
    }
  };
  for (int d = 0; d < 3; ++d)
    for (int sgn = 0; sgn < 2; ++sgn)
      for (int rep = 0; rep < 3; ++rep) {
        double xr[3], dx[3] = {0.0, 0.0, 0.0};
        for (int e = 0; e < 3; ++e) xr[e] = inside(e);
        seam_axis(xr, dx, d, sgn);
        push(xr, dx);
      }
  const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  for (int p = 0; p < 3; ++p)
    for (int sg = 0; sg < 4; ++sg)
      for (int rep = 0; rep < 2; ++rep) {
        double xr[3], dx[3] = {0.0, 0.0, 0.0};
        for (int e = 0; e < 3; ++e) xr[e] = inside(e);
        seam_axis(xr, dx, pairs[p][0], sg & 1);
        seam_axis(xr, dx, pairs[p][1], (sg >> 1) & 1);
        push(xr, dx);
      }
  for (int sg = 0; sg < 8; ++sg)
    for (int rep = 0; rep < 2; ++rep) {
      double xr[3], dx[3] = {0.0, 0.0, 0.0};
      for (int e = 0; e < 3; ++e) xr[e] = inside(e);
      for (int d = 0; d < 3; ++d) seam_axis(xr, dx, d, (sg >> d) & 1);
      push(xr, dx);
    }

  // 4. INTERIOR processor-boundary crossings, one pair per interior cut per axis, in both
  //    directions. e is small enough that x_rebuild and x_current land on opposite sides of THAT
  //    cut and inside the two adjacent intervals (e < 0.4 * the narrowest interval on the axis),
  //    and 2e <= 0.8*max_exc so the displacement is inside the ball. No axis wraps: an interior
  //    cut is strictly inside (0,L) and e is far smaller than the distance to either end.
  for (int d = 0; d < 3; ++d) {
    if (pg[d] < 2) continue;
    double minw = L[d];
    for (int r = 0; r < pg[d]; ++r)
      minw = std::min(minw, cut[d][(size_t) (r + 1)] - cut[d][(size_t) r]);
    const double e = 0.4 * std::min(max_exc, minw);
    for (int r = 1; r < pg[d]; ++r)
      for (int rep = 0; rep < 2; ++rep) {
        double xr[3], dx[3] = {0.0, 0.0, 0.0};
        for (int f = 0; f < 3; ++f) xr[f] = inside(f);
        const double c = cut[d][(size_t) r];
        xr[d] = (rep == 0) ? c - e : c + e;
        dx[d] = (rep == 0) ? +2.0 * e : -2.0 * e;
        push(xr, dx);
      }
  }
}

// ---------------------------------------------------------------------------------------------
// The independent serial reference. Reads x_current and charge; IGNORES owner_rank. Calls nothing
// from rbdmk_nodeown or rbdmk_nodecomm -- see the file header for why that duplication is the
// point.
// ---------------------------------------------------------------------------------------------
struct Ref {
  std::vector<std::complex<double>> Q;      // nnode * nmode
  std::vector<std::complex<double>> I;      // nnode * nmode, with the twist
  double twist_sensitivity = 0.0;           // max |I - I_with_every_twist_forced_to_1|
};

void build_reference(const std::vector<TestAtom>& atoms, const int n[3], double h,
                     const double L[3], const std::vector<double>& kappa, int nmode, Ref& R) {
  const long N = (long) n[0] * n[1] * n[2];
  R.Q.assign((size_t) N * nmode, std::complex<double>(0.0, 0.0));
  R.I.assign((size_t) N * nmode, std::complex<double>(0.0, 0.0));

  for (const TestAtom& a : atoms) {
    double xw[3];
    int c[3];
    node_coord(a.x_current, L, h, n, xw, c);
    const long nid = node_id(c, n);
    std::complex<double>* q = &R.Q[(size_t) nid * nmode];
    for (int m = 0; m < nmode; ++m) {
      const double ph =
          -(kappa[3 * m] * xw[0] + kappa[3 * m + 1] * xw[1] + kappa[3 * m + 2] * xw[2]);
      q[m] += a.charge * std::complex<double>(std::cos(ph), std::sin(ph));
    }
  }

  // Per-axis phase factors, computed directly and NOT through rbdmk_twist_axis_fp64. kappa_d*L_d
  // is 2*pi*alpha with alpha < 2 by construction, so a direct cos/sin is exact enough to be an
  // oracle for a table that does reduce mod 2*pi.
  std::vector<std::complex<double>> axf((size_t) 3 * 3 * nmode);
  for (int d = 0; d < 3; ++d)
    for (int sh = -1; sh <= 1; ++sh)
      for (int m = 0; m < nmode; ++m) {
        const double ang = -(double) sh * kappa[3 * m + d] * L[d];
        axf[(size_t) ((d * 3 + sh + 1) * nmode + m)] =
            std::complex<double>(std::cos(ang), std::sin(ang));
      }
  // The 27 stencil phase products, keyed by the shift triple. Precomputed only to keep the node
  // loop affordable at level 2 -- it is the same product of the same three factors either way.
  std::vector<std::complex<double>> pr((size_t) 27 * nmode);
  for (int p0 = 0; p0 < 3; ++p0)
    for (int p1 = 0; p1 < 3; ++p1)
      for (int p2 = 0; p2 < 3; ++p2)
        for (int m = 0; m < nmode; ++m)
          pr[(size_t) (((p0 * 3 + p1) * 3 + p2) * nmode + m)] =
              axf[(size_t) ((0 * 3 + p0) * nmode + m)] * axf[(size_t) ((1 * 3 + p1) * nmode + m)] *
              axf[(size_t) ((2 * 3 + p2) * nmode + m)];

  double sens = 0.0;
  std::vector<std::complex<double>> flat((size_t) nmode);    // twist-free companion, per node
  for (int i = 0; i < n[0]; ++i)
    for (int j = 0; j < n[1]; ++j)
      for (int k = 0; k < n[2]; ++k) {
        const int cc[3] = {i, j, k};
        const long A = node_id(cc, n);
        std::complex<double>* out = &R.I[(size_t) A * nmode];
        for (int m = 0; m < nmode; ++m) flat[(size_t) m] = std::complex<double>(0.0, 0.0);
        for (int a = 0; a < 3; ++a) {
          const int r0 = i + a - 1, w0 = twrap(r0, n[0]), s0 = tshift(r0, n[0]);
          for (int b = 0; b < 3; ++b) {
            const int r1 = j + b - 1, w1 = twrap(r1, n[1]), s1 = tshift(r1, n[1]);
            for (int c = 0; c < 3; ++c) {
              const int r2 = k + c - 1, w2 = twrap(r2, n[2]), s2 = tshift(r2, n[2]);
              const int ww[3] = {w0, w1, w2};
              const std::complex<double>* q = &R.Q[(size_t) node_id(ww, n) * nmode];
              const std::complex<double>* f =
                  &pr[(size_t) (((s0 + 1) * 3 + (s1 + 1)) * 3 + (s2 + 1)) * nmode];
              for (int m = 0; m < nmode; ++m) {
                out[m] += f[m] * q[m];
                flat[(size_t) m] += q[m];    // the same sum with every twist forced to 1
              }
            }
          }
        }
        for (int m = 0; m < nmode; ++m) {
          const double e = std::max(std::fabs(out[m].real() - flat[(size_t) m].real()),
                                    std::fabs(out[m].imag() - flat[(size_t) m].imag()));
          if (e > sens) sens = e;
        }
      }
  R.twist_sensitivity = sens;
}

// ---- error bookkeeping -----------------------------------------------------------------------
// worst absolute difference, and the worst magnitude of the REFERENCE for the same quantity. The
// two are reduced separately with MPI_MAX and divided afterwards, so the reported ratio is a
// global relative error and not a per-rank artefact of whichever rank happened to hold the
// largest value.
struct Err {
  double worst = 0.0, scale = 0.0;
  void add(double got, double ref) {
    const double e = std::fabs(got - ref);
    if (e > worst) worst = e;
    const double s = std::fabs(ref);
    if (s > scale) scale = s;
  }
};

enum ErrId { E_Q = 0, E_QC, E_I, E_IIN, E_ENE, E_FOR, NERR };
const char* ERR_NAME[NERR] = {"Q", "Qc", "I", "Iin", "E", "F"};

// ---------------------------------------------------------------------------------------------
// One configuration.
// ---------------------------------------------------------------------------------------------
void run_config(const Geom& gm, const int pg[3], CutStyle style, int nmode, double tol,
                const char* wire, int& n_named_seen, int named_mask) {
  const int before = g_failures;
  g_fired_tags.clear();    // one configuration's worth of tags; folded into its summary line below
  const double rc = 1.0;    // plan 4d: rc = 1

  RbdmkNodeGrid g;
  g.init(gm.nroot, rc, gm.level);
  const int n[3] = {g.n[0], g.n[1], g.n[2]};
  const double L[3] = {n[0] * g.h, n[1] * g.h, n[2] * g.h};
  // GC 7's max_excursion, used BOTH to build the schedule and to bound every displacement below.
  // 0.9 * h is deliberately more than half a node: a strayed atom routinely lands two nodes away
  // from where it was, so the touch expansion has to be doing real work, not rounding.
  const double max_exc = 0.9 * g.h;

  // Identity flattening; test_nodesched.cpp already gates a non-identity rank_of_gridcoord.
  std::vector<int> rmap((size_t) pg[0] * pg[1] * pg[2]);
  for (int i = 0; i < pg[0]; ++i)
    for (int j = 0; j < pg[1]; ++j)
      for (int k = 0; k < pg[2]; ++k)
        rmap[(size_t) (i * pg[1] + j) * pg[2] + k] = (i * pg[1] + j) * pg[2] + k;
  int myloc[3];
  coord_of_rank(g_me, pg, myloc);

  std::vector<double> cut[3];
  RbdmkOwnerAxis ax[3];
  RbdmkNodeSchedule sched;
  std::vector<double> kappa;
  std::vector<std::complex<double>> tw((size_t) 6 * nmode);
  RbdmkNodeComm C;

  // EVERYTHING THAT CAN THROW GOES IN HERE, AND THE VERDICT IS REACHED COLLECTIVELY.
  // rbdmk_build_owner_axis, rbdmk_build_touch and RbdmkNodeComm::init all report a geometry they
  // cannot execute by throwing std::runtime_error. Letting that escape would end the whole sweep
  // on an uncaught exception -- and worse, if it escaped on SOME ranks only, the survivors would
  // deadlock in the next collective. So the throw is caught, turned into a flag, and the flag is
  // Allreduced BEFORE any further collective: either every rank continues or every rank reports
  // this configuration as failed and returns.
  //
  // This is not a hypothetical path. -DRBDMK_RED_ROUTE_TRANSPOSE reaches it: the transposed peer
  // map makes the self route's up_touch and down_owned differ in length, which init() detects and
  // names. Before this handler existed that control "fired" by killing the process, which is a
  // much weaker signal than a reported per-configuration failure -- it cannot say WHICH grids
  // detect it, and it cannot distinguish a detected injection from an unrelated crash.
  int threw = 0;
  std::string threw_what;
  try {
    for (int d = 0; d < 3; ++d) {
      cut[d] = make_cuts(pg[d], L[d], style);
      rbdmk_build_owner_axis(ax[d], pg[d], cut[d].data(), n[d], L[d]);
      rbdmk_build_touch(ax[d], max_exc, L[d]);
    }
    sched.build(g, ax, pg, myloc, rmap.data());
    make_kappa(nmode, L, kappa);
    rbdmk_twist_axis_fp64(kappa.data(), nmode, L, tw.data());
    C.init(g, sched, nmode, tw.data(), MPI_COMM_WORLD);
  } catch (const std::exception& e) {
    threw = 1;
    threw_what = e.what();
  }
  int any_threw = 0;
  MPI_Allreduce(&threw, &any_threw, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (any_threw) {
    CHECK_TAG(any_threw == 0, "INIT_THREW");
    ++g_configs;
    if (named_mask) ++n_named_seen;
    if (g_me == 0)
      std::printf("FAIL np=%d pg=%dx%dx%d %s %s | THREW on %d rank(s): %s | wire=%s | tags:%s\n",
                  g_np, pg[0], pg[1], pg[2], gm.name, style == CUT_UNIFORM ? "unif" : "skew",
                  any_threw, threw_what.empty() ? "(not on rank 0)" : threw_what.c_str(), wire,
                  g_fired_tags.empty() ? "-" : g_fired_tags.c_str());
    return;
  }

  // ---- atoms -----------------------------------------------------------------------------
  const uint64_t seed = splitmix64(((uint64_t) gm.nroot[0] * 131 + (uint64_t) gm.nroot[2]) * 7919 +
                                   (uint64_t) gm.level * 101 + (uint64_t) style * 17 +
                                   (uint64_t) (pg[0] * 100 + pg[1] * 10 + pg[2]) * 1000003ull);
  std::vector<TestAtom> atoms;
  gen_atoms(cut, pg, rmap, L, max_exc, seed, 700, atoms);

  // Class coverage, and the GC 7 displacement bound. Both computed from the global atom list, so
  // every rank gets the same numbers and no reduction is needed.
  long cls[NCLASS] = {0, 0, 0, 0, 0, 0};
  long over_excursion = 0;
  for (const TestAtom& a : atoms) {
    ++cls[classify(a, L, cut, pg, rmap)];
    double r2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      const double dd = a.x_current[d] - a.x_rebuild[d];
      r2 += dd * dd;
    }
    if (std::sqrt(r2) > max_exc * (1.0 + 1e-12)) ++over_excursion;
  }
  for (int c = 0; c < NCLASS; ++c) g_class_total[c] += cls[c];

  // ---- fill partials -----------------------------------------------------------------------
  auto touch_index = [&](long nid) -> int {
    const std::vector<long>::const_iterator it =
        std::lower_bound(sched.touch.begin(), sched.touch.end(), nid);
    if (it == sched.touch.end() || *it != nid) return -1;
    return (int) (it - sched.touch.begin());
  };

  // Which local atoms this rank produces for, and where. Resolved once: the touch index is a pure
  // function of the atom's current position and this rank's schedule, and re-deriving it inside
  // the timed refill would only add noise.
  struct Local {
    int k;                   // touch index of the atom's node, -1 if not reachable (a failure)
    double xw[3];
    double q;
    long nid;
  };
  std::vector<Local> loc;
  long touch_miss = 0, remote_produced = 0;
  // Realised-partition tracking (task-5 fix round; see the assertion below and the file header's
  // EAGER_MIGRATE paragraph). claim_here[i] / claim_owner_here[i] are THIS rank's local view of
  // "did I actually put atom i in my own `loc`" and "...and am I also its true (rebuild-time)
  // owner" -- 0/1 per rank, Allreduced with SUM after this loop so every rank learns, per atom,
  // how many ranks claimed it and whether the true owner was among them. This observes the
  // REALISED delivery partition (who actually calls C.incoming() for the atom), not a re-evaluation
  // of the decision function that assigns it -- the distinction the review round's finding turned
  // on: a detector built only from re-deriving producer_rank_of() and comparing it to owner_rank
  // fires on every crossing regardless of whether anything downstream is actually broken.
  std::vector<int> claim_here((size_t) atoms.size(), 0), claim_owner_here((size_t) atoms.size(), 0);
  for (const TestAtom& a : atoms) {
    const int prod = producer_rank_of(a, cut, pg, rmap, L);
#ifdef RBDMK_RED_EAGER_MIGRATE
    // FAITHFUL MODEL (task-5 fix round). The ORIGINAL version of this control moved the producer
    // DECISION to the current-position owner while silently moving the atom's DATA along with it
    // -- self-consistent, hence undetectable in Q/I/E/F (measured: all six stayed at FP64
    // roundoff). Real eager migration is not self-consistent: the decision changes the instant the
    // atom crosses a boundary, but the atom's DATA -- its charge and position, in a real LAMMPS
    // integration -- stays wherever comm->exchange() last put it, i.e. a.owner_rank, until the
    // NEXT reneighbour. So here: the would-be new producer (`prod`, when it differs from
    // a.owner_rank) does not have the data to act on, and the true data holder (a.owner_rank) has
    // deferred to a decision that says it is no longer responsible. NEITHER produces the atom, and
    // its contribution is silently lost -- exactly the real, observable defect the control claims
    // to model (verified in the fix-round report: Q now diverges from the reference).
    const bool claims = (prod == a.owner_rank) && (a.owner_rank == g_me);
#else
    const bool claims = (prod == g_me);
#endif
    if (claims) claim_here[(size_t) a.id] = 1;
    if (claims && a.owner_rank == g_me) claim_owner_here[(size_t) a.id] = 1;
    if (!claims) continue;
    Local l;
    int c[3];
    node_coord(a.x_current, L, g.h, n, l.xw, c);
#ifdef RBDMK_RED_NODE_FROM_OWNER
    node_coord_from_owner(a.owner_rank, ax, pg, c);
#endif
    l.nid = node_id(c, n);
    l.q = a.charge;
    l.k = touch_index(l.nid);
    if (l.k < 0) ++touch_miss;
    // Is this node owned by someone else? That is what makes P1 and P3 carry traffic, and what
    // the two route REDs bite on. Uses the owner axes (a counter, not the reference).
    const int oc[3] = {ax[0].owner[c[0]], ax[1].owner[c[1]], ax[2].owner[c[2]]};
    if (rmap[(size_t) (oc[0] * pg[1] + oc[1]) * pg[2] + oc[2]] != g_me) ++remote_produced;
    loc.push_back(l);
  }
  std::vector<int> claim_count((size_t) atoms.size(), 0), claim_from_owner((size_t) atoms.size(), 0);
  if (!atoms.empty()) {
    MPI_Allreduce(claim_here.data(), claim_count.data(), (int) atoms.size(), MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(claim_owner_here.data(), claim_from_owner.data(), (int) atoms.size(), MPI_INT,
                  MPI_SUM, MPI_COMM_WORLD);
  }
  // "The OLD owner receives the incoming vector and owns the per-atom output slot" (plan Task
  // 5's RED table, EAGER_MIGRATE row), checked directly: every atom must be claimed by EXACTLY
  // ONE rank
  // (claim_count == 1, ruling out both "claimed by nobody" -- a dropped contribution -- and
  // "claimed by more than one rank" -- a double-delivery bug of a different flavour), and that one
  // claim must come from the atom's true owner (claim_from_owner == 1; if the single claimant were
  // some OTHER, non-owner rank, claim_count would be 1 but claim_from_owner would be 0). Computed
  // from the now-Allreduced, hence rank-invariant, per-atom arrays -- no further communication.
  long claim_bad = 0;
  for (size_t i = 0; i < atoms.size(); ++i)
    if (claim_count[i] != 1 || claim_from_owner[i] != 1) ++claim_bad;

  std::vector<double> stage((size_t) C.ntouch() * 2 * nmode, 0.0);
  auto fill_partials = [&]() {
    std::fill(stage.begin(), stage.end(), 0.0);
    for (const Local& l : loc) {
      if (l.k < 0) continue;
      double* p = &stage[(size_t) l.k * 2 * nmode];
      for (int m = 0; m < nmode; ++m) {
        const double ph =
            -(kappa[3 * m] * l.xw[0] + kappa[3 * m + 1] * l.xw[1] + kappa[3 * m + 2] * l.xw[2]);
        p[2 * m] += l.q * std::cos(ph);
        p[2 * m + 1] += l.q * std::sin(ph);
      }
    }
    RbdmkWire* pd = C.partial_data();
    for (size_t i = 0; i < stage.size(); ++i) pd[i] = (RbdmkWire) stage[i];
  };

  // TWO run() calls, and BOTH are covered.
  //
  // Only the second is compared against the reference -- that is the call the allocation counter
  // watches, and it is the one that catches stale state leaking forward from a previous step
  // (deleting run()'s stage-1 Qown_ clear makes it fail, which is the point). But a defect that
  // showed up ONLY on the first call after init() would then slip past, so the first call's entire
  // output state is snapshotted and required to be BIT-IDENTICAL to the second's. Combined with
  // "call 2 == reference", bit-identity gives "call 1 == reference" as well, at the cost of one
  // memcmp instead of a second full comparison pass. Bit-identity is the right bar and not an
  // over-tight one: run() is deterministic -- same partials, same route order, same accumulate
  // order -- so anything less than exact agreement is itself a defect.
  //
  // The snapshot covers the whole documented output surface: owned Q, the ghost shell, the O2I
  // result and incoming. Allocated here, BEFORE the allocation counter is armed.
  const size_t w2 = (size_t) 2 * nmode;
  std::vector<RbdmkWire> snapQ((size_t) C.nowned() * w2), snapG((size_t) C.nghost() * w2),
      snapI((size_t) C.nowned() * w2), snapIn((size_t) C.ntouch() * w2);

  fill_partials();
  C.run();          // first run: also warms up whatever Open MPI wants to warm up
  if (!snapQ.empty()) std::memcpy(snapQ.data(), C.owned_data(), snapQ.size() * sizeof(RbdmkWire));
  if (!snapG.empty()) std::memcpy(snapG.data(), C.ghost_data(), snapG.size() * sizeof(RbdmkWire));
  if (!snapI.empty()) std::memcpy(snapI.data(), C.result_data(), snapI.size() * sizeof(RbdmkWire));
  if (!snapIn.empty())
    std::memcpy(snapIn.data(), C.incoming_data(), snapIn.size() * sizeof(RbdmkWire));

  fill_partials();  // the contract says every partial must be rewritten before a second call
  g_allocs = 0;
  g_alloc_watch = true;
  C.run();          // the one the allocation counter watches and the reference is compared to
  g_alloc_watch = false;
  const long allocs = g_allocs;

  long run_differs = 0;
  if (!snapQ.empty() && std::memcmp(snapQ.data(), C.owned_data(), snapQ.size() * sizeof(RbdmkWire)))
    ++run_differs;
  if (!snapG.empty() && std::memcmp(snapG.data(), C.ghost_data(), snapG.size() * sizeof(RbdmkWire)))
    ++run_differs;
  if (!snapI.empty() &&
      std::memcmp(snapI.data(), C.result_data(), snapI.size() * sizeof(RbdmkWire)))
    ++run_differs;
  if (!snapIn.empty() &&
      std::memcmp(snapIn.data(), C.incoming_data(), snapIn.size() * sizeof(RbdmkWire)))
    ++run_differs;

  // ---- the independent reference -------------------------------------------------------------
  Ref R;
  build_reference(atoms, n, g.h, L, kappa, nmode, R);

  // ---- compare, in the plan's order ----------------------------------------------------------
  Err err[NERR];
  long nowned_here = C.nowned();

  // (1) Q per owned node -- P1's delivery and accumulate.
  for (int s = 0; s < C.nowned(); ++s) {
    const long nid = sched.owned[(size_t) s];
    const RbdmkWire* v = C.owned_vec(s);
    const std::complex<double>* q = &R.Q[(size_t) nid * nmode];
    for (int m = 0; m < nmode; ++m) {
      err[E_Q].add((double) v[2 * m], q[m].real());
      err[E_Q].add((double) v[2 * m + 1], q[m].imag());
    }
  }

  // (1b) every extended-box cell against phase*Q of the wrapped node -- P2, kept here as a
  // localiser: if I is wrong and this is too, the ghosts are the cause and not O2I.
  if (C.have_box()) {
    for (int u0 = 0; u0 < C.rn(0); ++u0)
      for (int u1 = 0; u1 < C.rn(1); ++u1)
        for (int u2 = 0; u2 < C.rn(2); ++u2) {
          const int u[3] = {u0, u1, u2};
          int w[3], sh[3];
          for (int d = 0; d < 3; ++d) {
            const int raw = C.blo(d) - 1 + u[d];
            w[d] = twrap(raw, n[d]);
            sh[d] = tshift(raw, n[d]);
          }
          const std::complex<double>* q = &R.Q[(size_t) node_id(w, n) * nmode];
          const RbdmkWire* v = C.cell_vec(u0, u1, u2);
          for (int m = 0; m < nmode; ++m) {
            std::complex<double> ph(1.0, 0.0);
            for (int d = 0; d < 3; ++d) {
              if (sh[d] == 0) continue;
              const double ang = -(double) sh[d] * kappa[3 * m + d] * L[d];
              ph *= std::complex<double>(std::cos(ang), std::sin(ang));
            }
            const std::complex<double> ref = ph * q[m];
            err[E_QC].add((double) v[2 * m], ref.real());
            err[E_QC].add((double) v[2 * m + 1], ref.imag());
          }
        }
  }

  // (2) I per owned node -- O2I -- then I per touched node -- P3's delivery.
  for (int s = 0; s < C.nowned(); ++s) {
    const long nid = sched.owned[(size_t) s];
    const RbdmkWire* v = C.result_vec(s);
    const std::complex<double>* ii = &R.I[(size_t) nid * nmode];
    for (int m = 0; m < nmode; ++m) {
      err[E_I].add((double) v[2 * m], ii[m].real());
      err[E_I].add((double) v[2 * m + 1], ii[m].imag());
    }
  }
  long delivered_nonzero = 0;
  for (int k = 0; k < C.ntouch(); ++k) {
    const long nid = sched.touch[(size_t) k];
    const RbdmkWire* v = C.incoming(k);
    const std::complex<double>* ii = &R.I[(size_t) nid * nmode];
    for (int m = 0; m < nmode; ++m) {
      err[E_IIN].add((double) v[2 * m], ii[m].real());
      err[E_IIN].add((double) v[2 * m + 1], ii[m].imag());
      if (std::abs(ii[m]) > 1e-9) ++delivered_nonzero;
    }
  }

  // (3) per-atom energy and force, for the atoms THIS rank owns. The MPI side reads incoming(),
  // the reference side reads its own I table; everything else about the two expressions is
  // identical, so a difference is a delivery or indexing difference and nothing else.
  for (const Local& l : loc) {
    if (l.k < 0) continue;
    const RbdmkWire* Iv = C.incoming(l.k);
    const std::complex<double>* Ir = &R.I[(size_t) l.nid * nmode];
    double eg = 0.0, er = 0.0, fg[3] = {0, 0, 0}, fr[3] = {0, 0, 0};
    for (int m = 0; m < nmode; ++m) {
      const double ph =
          kappa[3 * m] * l.xw[0] + kappa[3 * m + 1] * l.xw[1] + kappa[3 * m + 2] * l.xw[2];
      const std::complex<double> e(std::cos(ph), std::sin(ph));
      const double w = mode_weight(m);
      const std::complex<double> tg =
          std::complex<double>((double) Iv[2 * m], (double) Iv[2 * m + 1]) * e;
      const std::complex<double> tr = Ir[m] * e;
      eg += w * tg.real();
      er += w * tr.real();
      for (int d = 0; d < 3; ++d) {
        fg[d] += w * kappa[3 * m + d] * tg.imag();
        fr[d] += w * kappa[3 * m + d] * tr.imag();
      }
    }
    err[E_ENE].add(l.q * eg, l.q * er);
    for (int d = 0; d < 3; ++d) err[E_FOR].add(l.q * fg[d], l.q * fr[d]);
  }

  // ---- reduce and report -----------------------------------------------------------------------
  double lw[2 * NERR], gw[2 * NERR];
  for (int i = 0; i < NERR; ++i) {
    lw[i] = err[i].worst;
    lw[NERR + i] = err[i].scale;
  }
  long lc[7] = {nowned_here,       touch_miss,        remote_produced, allocs,
                delivered_nonzero, (long) loc.size(), run_differs};
  long gc[7];
  MPI_Allreduce(lw, gw, 2 * NERR, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(lc, gc, 7, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

  double rel[NERR];
  for (int i = 0; i < NERR; ++i) rel[i] = gw[i] / std::max(gw[NERR + i], 1e-12);

  // EVERY assertion below is rank-invariant: rel[]/gc[] are Allreduced, and over_excursion, the
  // twist sensitivity, cls[] and the claim arrays are computed from the GLOBAL atom list (or
  // already Allreduced) identically on every rank. That is what makes rank 0's PASS/FAIL label on
  // the printed line -- and its tag list -- trustworthy, not merely rank 0's own opinion.
  for (int i = 0; i < NERR; ++i) CHECK_TAG(rel[i] <= tol, ERR_NAME[i]);
  CHECK_TAG(gc[0] == (long) n[0] * n[1] * n[2], "OWNED_TILE");    // owned slots tile the grid once
  CHECK_TAG(gc[1] == 0, "TOUCH_MISS");    // every strayed atom's node is in touch[]
  CHECK_TAG(gc[3] == 0, "ALLOC");         // GC 10: run() allocates nothing
  // Delivery coverage: the number of (touch node, mode) entries whose REFERENCE I is nonzero, i.e.
  // how many of the entries P3 wrote actually carry a value a dropped delivery would show up in.
  // Zero would mean the Iin comparison above was passing on an all-zero-against-all-zero set.
  CHECK_TAG(gc[4] > 0, "DELIVERY_COVERAGE");
  // Every atom is produced by exactly one rank (COUNT only -- see CLAIM_PARTITION below for the
  // stronger, identity-checked version). Without even this, a generator that put an atom's
  // owner_rank outside [0,np) -- or a rank-of-position off-by-one at a cut -- would simply drop
  // that atom from the MPI side and from nothing else, and the comparison against a reference
  // built from the FULL list would then be silently comparing two different physical systems.
  CHECK_TAG(gc[5] == (long) atoms.size(), "ATOM_COUNT");
  // The FIRST run() after init() produced bit-identical output to the second, which is what
  // extends "the second call matches the reference" to cover the first as well.
  CHECK_TAG(gc[6] == 0, "RUN_DETERMINISM");
  CHECK_TAG(over_excursion == 0, "GC7_EXCURSION");    // GC 7: every displacement inside the ball
  // "The OLD owner receives the incoming vector and owns the per-atom output slot" (plan Task
  // 5's RED table, EAGER_MIGRATE row; see claim_bad's declaration above for what it counts). THE
  // detector for
  // RBDMK_RED_EAGER_MIGRATE: it observes the REALISED delivery partition through `loc` itself, not
  // a re-evaluation of producer_rank_of() against owner_rank -- the review round's finding was that
  // the latter is tautological (fires on every crossing whether or not anything downstream broke).
  // Also a real, general invariant independent of that one control: it would equally catch a
  // hypothetical bug that reattributed an atom to some OTHER, still-real rank, which the injected
  // EAGER_MIGRATE model here cannot produce by construction (see the loop above) but a future
  // defect might.
  CHECK_TAG(claim_bad == 0, "CLAIM_PARTITION");
  // RED (a): the checker must be able to see the twist, and P1/P3 must be carrying real traffic.
  CHECK_TAG(R.twist_sensitivity > 1e-3, "TWIST_SENSITIVITY");
  const bool multi = (pg[0] * pg[1] * pg[2]) > 1;
  CHECK_TAG(!multi || gc[2] > 0, "REMOTE_PRODUCTION");
  // Five strayed-atom classes, each asserted non-empty. `interior` is the one with a capability
  // predicate: at 1x1x1 there is no interior processor boundary, so the assertion flips to "must
  // be zero" and the sweep becomes its own control (a generator stuck at "yes" fails np=1).
  CHECK_TAG(cls[CL_STATIC] > 0, "CLASS_STATIC");
  CHECK_TAG(multi ? (cls[CL_INTERIOR] > 0) : (cls[CL_INTERIOR] == 0), "CLASS_INTERIOR");
  CHECK_TAG(cls[CL_SEAM1] > 0, "CLASS_SEAM1");
  CHECK_TAG(cls[CL_SEAM2] > 0, "CLASS_SEAM2");
  CHECK_TAG(cls[CL_SEAM3] > 0, "CLASS_SEAM3");

  ++g_configs;
  if (named_mask) ++n_named_seen;
  if (g_me == 0) {
    std::printf("%s np=%d pg=%dx%dx%d %s %s |", g_failures == before ? "PASS" : "FAIL", g_np, pg[0],
                pg[1], pg[2], gm.name, style == CUT_UNIFORM ? "unif" : "skew");
    for (int i = 0; i < NERR; ++i) std::printf(" %s %.1e", ERR_NAME[i], rel[i]);
    std::printf(" | atoms %d", (int) atoms.size());
    for (int c = 0; c < NCLASS; ++c) std::printf(" %s%ld", CLASS_SHORT[c], cls[c]);
    std::printf(" | rem %ld sens %.2f alloc %ld wire=%s | tags:%s\n", gc[2], R.twist_sensitivity,
                gc[3], wire, g_fired_tags.empty() ? "-" : g_fired_tags.c_str());
  }
}

// Every ordered factorisation of `np` into a 3D process grid (ordered, because the three P2
// passes are not symmetric: pass 0 moves an interior cross-section, pass 2 a fully extended one).
std::vector<std::array<int, 3>> grids_for(int np) {
  std::vector<std::array<int, 3>> out;
  for (int a = 1; a <= np; ++a) {
    if (np % a) continue;
    const int rest = np / a;
    for (int b = 1; b <= rest; ++b) {
      if (rest % b) continue;
      out.push_back({a, b, rest / b});
    }
  }
  return out;
}

// The plan's six named process grids (4d). No single launch can produce them all -- 4x3x2 needs
// np=24 and 3x2x2 needs np=12 -- and np=6 can produce none of them at all, so the counter over
// them is asserted against a per-world-size capability predicate rather than claimed in a comment.
const int NAMED[6][3] = {{1, 1, 1}, {2, 1, 1}, {2, 2, 1}, {2, 2, 2}, {3, 2, 2}, {4, 3, 2}};

}    // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &g_me);
  MPI_Comm_size(MPI_COMM_WORLD, &g_np);

  // RBDMK_MODE_SEED (Task 6, see g_mode_seed's doc above): unset/"0" is byte-for-byte the
  // pre-Task-6 sequence. Every rank must agree, so it is read once, identically, with no
  // broadcast needed -- every rank sees the same environment.
  if (const char* ms = std::getenv("RBDMK_MODE_SEED")) g_mode_seed = std::atol(ms);

#ifdef RBDMK_WIRE_FP64
  const char* wire = "fp64";
  const double tol = 1e-12;
#else
  const char* wire = "fp32";
  const double tol = 1e-5;
#endif

  // Unequal nroot everywhere (a cube would hide a transposed axis), levels 0-2, rc = 1 (plan 4d).
  const Geom geoms[6] = {
      {"nroot=4,6,5 L0", {4, 6, 5}, 0}, {"nroot=4,6,5 L1", {4, 6, 5}, 1},
      {"nroot=4,6,5 L2", {4, 6, 5}, 2}, {"nroot=3,4,7 L0", {3, 4, 7}, 0},
      {"nroot=3,4,7 L1", {3, 4, 7}, 1}, {"nroot=3,4,7 L2", {3, 4, 7}, 2},
  };
  const int nmode = 12;

  int n_named_seen = 0, n_with_one = 0, n_sparse = 0;
  std::string named_here;
  const std::vector<std::array<int, 3>> grids = grids_for(g_np);
  for (const std::array<int, 3>& pgv : grids) {
    const int pg[3] = {pgv[0], pgv[1], pgv[2]};
    int named_mask = 0;
    for (int i = 0; i < 6; ++i)
      if (NAMED[i][0] == pg[0] && NAMED[i][1] == pg[1] && NAMED[i][2] == pg[2]) named_mask = 1;
    if (named_mask) {
      char b[32];
      std::snprintf(b, sizeof(b), " %dx%dx%d", pg[0], pg[1], pg[2]);
      named_here += b;
    }
    bool with_one = false, sparse = false;
    for (int d = 0; d < 3; ++d) {
      if (pg[d] == 1) with_one = true;
      for (int gi = 0; gi < 6; ++gi)
        if (pg[d] > (geoms[gi].nroot[d] << geoms[gi].level)) sparse = true;
    }
    const CutStyle styles[2] = {CUT_UNIFORM, CUT_SKEWED};
    for (const Geom& gm : geoms)
      for (int si = 0; si < 2; ++si) {
        run_config(gm, pg, styles[si], nmode, tol, wire, n_named_seen, named_mask);
        // Counted per CONFIGURATION, not per grid, so the printed "x / g_configs" ratios are
        // comparable with each other and with g_configs itself.
        n_with_one += with_one ? 1 : 0;
        n_sparse += sparse ? 1 : 0;
      }
  }

  // Grid-shape coverage, all three counters asserted TWO-SIDEDLY against a capability predicate
  // derived from the grid and geometry tables alone -- never from what the sweep observed, which
  // is what keeps the assertion a check and not a tautology. A counter stuck at "yes" fails the
  // world sizes that cannot produce the class; one stuck at "no" fails the ones that can.
  //   with-a-1     np x 1 x 1 always factorises, so every world size can produce one.
  //   named        the plan's six grids have products 1, 2, 4, 8, 12 and 24. np=6 CAN PRODUCE
  //                NONE OF THEM and is required to report zero -- that is a documented blind spot
  //                of the named-grid list, not of the sweep, which still runs six grids at np=6.
  //   sparse-axis  needs pg[d] > n[d]; the smallest n[d] in the sweep is 3 (nroot={3,4,7} at
  //                level 0), so it needs a grid coordinate of 4 or more, i.e. np >= 4.
  {
    bool cap_sparse = false, cap_named = false, cap_one = false;
    for (const std::array<int, 3>& pgv : grids) {
      for (int i = 0; i < 6; ++i)
        if (NAMED[i][0] == pgv[0] && NAMED[i][1] == pgv[1] && NAMED[i][2] == pgv[2])
          cap_named = true;
      for (int d = 0; d < 3; ++d) {
        if (pgv[(size_t) d] == 1) cap_one = true;
        for (int gi = 0; gi < 6; ++gi)
          if (pgv[(size_t) d] > (geoms[gi].nroot[d] << geoms[gi].level)) cap_sparse = true;
      }
    }
    CHECK_TRUE(cap_one ? (n_with_one > 0) : (n_with_one == 0));
    CHECK_TRUE(cap_named ? (n_named_seen > 0) : (n_named_seen == 0));
    CHECK_TRUE(cap_sparse ? (n_sparse > 0) : (n_sparse == 0));
    if (g_me == 0) {
      std::printf("test_nodecomm: np=%d wire=%s grids: named{%s } %d/%d cfg%s, with-a-1 %d/%d cfg, "
                  "sparse-axis %d/%d cfg%s\n",
                  g_np, wire, named_here.empty() ? " none" : named_here.c_str(), n_named_seen,
                  g_configs,
                  cap_named ? "" : "  (no plan-named grid has this world size as its product)",
                  n_with_one, g_configs, n_sparse, g_configs,
                  cap_sparse ? "  (required > 0)"
                             : "  (this world size cannot produce one: no grid coordinate exceeds "
                               "any geometry's n[d])");
      std::printf("test_nodecomm: np=%d wire=%s strayed-atom classes over the whole sweep:", g_np,
                  wire);
      for (int c = 0; c < NCLASS; ++c)
        std::printf(" %s=%ld", CLASS_NAME[c], g_class_total[c]);
      std::printf("\n");
    }
  }

  int gf = 0;
  MPI_Allreduce(&g_failures, &gf, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (g_me == 0)
    std::printf("test_nodecomm: np=%d wire=%s mode_seed=%ld, %d configurations, %d failures\n",
                g_np, wire, g_mode_seed, g_configs, gf);
  MPI_Finalize();
  return gf ? 1 : 0;
}
