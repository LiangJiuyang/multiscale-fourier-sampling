// Gate for Task 3 (docs/superpowers/plans/2026-08-06-pdmk-nodeowner-impl.md, 3d): compact
// owned/ghost storage, the per-axis periodic twist, and the exact three-pass P2 -- and NOTHING
// else. O2I, P1 and P3 do not exist yet (Task 4), which is deliberate: the plan says "P2 is
// tested on its own here, before O2I exists -- do not rely on final incoming-vector agreement to
// validate it (R2 S5)". An aggregated incoming vector is a sum over 27 stencil neighbours, and a
// sum is exactly the wrong instrument for finding a ghost that holds the right value with the
// wrong phase, or the right phase on the wrong node: the errors cancel, or they do not, for
// reasons that have nothing to do with which slot was wrong. Here every single slot is compared
// on its own.
//
// THE FIVE STEPS THE PLAN REQUIRES, and how each is realised:
//
// 1. "initialise every global node with a unique complex value derived from its global id" --
//    node_value() is a splitmix64 hash of (node id, mode). Two properties matter. It is a PURE
//    FUNCTION, so every rank independently agrees on the value of every node without a single
//    message (a communicated initialisation would let a P2 bug and an initialisation bug cancel).
//    And it is UNSTRUCTURED, so a ghost filled from the wrong node -- an off-by-one along an axis,
//    a transposed pair of axes, a wrapped coordinate computed with the wrong sign -- lands on a
//    value with no relation at all to the right one. A smooth or index-linear initialisation
//    would make a one-node slip look like a small error and hide inside any tolerance.
//
// 2. "run P2 only" -- RbdmkNodeComm::p2(), twice. The second run is what the allocation counter
//    (below) measures, and running it twice also proves P2 is idempotent, which it must be: each
//    pass writes the ghost layers a LATER pass reads, so a pass that depended on the ghost array
//    being clean would silently work on the first call and break on the second.
//
// 3. "verify every owned and ghost slot against an independent wrapped-node reference" -- for
//    every cell of the extended box, this file recomputes the wrapped node coordinate, the
//    per-axis nshift, and the product of phase factors, FROM FIRST PRINCIPLES IN FP64. The
//    reference calls nothing in rbdmk_nodecomm and nothing in rbdmk_nodeown: its own twrap()/
//    tshift() replace RbdmkNodeGrid::wrap/nshift, its own node_id() replaces RbdmkNodeGrid::id,
//    and its phase is std::polar(1, -/+ kappa_d L_d) computed directly rather than through
//    rbdmk_twist_axis_fp64's mod-2pi reduction. That duplication is the point and must not be
//    refactored away. It also recomputes the cell -> slot map independently (see
//    check_slot_map_independently below) so a map that disagreed with the documented layout is a
//    reported failure rather than a silently self-consistent one.
//
// 4. "face, edge and corner slots checked separately and reported separately" -- every extended
//    cell is classed by HOW MANY of its three coordinates are extremal (0 owned/interior, 1 face,
//    2 edge, 3 corner), and each class carries its own count and its own worst error in the
//    per-configuration line. This is not cosmetic: face ghosts arrive in one pass, edges in two
//    and corners in three, so a bug in the forwarding of an already-received ghost layer shows up
//    ONLY in the edge and corner classes and would be invisible in an aggregate dominated by the
//    much more numerous faces.
//
// 5. "repeat with nontrivial, non-axis-aligned wavevectors" -- every mode has all three
//    components nonzero and kappa_d * L_d = 2*pi*alpha with alpha distinct per (mode, axis) and
//    its fractional part held inside [0.15, 0.85] (see make_kappa). So no axis factor is ever 1
//    or even close to it, no two axes share a factor, and a dropped, swapped or conjugated axis
//    factor cannot pass.
//
// COVERAGE SWEEP. For the world size it is launched with, this file enumerates EVERY ordered
// factorisation of nproc into a 3D process grid, crosses it with three node geometries (unequal
// nroot throughout -- {4,6,5} and {3,4,7}, at two levels) and with uniform, skewed and sliver
// cuts. That automatically produces the configurations the plan names -- but WHICH world sizes
// produce them is a property of the sweep, not a thing to assert in a comment, so all three
// classes are COUNTED at runtime and printed on the summary line, and the count is asserted
// against a capability predicate derived from the same grid and geometry tables the sweep
// iterates (see class_capability / the end of main). An earlier revision of this comment claimed
// sparse coverage started at nproc=4 "against n[0]=3"; there is no n[0]=3 anywhere in the sweep
// -- nroot={3,4,7} is the LEVEL-1 geometry, so its n is {6,8,14} -- and the real threshold is
// nproc=6. That is exactly the drift a hand-written claim invites and a counter does not.
//
// The three classes, defined precisely because "sparse" is used loosely elsewhere:
//   - SPARSE axis      exists d with nproc[d] > n[d]: some processor coordinate on that axis is
//                      guaranteed to own no node at all and to take no part in P2.
//   - GAPPED ring      exists d with 2 <= nblock(d) < nproc[d]: the active-owner ring on that
//                      axis has at least two members AND skips at least one coordinate, so
//                      ax_nbr must step OVER an inactive coordinate rather than to nproc[d]+-1.
//                      This is the case the active-owner ring exists for; a sparse axis whose
//                      ring has collapsed to one member (the sliver cuts) does not exercise it.
//   - ax_self          trivially wherever nproc[d]==1; NON-trivially under the sliver cuts,
//                      which give axis 0 nproc>=2 coordinates of which exactly ONE ever wins the
//                      ownership argmax, i.e. nblock(d)==1 while nproc[d]>1.
//
// Measured over this file's own sweep (printed by every run, reproduced here for orientation
// only -- the assertions read the live counters, not this table):
//
//     np   configs   sparse-axis   gapped-ring   nontrivial-ax_self
//      1        6          0             0                0
//      2       21          0             0                3
//      4       45          0             0                9
//      6       69          5             4               15
//      8       78         10             8               18
//     12      144         28            24               36
//
// So sparse coverage, and with it the gapped-ring case, starts at np=6. The smallest n[d] in the
// sweep is 4 (nroot={4,6,5} at level 0), and no grid at np<=4 has a coordinate count above 4.
//
// RED CONTROLS (GC 9). Two kinds, because they answer different questions.
//
//   (a) Is the CHECKER sensitive to the twist at all? Every configuration also computes, per
//       class, the largest disagreement between the correct reference and a reference with the
//       twist forced to 1, and REQUIRES it to exceed 1e-3 on the face, edge and corner classes.
//       If that ever falls to zero the geometry has stopped producing seam crossings and the
//       twist has stopped being tested, which would otherwise look exactly like a pass.
//
//   (b) Is the PRODUCTION twist doing the work? Three standing compile-time controls in
//       src/KSPACE/rbdmk_nodecomm.cpp (the twist rows of the plan's Task 5 table, implemented
//       with the code they belong to):
//         -DRBDMK_RED_NO_TWIST        every factor forced to 1. Fires on the face, edge and
//                                     corner classes of every configuration in this file.
//         -DRBDMK_RED_TWIST_SIGN      every factor conjugated. Same reach; needs only a nonzero
//                                     phase, which every mode here has.
//         -DRBDMK_RED_TWIST_ONE_AXIS  axes 0 and 1 twisted, axis 2 not. This is the one a
//                                     symmetric geometry or an axis-aligned kappa would let
//                                     through, and the one that requires the per-class split to
//                                     localise: it cannot fire on a face whose seam crossing is
//                                     on axis 0 or 1, only on the axis-2 faces and on the edges
//                                     and corners that involve axis 2.
//       Each must make this file exit non-zero -- MEASURED at np=1 and np=8, both wire precisions
//       (all twelve runs identical in configuration/assertion counts): 6/6 configs FAIL with 18
//       assertions at np=1, 78/78 configs FAIL with 1872 assertions at np=8, for every one of the
//       three flags -- 0 passing configurations in any of the twelve runs. Per-class signature at
//       np=1, `nroot=4,6,5` level 0, uniform cuts, fp64 wire, `own` untouched (the twist never
//       reaches an owned slot) and face/edge/corner all driven from ~1e-15 to O(1):
//         (no RED)                     own 120/0.0e+00 face 148/4.4e-16 edge 60/6.7e-16 corner 8/1.1e-15
//         RBDMK_RED_NO_TWIST           own 120/0.0e+00 face 148/2.4e+00 edge 60/2.1e+00 corner 8/2.1e+00
//         RBDMK_RED_TWIST_SIGN         own 120/0.0e+00 face 148/2.0e+00 edge 60/2.0e+00 corner 8/1.9e+00
//         RBDMK_RED_TWIST_ONE_AXIS     own 120/0.0e+00 face 148/2.2e+00 edge 60/2.4e+00 corner 8/2.0e+00
//       RBDMK_RED_NO_TWIST already fires at np=1, where every axis is ax_self and P2 makes no MPI
//       call at all -- exactly GC 4's point, that the single-active-owner self-wrap is a local
//       copy-and-SCALE, not a copy, so aliasing it to the interior slot (as the prototype does) is
//       caught on one rank with no decomposition needed. No committed script re-runs these three
//       flags against this file (red_nodecomm.sh only builds test_nodecomm.cpp); the numbers above
//       are this file's own hand-verified record.
//
// ALLOCATION (GC 10, acceptance-14). This file replaces global operator new/delete with a
// counting pair and asserts that the SECOND p2() call performs zero C++ allocations. Honest
// scope: it counts operator new, so it covers every allocation this project's code can make
// (every buffer here is a std::vector) but NOT malloc called directly from inside Open MPI's C
// implementation. The claim gated is "RbdmkNodeComm::p2 allocates nothing", which is the claim
// the constraint is about.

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
#include <string>
#include <vector>

#include <mpi.h>

using namespace LAMMPS_NS;

// ---------------------------------------------------------------------------------------------
// Counting global operator new/delete. Deliberately global rather than a per-container
// allocator: the point is to catch an allocation ANYWHERE under p2(), including one hidden in a
// helper that does not use the object's own buffers.
// ---------------------------------------------------------------------------------------------
//
// The pragma is not papering over a bug: operator new here returns malloc'd storage and every
// operator delete overload below frees it, which is a correctly matched pair. GCC's
// -Wmismatched-new-delete fires anyway because at each inlined call site it sees `free` inside a
// function named `operator delete` and does not connect it to the `operator new` two lines above
// (the check is per-call-site, not per-pair). The default test build does not enable it; the
// suppression exists so that a -Wall -Wextra build of this file is clean and a REAL warning here
// would be visible.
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

int g_me = 0, g_np = 1;
int g_configs = 0;

// Task 6 (run_nodeown_tests.sh's EXTENDED suite, R2 Sec11 "multiple random mode batches"): see
// test_nodecomm.cpp's identical g_mode_seed comment for the full rationale. Shifts make_kappa's
// sequence by an integer offset that keeps every property the header comment above relies on
// (frac((k+shift)*phi) is still equidistributed for any integer shift). Read once in main() from
// RBDMK_MODE_SEED; unset/"0" reproduces today's exact numbers.
long g_mode_seed = 0;

// Live counts of the three hand-named configuration classes (see the file header for the exact
// definitions). Counted rather than asserted in prose, because every OTHER way this gate could
// silently test nothing is already guarded by a live number -- the 1e-3 checker-sensitivity
// floor, the 1e30 ghost poison, the whole-grid owned-slot count -- and "the sweep contains a
// sparse axis" was the one claim left resting on a comment. It was wrong when checked.
int g_n_sparse = 0, g_n_gapped = 0, g_n_axself_nt = 0;

// ---- the independent reference's own primitives ---------------------------------------------
// Deliberate duplicates of RbdmkNodeGrid::wrap / nshift / id. If the reference called them, a
// sign error in wrap() would cancel between the code under test and the thing testing it, which
// is the single most likely way this whole gate could pass while the ghosts are wrong.
int twrap(int i, int n) {
  int m = i % n;
  return m < 0 ? m + n : m;
}
int tshift(int i, int n) { return i < 0 ? -1 : (i >= n ? 1 : 0); }
long node_id(const int w[3], const int n[3]) {
  return ((long) w[0] * n[1] + w[1]) * n[2] + w[2];
}

uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  uint64_t z = x;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
double u01(uint64_t h) { return (double) (h >> 11) * (1.0 / 9007199254740992.0); }

// The unique per-(node, mode) complex value. Pure, so every rank agrees with no communication;
// unstructured, so a wrong node is never a small error.
std::complex<double> node_value(long nid, int m) {
  const uint64_t h = splitmix64(((uint64_t) nid * 0x100000001B3ull) ^ (uint64_t) (2 * m + 1));
  const uint64_t h2 = splitmix64(h ^ 0xA5A5A5A5A5A5A5A5ull);
  return {2.0 * u01(h) - 1.0, 2.0 * u01(h2) - 1.0};
}

// Non-axis-aligned wavevectors with all three components nonzero. kappa_d * L_d = 2*pi*alpha_k,
// k = 3*mode + axis, with alpha_k = 1 + 0.15 + 0.7*frac(k*phi) on the golden-ratio low-
// discrepancy sequence: distinct for every (mode, axis), never an integer, and never within 0.15
// of one -- so |twist - 1| >= 0.92 on every axis of every mode and NO axis factor can be dropped,
// swapped for another axis's, or conjugated without moving the answer.
void make_kappa(int nmode, const double L[3], std::vector<double>& kappa) {
  const double TWOPI = 6.283185307179586476925287;
  const double PHI = 0.6180339887498949;
  kappa.assign((size_t) 3 * nmode, 0.0);
  for (int m = 0; m < nmode; ++m)
    for (int d = 0; d < 3; ++d) {
      const long k = 3L * m + d + 3L * nmode * g_mode_seed;
      double f = (double) k * PHI;
      f -= std::floor(f);
      const double alpha = 1.0 + 0.15 + 0.7 * f;
      kappa[3 * m + d] = TWOPI * alpha / L[d];
    }
}

// ---- cut arrays -------------------------------------------------------------------------
enum CutStyle { CUT_UNIFORM = 0, CUT_SKEWED = 1, CUT_SLIVER = 2 };

// CUT_SLIVER is how a NON-trivial ax_self is produced: nproc>=2 coordinates on the axis, all but
// the last holding an interval one hundredth of a node wide, so the last coordinate wins the
// ownership argmax for EVERY node and RbdmkOwnerAxis::nblock() collapses to 1 while nproc stays
// > 1. Every other coordinate on that axis then owns nothing, which also exercises the
// empty-owned-box path through P2 (such a rank must send nothing and must not be waited on).
std::vector<double> make_cuts(int nproc, double L, double h, CutStyle style) {
  std::vector<double> cut(nproc + 1);
  if (style == CUT_SLIVER && nproc >= 2) {
    const double eps = 0.01 * h;
    for (int i = 0; i < nproc; ++i) cut[i] = i * eps;
    cut[nproc] = L;
    return cut;
  }
  for (int i = 0; i <= nproc; ++i) {
    const double f = (double) i / (double) nproc;
    cut[i] = (style == CUT_SKEWED) ? L * (f + 0.2 * f * (1.0 - f)) : L * f;
  }
  return cut;
}

struct Geom {
  const char* name;
  int nroot[3];
  int level;
  double rc;
};

// ---- per-class statistics ------------------------------------------------------------------
// Class = how many of the cell's three extended-box coordinates are extremal:
//   0 interior (an owned slot), 1 face, 2 edge, 3 corner.
struct ClassStat {
  long n = 0;
  double worst = 0.0;         // |production - independent reference|
  double sensitivity = 0.0;   // |correct reference - twist-forced-to-1 reference|
};
const char* CLASS_NAME[4] = {"own", "face", "edge", "corner"};

// ---------------------------------------------------------------------------------------------
// Independent recomputation of the cell -> slot map, from the layout rbdmk_nodecomm.h documents
// (owned slots row-major over the owned box in RbdmkNodeSchedule::owned's order; ghost slots
// numbered in a row-major scan of the extended box). Recomputed here rather than read back so
// that a map which disagreed with its own documentation is a reported failure. It is only a
// consistency check on an internal detail -- the VALUES checked below are what the gate is
// about, and they would still be right under any self-consistent map -- but a map that has
// drifted from the header is exactly the kind of thing Task 4's O2I would then build a stencil
// on top of.
// ---------------------------------------------------------------------------------------------
long check_slot_map_independently(const RbdmkNodeComm& C) {
  const int rn0 = C.rn(0), rn1 = C.rn(1), rn2 = C.rn(2);
  const int bn0 = C.bn(0), bn1 = C.bn(1), bn2 = C.bn(2);
  long bad = 0, gcount = 0;
  for (int u0 = 0; u0 < rn0; ++u0)
    for (int u1 = 0; u1 < rn1; ++u1)
      for (int u2 = 0; u2 < rn2; ++u2) {
        const bool interior =
            u0 >= 1 && u0 <= bn0 && u1 >= 1 && u1 <= bn1 && u2 >= 1 && u2 <= bn2;
        int expect;
        if (interior)
          expect = ((u0 - 1) * bn1 + (u1 - 1)) * bn2 + (u2 - 1);
        else
          expect = -(int) (gcount++) - 1;
        if (C.cell_slot(u0, u1, u2) != expect) ++bad;
      }
  return bad;
}

// ---------------------------------------------------------------------------------------------
// One configuration: build the geometry and the schedule, fill owned slots, run P2 twice, and
// compare every extended-box cell against the independent reference. Every rank runs it; the
// per-class results are reduced and reported by rank 0.
// ---------------------------------------------------------------------------------------------
void run_config(const Geom& gm, const int pg[3], CutStyle style, int nmode, double tol,
                const char* wire) {
  const int before = g_failures;

  RbdmkNodeGrid g;
  g.init(gm.nroot, gm.rc, gm.level);
  const int n[3] = {g.n[0], g.n[1], g.n[2]};
  const double L[3] = {n[0] * g.h, n[1] * g.h, n[2] * g.h};
  const double max_excursion = 1.5 * g.h;

  RbdmkOwnerAxis ax[3];
  for (int d = 0; d < 3; ++d) {
    // Sliver cuts only on axis 0; the other two keep an ordinary decomposition so a sliver
    // configuration still exercises real multi-block rings on those axes.
    const std::vector<double> cut =
        make_cuts(pg[d], L[d], g.h, d == 0 ? style : (style == CUT_SLIVER ? CUT_SKEWED : style));
    rbdmk_build_owner_axis(ax[d], pg[d], cut.data(), n[d], L[d]);
    rbdmk_build_touch(ax[d], max_excursion, L[d]);
  }

  // Classify this configuration (file header for the definitions). Read off the built owner axes
  // rather than predicted, so the counters describe what actually ran; the CAPABILITY predicate
  // they are asserted against is derived separately in main from the grid and geometry tables
  // alone, which is what keeps the assertion from being circular.
  bool is_sparse = false, is_gapped = false, is_axself_nt = false;
  for (int d = 0; d < 3; ++d) {
    const int nb = ax[d].nblock();
    if (pg[d] > n[d]) is_sparse = true;
    if (nb >= 2 && nb < pg[d]) is_gapped = true;
    if (nb == 1 && pg[d] > 1) is_axself_nt = true;
  }
  g_n_sparse += is_sparse;
  g_n_gapped += is_gapped;
  g_n_axself_nt += is_axself_nt;

  // Identity flattening: this file is about P2's data movement, not about rank_of_gridcoord --
  // test_nodesched.cpp already gates a non-identity, non-monotone map through the same
  // RbdmkNodeSchedule::build that produces the ring P2 walks.
  std::vector<int> rmap((size_t) pg[0] * pg[1] * pg[2]);
  for (int i = 0; i < pg[0]; ++i)
    for (int j = 0; j < pg[1]; ++j)
      for (int k = 0; k < pg[2]; ++k) rmap[(size_t) (i * pg[1] + j) * pg[2] + k] = (i * pg[1] + j) * pg[2] + k;
  const int myloc[3] = {g_me / (pg[1] * pg[2]), (g_me / pg[2]) % pg[1], g_me % pg[2]};

  RbdmkNodeSchedule sched;
  sched.build(g, ax, pg, myloc, rmap.data());

  std::vector<double> kappa;
  make_kappa(nmode, L, kappa);
  std::vector<std::complex<double>> tw((size_t) 6 * nmode);
  rbdmk_twist_axis_fp64(kappa.data(), nmode, L, tw.data());

  RbdmkNodeComm C;
  C.init(g, sched, nmode, tw.data(), MPI_COMM_WORLD);

  // ---- fill owned slots, poison ghosts -----------------------------------------------------
  // The poison is the proof that P2 writes EVERY ghost slot: a slot no pass reached keeps 1e30
  // and blows any tolerance by 30 orders of magnitude, rather than keeping a plausible zero.
  auto fill = [&]() {
    for (int s = 0; s < C.nowned(); ++s) {
      RbdmkWire* v = C.owned_vec(s);
      const long nid = sched.owned[(size_t) s];
      for (int m = 0; m < nmode; ++m) {
        const std::complex<double> q = node_value(nid, m);
        v[2 * m] = (RbdmkWire) q.real();
        v[2 * m + 1] = (RbdmkWire) q.imag();
      }
    }
    RbdmkWire* gd = C.ghost_data();
    for (long i = 0; i < (long) C.nghost() * 2 * nmode; ++i) gd[i] = (RbdmkWire) 1e30;
  };

  fill();
  C.p2();    // first run: warms up whatever Open MPI wants to warm up
  fill();    // re-poison, so the second run has to fill every slot on its own too
  g_allocs = 0;
  g_alloc_watch = true;
  C.p2();    // second run: the one the allocation counter watches
  g_alloc_watch = false;
  const long allocs = g_allocs;

  // ---- the independent reference -----------------------------------------------------------
  ClassStat cs[4];
  long slotmap_bad = 0, size_bad = 0;

  if (C.have_box()) {
    slotmap_bad = check_slot_map_independently(C);

    // Structural sizes, checked against the geometry rather than against the object's own
    // bookkeeping: ghost slots are exactly the shell, and pass d's face is rn on the axes below
    // d and bn on the axes above (that asymmetry IS the three-pass scheme).
    const long ncell = (long) C.rn(0) * C.rn(1) * C.rn(2);
    const long nbox = (long) C.bn(0) * C.bn(1) * C.bn(2);
    if (C.nowned() != (int) nbox) ++size_bad;
    if (C.nghost() != (int) (ncell - nbox)) ++size_bad;
    for (int d = 0; d < 3; ++d) {
      long face = 1;
      for (int e = 0; e < 3; ++e)
        if (e != d) face *= (long) (e < d ? C.rn(e) : C.bn(e));
      if (C.face_cells(d) != (int) face) ++size_bad;
    }

    for (int u0 = 0; u0 < C.rn(0); ++u0)
      for (int u1 = 0; u1 < C.rn(1); ++u1)
        for (int u2 = 0; u2 < C.rn(2); ++u2) {
          const int u[3] = {u0, u1, u2};
          int w[3], sh[3], klass = 0;
          for (int d = 0; d < 3; ++d) {
            const int raw = C.blo(d) - 1 + u[d];
            w[d] = twrap(raw, n[d]);
            sh[d] = tshift(raw, n[d]);
            if (u[d] == 0 || u[d] == C.rn(d) - 1) ++klass;
          }
          const long nid = node_id(w, n);
          const RbdmkWire* v = C.cell_vec(u0, u1, u2);
          for (int m = 0; m < nmode; ++m) {
            // Phase from first principles: exp(-i kappa_d L_d) for nshift +1, its conjugate for
            // -1, 1 for 0 -- composed over the axes this cell actually crossed. No mod-2pi
            // reduction, no table: kappa_d*L_d is 2*pi*alpha with alpha < 2 by construction, so
            // the direct call is exact enough to be an oracle for one that does reduce.
            std::complex<double> ph(1.0, 0.0);
            for (int d = 0; d < 3; ++d) {
              if (sh[d] == 0) continue;
              const double a = -(double) sh[d] * kappa[3 * m + d] * L[d];
              ph *= std::complex<double>(std::cos(a), std::sin(a));
            }
            const std::complex<double> base = node_value(nid, m);
            const std::complex<double> ref = ph * base;
            const double dre = (double) v[2 * m] - ref.real();
            const double dim = (double) v[2 * m + 1] - ref.imag();
            const double e = std::max(std::fabs(dre), std::fabs(dim));
            if (e > cs[klass].worst) cs[klass].worst = e;
            // Checker sensitivity: how far the correct answer is from the answer a code with no
            // twist at all would produce. If this is zero the class is not testing the twist.
            const double s = std::max(std::fabs(ref.real() - base.real()),
                                      std::fabs(ref.imag() - base.imag()));
            if (s > cs[klass].sensitivity) cs[klass].sensitivity = s;
          }
          ++cs[klass].n;
        }
  }

  // ---- reduce and report -------------------------------------------------------------------
  long ln[4], gn[4], lbad[2] = {slotmap_bad, size_bad}, gbad[2];
  double lw[8], gw[8];
  for (int c = 0; c < 4; ++c) {
    ln[c] = cs[c].n;
    lw[c] = cs[c].worst;
    lw[4 + c] = cs[c].sensitivity;
  }
  long lalloc = allocs, galloc = 0;
  MPI_Allreduce(ln, gn, 4, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(lw, gw, 8, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(lbad, gbad, 2, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&lalloc, &galloc, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

  CHECK_TRUE(gbad[0] == 0);    // cell -> slot map matches the documented layout
  CHECK_TRUE(gbad[1] == 0);    // ghost count and face sizes match the geometry
  CHECK_TRUE(galloc == 0);     // GC 10: p2() allocates nothing
  // Owned slots across all ranks must be exactly the node grid, once each. Cheap, and it is the
  // one check that would catch a configuration silently degenerating to "nobody owns anything"
  // -- under which every per-slot comparison below would trivially pass on an empty set.
  CHECK_TRUE(gn[0] == (long) n[0] * n[1] * n[2]);
  for (int c = 0; c < 4; ++c) CHECK_TRUE(gw[c] <= tol);
  // RED (a): the checker must be able to see the twist at all on every seam-touching class.
  for (int c = 1; c < 4; ++c) CHECK_TRUE(gn[c] == 0 || gw[4 + c] > 1e-3);

  ++g_configs;
  if (g_me == 0) {
    const char* cutname = style == CUT_UNIFORM ? "unif" : (style == CUT_SKEWED ? "skew" : "sliv");
    std::printf("%s np=%d pg=%dx%dx%d %s cuts=%s |", g_failures == before ? "PASS" : "FAIL", g_np,
                pg[0], pg[1], pg[2], gm.name, cutname);
    for (int c = 0; c < 4; ++c) std::printf(" %s %ld/%.1e", CLASS_NAME[c], gn[c], gw[c]);
    std::printf(" | sens %.2f/%.2f/%.2f alloc=%ld cls=%c%c%c wire=%s\n", gw[5], gw[6], gw[7],
                galloc, is_sparse ? 'S' : '.', is_gapped ? 'G' : '.', is_axself_nt ? 'A' : '.',
                wire);
  }
}

// Every ordered factorisation of `np` into a 3D process grid. Ordered, not unordered, because
// the three P2 passes are NOT symmetric -- pass 0 moves an interior cross-section, pass 2 moves a
// fully extended one -- so pg=(4,1,2) and pg=(2,1,4) exercise genuinely different code paths.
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

// Can THIS world size's sweep produce a sparse axis / a gapped ring / a non-trivial ax_self?
//
// Derived from the same two tables the sweep iterates -- grids_for(np) and the geometry list --
// and from NOTHING the sweep computed, which is what makes the resulting assertion a check
// rather than a tautology. Deliberately does not build a single RbdmkOwnerAxis: if it did, it
// would be re-running the thing whose output it is supposed to be independently predicting.
//
//   sparse      exists (grid, geom, d) with pg[d] > n[d]. Purely arithmetic.
//   gapped      the SAME condition. pg[d] > n[d] forces nblock(d) <= n[d] < pg[d], and the
//               uniform-cut variant of that configuration (always present -- uniform is run for
//               every grid and geometry) has intervals narrower than a node, so every node wins
//               a different owner and nblock(d) == n[d] >= 4 >= 2. So a sparse-capable sweep is
//               a gapped-capable sweep, and the converse direction is not claimed.
//   ax_self_nt  exists a grid with pg[0] >= 2, since that is exactly the condition under which
//               the sliver cut style is applied to axis 0, and the sliver cuts collapse that
//               axis to one active owner BY CONSTRUCTION (make_cuts: nproc-1 intervals one
//               hundredth of a node wide, so the last coordinate wins every node's argmax).
struct Capability {
  bool sparse = false, gapped = false, axself_nt = false;
};

Capability class_capability(const std::vector<std::array<int, 3>>& grids, const Geom* geoms,
                            int ngeom) {
  Capability c;
  for (const auto& pg : grids) {
    if (pg[0] >= 2) c.axself_nt = true;
    for (int gi = 0; gi < ngeom; ++gi)
      for (int d = 0; d < 3; ++d) {
        const int nd = geoms[gi].nroot[d] << geoms[gi].level;    // RbdmkNodeGrid::init's rule
        if (pg[d] > nd) c.sparse = c.gapped = true;
      }
  }
  return c;
}

}    // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &g_me);
  MPI_Comm_size(MPI_COMM_WORLD, &g_np);

  // RBDMK_MODE_SEED (Task 6, see g_mode_seed's doc above): read once, identically on every rank
  // (every rank sees the same environment, no broadcast needed).
  if (const char* ms = std::getenv("RBDMK_MODE_SEED")) g_mode_seed = std::atol(ms);

#ifdef RBDMK_WIRE_FP64
  const char* wire = "fp64";
  const double tol = 1e-12;
#else
  const char* wire = "fp32";
  const double tol = 1e-5;
#endif

  // Unequal nroot everywhere (a cube would hide a transposed axis), two levels, and rc values
  // that are not 1 so a stray factor of h cannot pass as a factor of 1.
  const Geom geoms[3] = {
      {"nroot=4,6,5 L0", {4, 6, 5}, 0, 1.7},
      {"nroot=3,4,7 L1", {3, 4, 7}, 1, 1.3},
      {"nroot=4,6,5 L1", {4, 6, 5}, 1, 1.0},
  };
  const int nmode = 6;

  const std::vector<std::array<int, 3>> grids = grids_for(g_np);
  for (const auto& pgv : grids) {
    const int pg[3] = {pgv[0], pgv[1], pgv[2]};
    for (const Geom& gm : geoms) {
      run_config(gm, pg, CUT_UNIFORM, nmode, tol, wire);
      run_config(gm, pg, CUT_SKEWED, nmode, tol, wire);
#ifndef RBDMK_RED_NO_SLIVER
      if (pg[0] >= 2) run_config(gm, pg, CUT_SLIVER, nmode, tol, wire);
#else
      // STANDING RED for the class-coverage assertion itself (see the end of main): drop the
      // sliver cut style, which is the only producer of a non-trivial ax_self, while leaving the
      // capability predicate -- derived from the grid table, not from what ran -- still saying
      // the class is producible. Detected at every np >= 2. Without a control of this shape the
      // counters would be decoration: an assertion that reads a number nobody can make wrong is
      // not an assertion.
      (void) 0;
#endif
    }
  }

  // Class coverage: a count, and an assertion that the count is nonzero exactly when this world
  // size's sweep is capable of producing the class. The "cannot" branch is PRINTED, not skipped:
  // a reader at np=4 must be able to see that the sparse-axis line is 0 because no grid at that
  // world size has a coordinate count above any geometry's n[d], and not because the class quietly
  // stopped being produced.
  //
  // The assertion is TWO-SIDED, which makes the sweep its own control with no flag needed: at
  // np <= 4 it demands the sparse and gapped counts are ZERO, at np >= 6 that they are POSITIVE.
  // A counter stuck at "yes" fails np=1/2/4; a counter stuck at "no" fails np=6/8/12. The one
  // class that is producible at every np >= 2, non-trivial ax_self, has an explicit standing
  // control instead: -DRBDMK_RED_NO_SLIVER (see the sweep loop above). `red_nodecomm.sh` builds
  // and runs it against this file directly (a fix-round addition -- this control had no committed
  // runner before), BLIND at np=1 and firing at np=2 (`0/18` against a `(required > 0)` predicate).
  {
    const Capability cap = class_capability(grids, geoms, 3);
    const struct {
      const char* name;
      int count;
      bool capable;
      const char* why_not;
    } cls[3] = {
        {"sparse-axis (nproc[d] > n[d])", g_n_sparse, cap.sparse,
         "no grid at this world size has a coordinate count exceeding any geometry's n[d]"},
        {"gapped-ring (2 <= nblock(d) < nproc[d])", g_n_gapped, cap.gapped,
         "a gap needs an inactive coordinate, which needs nproc[d] > n[d]"},
        {"nontrivial-ax_self (nblock(d)==1, nproc[d]>1)", g_n_axself_nt, cap.axself_nt,
         "no grid at this world size has nproc[0] >= 2, so the sliver cut style never runs"},
    };
    for (int i = 0; i < 3; ++i) {
      CHECK_TRUE(cls[i].capable ? (cls[i].count > 0) : (cls[i].count == 0));
      if (g_me == 0)
        std::printf("test_nodep2: np=%d wire=%s class coverage: %-46s %3d / %3d configurations%s\n",
                    g_np, wire, cls[i].name, cls[i].count, g_configs,
                    cls[i].capable ? "  (required > 0)"
                                   : (std::string("  (this world size cannot produce one: ") +
                                      cls[i].why_not + ")")
                                         .c_str());
    }
  }

  int gf = 0;
  MPI_Allreduce(&g_failures, &gf, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (g_me == 0)
    std::printf("test_nodep2: np=%d wire=%s mode_seed=%ld, %d configurations, %d failures\n", g_np,
                wire, g_mode_seed, g_configs, gf);
  MPI_Finalize();
  return gf ? 1 : 0;
}
