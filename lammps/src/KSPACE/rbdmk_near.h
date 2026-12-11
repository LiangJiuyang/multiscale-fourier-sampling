#ifndef LMP_RBDMK_NEAR_H
#define LMP_RBDMK_NEAR_H

#include "rbdmk_exchange.h"    // RbdmkBoxField / RbdmkBoxExchange (the MPI seam; no MPI here)
#include "rbdmk_simd.h"    // RbdmkModeRun / RBDMK_HEAD_LANES (VecScratch below)
#include "rbdmk_tree.h"    // RbdmkTree, Image (needed by eval_level's signature below)
#include "rbdmk_treegeom.h"    // RbdmkTreeGeom / RbdmkLeafField (the tree near-field backend)
#include <complex>   // the twist primitives take complex box coefficients
#include <cstdint>
#include <utility>
#include <vector>

namespace LAMMPS_NS {

struct RbdmkKernels;

// One Cartesian Fourier mode of the near-field difference-kernel trapezoidal
// representation (see RbdmkNear below). rbdmk represents each level-l DMK
// difference kernel D_l(r) by a trapezoidal sum of plane waves on a Cartesian
// reciprocal grid; the SAME level-0 mode set is reused across all levels by
// phase squaring (Tasks 12-13), so only the level-0 quantities are stored:
//
//   m[3]      integer Cartesian grid indices, |m_d| <= radius.
//   kappa0[3] level-0 reciprocal vector kappa_{0,m} = dkappa0 * m (per axis).
//   a0        level-0 base weight a_{0,m}^L, LAMMPS-normalized (x 4*pi):
//               a_{0,m} = 4*pi * (dkappa0^3/(2*pi)^3)
//                         * [ psi~0(|kappa|*h1/c) - psi~0(|kappa|*h0/c) ] / |kappa|^2
//             with h0 = rc, h1 = h0/2, psi~0(s) = prolate0_eval(c,s)/prolate0_eval(c,0)
//             (the normalized PSWF, its own Fourier transform, zero for s>1).
//             This is exactly the trapezoidal sample of the analytic Fourier
//             transform of RbdmkKernels::Dl(0,.) (verified in test_near.cpp to
//             reproduce Dl(0,|r|) to ~1e-10 over the level-0 range). The m=0
//             term is a removable 0/0 evaluated at its continuous limit
//             a_{0,0} = 4*pi * (dkappa0^3/(2*pi)^3) * 0.5*(h1^2-h0^2)*psi~0''(0)/c^2,
//             with psi~0''(0)/c^2 = -c2, c2 = int_0^1 psi0 x^2 / int_0^1 psi0.
//   pi_pair   importance-sampling probability of drawing THIS mode out of the
//             half set M_D+, pi_pair = |a0| / sum_{M_D+} |a0| (so summing over
//             half() gives exactly 1).
//
// LEVEL SCALING (3D, d=3): the level-l mode has kappa_{l,m} = 2^l * kappa0 and
// weight a_{l,m} = 2^l * a0 (a_level()). Since kappa_{l,m}.r = 2^l*(kappa0.r),
// e^{i kappa_l.r} = (e^{i kappa0.r})^{2^l} -- the phase-squaring reuse a shared
// batch of level-0 modes serves every level (Tasks 12-13).
class RbdmkChebProxy;

struct NearMode {
  int m[3];
  double kappa0[3];
  double a0;
  double pi_pair;
};

// Near-field Cartesian-mode set + base/level weights + importance sampler for
// the rbdmk kspace style. LAMMPS-independent: depends only on RbdmkKernels for
// the scalars c and h0. Not orthorhombic-box-aware -- the near field is the
// free-space difference kernel; periodicity is handled by the tree image halo.
//
// DESIGN CHOICE (grid spacing dkappa0 and integer radius), adopted from the
// dmk reference (dmk/include/dmk/tree.hpp ExpansionConstants,
// dmk/src/fourier_data.cpp get_PSWF_difference_kernel_pwterms) and VALIDATED in
// test_near.cpp:
//   nf      = ceil(3*c/pi)                     (dmk n_fourier_diff, pre-decrement)
//   dkappa0 = 2*c / (nf * h0)                  (dmk hpw_diff / boxsize)
//   radius  = nf - 1                           (dmk n_fourier_diff, post-decrement)
// The mode cube {m : |m_d| <= radius} covers the difference-kernel spectrum
// support |kappa| < 2*c/h0 (its along-axis reach radius*dkappa0 = 2c/h0 *
// radius/(radius+1) sits just inside the band edge; corner modes past 2c/h0
// have a0 == 0). The real-space aliasing period is 2*pi/dkappa0 ~= 3.04*h0
// (effective beta = 2*pi/(dkappa0*h0) ~= 3.0-3.2), so D_0^trap(r) reproduces
// D_0(|r|) to ~eps only for |r| < 2*pi/dkappa0 - h0 ~= 2*h0; that window
// comfortably covers D_0's own support (D_0(r)=0 for r>=h0). CONSUMERS
// (Tasks 12-13) MUST NOT evaluate the trap kernel for pair separations beyond
// this window -- past ~2*h0 the periodic aliasing image intrudes. This is
// naturally satisfied since D_l(r)=0 for r>=h_l, so only sub-support pairs
// contribute.
// Self-audit of one eval_from_incoming() call, populated only in builds with
// -DRBDMK_TREE_EVAL_AUDIT. The single-pass evaluator's whole safety claim is
// "every owned atom is evaluated exactly once, for every level, for every
// active channel" -- a claim that a distributed downward pass can break in the
// quietest possible way (an atom whose leaf never arrived just gets a smaller
// force). So the claim is instrumented rather than asserted in prose:
//
//   hits[i]                number of times atom i was visited (must be 1)
//   contrib[2*l + c]       atoms that received a level-l contribution on
//                          channel c (0 = tail, 1 = head); must equal natoms
//                          for every level of every ACTIVE channel.
//
// The members exist unconditionally so that translation units built with and
// without the macro still agree on RbdmkNear's layout; only the filling is
// compiled out.
struct RbdmkEvalAudit {
  std::vector<unsigned char> hits;
  std::vector<long long> contrib;
  int natoms = 0, nlev = 0;
  bool tail_on = false, head_on = false;
  bool enabled = false;

  bool ok() const {
    if (!enabled) return false;    // an audit that was never run proves nothing
    if ((int) hits.size() != natoms) return false;
    for (int i = 0; i < natoms; ++i)
      if (hits[(size_t) i] != 1) return false;
    if ((int) contrib.size() != 2 * nlev) return false;
    for (int l = 0; l < nlev; ++l) {
      if (tail_on && contrib[(size_t) (2 * l)] != (long long) natoms) return false;
      if (head_on && contrib[(size_t) (2 * l + 1)] != (long long) natoms) return false;
    }
    return true;
  }
};

struct RbdmkNear {
  double dkappa0 = 0.0;    // level-0 Cartesian grid spacing (see above)
  int radius = 0;          // half-width of the integer mode cube (see above)

  // Builds the active half set M_D+ = { m : |m_d| <= radius, (m==0 or first
  // nonzero component of m > 0), a_{0,m} != 0 }. m=0 is included once (it is
  // its own mirror). a0 per the explicit-D-weight formula (m=0 via continuous
  // limit); pi_pair = |a0| / sum|a0| over the kept set. K must be init()'d
  // (K.c, K.h0 valid). Replaces any previously built set.
  void init(const RbdmkKernels& K);

  // Isotropic box rescale (NPT): h0 -> s*h0. Rebuilds half() from the set init() last
  // built: dkappa0 scales by 1/s and kappa0 is re-formed as dkappa0*m exactly (the
  // factorization precondition), a0 by 1/s (pref ~ dkappa0^3 over |kappa|^2,
  // and the m=0 limit ~ dkappa0^3*h0^2). Membership and pi_pair are copied, never
  // recomputed -- see RbdmkFar::rescale for why.
  void rescale(double s);

  // Dyadic level weight: a_{l,m} = a_{0,m} * 2^l (3D difference-kernel scaling).
  static double a_level(double a0, int l);

  // The active half set M_D+ (insertion order: increasing (mx,my,mz)).
  const std::vector<NearMode>& half() const { return half_; }

  // Reconstructs the FULL symmetric mode set from the half set: m=0 once, plus
  // both +/-m for every nonzero half mode (a_{0,-m} = a_{0,m} since a0 depends
  // only on |kappa|; kappa0 is negated for the mirror). full.size() ==
  // 2*half().size() - 1. The real difference kernel is
  //   D_0^trap(r) = sum_{full} a0 * cos(kappa0.r)  (imaginary parts cancel).
  // Used by consumers / the design-validation test to rebuild the real sum.
  void build_full(std::vector<NearMode>& full) const;

  // Draws p modes with replacement from M_D+ ~ pi_pair (a size-p multinomial
  // "pair batch"), appending copies of the drawn NearMode entries (with stored
  // a0, pi_pair) to batch. batch is cleared first. No-op if M_D+ is empty or
  // p <= 0. RNG: counter-based splitmix64(seed, draw_index) -- reproducible
  // for a given (seed, p) regardless of call history/order, so the same batch
  // is drawn everywhere (RBE "same batch" requirement), and one shared batch is
  // reused across all levels via phase squaring (Tasks 12-13). Draw index i
  // selects half()[j] by inverse-CDF over pi_pair in insertion order.
  void sample(int p, uint64_t seed, std::vector<NearMode>& batch) const;

  // ---- deterministic low-|m| head + sampled tail ------------------------
  //
  // Splits M_D+ at a BOX in integer mode space: the head H = { m : max_d|m_d| <= n }
  // is evaluated exactly, the tail T = M_D+ \ H is importance sampled. The estimator
  // stays unbiased because
  //     E[F] = sum_H f_m + sum_T pi'_m * (f_m / pi'_m) = sum_{M_D+} f_m,
  // with pi' the tail-renormalised distribution built by sample_tail().
  //
  // WHY A BOX AND NOT A SPHERE. A box factorises: exp(i kappa.x) over a cube is a
  // product of three 1D power tables, so eval_level_fast evaluates a head mode at
  // 0.261 ms against 0.840 ms for a sampled mode (measured, 51 345 atoms). A
  // k-sphere head has the same variance at equal mode count but forfeits that
  // factorisation. The head is also chosen in INTEGER mode space, which makes it
  // level independent -- one structure-factor pass serves every level, so a head at
  // all levels costs what a head at one level costs.
  //
  // WHY LOW |m|. Measured, not assumed: the variance is concentrated at low |kappa|,
  // and a low-index box is within one percentage point of the optimal mode ranking,
  // while the mirror (high-|kappa|) head needs 89.8% of the modes to remove 50% of
  // the variance.
  //
  // head_batch() sets pi_pair = 1/|H| so that eval_level_fast's 1/(p*pi_pair)
  // normalisation with p = |H| gives weight exactly 1 per mode, i.e. a deterministic
  // sum rather than an estimator. Returns an empty batch for n < 0.
  void head_batch(int n, std::vector<NearMode>& batch) const;

  // Draws p modes from the TAIL only, with pi renormalised over the tail so the
  // 1/(p*pi_pair) weighting remains unbiased for the tail sum. Empty (and p is
  // irrelevant) when the head already covers M_D+. Same counter-based RNG contract
  // as sample().
  void sample_tail(int n, int p, uint64_t seed, std::vector<NearMode>& batch) const;

  // Number of half-space modes with max_d|m_d| <= n, i.e. |H(n)|. Cheap; used to
  // report the split and to let callers price it.
  int head_size(int n) const;

  // ---- periodic images by phase twist (MPI path; see specs/2026-08-04-rbdmk-mpi-design) --
  //
  // The padded tree carries a one-root-cube halo on every side: level_dims = (nroot+2)*2^l,
  // with box_index using floor((y+rc)/h_l), so the pad is exactly 2^l boxes wide and the
  // interior spans nroot[d]*2^l. Because this style already REQUIRES an orthorhombic cell
  // with box[d] = nroot[d]*rc, every halo box is an exact lattice translate of an interior
  // box, and the per-particle phase factorisation lifts to whole box coefficients:
  //
  //     Q_{l,m}(B' + L n) = exp(-i kappa_{l,m} . L n) * Q_{l,m}(B')
  //
  // So the periodic images cost ONE COMPLEX MULTIPLY per (box, level, mode) instead of
  // 3.375x N image particles (the build_images inflation at nz=4). This is what makes the
  // distributed near field need no particle communication for periodicity at all, and it is
  // a serial win in its own right.
  //
  // twist_factors() precomputes exp(-i kappa_{l,m}.L n) for all 27 shifts, indexed
  //     sh = ((n0+1)*3 + (n1+1))*3 + (n2+1),   n_d in {-1,0,+1},
  // laid out as tw[sh*p + s]. The identity shift is left as (1,0) and never applied.
  // kappa_l = 2^l kappa_0, so the factor could equally be squared along the dyadic chain;
  // it is recomputed per level here because 27*p is negligible and closed-form is clearer.
  void twist_factors(const RbdmkTree& T, int l, const std::vector<NearMode>& batch,
                     std::vector<std::complex<float>>& tw) const;

  // Fills every PADDED box of level l from its interior translate, given Phi/occ already
  // built for the interior boxes only (i.e. from owned particles, no images). Phi is
  // nbox_l * p; occ is nbox_l flags and is UPDATED for the boxes this fills. A padded box
  // whose source is empty stays empty.
  // occ is `unsigned char` to match accumulate()'s dense scratch, and every box this fills
  // is appended to `touched` so the caller's per-level clear stays O(occupied) rather than
  // O(grid) -- that bookkeeping is what makes the dense arrays cheaper than a hash map here.
  //
  // A thin wrapper over pad_by_twist_field below: ONE implementation of the pad<->interior
  // index mapping, shared with the compact-slot storage eval_level_fast uses, because two
  // copies of that mapping is exactly the kind of duplication that drifts.
  void pad_by_twist(const RbdmkTree& T, int l, int p,
                    const std::vector<std::complex<float>>& tw,
                    std::vector<std::complex<float>>& Phi, std::vector<unsigned char>& occ,
                    std::vector<long>& touched) const;

  // Storage-agnostic form of the above, restricted to the E-grid sub-block
  // [rlo[d], rhi[d]] on each axis. Under MPI a rank can only source the part of the pad whose
  // interior translate the exchange delivered to it, and only reads the part its own targets'
  // colleagues reach -- which is the same sub-block, RbdmkBoxExchange::needed_range(). Passing
  // the full grid reproduces the serial behaviour exactly.
  void pad_by_twist_field(const RbdmkTree& T, int l, int p,
                          const std::vector<std::complex<float>>& tw, RbdmkBoxField& f,
                          const int rlo[3], const int rhi[3]) const;

  // NOTE for S3 (wiring this into accumulate): in the twist formulation the source phase of
  // an owned atom is exp(-i kappa.x_i), which is the CONJUGATE of the target phase
  // exp(+i kappa.x_i) that accumulate already builds as t[]. Conjugation commutes with the
  // squaring recurrence (conj(u)^2 = conj(u^2)), so the separate per-source phase array and
  // its sincos pass can be dropped entirely -- currently 3.375x N x p complex floats at
  // nz=4. That is a saving on top of removing the image particles themselves.

  // Task 12: single-level box-coefficient + colleague-aggregate near-field
  // evaluator, for a FIXED level l and a FIXED batch of modes (e.g. from
  // sample() above; m=0 kept+self-paired, m!=0 representing the {+m,-m}
  // pair per the half-space convention -- see NearMode/init() docs).
  //
  // I_E is the level-l-agnostic image halo from RbdmkTree::build_images
  // (built once per step and reused across levels/batches). x_trg[3*i..2],
  // q[i] are the ntrg targets' coordinates and charges; conventionally the
  // SAME n particles that produced I_E (Image::atom indexes into this same
  // q[] array), each target's own unshifted position (already inside the
  // tree's extended domain E, see RbdmkTree::box_index).
  //
  // Algorithm (level l, batch of size p = batch.size()):
  //   1. kappa_{l,s} = 2^l * kappa0_s  (dyadic level scaling, a_level()'s
  //      companion for the reciprocal vector -- see NearMode docs).
  //   2. Bin I_E into level-l source boxes via T.box_index(l, image.y);
  //      for every OCCUPIED box S accumulate the source-box coefficient
  //        Phi_{l,s}(S) = sum_{a in S} q_a * exp(-i kappa_{l,s}.y_a)
  //      for every mode s in batch (q_a = q[image.atom]).
  //   3. For each target i, let B = T.box_index(l, x_trg_i) and
  //        A_{l,s}(B) = sum_{S in T.colleagues(l,B)} Phi_{l,s}(S)
  //      (colleague boxes with no occupancy contribute 0; A is cached per
  //      distinct B so repeated targets in the same box reuse it).
  //   4. Accumulate, for every s in batch (skipping pi_pair<=0 as a guard
  //      against a degenerate draw), with t_{i,s} = exp(+i kappa_{l,s}.x_i),
  //      Z_{i,s} = a_level(a0_s,l) * t_{i,s} * A_{l,s}(B), and pairFactor_s
  //      = 2.0 if m_s != 0 (reconstructs the {+m,-m} pair from the single
  //      stored half-space mode) else 1.0 (m_s==0 is its own mirror --
  //      self-paired, must NOT be doubled; see NearMode/init() docs):
  //        pot[i]      += (1/p) * pairFactor_s * Re[Z_{i,s}] / pi_pair_s
  //        force[3i+a] += -q[i] * (1/p) * pairFactor_s
  //                       * Re[ i*kappa_{l,s}[a] * Z_{i,s} ] / pi_pair_s
  //                     (== +q[i]*(1/p)*pairFactor_s*kappa_{l,s}[a]
  //                          *Im(Z_{i,s})/pi_pair_s, since Re[i*Z]=-Im(Z);
  //                      same algebraic pattern as RbdmkFar::accumulate).
  // Accumulates (+=, does not zero) into pot[0..ntrg) and force[0..3*ntrg).
  // No-op if batch is empty or ntrg <= 0.
  //
  // CORRECTNESS NOTE (aliasing, from Task 11 review): the trapezoidal mode
  // set only reproduces the true D_l for |r| <~ 2*h_l; corner colleague
  // separations (~3.46*h_l) exceed that alias-free window. eval_level does
  // NOT attempt to suppress this -- it evaluates the SAME trapezoidal
  // plane-wave kernel over the SAME colleague set an equivalent brute-force
  // sum would use, so the two agree by construction. True-kernel accuracy
  // (vs analytic Dl / vs Ewald) is validated elsewhere (Task 17), not here.
  //
  // PHASES: this task computes exp(+/-i kappa.y) directly from coordinates
  // for every (image or target) x mode pair. Task 13's chain driver reuses
  // ONE batch across all levels via phase squaring (kappa_l = 2*kappa_{l-1}
  // => e^{i kappa_l.r} = (e^{i kappa_{l-1}.r})^2); eval_level itself does not
  // yet expose a phase-cached entry point -- a future task may split step 1
  // (phase computation) out so Task 13 can feed precomputed per-atom phases
  // instead of recomputing cos/sin here.
  void eval_level(int l, const RbdmkTree& T, const std::vector<Image>& I_E, const double* x_trg,
                   const double* q, int ntrg, const std::vector<NearMode>& batch, double* pot,
                   double* force) const;

  // PERF variant of eval_level: same arguments, same accumulate-into
  // semantics, same math -- identical output up to fp roundoff (~1e-13
  // relative; eval_level remains the reference implementation). Much faster
  // for large batches: eval_level spends its time in |I_E|*p + ntrg*p libm
  // sincos calls, one per (image-or-target, mode) pair. But every mode's
  // reciprocal vector is an exact integer multiple of the grid spacing,
  // kappa0 = dkappa0 * m componentwise (how init() builds each mode;
  // sample()/build_full() preserve it, negation included), so the level-l
  // plane-wave phase factorizes over the integer indices:
  //   exp(-i kappa_{l,s}.y) = Wx^{m_sx} * Wy^{m_sy} * Wz^{m_sz},
  //   W_d = exp(-i 2^l dkappa0 y_d).
  // Per image (and per target, with the opposite sign), this needs only 3
  // sincos calls plus small per-axis power tables W_d^n built by repeated
  // multiplication over the integer range actually present in the batch
  // (negative n handled via the conjugate); each mode's phase is then two
  // complex multiplies of table entries. Modes are processed grouped by
  // (m_x,m_y) so the Wx*Wy product is shared within a group. The occupied-box
  // coefficient map is a dense slot array instead of an unordered_map.
  // The pi_pair<=0 guard, the m==0-vs-m!=0 self-pair factor, and the
  // (1/p)/pi_pair normalization are exactly eval_level's. If any batch entry
  // violates kappa0 == dkappa0*m exactly (never the case for batches from
  // sample()/half()/build_full()), falls back to eval_level.
  //
  // DIAGNOSTIC (msq): if non-null, must point at batch.size() doubles, and
  // receives (accumulate-into) the per-mode second moment
  //     msq[s] += sum_i q_i^2 * Im(t_{i,s} A_{i,s})^2
  // in BATCH order (the internal (m_x,m_y,m_z) processing permutation is undone
  // on the way out). Multiplied by (a_level * pairFactor)^2 * |kappa_{l,s}|^2
  // this is sum_i |f_{i,s}|^2, the TRUE per-mode force second moment with the
  // (1/p)/pi_pair estimator normalization removed -- the mode-resolved quantity
  // the variance decomposition needs:
  //     c_level = sum_s w_s / pi_s  -  W,
  //     w_s = (1/3N) (a_level*pairFactor)^2 |kappa_s|^2 msq[s],
  //     W   = (1/3N) sum_i |F_{i,level}|^2.
  // Only the msq accumulation is added; pot/force are bit-for-bit what the
  // msq==nullptr call produces. Passing nullptr (the default) costs nothing:
  // the test is hoisted out of the innermost mode loop. The fallback to
  // eval_level does NOT support msq -- a non-null msq with a non-factorizable
  // batch is a caller error and aborts rather than silently returning zeros.
  //
  // DISTRIBUTED (use_twist / xchg): with use_twist the sources are the ntrg OWNED atoms at
  // x_trg with charges q (I_E is ignored and may be empty) and the periodic halo is filled by
  // the phase twist instead of by image particles -- the same substitution accumulate() makes,
  // for the same reason. With xchg non-null the per-rank PARTIAL box coefficients are summed
  // across ranks between the interior build and the twist, which is what makes the result
  // independent of the decomposition. xchg requires use_twist: image particles would double
  // count across subdomains.
  void eval_level_fast(int l, const RbdmkTree& T, const std::vector<Image>& I_E,
                       const double* x_trg, const double* q, int ntrg,
                       const std::vector<NearMode>& batch, double* pot,
                       double* force, double* msq = nullptr, bool use_twist = false,
                       RbdmkBoxExchange* xchg = nullptr) const;

  // Task 13: shared dyadic phase-squaring chain estimator -- the paper's
  // central near-field trick, and the whole point of reusing ONE batch of
  // modes across every level. Computes the FULL near-field sum
  //   Sum_{l=0}^{T.L-1} eval_level(l, T, I_E, x_trg, q, ntrg, batch, ...)
  // (same batch, same math per level) but WITHOUT recomputing the
  // per-(image,mode) and per-(target,mode) trig phases from scratch at every
  // level. Instead:
  //   1. Init level-0 phases once:
  //        z_{a,s} = exp(-i kappa0_s . y_a)   (per image a in I_E, mode s)
  //        t_{i,s} = exp(+i kappa0_s . x_i)   (per target i, mode s)
  //      (algebraically the factorized form of the paper's Implementation
  //      remark 3, z = exp(-i kappa0.x_j) * exp(-i kappa0.(shift.box)), since
  //      y_a = x_j + shift*box exactly and (u*v)^2 = u^2*v^2 -- both factors
  //      square correctly, therefore so does their product computed directly
  //      from y_a here).
  //   2. For l = 0 .. T.L-1: run the SAME box-coefficient + colleague-
  //      aggregate + target-eval algorithm eval_level uses, but reading the
  //      level-l phase off the CURRENT z_{a,s}/t_{i,s} instead of recomputing
  //      cos/sin(kappa_l.r). This is valid because kappa_l = 2^l * kappa0, so
  //      exp(i kappa_l.r) = (exp(i kappa0.r))^(2^l): l repeated squarings of
  //      the level-0 phase equal the level-l phase exactly, up to floating
  //      roundoff. Weight a_level(a0_s,l), self-pair factor (2 for m!=0, 1
  //      for m==0), and the (1/p)/pi_pair_s normalization are exactly as in
  //      eval_level.
  //   3. After processing level l, if l < T.L-1: square elementwise
  //      (z <- z*z, t <- t*t) and renormalize (z <- z/|z|, t <- t/|t|) to
  //      control modulus drift accumulated from repeated squaring's roundoff
  //      (each squaring alone preserves |z|=1 to ~eps, but drift can compound
  //      over many levels; renormalizing every step keeps it bounded).
  //
  // x_trg/ntrg/q_src follow eval_level's convention: conventionally the SAME
  // n particles that produced I_E (ntrg == n; q_src is indexed by BOTH
  // im.atom, for the source-box coefficient, and by target index i, for the
  // force's q_i factor -- exactly as eval_level's single q parameter is used
  // both ways). Accumulates (+=, does not zero) into pot[0..ntrg) and
  // force[0..3*ntrg). No-op if batch is empty, ntrg <= 0, or T.L <= 0 (T.L<=0
  // sums zero levels, i.e. Sum_{l=0}^{-1} is empty by convention).
  //
  // CORRECTNESS CONTRACT (Task 13, the reason this function exists): matches
  // Sum_{l=0}^{T.L-1} eval_level(l,...) to ~1e-9 (potential AND force) --
  // validated directly in test_near.cpp. If it does not, the bug is in the
  // phase init sign, the squaring, the renormalization, or the per-level
  // weight -- NOT a reason to loosen either function's math.
  //
  // DISTRIBUTED (xchg, requires use_twist): sums each rank's PARTIAL level-l box coefficients
  // across ranks between the interior build and the twist. Collective -- every rank must
  // reach it at every level, including a rank with ntrg == 0, which is why that case does not
  // return early when xchg is set.
  void accumulate(const RbdmkTree& T, const std::vector<Image>& I_E, const double* x_trg, int ntrg,
                   const double* q_src, const std::vector<NearMode>& batch, double* pot,
                   double* force, bool use_twist = false,
                   RbdmkBoxExchange* xchg = nullptr) const;

  // PER-LEVEL BATCH SUBSAMPLING variant of accumulate(): level l evaluates only
  // the FIRST p_per_level[l] modes of the same shared batch, instead of all
  // p = batch.size() modes at every level.
  //
  // WHY: the levels contribute very unequally to the estimator variance. Writing
  // Var = Sum_l c_l / p_l with c_l = sigma_l^2 * p_l the (p-independent) per-level
  // variance coefficient, the measured ladder falls off steeply COARSE-WARD, i.e.
  // c_l grows with l (level 0 is the root/coarsest, level L-1 the leaf/finest, so
  // the FINEST near level dominates). Measured on 51k-atom SPC/E water, nz=4,
  // in kcal/mol/A^2:
  //   L=2 (h_leaf=5A):   c = {0.554, 3.412}          ratio 6.2x
  //   L=3 (h_leaf=2.5A): c = {0.555, 3.397, 68.63}   ratios 6.1x then 20x
  // (a 2 M electrolyte is ~4x per rung). accumulate() spends the same p on every
  // level, i.e. cost = L*p and Var = (Sum_l c_l)/p. Spending p_l per level gives
  // cost = Sum_l p_l and Var = Sum_l c_l/p_l, which at fixed total cost is
  // minimised by p_l proportional to sqrt(c_l) (Cauchy-Schwarz), for a variance
  // ratio L*(Sum_l c_l)/(Sum_l sqrt(c_l))^2. Measured against that prediction at
  // matched Sum_l p_l:
  //   L=2, total 64: {32,32} -> {18,46}    1.18x measured (1.18x predicted)
  //   L=3, total 63: {21,21,21} -> {4,11,48} 1.88x measured (1.84x predicted)
  // The ceiling is L, so the gain grows with tree depth; it is small at the
  // shallow depths where the near field is cheap anyway. An allocation scan at
  // L=2 puts the empirical variance minimum at {16,48}-{20,44}, i.e. exactly
  // where sqrt(c_l) says -- cross-level covariance (the levels share a batch
  // prefix, so they are NOT independent) shifts the optimum by less than the
  // rounding to integers does.
  //
  // WHY THE PREFIX, NOT A FRESH DRAW: taking a PREFIX of the shared batch keeps
  // the phase-squaring chain intact. z <- z^2 maps mode s from level l to level
  // l+1 in place, so restricting level l to s < p_l simply stops iterating the
  // tail of the mode axis; no phase is re-derived and no extra sincos is needed.
  // (Internally the squaring loop only advances the leading
  // max_{l' >= l} p_{l'} entries, since the rest are never consumed again.)
  //
  // COST CAVEAT -- READ THIS BEFORE WIRING IT INTO PRODUCTION. `cost = Sum_l p_l`
  // counts the per-level box-coefficient and target-evaluation work only. The
  // one-time level-0 phase init is O((|I_E| + ntrg) * max_l p_l) sincos, and
  // because the optimal allocation INCREASES with l, max_l p_l is the FINEST
  // level's p, well above the uniform p at the same Sum_l p_l. Fitting the two
  // measured points (L=2: {32,32} 0.152 s/batch vs {18,46} 0.208 s/batch;
  // L=3: {21,21,21} 0.125 s vs {4,11,48} 0.256 s) to
  //   t = A * max_l p_l + B * Sum_l p_l
  // gives A ~ 4-5 ms per unit of max_l p_l and B ~ 0.35 ms per unit of
  // Sum_l p_l -- i.e. ONE mode's phase init costs ~12x one (level,mode) pair of
  // per-level work, so the init is ~85% of accumulate()'s runtime in a plain gcc
  // build. There, per-level subsampling LOSES on wall clock (variance x time was
  // 0.86x at L=2 and 0.91x at L=3, i.e. worse) even though the variance gain is
  // real: what it saves in Sum_l p_l it more than pays back in max_l p_l.
  // MEASURED 2026-08-01 on the production build (icpx -O3 -march=x86-64-v4
  // -fp-model=precise -DRBDMK_ENABLE_SVML): the SVML build does NOT flip the
  // balance. variance x time = 0.934 at L=2 (vs 0.86 scalar gcc) -- 16-wide
  // sincos narrows A but the optimal allocation still raises max_l p_l 32 -> 46
  // (wall x1.266) while the 2-level variance ceiling is only 1.18x.
  //
  // WHEN IT PAYS: break-even at depth 3, a clear win at depth >= 4. In the
  // production geometry (h_leaf = 10 A, nz = 4) that is L >~ 320 A for parity and
  // L >~ 640 A to gain. Below that keep accumulate(). Read that as a point IN
  // FAVOUR of the phase-squaring design: the shared batch is near-optimal
  // precisely because phase generation, not mode evaluation, is the bottleneck.
  //
  // UNBIASEDNESS (the whole correctness question): sample() draws the batch iid
  // from pi_pair, so ANY fixed-size prefix of it is itself an iid size-p_l
  // sample from pi_pair. Level l therefore normalises by 1/p_l -- NOT by
  // 1/batch.size() -- and its contribution
  //   Sum_{s < p_l} (1/p_l) * pairFactor_s * Re[Z_{i,s}] / pi_pair_s
  // has expectation Sum_{m in M_D+} pairFactor_m * Re[Z_{i,m}], exactly the
  // deterministic level-l sum that accumulate()'s own 1/p normalisation targets.
  // Every level is thus an unbiased estimator of the SAME per-level quantity as
  // accumulate(), so the total is an unbiased estimator of the same near field;
  // only the variance (and cost) change. The m==0-vs-m!=0 self-pair factor, the
  // pi_pair<=0 degenerate-draw guard, the a_level(a0,l) weight and the FP32
  // phase/coefficient storage are all exactly accumulate()'s.
  //
  // p_per_level[l] is clamped to [0, batch.size()]. p_per_level[l] == 0 DROPS
  // level l from the estimator, which BIASES the total by that level's whole
  // deterministic contribution -- it is not the p_l -> 0 limit of an unbiased
  // level, it is a truncation. Use it only to deliberately omit a level. Every
  // p_per_level[l] >= 1 keeps the estimator unbiased. A p_per_level shorter than
  // T.L leaves the remaining levels at the full batch size, so passing an empty
  // vector reproduces accumulate(). Accumulates (+=, does not zero) into
  // pot[0..ntrg) and force[0..3*ntrg).
  //
  // CONTRACTS (both validated on 51k-atom SPC/E water, L=2):
  //  - p_per_level[l] == batch.size() for every l reproduces accumulate()
  //    BITWISE (it runs the identical arithmetic in the identical order).
  //  - for ANY allocation and ANY single batch,
  //      accumulate_sub(batch, {p_l})  ==  Sum_l eval_level(l, batch[0:p_l])
  //    with each eval_level normalising by its own prefix length, to ~1e-6
  //    relative -- the FP32-phase-vs-FP64-phase gap accumulate() already has
  //    against eval_level, not a normalisation error. This identity is the
  //    per-batch (not merely on-average) statement of the 1/p_l rule, so it is
  //    the test to run if unbiasedness is ever doubted: a 1/batch.size()
  //    mis-normalisation shows up as a p_l/p factor on level l's contribution.
  void accumulate_sub(const RbdmkTree& T, const std::vector<Image>& I_E, const double* x_trg,
                      int ntrg, const double* q_src, const std::vector<NearMode>& batch,
                      const std::vector<int>& p_per_level, double* pot, double* force) const;

  // ---- tree near-field backend (specs/2026-08-07-tree-nearfield-mpi, T1) ----
  //
  // The three functions below are the SOURCE and TARGET ends of the evaluators
  // above, split apart so a distributed tree can carry the middle. They add no
  // physics: inject_tail/inject_head are literally accumulate()'s and
  // eval_level_fast()'s source loops, and eval_from_incoming is literally their
  // target loops, with the box coefficients read from leaf blocks instead of
  // from a box-indexed scratch array. The estimator, the precision per channel,
  // and the arithmetic order within a mode are all unchanged -- deliberately,
  // because these are gated against the very evaluators they were extracted
  // from (test_treeinject.cpp gate (c)).
  //
  // FRAME (D4). xw[3i..3i+2] are coordinates already wrapped into [0, prd[d])
  // -- RBDMK::compute()'s xw_ -- and prd[d] are the box lengths. The cell index
  // comes from the NORMALIZED coordinate u = xw[d]/prd[d] fed to
  // G.cell_of(G.near_leaf_level(), d, u), never from a physical box boundary
  // comparison: cell and subdomain boundaries are exact rationals in [0,1) and
  // comparing them there is what keeps a particle an ulp below the top of its
  // own subdomain inside a cell that subdomain advertises. These functions
  // never see a boxlo.
  //
  // GRID. Everything here is on the INTERIOR grid (nroot[d]*2^l cells per axis,
  // RbdmkTreeGeom node ids), NOT production's padded E-grid; periodicity is a
  // twist applied during colleague aggregation instead of a materialised halo.
  // Level l runs 0..G.nlev()-1 and the leaf level is G.near_leaf_level().

  // Adds q_i * exp(-i kappa_{l} . x_i) into leaf.block(leaf_id(x_i), l)[s] for
  // every owned atom i, every near level l and every mode s of `batch`.
  //
  // The phase is accumulate()'s, operation for operation: build
  // t = exp(+i kappa_0 . x) as complex<float> through rbdmk_wrap_to_f +
  // rbdmk_sincos_f, use conj(t) as the source phase (which is what the twist
  // formulation makes the source phase), and advance to the next level by the
  // same hand-rolled square-and-renormalize. FP32 throughout, because that is
  // what the production tail carries on the wire and a widened injector would
  // simply be measuring a different quantity than the evaluator it feeds.
  void inject_proxy(RbdmkChebProxy&, const RbdmkTreeGeom&, const double*, const double*,
                    const double*, int, const std::vector<NearMode>&, const std::vector<NearMode>&,
                    RbdmkLeafField<float>&, RbdmkLeafField<float>&) const;
  void eval_proxy(RbdmkChebProxy&, const RbdmkLeafField<float>&, const RbdmkLeafField<float>&,
                  const double*, double*, double*) const;
  bool inject_joint(const RbdmkTreeGeom&, const double*, const double*, const double*, int,
                    const std::vector<NearMode>&, const std::vector<NearMode>&,
                    RbdmkLeafField<float>&, RbdmkLeafField<RbdmkHeadScalar>&) const;
  void inject_tail(const RbdmkTreeGeom& G, const double* xw, const double* prd, const double* q,
                   int n, const std::vector<NearMode>& batch, RbdmkLeafField<float>& leaf) const;

  // Same, for the deterministic head: eval_level_fast()'s source loop, i.e.
  // three power-table builds per (atom, level) and two complex multiplies per
  // mode, at RbdmkHeadScalar -- FP32 in a production build, FP64 under
  // -DRBDMK_HEAD_FP64_ORACLE (rbdmk_simd.h states the policy and the rule).
  // The power tables' RECURRENCE is double in both builds and narrows once on
  // store; nothing here ever reduces a phase argument in FP32.
  //
  // Modes are accumulated in NATURAL hbatch order. eval_level_fast permutes
  // them into (m_x,m_y) groups to share the Wx*Wy product; that permutation is
  // an internal of that function's loop structure, not a wire format, and slot
  // s here always means hbatch[s]. Per mode the arithmetic is identical, so
  // this is a reordering of independent accumulators, not a different sum.
  //
  // Requires a factorizable batch (kappa0 == dkappa0*m componentwise, exactly),
  // which is what init()/head_batch()/sample()/build_full() produce; anything
  // else aborts rather than silently injecting a wrong phase, mirroring
  // eval_level_fast's guard under use_twist.
  void inject_head(const RbdmkTreeGeom& G, const double* xw, const double* prd, const double* q,
                   int n, const std::vector<NearMode>& hbatch,
                   RbdmkLeafField<RbdmkHeadScalar>& leaf) const;

  // ONE particle loop, both channel slices [F5]. For atom i with leaf
  // B = leaf_id(x_i) and every level l: read the tail incoming block from
  // Jtail->find(B,l) and the head incoming block from Jhead->find(B,l) -- these
  // hold A_{l,s}, the colleague aggregate for the leaf's level-l ancestor box,
  // exactly what Acache/A_re,A_im hold in the production evaluators -- and
  // apply the production target algebra:
  //   tail (accumulate:1109-1131): FP32 A-values and the FP32 squaring chain
  //     for t_{i,s}, FP64 target algebra, weight invp*pairFactor/pi_pair
  //     applied to Z = a_level(a0,l) * t * A;
  //   head (eval_level_fast:867-917): RbdmkHeadScalar throughout (FP32 in
  //     production, FP64 under -DRBDMK_HEAD_FP64_ORACLE), weight fully folded as
  //     w0 = a_level(a0,l) * (1/p) * pairFactor / pi_pair (for a head_batch,
  //     pi_pair = 1/|H| and p = |H|, so w0 is exactly a_level*pairFactor -- a
  //     deterministic sum, not an estimator).
  // A null channel pointer (or an empty batch) turns that channel off. A leaf
  // with no incoming block for a level contributes nothing for that level;
  // in a complete pipeline that never happens, which is what the audit checks.
  //
  // Accumulates (+=, does not zero) into pot[0..n) and force[0..3n).
  //
  // INTERFACE NOTE. The plan's signature omitted `q`, but the target algebra it
  // names carries q_i in the force (`force += q_i * factor * kappa_l * Im(Z)`;
  // RBDMK::compute() then writes f += qqrd2e * force, "F_hat already carries
  // -q_i"), while pot is per-unit-charge. Returning a force without q_i would
  // silently change what the Task 6 wiring adds to LAMMPS's f[][], so q is a
  // parameter here, in the same position the injectors put it. This is the only
  // deviation from the plan's interface block.
  void eval_from_incoming(const RbdmkTreeGeom& G, const double* xw, const double* prd,
                          const double* q, int n,
                          const std::vector<NearMode>& batch,     // tail (may be empty)
                          const std::vector<NearMode>& hbatch,    // head (may be empty)
                          const RbdmkLeafField<float>* Jtail,
                          const RbdmkLeafField<RbdmkHeadScalar>* Jhead, double* pot,
                          double* force) const;

  // ---- head-kernel path selection (vectorization A/B) --------------------
  //
  // 0 = the LEGACY scalar kernels, kept verbatim in inject_head and
  //     eval_from_incoming and used as the in-binary oracle;
  // 1 = the restructured (leaf-grouped, SoA, mode-major) path with portable
  //     inner kernels;
  // 2 = the same path with the AVX-512 inner kernels from rbdmk_simd.h.
  //
  // Production default is 2 where the CPU supports it, else 1; the environment
  // variable RBDMK_NEAR_VEC overrides it for a whole run (that is how the
  // LAMMPS-level A/B is taken). set_vec_mode() overrides it again, at any point,
  // so a single test process can evaluate the SAME configuration both ways --
  // which is the only way to attribute a force difference to the arithmetic
  // order and nothing else. -1 restores "follow the environment".
  static void set_vec_mode(int m);
  static int vec_mode();

  // Enable the additional reusable sampler/head-plan scratch (the older
  // canonical twist-table cache is independent). 0 follows the original
  // per-call path, 1 enables reuse, and -1 follows RBDMK_REUSE_CACHES (default 1).
  // Like vec_mode(), this supports a same-binary numerical/performance gate.
  static void set_cache_reuse(int m);
  static int cache_reuse();

  // Hoist adjacent head modes' identical XY phase products without reordering
  // modes or changing their accumulator updates. Default 0; -1 follows
  // RBDMK_HEAD_RUN_EVAL. The legacy vec_mode=0 oracle is always unchanged.
  static void set_head_run_eval(int m);
  static int head_run_eval();

  // A force invocation is an explicit coordinate-immutability scope. Leaf
  // grouping may be shared by its injectors and evaluator, then is discarded.
  // No timestep or pointer identity is used to retain groups across invocations.
  // The caller must keep coordinates/geometry fixed until end_force_invocation;
  // ordinary unscoped public evaluator calls always rebuild their grouping.
  void begin_force_invocation() const;
  void end_force_invocation() const;

  struct CacheReuseStats {
    uint64_t tail_distribution_builds = 0;
    uint64_t head_plan_builds = 0;
    uint64_t leaf_group_builds = 0;
    uint64_t head_run_plan_builds = 0;
    uint64_t head_run_eval_calls = 0;
  };
  CacheReuseStats cache_reuse_stats() const { return reuse_stats_; }

  // Atoms visited by the last eval_from_incoming(); == n on a healthy call.
  long long last_eval_visits() const { return last_visits_; }
  // (atom, level, channel) incoming-block LOOKUPS THAT CAME BACK NULL in the last
  // eval_from_incoming(); 0 on a healthy call.
  //
  // WHY IT EXISTS AND WHY last_eval_visits() IS NOT ENOUGH [tree-comm-opt Task 6].
  // The visit counter is incremented once per LOOP ITERATION, before any lookup,
  // so it equals `n` whatever the delivered field contains -- which means the
  // caller's "an atom's leaf was never delivered by scatter_leaves" guard could
  // never actually observe that condition. The evaluator SKIPS a missing block
  // (`if (A)`) and the atom's near field is then silently zero, which is exactly
  // the failure the guard's own comment describes. Found by RED-TREECOMM-PARTICLE
  // (a deliberately broken world bridge under `tree_ranks owners`): the injection
  // landed, the forces changed, and the guard stayed silent. This counts the thing
  // the guard is about.
  //
  // COUNTED IN BOTH EVALUATORS, AND IT WAS NOT UNTIL 2026-08-13 [C2]. Task 6 added
  // the two increments to the legacy scalar path only. The default vmode is 2, so
  // for every commit between merge 6352c04 and this one the counter was identically
  // 0 in production and the caller's abort could not fire -- the same "a guard that
  // cannot fire" defect Task 6 was written to fix, reintroduced by a merge rather
  // than by an edit. Neither branch was an ancestor of the other and neither half
  // was re-derived against the other.
  //
  // THE TWO PATHS AGREE ON THE UNIT, which is what makes one abort message correct
  // for both. The scalar path looks the incoming block up once per (atom, level)
  // and increments by 1; the vectorized path looks it up once per (leaf group,
  // level) and increments by that group's atom count. Same total for the same
  // fault. Whoever adds a third evaluator owes this counter the same arithmetic --
  // a lookup that is served for N atoms is N missed lookups, not one.
  long long last_eval_missing() const { return last_missing_; }
  // Populated only under -DRBDMK_TREE_EVAL_AUDIT; ok() is false otherwise.
  const RbdmkEvalAudit& last_eval_audit() const { return audit_; }

 private:
  // Fills vs_.order / vs_.gid / vs_.gstart with the n atoms grouped by leaf
  // (stable within a leaf). Shared by inject_head and eval_from_incoming's
  // vectorized paths -- see the definition in rbdmk_near.cpp for why both need
  // it. const for the same reason the evaluators are: it writes only scratch.
  void group_by_leaf(const RbdmkTreeGeom& G, const double* xw, const double* prd, int n) const;
  bool prepare_head_cache(const std::vector<NearMode>& batch, int nlev) const;
  void prepare_head_eval_runs() const;

  std::vector<NearMode> half_;
  std::vector<double> cdf_;    // same draws before/after isotropic rescale()

  struct TailDistribution {
    bool valid = false;
    int head = -1;
    double mass = 0.0;
    std::vector<size_t> index;
    std::vector<double> cdf;
  };
  mutable TailDistribution tail_distribution_;

  // Exact field identity is checked, including weights and signed-zero bits.
  // Arbitrary public batches therefore cannot hit a canonical-only plan by
  // accident. init()/rescale() explicitly invalidate the level weights.
  struct HeadPlanCache {
    bool valid = false;
    int nlev = 0;
    double spacing = 0.0;
    int alo[3] = {0, 0, 0}, ahi[3] = {0, 0, 0};
    std::vector<NearMode> batch;
    std::vector<int> mix, miy, miz;
    std::vector<RbdmkModeRun> runs;
    bool eval_runs_valid = false;
    std::vector<RbdmkHeadEvalRun> eval_runs;
    std::vector<RbdmkHeadScalar> weight, kx, ky, kz;
    std::vector<size_t> twist_slots;
    bool twist_slots_valid = false;
  };
  mutable HeadPlanCache head_plan_;
  mutable std::vector<NearMode> twist_slot_batch_;
  mutable bool twist_slots_valid_ = false;

  // Canonical mode tables, built lazily per level. At most 16 MiB of phase
  // values per rank; larger cases and noncanonical batches use the original
  // formula. Like vs_, this mutable scratch assumes one thread per rank.
  mutable std::vector<std::vector<std::complex<float>>> twist_tables_;
  mutable std::vector<size_t> twist_slots_;
  mutable double twist_box_[3] = {0.0, 0.0, 0.0};
  mutable bool twist_box_valid_ = false;
  std::vector<NearMode> ref_half_;    // half_ as init() built it; rescale() source
  double ref_dkappa0_ = 0.0;

  // Per-call scratch for eval_level_fast, held here instead of on the stack.
  //
  // WHY. At 64 ranks the 64-rank profile put 7.8% of TOTAL runtime in the kernel underneath
  // eval_level_fast and another 4.4% under pad_by_twist_field -- page faults, from allocating
  // and zeroing ~1 MB of fresh scratch on every call (phi/A rows are nslot * p doubles, and p
  // is 365 with a head of 4). Reusing the buffers keeps the pages mapped.
  //
  // `slot`/`aslot` also get a TOUCHED-ONLY reset. Sized by the level-l grid, they cost O(nbox)
  // to refill with -1 every call, and nbox does not shrink as ranks are added -- 1000 boxes
  // against ~800 atoms per rank at 64 ranks, so it was pure per-rank overhead that strong
  // scaling could never amortise.
  //
  // `mutable` because eval_level_fast is const: this is scratch, not state. Not thread-safe,
  // which matches the rest of this class (the project targets MPI with one thread per rank).
  struct FastScratch {
    std::vector<int> slot, aslot;
    std::vector<long> occ_list, slot_touched, aslot_touched;
    std::vector<double> phi_re, phi_im, A_re, A_im;
    std::vector<unsigned char> abuilt;
  };
  mutable FastScratch fs_;

  // Per-call scratch for the VECTORIZED head kernels (inject_head /
  // eval_from_incoming's head slice). Held here for the same reason FastScratch
  // is: these buffers are re-touched every step and allocating them per call
  // paid for itself in page faults last time (see FastScratch's note).
  //
  // Three groups:
  //  (1) leaf grouping. `lid` is the leaf id of every atom, `order` the atom
  //      indices sorted into leaf-contiguous runs, and (`gid`, `gstart`) the run
  //      table -- group k is order[gstart[k] .. gstart[k+1]) and lives in leaf
  //      gid[k]. `cnt`/`touched` are the counting-sort histogram with a
  //      touched-only reset (the same O(occupied) discipline FastScratch's
  //      slot/aslot use, and for the same reason: the leaf grid does not shrink
  //      as ranks are added). `pairs` is the sort fallback for a leaf grid too
  //      large to histogram.
  //  (2) the head mode plan: per-mode transposed-table indices (mix/miy/miz)
  //      and the contiguous-run decomposition the injector sweeps.
  //  (3) the phase tables. Two layouts, because the two kernels vectorise on
  //      opposite axes: t?r/t?i are the plain 1D power tables (mode-lane
  //      injector) and t?r8/t?i8 the LANE-TRANSPOSED ones, t?8[k*LANES + lane]
  //      (atom-lane evaluator). wr/wi is the combined y*z table the injector's
  //      runs sweep; accre/accim the leaf block's SoA accumulators; Awr/Awi the
  //      incoming coefficients with w0 folded in, per level.
  struct VecScratch {
    std::vector<long long> lid, gid, touched;
    std::vector<int> order, gstart, cnt;
    std::vector<std::pair<long long, int>> pairs;
    std::vector<int> mix, miy, miz;
    std::vector<RbdmkModeRun> runs;
    // The head channel's tables and accumulators are at RbdmkHeadScalar -- FP32
    // in production. `dre`/`dim` are the DOUBLE scratch the power-table
    // recurrence always runs in before narrowing (rbdmk_pow_table_to; the
    // precision rule is at RbdmkHeadScalar in rbdmk_simd.h). They are sized by
    // the mode-index range per axis, i.e. 2*head_n+1 entries -- nine at head 4 --
    // so keeping the recurrence in double costs nothing measurable against the
    // |H| = 365 modes it feeds.
    std::vector<RbdmkHeadScalar> txr, txi, tyr, tyi, tzr, tzi, wr, wi;
    std::vector<RbdmkHeadScalar> txr8, txi8, tyr8, tyi8, tzr8, tzi8;
    std::vector<RbdmkHeadScalar> accre, accim, Awr, Awi;
    std::vector<RbdmkHeadScalar> hkx, hky, hkz;
    std::vector<double> dre, dim;
    std::vector<unsigned char> apres;
    // (4) the TAIL channel's equivalents. tphb/tcs/tsn are the per-atom phase and
    //     sincos scratch; tre/tim the SoA level-l chain the mode-lane injector
    //     sweeps; t8r/t8i the LANE-TRANSPOSED chain the atom-lane evaluator reads
    //     (float, widened in register -- the wire dtype does not change);
    //     taccre/taccim the leaf block's SoA accumulators; tw/tkx/tky/tkz the
    //     per-(level, mode) weight and level-l reciprocal vector; tAwr/tAwi the
    //     incoming tail coefficients with that weight folded in, per level.
    std::vector<float> tphb, tcs, tsn, tre, tim, taccre, taccim, t8r, t8i;
    std::vector<double> tw, tkx, tky, tkz, tAwr, tAwi;
    std::vector<double> tbasekx, tbaseky, tbasekz;
    std::vector<unsigned char> tpres;
  };
  mutable VecScratch vs_;
  mutable CacheReuseStats reuse_stats_;
  mutable bool force_invocation_active_ = false;
  mutable bool force_groups_valid_ = false;
  mutable const RbdmkTreeGeom* force_group_geom_ = nullptr;
  mutable const double* force_group_xw_ = nullptr;
  mutable double force_group_prd_[3] = {0.0, 0.0, 0.0};
  mutable int force_group_n_ = 0;

  // eval_from_incoming's self-report. `mutable` for the same reason fs_ is:
  // the function is const, and these are diagnostics of the call, not state.
  mutable long long last_visits_ = 0;
  mutable long long last_missing_ = 0;
  mutable RbdmkEvalAudit audit_;
};

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_NEAR_H
