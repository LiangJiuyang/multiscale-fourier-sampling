#ifndef LMP_RBDMK_FAR_H
#define LMP_RBDMK_FAR_H

#include <cstdint>
#include <vector>

namespace LAMMPS_NS {

struct RbdmkKernels;

// One reciprocal-lattice mode in the far-field active half-set M_F+ built by
// RbdmkFar::init (see below for the exact set definition). Field meanings
// (binding for Tasks 9/10, which consume batches drawn from this set):
//   m[3]    integer lattice indices, m != 0.
//   k[3]    reciprocal vector k = 2*pi*m/box (per-axis, orthorhombic box).
//   kmag    |k|.
//   w       the LAMMPS-normalized far weight
//             w(k) = 4*pi * psi_tilde0(kmag*h0/c) / kmag^2,
//           psi_tilde0(s) = prolate0_eval(c,s)/prolate0_eval(c,0) (the
//           normalized PSWF; direct call, no fourier_poly/Green-function
//           table -- the PSWF is its own Fourier transform). Defined only
//           for kmag <= K_F := c/h0 (PSWF support); modes past K_F have
//           w=0 and are excluded from M_F+ entirely (not enumerated, not
//           just zero-weighted).
//   pi_pair the importance-sampling probability of drawing THIS mode out of
//           M_F+, pi_pair = w / sum_{active} w (so summing pi_pair over
//           active() gives exactly 1). A consumer building an unbiased
//           RBE-style estimator from a size-pF batch divides each drawn
//           mode's raw contribution by (pi_pair * pF) -- that reweighting
//           is NOT applied here; RbdmkFar only supplies the draw + the w
//           and pi_pair needed to do it.
struct FarMode {
  int m[3];
  double k[3];
  double kmag;
  double w;
  double pi_pair;
};

// Far-field reciprocal-mode active set + importance sampler for the rbdmk
// kspace style. LAMMPS-independent: only depends on RbdmkKernels for the
// scalars c and h0 (K_F = c/h0). Orthorhombic box only.
//
// Active half-set M_F+ built by init(): integer lattice vectors m (m != 0)
// with k_m = 2*pi*m/box per axis, kept iff:
//   (a) |k_m| <= K_F := c/h0        -- PSWF Fourier support (see FarMode::w);
//   (b) "half-space": the first nonzero component of m is > 0, i.e. exactly
//       one of {m, -m} is ever kept. This halves the real, Hermitian-
//       symmetric reciprocal sum; since w(k) = w(-k), a consumer
//       reconstructing the full sum over {m,-m} must account for BOTH
//       members of each pair from the single stored half (e.g. by doubling
//       the real part of that mode's contribution) -- RbdmkFar does not do
//       this doubling itself.
// k=0 (m=0) is never in the set (tin-foil boundary condition).
struct RbdmkFar {
  // Builds active() = M_F+ for this box and kernel set. Enumerates the
  // integer box |m_d| <= ceil(K_F*box[d]/(2*pi)) per axis, keeps m!=0,
  // half-space, |k_m|<=K_F, computes w and pi_pair=w/sum(w) (over the kept
  // set only). Replaces any previously built active set. box must be a
  // valid (positive, orthorhombic) simulation box; K must already be
  // init()'d (K.c, K.h0 valid).
  void init(const double box[3], const RbdmkKernels& K);

  // Isotropic box rescale (NPT). Rebuilds active() from the set init() last built,
  // with every length scaled by s = (current box)/(box at that init()) and r_c scaled
  // with it: k and kmag by 1/s, w = 4*pi*psi~(k*h0/c)/k^2 by s^2 (k*h0 is invariant).
  // The MEMBERSHIP and pi_pair are copied, never recomputed, so the mode set and the
  // sampling distribution are identical at every s. Re-running init() would re-apply
  // the |k|<=K_F cut to roundoff-perturbed values and could flip a boundary mode.
  // k is re-formed as 2*pi*m/box, bit-for-bit as init() forms it at that box.
  void rescale(const double box[3], double s);

  // Draws pF modes with replacement from active() ~ pi_pair (a size-pF
  // multinomial "pair batch", per the RBE convention), appending copies of
  // the drawn FarMode entries (with their stored w, pi_pair) to batch.
  // batch is cleared first. No-op (batch left empty) if active() is empty
  // or pF <= 0.
  //
  // RNG: a counter-based splitmix64(seed, draw_index) mix (see .cpp) -- NOT
  // a stream/mutable-state RNG. Each of the pF draws maps
  // (seed, draw_index in [0,pF)) to one uniform variate independently, so
  // the same seed reproduces the same batch regardless of call history or
  // call order, matching RBE's "same batch everywhere" requirement (e.g.
  // reproducible across MPI ranks / repeated calls in the same step without
  // any shared RNG state to synchronize). Draw index i selects
  // active()[j] via inverse-CDF search over pi_pair in active()'s
  // insertion order (the order init() built it in, i.e. increasing
  // (mx,my,mz) lexicographically within the kept subset) -- that order is
  // stable for a given (box,K), so it does not itself affect reproducibility.
  void sample(int pF, uint64_t seed, std::vector<FarMode>& batch) const;

  const std::vector<FarMode>& active() const { return active_; }

  // Paired (2*Re) real-space far-field potential + force estimator, LAMMPS-
  // normalized (no qqrd2e -- that scalar is applied later by the kspace
  // class). x is the n particle positions (x[3*i+0..2]), q the n charges,
  // batch a set of modes drawn from active() (e.g. via sample()), V the cell
  // volume. Accumulates (+=, does not zero) into pot[0..n) and
  // force[0..3n).
  //
  // For each mode s in batch: structure factor Sf_s = sum_j q_j * exp(-i
  // k_s.y_j) (y_j = x[3*j..3*j+2]); per target i:
  //   pot[i]      += (1/pF) * (2/V) * Re[ w_s * exp(i k_s.x_i) * Sf_s ] / pi_pair_s
  //   force[3i+a] += -q_i * (1/pF) * (2/V) * Re[ i*k_s[a] * w_s * exp(i k_s.x_i) * Sf_s ] / pi_pair_s
  // where pF = batch.size(). The factor of 2 is the pair (2*Re) doubling
  // that reconstructs the contribution of both m and -m from the single
  // stored half-space mode s (see FarMode/init() docs above). No-op if
  // batch is empty or n <= 0.
  // Partial structure factors over the caller's atoms: sf must hold 2*batch.size() doubles,
  // sf[2s]=Re, sf[2s+1]=Im of Sf_s = sum_j q_j exp(-i k_s . x_j). Split out of accumulate()
  // so a distributed caller can MPI_Allreduce 2*pF doubles between the two passes -- the far
  // field's ENTIRE parallel cost, independent of N, because periodicity is carried by the
  // reciprocal lattice and the sum runs over owned atoms only with no images.
  //
  // Kept free of MPI on purpose: rbdmk_far links into the standalone tests, and the reduction
  // belongs in the translation unit that already owns a communicator.
  void structure_factors(const double* x, const double* q, int n,
                         const std::vector<FarMode>& batch, double* sf) const;

  // sf_in: if non-null, the ALREADY-REDUCED global structure factors from
  // structure_factors() + a reduction. If null, they are computed locally, which is the
  // serial path and is bit-for-bit what this function did before the split. Passing a
  // rank-local sf under MPI would silently use a partial sum -- hence the explicit contract.
  void accumulate(const double* x, const double* q, int n, const std::vector<FarMode>& batch,
                   double V, double* pot, double* force, const double* sf_in = nullptr) const;

  // =========================================================================
  // THE FP32 PRODUCTION FAR FIELD
  // (owner directive 2026-08-11; RBE-EXACT restructure, OWNER OVERRIDE 2026-08-12)
  // =========================================================================
  //
  // structure_factors_f / accumulate_f are the SHIPPING pair: same mathematics
  // as the two above, evaluated as src/KSPACE/rbe.cpp's two fused 16-lane FP32
  // passes (rbdmk_simd.h's FAR-FIELD KERNELS section -- pass 1 mode-lane, pass 2
  // atom-lane, everything in registers between the phase and the store), and
  // communicating FP32 structure factors -- half the wire bytes of the FP64 pair.
  //
  // WHAT IS FP32: EVERYTHING. [OWNER OVERRIDE 2026-08-12] "all-FP32 end to end
  // (phase, sincos, structure-factor accumulation, apply)". The positions the
  // kernels read, the mode table, the RAW phase argument, the transcendental, the
  // structure-factor accumulators, the mode weight A = factor*w*Sf, the per-atom
  // potential/force accumulators, and the structure factors on the wire.
  //
  // THE TWO EXCEPTIONS, and both are O(pF) rather than O(pF*n) -- i.e. neither is
  // in any inner loop, so neither is a performance question:
  //   * the per-mode weight factor*w/pi_pair is formed in DOUBLE and narrowed
  //     once, because pi_pair can be ~1e-4 and the division is per mode, not per
  //     atom;
  //   * the FP32 per-atom accumulators are added into the caller's FP64
  //     pot/force, exactly ONE add per atom per call, because those arrays are
  //     shared with the near channel.
  //
  // TWO RULES THIS OVERRIDE RETIRED, named here because they were written in this
  // file as MANDATORY and a reader of the old text would otherwise think the code
  // had drifted from its own contract:
  //   * the phase is no longer formed or reduced in double. It is a raw FP32 FMA
  //     chain at full magnitude (several hundred radians on a production box) and
  //     SVML's own reduction takes it from there. The resulting error is
  //     ~|k.x|*eps32 = 1e-5..1e-4 rad and GROWS LINEARLY WITH THE BOX EDGE.
  //   * the structure factor is no longer FP64-accumulated. It is one FP32 zmm
  //     lane per mode summed over all n atoms, and its relative error grows like
  //     eps32*sqrt(n/2).
  // Both are accepted by the owner as sitting 4+ orders below the far channel's
  // own sampling noise (rel 0.2-0.9 at the locked operating point). The
  // consequence is that this channel's floor is now BOX-SIZE DEPENDENT and is
  // derived on the largest supported deck: test_farvec.cpp rows B and C hold the
  // measured numbers and the growth, and rbdmk_simd.h's FAR-FIELD KERNELS header
  // states plainly that the "one float rounding" floor is retired here.
  //
  // THE FP64 PAIR ABOVE IS THE ORACLE ARM and is ALWAYS COMPILED, deliberately
  // -- unlike the head channel, whose FP64 arm needs -DRBDMK_HEAD_FP64_ORACLE.
  // Having both in every binary is what lets the numerics gates measure the FP32
  // floor on the SAME configuration and the SAME batch in ONE process, which is
  // the only way to attribute a difference to the precision and nothing else
  // (the same argument RbdmkNear::set_vec_mode's note makes). Which pair
  // PRODUCTION calls is still a compile-time choice and never a runtime one:
  // rbdmk.cpp is written against RbdmkFarScalar below, so a default build calls
  // the FP32 pair and -DRBDMK_FAR_FP64_ORACLE calls the FP64 pair, with one
  // source text either way.
  //
  // NOT const, unlike the FP64 pair: they own per-step scratch (the FP32 SoA
  // position transpose and the padded FP32 mode tables) as members, so a
  // production step does no allocation. The scratch is sized from n and pF on
  // every call. NOTE that the phase/cos/sin tables the pre-override version owned
  // are GONE -- the fused passes keep those values in registers, and deleting
  // those three n-long streams is most of what the restructure bought.
  void structure_factors_f(const double* x, const double* q, int n,
                           const std::vector<FarMode>& batch, float* sf);
  void accumulate_f(const double* x, const double* q, int n, const std::vector<FarMode>& batch,
                    double V, double* pot, double* force, const float* sf_in = nullptr);

  // Far-kernel path selection, mirroring RbdmkNear::set_vec_mode:
  //   0 or 1 = the portable rbdmk_far_*pass_scalar kernels (16-wide lane
  //            emulation + scalar libm sincos) -- the numerics CONTROL;
  //   2      = the AVX-512 pass kernels with the in-register 16-lane sincos.
  // Default 2 where the CPU allows it, else 0. RBDMK_FAR_VEC overrides it for a
  // whole run (that is how a LAMMPS-level A/B is taken); set_vec_mode overrides
  // that again at any point, so ONE process can evaluate the same configuration
  // both ways. -1 restores "follow the environment".
  static void set_vec_mode(int m);
  static int vec_mode();

 private:
  std::vector<FarMode> active_;
  std::vector<double> cdf_;    // insertion-order probabilities; invariant under rescale()
  std::vector<FarMode> ref_active_;    // active_ as init() built it; rescale() source

  // ---- FP32 per-step scratch (see the NOT-const note above) ----------------
  // X0_/X1_/X2_ are the SoA position transpose and are now FLOAT: the phase is a
  // raw FP32 FMA chain, so a double transpose would be 2x the bytes for a value
  // the kernel narrows on load anyway. qf_ is the FP32 charge copy.
  //
  // THE POSITIONS ARE THE SECOND HALF OF THE PHASE ERROR, not just the k table.
  // Narrowing a coordinate that runs to 160 A costs ~1e-5 A, and |k| reaches
  // K_F, so this narrowing contributes to the accepted 1e-5..1e-4-class phase
  // error on the same footing as the raw dot product. Stated here because a
  // reader looking for "where did the double go" will look at the kernels and
  // find only half the answer.
  std::vector<float> X0_, X1_, X2_, qf_;
  // The FP32 mode tables the two passes read. kxm_/kym_/kzm_ are padded UP to a
  // multiple of 16 with zero-k entries because pass 1's lanes are modes; Arm_/Aim_
  // are pF long (pass 2's mode loop is scalar) and hold the per-mode complex
  // weight A = factor*w*Sf formed in double and narrowed once. sfr_/sfi_ are
  // pass 1's padded outputs before the caller copies the first pF into its
  // interleaved wire buffer.
  std::vector<float> kxm_, kym_, kzm_, Arm_, Aim_, sfr_, sfi_;

  // AoS -> SoA FP32 transpose + charge copy + scratch sizing. Both FP32 entry
  // points call it; under MPI that means the transpose runs twice per step,
  // which is O(n) against the pass's O(pF*n) and measured below 1 %.
  void prepare_f(const double* x, const double* q, int n);
  // Fills kxm_/kym_/kzm_ from the batch, zero-padded to a multiple of 16, and
  // returns that padded length. Modes with pi_pair <= 0 keep their k (the caller
  // zeroes their OUTPUT instead) -- see the note at structure_factors_f.
  int build_mode_table(const std::vector<FarMode>& batch);
};

// ===========================================================================
// WHICH PAIR PRODUCTION CALLS, AND THE WIRE DTYPE THAT FOLLOWS FROM IT
// ===========================================================================
//
// PRODUCTION is FP32 ([OWNER OVERRIDE 2026-08-10] extended to the far field by
// the owner on 2026-08-11: FP32 production, no mixed production path, FP64
// available as a non-default oracle). -DRBDMK_FAR_FP64_ORACLE swings the entire
// far channel -- kernels, structure-factor accumulation, wire payload, apply
// pass -- back to double, mirroring what RBDMK_HEAD_FP64_ORACLE does for the
// head, and is what the far suites' oracle arm builds. It is a BUILD FLAG, never
// a runtime switch: a default binary reaches no FP64 far production path.
//
// -DRBDMK_HEAD_FP64_ORACLE implies it, so `ORACLE=1` on the existing test
// runners keeps meaning "every channel in this binary is at its oracle
// precision" and no runner had to learn a second flag.
#if defined(RBDMK_FAR_FP64_ORACLE) || defined(RBDMK_HEAD_FP64_ORACLE)
using RbdmkFarScalar = double;
enum { RBDMK_FAR_IS_FP32 = 0 };
#else
using RbdmkFarScalar = float;
enum { RBDMK_FAR_IS_FP32 = 1 };
#endif

// Overload-dispatched entry points, so rbdmk.cpp is written once against
// RbdmkFarScalar rather than #ifdef'd at each of its three call sites. Resolution
// is on the structure-factor buffer's type -- which is also the wire dtype, so the
// buffer, the kernels and the MPI datatype cannot disagree by construction.
inline void rbdmk_far_sf(RbdmkFar& F, const double* x, const double* q, int n,
                         const std::vector<FarMode>& batch, double* sf) {
  F.structure_factors(x, q, n, batch, sf);
}
inline void rbdmk_far_sf(RbdmkFar& F, const double* x, const double* q, int n,
                         const std::vector<FarMode>& batch, float* sf) {
  F.structure_factors_f(x, q, n, batch, sf);
}
inline void rbdmk_far_apply(RbdmkFar& F, const double* x, const double* q, int n,
                            const std::vector<FarMode>& batch, double V, double* pot, double* force,
                            const double* sf_in) {
  F.accumulate(x, q, n, batch, V, pot, force, sf_in);
}
inline void rbdmk_far_apply(RbdmkFar& F, const double* x, const double* q, int n,
                            const std::vector<FarMode>& batch, double V, double* pot, double* force,
                            const float* sf_in) {
  F.accumulate_f(x, q, n, batch, V, pot, force, sf_in);
}

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_FAR_H
