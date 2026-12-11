#include "rbdmk_far.h"
#include "rbdmk_simd.h"
#include <vector>
#include "math_const.h"
#include "math_pswf.h"
#include "rbdmk_kernels.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>     // std::fprintf, for the RBDMK_RED_FAR_DROP_MODE refusal (test-only)
#include <cstdlib>
#include <cstring>    // std::strchr, for the RBDMK_RED_FAR_WINDOW parse (test-only)

using LAMMPS_NS::MathConst::MY_2PI;
using LAMMPS_NS::MathConst::MY_4PI;

namespace LAMMPS_NS {

namespace {

// Counter-based splitmix64: mixes (seed, i) into a 64-bit value with no
// persistent/mutable state, so calling it for the same (seed,i) always
// returns the same result regardless of history or call order. This is
// exactly splitmix64's usual per-step update (state += golden; finalize)
// with the running state replaced by seed + i*golden, i.e. one independent
// splitmix64 "step" per draw index i rather than a stream advanced i times.
inline uint64_t splitmix64(uint64_t seed, uint64_t i) {
  uint64_t z = seed + i * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

// Maps a splitmix64 draw to a uniform double in [0,1) using the top 53 bits
// (double mantissa precision).
inline double uniform01(uint64_t z) {
  return (double) (z >> 11) * (1.0 / 9007199254740992.0);    // 2^-53
}

}    // namespace

void RbdmkFar::init(const double box[3], const RbdmkKernels& K) {
  active_.clear();

  const double KF = K.c / K.h0;
  const double psi0_at_0 = MathPSWF::prolate0_eval(K.c, 0.0);

  int Mmax[3];
  for (int d = 0; d < 3; ++d) {
    int mm = (int) std::ceil(KF * box[d] / MY_2PI);
    Mmax[d] = mm < 0 ? 0 : mm;
  }

  for (int mx = -Mmax[0]; mx <= Mmax[0]; ++mx) {
    for (int my = -Mmax[1]; my <= Mmax[1]; ++my) {
      for (int mz = -Mmax[2]; mz <= Mmax[2]; ++mz) {
        if (mx == 0 && my == 0 && mz == 0) continue;
        // half-space: first nonzero component of m must be > 0
        if (mx < 0) continue;
        if (mx == 0 && my < 0) continue;
        if (mx == 0 && my == 0 && mz < 0) continue;

        double k[3] = {MY_2PI * mx / box[0], MY_2PI * my / box[1], MY_2PI * mz / box[2]};
        double kmag = std::sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]);
        if (kmag > KF) continue;

        double s = kmag * K.h0 / K.c;
        double psi_tilde0 = MathPSWF::prolate0_eval(K.c, s) / psi0_at_0;
        double w = MY_4PI * psi_tilde0 / (kmag * kmag);

        FarMode fm;
        fm.m[0] = mx;
        fm.m[1] = my;
        fm.m[2] = mz;
        fm.k[0] = k[0];
        fm.k[1] = k[1];
        fm.k[2] = k[2];
        fm.kmag = kmag;
        fm.w = w;
        fm.pi_pair = 0.0;    // filled below, once the normalization sum is known
        active_.push_back(fm);
      }
    }
  }

  double wsum = 0.0;
  for (const auto& fm : active_) wsum += fm.w;
  for (auto& fm : active_) fm.pi_pair = fm.w / wsum;
  ref_active_ = active_;
  // Preserve the original accumulation order and inverse-CDF boundaries exactly.
  cdf_.resize(active_.size());
  double running = 0.0;
  for (size_t j = 0; j < active_.size(); ++j) {
    running += active_[j].pi_pair;
    cdf_[j] = running;
  }
  if (!cdf_.empty()) cdf_.back() = std::max(cdf_.back(), 1.0);
}

void RbdmkFar::rescale(const double box[3], double s) {
  active_ = ref_active_;
  for (auto& fm : active_) {
    for (int d = 0; d < 3; ++d) fm.k[d] = MY_2PI * fm.m[d] / box[d];
    fm.kmag = std::sqrt(fm.k[0] * fm.k[0] + fm.k[1] * fm.k[1] + fm.k[2] * fm.k[2]);
    fm.w *= s * s;
  }
}

void RbdmkFar::sample(int pF, uint64_t seed, std::vector<FarMode>& batch) const {
  batch.clear();
  if (active_.empty() || pF <= 0) return;
  batch.reserve((size_t) pF);

#ifdef RBDMK_DISABLE_STEP_CACHES
  // CDF over active_ in its (fixed, init()-determined) insertion order.
  std::vector<double> cdf(active_.size());
  double running = 0.0;
  for (size_t j = 0; j < active_.size(); ++j) {
    running += active_[j].pi_pair;
    cdf[j] = running;
  }
  // Roundoff guard: fp summation of pi_pair may land a hair below 1.0, which
  // would make upper_bound() miss a uniform draw arbitrarily close to 1.
  cdf.back() = std::max(cdf.back(), 1.0);

#else
  const std::vector<double>& cdf = cdf_;
#endif

  for (int i = 0; i < pF; ++i) {
    double u = uniform01(splitmix64(seed, (uint64_t) i));
    size_t idx = (size_t) (std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
    if (idx >= active_.size()) idx = active_.size() - 1;
    batch.push_back(active_[idx]);
  }
}

void RbdmkFar::structure_factors(const double* x, const double* q, int n,
                                  const std::vector<FarMode>& batch, double* sf) const {
  // Partial structure factors over the atoms this caller owns: sf[2s] = Re, sf[2s+1] = Im of
  // Sf_s = sum_j q_j exp(-i k_s . x_j). Split out of accumulate() so a distributed caller can
  // MPI_Allreduce the 2*pF doubles between the two passes; periodicity is carried by the
  // reciprocal lattice, so this sums over OWNED atoms only and needs no images.
  //
  // This deliberately does NOT take an MPI communicator: rbdmk_far stays MPI-free so the
  // standalone tests can link it, and the reduction lives in the one translation unit that
  // already has a communicator.
  const int pF = (int) batch.size();
  for (int s = 0; s < 2 * pF; ++s) sf[s] = 0.0;
  if (pF <= 0 || n <= 0) return;
  std::vector<double> ph((size_t) n), cs((size_t) n), sn((size_t) n);
  for (int s = 0; s < pF; ++s) {
    const FarMode& fm = batch[s];
    if (fm.pi_pair <= 0.0) continue;
    const double kx = fm.k[0], ky = fm.k[1], kz = fm.k[2];
    for (int j = 0; j < n; ++j) ph[j] = kx * x[3 * j] + ky * x[3 * j + 1] + kz * x[3 * j + 2];
    rbdmk_sincos(ph.data(), cs.data(), sn.data(), n);
    double sfr = 0.0, sfi = 0.0;
    for (int j = 0; j < n; ++j) {
      sfr += q[j] * cs[j];
      sfi -= q[j] * sn[j];
    }
    sf[2 * s] = sfr;
    sf[2 * s + 1] = sfi;
  }
}

void RbdmkFar::accumulate(const double* x, const double* q, int n, const std::vector<FarMode>& batch,
                           double V, double* pot, double* force, const double* sf_in) const {
  const int pF = (int) batch.size();
  if (pF <= 0 || n <= 0) return;
  const double invPF = 1.0 / (double) pF;

  // PERF: the structure-factor pass and the target pass need the SAME phase
  // k.x_j, so it is evaluated once per mode into scratch and reused -- halving
  // the transcendental count outright -- and the sincos is taken through
  // rbdmk_sincos, which vectorizes 8 doubles/instruction under Intel+AVX-512
  // (SVML), the same lever rbe.cpp uses. Loop order is mode-outer/atom-inner,
  // so the vectorized axis has a long trip count.
  std::vector<double> ph((size_t) n), cs((size_t) n), sn((size_t) n);

  for (int s = 0; s < pF; ++s) {
    const FarMode& fm = batch[s];
    if (fm.pi_pair <= 0.0) continue;    // guard: undefined weight, skip degenerate draw
    const double kx = fm.k[0], ky = fm.k[1], kz = fm.k[2];

    for (int j = 0; j < n; ++j) ph[j] = kx * x[3 * j] + ky * x[3 * j + 1] + kz * x[3 * j + 2];
    rbdmk_sincos(ph.data(), cs.data(), sn.data(), n);

    // Structure factor Sf = sum_j q_j * exp(-i k.y_j). With sf_in supplied (the distributed
    // path) it is the ALREADY-REDUCED global value and must not be recomputed here, since
    // this rank only holds part of the sum. Without it, compute locally -- which is the
    // serial path and is bit-for-bit what this function did before the split.
    double sfr, sfi;
    if (sf_in) {
      sfr = sf_in[2 * s];
      sfi = sf_in[2 * s + 1];
    } else {
      sfr = 0.0;
      sfi = 0.0;
      for (int j = 0; j < n; ++j) {
        sfr += q[j] * cs[j];
        sfi -= q[j] * sn[j];
      }
    }
    const std::complex<double> Sf(sfr, sfi);

    // (1/pF) * (2/V) / pi_pair : importance-sampling reweight * pair-doubling * volume.
    const double factor = invPF * (2.0 / V) / fm.pi_pair;

    for (int i = 0; i < n; ++i) {
      std::complex<double> eik(cs[i], sn[i]);
      std::complex<double> Z = fm.w * eik * Sf;    // w * exp(i k.x_i) * Sf

      pot[i] += factor * Z.real();

      // F_i,a += -q_i*(1/pF)*(2/V)*Re[i*k_a*Z]/pi_pair, and Re[i*k_a*Z] = -k_a*Im(Z),
      // so F_i,a += q_i*(1/pF)*(2/V)*k_a*Im(Z)/pi_pair.
      const double coeff = q[i] * factor * Z.imag();
      force[3 * i + 0] += coeff * kx;
      force[3 * i + 1] += coeff * ky;
      force[3 * i + 2] += coeff * kz;
    }
  }
}

// ===========================================================================
// THE FP32 PRODUCTION FAR FIELD -- rbe.cpp's KERNEL, LITERALLY
// ===========================================================================
//
// [OWNER OVERRIDE 2026-08-12] "The far field shall be implemented EXACTLY as
// RBE's kernel: single fused in-register pass, all-FP32 end to end (phase,
// sincos, structure-factor accumulation, apply)." Target: rbe.cpp's
// 0.94 ns/(mode*atom) (rbebench-report.md §12.1).
//
// LOOP SHAPE: rbe.cpp's, with its OPPOSITE lane axes -- pass 1 puts 16 MODES in
// the lanes and broadcasts the atom, pass 2 puts 16 ATOMS in the lanes and
// broadcasts the mode. The arithmetic lives in rbdmk_simd.h
// (rbdmk_far_sfpass_* / rbdmk_far_applypass_*); this file's job is the mode
// tables, the double-precision O(pF) weight arithmetic, and the wire.
//
// THIS REPLACED A DELIBERATELY DIFFERENT SHAPE, and recording why the earlier
// reasoning stopped applying matters more than recording the new code:
//
//   The 2026-08-11 FP32 conversion ran BOTH passes atom-lane with a shared
//   phase/cos/sin table, so that pF never wasted a mode lane and each (mode,
//   atom) paid ONE transcendental instead of rbe.cpp's 2.6 (at pF=20:
//   ceil(20/16)*16 + 20 = 52 sincos per atom for 20 useful modes). That was the
//   right call FOR pF = 20, which was production then.
//
//   Two things changed. (1) The locked operating point moved to pF = 100
//   (rbebench-report.md §10.2/§12.1), where rbe.cpp's mode-lane padding costs
//   10.7 % of one pass instead of 60 %. (2) The measurement came in: the shared
//   phase table made three of the four kernels STREAMING-bound -- AVX-512 bought
//   the phase kernel 1.03x and the apply kernel 1.02x -- and the whole pass
//   measured 2.31 ns/(mode*atom) against rbe.cpp's 0.94 doing 2.12x the
//   transcendental work. The table that saved the sincos cost more in memory
//   traffic than the sincos it saved. So the trade inverts at the locked point,
//   and the loop shape follows the operating point rather than the other way
//   round.
//
// PARALLEL DECOMPOSITION IS UNCHANGED by all of this. The far field takes no
// tree, no exchange context and no relay: it reads only wrapped positions,
// charges and its own mode batch, and its entire communication is the one
// Allreduce of 2*pF structure factors that rbdmk.cpp does between the two calls
// below. The wire dtype is float, halving those bytes.

namespace {

// 0/1 = portable kernels, 2 = AVX-512. Resolved once against the CPU. See
// RbdmkFar::set_vec_mode in the header for why this is a runtime switch and not
// two builds.
int g_far_vec_override = -1;

inline int rbdmk_far_vec_resolve(int want) {
  if (want >= 2 && rbdmk_avx512_supported()) return 2;
  return 0;
}

inline int rbdmk_far_vec() {
  if (g_far_vec_override >= 0) return rbdmk_far_vec_resolve(g_far_vec_override);
  static const int m = []() {
    const char* e = std::getenv("RBDMK_FAR_VEC");
    return rbdmk_far_vec_resolve((e && *e) ? std::atoi(e) : 2);
  }();
  return m;
}

// ---- the two kernel dispatchers ------------------------------------------
// One #ifdef each, here, rather than one at every call site: rbdmk_far_vec()
// can only return 2 when RBDMK_HAVE_AVX512_TARGET is compiled AND the CPU
// supports it (rbdmk_far_vec_resolve), so on a build without the target
// attribute these collapse to the scalar kernels with no dead branch.

inline void far_sfpass(int vm, const float* X0, const float* X1, const float* X2, const float* qf,
                       int n, const float* kxm, const float* kym, const float* kzm, int pFpad,
                       float* sfr, float* sfi) {
#ifdef RBDMK_HAVE_AVX512_TARGET
  if (vm >= 2) {
    rbdmk_far_sfpass_avx512(X0, X1, X2, qf, n, kxm, kym, kzm, pFpad, sfr, sfi);
    return;
  }
#else
  (void) vm;
#endif
  rbdmk_far_sfpass_scalar(X0, X1, X2, qf, n, kxm, kym, kzm, pFpad, sfr, sfi);
}

inline void far_applypass(int vm, const float* X0, const float* X1, const float* X2,
                          const float* qf, int n, const float* kxm, const float* kym,
                          const float* kzm, const float* Ar, const float* Ai, int pF, double* pot,
                          double* force) {
#ifdef RBDMK_HAVE_AVX512_TARGET
  if (vm >= 2) {
    rbdmk_far_applypass_avx512(X0, X1, X2, qf, n, kxm, kym, kzm, Ar, Ai, pF, pot, force);
    return;
  }
#else
  (void) vm;
#endif
  rbdmk_far_applypass_scalar(X0, X1, X2, qf, n, kxm, kym, kzm, Ar, Ai, pF, pot, force);
}

#ifdef RBDMK_RED_FAR_DROP_MODE
// ===========================================================================
// TEST-ONLY FAULT INJECTION: RBDMK_RED_FAR_DROP_MODE
// ===========================================================================
// The whole thing lives inside this #ifdef, so a build that does not define the
// macro contains none of it -- the default object is bit-identical with and
// without this block present in the source, which is the same discipline
// rbdmk_tree_comm.cpp's REDs follow.
//
// WHAT IT DOES. The LAST mode of the far batch is dropped from the APPLY pass
// only: the structure factor still includes it, so the estimator quietly loses
// 1/pF of its far contribution with no abort, no error line and no lost atom.
// A silent force fault, which is the only kind worth gating with a number.
//
// WHY IT HAD TO EXIST, and it is a finding rather than a convenience. The replay
// gate (test/rbdmk/lammps/run_mdreplay.sh) needs a fail-first proof, and the
// obvious candidate -- RBDMK_RED_OMIT_NEW_LEAF, which the thermo gates use --
// CANNOT fire under replay. Measured, not assumed: that RED needs a leaf to
// become newly touched on an edge that ALREADY HAS A CACHED LAYOUT
// (`smiss_.empty() && !E.ids.empty()`), and LAMMPS `rerun` calls KSpace::setup()
// once per frame (verified: one "RBDMK topology" banner per frame), which
// rebuilds the leaf transport and empties that cache every frame. So the
// incremental-schedule fault class is OUTSIDE the replay gate's reach by
// construction, while it is exactly what the thermo gates DO cover. The two gates
// are complements, not substitutes, and this injection is the force-class fault
// the replay gate is entitled to be measured against.
//
// THE WINDOW. RBDMK_RED_FAR_WINDOW="lo:hi" bounds the fault to a range of CALLS
// to accumulate_f -- which is once per step in a run and once per FRAME in a
// replay, and the script says which it means. It exists so the BURST shape can be
// demonstrated: a fault touching a minority of frames is invisible to a median
// over a trace (carry-forward G-2b) and must be caught by a per-frame gate at the
// first frame inside the window. Unset = active on every call.
namespace {
inline bool rbdmk_red_far_active(long long call) {
  static long long lo = -1, hi = -1;
  static bool init = false;
  if (!init) {
    init = true;
    const char* e = std::getenv("RBDMK_RED_FAR_WINDOW");
    if (e && *e) {
      const char* colon = std::strchr(e, ':');
      if (colon) {
        lo = std::atoll(e);
        hi = std::atoll(colon + 1);
      }
    }
  }
  if (lo < 0 || hi < lo) return true;    // no window => every call
  return call >= lo && call <= hi;
}
}    // namespace
#endif

}    // namespace

void RbdmkFar::set_vec_mode(int m) { g_far_vec_override = m; }
int RbdmkFar::vec_mode() { return rbdmk_far_vec(); }

void RbdmkFar::prepare_f(const double* x, const double* q, int n) {
  const size_t un = (size_t) (n < 0 ? 0 : n);
  X0_.resize(un);
  X1_.resize(un);
  X2_.resize(un);
  qf_.resize(un);
  for (size_t j = 0; j < un; ++j) {
    X0_[j] = (float) x[3 * j];
    X1_[j] = (float) x[3 * j + 1];
    X2_[j] = (float) x[3 * j + 2];
    qf_[j] = (float) q[j];
  }
}

int RbdmkFar::build_mode_table(const std::vector<FarMode>& batch) {
  const int pF = (int) batch.size();
  const int L = (int) RBDMK_FAR_LANES;
  const int pFpad = ((pF + L - 1) / L) * L;
  kxm_.assign((size_t) pFpad, 0.0f);
  kym_.assign((size_t) pFpad, 0.0f);
  kzm_.assign((size_t) pFpad, 0.0f);
  for (int s = 0; s < pF; ++s) {
    kxm_[(size_t) s] = (float) batch[(size_t) s].k[0];
    kym_[(size_t) s] = (float) batch[(size_t) s].k[1];
    kzm_[(size_t) s] = (float) batch[(size_t) s].k[2];
  }
  return pFpad;
}

void RbdmkFar::structure_factors_f(const double* x, const double* q, int n,
                                    const std::vector<FarMode>& batch, float* sf) {
  const int pF = (int) batch.size();
  for (int s = 0; s < 2 * pF; ++s) sf[s] = 0.0f;
  if (pF <= 0 || n <= 0) return;
  prepare_f(x, q, n);
  const int pFpad = build_mode_table(batch);
  sfr_.assign((size_t) pFpad, 0.0f);
  sfi_.assign((size_t) pFpad, 0.0f);

  far_sfpass(rbdmk_far_vec(), X0_.data(), X1_.data(), X2_.data(), qf_.data(), n, kxm_.data(),
             kym_.data(), kzm_.data(), pFpad, sfr_.data(), sfi_.data());

  // Padded lanes past pF are dropped here, and so are the DEGENERATE draws:
  // pi_pair <= 0 means the importance weight is undefined, so the mode
  // contributes nothing (accumulate_f gives it A = 0 for the same reason). The
  // fused pass computes those lanes anyway -- a lane cannot be skipped -- so the
  // guard moves from the loop head to the store, which is where it costs nothing.
  // sample() only ever draws pi_pair > 0 modes, so this is defensive against a
  // hand-built batch, exactly as the pre-override `continue` was.
  for (int s = 0; s < pF; ++s) {
    const bool live = batch[(size_t) s].pi_pair > 0.0;
    sf[2 * s] = live ? sfr_[(size_t) s] : 0.0f;
    sf[2 * s + 1] = live ? sfi_[(size_t) s] : 0.0f;
  }
}

void RbdmkFar::accumulate_f(const double* x, const double* q, int n,
                             const std::vector<FarMode>& batch, double V, double* pot, double* force,
                             const float* sf_in) {
  const int pF = (int) batch.size();
  if (pF <= 0 || n <= 0) return;
  prepare_f(x, q, n);
  const int vm = rbdmk_far_vec();
  const int pFpad = build_mode_table(batch);
  const double invPF = 1.0 / (double) pF;

  // Structure factors. With sf_in supplied (the distributed path) they are the
  // ALREADY-REDUCED global values and must not be recomputed here -- this rank
  // holds only part of the sum. Without it, run pass 1 locally, which is the
  // serial path.
  const float* sfr = nullptr;
  const float* sfi = nullptr;
  if (!sf_in) {
    sfr_.assign((size_t) pFpad, 0.0f);
    sfi_.assign((size_t) pFpad, 0.0f);
    far_sfpass(vm, X0_.data(), X1_.data(), X2_.data(), qf_.data(), n, kxm_.data(), kym_.data(),
               kzm_.data(), pFpad, sfr_.data(), sfi_.data());
    sfr = sfr_.data();
    sfi = sfi_.data();
  }

  // The whole mode-constant weight, formed in DOUBLE and narrowed ONCE:
  // A = (1/pF)*(2/V)/pi_pair * w * Sf. O(pF) work, not O(pF*n), so there is no
  // reason for any of it to be FP32 -- and pi_pair can be ~1e-4, so the division
  // in particular stays double. A degenerate draw (pi_pair <= 0, undefined
  // weight) gets A = 0, which is the fused-loop equivalent of the pre-override
  // `continue`: its lanes are still evaluated but contribute exactly nothing.
  Arm_.assign((size_t) pF, 0.0f);
  Aim_.assign((size_t) pF, 0.0f);
  int pF_apply = pF;
#ifdef RBDMK_RED_FAR_DROP_MODE
  // Call index for the RED window. Only compiled into an injected build.
  static long long red_call = -1;
  ++red_call;
  // RED: the LAST mode's contribution never reaches the targets. In the fused
  // shape that is one shorter mode loop rather than a `continue`, which drops
  // exactly the same term -- the structure factor still includes the mode, so the
  // estimator quietly loses 1/pF of its far contribution. See the note at
  // rbdmk_red_far_active.
  // A COUPLING THE `continue`-BASED RED DID NOT HAVE, recorded so it cannot rot into a
  // silent no-op: this drops the LAST mode by shortening the loop, so if that mode
  // happened to have pi_pair <= 0 its A is already zero and the RED would remove
  // nothing. sample() never draws such a mode (it draws BY pi_pair), so this is
  // defensive only -- but a RED that can quietly not fire is worth the check, and this
  // makes it LOUD instead of quiet.
  if (rbdmk_red_far_active(red_call) && pF_apply > 0) {
    if (batch[(size_t) (pF_apply - 1)].pi_pair <= 0.0) {
      std::fprintf(stderr,
                   "RBDMK_RED_FAR_DROP_MODE: the last batch mode has pi_pair <= 0, so its "
                   "contribution is already zero and this RED would not fire. Refusing to "
                   "report a silent no-op as an injected fault.\n");
      std::abort();
    }
    --pF_apply;
  }
#endif
  for (int s = 0; s < pF; ++s) {
    const FarMode& fm = batch[(size_t) s];
    if (fm.pi_pair <= 0.0) continue;
    const double sr = sf_in ? (double) sf_in[2 * s] : (double) sfr[(size_t) s];
    const double si = sf_in ? (double) sf_in[2 * s + 1] : (double) sfi[(size_t) s];
    const double aw = invPF * (2.0 / V) / fm.pi_pair * fm.w;
    Arm_[(size_t) s] = (float) (aw * sr);
    Aim_[(size_t) s] = (float) (aw * si);
  }

  far_applypass(vm, X0_.data(), X1_.data(), X2_.data(), qf_.data(), n, kxm_.data(), kym_.data(),
                kzm_.data(), Arm_.data(), Aim_.data(), pF_apply, pot, force);
}

}    // namespace LAMMPS_NS
