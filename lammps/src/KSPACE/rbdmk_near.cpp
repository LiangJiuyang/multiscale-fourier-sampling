#include "rbdmk_near.h"
#include "math_const.h"
#include "math_pswf.h"
#include "rbdmk_kernels.h"
#include "rbdmk_simd.h"
#include "rbdmk_head_tensor.h"
#include "rbdmk_leaf_batch.h"
#include "rbdmk_leaf_eval.h"
#include "rbdmk_cheb_proxy.h"
#include <optional>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

using LAMMPS_NS::MathConst::MY_2PI;
using LAMMPS_NS::MathConst::MY_4PI;
using LAMMPS_NS::MathConst::MY_PI;

namespace LAMMPS_NS {

namespace {

// Counter-based splitmix64: mixes (seed, i) into a 64-bit value with no
// persistent state, so (seed,i) always maps to the same result regardless of
// call history/order. Identical construction to RbdmkFar (see rbdmk_far.cpp).
inline uint64_t splitmix64(uint64_t seed, uint64_t i) {
  uint64_t z = seed + i * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

inline double uniform01(uint64_t z) {
  return (double) (z >> 11) * (1.0 / 9007199254740992.0);    // 2^-53
}

int g_cache_reuse_override = -1;
int g_head_run_eval_override = -1;

inline bool rbdmk_head_run_eval() {
  if (g_head_run_eval_override >= 0) return g_head_run_eval_override != 0;
  static const bool enabled = []() {
    const char* e = std::getenv("RBDMK_HEAD_RUN_EVAL");
    return e && std::strcmp(e, "1") == 0;
  }();
  return enabled;
}

inline bool rbdmk_cache_reuse() {
#ifdef RBDMK_DISABLE_STEP_CACHES
  return false;
#else
  if (g_cache_reuse_override >= 0) return g_cache_reuse_override != 0;
  static const bool enabled = []() {
    const char* e = std::getenv("RBDMK_REUSE_CACHES");
    return !e || !*e || std::atoi(e) != 0;
  }();
  return enabled;
#endif
}

// NearMode has padding between m and kappa0; comparing the struct's raw bytes
// would turn that padding into part of the public batch identity.
inline bool rbdmk_same_modes(const std::vector<NearMode>& a,
                             const std::vector<NearMode>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::memcmp(a[i].m, b[i].m, sizeof(a[i].m)) != 0 ||
        std::memcmp(a[i].kappa0, b[i].kappa0, sizeof(a[i].kappa0)) != 0 ||
        std::memcmp(&a[i].a0, &b[i].a0, sizeof(a[i].a0)) != 0 ||
        std::memcmp(&a[i].pi_pair, &b[i].pi_pair, sizeof(a[i].pi_pair)) != 0)
      return false;
  return true;
}

// c2 = int_0^1 psi0(x) x^2 dx / int_0^1 psi0(x) dx, via composite Simpson.
// psi0 is smooth on [0,1], so a fine Simpson rule is effectively exact. Used
// for the m=0 continuous limit of a_{0,m}: psi~0''(0)/c^2 = -c2 (the prolate
// eigenfunction/moment identity, matching dmk prolate_intvals c2).
double moment_c2(double c) {
  const int Nq = 4000;
  const double h = 1.0 / Nq;
  double num = 0.0, den = 0.0;
  for (int i = 0; i <= Nq; ++i) {
    double x = i * h;
    double w = (i == 0 || i == Nq) ? 1.0 : ((i & 1) ? 4.0 : 2.0);
    double f = MathPSWF::prolate0_eval(c, x);
    num += w * f * x * x;
    den += w * f;
  }
  return num / den;    // common h/3 factor cancels
}

}    // namespace

void RbdmkNear::init(const RbdmkKernels& K) {
  half_.clear();
  twist_tables_.clear();
  twist_box_valid_ = false;
  twist_slots_valid_ = false;
  tail_distribution_.valid = false;
  head_plan_.valid = false;
  end_force_invocation();

  const double c = K.c;
  const double h0 = K.h0;
  const double h1 = 0.5 * h0;

  // Design choice (dmk-reference exact; see header): choose the mode count nf
  // for the difference-kernel spectrum, then derive the grid spacing so the
  // Cartesian cube {|m_d| <= radius} just reaches the band edge |kappa|=2c/h0.
  const int nf = (int) std::ceil(3.0 * c / MY_PI);    // dmk n_fourier_diff (pre)
  dkappa0 = 2.0 * c / (nf * h0);                       // dmk hpw_diff / boxsize
  radius = nf - 1;                                     // dmk n_fourier_diff (post)

  const double g0 = MathPSWF::prolate0_eval(c, 0.0);
  const double pref = (dkappa0 * dkappa0 * dkappa0) / (MY_2PI * MY_2PI * MY_2PI);
  const double c2 = moment_c2(c);
  // m=0 continuous limit (removable 0/0): psi~0''(0)/c^2 = -c2.
  const double a0_dc = MY_4PI * pref * 0.5 * (h1 * h1 - h0 * h0) * (-c2);

  auto psit = [&](double s) { return s >= 1.0 ? 0.0 : MathPSWF::prolate0_eval(c, s) / g0; };

  double abs_sum = 0.0;
  for (int mx = -radius; mx <= radius; ++mx) {
    for (int my = -radius; my <= radius; ++my) {
      for (int mz = -radius; mz <= radius; ++mz) {
        // half-space: keep m=0 (once) and, of each {m,-m} pair, the member
        // whose first nonzero component is > 0 (mirror of RbdmkFar).
        if (mx < 0) continue;
        if (mx == 0 && my < 0) continue;
        if (mx == 0 && my == 0 && mz < 0) continue;

        double kappa[3] = {dkappa0 * mx, dkappa0 * my, dkappa0 * mz};
        double km = std::sqrt(kappa[0] * kappa[0] + kappa[1] * kappa[1] + kappa[2] * kappa[2]);

        double a0;
        if (mx == 0 && my == 0 && mz == 0) {
          a0 = a0_dc;
        } else {
          a0 = MY_4PI * pref * (psit(km * h1 / c) - psit(km * h0 / c)) / (km * km);
        }
        // Drop modes outside the difference-kernel spectrum support (corners of
        // the cube past |kappa|=2c/h0 where both PSWF factors vanish -> a0==0):
        // they contribute nothing and only bloat the set / the sampler.
        if (a0 == 0.0) continue;

        NearMode nm;
        nm.m[0] = mx;
        nm.m[1] = my;
        nm.m[2] = mz;
        nm.kappa0[0] = kappa[0];
        nm.kappa0[1] = kappa[1];
        nm.kappa0[2] = kappa[2];
        nm.a0 = a0;
        nm.pi_pair = 0.0;    // filled below once the |a0| normalization is known
        half_.push_back(nm);
        abs_sum += std::fabs(a0);
      }
    }
  }

  if (abs_sum > 0.0)
    for (auto& nm : half_) nm.pi_pair = std::fabs(nm.a0) / abs_sum;
  ref_half_ = half_;
  ref_dkappa0_ = dkappa0;
  cdf_.resize(half_.size());
  double running = 0.0;
  for (size_t j = 0; j < half_.size(); ++j) {
    running += half_[j].pi_pair;
    cdf_[j] = running;
  }
  if (!cdf_.empty()) cdf_.back() = std::max(cdf_.back(), 1.0);
}

void RbdmkNear::rescale(double s) {
  // pi_pair is copied unchanged, so cdf_ remains valid. Actual wavevectors
  // change: discard phase tables even if box*kappa is analytically invariant.
  twist_tables_.clear();
  twist_box_valid_ = false;
  twist_slots_valid_ = false;
  head_plan_.valid = false;
  end_force_invocation();
  half_ = ref_half_;
  const double inv = 1.0 / s;
  dkappa0 = ref_dkappa0_ * inv;
  for (auto& nm : half_) {
    // kappa0 = dkappa0*m EXACTLY, the way init() forms it: the factorized head/tail
    // injectors check that bit-for-bit (rbdmk_mode_index_range) and refuse otherwise.
    for (int d = 0; d < 3; ++d) nm.kappa0[d] = dkappa0 * nm.m[d];
    nm.a0 *= inv;
  }
}

double RbdmkNear::a_level(double a0, int l) {
  return a0 * std::ldexp(1.0, l);    // 3D difference-kernel dyadic scaling: 2^l
}

void RbdmkNear::build_full(std::vector<NearMode>& full) const {
  full.clear();
  full.reserve(2 * half_.size());
  for (const auto& nm : half_) {
    full.push_back(nm);
    bool zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
    if (zero) continue;    // m=0 is its own mirror: add once
    NearMode mir = nm;
    mir.m[0] = -nm.m[0];
    mir.m[1] = -nm.m[1];
    mir.m[2] = -nm.m[2];
    mir.kappa0[0] = -nm.kappa0[0];
    mir.kappa0[1] = -nm.kappa0[1];
    mir.kappa0[2] = -nm.kappa0[2];
    // a0(-m) == a0(m): the weight depends only on |kappa|. pi_pair carried over.
    full.push_back(mir);
  }
}

void RbdmkNear::sample(int p, uint64_t seed, std::vector<NearMode>& batch) const {
  batch.clear();
  if (half_.empty() || p <= 0) return;
  batch.reserve((size_t) p);

#ifdef RBDMK_DISABLE_STEP_CACHES
  // CDF over half_ in its fixed insertion order.
  std::vector<double> cdf(half_.size());
  double running = 0.0;
  for (size_t j = 0; j < half_.size(); ++j) {
    running += half_[j].pi_pair;
    cdf[j] = running;
  }
  // Roundoff guard: fp summation may land a hair below 1.0.
  cdf.back() = std::max(cdf.back(), 1.0);

#else
  const std::vector<double>& cdf = cdf_;
#endif

  for (int i = 0; i < p; ++i) {
    double u = uniform01(splitmix64(seed, (uint64_t) i));
    size_t idx = (size_t) (std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
    if (idx >= half_.size()) idx = half_.size() - 1;
    batch.push_back(half_[idx]);
  }
}

static inline int nm_maxabs(const NearMode& nm) {
  return std::max(std::abs(nm.m[0]), std::max(std::abs(nm.m[1]), std::abs(nm.m[2])));
}

int RbdmkNear::head_size(int n) const {
  if (n < 0) return 0;
  int c = 0;
  for (const auto& nm : half_)
    if (nm_maxabs(nm) <= n) ++c;
  return c;
}

void RbdmkNear::head_batch(int n, std::vector<NearMode>& batch) const {
  batch.clear();
  if (n < 0 || half_.empty()) return;
  for (const auto& nm : half_)
    if (nm_maxabs(nm) <= n) batch.push_back(nm);
  if (batch.empty()) return;
  // pi_pair = 1/|H| so that eval_level_fast's 1/(p*pi_pair) with p = |H| is exactly 1
  // per mode: a deterministic sum, not an estimator. Same convention the offline
  // head-cost channel uses, which is how the two were cross-checked.
  const double inv = 1.0 / (double) batch.size();
  for (auto& nm : batch) nm.pi_pair = inv;
}

void RbdmkNear::sample_tail(int n, int p, uint64_t seed, std::vector<NearMode>& batch) const {
  batch.clear();
  if (half_.empty() || p <= 0) return;

  // Tail index list and its probability mass. Renormalising by mass is what keeps the
  // split unbiased: the estimator divides by pi_pair, so pi must be a distribution
  // over the modes actually drawn from, not over all of M_D+.
  TailDistribution uncached;
  TailDistribution& distribution = rbdmk_cache_reuse() ? tail_distribution_ : uncached;
  if (!distribution.valid || distribution.head != n) {
    distribution.index.clear();
    distribution.cdf.clear();
    distribution.mass = 0.0;
    distribution.head = n;
    for (size_t j = 0; j < half_.size(); ++j) {
      if (n >= 0 && nm_maxabs(half_[j]) <= n) continue;
      distribution.index.push_back(j);
      distribution.mass += half_[j].pi_pair;
    }
    if (!distribution.index.empty() && distribution.mass > 0.0) {
      distribution.cdf.resize(distribution.index.size());
      double running = 0.0;
      for (size_t t = 0; t < distribution.index.size(); ++t) {
        running += half_[distribution.index[t]].pi_pair / distribution.mass;
        distribution.cdf[t] = running;
      }
      distribution.cdf.back() = std::max(distribution.cdf.back(), 1.0);
    }
    distribution.valid = true;
    ++reuse_stats_.tail_distribution_builds;
  }
  const std::vector<size_t>& idx = distribution.index;
  const double mass = distribution.mass;
  if (idx.empty()) return;              // head covers M_D+: nothing left to sample
  if (!(mass > 0.0)) return;            // degenerate pi; caller sees an empty batch

  const std::vector<double>& cdf = distribution.cdf;

  batch.reserve((size_t) p);
  for (int i = 0; i < p; ++i) {
    double u = uniform01(splitmix64(seed, (uint64_t) i));
    size_t t = (size_t) (std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
    if (t >= idx.size()) t = idx.size() - 1;
    batch.push_back(half_[idx[t]]);
    batch.back().pi_pair /= mass;           // the renormalised pi', not the global pi
  }
}

namespace {
// Original arithmetic, shared by cold-cache construction and the uncached
// control. Do not replace it with products of axis phases or phase squaring:
// those change rounding relative to the force-validated implementation.
void rbdmk_twist_uncached(const RbdmkTree& T, int l, const std::vector<NearMode>& batch,
                           std::vector<std::complex<float>>& tw) {
  const int p = (int) batch.size();
  tw.assign(27 * (size_t) p, std::complex<float>(1.0f, 0.0f));
  if (p <= 0) return;
  const double scale = std::ldexp(1.0, l);          // kappa_l = 2^l kappa_0
  const double TWOPI = 6.283185307179586476925287;
  for (int a = -1; a <= 1; ++a)
    for (int b = -1; b <= 1; ++b)
      for (int c = -1; c <= 1; ++c) {
        if (a == 0 && b == 0 && c == 0) continue;   // identity: leave as (1,0), never applied
        const int sh = ((a + 1) * 3 + (b + 1)) * 3 + (c + 1);
        std::complex<float>* w = &tw[(size_t) sh * p];
        for (int s = 0; s < p; ++s) {
          // kappa.Ln is many multiples of 2pi for large |m|, so reduce in DOUBLE before
          // the trig -- narrowing first would throw away the low bits that matter.
          double ph = -scale * (batch[s].kappa0[0] * a * T.box[0] +
                                batch[s].kappa0[1] * b * T.box[1] +
                                batch[s].kappa0[2] * c * T.box[2]);
          ph = std::fmod(ph, TWOPI);
          w[s] = std::complex<float>((float) std::cos(ph), (float) std::sin(ph));
        }
      }
}

}    // namespace

void RbdmkNear::twist_factors(const RbdmkTree& T, int l, const std::vector<NearMode>& batch,
                              std::vector<std::complex<float>>& tw) const {
#ifdef RBDMK_DISABLE_STEP_CACHES
  rbdmk_twist_uncached(T, l, batch, tw);
#else
  // Bound ALL level tables together before allocating any of them. The
  // divisions avoid overflow from multiplying a caller-provided level count.
  const size_t max_bytes = 16u * 1024u * 1024u;
  if (batch.empty() || half_.empty() || l < 0 || l >= T.L ||
      (size_t) T.L > max_bytes / (27 * sizeof(std::complex<float>)) / half_.size()) {
    rbdmk_twist_uncached(T, l, batch, tw);
    return;
  }

  // Public evaluators accept arbitrary batches. Integer indices alone do not
  // identify a phase: compare the actual wavevector bits as well, including
  // signed zero. A modified or mirrored mode takes the original formula.
  // Keep the head's gather separate: tree steps alternate tail then head, so
  // one last-batch slot cache would evict the fixed head on every step.
  const bool head_slots = rbdmk_cache_reuse() && head_plan_.valid &&
                          rbdmk_same_modes(batch, head_plan_.batch);
  std::vector<size_t>& slots = head_slots ? head_plan_.twist_slots : twist_slots_;
  bool& slots_valid = head_slots ? head_plan_.twist_slots_valid : twist_slots_valid_;
  const bool slot_hit = rbdmk_cache_reuse() && slots_valid &&
                        (head_slots || rbdmk_same_modes(batch, twist_slot_batch_));
  auto less_mode = [](const NearMode& a, const NearMode& b) {
    for (int d = 0; d < 3; ++d) {
      if (a.m[d] != b.m[d]) return a.m[d] < b.m[d];
    }
    return false;
  };
  if (!slot_hit) {
    slots_valid = false;
    slots.resize(batch.size());
    for (size_t s = 0; s < batch.size(); ++s) {
      const NearMode& mode = batch[s];
      const auto it = std::lower_bound(half_.begin(), half_.end(), mode, less_mode);
      if (it == half_.end() || less_mode(mode, *it) ||
          std::memcmp(mode.kappa0, it->kappa0, sizeof(mode.kappa0)) != 0) {
        rbdmk_twist_uncached(T, l, batch, tw);
        return;
      }
      slots[s] = (size_t) (it - half_.begin());
    }
    if (rbdmk_cache_reuse()) {
      if (!head_slots) twist_slot_batch_ = batch;
      slots_valid = true;
    }
  }

  if (!twist_box_valid_ || twist_tables_.size() != (size_t) T.L ||
      std::memcmp(twist_box_, T.box, sizeof(twist_box_)) != 0) {
    twist_tables_.clear();
    twist_tables_.resize((size_t) T.L);
    std::memcpy(twist_box_, T.box, sizeof(twist_box_));
    twist_box_valid_ = true;
  }
  std::vector<std::complex<float>>& table = twist_tables_[(size_t) l];
  if (table.empty()) rbdmk_twist_uncached(T, l, half_, table);
  const size_t nm = half_.size(), p = batch.size();
  tw.resize(27 * p);
  for (size_t sh = 0; sh < 27; ++sh)
    for (size_t s = 0; s < p; ++s)
      tw[sh * p + s] = table[sh * nm + slots[s]];
#endif
}

// Dense complex<float> box field: accumulate()'s scratch layout, exposed through the
// storage-agnostic interface the twist fill and the MPI exchange both work through.
namespace {
struct DenseFloatField : RbdmkBoxField {
  std::vector<std::complex<float>>* Phi;
  std::vector<unsigned char>* occ;
  std::vector<long>* touched;
  int p;

  // Explicit: a class with virtual functions is not an aggregate, so no brace init.
  DenseFloatField(std::vector<std::complex<float>>* Phi_, std::vector<unsigned char>* occ_,
                  std::vector<long>* touched_, int p_)
      : Phi(Phi_), occ(occ_), touched(touched_), p(p_) {}

  int nmode() const override { return p; }
  const std::vector<long>& occupied() const override { return *touched; }
  bool has(long b) const override { return (*occ)[(size_t) b] != 0; }
  void read(long b, double* out) const override {
    const std::complex<float>* s = &(*Phi)[(size_t) b * p];
    for (int j = 0; j < p; ++j) {
      out[2 * j] = (double) s[j].real();
      out[2 * j + 1] = (double) s[j].imag();
    }
  }
  void add(long b, const double* in) override {
    std::complex<float>* s = ensure(b);
    for (int j = 0; j < p; ++j)
      s[j] += std::complex<float>((float) in[2 * j], (float) in[2 * j + 1]);
  }
  // Storage is already complex<float>, so with the default float wire these two are exact --
  // the old double wire widened and re-narrowed for nothing.
  void read_wire(long b, RbdmkWire* out) const override {
    const std::complex<float>* s = &(*Phi)[(size_t) b * p];
    for (int j = 0; j < p; ++j) {
      out[2 * j] = (RbdmkWire) s[j].real();
      out[2 * j + 1] = (RbdmkWire) s[j].imag();
    }
  }
  void add_wire(long b, const RbdmkWire* in) override {
    std::complex<float>* s = ensure(b);
    for (int j = 0; j < p; ++j)
      s[j] += std::complex<float>((float) in[2 * j], (float) in[2 * j + 1]);
  }

 private:
  std::complex<float>* ensure(long b) {
    std::complex<float>* s = &(*Phi)[(size_t) b * p];
    if (!(*occ)[(size_t) b]) {
      (*occ)[(size_t) b] = 1;
      touched->push_back(b);    // keeps the caller's clear O(occupied)
      for (int j = 0; j < p; ++j) s[j] = std::complex<float>(0.0f, 0.0f);
    }
    return s;
  }
};

// eval_level_fast()'s layout: split FP64 re/im rows addressed by a COMPACT slot, so memory is
// O(occupied * p) rather than O(grid * p). Rows are in that function's permuted mode order;
// the exchange never interprets a row, and every rank derives the same permutation from the
// same batch (asserted by the batch-identity gate G1), so the permutation crosses the wire
// intact.
struct SlotDoubleField : RbdmkBoxField {
  std::vector<double>* re;
  std::vector<double>* im;
  std::vector<int>* slot;         // box id -> row, -1 if absent
  std::vector<long>* occ_list;    // box ids, in row order
  int p;

  SlotDoubleField(std::vector<double>* re_, std::vector<double>* im_, std::vector<int>* slot_,
                  std::vector<long>* occ_, int p_)
      : re(re_), im(im_), slot(slot_), occ_list(occ_), p(p_) {}

  int nmode() const override { return p; }
  const std::vector<long>& occupied() const override { return *occ_list; }
  bool has(long b) const override { return (*slot)[(size_t) b] >= 0; }
  // Grow ONCE for the boxes about to arrive. add() extends the rows one box at a time, and
  // vector growth reallocates and re-zeroes the whole array on the way up -- measured at 4.6%
  // of total runtime at 64 ranks, where the head's 365 modes make each row 2.9 kB.
  void reserve_extra(long n) override {
    const size_t want = re->size() + (size_t) n * (size_t) p;
    if (want > re->capacity()) {
      re->reserve(want);
      im->reserve(want);
      occ_list->reserve(occ_list->size() + (size_t) n);
    }
  }
  void read(long b, double* out) const override {
    const int s = (*slot)[(size_t) b];
    const double* r = &(*re)[(size_t) s * p];
    const double* i = &(*im)[(size_t) s * p];
    for (int j = 0; j < p; ++j) {
      out[2 * j] = r[j];
      out[2 * j + 1] = i[j];
    }
  }
  void add(long b, const double* in) override {
    const int s = ensure(b);
    double* r = &(*re)[(size_t) s * p];
    double* i = &(*im)[(size_t) s * p];
    for (int j = 0; j < p; ++j) {
      r[j] += in[2 * j];
      i[j] += in[2 * j + 1];
    }
  }
  void read_wire(long b, RbdmkWire* out) const override {
    const int s = (*slot)[(size_t) b];
    const double* r = &(*re)[(size_t) s * p];
    const double* i = &(*im)[(size_t) s * p];
    for (int j = 0; j < p; ++j) {
      out[2 * j] = (RbdmkWire) r[j];
      out[2 * j + 1] = (RbdmkWire) i[j];
    }
  }
  void add_wire(long b, const RbdmkWire* in) override {
    const int s = ensure(b);
    double* r = &(*re)[(size_t) s * p];
    double* i = &(*im)[(size_t) s * p];
    for (int j = 0; j < p; ++j) {
      r[j] += (double) in[2 * j];
      i[j] += (double) in[2 * j + 1];
    }
  }

 private:
  int ensure(long b) {
    int s = (*slot)[(size_t) b];
    if (s < 0) {
      s = (int) occ_list->size();
      (*slot)[(size_t) b] = s;
      occ_list->push_back(b);
      re->insert(re->end(), (size_t) p, 0.0);    // grow both rows together; may reallocate,
      im->insert(im->end(), (size_t) p, 0.0);    // so take the row pointers AFTER this
    }
    return s;
  }
};
}    // namespace

namespace {
// Bounding E-grid box block of a set of targets, grown by one colleague step and clamped to
// the grid: exactly the boxes colleague aggregation will read for these targets, and nothing
// else. Cheap (one box_index per target per level) and, unlike a range derived from subdomain
// bounds, it follows a target that has wrapped to the far side of the grid.
void target_box_bounds(const RbdmkTree& T, int l, const double* x_trg, int ntrg, int rlo[3],
                       int rhi[3]) {
  const int dim[3] = {T.level_dims(l, 0), T.level_dims(l, 1), T.level_dims(l, 2)};
  for (int d = 0; d < 3; ++d) { rlo[d] = dim[d]; rhi[d] = -1; }
  for (int i = 0; i < ntrg; ++i) {
    const long b = T.box_index(l, &x_trg[3 * i]);
    int ic[3];
    ic[2] = (int) (b % dim[2]);
    ic[1] = (int) ((b / dim[2]) % dim[1]);
    ic[0] = (int) (b / dim[2] / dim[1]);
    for (int d = 0; d < 3; ++d) {
      if (ic[d] < rlo[d]) rlo[d] = ic[d];
      if (ic[d] > rhi[d]) rhi[d] = ic[d];
    }
  }
  for (int d = 0; d < 3; ++d) {
    if (rhi[d] < rlo[d]) { rlo[d] = 0; rhi[d] = -1; continue; }    // no targets: empty block
    rlo[d] = std::max(0, rlo[d] - 1);
    rhi[d] = std::min(dim[d] - 1, rhi[d] + 1);
  }
}
}    // namespace

void RbdmkNear::pad_by_twist_field(const RbdmkTree& T, int l, int p,
                                   const std::vector<std::complex<float>>& tw, RbdmkBoxField& f,
                                   const int rlo[3], const int rhi[3]) const {
  if (p <= 0) return;
  const int npad = 1 << l;                          // pad width in boxes = rc / h_l = 2^l
  int dim[3], ninner[3];
  for (int d = 0; d < 3; ++d) {
    dim[d] = T.level_dims(l, d);
    ninner[d] = T.nroot[d] * npad;                  // interior boxes per axis
  }
  std::vector<double> src_v((size_t) 2 * p), dst_v((size_t) 2 * p);
  // Per axis: index < npad is the low pad (translate +ninner, shift -1); index
  // >= npad+ninner is the high pad (translate -ninner, shift +1). Derived from
  // box_index's floor((y+rc)/h_l): an image at y = x - box[d] lands ninner boxes below x.
  const int b0 = std::max(0, rlo[0]), e0 = std::min(dim[0] - 1, rhi[0]);
  const int b1 = std::max(0, rlo[1]), e1 = std::min(dim[1] - 1, rhi[1]);
  const int b2 = std::max(0, rlo[2]), e2 = std::min(dim[2] - 1, rhi[2]);
  for (int i0 = b0; i0 <= e0; ++i0) {
    int j0 = i0, n0 = 0;
    if (i0 < npad) { j0 = i0 + ninner[0]; n0 = -1; }
    else if (i0 >= npad + ninner[0]) { j0 = i0 - ninner[0]; n0 = 1; }
    for (int i1 = b1; i1 <= e1; ++i1) {
      int j1 = i1, n1 = 0;
      if (i1 < npad) { j1 = i1 + ninner[1]; n1 = -1; }
      else if (i1 >= npad + ninner[1]) { j1 = i1 - ninner[1]; n1 = 1; }
      for (int i2 = b2; i2 <= e2; ++i2) {
        int j2 = i2, n2 = 0;
        if (i2 < npad) { j2 = i2 + ninner[2]; n2 = -1; }
        else if (i2 >= npad + ninner[2]) { j2 = i2 - ninner[2]; n2 = 1; }
        if (n0 == 0 && n1 == 0 && n2 == 0) continue;          // interior: already built
        const long src = ((long) j0 * dim[1] + j1) * dim[2] + j2;
        if (!f.has(src)) continue;                            // empty source -> empty pad
        const long dst = ((long) i0 * dim[1] + i1) * dim[2] + i2;
        const int sh = ((n0 + 1) * 3 + (n1 + 1)) * 3 + (n2 + 1);
        const std::complex<float>* w = &tw[(size_t) sh * p];
        f.read(src, src_v.data());
        for (int s = 0; s < p; ++s) {
          const double wr = (double) w[s].real(), wi = (double) w[s].imag();
          const double sr = src_v[2 * s], si = src_v[2 * s + 1];
          dst_v[2 * s] = wr * sr - wi * si;
          dst_v[2 * s + 1] = wr * si + wi * sr;
        }
        f.add(dst, dst_v.data());    // pad boxes start empty, so add == set
      }
    }
  }
}

void RbdmkNear::pad_by_twist(const RbdmkTree& T, int l, int p,
                             const std::vector<std::complex<float>>& tw,
                             std::vector<std::complex<float>>& Phi,
                             std::vector<unsigned char>& occ,
                             std::vector<long>& touched) const {
  DenseFloatField f(&Phi, &occ, &touched, p);
  const int rlo[3] = {0, 0, 0};
  const int rhi[3] = {T.level_dims(l, 0) - 1, T.level_dims(l, 1) - 1, T.level_dims(l, 2) - 1};
  pad_by_twist_field(T, l, p, tw, f, rlo, rhi);
}

void RbdmkNear::eval_level(int l, const RbdmkTree& T, const std::vector<Image>& I_E,
                            const double* x_trg, const double* q, int ntrg,
                            const std::vector<NearMode>& batch, double* pot, double* force) const {
  const int p = (int) batch.size();
  if (p <= 0 || ntrg <= 0) return;
  const double invp = 1.0 / (double) p;
  const double scale = std::ldexp(1.0, l);    // 2^l

  // Level-l scaled reciprocal vectors, once per mode.
  std::vector<double> kx(p), ky(p), kz(p);
  for (int s = 0; s < p; ++s) {
    kx[s] = scale * batch[s].kappa0[0];
    ky[s] = scale * batch[s].kappa0[1];
    kz[s] = scale * batch[s].kappa0[2];
  }

  // Step 2: bin I_E into occupied level-l source boxes and accumulate the
  // per-mode source-box coefficient Phi_{l,s}(S) = sum_{a in S} q_a *
  // exp(-i kappa_{l,s}.y_a). Only occupied boxes get an entry; colleague
  // boxes with no images contribute 0 implicitly (map lookup miss below).
  std::unordered_map<long, std::vector<std::complex<double>>> Phi;
  for (const auto& im : I_E) {
    long Sb = T.box_index(l, im.y);
    auto it = Phi.find(Sb);
    if (it == Phi.end())
      it = Phi.emplace(Sb, std::vector<std::complex<double>>(p, std::complex<double>(0.0, 0.0)))
               .first;
    const double qa = q[im.atom];
    std::vector<std::complex<double>>& phi_s = it->second;
    for (int s = 0; s < p; ++s) {
      double ph = -(kx[s] * im.y[0] + ky[s] * im.y[1] + kz[s] * im.y[2]);
      phi_s[s] += qa * std::complex<double>(std::cos(ph), std::sin(ph));
    }
  }

  // Step 3/4: per target, aggregate colleagues into A_{l,s}(B) (cached per
  // distinct box B) and accumulate the target's potential/force.
  std::unordered_map<long, std::vector<std::complex<double>>> Acache;
  long coll[27];
  for (int i = 0; i < ntrg; ++i) {
    const double xi[3] = {x_trg[3 * i], x_trg[3 * i + 1], x_trg[3 * i + 2]};
    long B = T.box_index(l, xi);

    auto ait = Acache.find(B);
    if (ait == Acache.end()) {
      int cnt = 0;
      T.colleagues(l, B, coll, cnt);
      std::vector<std::complex<double>> Avec(p, std::complex<double>(0.0, 0.0));
      for (int c = 0; c < cnt; ++c) {
        auto pit = Phi.find(coll[c]);
        if (pit == Phi.end()) continue;    // empty colleague box: contributes 0
        const std::vector<std::complex<double>>& phi_s = pit->second;
        for (int s = 0; s < p; ++s) Avec[s] += phi_s[s];
      }
      ait = Acache.emplace(B, std::move(Avec)).first;
    }
    const std::vector<std::complex<double>>& A = ait->second;

    for (int s = 0; s < p; ++s) {
      const NearMode& nm = batch[s];
      if (nm.pi_pair <= 0.0) continue;    // guard: undefined weight, skip degenerate draw
      const double al = a_level(nm.a0, l);
      const double ph = kx[s] * xi[0] + ky[s] * xi[1] + kz[s] * xi[2];
      const std::complex<double> t(std::cos(ph), std::sin(ph));
      const std::complex<double> Z = al * t * A[s];

      // Self-pair rule (Task 11): m==0 is its own mirror (factor 1, do NOT
      // double); m!=0 reconstructs the {+m,-m} pair from the single stored
      // half-space mode (factor 2).
      const bool is_zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
      const double pairFactor = is_zero ? 1.0 : 2.0;
      const double factor = invp * pairFactor / nm.pi_pair;

      pot[i] += factor * Z.real();

      // force[3i+a] += -q_i*factor*Re[i*kappa_a*Z], and Re[i*Z] = -Im(Z), so
      // Re[i*kappa_a*Z] = -kappa_a*Im(Z) => force += +q_i*factor*kappa_a*Im(Z)
      // (same algebraic pattern as RbdmkFar::accumulate).
      const double coeff = q[i] * factor * Z.imag();
      force[3 * i + 0] += coeff * kx[s];
      force[3 * i + 1] += coeff * ky[s];
      force[3 * i + 2] += coeff * kz[s];
    }
  }
}

namespace {

// Power table of a unit complex base e^{i th}: on return, for every integer
// n in [alo, ahi] (alo <= 0 <= ahi required), re[n-alo] + i*im[n-alo] ==
// (e^{i th})^n. Built from ONE sincos by repeated multiplication upward from
// n=0 and by the conjugate downward (e^{-i th} = conj(e^{i th})); the
// accumulated rotation error is ~|n|*eps, negligible for the small integer
// radii used here (|n| <= RbdmkNear::radius).
inline void rbdmk_pow_table(double th, int alo, int ahi, double* re, double* im) {
  const double br = std::cos(th), bi = std::sin(th);
  const int z = -alo;    // index of n == 0
  re[z] = 1.0;
  im[z] = 0.0;
  for (int n = 1; n <= ahi; ++n) {
    const double ar = re[z + n - 1], ai = im[z + n - 1];
    re[z + n] = ar * br - ai * bi;
    im[z + n] = ar * bi + ai * br;
  }
  for (int n = -1; n >= alo; --n) {
    const double ar = re[z + n + 1], ai = im[z + n + 1];
    re[z + n] = ar * br + ai * bi;    // multiply by conj(base)
    im[z + n] = ai * br - ar * bi;
  }
}

}    // namespace

void RbdmkNear::eval_level_fast(int l, const RbdmkTree& T, const std::vector<Image>& I_E,
                                 const double* x_trg, const double* q, int ntrg,
                                 const std::vector<NearMode>& batch, double* pot,
                                 double* force, double* msq, bool use_twist,
                                 RbdmkBoxExchange* xchg) const {
  const int p = (int) batch.size();
  if (xchg && !use_twist) {
    std::fprintf(stderr, "RbdmkNear::eval_level_fast: an exchange requires use_twist\n");
    std::abort();
  }
  if (p <= 0) return;
  // A rank with no owned atoms still has to reach the collective inside the exchange.
  if (ntrg <= 0 && !xchg) return;

  // Tiny batches: the reference path needs p sincos per image/target; the
  // factorized path needs 3 (plus table setup). Below the crossover just
  // delegate, so this entry point is never slower than eval_level. eval_level
  // has no msq output, so only delegate when msq is not requested.
  // Never delegate under the twist: eval_level has no twist path, and the factorized path is
  // correct at any p -- only its advantage over eval_level shrinks.
  if (p < 4 && !msq && !use_twist) {
    eval_level(l, T, I_E, x_trg, q, ntrg, batch, pot, force);
    return;
  }

  // Factorization precondition: kappa0 == dkappa0 * m componentwise, EXACTLY
  // (bit-for-bit). init() computes kappa0[d] = dkappa0 * m[d] and sample()/
  // build_full() only copy/negate (negation is exact), so this always holds
  // for batches produced by this class. A hand-built batch that breaks it
  // gets the reference path instead of a silently wrong factorized answer.
  bool factorizable = (dkappa0 > 0.0);
  for (int s = 0; factorizable && s < p; ++s)
    for (int d = 0; d < 3; ++d)
      if (batch[s].kappa0[d] != dkappa0 * (double) batch[s].m[d]) {
        factorizable = false;
        break;
      }
  if (!factorizable) {
    // msq has no reference-path implementation: fail loudly rather than hand
    // the caller a silently-zero diagnostic array. Same for the twist, which eval_level does
    // not implement -- delegating there would silently take the image path.
    if (msq || use_twist) {
      std::fprintf(stderr,
                   "RbdmkNear::eval_level_fast: %s requested for a non-factorizable batch\n",
                   msq ? "msq" : "use_twist");
      std::abort();
    }
    eval_level(l, T, I_E, x_trg, q, ntrg, batch, pot, force);
    return;
  }

  const double invp = 1.0 / (double) p;
  const double scale = std::ldexp(1.0, l);    // 2^l
  const double kb = scale * dkappa0;          // level-l base spacing

  // Integer index range actually present in the batch, per axis, extended to
  // include 0 so the power tables always contain the n=0 anchor.
  int alo[3], ahi[3];
  for (int d = 0; d < 3; ++d) { alo[d] = 0; ahi[d] = 0; }
  for (int s = 0; s < p; ++s)
    for (int d = 0; d < 3; ++d) {
      alo[d] = std::min(alo[d], batch[s].m[d]);
      ahi[d] = std::max(ahi[d], batch[s].m[d]);
    }
  const int ntx = ahi[0] - alo[0] + 1;
  const int nty = ahi[1] - alo[1] + 1;
  const int ntz = ahi[2] - alo[2] + 1;

  // Process modes in an order grouped by (m_x, m_y) so the Wx*Wy product is
  // computed once per group; Phi/A rows are kept in this permuted order
  // throughout (no scatter). Sums are reassociated relative to eval_level --
  // fine, the contract is agreement to fp roundoff, not bitwise identity.
  std::vector<int> order(p);
  for (int s = 0; s < p; ++s) order[s] = s;
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    if (batch[a].m[0] != batch[b].m[0]) return batch[a].m[0] < batch[b].m[0];
    if (batch[a].m[1] != batch[b].m[1]) return batch[a].m[1] < batch[b].m[1];
    return batch[a].m[2] < batch[b].m[2];
  });

  // Permuted per-mode data: z-table offset, level-l reciprocal vector (same
  // fp values eval_level uses for the force), and the fully folded weight
  // w0 = a_level * (1/p) * pairFactor / pi_pair. pi_pair<=0 (eval_level's
  // degenerate-draw guard, a `continue` there) is folded as w0 = 0: every
  // contribution of that mode below is a plain multiple of w0, so 0 skips it.
  std::vector<int> izo(p);
  std::vector<double> w0(p), klx(p), kly(p), klz(p);
  std::vector<int> gbeg, gxo, gyo;    // group starts (+ sentinel) and x/y offsets
  for (int j = 0; j < p; ++j) {
    const NearMode& nm = batch[order[j]];
    izo[j] = nm.m[2] - alo[2];
    klx[j] = scale * nm.kappa0[0];
    kly[j] = scale * nm.kappa0[1];
    klz[j] = scale * nm.kappa0[2];
    if (nm.pi_pair <= 0.0) {
      w0[j] = 0.0;
    } else {
      const bool is_zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
      w0[j] = a_level(nm.a0, l) * invp * (is_zero ? 1.0 : 2.0) / nm.pi_pair;
    }
    if (j == 0 || nm.m[0] != batch[order[j - 1]].m[0] || nm.m[1] != batch[order[j - 1]].m[1]) {
      gbeg.push_back(j);
      gxo.push_back(nm.m[0] - alo[0]);
      gyo.push_back(nm.m[1] - alo[1]);
    }
  }
  gbeg.push_back(p);
  const int ng = (int) gxo.size();

  // Step 2 (as eval_level, dense storage): bin I_E into occupied level-l
  // source boxes. Pass 1 assigns a compact slot per occupied box (so memory
  // is O(occupied * p), like the map, not O(grid * p)); pass 2 accumulates
  // Phi_{l,s}(S) = sum_{a in S} q_a * exp(-i kappa_{l,s}.y_a) via the
  // factorized phase: 3 sincos + 3 power tables per image, then 2 complex
  // multiplies per mode (with q_a folded into the shared Wx*Wy factor).
  //
  // SOURCES: the image halo, or -- under the twist -- this rank's own atoms, whose source
  // phase exp(-i kappa.x_i) is the same factorized table with the sign the image path already
  // uses. One source loop for both, so the twist cannot drift from the path it is gated
  // against.
  const long nbox =
      (long) T.level_dims(l, 0) * (long) T.level_dims(l, 1) * (long) T.level_dims(l, 2);
  const int nimg = use_twist ? ntrg : (int) I_E.size();
  auto src_pos = [&](int a) -> const double* { return use_twist ? &x_trg[3 * a] : I_E[a].y; };
  auto src_chg = [&](int a) -> double { return use_twist ? q[a] : q[I_E[a].atom]; };

  // Persistent scratch (see FastScratch in the header): grow-only, and cleared by walking the
  // boxes actually touched rather than the whole grid.
  std::vector<int>& slot = fs_.slot;
  if ((long) slot.size() < nbox) slot.assign((size_t) nbox, -1);

  std::vector<long> img_box((size_t) nimg);
  std::vector<long>& occ_list = fs_.occ_list;    // box ids in slot order; the exchange walks it
  occ_list.clear();
  int nslot = 0;
  for (int a = 0; a < nimg; ++a) {
    const long Sb = T.box_index(l, src_pos(a));
    img_box[a] = Sb;
    if (slot[(size_t) Sb] < 0) {
      slot[(size_t) Sb] = nslot++;
      occ_list.push_back(Sb);
    }
  }
  std::vector<double>& phi_re = fs_.phi_re;
  std::vector<double>& phi_im = fs_.phi_im;
  phi_re.assign((size_t) nslot * p, 0.0);
  phi_im.assign((size_t) nslot * p, 0.0);

  // Process images grouped by box slot (counting sort): consecutive images
  // then accumulate into the SAME Phi row, which stays cache-hot instead of
  // hopping across the nslot*p array in atom order. Pure reordering of the
  // per-box sums (each box's Phi is a sum over its own images regardless of
  // global order), so only fp association changes.
  std::vector<int> img_order((size_t) nimg);
  {
    std::vector<int> cnt((size_t) nslot + 1, 0);
    for (int a = 0; a < nimg; ++a) ++cnt[(size_t) slot[(size_t) img_box[a]] + 1];
    for (int k = 0; k < nslot; ++k) cnt[(size_t) k + 1] += cnt[(size_t) k];
    for (int a = 0; a < nimg; ++a) img_order[(size_t) cnt[(size_t) slot[(size_t) img_box[a]]]++] = a;
  }

  std::vector<double> txr(ntx), txi(ntx), tyr(nty), tyi(nty), tzr(ntz), tzi(ntz);
  for (int ai = 0; ai < nimg; ++ai) {
    const int a = img_order[ai];
    const double* ya = src_pos(a);
    rbdmk_pow_table(-kb * ya[0], alo[0], ahi[0], txr.data(), txi.data());
    rbdmk_pow_table(-kb * ya[1], alo[1], ahi[1], tyr.data(), tyi.data());
    rbdmk_pow_table(-kb * ya[2], alo[2], ahi[2], tzr.data(), tzi.data());
    const double qa = src_chg(a);
    double* pr = &phi_re[(size_t) slot[(size_t) img_box[a]] * p];
    double* pi = &phi_im[(size_t) slot[(size_t) img_box[a]] * p];
    for (int g = 0; g < ng; ++g) {
      const double xr = txr[gxo[g]], xi = txi[gxo[g]];
      const double yr = tyr[gyo[g]], yi = tyi[gyo[g]];
      const double qwr = qa * (xr * yr - xi * yi);
      const double qwi = qa * (xr * yi + xi * yr);
      const int je = gbeg[g + 1];
      for (int j = gbeg[g]; j < je; ++j) {
        const double zr = tzr[izo[j]], zi = tzi[izo[j]];
        pr[j] += qwr * zr - qwi * zi;
        pi[j] += qwr * zi + qwi * zr;
      }
    }
  }

  // DISTRIBUTED (S3b), and the periodic halo. Under the twist the loop above built only this
  // rank's PARTIAL coefficients from its OWNED atoms, with no halo at all: sum the partials
  // across ranks, then fill the halo from the (now complete) interior translates.
  if (use_twist) {
    SlotDoubleField field(&phi_re, &phi_im, &slot, &occ_list, p);
    int rlo[3] = {0, 0, 0};
    int rhi[3] = {T.level_dims(l, 0) - 1, T.level_dims(l, 1) - 1, T.level_dims(l, 2) - 1};
    if (xchg) {
      xchg->sum_partials(l, field);
      target_box_bounds(T, l, x_trg, ntrg, rlo, rhi);    // see accumulate()
    }
    // The twist creates a halo box per occupied interior box it can source, and each one grows
    // the compact-slot rows. Reserve for them in one go: the profile put 4.4% of total runtime
    // in the kernel underneath this fill, page-faulting its way through the reallocations.
    field.reserve_extra((long) occ_list.size());
    // twist_factors indexes by BATCH order; the rows here are in the permuted order the
    // grouped-by-(m_x,m_y) loops use. Permute the factors once to match, rather than
    // un-permuting every row.
    std::vector<std::complex<float>> tw, twp;
    twist_factors(T, l, batch, tw);
    twp.resize(tw.size());
    for (int sh = 0; sh < 27; ++sh)
      for (int j = 0; j < p; ++j) twp[(size_t) sh * p + j] = tw[(size_t) sh * p + order[j]];
    pad_by_twist_field(T, l, p, twp, field, rlo, rhi);
    nslot = (int) occ_list.size();
  }

  // Step 3/4 (as eval_level): per distinct target box, aggregate colleagues
  // into A_{l,s}(B) (compact slots again); per target, the phase
  // t_{i,s} = exp(+i kappa_{l,s}.x_i) comes from the same factorization with
  // the opposite sign, and pot/force accumulate exactly eval_level's
  // Z = a_level * t * A algebra through the folded weight w0.
  std::vector<int>& aslot = fs_.aslot;
  if ((long) aslot.size() < nbox) aslot.assign((size_t) nbox, -1);
  std::vector<long>& aslot_touched = fs_.aslot_touched;
  aslot_touched.clear();
  std::vector<long> trg_box((size_t) ntrg);
  int nasl = 0;
  for (int i = 0; i < ntrg; ++i) {
    const long B = T.box_index(l, &x_trg[3 * i]);
    trg_box[i] = B;
    if (aslot[(size_t) B] < 0) {
      aslot[(size_t) B] = nasl++;
      aslot_touched.push_back(B);
    }
  }
  std::vector<double>& A_re = fs_.A_re;
  std::vector<double>& A_im = fs_.A_im;
  std::vector<unsigned char>& abuilt = fs_.abuilt;
  A_re.assign((size_t) nasl * p, 0.0);
  A_im.assign((size_t) nasl * p, 0.0);
  abuilt.assign((size_t) nasl, 0);

  // Same locality treatment for targets: visit them grouped by target box so
  // each A row is built once and consumed while cache-hot. Each target's
  // pot/force contribution is computed independently and written to its own
  // slots, so visiting order does not change any output value.
  std::vector<int> trg_order((size_t) ntrg);
  {
    std::vector<int> cnt((size_t) nasl + 1, 0);
    for (int i = 0; i < ntrg; ++i) ++cnt[(size_t) aslot[(size_t) trg_box[i]] + 1];
    for (int k = 0; k < nasl; ++k) cnt[(size_t) k + 1] += cnt[(size_t) k];
    for (int i = 0; i < ntrg; ++i) trg_order[(size_t) cnt[(size_t) aslot[(size_t) trg_box[i]]]++] = i;
  }

  // Diagnostic accumulator, kept in the permuted mode order the loops use and
  // scattered back to batch order once at the end (no indirect store in the
  // hot loop).
  std::vector<double> msq_perm;
  if (msq) msq_perm.assign((size_t) p, 0.0);

  long coll[27];
  for (int ii = 0; ii < ntrg; ++ii) {
    const int i = trg_order[ii];
    const int as = aslot[(size_t) trg_box[i]];
    double* Ar = &A_re[(size_t) as * p];
    double* Ai = &A_im[(size_t) as * p];
    if (!abuilt[(size_t) as]) {
      abuilt[(size_t) as] = 1;
      int cnt = 0;
      T.colleagues(l, trg_box[i], coll, cnt);
      for (int c = 0; c < cnt; ++c) {
        const int cs = slot[(size_t) coll[c]];
        if (cs < 0) continue;    // empty colleague box: contributes 0
        const double* fr = &phi_re[(size_t) cs * p];
        const double* fi = &phi_im[(size_t) cs * p];
        for (int j = 0; j < p; ++j) {
          Ar[j] += fr[j];
          Ai[j] += fi[j];
        }
      }
    }

    const double* xi3 = &x_trg[3 * i];
    rbdmk_pow_table(kb * xi3[0], alo[0], ahi[0], txr.data(), txi.data());
    rbdmk_pow_table(kb * xi3[1], alo[1], ahi[1], tyr.data(), tyi.data());
    rbdmk_pow_table(kb * xi3[2], alo[2], ahi[2], tzr.data(), tzi.data());

    const double qi = q[i];
    const double qi2 = qi * qi;
    double pacc = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;
    for (int g = 0; g < ng; ++g) {
      const double xr = txr[gxo[g]], xi = txi[gxo[g]];
      const double yr = tyr[gyo[g]], yi = tyi[gyo[g]];
      const double wr = xr * yr - xi * yi;
      const double wi = xr * yi + xi * yr;
      const int je = gbeg[g + 1];
      if (msq) {
        // Same arithmetic as the plain loop below, plus the per-mode second
        // moment. Duplicated rather than branched inside so the default path
        // keeps its innermost loop untouched.
        for (int j = gbeg[g]; j < je; ++j) {
          const double zr = tzr[izo[j]], zi = tzi[izo[j]];
          const double tr = wr * zr - wi * zi;    // t_{i,s}
          const double ti = wr * zi + wi * zr;
          const double Zr = tr * Ar[j] - ti * Ai[j];    // t * A (a_level folded in w0)
          const double Zi = tr * Ai[j] + ti * Ar[j];
          pacc += w0[j] * Zr;
          const double cf = w0[j] * Zi;
          fx += cf * klx[j];
          fy += cf * kly[j];
          fz += cf * klz[j];
          msq_perm[(size_t) j] += qi2 * Zi * Zi;
        }
      } else {
        for (int j = gbeg[g]; j < je; ++j) {
          const double zr = tzr[izo[j]], zi = tzi[izo[j]];
          const double tr = wr * zr - wi * zi;    // t_{i,s}
          const double ti = wr * zi + wi * zr;
          const double Zr = tr * Ar[j] - ti * Ai[j];    // t * A (a_level folded in w0)
          const double Zi = tr * Ai[j] + ti * Ar[j];
          pacc += w0[j] * Zr;
          const double cf = w0[j] * Zi;
          fx += cf * klx[j];
          fy += cf * kly[j];
          fz += cf * klz[j];
        }
      }
    }
    pot[i] += pacc;
    force[3 * i + 0] += qi * fx;
    force[3 * i + 1] += qi * fy;
    force[3 * i + 2] += qi * fz;
  }

  if (msq)
    for (int j = 0; j < p; ++j) msq[order[j]] += msq_perm[(size_t) j];

  // Release the box->slot maps for the next call: O(occupied), not O(grid).
  // `occ_list`, NOT a separate touched list: the exchange and the phase twist create boxes
  // through SlotDoubleField::add_wire, which appends to occ_list. A list maintained only by
  // the binning loop above would miss those and leave stale slots for the next call.
  for (long b : occ_list) slot[(size_t) b] = -1;
  for (long b : aslot_touched) aslot[(size_t) b] = -1;
}

void RbdmkNear::accumulate(const RbdmkTree& T, const std::vector<Image>& I_E, const double* x_trg,
                            int ntrg, const double* q_src, const std::vector<NearMode>& batch,
                            double* pot, double* force, bool use_twist,
                            RbdmkBoxExchange* xchg) const {
  const int p = (int) batch.size();
  const int L = T.L;
  if (xchg && !use_twist) {
    // The image path bins periodic images of THIS rank's atoms; summing those partials across
    // ranks would double count every image. Fail here rather than return a plausible number.
    std::fprintf(stderr, "RbdmkNear::accumulate: an exchange requires use_twist\n");
    std::abort();
  }
  if (p <= 0 || L <= 0) return;
  // A rank with no owned atoms still has to reach every collective below, so it may not take
  // the ntrg == 0 shortcut when an exchange is attached. p and L are global (same batch, same
  // tree on every rank), so returning on those is collectively consistent.
  if (ntrg <= 0 && !xchg) return;
  const double invp = 1.0 / (double) p;
  // use_twist: sources are the OWNED atoms and the periodic halo is filled by the phase
  // twist, so I_E is ignored and may be empty. Everything downstream of the Phi build --
  // colleague aggregation, target evaluation, the squaring recurrence -- is the SAME code in
  // both modes deliberately: a duplicated evaluator would be free to drift from the
  // reference it is gated against.
  const int nimg = use_twist ? 0 : (int) I_E.size();

  // Level-0 reciprocal vectors, once per mode.
  std::vector<double> kx0(p), ky0(p), kz0(p);
  for (int s = 0; s < p; ++s) {
    kx0[s] = batch[s].kappa0[0];
    ky0[s] = batch[s].kappa0[1];
    kz0[s] = batch[s].kappa0[2];
  }

  // Init per-image source phase z[a*p+s] = exp(-i kappa0_s . y_a). Computed
  // directly from y_a here; algebraically identical to the paper's
  // factorized form exp(-i kappa0.x_j) * exp(-i kappa0.(shift.box)) since
  // y_a = x_j + shift*box exactly (both that product and this direct
  // evaluation square correctly under z <- z^2 because (u*v)^2 = u^2*v^2).
  // PERF: sincos through rbdmk_sincos (vectorized 8-wide under Intel+AVX-512,
  // scalar fallback elsewhere). The mode axis is the contiguous one here, so it
  // is the vectorized axis; p is the batch size.
  // Under the twist the source phase of atom i is exp(-i kappa.x_i) = conj(t[i*p+s]), and
  // conjugation commutes with the squaring recurrence (conj(u)^2 = conj(u^2)), so z is not
  // needed at all -- saving 3.375x N x p complex floats at nz=4 plus their sincos pass.
  std::vector<std::complex<float>> z((size_t) nimg * (size_t) p);
  std::vector<float> phb((size_t) p), csb((size_t) p), snb((size_t) p);
  for (int a = 0; a < nimg; ++a) {
    const Image& im = I_E[a];
    std::complex<float>* za = &z[(size_t) a * p];
    // dot product and 2pi reduction in DOUBLE, then narrow: see rbdmk_simd.h.
    for (int s = 0; s < p; ++s)
      phb[s] = rbdmk_wrap_to_f(-(kx0[s] * im.y[0] + ky0[s] * im.y[1] + kz0[s] * im.y[2]));
    rbdmk_sincos_f(phb.data(), csb.data(), snb.data(), p);
    for (int s = 0; s < p; ++s) za[s] = std::complex<float>(csb[s], snb[s]);
  }

  // Init per-target phase t[i*p+s] = exp(+i kappa0_s . x_i).
  std::vector<std::complex<float>> t((size_t) ntrg * (size_t) p);
  for (int i = 0; i < ntrg; ++i) {
    const double* xi = &x_trg[3 * i];
    std::complex<float>* ti = &t[(size_t) i * p];
    for (int s = 0; s < p; ++s)
      phb[s] = rbdmk_wrap_to_f(kx0[s] * xi[0] + ky0[s] * xi[1] + kz0[s] * xi[2]);
    rbdmk_sincos_f(phb.data(), csb.data(), snb.data(), p);
    for (int s = 0; s < p; ++s) ti[s] = std::complex<float>(csb[s], snb[s]);
  }

  long coll[27];
  // Dense per-level scratch (see PERF notes below). Sized to the largest
  // level on first use and reused across levels; `touched`/`atouched` keep
  // the clear cost proportional to occupied boxes.
  std::vector<std::complex<float>> Phi, Acache;
  std::vector<unsigned char> occ, acached;
  std::vector<long> touched, atouched;
  for (int l = 0; l < L; ++l) {
    const double scale = std::ldexp(1.0, l);    // 2^l, for the force's kappa_{l,s}

    // Step: bin I_E into occupied level-l source boxes, accumulating the
    // per-mode source-box coefficient Phi_{l,s}(S) = sum_{a in S} q_a * z_a,s
    // using the CURRENT z (== exp(-i kappa_{l,s}.y_a) by the squaring
    // recurrence, NOT recomputed from scratch -- this is the whole point).
    // PERF: dense box-indexed storage instead of unordered_map. The hash
    // lookups plus their per-box vector allocations cost ~8% of runtime in a
    // perf profile (unordered_map::find + _int_malloc). The level-l E-grid is
    // small and its extent is known, so a flat array indexed by box id is both
    // simpler and allocation-free. `touched` keeps the per-level clear
    // proportional to the number of OCCUPIED boxes rather than to the grid.
    const long nbox_l = (long) T.level_dims(l, 0) * T.level_dims(l, 1) * T.level_dims(l, 2);
    if ((long) occ.size() < nbox_l) {
      occ.assign((size_t) nbox_l, 0);
      Phi.assign((size_t) nbox_l * p, std::complex<float>(0.0f, 0.0f));
    }
    touched.clear();
    if (use_twist) {
      // Interior boxes from owned atoms, using conj(t) as the source phase, then the
      // periodic halo by lattice translate. Equivalent to binning the image set: see
      // test_twist.cpp (gate G2), which checks the resulting Phi against build_images.
      std::vector<std::complex<float>> tw;
      twist_factors(T, l, batch, tw);
      for (int i = 0; i < ntrg; ++i) {
        const double xi[3] = {x_trg[3 * i], x_trg[3 * i + 1], x_trg[3 * i + 2]};
        const long Sb = T.box_index(l, xi);
        std::complex<float>* phi_s = &Phi[(size_t) Sb * p];
        if (!occ[(size_t) Sb]) {
          occ[(size_t) Sb] = 1;
          touched.push_back(Sb);
          for (int s = 0; s < p; ++s) phi_s[s] = std::complex<float>(0.0f, 0.0f);
        }
        const float qa = (float) q_src[i];
        const std::complex<float>* ti = &t[(size_t) i * p];
        for (int s = 0; s < p; ++s) phi_s[s] += qa * std::conj(ti[s]);
      }

      // DISTRIBUTED (S3b): what the loop above built is this rank's PARTIAL contribution --
      // a box straddling a subdomain boundary is short its neighbours' charge. Sum the
      // partials BEFORE the twist, because the twist's source is an interior box that must
      // already be complete: a halo box copied from an incomplete interior box would carry
      // that shortfall into the periodic image as well.
      DenseFloatField field(&Phi, &occ, &touched, p);
      int rlo[3] = {0, 0, 0};
      int rhi[3] = {T.level_dims(l, 0) - 1, T.level_dims(l, 1) - 1, T.level_dims(l, 2) - 1};
      if (xchg) {
        xchg->sum_partials(l, field);
        // Fill only the pad this rank will actually READ: the bounding box of its own targets'
        // boxes, grown by one colleague step. Derived from the targets rather than from
        // subdomain geometry because between reneighbour steps an owned atom can drift across
        // the periodic seam and wrap to the FAR SIDE of the grid -- at which point "boxes near
        // my subdomain" and "boxes my targets read" are different sets, and a geometric range
        // leaves the pad box that target reads unfilled. Outside this block the interior
        // sources may be absent or partial, so filling it would manufacture halo coefficients
        // that are wrong; unread, but wrong is not a state to leave in a shared array.
        target_box_bounds(T, l, x_trg, ntrg, rlo, rhi);
      }
      pad_by_twist_field(T, l, p, tw, field, rlo, rhi);
    } else {
      for (int a = 0; a < nimg; ++a) {
        const Image& im = I_E[a];
        const long Sb = T.box_index(l, im.y);
        std::complex<float>* phi_s = &Phi[(size_t) Sb * p];
        if (!occ[(size_t) Sb]) {
          occ[(size_t) Sb] = 1;
          touched.push_back(Sb);
          for (int s = 0; s < p; ++s) phi_s[s] = std::complex<float>(0.0f, 0.0f);
        }
        const float qa = (float) q_src[im.atom];
        const std::complex<float>* za = &z[(size_t) a * p];
        for (int s = 0; s < p; ++s) phi_s[s] += qa * za[s];
      }
    }

    // Step: per target, aggregate colleagues into A_{l,s}(B) (cached per
    // distinct box B) and accumulate the target's potential/force, using the
    // CURRENT t for the target phase -- exactly eval_level's math otherwise.
    // Same dense treatment for the per-target-box colleague aggregate cache.
    if ((long) acached.size() < nbox_l) {
      acached.assign((size_t) nbox_l, 0);
      Acache.assign((size_t) nbox_l * p, std::complex<float>(0.0f, 0.0f));
    }
    atouched.clear();
    for (int i = 0; i < ntrg; ++i) {
      const double xi[3] = {x_trg[3 * i], x_trg[3 * i + 1], x_trg[3 * i + 2]};
      const long B = T.box_index(l, xi);

      std::complex<float>* Av = &Acache[(size_t) B * p];
      if (!acached[(size_t) B]) {
        acached[(size_t) B] = 1;
        atouched.push_back(B);
        int cnt = 0;
        T.colleagues(l, B, coll, cnt);
        for (int s = 0; s < p; ++s) Av[s] = std::complex<float>(0.0f, 0.0f);
        for (int c = 0; c < cnt; ++c) {
          if (!occ[(size_t) coll[c]]) continue;    // empty colleague box: contributes 0
          const std::complex<float>* phi_s = &Phi[(size_t) coll[c] * p];
          for (int s = 0; s < p; ++s) Av[s] += phi_s[s];
        }
      }
      const std::complex<float>* A = Av;
      const std::complex<float>* ti = &t[(size_t) i * p];

      for (int s = 0; s < p; ++s) {
        const NearMode& nm = batch[s];
        if (nm.pi_pair <= 0.0) continue;    // guard: undefined weight, skip degenerate draw
        const double al = a_level(nm.a0, l);
        const std::complex<double> tA(
            (double) ti[s].real() * A[s].real() - (double) ti[s].imag() * A[s].imag(),
            (double) ti[s].real() * A[s].imag() + (double) ti[s].imag() * A[s].real());
        const std::complex<double> Z = al * tA;

        // Self-pair rule (Task 11, same as eval_level): m==0 is its own
        // mirror (factor 1); m!=0 reconstructs the {+m,-m} pair (factor 2).
        const bool is_zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
        const double pairFactor = is_zero ? 1.0 : 2.0;
        const double factor = invp * pairFactor / nm.pi_pair;

        pot[i] += factor * Z.real();

        // Same algebraic pattern as eval_level: force += +q_i*factor*kappa_l*Im(Z).
        const double coeff = q_src[i] * factor * Z.imag();
        force[3 * i + 0] += coeff * scale * kx0[s];
        force[3 * i + 1] += coeff * scale * ky0[s];
        force[3 * i + 2] += coeff * scale * kz0[s];
      }
    }

    // Release this level's occupancy flags (values are overwritten on next
    // use, so only the flags need clearing) -- O(occupied), not O(grid).
    for (long b : touched) occ[(size_t) b] = 0;
    for (long b : atouched) acached[(size_t) b] = 0;

    // Advance to level l+1's phases by squaring (kappa_{l+1} = 2*kappa_l =>
    // exp(i kappa_{l+1}.r) = (exp(i kappa_l.r))^2), then renormalize to
    // control modulus drift from repeated squaring's roundoff. Skipped after
    // the last level (l == L-1): no further level will consume it.
    if (l < L - 1) {
      // PERF: hand-rolled square+normalize. `zz *= zz` then `zz /= std::abs(zz)`
      // spends its time in libm __hypot_finite (17% of total runtime in a perf
      // profile) plus a complex-by-real division; hypot's overflow guards are
      // pointless here because |zz| is ~1 by construction. Squaring in closed
      // form and scaling by one reciprocal sqrt is algebraically identical.
      for (auto& zz : z) {    // empty under use_twist: conj(t) carries the source phase
        const float re = zz.real(), im = zz.imag();
        const float r2 = re * re - im * im, i2 = 2.0f * re * im;    // (re+i*im)^2
        const float n2 = r2 * r2 + i2 * i2;
        if (n2 > 0.0f) {
          const float inv = 1.0f / std::sqrt(n2);
          zz.real(r2 * inv);
          zz.imag(i2 * inv);
        } else {
          zz.real(r2);
          zz.imag(i2);
        }
      }
      for (auto& tt : t) {
        const float re = tt.real(), im = tt.imag();
        const float r2 = re * re - im * im, i2 = 2.0f * re * im;
        const float n2 = r2 * r2 + i2 * i2;
        if (n2 > 0.0f) {
          const float inv = 1.0f / std::sqrt(n2);
          tt.real(r2 * inv);
          tt.imag(i2 * inv);
        } else {
          tt.real(r2);
          tt.imag(i2);
        }
      }
    }
  }
}

void RbdmkNear::accumulate_sub(const RbdmkTree& T, const std::vector<Image>& I_E,
                                const double* x_trg, int ntrg, const double* q_src,
                                const std::vector<NearMode>& batch,
                                const std::vector<int>& p_per_level, double* pot,
                                double* force) const {
  const int p = (int) batch.size();
  const int L = T.L;
  if (p <= 0 || ntrg <= 0 || L <= 0) return;
  const int nimg = (int) I_E.size();

  // Per-level prefix lengths, clamped to [0,p]. Levels past the end of
  // p_per_level keep the full batch, so an empty vector == accumulate().
  std::vector<int> pl((size_t) L, p);
  for (int l = 0; l < L && l < (int) p_per_level.size(); ++l)
    pl[l] = std::max(0, std::min(p, p_per_level[l]));

  // pneed[l] = max_{l' >= l} pl[l']: how many leading phases still have to be
  // carried into level l. Suffix max, so the squaring loop below only advances
  // modes that some coarser level actually consumes, and the phase-init /
  // scratch sizes shrink to the largest prefix any level asks for.
  std::vector<int> pneed((size_t) L + 1, 0);
  for (int l = L - 1; l >= 0; --l) pneed[l] = std::max(pl[l], pneed[l + 1]);
  const int pm = pneed[0];    // row stride of z/t/Phi/Acache (== p when uniform)
  if (pm <= 0) return;

  // Level-0 reciprocal vectors, once per carried mode.
  std::vector<double> kx0(pm), ky0(pm), kz0(pm);
  for (int s = 0; s < pm; ++s) {
    kx0[s] = batch[s].kappa0[0];
    ky0[s] = batch[s].kappa0[1];
    kz0[s] = batch[s].kappa0[2];
  }

  // Phase init, exactly accumulate()'s (FP32 storage, double dot product +
  // 2pi reduction before narrowing): z_{a,s} = exp(-i kappa0_s . y_a),
  // t_{i,s} = exp(+i kappa0_s . x_i), over the leading pm modes only.
  std::vector<std::complex<float>> z((size_t) nimg * (size_t) pm);
  std::vector<float> phb((size_t) pm), csb((size_t) pm), snb((size_t) pm);
  for (int a = 0; a < nimg; ++a) {
    const Image& im = I_E[a];
    std::complex<float>* za = &z[(size_t) a * pm];
    for (int s = 0; s < pm; ++s)
      phb[s] = rbdmk_wrap_to_f(-(kx0[s] * im.y[0] + ky0[s] * im.y[1] + kz0[s] * im.y[2]));
    rbdmk_sincos_f(phb.data(), csb.data(), snb.data(), pm);
    for (int s = 0; s < pm; ++s) za[s] = std::complex<float>(csb[s], snb[s]);
  }
  std::vector<std::complex<float>> t((size_t) ntrg * (size_t) pm);
  for (int i = 0; i < ntrg; ++i) {
    const double* xi = &x_trg[3 * i];
    std::complex<float>* ti = &t[(size_t) i * pm];
    for (int s = 0; s < pm; ++s)
      phb[s] = rbdmk_wrap_to_f(kx0[s] * xi[0] + ky0[s] * xi[1] + kz0[s] * xi[2]);
    rbdmk_sincos_f(phb.data(), csb.data(), snb.data(), pm);
    for (int s = 0; s < pm; ++s) ti[s] = std::complex<float>(csb[s], snb[s]);
  }

  long coll[27];
  std::vector<std::complex<float>> Phi, Acache;
  std::vector<unsigned char> occ, acached;
  std::vector<long> touched, atouched;
  for (int l = 0; l < L; ++l) {
    const int pv = pl[l];    // this level's prefix length
    const double scale = std::ldexp(1.0, l);

    // pv == 0: level dropped from the estimator. Still must advance the phases
    // below, since a coarser level may use them.
    if (pv > 0) {
      const double invp = 1.0 / (double) pv;

      // Bin I_E into occupied level-l source boxes, accumulating
      // Phi_{l,s}(S) = sum_{a in S} q_a * z_{a,s} for s < pv only. Rows keep the
      // pm stride; entries >= pv are simply never written or read at this level.
      const long nbox_l = (long) T.level_dims(l, 0) * T.level_dims(l, 1) * T.level_dims(l, 2);
      if ((long) occ.size() < nbox_l) {
        occ.assign((size_t) nbox_l, 0);
        Phi.assign((size_t) nbox_l * pm, std::complex<float>(0.0f, 0.0f));
      }
      touched.clear();
      for (int a = 0; a < nimg; ++a) {
        const Image& im = I_E[a];
        const long Sb = T.box_index(l, im.y);
        std::complex<float>* phi_s = &Phi[(size_t) Sb * pm];
        if (!occ[(size_t) Sb]) {
          occ[(size_t) Sb] = 1;
          touched.push_back(Sb);
          for (int s = 0; s < pv; ++s) phi_s[s] = std::complex<float>(0.0f, 0.0f);
        }
        const float qa = (float) q_src[im.atom];
        const std::complex<float>* za = &z[(size_t) a * pm];
        for (int s = 0; s < pv; ++s) phi_s[s] += qa * za[s];
      }

      if ((long) acached.size() < nbox_l) {
        acached.assign((size_t) nbox_l, 0);
        Acache.assign((size_t) nbox_l * pm, std::complex<float>(0.0f, 0.0f));
      }
      atouched.clear();
      for (int i = 0; i < ntrg; ++i) {
        const double xi[3] = {x_trg[3 * i], x_trg[3 * i + 1], x_trg[3 * i + 2]};
        const long B = T.box_index(l, xi);

        std::complex<float>* Av = &Acache[(size_t) B * pm];
        if (!acached[(size_t) B]) {
          acached[(size_t) B] = 1;
          atouched.push_back(B);
          int cnt = 0;
          T.colleagues(l, B, coll, cnt);
          for (int s = 0; s < pv; ++s) Av[s] = std::complex<float>(0.0f, 0.0f);
          for (int c = 0; c < cnt; ++c) {
            if (!occ[(size_t) coll[c]]) continue;    // empty colleague box: contributes 0
            const std::complex<float>* phi_s = &Phi[(size_t) coll[c] * pm];
            for (int s = 0; s < pv; ++s) Av[s] += phi_s[s];
          }
        }
        const std::complex<float>* A = Av;
        const std::complex<float>* ti = &t[(size_t) i * pm];

        for (int s = 0; s < pv; ++s) {
          const NearMode& nm = batch[s];
          if (nm.pi_pair <= 0.0) continue;    // guard: undefined weight, skip degenerate draw
          const double al = a_level(nm.a0, l);
          const std::complex<double> tA(
              (double) ti[s].real() * A[s].real() - (double) ti[s].imag() * A[s].imag(),
              (double) ti[s].real() * A[s].imag() + (double) ti[s].imag() * A[s].real());
          const std::complex<double> Z = al * tA;

          const bool is_zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
          const double pairFactor = is_zero ? 1.0 : 2.0;
          // THE subsampling normalisation: 1/pv, this level's prefix length --
          // NOT 1/batch.size(). A prefix of an iid batch is an iid batch of its
          // own length, so 1/pv is what makes the level unbiased for the same
          // deterministic sum accumulate() estimates.
          const double factor = invp * pairFactor / nm.pi_pair;

          pot[i] += factor * Z.real();

          const double coeff = q_src[i] * factor * Z.imag();
          force[3 * i + 0] += coeff * scale * kx0[s];
          force[3 * i + 1] += coeff * scale * ky0[s];
          force[3 * i + 2] += coeff * scale * kz0[s];
        }
      }

      for (long b : touched) occ[(size_t) b] = 0;
      for (long b : atouched) acached[(size_t) b] = 0;
    }

    // Advance to level l+1 by squaring + renormalizing (identical arithmetic to
    // accumulate()), but only the leading pneed[l+1] modes of each row: the tail
    // is never consumed again, so squaring it would be pure waste.
    const int pnext = pneed[l + 1];
    if (pnext > 0) {
      for (int a = 0; a < nimg; ++a) {
        std::complex<float>* za = &z[(size_t) a * pm];
        for (int s = 0; s < pnext; ++s) {
          std::complex<float>& zz = za[s];
          const float re = zz.real(), im = zz.imag();
          const float r2 = re * re - im * im, i2 = 2.0f * re * im;
          const float n2 = r2 * r2 + i2 * i2;
          if (n2 > 0.0f) {
            const float inv = 1.0f / std::sqrt(n2);
            zz.real(r2 * inv);
            zz.imag(i2 * inv);
          } else {
            zz.real(r2);
            zz.imag(i2);
          }
        }
      }
      for (int i = 0; i < ntrg; ++i) {
        std::complex<float>* ti = &t[(size_t) i * pm];
        for (int s = 0; s < pnext; ++s) {
          std::complex<float>& tt = ti[s];
          const float re = tt.real(), im = tt.imag();
          const float r2 = re * re - im * im, i2 = 2.0f * re * im;
          const float n2 = r2 * r2 + i2 * i2;
          if (n2 > 0.0f) {
            const float inv = 1.0f / std::sqrt(n2);
            tt.real(r2 * inv);
            tt.imag(i2 * inv);
          } else {
            tt.real(r2);
            tt.imag(i2);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Tree near-field backend (specs/2026-08-07-tree-nearfield-mpi, Task 1).
//
// Source and target ends of the two evaluators above, extracted so a
// distributed tree can carry the middle. Read the header for the contract; the
// only thing worth repeating here is the rule that made the extraction safe:
// every arithmetic expression below is COPIED from the evaluator it came from,
// including the order of operations inside a mode and the precision of each
// intermediate. Where the loop nest differs (atom-outer instead of level-outer,
// natural mode order instead of the (m_x,m_y) grouping) it differs only by
// reassociating INDEPENDENT accumulators, never by rewriting a formula.
// ---------------------------------------------------------------------------

namespace {

// Canonical leaf id of a wrapped coordinate. u = xw[d]/prd[d] in [0,1); see
// RbdmkTreeGeom::cell_of for why the normalized coordinate, and not the
// physical one, is what keeps this consistent with subdomain ownership.
inline long rbdmk_leaf_of(const RbdmkTreeGeom& G, const double* x, const double* prd) {
  const int lv = G.near_leaf_level();
  return G.node_id(lv, G.cell_of(lv, 0, x[0] / prd[0]), G.cell_of(lv, 1, x[1] / prd[1]),
                   G.cell_of(lv, 2, x[2] / prd[2]));
}

// eval_level_fast's factorization precondition, and its integer index range per
// axis (extended to include 0 so the power tables always contain the n=0
// anchor). Returns false if any mode violates kappa0 == dkappa0*m exactly.
inline bool rbdmk_mode_index_range(double dkappa0, const std::vector<NearMode>& batch, int alo[3],
                                   int ahi[3]) {
  for (int d = 0; d < 3; ++d) { alo[d] = 0; ahi[d] = 0; }
  if (!(dkappa0 > 0.0)) return false;
  for (size_t s = 0; s < batch.size(); ++s)
    for (int d = 0; d < 3; ++d) {
      if (batch[s].kappa0[d] != dkappa0 * (double) batch[s].m[d]) return false;
      alo[d] = std::min(alo[d], batch[s].m[d]);
      ahi[d] = std::max(ahi[d], batch[s].m[d]);
    }
  return true;
}

// accumulate()'s hand-rolled square-and-renormalize, verbatim (rbdmk_near.cpp
// :1143-1175). Squaring advances the phase one dyadic level; renormalizing
// bounds the modulus drift that repeated squaring's roundoff would otherwise
// compound. Not std::abs: hypot's overflow guards cost 17% of runtime there and
// |t| is ~1 by construction.
inline void rbdmk_square_renorm(std::complex<float>* t, int p) {
  for (int s = 0; s < p; ++s) {
    std::complex<float>& tt = t[s];
    const float re = tt.real(), im = tt.imag();
    const float r2 = re * re - im * im, i2 = 2.0f * re * im;
    const float n2 = r2 * r2 + i2 * i2;
    if (n2 > 0.0f) {
      const float inv = 1.0f / std::sqrt(n2);
      tt.real(r2 * inv);
      tt.imag(i2 * inv);
    } else {
      tt.real(r2);
      tt.imag(i2);
    }
  }
}

// ---- vectorized head path: switch, mode plan, leaf grouping ---------------
//
// See rbdmk_simd.h for WHY the head kernels are vectorised by hand and what the
// two loop shapes are. Everything here is the bookkeeping those kernels need.

// 0 = the legacy scalar kernels (kept verbatim below and used as the in-binary
//     oracle for the paired numerics gate), 1 = the restructured path with
//     portable inner kernels, 2 = the restructured path with the AVX-512 ones.
// Default is 2 where the CPU allows it, else 1. Read ONCE (function-local
// static) so the A/B costs a load, not a getenv, per call.
//
// WHY A RUNTIME SWITCH AND NOT TWO BUILDS. The numerics gate has to attribute a
// force difference to the kernel and nothing else; two binaries differ by more
// than the kernel (inlining decisions, layout, the allocator's mood). One binary
// with a switch makes "same configuration, same batch, same everything except
// the arithmetic order" a fact rather than a hope.
inline int rbdmk_vec_mode_resolve(int want) {
  if (want <= 0) return 0;
  if (want >= 2 && rbdmk_avx512_supported()) return 2;
  return 1;
}

// -1 = follow the environment. Set by RbdmkNear::set_vec_mode(), which exists so
// ONE process can compute the same forces both ways on the same configuration --
// the paired numerics gate wants "identical everything except the arithmetic
// order", and two processes cannot promise that about a stochastic estimator.
int g_vec_override = -1;

inline int rbdmk_vec_mode() {
  if (g_vec_override >= 0) return rbdmk_vec_mode_resolve(g_vec_override);
  static const int m = []() {
    const char* e = std::getenv("RBDMK_NEAR_VEC");
    return rbdmk_vec_mode_resolve((e && *e) ? std::atoi(e) : 2);
  }();
  return m;
}

// Per-mode table indices + the contiguous-run decomposition, for a factorizable
// batch whose index range is [alo,ahi] per axis. Returns the number of runs.
// ix/iy/iz index the 1D power tables; jyz = iy*ntz + iz indexes the combined y*z
// table. A run is closed as soon as either ix changes or jyz stops being
// consecutive, so this makes no assumption about the batch's mode ordering --
// a batch with holes just gets more runs (see RbdmkModeRun's note).
inline void rbdmk_head_plan(const std::vector<NearMode>& b, const int alo[3], int ntz,
                            std::vector<int>& ix, std::vector<int>& iy, std::vector<int>& iz,
                            std::vector<RbdmkModeRun>& runs) {
  const int p = (int) b.size();
  ix.resize((size_t) p);
  iy.resize((size_t) p);
  iz.resize((size_t) p);
  for (int s = 0; s < p; ++s) {
    ix[(size_t) s] = b[(size_t) s].m[0] - alo[0];
    iy[(size_t) s] = b[(size_t) s].m[1] - alo[1];
    iz[(size_t) s] = b[(size_t) s].m[2] - alo[2];
  }
  runs.clear();
  for (int s = 0; s < p;) {
    const int jyz0 = iy[(size_t) s] * ntz + iz[(size_t) s];
    int e = s + 1;
    while (e < p && ix[(size_t) e] == ix[(size_t) s] &&
           iy[(size_t) e] * ntz + iz[(size_t) e] == jyz0 + (e - s))
      ++e;
    RbdmkModeRun r;
    r.s0 = s;
    r.len = e - s;
    r.ix = ix[(size_t) s];
    r.jyz = jyz0;
    runs.push_back(r);
    s = e;
  }
}

// THE HEAD CHANNEL'S POWER TABLE, AND THE ONE PLACE THE FP32 NARROWING HAPPENS.
//
// Fills entry n of a power table of e^{i th} at re[(n-alo)*stride], for an output
// scalar T that is `float` in a production build and `double` under
// -DRBDMK_HEAD_FP64_ORACLE (rbdmk_simd.h's RbdmkHeadScalar block states the
// policy). `dre`/`dim` are caller-owned DOUBLE scratch of at least ahi-alo+1
// entries.
//
// >>> THE RECURRENCE IS ALWAYS DOUBLE. THE NARROWING IS THE COPY LOOP BELOW,
// >>> AND IT IS THE ONLY NARROWING ON THE HEAD'S PHASE PATH. <<<
//
// This is the mandatory half of the FP32-head conversion, not an optimisation.
// `th` is +-2^l * dkappa0 * x_d and reaches several hundred radians on a
// production box; a float32 sin/cos of that argument carries ~1e-4 rad, and
// fp32head-experiment.md §3.3 measured what that does: coefficient relRMS
// 4.85e-06 at L=80 growing to 9.57e-06 at L=160 -- error that SCALES WITH THE
// BOX EDGE, which is the one way an FP32 head becomes a real problem at
// production sizes. Keeping the argument and the whole recurrence in double
// removes the growth (1.28e-06 -> 1.25e-06 for that experiment's variant, which
// reduced the argument in double but still ran the recurrence in float) and this
// version is tighter still: the FP32 tables here are the exact FP64 tables
// rounded once. The same rule governs the tail's phase (rbdmk_wrap_to_f).
//
// For T = double the copy is value-preserving, so an oracle build gets exactly
// the table the pre-conversion FP64 head had, bit for bit.
template <class T>
inline void rbdmk_pow_table_to(double th, int alo, int ahi, T* re, T* im, int stride, double* dre,
                               double* dim) {
  rbdmk_pow_table(th, alo, ahi, dre, dim);    // every phase operation, in DOUBLE
  const int nt = ahi - alo + 1;
  for (int k = 0; k < nt; ++k) {    // <<-- the narrowing, exactly here
    re[(size_t) k * stride] = (T) dre[k];
    im[(size_t) k * stride] = (T) dim[k];
  }
}

}    // namespace

void RbdmkNear::set_vec_mode(int m) { g_vec_override = m; }
int RbdmkNear::vec_mode() { return rbdmk_vec_mode(); }
void RbdmkNear::set_cache_reuse(int m) { g_cache_reuse_override = m; }
int RbdmkNear::cache_reuse() { return rbdmk_cache_reuse() ? 1 : 0; }
void RbdmkNear::set_head_run_eval(int m) { g_head_run_eval_override = m; }
int RbdmkNear::head_run_eval() { return rbdmk_head_run_eval() ? 1 : 0; }

void RbdmkNear::begin_force_invocation() const {
  force_invocation_active_ = true;
  force_groups_valid_ = false;
}

void RbdmkNear::end_force_invocation() const {
  force_invocation_active_ = false;
  force_groups_valid_ = false;
  force_group_geom_ = nullptr;
  force_group_xw_ = nullptr;
}

bool RbdmkNear::prepare_head_cache(const std::vector<NearMode>& batch, int nlev) const {
  HeadPlanCache& H = head_plan_;
  if (H.valid && H.nlev == nlev &&
      std::memcmp(&H.spacing, &dkappa0, sizeof(dkappa0)) == 0 &&
      rbdmk_same_modes(batch, H.batch))
    return true;

  H.valid = false;
  H.twist_slots_valid = false;
  H.eval_runs_valid = false;
  if (!rbdmk_mode_index_range(dkappa0, batch, H.alo, H.ahi)) return false;
  H.batch = batch;
  H.nlev = nlev;
  H.spacing = dkappa0;
  const int p = (int) batch.size();
  const int ntz = H.ahi[2] - H.alo[2] + 1;
  rbdmk_head_plan(batch, H.alo, ntz, H.mix, H.miy, H.miz, H.runs);
  H.weight.assign((size_t) nlev * p, (RbdmkHeadScalar) 0);
  H.kx.resize(H.weight.size());
  H.ky.resize(H.weight.size());
  H.kz.resize(H.weight.size());
  const double invp = p > 0 ? 1.0 / (double) p : 0.0;
  for (int l = 0; l < nlev; ++l) {
    const double scale = std::ldexp(1.0, l);
    for (int s = 0; s < p; ++s) {
      const NearMode& nm = batch[(size_t) s];
      const size_t k = (size_t) l * p + s;
      H.kx[k] = (RbdmkHeadScalar) (scale * nm.kappa0[0]);
      H.ky[k] = (RbdmkHeadScalar) (scale * nm.kappa0[1]);
      H.kz[k] = (RbdmkHeadScalar) (scale * nm.kappa0[2]);
      if (nm.pi_pair <= 0.0) continue;
      const bool is_zero = nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0;
      H.weight[k] = (RbdmkHeadScalar) (a_level(nm.a0, l) * invp *
                                      (is_zero ? 1.0 : 2.0) / nm.pi_pair);
    }
  }
  H.valid = true;
  ++reuse_stats_.head_plan_builds;
  return true;
}

void RbdmkNear::prepare_head_eval_runs() const {
  HeadPlanCache& H = head_plan_;
  if (H.eval_runs_valid) return;
  H.eval_runs.clear();
  const int p = (int) H.mix.size();
  for (int s = 0; s < p;) {
    const int s0 = s++;
    while (s < p && H.mix[s] == H.mix[s0] && H.miy[s] == H.miy[s0]) ++s;
    H.eval_runs.push_back({s0, s - s0, H.mix[s0], H.miy[s0]});
  }
  H.eval_runs_valid = true;
  ++reuse_stats_.head_run_plan_builds;
}

// Groups the n owned atoms by leaf: order[] holds the atom indices with all
// atoms of one leaf contiguous, and (gid[k], gstart[k]..gstart[k+1]) names the
// leaf and extent of group k.
//
// WHY. This is the deferred atom-sort-by-leaf locality item, in its minimal
// form. Both head kernels want it, for two different reasons:
//  - inject: the leaf's level-l block (365 complex doubles = 5.8 kB per level)
//    is written once per (leaf, level) instead of once per (atom, level), and
//    the accumulation runs in a hot SoA scratch in between. Atom order is
//    otherwise unrelated to leaf order, so the baseline writes 2 x 5.8 kB of a
//    multi-MB field per atom in essentially random order.
//  - eval: 8 atoms can only share one broadcast of A_{l,s} if they are in the
//    same leaf. Leaf grouping is what makes the atom-lane kernel legal at all.
// Both also drop the field's per-(atom, level) hash lookup to per (leaf, level).
//
// The relative order of atoms WITHIN a leaf is preserved (a stable counting
// sort), which keeps the per-leaf sums in their original order.
void RbdmkNear::group_by_leaf(const RbdmkTreeGeom& G, const double* xw, const double* prd,
                              int n) const {
  if (rbdmk_cache_reuse() && force_invocation_active_ && force_groups_valid_ &&
      force_group_geom_ == &G && force_group_xw_ == xw && force_group_n_ == n &&
      std::memcmp(force_group_prd_, prd, sizeof(force_group_prd_)) == 0)
    return;

  ++reuse_stats_.leaf_group_builds;
  force_groups_valid_ = false;
  VecScratch& V = vs_;
  V.lid.resize((size_t) n);
  for (int i = 0; i < n; ++i) V.lid[(size_t) i] = rbdmk_leaf_of(G, &xw[3 * (size_t) i], prd);
  V.order.resize((size_t) n);
  V.gid.clear();
  V.gstart.clear();

  // Histogram over the leaf grid when that grid is small enough to be cheaper
  // than a sort, else sort. The threshold is a memory guard, not a speed one:
  // nnodes is GLOBAL (it does not shrink with the rank count) and a deep tree on
  // a large box can make it far larger than the per-rank atom count.
  const long long nn = G.nnodes(G.near_leaf_level());
  const long long HIST_LIMIT = 1 << 20;
  if (nn > 0 && nn <= HIST_LIMIT) {
    if ((long long) V.cnt.size() < nn) V.cnt.assign((size_t) nn, 0);
    V.touched.clear();
    for (int i = 0; i < n; ++i) {
      const size_t id = (size_t) V.lid[(size_t) i];
      if (V.cnt[id]++ == 0) V.touched.push_back((long long) id);
    }
    int off = 0;
    for (size_t k = 0; k < V.touched.size(); ++k) {
      const size_t id = (size_t) V.touched[k];
      V.gid.push_back((long long) id);
      V.gstart.push_back(off);
      const int c = V.cnt[id];
      V.cnt[id] = off;    // reuse the histogram slot as the write cursor
      off += c;
    }
    V.gstart.push_back(off);
    for (int i = 0; i < n; ++i) V.order[(size_t) V.cnt[(size_t) V.lid[(size_t) i]]++] = i;
    for (size_t k = 0; k < V.touched.size(); ++k) V.cnt[(size_t) V.touched[k]] = 0;
  } else {
    V.pairs.resize((size_t) n);
    for (int i = 0; i < n; ++i) V.pairs[(size_t) i] = std::make_pair(V.lid[(size_t) i], i);
    std::stable_sort(V.pairs.begin(), V.pairs.end(),
                     [](const std::pair<long long, int>& a, const std::pair<long long, int>& b) {
                       return a.first < b.first;
                     });
    for (int i = 0; i < n; ++i) V.order[(size_t) i] = V.pairs[(size_t) i].second;
    for (int i = 0; i < n;) {
      int e = i + 1;
      while (e < n && V.pairs[(size_t) e].first == V.pairs[(size_t) i].first) ++e;
      V.gid.push_back(V.pairs[(size_t) i].first);
      V.gstart.push_back(i);
      i = e;
    }
    V.gstart.push_back(n);
  }
  if (rbdmk_cache_reuse() && force_invocation_active_) {
    force_group_geom_ = &G;
    force_group_xw_ = xw;
    force_group_n_ = n;
    std::memcpy(force_group_prd_, prd, sizeof(force_group_prd_));
    force_groups_valid_ = true;
  }
}

void RbdmkNear::inject_tail(const RbdmkTreeGeom& G, const double* xw, const double* prd,
                            const double* q, int n, const std::vector<NearMode>& batch,
                            RbdmkLeafField<float>& leaf) const {
  const int p = (int) batch.size();
  const int L = G.nlev();
  if (p <= 0 || n <= 0 || L <= 0) return;
  // Same geometry guard eval_from_incoming carries, and for a worse reason: on
  // the WRITE side a field whose p_ is smaller than the batch does not read
  // stale modes, it writes p entries into a block sized for p_ and corrupts the
  // next level's slots (or the heap, at the last active leaf).
  if (leaf.nmode() != p || leaf.nlev() < L) {
    std::fprintf(stderr,
                 "RbdmkNear::inject_tail: leaf field is (nlev=%d, p=%d), needs (nlev>=%d, p==%d)\n",
                 leaf.nlev(), leaf.nmode(), L, p);
    std::abort();
  }

  // Level-0 reciprocal vectors, once per mode (accumulate:955-961).
  const int vmode = rbdmk_vec_mode();
  const bool reuse = rbdmk_cache_reuse() && vmode != 0;
  std::vector<double> local_kx0, local_ky0, local_kz0;
  std::vector<double>& kx0 = reuse ? vs_.tbasekx : local_kx0;
  std::vector<double>& ky0 = reuse ? vs_.tbaseky : local_ky0;
  std::vector<double>& kz0 = reuse ? vs_.tbasekz : local_kz0;
  kx0.resize((size_t) p);
  ky0.resize((size_t) p);
  kz0.resize((size_t) p);
  for (int s = 0; s < p; ++s) {
    kx0[s] = batch[s].kappa0[0];
    ky0[s] = batch[s].kappa0[1];
    kz0[s] = batch[s].kappa0[2];
  }

  if (vmode == 0) {
    // ---- LEGACY SCALAR KERNEL (the oracle; do not "optimise" this) ----
    std::vector<float> phb((size_t) p), csb((size_t) p), snb((size_t) p);
    std::vector<std::complex<float>> t((size_t) p);
    for (int i = 0; i < n; ++i) {
      const double* xp = &xw[3 * (size_t) i];
      const long id = rbdmk_leaf_of(G, xp, prd);

      // t[s] = exp(+i kappa_0_s . x_i) (accumulate:986-995). The dot product and
      // the 2pi reduction are DOUBLE and only the reduced phase is narrowed --
      // kappa.x reaches several hundred radians and float32 would lose 1e-4 rad
      // of it before the sincos ever ran.
      for (int s = 0; s < p; ++s)
        phb[s] = rbdmk_wrap_to_f(kx0[s] * xp[0] + ky0[s] * xp[1] + kz0[s] * xp[2]);
      rbdmk_sincos_f(phb.data(), csb.data(), snb.data(), p);
      for (int s = 0; s < p; ++s) t[s] = std::complex<float>(csb[s], snb[s]);

      // Under the twist the source phase is exp(-i kappa.x_i) = conj(t), and
      // conjugation commutes with the squaring recurrence, so one chain serves
      // both ends (accumulate:1029-1041).
      const float qa = (float) q[i];
      for (int l = 0; l < L; ++l) {
        std::complex<float>* blk = leaf.block(id, l);
        for (int s = 0; s < p; ++s) blk[s] += qa * std::conj(t[s]);
        if (l < L - 1) rbdmk_square_renorm(t.data(), p);
      }
    }
    return;
  }

  // ---- VECTORIZED: leaf-grouped, SoA chain, mode-lane accumulation ----------
  //
  // Same three stages as above (phase, sincos, per-level accumulate + square),
  // with the phase chain held SoA so the dot/wrap, the accumulation and the
  // square-and-renormalize all vectorize, and with the leaf block touched once
  // per (leaf, level) instead of once per (atom, level).
  //
  // The CHAIN is elementwise the same computation as the legacy chain: the same
  // double dot product through the same rbdmk_wrap_to_f, the same
  // rbdmk_sincos_f, and the same square-and-renormalize expressions per element.
  // The ACCUMULATION differs in two documented ways -- a leaf's atoms are summed
  // in FP32 scratch and added to the block once instead of one += per atom, and
  // the vector form fuses the multiply-add -- which together put the injected
  // coefficients ~3e-10 to 5e-08 relative from the scalar path, i.e. at the
  // channel's own FP32 floor (measured: test/rbdmk/run_headvec.sh).
  VecScratch& V = vs_;
  group_by_leaf(G, xw, prd, n);
  V.tphb.assign((size_t) p, 0.0f);
  V.tcs.assign((size_t) p, 0.0f);
  V.tsn.assign((size_t) p, 0.0f);
  V.tre.assign((size_t) p, 0.0f);
  V.tim.assign((size_t) p, 0.0f);
  V.taccre.assign((size_t) L * (size_t) p, 0.0f);
  V.taccim.assign((size_t) L * (size_t) p, 0.0f);

  const int ngrp = (int) V.gid.size();
  for (int g = 0; g < ngrp; ++g) {
    const long long id = V.gid[(size_t) g];
    std::fill(V.taccre.begin(), V.taccre.end(), 0.0f);
    std::fill(V.taccim.begin(), V.taccim.end(), 0.0f);

    for (int k = V.gstart[(size_t) g]; k < V.gstart[(size_t) g + 1]; ++k) {
      const int i = V.order[(size_t) k];
      const double* xp = &xw[3 * (size_t) i];
      const float qa = (float) q[i];
#ifdef RBDMK_HAVE_AVX512_TARGET
      if (vmode >= 2)
        rbdmk_dotwrap_f_avx512(kx0.data(), ky0.data(), kz0.data(), xp[0], xp[1], xp[2], p,
                               V.tphb.data());
      else
#endif
        rbdmk_dotwrap_f_scalar(kx0.data(), ky0.data(), kz0.data(), xp[0], xp[1], xp[2], p,
                               V.tphb.data());
      rbdmk_sincos_f(V.tphb.data(), V.tcs.data(), V.tsn.data(), p);
      for (int s = 0; s < p; ++s) {
        V.tre[(size_t) s] = V.tcs[(size_t) s];
        V.tim[(size_t) s] = V.tsn[(size_t) s];
      }
      for (int l = 0; l < L; ++l) {
        float* ar = &V.taccre[(size_t) l * (size_t) p];
        float* ai = &V.taccim[(size_t) l * (size_t) p];
#ifdef RBDMK_HAVE_AVX512_TARGET
        if (vmode >= 2)
          rbdmk_tail_inject_avx512(p, V.tre.data(), V.tim.data(), qa, ar, ai);
        else
#endif
          rbdmk_tail_inject_scalar(p, V.tre.data(), V.tim.data(), qa, ar, ai);
        // The square-and-renormalize stays SCALAR in every mode on purpose --
        // rbdmk_simd.h documents the measurement (a 16-lane version costs the
        // channel five orders of its reproduction margin for ~2 % of the step).
        if (l < L - 1) rbdmk_square_renorm_soa_scalar(V.tre.data(), V.tim.data(), p);
      }
    }

    for (int l = 0; l < L; ++l) {
      std::complex<float>* blk = leaf.block(id, l);
      const float* ar = &V.taccre[(size_t) l * (size_t) p];
      const float* ai = &V.taccim[(size_t) l * (size_t) p];
      for (int s = 0; s < p; ++s) blk[s] += std::complex<float>(ar[s], ai[s]);
    }
  }
}

#ifdef RBDMK_HAS_LEAF_PROXY
void RbdmkNear::inject_proxy(RbdmkChebProxy& proxy, const RbdmkTreeGeom& geom, const double* x,
                             const double* prd, const double* q, int n,
                             const std::vector<NearMode>& head, const std::vector<NearMode>& tail,
                             RbdmkLeafField<float>& H, RbdmkLeafField<float>& T) const {
  group_by_leaf(geom, x, prd, n);
  proxy.inject(geom, dkappa0, prd, x, q, head, tail, vs_.gid, vs_.gstart, vs_.order, H, T);
}
void RbdmkNear::eval_proxy(RbdmkChebProxy& proxy, const RbdmkLeafField<float>& H,
                           const RbdmkLeafField<float>& T, const double* q, double* pot,
                           double* force) const {
  last_visits_ = vs_.order.size();
  last_missing_ = proxy.apply(H, T, vs_.order, q, pot, force);
}
#endif
bool RbdmkNear::inject_joint(const RbdmkTreeGeom& geom, const double* x, const double* prd,
                             const double* q, int n, const std::vector<NearMode>& tb,
                             const std::vector<NearMode>& hb, RbdmkLeafField<float>& tail,
                             RbdmkLeafField<RbdmkHeadScalar>& head) const {
#if defined(RBDMK_LEAF_BLAS) && defined(RBDMK_HAVE_AVX512_TARGET) && \
    !defined(RBDMK_HEAD_FP64_ORACLE)
  static const bool enabled = [] {
    const char* s = std::getenv("RBDMK_LEAF_FUSE");
    return s && std::atoi(s) != 0;
  }();
  const int L = geom.nlev(), pt = int(tb.size()), ph = int(hb.size());
  if (!enabled || !leaf_batch_enabled() || rbdmk_vec_mode() < 2 || !rbdmk_cache_reuse() || !pt ||
      !ph || !L || head.nmode() != ph || tail.nmode() != pt || head.nlev() < L || tail.nlev() < L)
    return false;
  if (!n) return true;
  int tlo[3], thi[3], lo[3], hi[3];
  if (!rbdmk_mode_index_range(dkappa0, tb, tlo, thi) || !prepare_head_cache(hb, L)) return false;
  size_t rect = 1;
  for (int k = 0; k < 3; ++k) {
    lo[k] = std::min(tlo[k], head_plan_.alo[k]);
    hi[k] = std::max(thi[k], head_plan_.ahi[k]);
    rect *= size_t(head_plan_.ahi[k] - head_plan_.alo[k] + 1);
    // An arbitrarily distant sparse mode must not force a large dense phase table.
    if (double(hi[k]) - lo[k] + 1 > 4.0 * (pt + double(ph))) return false;
  }
  if (rect > 2 * size_t(ph)) return false;
  auto& v = vs_;
  group_by_leaf(geom, x, prd, n);
  v.accre.resize(size_t(L) * ph);
  v.accim.resize(size_t(L) * ph);
  v.taccre.resize(size_t(L) * pt);
  v.taccim.resize(size_t(L) * pt);
  LeafTailPanel spec{lo, hi, {}, v.taccre.data(), v.taccim.data()};
  for (const auto& mode : tb)
    spec.slots.push_back({{mode.m[0] - lo[0], mode.m[1] - lo[1], mode.m[2] - lo[2]}});
  LeafBatchScratch work;
  for (size_t g = 0; g < v.gid.size(); ++g) {
    std::fill(v.taccre.begin(), v.taccre.end(), 0.f);
    std::fill(v.taccim.begin(), v.taccim.end(), 0.f);
    leaf_batched_head(work, v.gstart[g], v.gstart[g + 1], v.order.data(), x, q, head_plan_.alo,
                      head_plan_.ahi, dkappa0, L, head_plan_.runs, ph, v.accre.data(),
                      v.accim.data(), &spec);
    for (int l = 0; l < L; ++l) {
      auto* h = head.block(v.gid[g], l);
      auto* t = tail.block(v.gid[g], l);
      for (int k = 0; k < ph; ++k)
        h[k] += std::complex<float>(v.accre[size_t(l) * ph + k], v.accim[size_t(l) * ph + k]);
      for (int k = 0; k < pt; ++k)
        t[k] += std::complex<float>(v.taccre[size_t(l) * pt + k], v.taccim[size_t(l) * pt + k]);
    }
  }
  return true;
#else
  return false;
#endif
}

void RbdmkNear::inject_head(const RbdmkTreeGeom& G, const double* xw, const double* prd,
                            const double* q, int n, const std::vector<NearMode>& hbatch,
                            RbdmkLeafField<RbdmkHeadScalar>& leaf) const {
  using HS = RbdmkHeadScalar;
  const int p = (int) hbatch.size();
  const int L = G.nlev();
  if (p <= 0 || n <= 0 || L <= 0) return;
  if (leaf.nmode() != p || leaf.nlev() < L) {    // see inject_tail
    std::fprintf(stderr,
                 "RbdmkNear::inject_head: leaf field is (nlev=%d, p=%d), needs (nlev>=%d, p==%d)\n",
                 leaf.nlev(), leaf.nmode(), L, p);
    std::abort();
  }

  const int vmode = rbdmk_vec_mode();
  const bool reuse = rbdmk_cache_reuse() && vmode != 0;
  int alo[3], ahi[3];
  const bool factorizable = reuse ? prepare_head_cache(hbatch, L) :
                                  rbdmk_mode_index_range(dkappa0, hbatch, alo, ahi);
  if (!factorizable) {
    // eval_level_fast falls back to the reference path here, but there is no
    // reference path for a leaf injector: a non-factorizable batch would have
    // to be a caller error, so say so rather than inject a wrong phase.
    std::fprintf(stderr, "RbdmkNear::inject_head: non-factorizable batch\n");
    std::abort();
  }
  if (reuse) {
    std::copy(head_plan_.alo, head_plan_.alo + 3, alo);
    std::copy(head_plan_.ahi, head_plan_.ahi + 3, ahi);
  }
  const int ntx = ahi[0] - alo[0] + 1;
  const int nty = ahi[1] - alo[1] + 1;
  const int ntz = ahi[2] - alo[2] + 1;

  // Double scratch for the power-table recurrence -- the head's phase math stays
  // in double in EVERY mode and every build, and narrows once on store (see
  // rbdmk_pow_table_to). Sized by the widest axis range.
  const int ntmax = std::max(ntx, std::max(nty, ntz));

  if (vmode == 0) {
    // ---- LEGACY SCALAR KERNEL (the oracle; do not "optimise" this) ----
    // At RbdmkHeadScalar, exactly like the vectorized path below, so that mode 0
    // remains a SAME-PRECISION oracle: comparing modes isolates the arithmetic
    // ORDER, and comparing BUILDS (default vs -DRBDMK_HEAD_FP64_ORACLE) isolates
    // the precision. Conflating the two in one comparison is what would make
    // either number unreadable.
    std::vector<double> dre((size_t) ntmax), dim((size_t) ntmax);
    std::vector<HS> txr(ntx), txi(ntx), tyr(nty), tyi(nty), tzr(ntz), tzi(ntz);
    for (int i = 0; i < n; ++i) {
      const double* xp = &xw[3 * (size_t) i];
      const long id = rbdmk_leaf_of(G, xp, prd);
      const HS qa = (HS) q[i];
      for (int l = 0; l < L; ++l) {
        // kappa_l = 2^l kappa_0, so the level-l base spacing is 2^l dkappa0 and
        // the phase factorizes as Wx^{m_x} Wy^{m_y} Wz^{m_z} (eval_level_fast
        // :751-772). Three sincos per (atom, level), then two complex multiplies
        // per mode.
        const double kb = std::ldexp(dkappa0, l);
        rbdmk_pow_table_to(-kb * xp[0], alo[0], ahi[0], txr.data(), txi.data(), 1, dre.data(),
                           dim.data());
        rbdmk_pow_table_to(-kb * xp[1], alo[1], ahi[1], tyr.data(), tyi.data(), 1, dre.data(),
                           dim.data());
        rbdmk_pow_table_to(-kb * xp[2], alo[2], ahi[2], tzr.data(), tzi.data(), 1, dre.data(),
                           dim.data());
        std::complex<HS>* blk = leaf.block(id, l);
        for (int s = 0; s < p; ++s) {
          const NearMode& nm = hbatch[s];
          const HS xr = txr[nm.m[0] - alo[0]], xi = txi[nm.m[0] - alo[0]];
          const HS yr = tyr[nm.m[1] - alo[1]], yi = tyi[nm.m[1] - alo[1]];
          const HS qwr = qa * (xr * yr - xi * yi);
          const HS qwi = qa * (xr * yi + xi * yr);
          const HS zr = tzr[nm.m[2] - alo[2]], zi = tzi[nm.m[2] - alo[2]];
          blk[s] += std::complex<HS>(qwr * zr - qwi * zi, qwr * zi + qwi * zr);
        }
      }
    }
    return;
  }

  // ---- VECTORIZED: leaf-grouped, mode-lane over contiguous runs -------------
  //
  // Same arithmetic per (atom, level, mode) as above, in a different order:
  //  * the mode loop's six INDEXED table loads collapse to one broadcast of
  //    q_i*Wx^{m_x} per run plus a contiguous sweep of the combined y*z table;
  //  * the leaf block is touched once per (leaf, level) instead of once per
  //    (atom, level), with a hot SoA scratch carrying the sum in between.
  // The per-slot sums are INDEPENDENT accumulators, so this reassociates
  // nothing within a mode -- the only rounding difference against the legacy
  // kernel is that a leaf's atoms are summed in scratch and added to the block
  // once, instead of one += per atom.
  VecScratch& V = vs_;
  group_by_leaf(G, xw, prd, n);
  if (!reuse) rbdmk_head_plan(hbatch, alo, ntz, V.mix, V.miy, V.miz, V.runs);
  const std::vector<RbdmkModeRun>& runs = reuse ? head_plan_.runs : V.runs;
  const int nrun = (int) runs.size();

  V.txr.assign((size_t) ntx, (HS) 0);
  V.txi.assign((size_t) ntx, (HS) 0);
  V.tyr.assign((size_t) nty, (HS) 0);
  V.tyi.assign((size_t) nty, (HS) 0);
  V.tzr.assign((size_t) ntz, (HS) 0);
  V.tzi.assign((size_t) ntz, (HS) 0);
  V.wr.assign((size_t) nty * (size_t) ntz, (HS) 0);
  V.wi.assign((size_t) nty * (size_t) ntz, (HS) 0);
  V.accre.assign((size_t) L * (size_t) p, (HS) 0);
  V.accim.assign((size_t) L * (size_t) p, (HS) 0);
  V.dre.assign((size_t) ntmax, 0.0);
  V.dim.assign((size_t) ntmax, 0.0);

#if defined(RBDMK_HAVE_AVX512_TARGET) && !defined(RBDMK_HEAD_FP64_ORACLE)
  static const bool block_four = []() {
    const char* value = std::getenv("RBDMK_HEAD_INJECT4");
    return value && std::atoi(value) != 0;
  }();
  std::vector<float> rows;
  const int nyz = nty * ntz;
  const size_t row_width = 2 * (size_t(ntx) + nyz);
  if (block_four && vmode >= 2) rows.resize(4 * row_width);
#endif
#if defined(RBDMK_LEAF_BLAS) && defined(RBDMK_HAVE_AVX512_TARGET) && !defined(RBDMK_HEAD_FP64_ORACLE)
  LeafBatchScratch leaf_scratch;
  // Scatter only requested modes. Keep the existing sparse path when packing
  // their bounding rectangle would require substantially more arithmetic.
  const bool use_panel = vmode >= 2 && leaf_batch_enabled() &&
                         size_t(ntx) * nyz <= 2 * size_t(p);

#endif
  const int ngrp = (int) V.gid.size();
  for (int g = 0; g < ngrp; ++g) {
    const long long id = V.gid[(size_t) g];
    const int k0 = V.gstart[(size_t) g], k1 = V.gstart[(size_t) g + 1];
    std::fill(V.accre.begin(), V.accre.end(), (HS) 0);
    std::fill(V.accim.begin(), V.accim.end(), (HS) 0);

#if defined(RBDMK_LEAF_BLAS) && defined(RBDMK_HAVE_AVX512_TARGET) && !defined(RBDMK_HEAD_FP64_ORACLE)
    if (use_panel) {
      leaf_batched_head(leaf_scratch, k0, k1, V.order.data(),
                        xw, q, alo, ahi, dkappa0, L, runs, p, V.accre.data(), V.accim.data());
    } else
#endif
    for (int k = k0; k < k1; ++k) {
#if defined(RBDMK_HAVE_AVX512_TARGET) && !defined(RBDMK_HEAD_FP64_ORACLE)
      if (block_four && vmode >= 2 && k1 - k >= 4) {
        for (int l = 0; l < L; ++l) {
          const double scale = -std::ldexp(dkappa0, l);
          for (int a = 0; a < 4; ++a) {
            const int atom_index = V.order[k + a];
            const double* position = xw + 3 * size_t(atom_index);
            float* row = rows.data() + a * row_width;
            rbdmk_head_power_contiguous(scale * position[0], alo[0], ahi[0], row, row + ntx);
            rbdmk_head_power_contiguous(scale * position[1], alo[1], ahi[1], V.tyr.data(), V.tyi.data());
            rbdmk_head_power_contiguous(scale * position[2], alo[2], ahi[2], V.tzr.data(), V.tzi.data());
            const float charge = (float) q[atom_index];
            for (int j = 0; j < 2 * ntx; ++j) row[j] *= charge;
            rbdmk_head_yz_build_avx512(nty, ntz, V.tyr.data(), V.tyi.data(), V.tzr.data(),
                                       V.tzi.data(), row + 2 * ntx, row + 2 * ntx + nyz);
          }
          rbdmk_head_inject_four(nrun, runs.data(), rows.data(), ntx, nyz,
                                 V.accre.data() + size_t(l) * p, V.accim.data() + size_t(l) * p);
        }
        k += 3;
        continue;
      }
#endif
      const int i = V.order[(size_t) k];
      const double* xp = &xw[3 * (size_t) i];
      const HS qa = (HS) q[i];
      for (int l = 0; l < L; ++l) {
        const double kb = std::ldexp(dkappa0, l);
        rbdmk_pow_table_to(-kb * xp[0], alo[0], ahi[0], V.txr.data(), V.txi.data(), 1,
                           V.dre.data(), V.dim.data());
        rbdmk_pow_table_to(-kb * xp[1], alo[1], ahi[1], V.tyr.data(), V.tyi.data(), 1,
                           V.dre.data(), V.dim.data());
        rbdmk_pow_table_to(-kb * xp[2], alo[2], ahi[2], V.tzr.data(), V.tzi.data(), 1,
                           V.dre.data(), V.dim.data());
        HS* ar = &V.accre[(size_t) l * (size_t) p];
        HS* ai = &V.accim[(size_t) l * (size_t) p];
#ifdef RBDMK_HAVE_AVX512_TARGET
        if (vmode >= 2) {
          rbdmk_head_yz_build_avx512(nty, ntz, V.tyr.data(), V.tyi.data(), V.tzr.data(),
                                     V.tzi.data(), V.wr.data(), V.wi.data());
          rbdmk_head_inject_runs_avx512(nrun, runs.data(), V.txr.data(), V.txi.data(),
                                        V.wr.data(), V.wi.data(), qa, ar, ai);
          continue;
        }
#endif
        rbdmk_head_yz_build_scalar(nty, ntz, V.tyr.data(), V.tyi.data(), V.tzr.data(),
                                   V.tzi.data(), V.wr.data(), V.wi.data());
        rbdmk_head_inject_runs_scalar(nrun, runs.data(), V.txr.data(), V.txi.data(),
                                      V.wr.data(), V.wi.data(), qa, ar, ai);
      }
    }

    for (int l = 0; l < L; ++l) {
      std::complex<HS>* blk = leaf.block(id, l);
      const HS* ar = &V.accre[(size_t) l * (size_t) p];
      const HS* ai = &V.accim[(size_t) l * (size_t) p];
      for (int s = 0; s < p; ++s) blk[s] += std::complex<HS>(ar[s], ai[s]);
    }
  }
}

void RbdmkNear::eval_from_incoming(const RbdmkTreeGeom& G, const double* xw, const double* prd,
                                   const double* q, int n, const std::vector<NearMode>& batch,
                                   const std::vector<NearMode>& hbatch,
                                   const RbdmkLeafField<float>* Jtail,
                                   const RbdmkLeafField<RbdmkHeadScalar>* Jhead, double* pot,
                                   double* force) const {
  using HS = RbdmkHeadScalar;
  const int L = G.nlev();
  const int p = (int) batch.size();
  const int ph = (int) hbatch.size();
  const bool do_tail = (Jtail != nullptr) && p > 0;
  const bool do_head = (Jhead != nullptr) && ph > 0;

  last_visits_ = 0;
  last_missing_ = 0;
  audit_.enabled = false;
  audit_.natoms = n > 0 ? n : 0;
  audit_.nlev = L > 0 ? L : 0;
  audit_.tail_on = do_tail;
  audit_.head_on = do_head;
#ifdef RBDMK_TREE_EVAL_AUDIT
  audit_.enabled = true;
  audit_.hits.assign((size_t) audit_.natoms, 0);
  audit_.contrib.assign((size_t) (2 * audit_.nlev), 0);
#endif

  // GEOMETRY GUARD. find() computes its slot offset from the FIELD's own
  // nlev_/p_, but every loop below reads batch.size()/hbatch.size() entries at
  // level l -- so a field inited with a different p, or with fewer levels than
  // the geometry has, does not fail, it silently reads the wrong mode slots,
  // and past the end of data_ for the last active leaf. The audit cannot see
  // this: it counts blocks FOUND, not their width. Checked here, at the one
  // place both the field and the batch are in scope, with the same
  // abort-rather-than-return-a-plausible-number discipline as the
  // non-factorizable-batch guard below.
  if (do_tail && (Jtail->nmode() != p || Jtail->nlev() < L)) {
    std::fprintf(stderr,
                 "RbdmkNear::eval_from_incoming: tail leaf field is (nlev=%d, p=%d), "
                 "needs (nlev>=%d, p==%d)\n",
                 Jtail->nlev(), Jtail->nmode(), L, p);
    std::abort();
  }
  if (do_head && (Jhead->nmode() != ph || Jhead->nlev() < L)) {
    std::fprintf(stderr,
                 "RbdmkNear::eval_from_incoming: head leaf field is (nlev=%d, p=%d), "
                 "needs (nlev>=%d, p==%d)\n",
                 Jhead->nlev(), Jhead->nmode(), L, ph);
    std::abort();
  }
  if (n <= 0 || L <= 0) return;

  // ---- tail setup (accumulate:955-961, 986-995) ----
  const int vmode = rbdmk_vec_mode();
  const bool reuse = rbdmk_cache_reuse() && vmode != 0;
  const bool head_runs = rbdmk_head_run_eval() && vmode != 0;
#if defined(RBDMK_HAVE_AVX512_TARGET) && !defined(RBDMK_HEAD_FP64_ORACLE)
  static const bool contract_z = []() {
    const char* value = std::getenv("RBDMK_HEAD_ZCONTRACT");
    return value && std::atoi(value) != 0;
  }();
  static const bool vector_power = []() {
    const char* value = std::getenv("RBDMK_HEAD_VECTOR_POW");
    return value && std::atoi(value) != 0;
  }();
#endif
  const double invp = p > 0 ? 1.0 / (double) p : 0.0;
  std::vector<double> local_kx0, local_ky0, local_kz0;
  std::vector<double>& kx0 = reuse ? vs_.tbasekx : local_kx0;
  std::vector<double>& ky0 = reuse ? vs_.tbaseky : local_ky0;
  std::vector<double>& kz0 = reuse ? vs_.tbasekz : local_kz0;
  kx0.resize((size_t) p);
  ky0.resize((size_t) p);
  kz0.resize((size_t) p);
  std::vector<float> phb, csb, snb;
  std::vector<std::complex<float>> t;
  if (!reuse) {
    phb.resize((size_t) p);
    csb.resize((size_t) p);
    snb.resize((size_t) p);
    t.resize((size_t) p);
  }
  for (int s = 0; s < p; ++s) {
    kx0[s] = batch[s].kappa0[0];
    ky0[s] = batch[s].kappa0[1];
    kz0[s] = batch[s].kappa0[2];
  }

  // ---- head setup (eval_level_fast:640-696) ----
  // w0 = a_level * (1/p) * pairFactor / pi_pair, and the level-l reciprocal
  // vector, tabulated per (level, mode). pi_pair <= 0 (the degenerate-draw
  // guard, a `continue` in eval_level) is folded as w0 = 0: every contribution
  // is a plain multiple of w0, so zero skips the mode.
  // PRECISION, stated at the one place both the weights and the tables are set
  // up: w0 and kappa_l are computed in DOUBLE from the mode table and narrowed to
  // RbdmkHeadScalar exactly once, on the store below. That is the "argument math
  // in double, channel data in FP32" rule from rbdmk_simd.h -- a_level's ldexp,
  // the 1/|H| and the 1/pi_pair division all happen at full precision, and the
  // FP32 build stores their correctly-rounded result. Everything downstream (the
  // fold into A, the tables, the kernels' accumulators) is at HS.
  const double invph = ph > 0 ? 1.0 / (double) ph : 0.0;
  int alo[3] = {0, 0, 0}, ahi[3] = {0, 0, 0};
  int ntx = 0, nty = 0, ntz = 0, ntmax = 0;
  std::vector<HS> local_w0h, local_khx, local_khy, local_khz;
  std::vector<HS>& w0h = reuse ? head_plan_.weight : local_w0h;
  std::vector<HS>& khx = reuse ? head_plan_.kx : local_khx;
  std::vector<HS>& khy = reuse ? head_plan_.ky : local_khy;
  std::vector<HS>& khz = reuse ? head_plan_.kz : local_khz;
  std::vector<HS> txr, txi, tyr, tyi, tzr, tzi;
  std::vector<double> hdre, hdim;    // the pow-table recurrence's double scratch
  if (do_head) {
    const bool factorizable = reuse ? prepare_head_cache(hbatch, L) :
                                    rbdmk_mode_index_range(dkappa0, hbatch, alo, ahi);
    if (!factorizable) {
      std::fprintf(stderr, "RbdmkNear::eval_from_incoming: non-factorizable head batch\n");
      std::abort();
    }
    if (reuse) {
      std::copy(head_plan_.alo, head_plan_.alo + 3, alo);
      std::copy(head_plan_.ahi, head_plan_.ahi + 3, ahi);
    }
    ntx = ahi[0] - alo[0] + 1;
    nty = ahi[1] - alo[1] + 1;
    ntz = ahi[2] - alo[2] + 1;
    ntmax = std::max(ntx, std::max(nty, ntz));
    if (!reuse) {
      txr.resize((size_t) ntx);
      txi.resize(txr.size());
      tyr.resize((size_t) nty);
      tyi.resize(tyr.size());
      tzr.resize((size_t) ntz);
      tzi.resize(tzr.size());
      hdre.assign((size_t) ntmax, 0.0);
      hdim.assign((size_t) ntmax, 0.0);
      w0h.assign((size_t) L * ph, (HS) 0);
      khx.assign((size_t) L * ph, (HS) 0);
      khy.assign((size_t) L * ph, (HS) 0);
      khz.assign((size_t) L * ph, (HS) 0);
      for (int l = 0; l < L; ++l) {
        const double scale = std::ldexp(1.0, l);
        for (int s = 0; s < ph; ++s) {
          const NearMode& nm = hbatch[s];
          const size_t k = (size_t) l * ph + s;
          khx[k] = (HS) (scale * nm.kappa0[0]);
          khy[k] = (HS) (scale * nm.kappa0[1]);
          khz[k] = (HS) (scale * nm.kappa0[2]);
          if (nm.pi_pair <= 0.0) {
            w0h[k] = (HS) 0;
          } else {
            const bool is_zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
            w0h[k] = (HS) (a_level(nm.a0, l) * invph * (is_zero ? 1.0 : 2.0) / nm.pi_pair);
          }
        }
      }
    }
  }

  // ONE particle loop. Both channels, every level, one visit per atom -- the
  // property §8 of the plan turns into a hard runtime check, because a
  // distributed downward pass that drops a leaf produces a plausible-looking
  // force and no error at all.
#ifdef RBDMK_TREE_EVAL_RED_DOUBLE
  // RED control (test-only build): deliberately evaluate atom 0 a second time,
  // so the audit above can be shown to FAIL when the invariant is broken. A
  // check that has never been seen to fail is not a check.
  const int nloop = n + 1;
#else
  const int nloop = n;
#endif

  if (vmode != 0) {
    // ------------------------------------------------------------------------
    // VECTORIZED head slice: leaf-grouped, atom-lane over chunks of
    // RBDMK_HEAD_LANES atoms, mode-broadcast (rbdmk_simd.h explains the shape).
    //
    // Still ONE loop over particles and still one visit per atom -- the loop is
    // over leaf groups and then over chunks WITHIN a group, and every atom
    // appears in exactly one chunk of exactly one group, which is what the audit
    // checks. What changes against the legacy path below:
    //  * atoms are visited in leaf order, so the 8 atoms of a chunk share one
    //    leaf and therefore ONE A_{l,s} block (this is what makes the atom-lane
    //    kernel possible at all), and the field's hash lookup drops to one per
    //    (leaf, level);
    //  * w0 is folded into A once per (leaf, level) instead of multiplying every
    //    (atom, mode) product by it;
    //  * a level's tail and head slices no longer alternate: for each chunk the
    //    tail runs per atom over all levels, then the head runs chunk-wise over
    //    all levels. pot[i] and force[3i..] are independent accumulators, so
    //    this is the same reassociation the whole extraction is built on.
    // ------------------------------------------------------------------------
    VecScratch& V = vs_;
    group_by_leaf(G, xw, prd, n);
#ifdef RBDMK_TREE_EVAL_RED_DOUBLE
    // Same RED as below: atom 0 gets a second visit, appended as its own
    // one-atom group so the grouped loop reproduces the broken invariant.
    V.order.push_back(0);
    V.gid.push_back(V.lid[0]);
    V.gstart.push_back(n + 1);
    force_groups_valid_ = false;    // RED mutates the otherwise reusable group table
#endif
    // The atom chunk is the HEAD kernel's lane count: 16 in the production FP32
    // build, 8 under -DRBDMK_HEAD_FP64_ORACLE. The TAIL evaluator is 8-lane FP64
    // in both, so it sweeps the chunk in LN/RBDMK_HEAD_LANES passes over the same
    // lane-transposed chain (the kernels take the chunk's lane stride). Widening
    // the chunk therefore changes nothing the tail computes -- each lane still
    // walks its own atom's chain, elementwise -- which is what makes the FP32
    // build's tail bit-identical to the oracle build's and the whole force
    // difference between the two attributable to the head.
    const int LN = (int) RBDMK_EVAL_CHUNK;
    if (do_tail) {
      // Same weight folding the head does, for the same reason: every tail
      // contribution is a plain multiple of w = a_level * (1/p) * pairFactor /
      // pi_pair, and the pi_pair <= 0 degenerate-draw guard (a `continue` in the
      // scalar loop) is exactly w = 0. Tabulated per (level, mode) once per call,
      // then folded into A once per (leaf, level).
      V.tw.assign((size_t) L * p, 0.0);
      V.tkx.assign((size_t) L * p, 0.0);
      V.tky.assign((size_t) L * p, 0.0);
      V.tkz.assign((size_t) L * p, 0.0);
      for (int l = 0; l < L; ++l) {
        const double scale = std::ldexp(1.0, l);
        for (int s = 0; s < p; ++s) {
          const NearMode& nm = batch[(size_t) s];
          const size_t k = (size_t) l * p + s;
          V.tkx[k] = scale * kx0[(size_t) s];
          V.tky[k] = scale * ky0[(size_t) s];
          V.tkz[k] = scale * kz0[(size_t) s];
          if (nm.pi_pair <= 0.0) continue;
          const bool is_zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
          V.tw[k] = a_level(nm.a0, l) * invp * (is_zero ? 1.0 : 2.0) / nm.pi_pair;
        }
      }
      V.tphb.assign((size_t) p, 0.0f);
      V.tcs.assign((size_t) p, 0.0f);
      V.tsn.assign((size_t) p, 0.0f);
      V.t8r.assign((size_t) p * LN, 0.0f);
      V.t8i.assign((size_t) p * LN, 0.0f);
      V.tAwr.assign((size_t) L * p, 0.0);
      V.tAwi.assign((size_t) L * p, 0.0);
      V.tpres.assign((size_t) L, 0);
    }
    if (do_head) {
      if (!reuse) rbdmk_head_plan(hbatch, alo, ntz, V.mix, V.miy, V.miz, V.runs);
      if (head_runs) {
        // With cache reuse disabled, weights and ordinary scratch still follow
        // their original path. Only this independently enabled run plan is kept.
        if (!reuse) prepare_head_cache(hbatch, L);
        prepare_head_eval_runs();
      }
      V.txr8.assign((size_t) ntx * LN, (HS) 0);
      V.txi8.assign((size_t) ntx * LN, (HS) 0);
      V.tyr8.assign((size_t) nty * LN, (HS) 0);
      V.tyi8.assign((size_t) nty * LN, (HS) 0);
      V.tzr8.assign((size_t) ntz * LN, (HS) 0);
      V.tzi8.assign((size_t) ntz * LN, (HS) 0);
      V.Awr.assign((size_t) L * ph, (HS) 0);
      V.Awi.assign((size_t) L * ph, (HS) 0);
      V.dre.assign((size_t) ntmax, 0.0);
      V.dim.assign((size_t) ntmax, 0.0);
      V.apres.assign((size_t) L, 0);
    }
    const std::vector<int>& mix = reuse ? head_plan_.mix : V.mix;
    const std::vector<int>& miy = reuse ? head_plan_.miy : V.miy;
    const std::vector<int>& miz = reuse ? head_plan_.miz : V.miz;
    // Two output sets, because the two channels' kernels are at different
    // precisions by design: the tail's target algebra is FP64 (its FP32 chain
    // widens in register) and the head's is FP32 end to end.
    double pav[RBDMK_EVAL_CHUNK], fxv[RBDMK_EVAL_CHUNK], fyv[RBDMK_EVAL_CHUNK],
        fzv[RBDMK_EVAL_CHUNK];
    HS hpv[RBDMK_EVAL_CHUNK], hfx[RBDMK_EVAL_CHUNK], hfy[RBDMK_EVAL_CHUNK], hfz[RBDMK_EVAL_CHUNK];

#if defined(RBDMK_LEAF_BLAS) && defined(RBDMK_HAVE_AVX512_TARGET) && !defined(RBDMK_HEAD_FP64_ORACLE)
    constexpr int target_width = 32;
    static const bool use_target_panel = [] {
      const char* value = std::getenv("RBDMK_LEAF_EVAL");
      return value && std::strcmp(value, "1") == 0;
    }();
    bool batched = use_target_panel && vmode >= 2 && reuse && head_runs && do_head && do_tail;
    int tl[3] = {}, th[3] = {}, lo[3] = {}, hi[3] = {};
    if (batched)
      batched = rbdmk_mode_index_range(dkappa0, batch, tl, th);
    for (int j = 0; j < 3; ++j) {
      lo[j] = std::min(alo[j], tl[j]);
      hi[j] = std::max(ahi[j], th[j]);
      if (double(hi[j]) - lo[j] + 1 > 4. * (double(ph) + p))
        batched = false;
    }
    const int nr = int(head_plan_.eval_runs.size());
    const int az = std::max(-alo[2], ahi[2]);
    // Avoid constructing dense ranges for a few widely separated mode indices.
    if (double(nr) * (1. + 2. * az) > 3. * ph)
      batched = false;
    std::vector<std::array<int, 3>> tslots;
    std::optional<LeafEvalPhases> phases;
    std::optional<LeafEvalPanel> panel;
    std::array<float, 4 * target_width> hout;
    std::array<double, 4 * target_width> tout;
    if (batched) {
      phases.emplace(target_width, lo, hi);
      panel.emplace(target_width, az, nr, L);
      tslots.reserve(batch.size());
      for (const auto& nm : batch)
        tslots.push_back({nm.m[0] - lo[0], nm.m[1] - lo[1], nm.m[2] - lo[2]});
    }
#endif
    const int ngrp = (int) V.gid.size();
    for (int g = 0; g < ngrp; ++g) {
      const long long id = V.gid[(size_t) g];
      const int kbeg = V.gstart[(size_t) g], kend = V.gstart[(size_t) g + 1];

      // Per (leaf, level) tail prep: A present? and A with the weight folded in.
      if (do_tail) {
        for (int l = 0; l < L; ++l) {
          const std::complex<float>* A = Jtail->find(id, l);
          V.tpres[(size_t) l] = A ? 1 : 0;
          // NOT SILENT HERE EITHER [C2, 2026-08-13]. The legacy scalar path below
          // increments last_missing_ on exactly this condition, and until today
          // this path did not -- so the caller's abort at rbdmk.cpp:2246 was dead
          // in every DEFAULT build, because the default vmode is 2 and this branch
          // returns at the bottom of the block. The two halves were written on
          // branches neither of which was an ancestor of the other (b3bdb09 added
          // the counter, 5155c3a added this loop) and met at merge 6352c04 with
          // nobody re-deriving one against the other; Task 6's firing evidence
          // predates that merge, so the RED matrix row for it cannot have fired on
          // the merged source.
          //
          // THE UNIT IS (atom, level, channel) LOOKUPS, WHICH IS WHY THIS IS NOT
          // `++`. The scalar path looks A up once per ATOM per level; this path
          // looks it up once per LEAF GROUP per level and then serves every atom
          // in the group from it. `kend - kbeg` is that group's atom count, so the
          // two paths report the SAME NUMBER for the same fault and the caller's
          // message ("{} (atom, level, channel) lookups out of this rank's {}
          // owned atoms") stays true for both.
          if (!A) last_missing_ += (long long) (kend - kbeg);
          if (!A) continue;
          const double* w = &V.tw[(size_t) l * p];
          double* awr = &V.tAwr[(size_t) l * p];
          double* awi = &V.tAwi[(size_t) l * p];
          for (int s = 0; s < p; ++s) {
            awr[s] = w[s] * (double) A[s].real();
            awi[s] = w[s] * (double) A[s].imag();
          }
        }
      }

      // Per (leaf, level) head prep: A present? and A with w0 folded in. Both
      // operands are already at HS -- w0 was narrowed once at its tabulation and
      // A is the channel's stored dtype -- so this is one HS multiply per (leaf,
      // level, mode) and introduces no second narrowing.
      if (do_head) {
        for (int l = 0; l < L; ++l) {
          const std::complex<HS>* A = Jhead->find(id, l);
          V.apres[(size_t) l] = A ? 1 : 0;
          if (!A) last_missing_ += (long long) (kend - kbeg);   // see the tail slice above
          if (!A) continue;
          const HS* w0 = &w0h[(size_t) l * ph];
          HS* awr = &V.Awr[(size_t) l * ph];
          HS* awi = &V.Awi[(size_t) l * ph];
          for (int s = 0; s < ph; ++s) {
            awr[s] = w0[s] * A[s].real();
            awi[s] = w0[s] * A[s].imag();
          }
        }
      }

#if defined(RBDMK_LEAF_BLAS) && defined(RBDMK_HAVE_AVX512_TARGET) && !defined(RBDMK_HEAD_FP64_ORACLE)
      if (batched) {
        const int b = target_width;
        for (int l = 0; l < L; ++l)
          if (V.apres[l])
            panel->pack(l, nr, head_plan_.eval_runs.data(), miz.data(), alo[2],
                        V.Awr.data() + size_t(l) * ph, V.Awi.data() + size_t(l) * ph);
        for (int k = kbeg; k < kend; k += b) {
          const int nlive = std::min(b, kend - k);
          const int* order = V.order.data() + k;
          last_visits_ += nlive;
#ifdef RBDMK_TREE_EVAL_AUDIT
          for (int a = 0; a < nlive; ++a)
            ++audit_.hits[order[a]];
#endif
          for (int l = 0; l < L; ++l) {
            phases->fill(l, dkappa0, xw, order, nlive);
            const size_t h = size_t(l) * ph, t = size_t(l) * p;
            if (V.tpres[l]) {
              leaf_eval_tail(*phases, nlive, tslots, V.tAwr.data() + t, V.tAwi.data() + t,
                             V.tkx.data() + t, V.tky.data() + t, V.tkz.data() + t, tout.data());
#ifdef RBDMK_TREE_EVAL_AUDIT
              audit_.contrib[2 * l] += nlive;
#endif
            } else
              std::fill(tout.begin(), tout.end(), 0.);
            if (V.apres[l]) {
              panel->head(l, *phases, nlive, std::ldexp(dkappa0, l), nr,
                          head_plan_.eval_runs.data(), alo, khx.data() + h, khy.data() + h,
                          hout.data());
              ++reuse_stats_.head_run_eval_calls;
#ifdef RBDMK_TREE_EVAL_AUDIT
              audit_.contrib[2 * l + 1] += nlive;
#endif
            } else
              std::fill(hout.begin(), hout.end(), 0.f);
            for (int a = 0; a < nlive; ++a) {
              const int i = order[a];
              pot[i] += tout[a] + hout[a];
              for (int j = 0; j < 3; ++j)
                force[3 * size_t(i) + j] += q[i] * (tout[(j + 1) * b + a] + hout[(j + 1) * b + a]);
            }
          }
        }
        continue;
      }
#endif
      for (int k0 = kbeg; k0 < kend; k0 += LN) {
        const int nl = std::min(LN, kend - k0);

        // ---- per atom: the visit, and the tail phase chain, LANE-TRANSPOSED ----
        // t8r/t8i[s*LN + lane] holds the chunk's level-0 phases. Building it per
        // atom (one dot/wrap + one rbdmk_sincos_f, exactly as the scalar path
        // does) and then advancing the WHOLE chunk's chain one level at a time is
        // what lets the tail's mode loop vectorize over atoms. Advancing the
        // chunk instead of the atom is not an approximation: the square-and-
        // renormalize is elementwise, so lane `kk` of the transposed array walks
        // exactly the same sequence of values atom kk's own chain would.
        for (int kk = 0; kk < nl; ++kk) {
          const int i = V.order[(size_t) (k0 + kk)];
          ++last_visits_;
#ifdef RBDMK_TREE_EVAL_AUDIT
          ++audit_.hits[(size_t) i];
#endif
          if (!do_tail) continue;
          const double* xp = &xw[3 * (size_t) i];
#ifdef RBDMK_HAVE_AVX512_TARGET
          if (vmode >= 2)
            rbdmk_dotwrap_f_avx512(kx0.data(), ky0.data(), kz0.data(), xp[0], xp[1], xp[2], p,
                                   V.tphb.data());
          else
#endif
            rbdmk_dotwrap_f_scalar(kx0.data(), ky0.data(), kz0.data(), xp[0], xp[1], xp[2], p,
                                   V.tphb.data());
          rbdmk_sincos_f(V.tphb.data(), V.tcs.data(), V.tsn.data(), p);
          for (int s = 0; s < p; ++s) {
            V.t8r[(size_t) s * LN + kk] = V.tcs[(size_t) s];
            V.t8i[(size_t) s * LN + kk] = V.tsn[(size_t) s];
          }
        }
        // A short chunk's unused lanes must be zero, so their (discarded)
        // contribution is exactly zero rather than the previous chunk's phases.
        if (do_tail && nl < LN)
          for (int s = 0; s < p; ++s)
            for (int kk = nl; kk < LN; ++kk) {
              V.t8r[(size_t) s * LN + kk] = 0.0f;
              V.t8i[(size_t) s * LN + kk] = 0.0f;
            }

        // ---- tail slice, chunk-wise ----
        if (do_tail) {
          for (int l = 0; l < L; ++l) {
            if (V.tpres[(size_t) l]) {
              const double* awr = &V.tAwr[(size_t) l * p];
              const double* awi = &V.tAwi[(size_t) l * p];
              const double* kxl = &V.tkx[(size_t) l * p];
              const double* kyl = &V.tky[(size_t) l * p];
              const double* kzl = &V.tkz[(size_t) l * p];
              // One 8-lane FP64 pass per RBDMK_HEAD_LANES atoms of the chunk.
              // `off >= nl` sub-blocks hold only unused (zeroed) lanes, whose
              // contribution is exactly 0 and whose outputs nobody reads, so
              // stopping there is a saving and not a behaviour change.
              for (int off = 0; off < LN && off < nl; off += (int) RBDMK_HEAD_LANES) {
#ifdef RBDMK_HAVE_AVX512_TARGET
                if (vmode >= 2) {
                  rbdmk_tail_eval_chunk_avx512(p, V.t8r.data() + off, V.t8i.data() + off, LN, awr,
                                               awi, kxl, kyl, kzl, pav + off, fxv + off, fyv + off,
                                               fzv + off);
                } else
#endif
                {
                  rbdmk_tail_eval_chunk_scalar(p, V.t8r.data() + off, V.t8i.data() + off, LN, awr,
                                               awi, kxl, kyl, kzl, pav + off, fxv + off, fyv + off,
                                               fzv + off);
                }
              }
              for (int kk = 0; kk < nl; ++kk) {
                const int i = V.order[(size_t) (k0 + kk)];
                const double qi = q[i];
                pot[i] += pav[kk];
                force[3 * (size_t) i + 0] += qi * fxv[kk];
                force[3 * (size_t) i + 1] += qi * fyv[kk];
                force[3 * (size_t) i + 2] += qi * fzv[kk];
              }
#ifdef RBDMK_TREE_EVAL_AUDIT
              audit_.contrib[(size_t) (2 * l)] += nl;
#endif
            }
            // Scalar in every mode: see rbdmk_simd.h. The whole chunk's chain
            // advances in one call, so this is p*LANES elements per (chunk,
            // level), i.e. exactly the p per (atom, level) the scalar path paid.
            if (l < L - 1) rbdmk_square_renorm_soa_scalar(V.t8r.data(), V.t8i.data(), p * LN);
          }
        }

        // ---- head slice, chunk-wise ----
        if (!do_head) continue;
        // A short final chunk leaves lanes [nl, LN) unwritten below; zero the
        // tables so those lanes evaluate to t = 0 and contribute exactly 0
        // rather than carrying the previous chunk's phases (harmless, since
        // they are discarded, but "harmless because nobody reads it" is not a
        // property worth relying on).
        if (nl < LN) {
          std::fill(V.txr8.begin(), V.txr8.end(), (HS) 0);
          std::fill(V.txi8.begin(), V.txi8.end(), (HS) 0);
          std::fill(V.tyr8.begin(), V.tyr8.end(), (HS) 0);
          std::fill(V.tyi8.begin(), V.tyi8.end(), (HS) 0);
          std::fill(V.tzr8.begin(), V.tzr8.end(), (HS) 0);
          std::fill(V.tzi8.begin(), V.tzi8.end(), (HS) 0);
        }
        for (int l = 0; l < L; ++l) {
          if (!V.apres[(size_t) l]) continue;
          const double kb = std::ldexp(1.0, l) * dkappa0;
#if defined(RBDMK_HAVE_AVX512_TARGET) && !defined(RBDMK_HEAD_FP64_ORACLE)
          if (vector_power && vmode >= 2) {
            const int* order = V.order.data() + k0;
            rbdmk_head_power_axis(kb, xw, order, nl, 0, alo[0], ahi[0], V.txr8.data(), V.txi8.data());
            rbdmk_head_power_axis(kb, xw, order, nl, 1, alo[1], ahi[1], V.tyr8.data(), V.tyi8.data());
            rbdmk_head_power_axis(kb, xw, order, nl, 2, alo[2], ahi[2], V.tzr8.data(), V.tzi8.data());
          } else
#endif
          for (int kk = 0; kk < nl; ++kk) {
            // The phase argument kb*x and the whole table recurrence are DOUBLE;
            // rbdmk_pow_table_to narrows once into the lane-transposed FP32 table.
            const double* xp = &xw[3 * (size_t) V.order[(size_t) (k0 + kk)]];
            rbdmk_pow_table_to(kb * xp[0], alo[0], ahi[0], V.txr8.data() + kk, V.txi8.data() + kk,
                               LN, V.dre.data(), V.dim.data());
            rbdmk_pow_table_to(kb * xp[1], alo[1], ahi[1], V.tyr8.data() + kk, V.tyi8.data() + kk,
                               LN, V.dre.data(), V.dim.data());
            rbdmk_pow_table_to(kb * xp[2], alo[2], ahi[2], V.tzr8.data() + kk, V.tzi8.data() + kk,
                               LN, V.dre.data(), V.dim.data());
          }
          const HS* awr = &V.Awr[(size_t) l * ph];
          const HS* awi = &V.Awi[(size_t) l * ph];
          const HS* kxl = &khx[(size_t) l * ph];
          const HS* kyl = &khy[(size_t) l * ph];
          const HS* kzl = &khz[(size_t) l * ph];
#ifdef RBDMK_HAVE_AVX512_TARGET
          if (vmode >= 2) {
#ifndef RBDMK_HEAD_FP64_ORACLE
            if (head_runs && contract_z)
              rbdmk_head_contract_z((int) head_plan_.eval_runs.size(), head_plan_.eval_runs.data(),
                                    miz.data(), V.txr8.data(), V.txi8.data(), V.tyr8.data(),
                                    V.tyi8.data(), V.tzr8.data(), V.tzi8.data(), awr, awi,
                                    kxl, kyl, kzl, hpv, hfx, hfy, hfz);
            else
#endif
            if (head_runs)
              rbdmk_head_eval_runs_avx512((int) head_plan_.eval_runs.size(),
                                           head_plan_.eval_runs.data(), miz.data(),
                                           V.txr8.data(), V.txi8.data(), V.tyr8.data(),
                                           V.tyi8.data(), V.tzr8.data(), V.tzi8.data(), awr, awi,
                                           kxl, kyl, kzl, hpv, hfx, hfy, hfz);
            else
              rbdmk_head_eval_chunk_avx512(ph, mix.data(), miy.data(), miz.data(),
                                           V.txr8.data(), V.txi8.data(), V.tyr8.data(),
                                           V.tyi8.data(), V.tzr8.data(), V.tzi8.data(), awr, awi,
                                           kxl, kyl, kzl, hpv, hfx, hfy, hfz);
          } else
#endif
          {
            if (head_runs)
              rbdmk_head_eval_runs_scalar((int) head_plan_.eval_runs.size(),
                                           head_plan_.eval_runs.data(), miz.data(),
                                           V.txr8.data(), V.txi8.data(), V.tyr8.data(),
                                           V.tyi8.data(), V.tzr8.data(), V.tzi8.data(), awr, awi,
                                           kxl, kyl, kzl, hpv, hfx, hfy, hfz);
            else
              rbdmk_head_eval_chunk_scalar(ph, mix.data(), miy.data(), miz.data(),
                                           V.txr8.data(), V.txi8.data(), V.tyr8.data(),
                                           V.tyi8.data(), V.tzr8.data(), V.tzi8.data(), awr, awi,
                                           kxl, kyl, kzl, hpv, hfx, hfy, hfz);
          }
          if (head_runs) ++reuse_stats_.head_run_eval_calls;
          for (int kk = 0; kk < nl; ++kk) {
            const int i = V.order[(size_t) (k0 + kk)];
            const double qi = q[i];
            // pot/force are LAMMPS's own FP64 accumulators shared with the tail
            // and the far field -- not channel data -- so the HS result widens
            // here. This is a widening, never a narrowing.
            pot[i] += (double) hpv[kk];
            force[3 * (size_t) i + 0] += qi * (double) hfx[kk];
            force[3 * (size_t) i + 1] += qi * (double) hfy[kk];
            force[3 * (size_t) i + 2] += qi * (double) hfz[kk];
          }
#ifdef RBDMK_TREE_EVAL_AUDIT
          audit_.contrib[(size_t) (2 * l + 1)] += nl;
#endif
        }
      }
    }
    return;
  }

  // ---- LEGACY SCALAR PATH (the oracle; do not "optimise" this) --------------
  for (int ii = 0; ii < nloop; ++ii) {
    const int i = (ii < n) ? ii : 0;
    const double* xp = &xw[3 * (size_t) i];
    const long id = rbdmk_leaf_of(G, xp, prd);
    const double qi = q[i];
    ++last_visits_;
#ifdef RBDMK_TREE_EVAL_AUDIT
    ++audit_.hits[(size_t) i];
#endif

    if (do_tail) {
      for (int s = 0; s < p; ++s)
        phb[s] = rbdmk_wrap_to_f(kx0[s] * xp[0] + ky0[s] * xp[1] + kz0[s] * xp[2]);
      rbdmk_sincos_f(phb.data(), csb.data(), snb.data(), p);
      for (int s = 0; s < p; ++s) t[s] = std::complex<float>(csb[s], snb[s]);
    }

    for (int l = 0; l < L; ++l) {
      const double scale = std::ldexp(1.0, l);    // 2^l, for the force's kappa_l

      // ---- tail slice: accumulate:1109-1131, verbatim ----
      if (do_tail) {
        const std::complex<float>* A = Jtail->find(id, l);
        // NOT SILENT [Task 6]: an absent block means this atom's leaf never came
        // back from the scatter, and the atom's near field is then short by this
        // whole level. Skipping it is right (there is nothing to add); saying
        // nothing about it is what made the caller's routing guard decorative.
        if (!A) ++last_missing_;
        if (A) {
          for (int s = 0; s < p; ++s) {
            const NearMode& nm = batch[s];
            if (nm.pi_pair <= 0.0) continue;    // guard: skip degenerate draw
            const double al = a_level(nm.a0, l);
            const std::complex<double> tA(
                (double) t[s].real() * A[s].real() - (double) t[s].imag() * A[s].imag(),
                (double) t[s].real() * A[s].imag() + (double) t[s].imag() * A[s].real());
            const std::complex<double> Z = al * tA;

            const bool is_zero = (nm.m[0] == 0 && nm.m[1] == 0 && nm.m[2] == 0);
            const double pairFactor = is_zero ? 1.0 : 2.0;
            const double factor = invp * pairFactor / nm.pi_pair;

            pot[i] += factor * Z.real();

            const double coeff = qi * factor * Z.imag();
            force[3 * (size_t) i + 0] += coeff * scale * kx0[s];
            force[3 * (size_t) i + 1] += coeff * scale * ky0[s];
            force[3 * (size_t) i + 2] += coeff * scale * kz0[s];
          }
#ifdef RBDMK_TREE_EVAL_AUDIT
          ++audit_.contrib[(size_t) (2 * l)];
#endif
        }
      }

      // ---- head slice: eval_level_fast:867-917, verbatim per mode ----
      if (do_head) {
        const std::complex<HS>* A = Jhead->find(id, l);
        if (!A) ++last_missing_;    // see the tail slice above
        if (A) {
          // At HS, like the vectorized slice above, for the reason inject_head's
          // legacy path states: modes 0/1/2 must differ only in arithmetic ORDER
          // so that the build (default vs -DRBDMK_HEAD_FP64_ORACLE) is the only
          // thing that changes precision. The phase tables are still built by the
          // double recurrence and narrowed once.
          const double kb = scale * dkappa0;
          rbdmk_pow_table_to(kb * xp[0], alo[0], ahi[0], txr.data(), txi.data(), 1, hdre.data(),
                             hdim.data());
          rbdmk_pow_table_to(kb * xp[1], alo[1], ahi[1], tyr.data(), tyi.data(), 1, hdre.data(),
                             hdim.data());
          rbdmk_pow_table_to(kb * xp[2], alo[2], ahi[2], tzr.data(), tzi.data(), 1, hdre.data(),
                             hdim.data());
          const HS* w0 = &w0h[(size_t) l * ph];
          const HS* kxl = &khx[(size_t) l * ph];
          const HS* kyl = &khy[(size_t) l * ph];
          const HS* kzl = &khz[(size_t) l * ph];
          HS pacc = (HS) 0, fx = (HS) 0, fy = (HS) 0, fz = (HS) 0;
          for (int s = 0; s < ph; ++s) {
            const NearMode& nm = hbatch[s];
            const HS xr = txr[nm.m[0] - alo[0]], xim = txi[nm.m[0] - alo[0]];
            const HS yr = tyr[nm.m[1] - alo[1]], yim = tyi[nm.m[1] - alo[1]];
            const HS wr = xr * yr - xim * yim;
            const HS wi = xr * yim + xim * yr;
            const HS zr = tzr[nm.m[2] - alo[2]], zi = tzi[nm.m[2] - alo[2]];
            const HS tr = wr * zr - wi * zi;    // t_{i,s} = exp(+i kappa_l . x_i)
            const HS ti = wr * zi + wi * zr;
            const HS Zr = tr * A[s].real() - ti * A[s].imag();    // a_level folded in w0
            const HS Zi = tr * A[s].imag() + ti * A[s].real();
            pacc += w0[s] * Zr;
            const HS cf = w0[s] * Zi;
            fx += cf * kxl[s];
            fy += cf * kyl[s];
            fz += cf * kzl[s];
          }
          pot[i] += (double) pacc;
          force[3 * (size_t) i + 0] += qi * (double) fx;
          force[3 * (size_t) i + 1] += qi * (double) fy;
          force[3 * (size_t) i + 2] += qi * (double) fz;
#ifdef RBDMK_TREE_EVAL_AUDIT
          ++audit_.contrib[(size_t) (2 * l + 1)];
#endif
        }
      }

      // Advance the tail phase to level l+1 (skipped after the last level).
      if (do_tail && l < L - 1) rbdmk_square_renorm(t.data(), p);
    }
  }
}

}    // namespace LAMMPS_NS
