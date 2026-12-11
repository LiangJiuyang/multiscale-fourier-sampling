#ifndef LMP_RBDMK_GRID_H
#define LMP_RBDMK_GRID_H
// Exact per-box FFT evaluation of one RBDMK near-field level (spec
// rbdmk_benchmark/specs/2026-10-08-hybrid-dmk-design.md, Phase 1). LAMMPS-free.
//
// Extracted from the validated prototype test/rbdmk/bench_fftbox.cpp (spike/fftbox), which
// stays as the A/B reference; read its header comment for the math. This file holds:
//   VecT, rbdmk_vload/_vstore/_hsum  GCC vector-extension helpers for the stencil loops
//   RbdmkESKernel                 exponential-of-semicircle spreading kernel (FINUFFT's ES)
//   rbdmk_next_smooth             FFT-friendly grid size
//   RbdmkGridGeom                 one near level's box grid geometry
//   RbdmkGridLevel<TF,T>          the per-box pipeline (spread -> r2c -> deconvolve -> colleague
//                                 twist -> weight -> c2r -> interpolate) for one near level
//
// FFTW: the planner is NOT thread-safe; plans are created in RbdmkGridLevel::setup and destroyed
// in its destructor, and the production build is MPI-only (one thread per rank). <float,float>
// uses fftwf_* and REQUIRES libfftw3f with -DRBDMK_HAVE_FFTW3F (cmake KSPACE adds both when
// FFTW3F is found, and fails the configure otherwise): there is no double-FFT fallback (ruling I7).
//
// Included ONLY by rbdmk.cpp, rbdmk_grid.cpp and tests -- never from rbdmk.h, which reaches core
// LAMMPS TUs through style_kspace.h (final review, Important 1).
// Errors: every fatal condition throws std::runtime_error("rbdmk grid: ..."); no std::abort.
#include <fftw3.h>

#include <cmath>
#include <complex>
#include <cstring>
#include <type_traits>
#include <vector>
namespace LAMMPS_NS {
struct RbdmkTree;
struct RbdmkNear;

// GCC vector extensions: a WP-lane row as ONE value, so the stencil loops are vector code by
// construction (the plain padded loops were measured to come out as scalar vaddss chains).
template <typename TT, int WP> struct VecT {
  typedef TT type __attribute__((vector_size(sizeof(TT) * WP)));
};
template <typename V> inline V rbdmk_vload(const void* p) { V v; std::memcpy(&v, p, sizeof(V)); return v; }
template <typename V> inline void rbdmk_vstore(void* p, const V& v) { std::memcpy(p, &v, sizeof(V)); }
template <typename TT, typename V, int WP> inline TT rbdmk_hsum(const V& v) {
  TT s = 0;
  for (int j = 0; j < WP; ++j) s += v[j];
  return s;
}

// smallest even 2^a 3^b 5^c 7^d >= n
int rbdmk_next_smooth(int n);

// Exponential of semicircle (grid units):
//   phi(z) = exp(beta (sqrt(1 - (2z/w)^2) - 1)),  |z| < w/2,
//   beta   = 0.97 * pi * (1 - 1/(2 sigma)) * w    (FINUFFT's choice for sigma != 2),
// evaluated by a per-interval Horner polynomial fitted in init() (fit_err / fit_err_d report
// the max error of value and derivative relative to phi(0) = 1 / max|phi'|).
struct RbdmkESKernel {
  int w = 0;            // width in grid points, 2 <= w <= 16
  double beta = 0.0;
  int deg = 0;          // Horner degree per interval
  // coef[k*w + j]: interval j covers z in [-w/2 + j, -w/2 + j + 1); local variable
  // s = 2*(frac) - 1 in [-1,1]; value = sum_k coef[k*w+j] s^k.
  std::vector<double> coef;
  double fit_err = 0.0, fit_err_d = 0.0;

  void init(int w, double sigma);

  double exact(double z) const;
  double exact_d(double z) const;    // d/dz

  // Continuous FT in grid units: phihat(k) = int phi(z) e^{-2 pi i k z / n} dz (real, even).
  // Substitution z = (w/2) sin(theta) makes the integrand smooth; composite Simpson.
  double ft(int k, int n) const;

  // ---- SIMD form: coefficients zero-padded to WP lanes (WP = 8 or 16), so the per-lane
  // Horner and every stencil row run a compile-time trip count the compiler vectorizes;
  // lanes j >= w carry phi = 0 and contribute nothing. Evaluated in the working precision TT.
  // A WP-lane table with WP < w must never be used: callers pick WP = (w <= 8) ? 8 : 16.
  std::vector<float> cpf8, cpf16;
  std::vector<double> cpd8, cpd16;
  void build_pad();
  template <int WP> const float* cp(float*) const { return WP == 8 ? cpf8.data() : cpf16.data(); }
  template <int WP> const double* cp(double*) const { return WP == 8 ? cpd8.data() : cpd16.data(); }

  // Kernel values at the w grid points i0 + j (j = 0..w-1) for a point at grid coordinate u,
  // i0 = ceil(u - w/2):  out[j] = phi(i0 + j - u).  z_j = i0 + j - u lies in interval j.
  template <int WP, typename TT>
  inline typename VecT<TT, WP>::type eval_pad(double u, int& i0) const {
    typedef typename VecT<TT, WP>::type V;
    i0 = (int) std::ceil(u - 0.5 * w);
    const TT s = (TT) (2.0 * (i0 - u + 0.5 * w) - 1.0);
    const TT* c = cp<WP>((TT*) nullptr);
    // Horner in <= 64-byte chunks (wider generic vectors lower badly).
    constexpr int CW = (sizeof(TT) * WP > 64) ? (int) (64 / sizeof(TT)) : WP;
    typedef typename VecT<TT, CW>::type VC;
    V out;
    for (int k = 0; k < WP / CW; ++k) {
      VC v = rbdmk_vload<VC>(c + (size_t) deg * WP + k * CW);
      for (int a = deg - 1; a >= 0; --a) v = v * s + rbdmk_vload<VC>(c + (size_t) a * WP + k * CW);
      std::memcpy((TT*) &out + k * CW, &v, sizeof(VC));
    }
    return out;
  }
  // Values and z-derivatives (d/dz of phi at z = i0 + j - u).
  template <int WP, typename TT>
  inline void eval_pad_d(double u, int& i0, typename VecT<TT, WP>::type& v,
                         typename VecT<TT, WP>::type& dv) const {
    i0 = (int) std::ceil(u - 0.5 * w);
    const TT s = (TT) (2.0 * (i0 - u + 0.5 * w) - 1.0);
    const TT* c = cp<WP>((TT*) nullptr);
    constexpr int CW = (sizeof(TT) * WP > 64) ? (int) (64 / sizeof(TT)) : WP;
    typedef typename VecT<TT, CW>::type VC;
    for (int k = 0; k < WP / CW; ++k) {
      VC vv = rbdmk_vload<VC>(c + (size_t) deg * WP + k * CW);
      VC dd = vv * (TT) 0;
      for (int a = deg - 1; a >= 0; --a) {
        dd = dd * s + vv;
        vv = vv * s + rbdmk_vload<VC>(c + (size_t) a * WP + k * CW);
      }
      dd = dd * (TT) 2;
      std::memcpy((TT*) &v + k * CW, &vv, sizeof(VC));
      std::memcpy((TT*) &dv + k * CW, &dd, sizeof(VC));
    }
  }
};

// One near level's box grid geometry. Every plane wave kappa_{l,m} = 2^l dkappa0 m is
// P_l-periodic with P_l = 2 pi / (2^l dkappa0) (= 3 h_l * nf / (3c/pi), ~3.29 h_l at eps 1e-3);
// a box's coefficients for |m_d| <= r are the type-1 NUFFT of its atoms wrapped onto an
// n-point P_l-periodic grid per axis (spacing hg = P_l / n).
struct RbdmkGridGeom {
  int l = 0;
  int nint[3] = {0, 0, 0};    // interior boxes per axis: nroot[d] * 2^l
  int nbox = 0;               // nint[0]*nint[1]*nint[2]
  double h = 0, P = 0, hg = 0;    // box width h_l, mode-lattice period P_l, grid spacing P_l/n
  int n = 0, r = 0;           // grid points per axis, mode radius (near.radius)

  // n = rbdmk_next_smooth(ceil(sigma_req (2r+1))), raised (w > 0) to the smallest smooth n with
  // nloc_for(n, w) <= n (ruling Final-2); sigma_out = n / (2r+1) (the actual oversampling, which
  // RbdmkESKernel::init must be given). w = 0: no local-block constraint (geometry-only callers).
  // Throws std::runtime_error if n < 2r+2 or the geometry is invalid.
  void init(const RbdmkTree& T, const RbdmkNear& near, int l, double sigma_req, double& sigma_out,
            int w = 0);
  // Local block of one box for a width-w kernel on an nn-point period: ceil(h nn / P) + w + 4.
  int nloc_for(int nn, int w) const;
  // Interior box id, row-major x-outermost like RbdmkTree; b3 = interior box coordinates.
  // TOLERANT rule (controller ruling after Task 3): per axis b = floor(x/h), and b == nint (x ==
  // box[d], or x just below it rounding up) wraps to b = 0 with bit d set in *wrapmask -- the atom
  // then belongs to box 0 at x - box[d]. Returns -1 only for x < 0 or x > box[d] (unwrapped input);
  // RbdmkGridLevel::bin throws on -1, naming the atom.
  int box_of(const RbdmkTree& T, const double x[3], int b3[3], int* wrapmask = nullptr) const;
  // First (unwrapped, global) grid index of interior box bcoord's local block along one axis,
  // for a spreading kernel of width w: floor(bcoord*h/hg) - w/2 - 1 (prototype's origin()).
  int origin(int bcoord, int w) const;
};

// Stage timers of RbdmkGridLevel (the prototype's; stage_seconds(S_...)).
struct RbdmkGridStages {
  enum Stage { S_BIN, S_SPREAD, S_FWD, S_DECONV, S_TWIST, S_FILL, S_INV, S_INTERP, S_NSTAGE };
  static const char* name(int s);
};

// Exact evaluation of ONE near level l over its FULL mode set M_D+ (what eval_level_fast computes
// with the full half set and pi_pair = 1/|M_D+|), per interior box b:
//   forward:  Phi_m(b) = sum_{j in b} q_j e^{-i kappa_{l,m}.x_j}, |m_d| <= r, as the type-1 NUFFT
//             of b's atoms on the P_l-periodic n^3 grid (ES spread into a local block, wrap-add,
//             r2c, divide by the kernel FT) -- stored for the r2c hemisphere m_z >= 0;
//   aggregate: A_m(B) = sum over the 27 periodic colleagues S of B of Phi_m(S), an image colleague
//             entering through the twist e^{-i kappa.L nvec};
//   backward: pot_i = sum_{full set} a_{l,m} e^{+i kappa.x_i} A_m(B) by the type-2 NUFFT (weight,
//             deconvolve, ONE c2r, interpolate pot with phi and grad with phi' -- the "D" variant),
//             F_i = -q_i grad pot_i.
// Absolute coordinates are the phase reference (every plane wave is P_l-periodic), so the only
// translation phases are the image twists. TF: spread grid + r2c precision; T: everything from the
// deconvolved coefficients on. Instantiated for <float,float> (production) and <double,double>
// (oracle) only.
template <typename TF, typename T>
class RbdmkGridLevel : public RbdmkGridStages {
#ifndef RBDMK_HAVE_FFTW3F
  static_assert(!std::is_same<TF, float>::value && !std::is_same<T, float>::value,
                "RbdmkGridLevel<float,...> needs single-precision FFTW: link libfftw3f and define "
                "RBDMK_HAVE_FFTW3F (cmake KSPACE does both when FFTW3F is found; module load fftw/3.3.10)");
#endif
  static_assert(std::is_same<TF, float>::value || std::is_same<TF, double>::value, "TF: float or double");
  static_assert(std::is_same<T, float>::value || std::is_same<T, double>::value, "T: float or double");
  typedef typename std::conditional<std::is_same<TF, float>::value, fftwf_plan, fftw_plan>::type PlanF;
  typedef typename std::conditional<std::is_same<T, float>::value, fftwf_plan, fftw_plan>::type PlanB;

 public:
  typedef std::complex<T> C;
  RbdmkGridLevel() = default;
  ~RbdmkGridLevel();
  RbdmkGridLevel(const RbdmkGridLevel&) = delete;
  RbdmkGridLevel& operator=(const RbdmkGridLevel&) = delete;

  // Geometry (RbdmkGridGeom), ES kernel of width w at the actual oversampling n/(2r+1), per-mode
  // tables (deconvolution, a_{l,m}, r2c index, image twists, half()-order map) and FFTW plans.
  // n is chosen so the local block (ceil(h/hg) + w + 4 points) never exceeds the n-point period;
  // throws std::runtime_error on w outside [2,16], l outside [0,L), or an FFTW failure. The FFTW
  // planner is not thread-safe: call setup from one thread. FFTW_ESTIMATE does not touch arrays.
  void setup(const RbdmkTree& tree, const RbdmkNear& near, int l, int w, double sigma_req,
             unsigned fftw_flags = FFTW_ESTIMATE);

  // ---- whole-level serial driver (Phase 1): accumulates (+=) pot[i] (per unit charge) and
  // force[3i..] (carries -q_i), exactly eval_level_fast's conventions, over ALL n atoms at
  // coordinates x (wrapped into [0,box)). Resets the stage timers.
  void evaluate(const RbdmkTree& tree, const double* x, const double* q, int n, double* pot, double* force);

  // ---- per-box stages (Phase 2 will call these at the box owner)
  void bin(const RbdmkTree& tree, const double* x, int n);       // counting sort by box -> order_/start_
  // The coordinates the per-box stages must be given after bin(tree, x, n): x itself, unless bin()
  // wrapped a top-face atom into box 0 (box_of's tolerant rule), in which case a copy with box[d]
  // subtracted on the wrapped axes -- so every atom's position lies in (the stencil margin of) its box.
  const double* binned_coords(const RbdmkTree& tree, const double* x, int n);
  void forward_box(int b, const double* x, const double* q);     // spread + r2c + deconvolve -> coef(b)
  // INTERNAL r2c hemisphere layout, nc() = (2r+1)^2 (r+1) entries (3,610 at r=9), index
  // ((mx+r)(2r+1) + (my+r))(r+1) + mz, mz >= 0. Valid after forward_box(b) (zeros if b is empty).
  const C* coef(int b) const { return &Phi_[(size_t) b * nc_]; }
  // Phase 2 interface: the |M_D+| active coefficients of box b in RbdmkNear::half() order (m = 0,
  // and the member of each +-pair whose first nonzero component is > 0). A half-set mode with
  // m_z < 0 is held in the hemisphere as -m and is returned conjugated (real input).
  void store_coef(int b, const C* in); // complete remote spectrum, including empty-box zeros
  void coef_half(int b, C* out) const;                           // out[nhalf()]
  // Inverse of coef_half for active modes. Reconstruct both members on m_z=0;
  // coefficients outside the active mode set are cleared on every store.
  void store_coef_half(int b, const C* in);
  int nhalf() const { return (int) hidx_.size(); }               // == near.half().size()
  void aggregate_box(int b);    // 27-colleague twist sum into A_ (needs coef() of b's colleagues)
  // weight + c2r + interpolate pot/force at b's atoms, from the A_ of the last aggregate_box(b)
  void backward_box(int b, const double* x, const double* q, double* pot, double* force);

  int nc() const { return nc_; }
  int nbox() const { return geom_.nbox; }
  const RbdmkGridGeom& geom() const { return geom_; }
  const RbdmkESKernel& kernel() const { return K_; }
  int box_count(int b) const { return start_[b + 1] - start_[b]; }    // atoms of box b (after bin)
  double sigma() const { return sigma_; }                            // actual oversampling n/(2r+1)
  double stage_seconds(int stage) const { return t_[stage]; }
  void reset_stage_seconds() { for (double& v : t_) v = 0.0; }

 private:
  void release();
  template <int WP> void spread_atoms(const double* x, const double* q, int a0, int a1, int ox, int oy, int oz);
  template <int WP> void interp_atoms(const double* x, const double* q, int a0, int a1, int ox, int oy, int oz,
                                      double* pot, double* force);
  void box_coords(int b, int b3[3]) const;
  void set_wrap(int ox, int oy, int oz);

  RbdmkGridGeom geom_;
  RbdmkESKernel K_;
  int r_ = 0, n_ = 0, w_ = 0, nloc_ = 0;
  int nlz_ = 0;          // z stride of the local blocks: nloc + 16 (room for a padded row)
  int WP_ = 8;           // SIMD row width: 8 if w <= 8 else 16
  int nc_ = 0;           // stored coefficients per box: (2r+1)^2 (r+1)
  int nh_ = 0;           // n/2 + 1
  double sigma_ = 0;

  std::vector<T> dec_;         // [nc] 1/(phihat phihat phihat)
  std::vector<T> wd_;          // [nc] a_{l,m} * dec (0 off the mode set)
  std::vector<int> fidx_;      // [nc] index into the r2c / c2r half spectrum
  std::vector<C> tw_;          // [27][nc] image twists exp(-i kappa . L nvec) (identity row = 1)
  std::vector<int> hidx_;      // [nhalf] hemisphere index of half()[s] (or of -m)
  std::vector<char> hconj_;    // [nhalf] 1: half()[s] has m_z < 0, return conj(coef[hidx])
  std::vector<int> hmirror_;  // [nhalf] opposite m_z=0 index, or -1

  TF* grid_ = nullptr;         // n^3 real (forward)
  void* spec_ = nullptr;       // n*n*nh complex (forward)
  T* ogrid_ = nullptr;         // n^3 real (backward)
  void* ospec_ = nullptr;      // n*n*nh complex (backward)
  PlanF pf_ = nullptr;
  PlanB pb_ = nullptr;

  std::vector<unsigned char> spectrum_present_; // local or exchanged complete spectrum
  std::vector<C> Phi_;         // [nbox][nc]
  std::vector<C> A_;           // [nc] colleague sum of the current target box
  std::vector<T> loc_;         // nloc^2 nlz (interpolation gather)
  std::vector<TF> locS_;       // nloc^2 nlz (spread block)
  std::vector<int> wrapx_, wrapy_, wrapz_;    // [nloc] local -> periodic grid index
  std::vector<int> order_, start_, abox_;     // counting sort: order_[start_[b]..start_[b+1])
  std::vector<unsigned char> wrapm_;          // [n] per-atom box_of wrapmask from the last bin()
  int nwrap_ = 0;                             // atoms with a nonzero wrapmask
  std::vector<double> xb_;                    // binned_coords() copy (only when nwrap_ > 0)

  double t_[S_NSTAGE] = {0, 0, 0, 0, 0, 0, 0, 0};
};
}    // namespace LAMMPS_NS
#endif
