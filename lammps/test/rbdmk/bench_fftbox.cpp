// bench_fftbox.cpp -- PROTOTYPE / SPIKE INSTRUMENT (spike/fftbox, 2026-10-08). Not production.
//
// QUESTION. Can ONE near-field level be evaluated EXACTLY over its FULL mode set M_D+ by a
// per-box  spread -> small r2c FFT -> deconvolve -> colleague twist -> weight -> c2r FFT(s) ->
// interpolate  pipeline (a type-1 / type-2 NUFFT per box, DMK style) at <= 1e-5 relative error,
// for less per-atom cost than the production deterministic head (|H(6)| modes through
// RbdmkNear::eval_level_fast)?
//
// THREE ARMS, all on the same frozen config and the same production tree:
//   (R) eval_level_fast(l, full half set, pi_pair = 1/P)   -- exact reference, factorized path
//   (H) eval_level_fast(l, head_batch(6))                    -- cost reference (and its tail error)
//   (F) this file's FFT route                                -- exact up to the spreading kernel
// Every timed (F) variant is also CHECKED against (R) in the same run; a fast wrong variant
// cannot be reported as a win (bench_headkernel.cpp's rule).
//
// THE MATH (read rbdmk_near.{h,cpp} first). With kappa_{l,m} = 2^l dkappa0 m and
// a_{l,m} = 2^l a0(m), eval_level_fast computes, for a target i in level-l box B,
//     pot_i  = sum_{m in full set} a_{l,m} e^{+i kappa.x_i} A_m(B),
//     A_m(B) = sum_{S in colleagues(B)} Phi_m(S),  Phi_m(S) = sum_{j in S} q_j e^{-i kappa.y_j},
//     F_i    = -q_i grad pot_i,
// with ABSOLUTE positions as the phase reference and periodic-image colleagues entering
// through the twist Phi(S' + L n) = e^{-i kappa.L n} Phi(S'). Because kappa_{l,m} is a lattice
// of spacing 2pi/P_l, every plane wave is P_l-periodic: a box's Phi_m for |m_d| <= radius is the
// type-1 NUFFT of its atoms wrapped onto a P_l-periodic grid of n_g points per axis, and the
// target sum is the type-2 NUFFT of a_{l,m} A_m(B) on the same grid. No per-box phase reference
// is needed (absolute coordinates mod P_l), so the only translation phases are the image twists.
//
// SPREADING KERNEL. Exponential of semicircle (FINUFFT's ES):
//     phi(z) = exp(beta (sqrt(1 - (2z/w)^2) - 1)),  |z| < w/2 (grid units),
//     beta   = 0.97 * pi * (1 - 1/(2 sigma)) * w     (FINUFFT's choice for sigma != 2).
// Evaluated by a per-interval Horner polynomial fitted at setup (FINUFFT's trick; the fit error
// is printed). Deconvolution uses the kernel's CONTINUOUS Fourier transform, computed by
// quadrature after the substitution s = (w/2) sin(theta), which removes the sqrt endpoint
// singularity.
//
// FORCE. Two variants, both measured:
//   G ("gradient grids"): 4 c2r transforms (C, i kx C, i ky C, i kz C), interpolate all 4
//                         with the same kernel weights.
//   D ("derivative kernel"): 1 c2r transform, interpolate pot and grad with phi and phi'
//                         (the analytic derivative of the fitted polynomial).
//
// PRECISION SPLIT (measured, see the report): "ff" = FP32 throughout; "df" = FP64 for the
// forward half (spread grid + r2c FFT), FP32 from the deconvolved coefficients on. Pure FP32
// floors at ~1e-5 force / ~3e-5 pot relative where a box holds thousands of atoms (L=160,
// h=40: 6,418 atoms/box) and the floor is entirely in the forward half (fd == ff, df ~ dd).
//
// (Hp) The SHIPPING head kernels (inject_head + eval_from_incoming, FP32, AVX-512 vec mode)
// are timed too, because eval_level_fast -- the brief's (H) -- is not what production runs.
//
// SIMD. Kernel rows are padded to WP = 8/16 lanes and written with GCC vector extensions in
// <= 64-byte chunks; the plain loops were measured to compile to scalar vaddss chains.
//
// LOCAL SUBGRIDS. A level-l box spans only h_l = P_l/3 of the period, so a box's atoms touch
// about n_g/3 + w grid points per axis. Spreading goes into a contiguous local block of
// that size and is then wrap-added into the periodic n_g^3 grid (FINUFFT's subproblem
// scheme); interpolation gathers the same block out of the c2r output first. Only the inner
// loops' contiguity is bought this way -- the FFTs themselves are full, unpruned n_g^3.
//
// Build/run: test/rbdmk/run_fftbox_bench.sh.

#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include "rbdmk_treegeom.h"

#include <fftw3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace LAMMPS_NS;

namespace {

// GCC vector extensions: a WP-lane row as ONE value, so the stencil loops are vector code by
// construction (the plain padded loops were measured to come out as scalar vaddss chains).
template <typename TT, int WP> struct VecT {
  typedef TT type __attribute__((vector_size(sizeof(TT) * WP)));
};
template <typename V> inline V vload(const void* p) { V v; std::memcpy(&v, p, sizeof(V)); return v; }
template <typename V> inline void vstore(void* p, const V& v) { std::memcpy(p, &v, sizeof(V)); }
template <typename TT, typename V, int WP> inline TT hsum(const V& v) {
  TT s = 0;
  for (int j = 0; j < WP; ++j) s += v[j];
  return s;
}

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  if (n == 0) return 0.0;
  return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::vector<double> parse_dlist(const std::string& s) {
  std::vector<double> out;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) if (!t.empty()) out.push_back(std::atof(t.c_str()));
  return out;
}
std::vector<int> parse_ilist(const std::string& s) {
  std::vector<int> out;
  for (double d : parse_dlist(s)) out.push_back((int) std::lround(d));
  return out;
}

// ------------------------------------------------------------------ data file (atom_style full)
// Cribbed from rbdmk_benchmark/bench/force_variance.cpp: the section tag decides the charge
// column ("Atoms # full" -> id mol type q x y z). A mis-read style is caught below by the
// neutrality check AND by the per-species charge census the brief asks for.
struct Config {
  double box[3] = {0, 0, 0};
  int N = 0;
  std::vector<double> q, x;
};

bool parse_data_file(const std::string& path, Config& cfg) {
  std::ifstream in(path);
  if (!in) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line)) lines.push_back(line);
  double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  int natoms = 0;
  size_t atoms_line = std::string::npos;
  for (size_t i = 0; i < lines.size(); ++i) {
    std::istringstream iss(lines[i]);
    std::vector<std::string> tok;
    std::string t;
    while (iss >> t) tok.push_back(t);
    if (tok.size() >= 2 && tok[1] == "atoms") natoms = std::atoi(tok[0].c_str());
    const char* ax[3][2] = {{"xlo", "xhi"}, {"ylo", "yhi"}, {"zlo", "zhi"}};
    for (int d = 0; d < 3; ++d)
      if (tok.size() >= 4 && tok[2] == ax[d][0] && tok[3] == ax[d][1]) {
        lo[d] = std::atof(tok[0].c_str());
        hi[d] = std::atof(tok[1].c_str());
      }
    if (!tok.empty() && tok[0] == "Atoms" && atoms_line == std::string::npos) atoms_line = i;
  }
  if (natoms <= 0 || atoms_line == std::string::npos) {
    std::fprintf(stderr, "no atoms / no Atoms section in %s\n", path.c_str());
    return false;
  }
  int qcol = 2;
  {
    const std::string& al = lines[atoms_line];
    const size_t h = al.find('#');
    if (h == std::string::npos) {
      std::fprintf(stderr, "UNTAGGED Atoms section in %s -- refusing to guess the style\n",
                   path.c_str());
      return false;
    }
    const std::string tag = al.substr(h + 1);
    if (tag.find("full") != std::string::npos || tag.find("molecular") != std::string::npos)
      qcol = 3;
    else if (tag.find("charge") != std::string::npos) qcol = 2;
    else { std::fprintf(stderr, "unsupported style '%s'\n", al.c_str()); return false; }
  }
  for (int d = 0; d < 3; ++d) cfg.box[d] = hi[d] - lo[d];
  cfg.N = natoms;
  cfg.q.assign(natoms, 0.0);
  cfg.x.assign(3 * (size_t) natoms, 0.0);
  int nread = 0;
  for (size_t i = atoms_line + 1; i < lines.size() && nread < natoms; ++i) {
    std::istringstream iss(lines[i]);
    std::vector<double> v;
    double d;
    while (iss >> d) v.push_back(d);
    if (v.size() < (size_t) qcol + 4) continue;
    const int idx = (int) std::lround(v[0]) - 1;
    if (idx < 0 || idx >= natoms) { std::fprintf(stderr, "bad id\n"); return false; }
    cfg.q[idx] = v[qcol];
    for (int k = 0; k < 3; ++k) {
      const double xx = v[qcol + 1 + k] - lo[k];
      cfg.x[3 * (size_t) idx + k] = xx - cfg.box[k] * std::floor(xx / cfg.box[k]);
    }
    ++nread;
  }
  if (nread != natoms) { std::fprintf(stderr, "read %d of %d atoms\n", nread, natoms); return false; }
  return true;
}

// ------------------------------------------------------------------ FFTW precision traits
template <typename T> struct FFTW;
template <> struct FFTW<float> {
  typedef fftwf_plan plan;
  typedef fftwf_complex cpx;
  static void* malloc(size_t n) { return fftwf_malloc(n); }
  static void free(void* p) { fftwf_free(p); }
  static plan r2c(int n, float* in, cpx* out, unsigned f) { return fftwf_plan_dft_r2c_3d(n, n, n, in, out, f); }
  static plan c2r(int n, cpx* in, float* out, unsigned f) { return fftwf_plan_dft_c2r_3d(n, n, n, in, out, f); }
  static void exec_r2c(plan p, float* in, cpx* out) { fftwf_execute_dft_r2c(p, in, out); }
  static void exec_c2r(plan p, cpx* in, float* out) { fftwf_execute_dft_c2r(p, in, out); }
  static void destroy(plan p) { fftwf_destroy_plan(p); }
  static const char* name() { return "float"; }
};
template <> struct FFTW<double> {
  typedef fftw_plan plan;
  typedef fftw_complex cpx;
  static void* malloc(size_t n) { return fftw_malloc(n); }
  static void free(void* p) { fftw_free(p); }
  static plan r2c(int n, double* in, cpx* out, unsigned f) { return fftw_plan_dft_r2c_3d(n, n, n, in, out, f); }
  static plan c2r(int n, cpx* in, double* out, unsigned f) { return fftw_plan_dft_c2r_3d(n, n, n, in, out, f); }
  static void exec_r2c(plan p, double* in, cpx* out) { fftw_execute_dft_r2c(p, in, out); }
  static void exec_c2r(plan p, cpx* in, double* out) { fftw_execute_dft_c2r(p, in, out); }
  static void destroy(plan p) { fftw_destroy_plan(p); }
  static const char* name() { return "double"; }
};

// ------------------------------------------------------------------ ES kernel
struct ESKernel {
  int w = 0;            // width in grid points
  double beta = 0.0;
  int deg = 0;          // Horner degree per interval
  // coef[k*w + j]: interval j covers z in [-w/2 + j, -w/2 + j + 1); local variable
  // s = 2*(frac) - 1 in [-1,1]; value = sum_k coef[k*w+j] s^k.
  std::vector<double> coef;
  double fit_err = 0.0, fit_err_d = 0.0;

  double exact(double z) const {
    const double t = 2.0 * z / w;
    if (std::fabs(t) >= 1.0) return 0.0;
    return std::exp(beta * (std::sqrt(1.0 - t * t) - 1.0));
  }
  double exact_d(double z) const {   // d/dz
    const double t = 2.0 * z / w;
    if (std::fabs(t) >= 1.0) return 0.0;
    const double s = std::sqrt(1.0 - t * t);
    return std::exp(beta * (s - 1.0)) * beta * (-t / s) * (2.0 / w);
  }

  void init(int w_, double sigma) {
    w = w_;
    beta = 0.97 * M_PI * (1.0 - 1.0 / (2.0 * sigma)) * w;
    deg = w + 5;
    coef.assign((size_t) (deg + 1) * w, 0.0);
    // Least-squares fit per interval on 4*(deg+1) Chebyshev points, monomial basis in s.
    const int np = 4 * (deg + 1);
    for (int j = 0; j < w; ++j) {
      std::vector<double> AtA((size_t) (deg + 1) * (deg + 1), 0.0), Atb(deg + 1, 0.0);
      for (int k = 0; k < np; ++k) {
        const double s = std::cos(M_PI * (k + 0.5) / np);
        const double z = -0.5 * w + j + 0.5 * (s + 1.0);
        const double f = exact(z);
        std::vector<double> pw(deg + 1);
        pw[0] = 1.0;
        for (int a = 1; a <= deg; ++a) pw[a] = pw[a - 1] * s;
        for (int a = 0; a <= deg; ++a) {
          Atb[a] += pw[a] * f;
          for (int b = 0; b <= deg; ++b) AtA[(size_t) a * (deg + 1) + b] += pw[a] * pw[b];
        }
      }
      // Cholesky-free: plain Gaussian elimination with partial pivoting (tiny system).
      const int n = deg + 1;
      std::vector<double> M = AtA, r = Atb;
      for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int i = c + 1; i < n; ++i)
          if (std::fabs(M[(size_t) i * n + c]) > std::fabs(M[(size_t) piv * n + c])) piv = i;
        for (int k = 0; k < n; ++k) std::swap(M[(size_t) c * n + k], M[(size_t) piv * n + k]);
        std::swap(r[c], r[piv]);
        for (int i = c + 1; i < n; ++i) {
          const double f = M[(size_t) i * n + c] / M[(size_t) c * n + c];
          for (int k = c; k < n; ++k) M[(size_t) i * n + k] -= f * M[(size_t) c * n + k];
          r[i] -= f * r[c];
        }
      }
      std::vector<double> sol(n);
      for (int i = n - 1; i >= 0; --i) {
        double s = r[i];
        for (int k = i + 1; k < n; ++k) s -= M[(size_t) i * n + k] * sol[k];
        sol[i] = s / M[(size_t) i * n + i];
      }
      for (int a = 0; a <= deg; ++a) coef[(size_t) a * w + j] = sol[a];
    }
    // Fit error (value and derivative), relative to phi(0) = 1.
    fit_err = fit_err_d = 0.0;
    double dmax = 0.0;
    for (int k = 0; k <= 20000; ++k) {
      const double z = -0.5 * w + w * (k + 0.5) / 20001.0;
      const int j = std::min(w - 1, (int) std::floor(z + 0.5 * w));
      const double s = 2.0 * (z + 0.5 * w - j) - 1.0;
      double p = 0.0, dp = 0.0;
      for (int a = deg; a >= 0; --a) {
        dp = dp * s + p;
        p = p * s + coef[(size_t) a * w + j];
      }
      dp *= 2.0;    // ds/dz = 2
      fit_err = std::max(fit_err, std::fabs(p - exact(z)));
      // derivative: compare away from the edge singularity (|t| < 0.98)
      if (std::fabs(2.0 * z / w) < 0.98) fit_err_d = std::max(fit_err_d, std::fabs(dp - exact_d(z)));
      dmax = std::max(dmax, std::fabs(exact_d(z)));
    }
    fit_err_d /= (dmax > 0 ? dmax : 1.0);
    build_pad();
  }

  // Kernel values at the w grid points i0 + j (j = 0..w-1) for a point at grid coordinate u,
  // i0 = ceil(u - w/2):  out[j] = phi(i0 + j - u).  z_j = i0 + j - u lies in interval j.
  template <typename T>
  inline void eval(double u, int& i0, T* out) const {
    i0 = (int) std::ceil(u - 0.5 * w);
    // z_0 = i0 - u in [-w/2, -w/2 + 1); interval j holds z_0 + j, local s = 2*(z_0 + w/2) - 1.
    const double s = 2.0 * (i0 - u + 0.5 * w) - 1.0;
    double v[16];
    for (int j = 0; j < w; ++j) v[j] = coef[(size_t) deg * w + j];
    for (int a = deg - 1; a >= 0; --a)
      for (int j = 0; j < w; ++j) v[j] = v[j] * s + coef[(size_t) a * w + j];
    for (int j = 0; j < w; ++j) out[j] = (T) v[j];
  }
  // Values and z-derivatives (d/dz of phi at z = i0 + j - u).
  template <typename T>
  inline void eval_d(double u, int& i0, T* out, T* dout) const {
    i0 = (int) std::ceil(u - 0.5 * w);
    const double s = 2.0 * (i0 - u + 0.5 * w) - 1.0;
    double v[16], dv[16];
    for (int j = 0; j < w; ++j) { v[j] = coef[(size_t) deg * w + j]; dv[j] = 0.0; }
    for (int a = deg - 1; a >= 0; --a)
      for (int j = 0; j < w; ++j) {
        dv[j] = dv[j] * s + v[j];
        v[j] = v[j] * s + coef[(size_t) a * w + j];
      }
    for (int j = 0; j < w; ++j) { out[j] = (T) v[j]; dout[j] = (T) (2.0 * dv[j]); }
  }

  // ---- SIMD form: coefficients zero-padded to WP lanes (WP = 8 or 16), so the per-lane
  // Horner and every stencil row below run a compile-time trip count the compiler vectorizes;
  // lanes j >= w carry phi = 0 and contribute nothing. Evaluated in the working precision TT.
  std::vector<float> cpf8, cpf16;
  std::vector<double> cpd8, cpd16;
  void build_pad() {
    auto mk = [&](int WP, auto& dst) {
      dst.assign((size_t) (deg + 1) * WP, 0);
      for (int a = 0; a <= deg; ++a)
        for (int j = 0; j < std::min(w, WP); ++j) dst[(size_t) a * WP + j] = coef[(size_t) a * w + j];
      // (a WP-lane table with WP < w is never used: setup() picks WP >= w)
    };
    mk(8, cpf8); mk(16, cpf16); mk(8, cpd8); mk(16, cpd16);
  }
  template <int WP> const float* cp(float*) const { return WP == 8 ? cpf8.data() : cpf16.data(); }
  template <int WP> const double* cp(double*) const { return WP == 8 ? cpd8.data() : cpd16.data(); }
  template <int WP, typename TT>
  inline typename VecT<TT, WP>::type eval_pad(double u, int& i0) const {
    typedef typename VecT<TT, WP>::type V;
    i0 = (int) std::ceil(u - 0.5 * w);
    const TT s = (TT) (2.0 * (i0 - u + 0.5 * w) - 1.0);
    const TT* c = cp<WP>((TT*) nullptr);
    // Horner in <= 64-byte chunks (see spread_atoms: wider generic vectors lower badly).
    constexpr int CW = (sizeof(TT) * WP > 64) ? (int) (64 / sizeof(TT)) : WP;
    typedef typename VecT<TT, CW>::type VC;
    V out;
    for (int k = 0; k < WP / CW; ++k) {
      VC v = vload<VC>(c + (size_t) deg * WP + k * CW);
      for (int a = deg - 1; a >= 0; --a) v = v * s + vload<VC>(c + (size_t) a * WP + k * CW);
      std::memcpy((TT*) &out + k * CW, &v, sizeof(VC));
    }
    return out;
  }
  template <int WP, typename TT>
  inline void eval_pad_d(double u, int& i0, typename VecT<TT, WP>::type& v,
                         typename VecT<TT, WP>::type& dv) const {
    typedef typename VecT<TT, WP>::type V;
    i0 = (int) std::ceil(u - 0.5 * w);
    const TT s = (TT) (2.0 * (i0 - u + 0.5 * w) - 1.0);
    const TT* c = cp<WP>((TT*) nullptr);
    constexpr int CW = (sizeof(TT) * WP > 64) ? (int) (64 / sizeof(TT)) : WP;
    typedef typename VecT<TT, CW>::type VC;
    for (int k = 0; k < WP / CW; ++k) {
      VC vv = vload<VC>(c + (size_t) deg * WP + k * CW);
      VC dd = vv * (TT) 0;
      for (int a = deg - 1; a >= 0; --a) {
        dd = dd * s + vv;
        vv = vv * s + vload<VC>(c + (size_t) a * WP + k * CW);
      }
      dd = dd * (TT) 2;
      std::memcpy((TT*) &v + k * CW, &vv, sizeof(VC));
      std::memcpy((TT*) &dv + k * CW, &dd, sizeof(VC));
    }
  }

  // Continuous FT in grid units: phihat(k) = int phi(z) e^{-2 pi i k z / n} dz (real, even).
  // Substitution z = (w/2) sin(theta) makes the integrand smooth; composite Simpson.
  double ft(int k, int n) const {
    const int M = 4000;
    const double a = 0.5 * w, hth = (0.5 * M_PI) / M;
    double s = 0.0;
    for (int i = 0; i <= M; ++i) {
      const double th = i * hth;
      const double z = a * std::sin(th);
      const double f = std::exp(beta * (std::cos(th) - 1.0)) * std::cos(2.0 * M_PI * k * z / n) *
                       a * std::cos(th);
      const double wt = (i == 0 || i == M) ? 1.0 : ((i & 1) ? 4.0 : 2.0);
      s += wt * f;
    }
    return 2.0 * s * hth / 3.0;
  }
};

int next_smooth(int n) {    // smallest even 2^a 3^b 5^c 7^d >= n
  for (int m = std::max(2, n);; ++m) {
    if (m & 1) continue;
    int r = m;
    for (int p : {2, 3, 5, 7}) while (r % p == 0) r /= p;
    if (r == 1) return m;
  }
}

// ------------------------------------------------------------------ the FFT route
enum Stage { S_BIN, S_SPREAD, S_FWD, S_DECONV, S_TWIST, S_FILL, S_INV, S_INTERP, S_NSTAGE };
const char* stage_name[S_NSTAGE] = {"bin", "spread", "fwdFFT", "deconv", "colleague+twist",
                                    "weight-fill", "invFFT", "interp"};

struct LevelGeom {
  int l = 0;
  int nint[3] = {0, 0, 0};    // interior boxes per axis
  int npad = 0;               // E-grid pad (2^l)
  double h = 0, P = 0;        // box width, mode-lattice period 2pi/(2^l dkappa0)
  int nbox = 0;
};

// TF = precision of the FORWARD half (spread grid, r2c); T = precision of everything after
// the deconvolution (coefficients, colleague sums, c2r, interpolation). Split so the FP32 floor
// can be attributed to one half (see the report).
template <typename TF, typename T>
struct FftBox {
  typedef FFTW<TF> FF;
  typedef FFTW<T> F;
  typedef std::complex<T> C;

  // config
  int r = 0, n = 0, w = 0, nloc = 0;
  int nlz = 0;           // z stride of the local blocks: nloc + 16 (room for a padded row)
  int WP = 8;            // SIMD row width: 8 if w <= 8 else 16
  double sigma_req = 0, sigma = 0;
  bool deriv = false;    // false: G (4 c2r); true: D (1 c2r + phi')
  ESKernel K;
  LevelGeom G;
  double hg = 0;
  int nc = 0;            // stored coefficients per box: (2r+1)^2 (r+1)
  int nh = 0;            // n/2 + 1

  std::vector<T> dec;          // [nc] 1/(phihat phihat phihat)
  std::vector<T> wl;           // [nc] a_{l,m} (0 off the mode set)
  std::vector<T> kx, ky, kz;   // [nc] kappa_{l,m} components
  std::vector<int> fidx;       // [nc] index into the r2c / c2r half spectrum
  std::vector<C> tw;           // [27][nc] image twists (identity row = 1)

  TF* grid = nullptr;          // n^3 real
  typename FF::cpx* spec = nullptr;         // n*n*nh complex
  T* ogrid[4] = {nullptr, nullptr, nullptr, nullptr};
  typename F::cpx* ospec[4] = {nullptr, nullptr, nullptr, nullptr};
  typename FF::plan pf;
  typename F::plan pb;

  std::vector<C> Phi;          // [nbox][nc]
  std::vector<C> A;            // [nc] scratch
  std::vector<T> loc;          // 4 * nloc^3 (interpolation gather)
  std::vector<TF> locS;        // nloc^3 (spread block)

  double t[S_NSTAGE];

  ~FftBox() {
    if (grid) { FF::destroy(pf); F::destroy(pb); FF::free(grid); FF::free(spec); }
    for (int k = 0; k < 4; ++k) { if (ogrid[k]) F::free(ogrid[k]); if (ospec[k]) F::free(ospec[k]); }
  }

  void setup(const RbdmkTree& T_, const RbdmkNear& near, int l, int w_, double sig,
             bool deriv_, unsigned fftw_flags) {
    r = near.radius;
    w = w_;
    sigma_req = sig;
    deriv = deriv_;
    n = next_smooth((int) std::ceil(sig * (2 * r + 1)));
    sigma = (double) n / (2 * r + 1);
    if (n < 2 * r + 1 + 1) { std::fprintf(stderr, "grid too small\n"); std::abort(); }
    K.init(w, sigma);
    G.l = l;
    G.npad = 1 << l;
    for (int d = 0; d < 3; ++d) G.nint[d] = T_.nroot[d] * G.npad;
    G.nbox = G.nint[0] * G.nint[1] * G.nint[2];
    G.h = T_.h(l);
    const double kb = std::ldexp(near.dkappa0, l);
    G.P = 2.0 * M_PI / kb;
    hg = G.P / n;
    nh = n / 2 + 1;
    nc = (2 * r + 1) * (2 * r + 1) * (r + 1);
    // local block: atoms of one box span h/hg grid units; +w for the kernel, +2 margin
    nloc = (int) std::ceil(G.h / hg) + w + 4;
    if (nloc > n) { std::fprintf(stderr, "local block %d > n %d\n", nloc, n); std::abort(); }
    nlz = nloc + 16;
    WP = (w <= 8) ? 8 : 16;
    if (w > 16) { std::fprintf(stderr, "w > 16 unsupported\n"); std::abort(); }

    // per-axis kernel FT
    std::vector<double> ph(2 * r + 1);
    for (int m = -r; m <= r; ++m) ph[m + r] = K.ft(m, n);
    // full mode set -> a0 lookup
    std::vector<NearMode> full;
    near.build_full(full);
    std::vector<double> a0c(nc, 0.0);
    std::vector<char> on(nc, 0);
    auto cidx = [&](int mx, int my, int mz) { return ((mx + r) * (2 * r + 1) + (my + r)) * (r + 1) + mz; };
    for (const auto& fm : full) {
      if (fm.m[2] < 0) continue;
      const int c = cidx(fm.m[0], fm.m[1], fm.m[2]);
      a0c[c] = fm.a0;
      on[c] = 1;
    }
    dec.assign(nc, 0);
    wl.assign(nc, 0);
    kx.assign(nc, 0); ky.assign(nc, 0); kz.assign(nc, 0);
    fidx.assign(nc, 0);
    for (int mx = -r; mx <= r; ++mx)
      for (int my = -r; my <= r; ++my)
        for (int mz = 0; mz <= r; ++mz) {
          const int c = cidx(mx, my, mz);
          dec[c] = (T) (1.0 / (ph[mx + r] * ph[my + r] * ph[mz + r]));
          wl[c] = on[c] ? (T) RbdmkNear::a_level(a0c[c], l) : (T) 0;
          kx[c] = (T) (kb * mx); ky[c] = (T) (kb * my); kz[c] = (T) (kb * mz);
          const int ix = (mx + n) % n, iy = (my + n) % n;
          fidx[c] = (ix * n + iy) * nh + mz;
        }
    // twists: tw[sh][c] = exp(-i kappa . L nvec), reduced in double like twist_factors
    tw.assign((size_t) 27 * nc, C(1, 0));
    const double TWOPI = 6.283185307179586476925287;
    for (int a = -1; a <= 1; ++a)
      for (int b = -1; b <= 1; ++b)
        for (int cc = -1; cc <= 1; ++cc) {
          if (!a && !b && !cc) continue;
          const int sh = ((a + 1) * 3 + (b + 1)) * 3 + (cc + 1);
          for (int mx = -r; mx <= r; ++mx)
            for (int my = -r; my <= r; ++my)
              for (int mz = 0; mz <= r; ++mz) {
                double p = -(kb * mx * a * T_.box[0] + kb * my * b * T_.box[1] + kb * mz * cc * T_.box[2]);
                p = std::fmod(p, TWOPI);
                tw[(size_t) sh * nc + cidx(mx, my, mz)] = C((T) std::cos(p), (T) std::sin(p));
              }
        }

    const size_t nr = (size_t) n * n * n, ncx = (size_t) n * n * nh;
    grid = (TF*) FF::malloc(sizeof(TF) * nr);
    spec = (typename FF::cpx*) FF::malloc(sizeof(typename FF::cpx) * ncx);
    const int nout = deriv ? 1 : 4;
    for (int k = 0; k < nout; ++k) {
      ogrid[k] = (T*) F::malloc(sizeof(T) * nr);
      ospec[k] = (typename F::cpx*) F::malloc(sizeof(typename F::cpx) * ncx);
    }
    pf = FF::r2c(n, grid, spec, fftw_flags);
    pb = F::c2r(n, ospec[0], ogrid[0], fftw_flags);
    Phi.assign((size_t) G.nbox * nc, C(0, 0));
    A.assign(nc, C(0, 0));
    loc.assign((size_t) 4 * nloc * nloc * nlz, 0);    // padding lanes stay 0 forever
    locS.assign((size_t) nloc * nloc * nlz, 0);
  }

  // Interior box id from the tree's own E-grid convention (exactly eval_level_fast's binning).
  inline int interior_box(const RbdmkTree& T_, const double* x, int b3[3]) const {
    const long b = T_.box_index(G.l, x);
    const int dim1 = T_.level_dims(G.l, 1), dim2 = T_.level_dims(G.l, 2);
    int ic[3];
    ic[2] = (int) (b % dim2);
    ic[1] = (int) ((b / dim2) % dim1);
    ic[0] = (int) (b / dim2 / dim1);
    for (int d = 0; d < 3; ++d) b3[d] = ic[d] - G.npad;
    for (int d = 0; d < 3; ++d)
      if (b3[d] < 0 || b3[d] >= G.nint[d]) { std::fprintf(stderr, "atom outside interior\n"); std::abort(); }
    return (b3[0] * G.nint[1] + b3[1]) * G.nint[2] + b3[2];
  }

  // Local block origin (global grid index, unwrapped) for interior box b along axis d.
  inline int origin(int bd) const {
    return (int) std::floor(bd * G.h / hg) - (w / 2) - 1;
  }

  // Spread atoms ord[a0..a1) of one box into the local block (origin ox,oy,oz).
  template <int WP>
  void spread_atoms(const double* x, const double* q, const int* ord, int a0, int a1, int ox, int oy, int oz) {
    typedef typename VecT<TF, WP>::type V;
    TF* __restrict lg = locS.data();
    const size_t nl2 = (size_t) nloc * nlz;
    const double inv_hg = 1.0 / hg;
    for (int a = a0; a < a1; ++a) {
      const int i = ord[a];
      int ix, iy, iz;
      const V sx = K.template eval_pad<WP, TF>(x[3 * i] * inv_hg, ix);
      const V sy = K.template eval_pad<WP, TF>(x[3 * i + 1] * inv_hg, iy);
      const V sz = K.template eval_pad<WP, TF>(x[3 * i + 2] * inv_hg, iz);
      ix -= ox; iy -= oy; iz -= oz;
      if (ix < 0 || iy < 0 || iz < 0 || ix + w > nloc || iy + w > nloc || iz + w > nloc) {
        std::fprintf(stderr, "spread stencil outside local block\n");
        std::abort();
      }
      // Rows are updated in chunks of at most 64 bytes (one zmm): a 16-lane DOUBLE vector is
      // 128 bytes and GCC's generic lowering of it was measured 5x slower.
      constexpr int CW = (sizeof(TF) * WP > 64) ? (int) (64 / sizeof(TF)) : WP;
      constexpr int NCH = WP / CW;
      typedef typename VecT<TF, CW>::type VC;
      const V qsz = sz * (TF) q[i];
      VC qc[NCH];
      for (int k = 0; k < NCH; ++k) std::memcpy(&qc[k], (const TF*) &qsz + k * CW, sizeof(VC));
      for (int u = 0; u < w; ++u) {
        TF* __restrict plane = lg + (size_t) (ix + u) * nl2 + (size_t) iy * nlz + iz;
        const TF xu = sx[u];
        for (int v = 0; v < w; ++v) {
          TF* row = plane + (size_t) v * nlz;
          const TF f = xu * sy[v];
          for (int k = 0; k < NCH; ++k) vstore(row + k * CW, vload<VC>(row + k * CW) + f * qc[k]);
        }
      }
    }
  }

  // Interpolate pot / force at atoms ord[a0..a1) from the gathered local block(s).
  // Lane-wise vector accumulators over (u,v), then ONE horizontal sum per output.
  template <int WP>
  void interp_atoms(const double* x, const double* q, const int* ord, int a0, int a1, int ox, int oy, int oz,
                    double* pot, double* force) {
    typedef typename VecT<T, WP>::type V;
    const size_t nl2 = (size_t) nloc * nlz, nl3 = (size_t) nloc * nl2;
    const T* L0 = loc.data();
    const T* L1 = loc.data() + nl3;
    const T* L2 = loc.data() + 2 * nl3;
    const T* L3 = loc.data() + 3 * nl3;
    const double inv_hg = 1.0 / hg;
    for (int a = a0; a < a1; ++a) {
      const int i = ord[a];
      int ix, iy, iz;
      V kx, ky, kz, dx, dy, dz;
      if (deriv) {
        K.template eval_pad_d<WP, T>(x[3 * i] * inv_hg, ix, kx, dx);
        K.template eval_pad_d<WP, T>(x[3 * i + 1] * inv_hg, iy, ky, dy);
        K.template eval_pad_d<WP, T>(x[3 * i + 2] * inv_hg, iz, kz, dz);
      } else {
        kx = K.template eval_pad<WP, T>(x[3 * i] * inv_hg, ix);
        ky = K.template eval_pad<WP, T>(x[3 * i + 1] * inv_hg, iy);
        kz = K.template eval_pad<WP, T>(x[3 * i + 2] * inv_hg, iz);
      }
      ix -= ox; iy -= oy; iz -= oz;
      const size_t base = (size_t) ix * nl2 + (size_t) iy * nlz + iz;
      const double qi = q[i];
      V c0 = kz * (T) 0, c1 = c0, c2 = c0, c3 = c0;
      if (deriv) {
        // c0 = sum kx ky g, c1 = sum dx ky g, c2 = sum kx dy g  (lane = z offset)
        for (int u = 0; u < w; ++u) {
          const T xu = kx[u], dxu = dx[u];
          for (int v = 0; v < w; ++v) {
            const V g = vload<V>(L0 + base + (size_t) u * nl2 + (size_t) v * nlz);
            const T yv = ky[v];
            c0 += (xu * yv) * g;
            c1 += (dxu * yv) * g;
            c2 += (xu * dy[v]) * g;
          }
        }
        const T p = hsum<T, V, WP>(c0 * kz), gz = hsum<T, V, WP>(c0 * dz);
        const T gx = hsum<T, V, WP>(c1 * kz), gy = hsum<T, V, WP>(c2 * kz);
        // phi(i0+j-u): d/du = -phi'(z); d/dx = (1/hg) d/du. F = -q grad pot.
        const double sc = -1.0 / hg;
        pot[i] += (double) p;
        force[3 * i] += -qi * sc * (double) gx;
        force[3 * i + 1] += -qi * sc * (double) gy;
        force[3 * i + 2] += -qi * sc * (double) gz;
      } else {
        for (int u = 0; u < w; ++u) {
          const T xu = kx[u];
          for (int v = 0; v < w; ++v) {
            const size_t off = base + (size_t) u * nl2 + (size_t) v * nlz;
            const T pp = xu * ky[v];
            c0 += pp * vload<V>(L0 + off);
            c1 += pp * vload<V>(L1 + off);
            c2 += pp * vload<V>(L2 + off);
            c3 += pp * vload<V>(L3 + off);
          }
        }
        const T p = hsum<T, V, WP>(c0 * kz), g1 = hsum<T, V, WP>(c1 * kz);
        const T g2 = hsum<T, V, WP>(c2 * kz), g3 = hsum<T, V, WP>(c3 * kz);
        pot[i] += (double) p;
        force[3 * i] += -qi * (double) g1;
        force[3 * i + 1] += -qi * (double) g2;
        force[3 * i + 2] += -qi * (double) g3;
      }
    }
  }

  // Accumulates pot[i] (per unit charge, like eval_level_fast) and force[3i..] for all atoms.
  void run(const RbdmkTree& T_, const double* x, const double* q, int N, double* pot,
           double* force) {
    for (int s = 0; s < S_NSTAGE; ++s) t[s] = 0.0;
    double t0 = now_s();
    // ---- bin atoms by interior box (counting sort)
    std::vector<int> abox(N), start(G.nbox + 1, 0), order(N);
    int b3[3];
    for (int i = 0; i < N; ++i) { abox[i] = interior_box(T_, &x[3 * i], b3); ++start[abox[i] + 1]; }
    for (int b = 0; b < G.nbox; ++b) start[b + 1] += start[b];
    {
      std::vector<int> fill(start.begin(), start.end() - 1);
      for (int i = 0; i < N; ++i) order[fill[abox[i]]++] = i;
    }
    double t1 = now_s();
    t[S_BIN] += t1 - t0;

    const size_t nr = (size_t) n * n * n;
    const int nl = nloc, nl2 = nloc * nlz;
    std::vector<int> wrapx(nl), wrapy(nl), wrapz(nl);

    // ================= forward: per box spread -> r2c -> deconvolve into Phi
    for (int bx = 0; bx < G.nint[0]; ++bx)
      for (int by = 0; by < G.nint[1]; ++by)
        for (int bz = 0; bz < G.nint[2]; ++bz) {
          const int b = (bx * G.nint[1] + by) * G.nint[2] + bz;
          C* phi = &Phi[(size_t) b * nc];
          if (start[b] == start[b + 1]) {    // empty box
            std::fill(phi, phi + nc, C(0, 0));
            continue;
          }
          t0 = now_s();
          const int ox = origin(bx), oy = origin(by), oz = origin(bz);
          TF* lg = locS.data();
          std::fill(lg, lg + (size_t) nl * nl2, (TF) 0);
          if (WP == 8) spread_atoms<8>(x, q, order.data(), start[b], start[b + 1], ox, oy, oz);
          else spread_atoms<16>(x, q, order.data(), start[b], start[b + 1], ox, oy, oz);
          // wrap-add the local block into the periodic grid
          std::memset(grid, 0, sizeof(TF) * nr);
          for (int k = 0; k < nl; ++k) {
            wrapx[k] = (((ox + k) % n) + n) % n;
            wrapy[k] = (((oy + k) % n) + n) % n;
            wrapz[k] = (((oz + k) % n) + n) % n;
          }
          for (int u = 0; u < nl; ++u)
            for (int v = 0; v < nl; ++v) {
              TF* g = grid + ((size_t) wrapx[u] * n + wrapy[v]) * n;
              const TF* src = lg + (size_t) u * nl2 + (size_t) v * nlz;
              for (int s = 0; s < nl; ++s) g[wrapz[s]] += src[s];
            }
          t1 = now_s();
          t[S_SPREAD] += t1 - t0;
          FF::exec_r2c(pf, grid, spec);
          double t2 = now_s();
          t[S_FWD] += t2 - t1;
          const TF* sp = (const TF*) spec;
          for (int c = 0; c < nc; ++c) {
            const int f = fidx[c];
            phi[c] = C((T) (sp[2 * f] * (TF) dec[c]), (T) (sp[2 * f + 1] * (TF) dec[c]));
          }
          t[S_DECONV] += now_s() - t2;
        }

    // ================= backward: per box colleague+twist -> weight -> c2r -> interpolate
    const int nout = deriv ? 1 : 4;
    for (int bx = 0; bx < G.nint[0]; ++bx)
      for (int by = 0; by < G.nint[1]; ++by)
        for (int bz = 0; bz < G.nint[2]; ++bz) {
          const int b = (bx * G.nint[1] + by) * G.nint[2] + bz;
          if (start[b] == start[b + 1]) continue;    // no targets
          t0 = now_s();
          std::fill(A.begin(), A.end(), C(0, 0));
          const int bb[3] = {bx, by, bz};
          for (int da = -1; da <= 1; ++da)
            for (int db = -1; db <= 1; ++db)
              for (int dc = -1; dc <= 1; ++dc) {
                const int dd[3] = {da, db, dc};
                int src[3], nv[3];
                for (int d = 0; d < 3; ++d) {
                  int cidx = bb[d] + dd[d];
                  nv[d] = 0;
                  if (cidx < 0) { cidx += G.nint[d]; nv[d] = -1; }
                  else if (cidx >= G.nint[d]) { cidx -= G.nint[d]; nv[d] = 1; }
                  src[d] = cidx;
                }
                const int sb = (src[0] * G.nint[1] + src[1]) * G.nint[2] + src[2];
                if (start[sb] == start[sb + 1]) continue;
                const C* ph = &Phi[(size_t) sb * nc];
                if (!nv[0] && !nv[1] && !nv[2]) {
                  for (int c = 0; c < nc; ++c) A[c] += ph[c];
                } else {
                  const int sh = ((nv[0] + 1) * 3 + (nv[1] + 1)) * 3 + (nv[2] + 1);
                  const C* tv = &tw[(size_t) sh * nc];
                  // explicit complex multiply: std::complex operator* goes through __mulsc3
                  // (C99 Annex G inf/nan handling) without -fcx-limited-range
                  T* Ar = reinterpret_cast<T*>(A.data());
                  const T* pr = reinterpret_cast<const T*>(ph);
                  const T* tr = reinterpret_cast<const T*>(tv);
                  for (int c = 0; c < nc; ++c) {
                    const T a = tr[2 * c], bq = tr[2 * c + 1], x0 = pr[2 * c], y0 = pr[2 * c + 1];
                    Ar[2 * c] += a * x0 - bq * y0;
                    Ar[2 * c + 1] += a * y0 + bq * x0;
                  }
                }
              }
          t1 = now_s();
          t[S_TWIST] += t1 - t0;
          // weight-fill the half spectra
          const size_t ncx = (size_t) n * n * nh;
          for (int k = 0; k < nout; ++k) std::memset(ospec[k], 0, sizeof(typename F::cpx) * ncx);
          {
            T* s0 = (T*) ospec[0];
            if (deriv) {
              for (int c = 0; c < nc; ++c) {
                const C z = A[c] * (wl[c] * dec[c]);
                s0[2 * fidx[c]] = z.real();
                s0[2 * fidx[c] + 1] = z.imag();
              }
            } else {
              T* s1 = (T*) ospec[1];
              T* s2 = (T*) ospec[2];
              T* s3 = (T*) ospec[3];
              for (int c = 0; c < nc; ++c) {
                const C z = A[c] * (wl[c] * dec[c]);
                const int f = 2 * fidx[c];
                s0[f] = z.real(); s0[f + 1] = z.imag();
                // i*kappa*z = (-k zi, k zr)
                s1[f] = -kx[c] * z.imag(); s1[f + 1] = kx[c] * z.real();
                s2[f] = -ky[c] * z.imag(); s2[f + 1] = ky[c] * z.real();
                s3[f] = -kz[c] * z.imag(); s3[f + 1] = kz[c] * z.real();
              }
            }
          }
          double t2 = now_s();
          t[S_FILL] += t2 - t1;
          for (int k = 0; k < nout; ++k) F::exec_c2r(pb, ospec[k], ogrid[k]);
          double t3 = now_s();
          t[S_INV] += t3 - t2;
          // gather local blocks
          const int ox = origin(bx), oy = origin(by), oz = origin(bz);
          for (int k = 0; k < nl; ++k) {
            wrapx[k] = (((ox + k) % n) + n) % n;
            wrapy[k] = (((oy + k) % n) + n) % n;
            wrapz[k] = (((oz + k) % n) + n) % n;
          }
          const size_t nl3 = (size_t) nl * nl2;
          for (int k = 0; k < nout; ++k) {
            T* dst = loc.data() + k * nl3;
            for (int u = 0; u < nl; ++u)
              for (int v = 0; v < nl; ++v) {
                const T* g = ogrid[k] + ((size_t) wrapx[u] * n + wrapy[v]) * n;
                T* d = dst + (size_t) u * nl2 + (size_t) v * nlz;
                for (int s = 0; s < nl; ++s) d[s] = g[wrapz[s]];
              }
          }
          if (WP == 8) interp_atoms<8>(x, q, order.data(), start[b], start[b + 1], ox, oy, oz, pot, force);
          else interp_atoms<16>(x, q, order.data(), start[b], start[b + 1], ox, oy, oz, pot, force);
          t[S_INTERP] += now_s() - t3;
        }
  }

  double total() const { double s = 0; for (int k = 0; k < S_NSTAGE; ++k) s += t[k]; return s; }
  // FFT flop estimate per box (5 N log2 N for a complex N-point FFT; real transforms half that).
  double flops_per_box() const {
    const double N3 = (double) n * n * n;
    const double one = 2.5 * N3 * std::log2(N3);
    return one * (1 + (deriv ? 1 : 4));
  }
};

// ------------------------------------------------------------------ comparison
struct Err { double pot_rms, pot_max, f_rms, f_max; };
Err compare(const std::vector<double>& p, const std::vector<double>& f, const std::vector<double>& pr,
            const std::vector<double>& fr, int N) {
  double dp2 = 0, rp2 = 0, dpm = 0, df2 = 0, rf2 = 0, dfm = 0;
  for (int i = 0; i < N; ++i) {
    const double d = p[i] - pr[i];
    dp2 += d * d; rp2 += pr[i] * pr[i]; dpm = std::max(dpm, std::fabs(d));
    double dd = 0, rr = 0;
    for (int k = 0; k < 3; ++k) {
      const double e = f[3 * i + k] - fr[3 * i + k];
      dd += e * e; rr += fr[3 * i + k] * fr[3 * i + k];
    }
    df2 += dd; rf2 += rr; dfm = std::max(dfm, std::sqrt(dd));
  }
  Err e;
  e.pot_rms = std::sqrt(dp2 / rp2);
  e.pot_max = dpm / std::sqrt(rp2 / N);
  e.f_rms = std::sqrt(df2 / rf2);
  e.f_max = dfm / std::sqrt(rf2 / N);
  return e;
}

// One (F) evaluation for a precision pair given as "ff" | "dd" | "df" | "fd" (forward, backward).
struct FRun {
  int n = 0, nloc = 0, nbox = 0;
  double sigma = 0, kfit = 0, flops_box = 0, wall = 0;
  double t[S_NSTAGE];
};
template <typename TF, typename T>
void run_pair(const RbdmkTree& tree, const RbdmkNear& near, int l, int w, double sg, bool dm, unsigned flags,
              const Config& cfg, int nrun, std::vector<double>& pot, std::vector<double>& force,
              std::vector<FRun>& out) {
  FftBox<TF, T> fb;
  fb.setup(tree, near, l, w, sg, dm, flags);
  out.clear();
  for (int k = 0; k < nrun; ++k) {
    std::fill(pot.begin(), pot.end(), 0.0);
    std::fill(force.begin(), force.end(), 0.0);
    const double a = now_s();
    fb.run(tree, cfg.x.data(), cfg.q.data(), cfg.N, pot.data(), force.data());
    FRun r;
    r.wall = now_s() - a;
    r.n = fb.n; r.nloc = fb.nloc; r.nbox = fb.G.nbox; r.sigma = fb.sigma; r.kfit = fb.K.fit_err;
    r.flops_box = fb.flops_per_box();
    for (int s = 0; s < S_NSTAGE; ++s) r.t[s] = fb.t[s];
    out.push_back(r);
  }
}
void run_prec(const std::string& pr, const RbdmkTree& tree, const RbdmkNear& near, int l, int w, double sg, bool dm,
              unsigned flags, const Config& cfg, int nrun, std::vector<double>& pot, std::vector<double>& force,
              std::vector<FRun>& out) {
  if (pr == "ff") run_pair<float, float>(tree, near, l, w, sg, dm, flags, cfg, nrun, pot, force, out);
  else if (pr == "dd") run_pair<double, double>(tree, near, l, w, sg, dm, flags, cfg, nrun, pot, force, out);
  else if (pr == "df") run_pair<double, float>(tree, near, l, w, sg, dm, flags, cfg, nrun, pot, force, out);
  else if (pr == "fd") run_pair<float, double>(tree, near, l, w, sg, dm, flags, cfg, nrun, pot, force, out);
  else { std::fprintf(stderr, "bad precision pair %s\n", pr.c_str()); std::exit(1); }
}
std::vector<std::string> parse_slist(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) if (!t.empty()) out.push_back(t);
  return out;
}

// ------------------------------------------------------------------ (Hp) production head kernels
// The SHIPPING head path: inject_head (source) and eval_from_incoming (target), FP32
// RbdmkHeadScalar, vec mode 2 (AVX-512) where available, all near levels in one pass -- exactly
// how production calls them. The middle (upward sum + colleague twist + scatter) is the serial
// oracle cribbed verbatim from test_treeinject.cpp gate (c); it stands in for production's
// distributed tree pass, so it is timed separately and NOT counted in Hp's kernel time.
void hp_leaf_coords(const RbdmkTreeGeom& G, long long id, int c[3]) {
  const int lv = G.near_leaf_level();
  const int ny = G.ncell(lv, 1), nz = G.ncell(lv, 2);
  c[2] = (int) (id % nz);
  c[1] = (int) ((id / nz) % ny);
  c[0] = (int) (id / nz / ny);
}
template <class T>
void hp_leaves_to_level(const RbdmkTreeGeom& G, const RbdmkLeafField<T>& F, int l, int p,
                        std::vector<std::complex<T>>& Q) {
  const int lv = G.near_leaf_level();
  const long nb = (long) G.ncell(l, 0) * G.ncell(l, 1) * G.ncell(l, 2);
  Q.assign((size_t) nb * p, std::complex<T>(0, 0));
  const int sh = lv - l;
  for (long long id : F.occupied()) {
    int c[3];
    hp_leaf_coords(G, id, c);
    const long long b = G.node_id(l, c[0] >> sh, c[1] >> sh, c[2] >> sh);
    const std::complex<T>* blk = F.find(id, l);
    for (int s = 0; s < p; ++s) Q[(size_t) b * p + s] += blk[s];
  }
}
template <class T>
void hp_colleague_twist(const RbdmkTree& Tr, const RbdmkTreeGeom& G, const RbdmkNear& N, int l,
                        const std::vector<NearMode>& batch, const std::vector<std::complex<T>>& Q,
                        std::vector<std::complex<T>>& A) {
  const int p = (int) batch.size();
  const int nc[3] = {G.ncell(l, 0), G.ncell(l, 1), G.ncell(l, 2)};
  std::vector<std::complex<float>> tw;
  N.twist_factors(Tr, l, batch, tw);
  A.assign(Q.size(), std::complex<T>(0, 0));
  for (int i0 = 0; i0 < nc[0]; ++i0)
    for (int i1 = 0; i1 < nc[1]; ++i1)
      for (int i2 = 0; i2 < nc[2]; ++i2) {
        std::complex<T>* a = &A[(size_t) G.node_id(l, i0, i1, i2) * p];
        for (int d0 = -1; d0 <= 1; ++d0)
          for (int d1 = -1; d1 <= 1; ++d1)
            for (int d2 = -1; d2 <= 1; ++d2) {
              int j[3] = {i0 + d0, i1 + d1, i2 + d2};
              int nsh[3] = {0, 0, 0};
              for (int d = 0; d < 3; ++d) {
                if (j[d] < 0) { j[d] += nc[d]; nsh[d] = -1; }
                else if (j[d] >= nc[d]) { j[d] -= nc[d]; nsh[d] = 1; }
              }
              const std::complex<T>* src = &Q[(size_t) G.node_id(l, j[0], j[1], j[2]) * p];
              if (nsh[0] == 0 && nsh[1] == 0 && nsh[2] == 0) {
                for (int s = 0; s < p; ++s) a[s] += src[s];
              } else {
                const int shi = ((nsh[0] + 1) * 3 + (nsh[1] + 1)) * 3 + (nsh[2] + 1);
                const std::complex<float>* w = &tw[(size_t) shi * p];
                for (int s = 0; s < p; ++s) {
                  const double wr = (double) w[s].real(), wi = (double) w[s].imag();
                  const double sr = (double) src[s].real(), si = (double) src[s].imag();
                  a[s] += std::complex<T>((T) (wr * sr - wi * si), (T) (wr * si + wi * sr));
                }
              }
            }
      }
}
template <class T>
void hp_level_to_leaves(const RbdmkTreeGeom& G, int l, int p, const std::vector<std::complex<T>>& A,
                        const std::vector<long long>& leaves, RbdmkLeafField<T>& F) {
  const int lv = G.near_leaf_level();
  const int sh = lv - l;
  for (long long id : leaves) {
    int c[3];
    hp_leaf_coords(G, id, c);
    const long long b = G.node_id(l, c[0] >> sh, c[1] >> sh, c[2] >> sh);
    std::complex<T>* blk = F.block(id, l);
    for (int s = 0; s < p; ++s) blk[s] = A[(size_t) b * p + s];
  }
}
struct HpTimes { double inject = 0, mid = 0, eval = 0; };
// Runs the production head path over ALL near levels; returns stage times; accumulates pot/force.
HpTimes run_hprod(const RbdmkTree& Tr, const RbdmkNear& N, const Config& cfg, const std::vector<NearMode>& hb,
                  double* pot, double* force) {
  HpTimes ht;
  RbdmkTreeGeom G;
  const int pg[3] = {1, 1, 1};
  G.init(Tr.nroot, Tr.L, pg);
  const int L = G.nlev();
  const int ph = (int) hb.size();
  const int n = cfg.N;
  const double* xw = cfg.x.data();
  const double* prd = cfg.box;
  std::vector<long long> leaves;
  {
    const int lv = G.near_leaf_level();
    std::vector<char> seen((size_t) G.nnodes(lv), 0);
    for (int i = 0; i < n; ++i) {
      const long long id = G.node_id(lv, G.cell_of(lv, 0, xw[3 * i] / prd[0]),
                                     G.cell_of(lv, 1, xw[3 * i + 1] / prd[1]),
                                     G.cell_of(lv, 2, xw[3 * i + 2] / prd[2]));
      if (!seen[(size_t) id]) { seen[(size_t) id] = 1; leaves.push_back(id); }
    }
  }
  RbdmkLeafField<RbdmkHeadScalar> src, in;
  src.init(L, ph);
  in.init(L, ph);
  double a = now_s();
  src.begin_step();
  N.inject_head(G, xw, prd, cfg.q.data(), n, hb, src);
  ht.inject = now_s() - a;
  a = now_s();
  in.begin_step();
  for (long long id : leaves) in.block(id, 0);    // pre-activate (pointer-invalidation rule)
  for (int l = 0; l < L; ++l) {
    std::vector<std::complex<RbdmkHeadScalar>> Q, A;
    hp_leaves_to_level(G, src, l, ph, Q);
    hp_colleague_twist(Tr, G, N, l, hb, Q, A);
    hp_level_to_leaves(G, l, ph, A, leaves, in);
  }
  ht.mid = now_s() - a;
  a = now_s();
  std::vector<NearMode> none;
  N.eval_from_incoming(G, xw, prd, cfg.q.data(), n, none, hb, nullptr, &in, pot, force);
  ht.eval = now_s() - a;
  return ht;
}

void usage() {
  std::printf(
      "bench_fftbox --data FILE [--nz 4] [--npl 200] [--forcedepth D] [--eps 1e-3] [--head 6]\n"
      "  [--wlist 4,5,6,7,8] [--siglist 1.25,1.5] [--prec ff,dd,df,fd] [--fmode G|D|both]\n"
      "  [--levels all|0,1] [--time] [--reps 5] [--timew 6] [--timesig 1.25] [--measure]\n"
      "  [--skip_images] [--timeprec ff]\n"
      "  precision pair = (forward spread+r2c, backward coeffs+c2r+interp), f=float d=double\n");
}

}    // namespace

int main(int argc, char** argv) {
  std::string data;
  int nz = 4, npl = 200, force_depth = -1, head_n = 6, reps = 5;
  double eps = 1e-3;
  std::vector<int> wlist = {4, 5, 6, 7, 8};
  std::vector<double> siglist = {1.25, 1.5};
  std::string prec = "ff", fmode = "both", levels = "all", timeprec = "ff";
  bool do_time = false, measure = false, skip_images = false;
  std::vector<int> timew = {6};
  std::vector<double> timesig = {1.25};
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nxt = [&]() -> std::string { if (i + 1 >= argc) { usage(); std::exit(1); } return argv[++i]; };
    if (a == "--data") data = nxt();
    else if (a == "--nz") nz = std::atoi(nxt().c_str());
    else if (a == "--npl") npl = std::atoi(nxt().c_str());
    else if (a == "--forcedepth") force_depth = std::atoi(nxt().c_str());
    else if (a == "--eps") eps = std::atof(nxt().c_str());
    else if (a == "--head") head_n = std::atoi(nxt().c_str());
    else if (a == "--wlist") wlist = parse_ilist(nxt());
    else if (a == "--siglist") siglist = parse_dlist(nxt());
    else if (a == "--prec") prec = nxt();
    else if (a == "--fmode") fmode = nxt();
    else if (a == "--levels") levels = nxt();
    else if (a == "--time") do_time = true;
    else if (a == "--reps") reps = std::atoi(nxt().c_str());
    else if (a == "--timew") timew = parse_ilist(nxt());
    else if (a == "--timesig") timesig = parse_dlist(nxt());
    else if (a == "--measure") measure = true;
    else if (a == "--skip_images") skip_images = true;
    else if (a == "--timeprec") timeprec = nxt();
    else { usage(); return 1; }
  }
  if (data.empty()) { usage(); return 1; }
  const unsigned fflags = measure ? FFTW_MEASURE : FFTW_ESTIMATE;

  Config cfg;
  if (!parse_data_file(data, cfg)) return 1;
  const int N = cfg.N;
  // charge census: SPC/E must be exactly -0.8476 / +0.4238
  {
    long nO = 0, nH = 0, nother = 0;
    double qs = 0;
    for (int i = 0; i < N; ++i) {
      qs += cfg.q[i];
      if (std::fabs(cfg.q[i] + 0.8476) < 1e-6) ++nO;
      else if (std::fabs(cfg.q[i] - 0.4238) < 1e-6) ++nH;
      else ++nother;
    }
    std::printf("# config %s  N=%d  box=(%.6g,%.6g,%.6g)\n", data.c_str(), N, cfg.box[0], cfg.box[1], cfg.box[2]);
    std::printf("# charges: %ld at -0.8476, %ld at +0.4238, %ld other; sum q = %.3e\n", nO, nH, nother, qs);
    if (nother != 0 || nH != 2 * nO || std::fabs(qs) > 1e-6 * N) {
      std::fprintf(stderr, "FATAL: charge census is not SPC/E water -- wrong atom-style mapping?\n");
      return 1;
    }
  }

  const double rc = cfg.box[0] / nz;
  RbdmkTree tree;
  if (force_depth >= 0) {
    long prod = 1;
    for (int d = 0; d < 3; ++d) prod *= std::llround(cfg.box[d] / rc);
    const long synth = force_depth == 0 ? 1L : std::llround(prod * std::pow(2.0, 3.0 * force_depth - 1.5));
    tree.init_topology(cfg.box, rc, (int) synth, 1);
  } else {
    tree.init_topology(cfg.box, rc, N, npl);
  }
  RbdmkKernels K;
  K.init(eps, rc, tree.L);
  RbdmkNear near;
  near.init(K);
  std::vector<Image> I_E;
  tree.build_images(cfg.x.data(), N, I_E);
  const int nf = near.radius + 1;
  std::printf("# tree: rc=%.6g nroot=%d,%d,%d depth L=%d h_leaf=%.6g %s  |I_E|=%zu\n", rc, tree.nroot[0],
              tree.nroot[1], tree.nroot[2], tree.L, tree.hL, force_depth >= 0 ? "[depth FORCED]" : "(production npl rule)",
              I_E.size());
  std::printf("# near: eps=%g c=%.10g nf=%d radius=%d dkappa0=%.10g  P0=2pi/dkappa0=%.10g = %.10f h0\n", eps, K.c,
              nf, near.radius, near.dkappa0, 2 * M_PI / near.dkappa0, 2 * M_PI / near.dkappa0 / rc);
  std::vector<NearMode> fullhalf = near.half(), head;
  const int P = (int) fullhalf.size();
  for (auto& m : fullhalf) m.pi_pair = 1.0 / P;
  near.head_batch(head_n, head);
  std::printf("# |M_D+| = %d   |H(%d)| = %zu   full cube (2r+1)^3 = %d\n", P, head_n, head.size(),
              (2 * near.radius + 1) * (2 * near.radius + 1) * (2 * near.radius + 1));
  // The reference MUST go through the factorized fast path (eval_level_fast's own check).
  for (const auto& m : fullhalf)
    for (int d = 0; d < 3; ++d)
      if (m.kappa0[d] != near.dkappa0 * (double) m.m[d]) {
        std::fprintf(stderr, "FATAL: full-set batch is not factorizable -- R would take libm path\n");
        return 1;
      }
  if (P < 4) { std::fprintf(stderr, "FATAL: P<4 would delegate to eval_level\n"); return 1; }
  std::printf("# full-set batch: factorizable (kappa0 == dkappa0*m bit-exact for all %d), p>=4 -> fast path ASSERTED\n", P);

  std::vector<int> lv;
  if (levels == "all") for (int l = 0; l < tree.L; ++l) lv.push_back(l);
  else lv = parse_ilist(levels);
  if (tree.L == 0) { std::printf("# depth 0: no near levels\n"); return 0; }

  const std::vector<std::string> precs = parse_slist(prec), tprecs = parse_slist(timeprec);
  std::vector<bool> fms;     // true = D
  if (fmode == "G" || fmode == "both") fms.push_back(false);
  if (fmode == "D" || fmode == "both") fms.push_back(true);

  std::vector<double> pHsum(N, 0.0), fHsum(3 * (size_t) N, 0.0);    // sum_l H, the Hp check
  for (int l : lv) {
    std::printf("\n######## level l=%d  h_l=%.6g  P_l=%.6g (=%.6f h_l)  interior boxes %d^3=%d  atoms/box=%.1f\n", l,
                tree.h(l), 2 * M_PI / std::ldexp(near.dkappa0, l), 2 * M_PI / std::ldexp(near.dkappa0, l) / tree.h(l),
                tree.nroot[0] << l, (tree.nroot[0] << l) * (tree.nroot[1] << l) * (tree.nroot[2] << l),
                (double) N / ((tree.nroot[0] << l) * (tree.nroot[1] << l) * (tree.nroot[2] << l)));
    // ---- reference
    std::vector<double> pR(N, 0.0), fR(3 * N, 0.0);
    double tR_img = 0;
    if (!skip_images) {
      const double a = now_s();
      near.eval_level_fast(l, tree, I_E, cfg.x.data(), cfg.q.data(), N, fullhalf, pR.data(), fR.data());
      tR_img = now_s() - a;
    }
    // R(twist) is kept: it is what the timed R arm computes (bitwise), so it is the check
    // for that arm. R(images) is the FP64 reference for every accuracy number (the twist
    // factors are complex<float>, a ~1e-7 floor -- printed below).
    std::vector<double> pRt(N, 0.0), fRt(3 * N, 0.0);
    {
      const double a = now_s();
      std::vector<Image> none;
      near.eval_level_fast(l, tree, none, cfg.x.data(), cfg.q.data(), N, fullhalf, pRt.data(), fRt.data(),
                           nullptr, true);
      const double tt = now_s() - a;
      if (!skip_images) {
        const Err e = compare(pRt, fRt, pR, fR, N);
        std::printf("R(images) %.3f s, R(twist) %.3f s; twist vs images: pot rms %.2e max %.2e  force rms %.2e max %.2e\n",
                    tR_img, tt, e.pot_rms, e.pot_max, e.f_rms, e.f_max);
      } else {
        pR = pRt; fR = fRt;
        std::printf("R(twist) %.3f s  (images skipped; R := twist)\n", tt);
      }
    }
    // ---- head
    std::vector<double> pH(N, 0.0), fH(3 * N, 0.0);
    {
      std::vector<Image> none;
      near.eval_level_fast(l, tree, none, cfg.x.data(), cfg.q.data(), N, head, pH.data(), fH.data(), nullptr, true);
      for (int i = 0; i < N; ++i) pHsum[i] += pH[i];
      for (int k = 0; k < 3 * N; ++k) fHsum[k] += fH[k];
      const Err e = compare(pH, fH, pR, fR, N);
      std::printf("ACC level=%d arm=H(head%d,FP64 eval_level_fast) pot_rms=%.3e pot_max=%.3e f_rms=%.3e f_max=%.3e\n",
                  l, head_n, e.pot_rms, e.pot_max, e.f_rms, e.f_max);
    }
    // ---- F accuracy sweep
    for (const std::string& pr : precs)
      for (bool dm : fms)
        for (double sg : siglist)
          for (int w : wlist) {
            std::vector<double> pF(N, 0.0), fF(3 * N, 0.0);
            std::vector<FRun> fr;
            run_prec(pr, tree, near, l, w, sg, dm, FFTW_ESTIMATE, cfg, 1, pF, fF, fr);
            const Err e = compare(pF, fF, pR, fR, N);
            std::printf("ACC level=%d arm=F prec=%s force=%s sigma_req=%.2f n_g=%d sigma=%.3f w=%d kfit=%.1e "
                        "pot_rms=%.3e pot_max=%.3e f_rms=%.3e f_max=%.3e\n",
                        l, pr.c_str(), dm ? "D" : "G", sg, fr[0].n, fr[0].sigma, w, fr[0].kfit, e.pot_rms, e.pot_max,
                        e.f_rms, e.f_max);
            std::fflush(stdout);
          }

    if (!do_time) continue;
    // ---- timing: medians of reps
    std::printf("TIMING level=%d N=%d reps=%d (single thread; us/atom = wall/N)\n", l, N, reps);
    {
      std::vector<double> tr, th;
      std::vector<Image> none;
      for (int k = 0; k < reps; ++k) {
        std::vector<double> p(N, 0.0), f(3 * N, 0.0);
        double a = now_s();
        near.eval_level_fast(l, tree, none, cfg.x.data(), cfg.q.data(), N, fullhalf, p.data(), f.data(), nullptr, true);
        tr.push_back(now_s() - a);
        if (k == 0) {
          const Err e = compare(p, f, pRt, fRt, N);
          if (e.f_rms > 1e-12 || e.pot_rms > 1e-12) { std::fprintf(stderr, "R timing run disagrees with R(twist)\n"); return 1; }
        }
        std::fill(p.begin(), p.end(), 0.0); std::fill(f.begin(), f.end(), 0.0);
        a = now_s();
        near.eval_level_fast(l, tree, none, cfg.x.data(), cfg.q.data(), N, head, p.data(), f.data(), nullptr, true);
        th.push_back(now_s() - a);
        if (k == 0) {
          const Err e = compare(p, f, pH, fH, N);
          if (e.f_rms > 1e-12 || e.pot_rms > 1e-12) { std::fprintf(stderr, "H timing run disagrees with H\n"); return 1; }
        }
      }
      std::printf("TIME level=%d arm=R(full %d modes,twist) median_s=%.5f us_per_atom=%.4f  [min %.5f max %.5f]\n", l, P,
                  median(tr), 1e6 * median(tr) / N, *std::min_element(tr.begin(), tr.end()),
                  *std::max_element(tr.begin(), tr.end()));
      std::printf("TIME level=%d arm=H(head%d %zu modes,twist) median_s=%.5f us_per_atom=%.4f  [min %.5f max %.5f]\n", l,
                  head_n, head.size(), median(th), 1e6 * median(th) / N, *std::min_element(th.begin(), th.end()),
                  *std::max_element(th.begin(), th.end()));
      if (!skip_images) {
        std::vector<double> thi;
        for (int k = 0; k < reps; ++k) {
          std::vector<double> p(N, 0.0), f(3 * N, 0.0);
          const double a = now_s();
          near.eval_level_fast(l, tree, I_E, cfg.x.data(), cfg.q.data(), N, head, p.data(), f.data());
          thi.push_back(now_s() - a);
        }
        std::printf("TIME level=%d arm=H(head%d,images) median_s=%.5f us_per_atom=%.4f\n", l, head_n, median(thi),
                    1e6 * median(thi) / N);
      }
    }
    for (const std::string& pr : tprecs)
      for (bool dm : fms)
        for (double sg : timesig)
          for (int w : timew) {
            std::vector<double> p(N, 0.0), f(3 * N, 0.0);
            std::vector<FRun> fr;
            // run 0 = warm-up (page faults, first-touch); it is also the CHECKED run -- every
            // timed variant is compared against R before its time is printed.
            run_prec(pr, tree, near, l, w, sg, dm, fflags, cfg, reps + 1, p, f, fr);
            const Err e0 = compare(p, f, pR, fR, N);    // last run's output
            std::vector<double> tot;
            std::vector<std::vector<double>> st(S_NSTAGE);
            for (size_t k = 1; k < fr.size(); ++k) {
              tot.push_back(fr[k].wall);
              for (int s = 0; s < S_NSTAGE; ++s) st[s].push_back(fr[k].t[s]);
            }
            const FRun& r0 = fr[0];
            std::printf("TIME level=%d arm=F(%s,%s) sigma_req=%.2f n_g=%d sigma=%.3f w=%d nloc=%d boxes=%d "
                        "fft_flops/box=%.3e fft_flops/level=%.3e  CHECK pot_rms=%.2e pot_max=%.2e f_rms=%.2e f_max=%.2e\n",
                        l, pr.c_str(), dm ? "D:1 c2r+phi'" : "G:4 c2r", sg, r0.n, r0.sigma, w, r0.nloc, r0.nbox,
                        r0.flops_box, r0.flops_box * r0.nbox, e0.pot_rms, e0.pot_max, e0.f_rms, e0.f_max);
            std::printf("TIME level=%d arm=F(%s,%s,w=%d,sig=%.2f) median_s=%.5f us_per_atom=%.4f [min %.5f max %.5f] stages_us_per_atom:",
                        l, pr.c_str(), dm ? "D" : "G", w, sg, median(tot), 1e6 * median(tot) / N,
                        *std::min_element(tot.begin(), tot.end()), *std::max_element(tot.begin(), tot.end()));
            for (int s = 0; s < S_NSTAGE; ++s) std::printf(" %s=%.4f", stage_name[s], 1e6 * median(st[s]) / N);
            std::printf("\n");
            std::fflush(stdout);
          }
  }
  // ---- (Hp): the shipping FP32 head kernels, all near levels in one pass
  if ((int) lv.size() == tree.L) {
    std::vector<double> p(N, 0.0), f(3 * (size_t) N, 0.0);
    run_hprod(tree, near, cfg, head, p.data(), f.data());
    const Err e = compare(p, f, pHsum, fHsum, N);
    std::printf("\nACC all-levels arm=Hp(production head%d, %s, vec_mode=%d) vs sum_l H(FP64): pot_rms=%.3e pot_max=%.3e "
                "f_rms=%.3e f_max=%.3e\n", head_n, sizeof(RbdmkHeadScalar) == 4 ? "FP32" : "FP64",
                RbdmkNear::vec_mode(), e.pot_rms, e.pot_max, e.f_rms, e.f_max);
    if (e.f_rms > 1e-3) { std::fprintf(stderr, "FATAL: production head disagrees with eval_level_fast head\n"); return 1; }
    if (do_time) {
      std::vector<double> ti, tm, te;
      for (int k = 0; k < reps + 1; ++k) {
        std::fill(p.begin(), p.end(), 0.0);
        std::fill(f.begin(), f.end(), 0.0);
        const HpTimes ht = run_hprod(tree, near, cfg, head, p.data(), f.data());
        if (k == 0) continue;    // warm-up
        ti.push_back(ht.inject); tm.push_back(ht.mid); te.push_back(ht.eval);
      }
      std::printf("TIME all-levels(L=%d) arm=Hp(production head%d kernels) inject_us_per_atom=%.4f eval_us_per_atom=%.4f "
                  "kernels_us_per_atom=%.4f  [middle=serial test oracle, NOT counted: %.4f]\n", tree.L, head_n,
                  1e6 * median(ti) / N, 1e6 * median(te) / N, 1e6 * (median(ti) + median(te)) / N,
                  1e6 * median(tm) / N);
    }
  }
  return 0;
}
