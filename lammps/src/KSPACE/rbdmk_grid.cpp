#include "rbdmk_grid.h"

#include "rbdmk_near.h"
#include "rbdmk_tree.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

// ERRORS: this module is LAMMPS-free, so every fatal condition a user input can reach throws
// std::runtime_error("rbdmk grid: ...") and RBDMK::setup()/compute() map it to error->all /
// error->one (final review, Important 2) -- never std::abort, which bypassed the LAMMPS log
// and would be collective-unsafe at np > 1.
namespace LAMMPS_NS {
namespace {
[[noreturn]] void grid_fail(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void grid_fail(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  throw std::runtime_error(std::string("rbdmk grid: ") + buf);
}
}    // namespace

int rbdmk_next_smooth(int n) {    // smallest even 2^a 3^b 5^c 7^d >= n
  for (int m = std::max(2, n);; ++m) {
    if (m & 1) continue;
    int r = m;
    for (int p : {2, 3, 5, 7})
      while (r % p == 0) r /= p;
    if (r == 1) return m;
  }
}

// ------------------------------------------------------------------ ES kernel
double RbdmkESKernel::exact(double z) const {
  const double t = 2.0 * z / w;
  if (std::fabs(t) >= 1.0) return 0.0;
  return std::exp(beta * (std::sqrt(1.0 - t * t) - 1.0));
}

double RbdmkESKernel::exact_d(double z) const {    // d/dz
  const double t = 2.0 * z / w;
  if (std::fabs(t) >= 1.0) return 0.0;
  const double s = std::sqrt(1.0 - t * t);
  return std::exp(beta * (s - 1.0)) * beta * (-t / s) * (2.0 / w);
}

void RbdmkESKernel::init(int w_, double sigma) {
  // The padded SIMD tables are 8 or 16 lanes wide; a wider kernel has no table.
  if (w_ < 2 || w_ > 16) grid_fail("ES kernel width w=%d outside [2,16]", w_);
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
    // Plain Gaussian elimination with partial pivoting (tiny system).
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

void RbdmkESKernel::build_pad() {
  auto mk = [&](int WP, auto& dst) {
    dst.assign((size_t) (deg + 1) * WP, 0);
    for (int a = 0; a <= deg; ++a)
      for (int j = 0; j < std::min(w, WP); ++j) dst[(size_t) a * WP + j] = coef[(size_t) a * w + j];
  };
  mk(8, cpf8);
  mk(16, cpf16);
  mk(8, cpd8);
  mk(16, cpd16);
}

double RbdmkESKernel::ft(int k, int n) const {
  const int M = 4000;
  const double a = 0.5 * w, hth = (0.5 * M_PI) / M;
  double s = 0.0;
  for (int i = 0; i <= M; ++i) {
    const double th = i * hth;
    const double z = a * std::sin(th);
    const double f =
        std::exp(beta * (std::cos(th) - 1.0)) * std::cos(2.0 * M_PI * k * z / n) * a * std::cos(th);
    const double wt = (i == 0 || i == M) ? 1.0 : ((i & 1) ? 4.0 : 2.0);
    s += wt * f;
  }
  return 2.0 * s * hth / 3.0;
}

// ------------------------------------------------------------------ level geometry
int RbdmkGridGeom::nloc_for(int nn, int w) const {
  // local block: atoms of one box span h/hg = h n / P grid units; +w for the kernel, +4 margin
  return (int) std::ceil(h * nn / P) + w + 4;
}

void RbdmkGridGeom::init(const RbdmkTree& T, const RbdmkNear& near, int l_, double sigma_req,
                         double& sigma_out, int w) {
  r = near.radius;
  l = l_;
  for (int d = 0; d < 3; ++d) nint[d] = T.nroot[d] << l;
  nbox = nint[0] * nint[1] * nint[2];
  h = T.h(l);
  P = 2.0 * M_PI / std::ldexp(near.dkappa0, l);
  if (!(sigma_req > 0.0) || !(P > 0.0) || !(h > 0.0) || r < 0)
    grid_fail("invalid level %d geometry (sigma_req %g, P %g, h %g, r %d)", l, sigma_req, P, h, r);
  n = rbdmk_next_smooth((int) std::ceil(sigma_req * (2 * r + 1)));
  // Final review Important 2 (ruling Final-2): the local block of one box -- ceil(h/hg) + w + 4
  // points, growing with n since hg = P/n -- must not exceed the n-point period. At large eps
  // (r small) sigma_req (2r+1) alone gives n < nloc (eps 1e-2: n 18 < nloc 19 at w = 9), so
  // take the smallest smooth n >= max(n_requested, nloc(n)). nloc(n) ~ 0.30 n + w + 4 grows
  // slower than n, so the loop terminates in a step or two. Raising n only raises the actual
  // oversampling sigma = n/(2r+1), which the kernel is then built for (more accurate, not less).
  // At eps 1e-3 (w 9 and 10) and 1e-4 this changes nothing (n 24 and 30; test_grid asserts both).
  if (w > 0)
    for (int it = 0; nloc_for(n, w) > n; ++it) {
      if (it > 64) grid_fail("no grid size n with local block <= n (level %d, w %d)", l, w);
      n = rbdmk_next_smooth(std::max(n + 1, nloc_for(n, w)));
    }
  sigma_out = (double) n / (2 * r + 1);
  if (n < 2 * r + 1 + 1) grid_fail("grid too small (n=%d, r=%d)", n, r);
  hg = P / n;
}

int RbdmkGridGeom::box_of(const RbdmkTree& T, const double x[3], int b3[3], int* wrapmask) const {
  // TOLERANT wrap rule (controller ruling after Task 3). Production's wrap
  // xw = xi - prd*floor(xi/prd) maps xi = -1e-17 to xw == prd EXACTLY, and a wrapped
  // nextafter(prd,0) can floor-round up to the box count, so per axis
  //   b = floor(x/h);  b == nint  ->  b = 0  (periodic wrap; the atom is then at x - box[d],
  //                                           which RbdmkGridLevel::bin records in wrapmask)
  // and only x < 0 or x > box[d] -- genuinely unwrapped input -- is rejected (-1). The frame is
  // floor(x/h), not box_index's floor((x+rc)/h) - 2^l: the two agree except within roundoff of a
  // box face, where both are correct for their own coordinates.
  int m = 0;
  for (int d = 0; d < 3; ++d) {
    if (!(x[d] >= 0.0 && x[d] <= T.box[d])) return -1;
    long b = (long) std::floor(x[d] / h);
    if (b == nint[d]) {
      b = 0;
      m |= 1 << d;
    }
    if (b < 0 || b >= nint[d]) return -1;    // unreachable for 0 <= x <= box; kept as a guard
    b3[d] = (int) b;
  }
  if (wrapmask) *wrapmask = m;
  return (b3[0] * nint[1] + b3[1]) * nint[2] + b3[2];
}

int RbdmkGridGeom::origin(int bcoord, int w) const {
  return (int) std::floor(bcoord * h / hg) - (w / 2) - 1;
}

// ------------------------------------------------------------------ per-box pipeline
// Extracted from bench_fftbox.cpp's FftBox (D force variant only; the G variant -- 4 c2r --
// measured 0.79-0.95x the shipping head and is dropped, spec section 8). The arithmetic is the
// prototype's statement for statement, so the spike's accuracy/timing logs stay the A/B record.
namespace {
double grid_now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// FFTW precision traits. fftw3.h declares every precision's API; only linking needs libfftw3f,
// and RbdmkGridLevel's static_assert refuses a float instantiation without RBDMK_HAVE_FFTW3F.
template <typename X> struct GridFFTW;
template <> struct GridFFTW<float> {
  typedef fftwf_plan plan;
  typedef fftwf_complex cpx;
  static void* malloc(size_t n) { return fftwf_malloc(n); }
  static void free(void* p) { fftwf_free(p); }
  static plan r2c(int n, float* in, void* out, unsigned f) { return fftwf_plan_dft_r2c_3d(n, n, n, in, (cpx*) out, f); }
  static plan c2r(int n, void* in, float* out, unsigned f) { return fftwf_plan_dft_c2r_3d(n, n, n, (cpx*) in, out, f); }
  static void exec_r2c(plan p, float* in, void* out) { fftwf_execute_dft_r2c(p, in, (cpx*) out); }
  static void exec_c2r(plan p, void* in, float* out) { fftwf_execute_dft_c2r(p, (cpx*) in, out); }
  static void destroy(plan p) { fftwf_destroy_plan(p); }
};
template <> struct GridFFTW<double> {
  typedef fftw_plan plan;
  typedef fftw_complex cpx;
  static void* malloc(size_t n) { return fftw_malloc(n); }
  static void free(void* p) { fftw_free(p); }
  static plan r2c(int n, double* in, void* out, unsigned f) { return fftw_plan_dft_r2c_3d(n, n, n, in, (cpx*) out, f); }
  static plan c2r(int n, void* in, double* out, unsigned f) { return fftw_plan_dft_c2r_3d(n, n, n, (cpx*) in, out, f); }
  static void exec_r2c(plan p, double* in, void* out) { fftw_execute_dft_r2c(p, in, (cpx*) out); }
  static void exec_c2r(plan p, void* in, double* out) { fftw_execute_dft_c2r(p, (cpx*) in, out); }
  static void destroy(plan p) { fftw_destroy_plan(p); }
};
}    // namespace

const char* RbdmkGridStages::name(int s) {
  static const char* nm[S_NSTAGE] = {"bin", "spread", "fwdFFT", "deconv", "colleague+twist",
                                     "weight-fill", "invFFT", "interp"};
  return (s >= 0 && s < S_NSTAGE) ? nm[s] : "?";
}

template <typename TF, typename T> RbdmkGridLevel<TF, T>::~RbdmkGridLevel() { release(); }

template <typename TF, typename T> void RbdmkGridLevel<TF, T>::release() {
  typedef GridFFTW<TF> FF;
  typedef GridFFTW<T> F;
  if (pf_) FF::destroy(pf_);
  if (pb_) F::destroy(pb_);
  if (grid_) FF::free(grid_);
  if (spec_) FF::free(spec_);
  if (ogrid_) F::free(ogrid_);
  if (ospec_) F::free(ospec_);
  pf_ = nullptr; pb_ = nullptr;
  grid_ = nullptr; spec_ = nullptr; ogrid_ = nullptr; ospec_ = nullptr;
}

template <typename TF, typename T>
void RbdmkGridLevel<TF, T>::setup(const RbdmkTree& tree, const RbdmkNear& near, int l, int w,
                                  double sigma_req, unsigned fftw_flags) {
  typedef GridFFTW<TF> FF;
  typedef GridFFTW<T> F;
  release();
  if (w < 2 || w > 16) grid_fail("ES kernel width w=%d outside [2,16]", w);
  if (l < 0 || l >= tree.L) grid_fail("invalid near level %d (tree depth L=%d)", l, tree.L);
  geom_.init(tree, near, l, sigma_req, sigma_, w);    // n >= the local block (ruling Final-2)
  r_ = geom_.r;
  n_ = geom_.n;
  w_ = w;
  K_.init(w, sigma_);    // at the ACTUAL oversampling n/(2r+1)
  const int r = r_, n = n_;
  nh_ = n / 2 + 1;
  nc_ = (2 * r + 1) * (2 * r + 1) * (r + 1);
  // local block: atoms of one box span h/hg grid units; +w for the kernel, +4 margin
  nloc_ = geom_.nloc_for(n, w);
  if (nloc_ > n)    // invariant (geom_.init chose n >= nloc): wrapped indices stay distinct mod n
    grid_fail("local block %d > n %d (level %d, w %d)", nloc_, n, l, w);
  nlz_ = nloc_ + 16;
  WP_ = (w <= 8) ? 8 : 16;
  const int nc = nc_;
  const double kb = std::ldexp(near.dkappa0, l);

  // per-axis kernel FT
  std::vector<double> ph(2 * r + 1);
  for (int m = -r; m <= r; ++m) ph[m + r] = K_.ft(m, n);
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
  dec_.assign(nc, 0);
  wd_.assign(nc, 0);
  fidx_.assign(nc, 0);
  for (int mx = -r; mx <= r; ++mx)
    for (int my = -r; my <= r; ++my)
      for (int mz = 0; mz <= r; ++mz) {
        const int c = cidx(mx, my, mz);
        dec_[c] = (T) (1.0 / (ph[mx + r] * ph[my + r] * ph[mz + r]));
        const T wl = on[c] ? (T) RbdmkNear::a_level(a0c[c], l) : (T) 0;
        wd_[c] = wl * dec_[c];    // the prototype's (wl[c] * dec[c]), rounded in T
        const int ix = (mx + n) % n, iy = (my + n) % n;
        fidx_[c] = (ix * n + iy) * nh_ + mz;
      }
  // twists: tw[sh][c] = exp(-i kappa . L nvec), reduced in double like twist_factors
  tw_.assign((size_t) 27 * nc, C(1, 0));
  const double TWOPI = 6.283185307179586476925287;
  for (int a = -1; a <= 1; ++a)
    for (int b = -1; b <= 1; ++b)
      for (int cc = -1; cc <= 1; ++cc) {
        if (!a && !b && !cc) continue;
        const int sh = ((a + 1) * 3 + (b + 1)) * 3 + (cc + 1);
        for (int mx = -r; mx <= r; ++mx)
          for (int my = -r; my <= r; ++my)
            for (int mz = 0; mz <= r; ++mz) {
              double p = -(kb * mx * a * tree.box[0] + kb * my * b * tree.box[1] + kb * mz * cc * tree.box[2]);
              p = std::fmod(p, TWOPI);
              tw_[(size_t) sh * nc + cidx(mx, my, mz)] = C((T) std::cos(p), (T) std::sin(p));
            }
      }
  // half() order -> hemisphere index (a half mode with m_z < 0 is stored as -m)
  const std::vector<NearMode>& half = near.half();
  hidx_.assign(half.size(), 0);
  hconj_.assign(half.size(), 0);
  hmirror_.assign(half.size(), -1);
  for (size_t s = 0; s < half.size(); ++s) {
    const int* m = half[s].m;
    if (std::abs(m[0]) > r || std::abs(m[1]) > r || std::abs(m[2]) > r)
      grid_fail("half mode (%d,%d,%d) outside radius %d", m[0], m[1], m[2], r);
    const bool neg = m[2] < 0;
    hconj_[s] = neg ? 1 : 0;
    hidx_[s] = neg ? cidx(-m[0], -m[1], -m[2]) : cidx(m[0], m[1], m[2]);
    if (m[2] == 0 && (m[0] != 0 || m[1] != 0))
      hmirror_[s] = cidx(-m[0], -m[1], 0);
  }

  const size_t nr = (size_t) n * n * n, ncx = (size_t) n * n * nh_;
  grid_ = (TF*) FF::malloc(sizeof(TF) * nr);
  spec_ = FF::malloc(sizeof(typename FF::cpx) * ncx);
  ogrid_ = (T*) F::malloc(sizeof(T) * nr);
  ospec_ = F::malloc(sizeof(typename F::cpx) * ncx);
  if (!grid_ || !spec_ || !ogrid_ || !ospec_) grid_fail("fftw_malloc failed (n=%d)", n);
  pf_ = FF::r2c(n, grid_, spec_, fftw_flags);
  pb_ = F::c2r(n, ospec_, ogrid_, fftw_flags);
  if (!pf_ || !pb_) grid_fail("FFTW planning failed (n=%d)", n);
  Phi_.assign((size_t) geom_.nbox * nc, C(0, 0));
  spectrum_present_.assign(geom_.nbox, 0);
  A_.assign(nc, C(0, 0));
  loc_.assign((size_t) nloc_ * nloc_ * nlz_, 0);    // padding lanes stay 0 forever
  locS_.assign((size_t) nloc_ * nloc_ * nlz_, 0);
  wrapx_.assign(nloc_, 0);
  wrapy_.assign(nloc_, 0);
  wrapz_.assign(nloc_, 0);
  order_.clear();
  abox_.clear();
  start_.assign(geom_.nbox + 1, 0);
  reset_stage_seconds();
}

template <typename TF, typename T> void RbdmkGridLevel<TF, T>::box_coords(int b, int b3[3]) const {
  b3[2] = b % geom_.nint[2];
  b3[1] = (b / geom_.nint[2]) % geom_.nint[1];
  b3[0] = b / (geom_.nint[2] * geom_.nint[1]);
}

template <typename TF, typename T> void RbdmkGridLevel<TF, T>::set_wrap(int ox, int oy, int oz) {
  const int n = n_;
  for (int k = 0; k < nloc_; ++k) {
    wrapx_[k] = (((ox + k) % n) + n) % n;
    wrapy_[k] = (((oy + k) % n) + n) % n;
    wrapz_[k] = (((oz + k) % n) + n) % n;
  }
}

template <typename TF, typename T>
void RbdmkGridLevel<TF, T>::bin(const RbdmkTree& tree, const double* x, int n) {
  const double t0 = grid_now_s();
  const int nbox = geom_.nbox;
  abox_.resize(n);
  order_.resize(n);
  start_.assign(nbox + 1, 0);
  int b3[3];
  nwrap_ = 0;
  wrapm_.resize(n);
  for (int i = 0; i < n; ++i) {
    int wm = 0;
    abox_[i] = geom_.box_of(tree, &x[3 * i], b3, &wm);
    wrapm_[i] = (unsigned char) wm;
    if (wm) ++nwrap_;
    if (abox_[i] < 0)
      grid_fail("atom %d at (%.17g, %.17g, %.17g) is outside [0,box] = [0,%.17g] x [0,%.17g] x "
                "[0,%.17g] or bins outside the level-%d interior (lost or NaN coordinates?); the caller "
                "must wrap coordinates first",
                i, x[3 * i], x[3 * i + 1], x[3 * i + 2], tree.box[0], tree.box[1], tree.box[2], geom_.l);
    ++start_[abox_[i] + 1];
  }
  for (int b = 0; b < nbox; ++b) start_[b + 1] += start_[b];
  for (int b = 0; b < nbox; ++b) spectrum_present_[b] = start_[b] != start_[b + 1];
  {
    std::vector<int> fill(start_.begin(), start_.end() - 1);
    for (int i = 0; i < n; ++i) order_[fill[abox_[i]]++] = i;
  }
  t_[S_BIN] += grid_now_s() - t0;
}

// Spread atoms order_[a0..a1) of one box into the local block (origin ox,oy,oz).
template <typename TF, typename T>
template <int WP>
void RbdmkGridLevel<TF, T>::spread_atoms(const double* x, const double* q, int a0, int a1, int ox, int oy,
                                         int oz) {
  typedef typename VecT<TF, WP>::type V;
  const int w = w_, nloc = nloc_;
  TF* __restrict lg = locS_.data();
  const size_t nl2 = (size_t) nloc * nlz_;
  const double inv_hg = 1.0 / geom_.hg;
  const int* ord = order_.data();
  for (int a = a0; a < a1; ++a) {
    const int i = ord[a];
    int ix, iy, iz;
    const V sx = K_.template eval_pad<WP, TF>(x[3 * i] * inv_hg, ix);
    const V sy = K_.template eval_pad<WP, TF>(x[3 * i + 1] * inv_hg, iy);
    const V sz = K_.template eval_pad<WP, TF>(x[3 * i + 2] * inv_hg, iz);
    ix -= ox; iy -= oy; iz -= oz;
    if (ix < 0 || iy < 0 || iz < 0 || ix + w > nloc || iy + w > nloc || iz + w > nloc)
      grid_fail("spread stencil of atom %d outside the local block (internal invariant)", i);
    // Rows are updated in chunks of at most 64 bytes (one zmm): a 16-lane DOUBLE vector is
    // 128 bytes and GCC's generic lowering of it was measured 5x slower.
    constexpr int CW = (sizeof(TF) * WP > 64) ? (int) (64 / sizeof(TF)) : WP;
    constexpr int NCH = WP / CW;
    typedef typename VecT<TF, CW>::type VC;
    const V qsz = sz * (TF) q[i];
    VC qc[NCH];
    for (int k = 0; k < NCH; ++k) std::memcpy(&qc[k], (const TF*) &qsz + k * CW, sizeof(VC));
    for (int u = 0; u < w; ++u) {
      TF* __restrict plane = lg + (size_t) (ix + u) * nl2 + (size_t) iy * nlz_ + iz;
      const TF xu = sx[u];
      for (int v = 0; v < w; ++v) {
        TF* row = plane + (size_t) v * nlz_;
        const TF f = xu * sy[v];
        for (int k = 0; k < NCH; ++k) rbdmk_vstore(row + k * CW, rbdmk_vload<VC>(row + k * CW) + f * qc[k]);
      }
    }
  }
}

// Interpolate pot / force at atoms order_[a0..a1) from the gathered local block (D variant:
// pot with phi, grad with phi'). Lane-wise vector accumulators over (u,v), then ONE horizontal
// sum per output.
template <typename TF, typename T>
template <int WP>
void RbdmkGridLevel<TF, T>::interp_atoms(const double* x, const double* q, int a0, int a1, int ox, int oy,
                                         int oz, double* pot, double* force) {
  typedef typename VecT<T, WP>::type V;
  const int w = w_;
  const size_t nl2 = (size_t) nloc_ * nlz_;
  const T* L0 = loc_.data();
  const double inv_hg = 1.0 / geom_.hg;
  const int* ord = order_.data();
  for (int a = a0; a < a1; ++a) {
    const int i = ord[a];
    int ix, iy, iz;
    V kx, ky, kz, dx, dy, dz;
    K_.template eval_pad_d<WP, T>(x[3 * i] * inv_hg, ix, kx, dx);
    K_.template eval_pad_d<WP, T>(x[3 * i + 1] * inv_hg, iy, ky, dy);
    K_.template eval_pad_d<WP, T>(x[3 * i + 2] * inv_hg, iz, kz, dz);
    ix -= ox; iy -= oy; iz -= oz;
    const size_t base = (size_t) ix * nl2 + (size_t) iy * nlz_ + iz;
    const double qi = q[i];
    V c0 = kz * (T) 0, c1 = c0, c2 = c0;
    // c0 = sum kx ky g, c1 = sum dx ky g, c2 = sum kx dy g  (lane = z offset)
    for (int u = 0; u < w; ++u) {
      const T xu = kx[u], dxu = dx[u];
      for (int v = 0; v < w; ++v) {
        const V g = rbdmk_vload<V>(L0 + base + (size_t) u * nl2 + (size_t) v * nlz_);
        const T yv = ky[v];
        c0 += (xu * yv) * g;
        c1 += (dxu * yv) * g;
        c2 += (xu * dy[v]) * g;
      }
    }
    const T p = rbdmk_hsum<T, V, WP>(c0 * kz), gz = rbdmk_hsum<T, V, WP>(c0 * dz);
    const T gx = rbdmk_hsum<T, V, WP>(c1 * kz), gy = rbdmk_hsum<T, V, WP>(c2 * kz);
    // phi(i0+j-u): d/du = -phi'(z); d/dx = (1/hg) d/du. F = -q grad pot.
    const double sc = -1.0 / geom_.hg;
    pot[i] += (double) p;
    force[3 * i] += -qi * sc * (double) gx;
    force[3 * i + 1] += -qi * sc * (double) gy;
    force[3 * i + 2] += -qi * sc * (double) gz;
  }
}

template <typename TF, typename T>
void RbdmkGridLevel<TF, T>::forward_box(int b, const double* x, const double* q) {
  typedef GridFFTW<TF> FF;
  C* phi = &Phi_[(size_t) b * nc_];
  if (start_[b] == start_[b + 1]) {    // empty box
    std::fill(phi, phi + nc_, C(0, 0));
    return;
  }
  const double t0 = grid_now_s();
  int b3[3];
  box_coords(b, b3);
  const int ox = geom_.origin(b3[0], w_), oy = geom_.origin(b3[1], w_), oz = geom_.origin(b3[2], w_);
  const int nl = nloc_;
  const size_t nl2 = (size_t) nloc_ * nlz_, nr = (size_t) n_ * n_ * n_;
  TF* lg = locS_.data();
  std::fill(lg, lg + (size_t) nl * nl2, (TF) 0);
  if (WP_ == 8) spread_atoms<8>(x, q, start_[b], start_[b + 1], ox, oy, oz);
  else spread_atoms<16>(x, q, start_[b], start_[b + 1], ox, oy, oz);
  // wrap-add the local block into the periodic grid
  std::memset(grid_, 0, sizeof(TF) * nr);
  set_wrap(ox, oy, oz);
  for (int u = 0; u < nl; ++u)
    for (int v = 0; v < nl; ++v) {
      TF* g = grid_ + ((size_t) wrapx_[u] * n_ + wrapy_[v]) * n_;
      const TF* src = lg + (size_t) u * nl2 + (size_t) v * nlz_;
      for (int s = 0; s < nl; ++s) g[wrapz_[s]] += src[s];
    }
  const double t1 = grid_now_s();
  t_[S_SPREAD] += t1 - t0;
  FF::exec_r2c(pf_, grid_, spec_);
  const double t2 = grid_now_s();
  t_[S_FWD] += t2 - t1;
  const TF* sp = (const TF*) spec_;
  for (int c = 0; c < nc_; ++c) {
    const int f = fidx_[c];
    phi[c] = C((T) (sp[2 * f] * (TF) dec_[c]), (T) (sp[2 * f + 1] * (TF) dec_[c]));
  }
  t_[S_DECONV] += grid_now_s() - t2;
}

template <typename TF, typename T>
void RbdmkGridLevel<TF, T>::store_coef(int b, const C* in) {
  std::memcpy(&Phi_[(size_t)b * nc_], in, nc_ * sizeof(C));
  spectrum_present_[b] = 1;
}

template <typename TF, typename T> void RbdmkGridLevel<TF, T>::coef_half(int b, C* out) const {
  const C* phi = coef(b);
  const int nh = nhalf();
  for (int s = 0; s < nh; ++s) {
    const C z = phi[hidx_[s]];
    out[s] = hconj_[s] ? std::conj(z) : z;
  }
}

template <typename TF, typename T>
void RbdmkGridLevel<TF, T>::store_coef_half(int b, const C* in) {
  C* phi = &Phi_[(size_t) b * nc_];
  std::fill(phi, phi + nc_, C(0, 0));
  for (int s = 0; s < nhalf(); ++s) {
    phi[hidx_[s]] = hconj_[s] ? std::conj(in[s]) : in[s];
    if (hmirror_[s] >= 0) phi[hmirror_[s]] = std::conj(in[s]);
  }
  spectrum_present_[b] = 1;
}

template <typename TF, typename T> void RbdmkGridLevel<TF, T>::aggregate_box(int b) {
  const double t0 = grid_now_s();
  const int nc = nc_;
  std::fill(A_.begin(), A_.end(), C(0, 0));
  int bb[3];
  box_coords(b, bb);
  for (int da = -1; da <= 1; ++da)
    for (int db = -1; db <= 1; ++db)
      for (int dc = -1; dc <= 1; ++dc) {
        const int dd[3] = {da, db, dc};
        int src[3], nv[3];
        for (int d = 0; d < 3; ++d) {
          int ci = bb[d] + dd[d];
          nv[d] = 0;
          if (ci < 0) { ci += geom_.nint[d]; nv[d] = -1; }
          else if (ci >= geom_.nint[d]) { ci -= geom_.nint[d]; nv[d] = 1; }
          src[d] = ci;
        }
        const int sb = (src[0] * geom_.nint[1] + src[1]) * geom_.nint[2] + src[2];
        if (!spectrum_present_[sb]) continue;
        const C* ph = &Phi_[(size_t) sb * nc];
        if (!nv[0] && !nv[1] && !nv[2]) {
          for (int c = 0; c < nc; ++c) A_[c] += ph[c];
        } else {
          const int sh = ((nv[0] + 1) * 3 + (nv[1] + 1)) * 3 + (nv[2] + 1);
          const C* tv = &tw_[(size_t) sh * nc];
          // explicit complex multiply: std::complex operator* goes through __mulsc3
          // (C99 Annex G inf/nan handling) without -fcx-limited-range
          T* Ar = reinterpret_cast<T*>(A_.data());
          const T* pr = reinterpret_cast<const T*>(ph);
          const T* tr = reinterpret_cast<const T*>(tv);
          for (int c = 0; c < nc; ++c) {
            const T a = tr[2 * c], bq = tr[2 * c + 1], x0 = pr[2 * c], y0 = pr[2 * c + 1];
            Ar[2 * c] += a * x0 - bq * y0;
            Ar[2 * c + 1] += a * y0 + bq * x0;
          }
        }
      }
  t_[S_TWIST] += grid_now_s() - t0;
}

template <typename TF, typename T>
void RbdmkGridLevel<TF, T>::backward_box(int b, const double* x, const double* q, double* pot,
                                         double* force) {
  typedef GridFFTW<T> F;
  if (start_[b] == start_[b + 1]) return;    // no targets
  const double t1 = grid_now_s();
  // weight-fill the half spectrum: a_{l,m} dec_m A_m (complex x real, written out)
  const size_t ncx = (size_t) n_ * n_ * nh_;
  std::memset(ospec_, 0, sizeof(typename F::cpx) * ncx);
  {
    T* s0 = (T*) ospec_;
    const T* Ar = reinterpret_cast<const T*>(A_.data());
    for (int c = 0; c < nc_; ++c) {
      const T wd = wd_[c];
      s0[2 * fidx_[c]] = Ar[2 * c] * wd;
      s0[2 * fidx_[c] + 1] = Ar[2 * c + 1] * wd;
    }
  }
  const double t2 = grid_now_s();
  t_[S_FILL] += t2 - t1;
  F::exec_c2r(pb_, ospec_, ogrid_);
  const double t3 = grid_now_s();
  t_[S_INV] += t3 - t2;
  // gather the local block
  int b3[3];
  box_coords(b, b3);
  const int ox = geom_.origin(b3[0], w_), oy = geom_.origin(b3[1], w_), oz = geom_.origin(b3[2], w_);
  set_wrap(ox, oy, oz);
  const int nl = nloc_;
  const size_t nl2 = (size_t) nloc_ * nlz_;
  T* dst = loc_.data();
  for (int u = 0; u < nl; ++u)
    for (int v = 0; v < nl; ++v) {
      const T* g = ogrid_ + ((size_t) wrapx_[u] * n_ + wrapy_[v]) * n_;
      T* d = dst + (size_t) u * nl2 + (size_t) v * nlz_;
      for (int s = 0; s < nl; ++s) d[s] = g[wrapz_[s]];
    }
  if (WP_ == 8) interp_atoms<8>(x, q, start_[b], start_[b + 1], ox, oy, oz, pot, force);
  else interp_atoms<16>(x, q, start_[b], start_[b + 1], ox, oy, oz, pot, force);
  t_[S_INTERP] += grid_now_s() - t3;
}

template <typename TF, typename T>
const double* RbdmkGridLevel<TF, T>::binned_coords(const RbdmkTree& tree, const double* x, int n) {
  if (nwrap_ == 0) return x;
  xb_.assign(x, x + 3 * (size_t) n);
  for (int i = 0; i < n; ++i)
    if (wrapm_[i])
      for (int d = 0; d < 3; ++d)
        if (wrapm_[i] & (1 << d)) xb_[3 * i + d] -= tree.box[d];
  return xb_.data();
}

template <typename TF, typename T>
void RbdmkGridLevel<TF, T>::evaluate(const RbdmkTree& tree, const double* x, const double* q, int n,
                                     double* pot, double* force) {
  reset_stage_seconds();
  bin(tree, x, n);
  x = binned_coords(tree, x, n);    // == x unless bin() wrapped an atom at the top face into box 0
  const int nbox = geom_.nbox;
  for (int b = 0; b < nbox; ++b)
    if (start_[b] != start_[b + 1]) forward_box(b, x, q);
  for (int b = 0; b < nbox; ++b) {
    if (start_[b] == start_[b + 1]) continue;
    aggregate_box(b);
    backward_box(b, x, q, pot, force);
  }
}

// The two production instantiations: <float,float> (production; needs RBDMK_HAVE_FFTW3F) and
// <double,double> (oracle).
template class RbdmkGridLevel<float, float>;
template class RbdmkGridLevel<double, double>;

}    // namespace LAMMPS_NS
