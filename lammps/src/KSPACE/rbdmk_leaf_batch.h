// Optional single-rank leaf injection for the exact head. No communication.
#ifndef LMP_RBDMK_LEAF_BATCH_H
#define LMP_RBDMK_LEAF_BATCH_H
#include "rbdmk_head_tensor.h"
#include <array>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(RBDMK_LEAF_BLAS) && defined(RBDMK_HAVE_AVX512_TARGET) && \
    !defined(RBDMK_HEAD_FP64_ORACLE)
#include <cblas.h>
namespace LAMMPS_NS {
// Opt in per process. The measured 32-particle panel fits the hot phase tables
// on the target CPU and fixes the contraction order for reproducible comparisons.
constexpr int leaf_batch_width = 32;
inline bool leaf_batch_enabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("RBDMK_LEAF_BATCH");
    return v && std::strcmp(v, "1") == 0;
  }();
  return enabled;
}
struct LeafBatchScratch {
  std::vector<double> base_re, base_im;
  std::vector<float> axis, x, yz, modes, row_axes;
  void prepare(int b, int nx, int ny, int nz, int ld, int levels) {
    base_re.resize(3 * b);
    base_im.resize(3 * b);
    axis.resize(2 * size_t(nx + ny + nz) * b);
    row_axes.resize(2 * size_t(ny + nz));
    x.resize(4 * size_t(nx) * b);
    yz.resize(2 * size_t(b) * ld);
    modes.resize(2 * size_t(nx) * ld * levels);
  }
};

RBDMK_TGT_AVX512 inline void leaf_vector_powers(const double* cosines, const double* sines, int n,
                                                int b, int lo, int hi, float* real, float* imag) {
  for (int a = 0; a < n; a += 8) {
    const int live = std::min(8, n - a);
    const __mmask8 mask = (__mmask8)((1u << live) - 1u);
    const auto c = _mm512_maskz_loadu_pd(mask, cosines + a);
    const auto s = _mm512_maskz_loadu_pd(mask, sines + a);
    __m512d re = _mm512_set1_pd(1.), im = _mm512_setzero_pd();
    for (int k = 0; k <= std::max(hi, -lo); ++k) {
      const auto rr = _mm512_cvtpd_ps(re), ii = _mm512_cvtpd_ps(im);
      if (k <= hi) {
        _mm256_mask_storeu_ps(real + (k - lo) * b + a, mask, rr);
        _mm256_mask_storeu_ps(imag + (k - lo) * b + a, mask, ii);
      }
      if (k && -k >= lo) {
        _mm256_mask_storeu_ps(real + (-k - lo) * b + a, mask, rr);
        _mm256_mask_storeu_ps(imag + (-k - lo) * b + a, mask,
                              _mm256_sub_ps(_mm256_setzero_ps(), ii));
      }
      const auto nr = _mm512_sub_pd(_mm512_mul_pd(re, c), _mm512_mul_pd(im, s));
      im = _mm512_add_pd(_mm512_mul_pd(re, s), _mm512_mul_pd(im, c));
      re = nr;
    }
  }
}
RBDMK_TGT_AVX512 inline void leaf_seed_phases(double scale, const double* pos, const int* order,
                                              int n, int axis, double* c, double* s) {
  for (int a = 0; a < n; a += 8) {
    const int live = std::min(8, n - a);
    alignas(64) double angles[8] = {};
    for (int j = 0; j < live; ++j) angles[j] = scale * pos[3 * size_t(order[a + j]) + axis];
#ifdef __INTEL_LLVM_COMPILER
    __m512d cv;
    const auto sv = _mm512_sincos_pd(&cv, _mm512_load_pd(angles));
    const __mmask8 mask = (__mmask8)((1u << live) - 1u);
    _mm512_mask_storeu_pd(c + a, mask, cv);
    _mm512_mask_storeu_pd(s + a, mask, sv);
#else
    for (int j = 0; j < live; ++j) {
      c[a + j] = std::cos(angles[j]);
      s[a + j] = std::sin(angles[j]);
    }
#endif
  }
}
struct LeafTailPanel {
  const int* lo;
  const int* hi;
  std::vector<std::array<int, 3>> slots;
  float* real;
  float* imag;
};
// The random tail is sparse. Use the very same per-particle axis powers as
// the dense head, but visit only the sampled modes, in their original order.
RBDMK_TGT_AVX512 inline void leaf_tail_contract(const LeafTailPanel& tail, int level, int b, int n,
                                                float* const* real, float* const* imag,
                                                const float* charge) {
  const size_t p = tail.slots.size();
  for (size_t k = 0; k < p; ++k) {
    const auto& slot = tail.slots[k];
    auto sumr = _mm512_setzero_ps(), sumi = sumr;
    for (int a = 0; a < n; a += 16) {
      const auto mask = (__mmask16)((1u << std::min(16, n - a)) - 1u);
      const auto xr = _mm512_maskz_loadu_ps(mask, real[0] + slot[0] * b + a);
      const auto xi = _mm512_maskz_loadu_ps(mask, imag[0] + slot[0] * b + a);
      const auto yr = _mm512_maskz_loadu_ps(mask, real[1] + slot[1] * b + a);
      const auto yi = _mm512_maskz_loadu_ps(mask, imag[1] + slot[1] * b + a);
      const auto zr = _mm512_maskz_loadu_ps(mask, real[2] + slot[2] * b + a);
      const auto zi = _mm512_maskz_loadu_ps(mask, imag[2] + slot[2] * b + a);
      const auto q = _mm512_maskz_loadu_ps(mask, charge + a);
      const auto re = _mm512_fnmadd_ps(xi, yi, _mm512_mul_ps(xr, yr));
      const auto im = _mm512_fmadd_ps(xr, yi, _mm512_mul_ps(xi, yr));
      sumr = _mm512_fmadd_ps(q, _mm512_fnmadd_ps(im, zi, _mm512_mul_ps(re, zr)), sumr);
      sumi = _mm512_fmadd_ps(q, _mm512_fmadd_ps(im, zr, _mm512_mul_ps(re, zi)), sumi);
    }
    tail.real[level * p + k] += _mm512_reduce_add_ps(sumr);
    tail.imag[level * p + k] += _mm512_reduce_add_ps(sumi);
  }
}
inline void leaf_batched_head(LeafBatchScratch& w, int first, int end, const int* order,
                              const double* pos, const double* q, const int* lo, const int* hi,
                              double spacing, int levels, const std::vector<RbdmkModeRun>& runs,
                              int p, float* ar, float* ai, const LeafTailPanel* tail = nullptr) {
  constexpr int b = leaf_batch_width;
  const int nx = hi[0] - lo[0] + 1, ny = hi[1] - lo[1] + 1, nz = hi[2] - lo[2] + 1;
  const int nyz = ny * nz, ld = (nyz + 15) / 16 * 16;
  const size_t matrix = size_t(2) * nx * ld;
  w.prepare(b, nx, ny, nz, ld, levels);
  const int* plo = tail ? tail->lo : lo;
  const int* phi = tail ? tail->hi : hi;
  if (tail)
    w.axis.resize(2 * size_t(b) * (phi[0] - plo[0] + phi[1] - plo[1] + phi[2] - plo[2] + 3));
  std::array<float, leaf_batch_width> charges;
  std::fill(w.modes.begin(), w.modes.end(), 0.f);
  for (int start = first; start < end; start += b) {
    const int n = std::min(b, end - start);
    if (tail)
      for (int a = 0; a < n; ++a) charges[a] = float(q[order[start + a]]);
    for (int l = 0; l < levels; ++l) {
      size_t off = 0;
      float *tab[3], *imag[3];
      for (int k = 0; k < 3; ++k) {
        double *c = w.base_re.data() + k * b, *s = w.base_im.data() + k * b;
        // Refresh periodically to bound error in arbitrarily deep trees.
        if (l % 3 == 0) {
          const double scale = -std::ldexp(spacing, l);
          leaf_seed_phases(scale, pos, order + start, n, k, c, s);
        } else {
          for (int a = 0; a < n; ++a) {
            const double old = c[a];
            c[a] = old * old - s[a] * s[a];
            s[a] = 2 * old * s[a];
          }
        }
        const size_t count = size_t(phi[k] - plo[k] + 1) * b;
        tab[k] = w.axis.data() + off;
        imag[k] = tab[k] + count;
        off += 2 * count;
        leaf_vector_powers(c, s, n, b, plo[k], phi[k], tab[k], imag[k]);
      }
      if (tail) {
        leaf_tail_contract(*tail, l, b, n, tab, imag, charges.data());
        for (int k = 0; k < 3; ++k) {
          tab[k] += (lo[k] - plo[k]) * b;
          imag[k] += (lo[k] - plo[k]) * b;
        }
      }
      for (int ix = 0; ix < nx; ++ix) {
        float* row = w.x.data() + 4 * size_t(ix) * b;
        for (int a = 0; a < n; ++a) {
          const float charge = float(q[order[start + a]]);
          const float x = charge * tab[0][ix * b + a], y = charge * imag[0][ix * b + a];
          row[a] = x;
          row[2 * b + a] = y;
          row[b + a] = -y;
          row[3 * b + a] = x;
        }
      }
      // Transpose the two small axis tables as we form the contiguous yz panel.
      for (int a = 0; a < n; ++a) {
        float* zr = w.yz.data() + size_t(a) * ld;
        float* zi = w.yz.data() + size_t(b + a) * ld;
        float* yr = w.row_axes.data();
        float* yi = yr + ny;
        float* cr = yi + ny;
        float* ci = cr + nz;
        for (int j = 0; j < ny; ++j) {
          yr[j] = tab[1][j * b + a];
          yi[j] = imag[1][j * b + a];
        }
        for (int j = 0; j < nz; ++j) {
          cr[j] = tab[2][j * b + a];
          ci[j] = imag[2][j * b + a];
        }
        rbdmk_head_yz_build_avx512(ny, nz, yr, yi, cr, ci, zr, zi);
      }
      float* dst = w.modes.data() + size_t(l) * matrix;
      // X contains [q*xr,-q*xi] / [q*xi,q*xr] rows. YZ contains
      // real and imaginary phase panels. This one real GEMM produces the
      // real and imaginary head coefficients for every x and yz combination.
      if (n == b) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 2 * nx, nyz, 2 * b, 1.f, w.x.data(),
                    2 * b, w.yz.data(), ld, 1.f, dst, ld);
      } else {
        // The unused lanes in a partial tile precede the imaginary panel.
        // Two products use exactly the live particles in each half.
        for (int half = 0; half < 2; ++half)
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 2 * nx, nyz, n, 1.f,
                      w.x.data() + half * b, 2 * b, w.yz.data() + size_t(half) * b * ld, ld, 1.f,
                      dst, ld);
      }
    }
  }
  for (int l = 0; l < levels; ++l) {
    const float* src = w.modes.data() + size_t(l) * matrix;
    for (const auto& run : runs) {
      const float* real = src + 2 * size_t(run.ix) * ld + run.jyz;
      std::copy_n(real, run.len, ar + size_t(l) * p + run.s0);
      std::copy_n(real + ld, run.len, ai + size_t(l) * p + run.s0);
    }
  }
}
}  // namespace LAMMPS_NS
#endif
#endif
