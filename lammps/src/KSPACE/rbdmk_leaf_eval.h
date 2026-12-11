// Particle-batched evaluation of the incoming leaf expansions.
#ifndef LMP_RBDMK_LEAF_EVAL_H
#define LMP_RBDMK_LEAF_EVAL_H
#include "rbdmk_leaf_batch.h"
#if defined(RBDMK_LEAF_BLAS) && defined(RBDMK_HAVE_AVX512_TARGET) &&                               \
    !defined(RBDMK_HEAD_FP64_ORACLE)
namespace LAMMPS_NS {

// Explicit masked gathers also handle the final 1--7 particles of a leaf.
RBDMK_TGT_AVX512 inline void eval_seed_axis(double scale, const double* pos, const int* order,
                                            int n, int axis, double* cosine, double* sine) {
  for (int a = 0; a < n; a += 8) {
    const int lanes = std::min(8, n - a);
    const auto live = static_cast<__mmask8>((1u << lanes) - 1);
    const auto ids = _mm512_cvtepi32_epi64(_mm256_maskz_loadu_epi32(live, order + a));
    const auto offsets =
        _mm512_add_epi64(_mm512_add_epi64(ids, _mm512_slli_epi64(ids, 1)), _mm512_set1_epi64(axis));
    const auto x = _mm512_mask_i64gather_pd(_mm512_setzero_pd(), live, offsets, pos, 8);
    const auto angle = _mm512_mul_pd(_mm512_set1_pd(scale), x);
#ifdef __INTEL_LLVM_COMPILER
    __m512d c;
    const auto s = _mm512_sincos_pd(&c, angle);
    _mm512_mask_storeu_pd(cosine + a, live, c);
    _mm512_mask_storeu_pd(sine + a, live, s);
#else
    alignas(64) double values[8];
    _mm512_store_pd(values, angle);
    for (int k = 0; k < lanes; ++k) {
      cosine[a + k] = std::cos(values[k]);
      sine[a + k] = std::sin(values[k]);
    }
#endif
  }
}

// Particle-major lanes within each axis/mode row. Base phases use FP64 and
// are refreshed from coordinates every three levels to bound recurrence drift.
struct LeafEvalPhases {
  int width, lo[3], hi[3];
  std::vector<double> base;
  std::vector<float> phases;
  float *re[3], *im[3];
  LeafEvalPhases(int width_in, const int* lower, const int* upper)
      : width(width_in), base(6 * width) {
    size_t count = 0;
    for (int k = 0; k < 3; ++k) {
      lo[k] = lower[k];
      hi[k] = upper[k];
      count += size_t(hi[k] - lo[k] + 1) * width;
    }
    phases.resize(2 * count);
    size_t off = 0;
    for (int k = 0; k < 3; ++k) {
      size_t row = size_t(hi[k] - lo[k] + 1) * width;
      re[k] = phases.data() + off;
      im[k] = re[k] + row;
      off += 2 * row;
    }
  }
  void fill(int level, double spacing, const double* pos, const int* order, int n) {
    for (int k = 0; k < 3; ++k) {
      double* c = base.data() + 2 * k * width;
      double* s = c + width;
      if (level % 3 == 0)
        eval_seed_axis(std::ldexp(spacing, level), pos, order, n, k, c, s);
      else
        for (int a = 0; a < n; ++a) {
          const double x = c[a], y = s[a];
          c[a] = x * x - y * y;
          s[a] = 2 * x * y;
        }
      leaf_vector_powers(c, s, n, width, lo[k], hi[k], re[k], im[k]);
    }
  }
};

// Fold positive and negative z frequencies in each (kx,ky) run. Coincident
// indices add their own weighted coefficients, including sampled multiplicity.
struct LeafEvalPanel {
  int width, nzabs, depth;
  std::vector<float> weights, basis;
  LeafEvalPanel(int b, int maxz, int nr, int levels)
      : width(b), nzabs(maxz), depth(1 + 2 * maxz), weights(size_t(levels) * 2 * nr * depth),
        basis(size_t(depth) * 2 * b) {}
  void pack(int level, int nr, const RbdmkHeadEvalRun* runs, const int* iz, int zlo,
            const float* ar, const float* ai) {
    float* dest = weights.data() + size_t(level) * 2 * nr * depth;
    for (int r = 0; r < nr; ++r) {
      float* cr = dest + size_t(2 * r) * depth;
      float* ci = cr + depth;
      std::fill(cr, ci + depth, 0.f);
      for (int s = runs[r].s0; s < runs[r].s0 + runs[r].len; ++s) {
        const int m = iz[s] + zlo;
        if (!m) {
          cr[0] += ar[s];
          ci[0] += ai[s];
          continue;
        }
        const int j = 2 * std::abs(m) - 1;
        const float sign = m < 0 ? -1.f : 1.f;
        cr[j] += ar[s];
        ci[j] += ai[s];
        cr[j + 1] -= sign * ai[s];
        ci[j + 1] += sign * ar[s];
      }
    }
  }
  RBDMK_TGT_AVX512 void head(int level, const LeafEvalPhases& phase, int n, double scale, int nr,
                             const RbdmkHeadEvalRun* runs, const int* hlo, const float* kx,
                             const float* ky, float* out) {
    const int columns = std::min(width, ((n + 15) / 16) * 16);
    const int stride = 2 * columns;
    // Combine +m and -m into one cosine/sine pair, evaluated together with its negative z
    // derivative.
    for (int m = 1; m <= nzabs; ++m) {
      const bool positive = m <= phase.hi[2];
      const int slot = (positive ? m : -m) - phase.lo[2];
      const float sign = positive ? 1.f : -1.f;
      const float wave = float(scale * m);
      const float* zr = phase.re[2] + slot * width;
      const float* zi = phase.im[2] + slot * width;
      float* c = basis.data() + (2 * m - 1) * stride;
      float* s = c + stride;
      for (int a = 0; a < columns; ++a) {
        c[a] = zr[a];
        s[a] = sign * zi[a];
        c[columns + a] = wave * s[a];
        s[columns + a] = -wave * c[a];
      }
    }
    const float* weights_l = weights.data() + size_t(level) * 2 * nr * depth;
    for (int a = 0; a < n; a += 16) {
      __m512 pot = _mm512_setzero_ps(), fx = pot, fy = pot, fz = pot;
      for (int r = 0; r < nr; ++r) {
        const auto& run = runs[r];
        const int ix = run.ix + hlo[0] - phase.lo[0], iy = run.iy + hlo[1] - phase.lo[1];
        const auto xr = _mm512_loadu_ps(phase.re[0] + ix * width + a),
                   xi = _mm512_loadu_ps(phase.im[0] + ix * width + a);
        const auto yr = _mm512_loadu_ps(phase.re[1] + iy * width + a),
                   yi = _mm512_loadu_ps(phase.im[1] + iy * width + a);
        const auto wr = _mm512_fnmadd_ps(xi, yi, _mm512_mul_ps(xr, yr));
        const auto wi = _mm512_fmadd_ps(xi, yr, _mm512_mul_ps(xr, yi));
        __m512 re, im, dzr, dzi;
        // Keep the four z-sums in registers. A cosine/sine row supplies both its phase
        // contribution and its derivative to a whole SIMD group of particles.
        const float* cr = weights_l + size_t(2 * r) * depth;
        const float* ci = cr + depth;
        re = _mm512_set1_ps(cr[0]);
        im = _mm512_set1_ps(ci[0]);
        dzr = _mm512_setzero_ps();
        dzi = dzr;
        for (int j = 1; j < depth; ++j) {
          const auto v0 = _mm512_loadu_ps(basis.data() + j * stride + a);
          const auto dv = _mm512_loadu_ps(basis.data() + j * stride + columns + a);
          const auto rr = _mm512_set1_ps(cr[j]), ii = _mm512_set1_ps(ci[j]);
          re = _mm512_fmadd_ps(rr, v0, re);
          im = _mm512_fmadd_ps(ii, v0, im);
          dzr = _mm512_fmadd_ps(rr, dv, dzr);
          dzi = _mm512_fmadd_ps(ii, dv, dzi);
        }
        pot = _mm512_add_ps(pot, _mm512_fnmadd_ps(wi, im, _mm512_mul_ps(wr, re)));
        const auto imag = _mm512_fmadd_ps(wi, re, _mm512_mul_ps(wr, im));
        fx = _mm512_fmadd_ps(_mm512_set1_ps(kx[run.s0]), imag, fx);
        fy = _mm512_fmadd_ps(_mm512_set1_ps(ky[run.s0]), imag, fy);
        fz = _mm512_add_ps(fz, _mm512_fnmadd_ps(wi, dzi, _mm512_mul_ps(wr, dzr)));
      }
      _mm512_storeu_ps(out + a, pot);
      _mm512_storeu_ps(out + width + a, fx);
      _mm512_storeu_ps(out + 2 * width + a, fy);
      _mm512_storeu_ps(out + 3 * width + a, fz);
    }
  }
};

RBDMK_TGT_AVX512 inline void leaf_eval_tail(const LeafEvalPhases& phase, int n,
                                            const std::vector<std::array<int, 3>>& slots,
                                            const double* ar, const double* ai, const double* kx,
                                            const double* ky, const double* kz, double* out) {
  const int b = phase.width;
  // Phase tables have the same FP32 representation as the head. Retain FP64
  // mode weights, derivative coefficients and accumulators for the sampled tail.
  for (int a = 0; a < n; a += 8) {
    auto p = _mm512_setzero_pd(), fx = p, fy = p, fz = p;
    for (size_t s = 0; s < slots.size(); ++s) {
      const auto& ids = slots[s];
      const auto xr = _mm256_loadu_ps(phase.re[0] + ids[0] * b + a),
                 xi = _mm256_loadu_ps(phase.im[0] + ids[0] * b + a);
      const auto yr = _mm256_loadu_ps(phase.re[1] + ids[1] * b + a),
                 yi = _mm256_loadu_ps(phase.im[1] + ids[1] * b + a);
      const auto zr = _mm256_loadu_ps(phase.re[2] + ids[2] * b + a),
                 zi = _mm256_loadu_ps(phase.im[2] + ids[2] * b + a);
      const auto wr = _mm256_fnmadd_ps(xi, yi, _mm256_mul_ps(xr, yr));
      const auto wi = _mm256_fmadd_ps(xi, yr, _mm256_mul_ps(xr, yi));
      const auto re = _mm512_cvtps_pd(_mm256_fnmadd_ps(wi, zi, _mm256_mul_ps(wr, zr)));
      const auto im = _mm512_cvtps_pd(_mm256_fmadd_ps(wi, zr, _mm256_mul_ps(wr, zi)));
      const auto ra = _mm512_set1_pd(ar[s]), ia = _mm512_set1_pd(ai[s]);
      p = _mm512_add_pd(p, _mm512_fnmadd_pd(im, ia, _mm512_mul_pd(re, ra)));
      const auto imag = _mm512_fmadd_pd(im, ra, _mm512_mul_pd(re, ia));
      fx = _mm512_fmadd_pd(imag, _mm512_set1_pd(kx[s]), fx);
      fy = _mm512_fmadd_pd(imag, _mm512_set1_pd(ky[s]), fy);
      fz = _mm512_fmadd_pd(imag, _mm512_set1_pd(kz[s]), fz);
    }
    _mm512_storeu_pd(out + a, p);
    _mm512_storeu_pd(out + b + a, fx);
    _mm512_storeu_pd(out + 2 * b + a, fy);
    _mm512_storeu_pd(out + 3 * b + a, fz);
  }
}
} // namespace LAMMPS_NS
#endif
#endif
