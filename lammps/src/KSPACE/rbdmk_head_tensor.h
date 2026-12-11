#ifndef LMP_RBDMK_HEAD_TENSOR_H
#define LMP_RBDMK_HEAD_TENSOR_H

#include "rbdmk_simd.h"
#include <algorithm>
#include <cmath>

#if defined(RBDMK_HAVE_AVX512_TARGET) && !defined(RBDMK_HEAD_FP64_ORACLE)
namespace LAMMPS_NS {

// In a head run kx, ky and the xy phase are constant. Contract the z modes
// before applying that phase. The z derivative has its own weighted sum.
// This rearranges FP32 arithmetic. It preserves the mode list and weights.
RBDMK_TGT_AVX512 inline void rbdmk_head_contract_z(
    int nr, const RbdmkHeadEvalRun* runs, const int* iz,
    const float* txr, const float* txi, const float* tyr, const float* tyi,
    const float* tzr, const float* tzi, const float* ar, const float* ai,
    const float* kx, const float* ky, const float* kz,
    float* potential, float* fx, float* fy, float* fz) {
  __m512 p = _mm512_setzero_ps(), x = p, y = p, z = p;
  for (int r = 0; r < nr; ++r) {
    const auto& run = runs[r];
    const auto xr = _mm512_loadu_ps(txr + 16 * run.ix);
    const auto xi = _mm512_loadu_ps(txi + 16 * run.ix);
    const auto yr = _mm512_loadu_ps(tyr + 16 * run.iy);
    const auto yi = _mm512_loadu_ps(tyi + 16 * run.iy);
    const auto wr = _mm512_fnmadd_ps(xi, yi, _mm512_mul_ps(xr, yr));
    const auto wi = _mm512_fmadd_ps(xi, yr, _mm512_mul_ps(xr, yi));
    __m512 re = _mm512_setzero_ps(), im = re, dz_re = re, dz_im = re;
    for (int s = run.s0; s < run.s0 + run.len; ++s) {
      const auto zr = _mm512_loadu_ps(tzr + 16 * iz[s]);
      const auto zi = _mm512_loadu_ps(tzi + 16 * iz[s]);
      const auto a = _mm512_set1_ps(ar[s]), b = _mm512_set1_ps(ai[s]);
      const auto real = _mm512_fnmadd_ps(zi, b, _mm512_mul_ps(zr, a));
      const auto imag = _mm512_fmadd_ps(zi, a, _mm512_mul_ps(zr, b));
      re = _mm512_add_ps(re, real);
      im = _mm512_add_ps(im, imag);
      const auto wave_z = _mm512_set1_ps(kz[s]);
      dz_re = _mm512_fmadd_ps(wave_z, real, dz_re);
      dz_im = _mm512_fmadd_ps(wave_z, imag, dz_im);
    }
    const auto imag = _mm512_fmadd_ps(wr, im, _mm512_mul_ps(wi, re));
    p = _mm512_add_ps(p, _mm512_fnmadd_ps(wi, im, _mm512_mul_ps(wr, re)));
    x = _mm512_fmadd_ps(_mm512_set1_ps(kx[run.s0]), imag, x);
    y = _mm512_fmadd_ps(_mm512_set1_ps(ky[run.s0]), imag, y);
    z = _mm512_add_ps(z, _mm512_fmadd_ps(wr, dz_im, _mm512_mul_ps(wi, dz_re)));
  }
  _mm512_storeu_ps(potential, p);
  _mm512_storeu_ps(fx, x);
  _mm512_storeu_ps(fy, y);
  _mm512_storeu_ps(fz, z);
}

// Build eight particles' powers together, retaining the double recurrence and
// rounding only the final entries to float. Padding has zero amplitude at all powers.
RBDMK_TGT_AVX512 inline void rbdmk_head_power_axis(
    double scale, const double* positions, const int* order, int count, int axis,
    int lo, int hi, float* real, float* imag) {
  for (int off = 0; off < 16; off += 8) {
    alignas(64) double cosines[8] = {}, sines[8] = {}, valid[8] = {};
    for (int j = 0; j < 8 && off + j < count; ++j) {
      const double theta = scale * positions[3 * (size_t) order[off + j] + axis];
      cosines[j] = std::cos(theta);
      sines[j] = std::sin(theta);
      valid[j] = 1.0;
    }
    const auto c = _mm512_load_pd(cosines), s = _mm512_load_pd(sines);
    auto re = _mm512_load_pd(valid), im = _mm512_setzero_pd();
    const int zero = -lo;
    for (int k = 0; k <= std::max(-lo, hi); ++k) {
      const auto rr = _mm512_cvtpd_ps(re), ii = _mm512_cvtpd_ps(im);
      if (k <= hi) {
        _mm256_storeu_ps(real + 16 * (zero + k) + off, rr);
        _mm256_storeu_ps(imag + 16 * (zero + k) + off, ii);
      }
      if (k && -k >= lo) {
        _mm256_storeu_ps(real + 16 * (zero - k) + off, rr);
        _mm256_storeu_ps(imag + 16 * (zero - k) + off, _mm256_sub_ps(_mm256_setzero_ps(), ii));
      }
      const auto next = _mm512_sub_pd(_mm512_mul_pd(re, c), _mm512_mul_pd(im, s));
      im = _mm512_add_pd(_mm512_mul_pd(re, s), _mm512_mul_pd(im, c));
      re = next;
    }
  }
}
// The source kernel uses mode lanes. Keep each complex accumulator in a register
// through four consecutive atoms of the same leaf, in their original order.
RBDMK_TGT_AVX512 inline void rbdmk_head_inject_four(
    int nr, const RbdmkModeRun* runs, const float* table, int nx, int nyz,
    float* accre, float* accim) {
  const size_t stride = 2 * (size_t(nx) + nyz);
  for (int r = 0; r < nr; ++r) {
    const auto& run = runs[r];
    __m512 xr[4], xi[4];
    for (int a = 0; a < 4; ++a) {
      const float* row = table + a * stride;
      xr[a] = _mm512_set1_ps(row[run.ix]);
      xi[a] = _mm512_set1_ps(row[nx + run.ix]);
    }
    for (int j = 0; j < run.len; j += 16) {
      const int live = std::min(16, run.len - j);
      const __mmask16 mask = (__mmask16)((1u << live) - 1);
      const int slot = run.s0 + j;
      auto re = _mm512_maskz_loadu_ps(mask, accre + slot);
      auto im = _mm512_maskz_loadu_ps(mask, accim + slot);
      for (int a = 0; a < 4; ++a) {
        const float* yz = table + a * stride + 2 * nx + run.jyz + j;
        const auto zr = _mm512_maskz_loadu_ps(mask, yz);
        const auto zi = _mm512_maskz_loadu_ps(mask, yz + nyz);
        re = _mm512_fnmadd_ps(xi[a], zi, _mm512_fmadd_ps(xr[a], zr, re));
        im = _mm512_fmadd_ps(xi[a], zr, _mm512_fmadd_ps(xr[a], zi, im));
      }
      _mm512_mask_storeu_ps(accre + slot, mask, re);
      _mm512_mask_storeu_ps(accim + slot, mask, im);
    }
  }
}

inline void rbdmk_head_power_contiguous(double angle, int lo, int hi,
                                         float* real, float* imag) {
  const double c = std::cos(angle), s = std::sin(angle);
  double re = 1, im = 0;
  real[-lo] = 1;
  imag[-lo] = 0;
  for (int k = 1; k <= std::max(hi, -lo); ++k) {
    const double next_re = re * c - im * s;
    im = re * s + im * c;
    re = next_re;
    if (k <= hi) { real[k-lo] = (float) re; imag[k-lo] = (float) im; }
    if (-k >= lo) { real[-k-lo] = (float) re; imag[-k-lo] = (float) -im; }
  }
}
} // namespace LAMMPS_NS
#endif
#endif
