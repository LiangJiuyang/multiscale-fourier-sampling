#ifndef LMP_RBDMK_PAIR_SIMD_H
#define LMP_RBDMK_PAIR_SIMD_H

// Eight independent double-precision LJ + polynomial-residual pairs.  No
// reciprocal or square-root approximation is used.  Coordinates and ordered
// Newton force writes remain in the caller so repeated j indices are safe.

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(RBDMK_NO_AVX512)
#define RBDMK_PAIR_HAVE_AVX512 1
#define RBDMK_PAIR_TGT_AVX512 __attribute__((target("avx512f,avx512dq,avx512vl,fma")))
#include <immintrin.h>
#endif

namespace LAMMPS_NS {

inline bool rbdmk_pair_avx512_supported()
{
#ifdef RBDMK_PAIR_HAVE_AVX512
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
      __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

struct alignas(64) RbdmkPairInput8 {
  double dx[8], dy[8], dz[8];
  double cutsq[8], cut_ljsq[8];
  double qj[8], special_coul[8], special_lj[8];
  double lj1[8], lj2[8], lj3[8], lj4[8], offset[8];
};

struct alignas(64) RbdmkPairOutput8 {
  double fpair[8], forcecoul[8], ecoul[8], evdwl[8];
  unsigned active;
  unsigned coul_active;
};

#ifdef RBDMK_PAIR_HAVE_AVX512
// Register input shared by the original scratch-pack oracle and the candidate
// metadata gather path.  Both use the identical arithmetic below.
struct RbdmkPairVectorInput8 {
  __m512d dx, dy, dz, cutsq, cut_ljsq, qj, special_coul, special_lj;
  __m512d lj1, lj2, lj3, lj4, offset;
};

struct RbdmkPairRows8 {
  const double *cutsq, *cut_ljsq, *lj1, *lj2, *lj3, *lj4, *offset;
  bool small;
  __m512d cutsqv, cut_ljsqv, lj1v, lj2v, lj3v, lj4v, offsetv;
};

// Small type tables fit in one vector; mask out slot zero and every address
// beyond ntypes+1.  Arbitrarily many types use the ordinary masked gather.
template <bool ENERGY>
RBDMK_PAIR_TGT_AVX512 inline RbdmkPairRows8 rbdmk_pair_rows8(
    int ntypes, const double *cutsq, const double *cut_ljsq, const double *lj1,
    const double *lj2, const double *lj3, const double *lj4, const double *offset)
{
  RbdmkPairRows8 rows{};
  rows.cutsq = cutsq;
  rows.cut_ljsq = cut_ljsq;
  rows.lj1 = lj1;
  rows.lj2 = lj2;
  rows.lj3 = lj3;
  rows.lj4 = lj4;
  rows.offset = offset;
  rows.small = ntypes <= 7;
  if (rows.small) {
    const __mmask8 valid_types = static_cast<__mmask8>((1u << (ntypes + 1)) - 2u);
    rows.cutsqv = _mm512_maskz_loadu_pd(valid_types, cutsq);
    rows.cut_ljsqv = _mm512_maskz_loadu_pd(valid_types, cut_ljsq);
    rows.lj1v = _mm512_maskz_loadu_pd(valid_types, lj1);
    rows.lj2v = _mm512_maskz_loadu_pd(valid_types, lj2);
    if (ENERGY) {
      rows.lj3v = _mm512_maskz_loadu_pd(valid_types, lj3);
      rows.lj4v = _mm512_maskz_loadu_pd(valid_types, lj4);
      rows.offsetv = _mm512_maskz_loadu_pd(valid_types, offset);
    }
  }
  return rows;
}

template <bool ENERGY, int SPECIAL_BITS>
RBDMK_PAIR_TGT_AVX512 inline void rbdmk_pair_metadata8(
    __m256i entries, __m256i indices, __mmask8 present, const int *type, const double *q,
    const RbdmkPairRows8 &rows, __m512d special_coul, __m512d special_lj,
    RbdmkPairVectorInput8 &in)
{
  const __m256i jtype = _mm256_mmask_i32gather_epi32(_mm256_setzero_si256(), present,
                                                 indices, type, 4);
  const __m512i types64 = _mm512_cvtepi32_epi64(jtype);
  const __m512i special = _mm512_cvtepi32_epi64(_mm256_srli_epi32(entries, SPECIAL_BITS));
  in.qj = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), present, indices, q, 8);
  in.special_coul = _mm512_permutexvar_pd(special, special_coul);
  in.special_lj = _mm512_permutexvar_pd(special, special_lj);
  if (rows.small) {
    in.cutsq = _mm512_permutexvar_pd(types64, rows.cutsqv);
    in.cut_ljsq = _mm512_permutexvar_pd(types64, rows.cut_ljsqv);
    in.lj1 = _mm512_permutexvar_pd(types64, rows.lj1v);
    in.lj2 = _mm512_permutexvar_pd(types64, rows.lj2v);
    if (ENERGY) {
      in.lj3 = _mm512_permutexvar_pd(types64, rows.lj3v);
      in.lj4 = _mm512_permutexvar_pd(types64, rows.lj4v);
      in.offset = _mm512_permutexvar_pd(types64, rows.offsetv);
    }
  } else {
    const __m512d zero = _mm512_setzero_pd();
    in.cutsq = _mm512_mask_i32gather_pd(zero, present, jtype, rows.cutsq, 8);
    in.cut_ljsq = _mm512_mask_i32gather_pd(zero, present, jtype, rows.cut_ljsq, 8);
    in.lj1 = _mm512_mask_i32gather_pd(zero, present, jtype, rows.lj1, 8);
    in.lj2 = _mm512_mask_i32gather_pd(zero, present, jtype, rows.lj2, 8);
    if (ENERGY) {
      in.lj3 = _mm512_mask_i32gather_pd(zero, present, jtype, rows.lj3, 8);
      in.lj4 = _mm512_mask_i32gather_pd(zero, present, jtype, rows.lj4, 8);
      in.offset = _mm512_mask_i32gather_pd(zero, present, jtype, rows.offset, 8);
    }
  }
}

// N=0 handles every positive polynomial length.  Production commonly has
// 9 force / 10 energy coefficients, allowing those chains to be unrolled.
template <int N>
RBDMK_PAIR_TGT_AVX512 inline __m512d rbdmk_pair_poly8(const double *c, int n, __m512d x)
{
  if (N) n = N;
  const __m512d x2 = _mm512_mul_pd(x, x);
  const int ke = (n - 1) & ~1;
  __m512d even = _mm512_set1_pd(c[ke]);
  for (int k = ke - 2; k >= 0; k -= 2)
    even = _mm512_add_pd(_mm512_mul_pd(even, x2), _mm512_set1_pd(c[k]));
  if (n < 2) return even;
  const int ko = (n - 2) | 1;
  __m512d odd = _mm512_set1_pd(c[ko]);
  for (int k = ko - 2; k >= 1; k -= 2)
    odd = _mm512_add_pd(_mm512_mul_pd(odd, x2), _mm512_set1_pd(c[k]));
  return _mm512_add_pd(even, _mm512_mul_pd(x, odd));
}

template <bool ENERGY, int NF = 0, int NE = 0>
RBDMK_PAIR_TGT_AVX512 inline void rbdmk_pair_compute_vec8(
    const RbdmkPairVectorInput8 &in, int count, double cut_coulsq, double inv_cut_coul,
    double qqrd2e_qi, const double *fcoef, int nforce, const double *ecoef, int nenergy,
    RbdmkPairOutput8 &out)
{
  const __mmask8 present = static_cast<__mmask8>((1u << count) - 1u);
  const __m512d one = _mm512_set1_pd(1.0);
  const __m512d zero = _mm512_setzero_pd();
  const __m512d dx = in.dx;
  const __m512d dy = in.dy;
  const __m512d dz = in.dz;
  const __m512d rsq = _mm512_add_pd(
      _mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
      _mm512_mul_pd(dz, dz));
  const __mmask8 active = present & _mm512_cmp_pd_mask(rsq, in.cutsq,
                                                    _CMP_LT_OQ);
  const __mmask8 coul = active & _mm512_cmp_pd_mask(rsq, _mm512_set1_pd(cut_coulsq),
                                                  _CMP_LT_OQ);
  const __mmask8 lj = active & _mm512_cmp_pd_mask(rsq, in.cut_ljsq,
                                                _CMP_LT_OQ);
  out.active = active;
  out.coul_active = coul;

  // Inactive lanes use finite, nonzero arguments even if the unused neighbor
  // data is zero.  The masks reproduce all three strict scalar cutoff tests.
  // Materialize the safe denominator.  The precise compiler model can move
  // division through a blend, even for mask_div, and evaluate 1/0 in tails.
  // This register-only barrier preserves all bits and emits no instruction;
  // its opaque read/write operand keeps division after the safe selection.
  __m512d safe_rsq = _mm512_mask_mov_pd(one, active, rsq);
  __asm__ __volatile__("" : "+v"(safe_rsq));
  const __m512d r2inv = _mm512_div_pd(one, safe_rsq);
  const __m512d r = _mm512_sqrt_pd(_mm512_mask_mov_pd(one, coul, rsq));
  const __m512d x = _mm512_maskz_sub_pd(coul,
      _mm512_maskz_mul_pd(coul, _mm512_mul_pd(_mm512_set1_pd(2.0), r),
                         _mm512_set1_pd(inv_cut_coul)), one);
  const __m512d prefactor = _mm512_maskz_div_pd(coul,
      _mm512_maskz_mul_pd(coul, _mm512_set1_pd(qqrd2e_qi), in.qj), r);
  const __m512d factor_coul = in.special_coul;
  const __mmask8 special = coul & _mm512_cmp_pd_mask(factor_coul, one, _CMP_LT_OQ);
  const __m512d correction = _mm512_mul_pd(_mm512_sub_pd(one, factor_coul), prefactor);
  __m512d fcoul = _mm512_mul_pd(prefactor, rbdmk_pair_poly8<NF>(fcoef, nforce, x));
  fcoul = _mm512_mask_sub_pd(fcoul, special, fcoul, correction);
  fcoul = _mm512_maskz_mov_pd(coul, fcoul);
  const __m512d r6inv = _mm512_maskz_mul_pd(
      lj, _mm512_maskz_mul_pd(lj, r2inv, r2inv), r2inv);
  const __m512d factor_lj = in.special_lj;
  __m512d flj = _mm512_mul_pd(
      _mm512_mul_pd(r6inv, _mm512_sub_pd(
          _mm512_mul_pd(in.lj1, r6inv), in.lj2)),
      factor_lj);
  flj = _mm512_maskz_mov_pd(lj, flj);
  const __m512d fpair = _mm512_maskz_mov_pd(
      active, _mm512_mul_pd(_mm512_add_pd(fcoul, flj), r2inv));
  _mm512_store_pd(out.fpair, fpair);
  if (ENERGY) {
    __m512d ecoul = _mm512_mul_pd(prefactor, rbdmk_pair_poly8<NE>(ecoef, nenergy, x));
    ecoul = _mm512_mask_sub_pd(ecoul, special, ecoul, correction);
    ecoul = _mm512_maskz_mov_pd(coul, ecoul);
    const __m512d evdwl = _mm512_maskz_mov_pd(lj, _mm512_mul_pd(
        _mm512_sub_pd(_mm512_mul_pd(r6inv, _mm512_sub_pd(
            _mm512_mul_pd(in.lj3, r6inv), in.lj4)),
            in.offset), factor_lj));
    _mm512_store_pd(out.forcecoul, fcoul);
    _mm512_store_pd(out.ecoul, ecoul);
    _mm512_store_pd(out.evdwl, evdwl);
  } else {
    _mm512_store_pd(out.forcecoul, zero);
    _mm512_store_pd(out.ecoul, zero);
    _mm512_store_pd(out.evdwl, zero);
  }
}

// Original x8 scratch input remains a same-binary oracle.  Its loads feed the
// shared arithmetic, so metadata selection cannot introduce a new formula.
template <bool ENERGY, int NF = 0, int NE = 0>
RBDMK_PAIR_TGT_AVX512 inline void rbdmk_pair_compute8(
    const RbdmkPairInput8 &in, int count, double cut_coulsq, double inv_cut_coul,
    double qqrd2e_qi, const double *fcoef, int nforce, const double *ecoef, int nenergy,
    RbdmkPairOutput8 &out)
{
  RbdmkPairVectorInput8 vector;
  vector.dx = _mm512_load_pd(in.dx);
  vector.dy = _mm512_load_pd(in.dy);
  vector.dz = _mm512_load_pd(in.dz);
  vector.cutsq = _mm512_load_pd(in.cutsq);
  vector.cut_ljsq = _mm512_load_pd(in.cut_ljsq);
  vector.qj = _mm512_load_pd(in.qj);
  vector.special_coul = _mm512_load_pd(in.special_coul);
  vector.special_lj = _mm512_load_pd(in.special_lj);
  vector.lj1 = _mm512_load_pd(in.lj1);
  vector.lj2 = _mm512_load_pd(in.lj2);
  if (ENERGY) {
    vector.lj3 = _mm512_load_pd(in.lj3);
    vector.lj4 = _mm512_load_pd(in.lj4);
    vector.offset = _mm512_load_pd(in.offset);
  }
  rbdmk_pair_compute_vec8<ENERGY, NF, NE>(vector, count, cut_coulsq, inv_cut_coul,
                                        qqrd2e_qi, fcoef, nforce, ecoef, nenergy, out);
}
#endif

}    // namespace LAMMPS_NS

#endif
