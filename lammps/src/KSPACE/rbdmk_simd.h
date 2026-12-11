#ifndef LMP_RBDMK_SIMD_H
#define LMP_RBDMK_SIMD_H

// Vectorized phase evaluation for the rbdmk random-batch k-space style.
//
// A perf profile of the k-space path (2 M primitive-model electrolyte, L=160,
// tree depth 2) put ~32% of runtime in libm `sincos`: every sampled mode needs
// exp(+-i kappa.r) for every atom and every periodic image. This is the same
// bottleneck the RBE implementation (`lammps-rbe/src/KSPACE/rbe.cpp`) attacks
// with AVX-512 SVML, and the same remedy applies here.
//
// `rbdmk_sincos` fills cos[] and sin[] for a contiguous run of phases. Under the
// Intel compiler with AVX-512 it issues `_mm512_sincos_pd` (8 doubles per
// instruction, SVML); otherwise it is a plain loop over std::cos/std::sin. The
// two paths are algebraically identical -- DOUBLE precision in both cases.
//
// >>> HISTORICAL NOTE, NOW SUPERSEDED FOR BOTH CHANNELS. <<<  This file
// originally argued that RBDMK should keep float64 and take 8x lanes rather than
// RBE's 16x, "because the dyadic chain squares phases up to L times and would
// amplify float32 error". That reasoning was overturned by measurement, twice, by
// owner directive: the NEAR field went FP32-uniform on 2026-08-10
// (fp32head-experiment.md; see the RbdmkHeadScalar policy block below) and the
// FAR field on 2026-08-11 (see the FAR-FIELD KERNELS section at the bottom of
// this file). `rbdmk_sincos` (FP64) survives only as the ORACLE arm of both
// conversions -- reachable from a -DRBDMK_*_FP64_ORACLE build and from the
// numerics gates, never from a default production path. What DID survive the
// conversions is the phase-argument rule: every phase is reduced mod 2pi in
// DOUBLE and narrowed once, which is the one FP32 hazard both experiments found
// real.
//
// Call it with the LONG dimension contiguous where possible: RbdmkFar's loops
// are mode-outer/atom-inner, so the atom axis vectorizes with a long trip count.

#include <cmath>
#include <cstddef>

#if defined(RBDMK_ENABLE_SVML) && defined(__INTEL_LLVM_COMPILER) && defined(__AVX512F__)
#define RBDMK_HAVE_SVML 1
#include <immintrin.h>
#endif

namespace LAMMPS_NS {

// cs[k] = cos(ph[k]), sn[k] = sin(ph[k]) for k in [0,n).
//
// NOTE: uses the separate _mm512_sin_pd / _mm512_cos_pd SVML entry points rather
// than the combined _mm512_sincos_pd(&c, x). The combined form returns sin and
// writes cos through a pointer; inside LAMMPS that produced garbage results
// (E_long +1.16e6 instead of -3.6e3) while the identical code in a standalone
// driver was correct, so the pointer-output form is not safe here. Two separate
// SVML calls are marginally more work and demonstrably correct.
//
// SCOPE OF THAT VERDICT, NARROWED 2026-08-11. It is about `_mm512_sincos_PD`,
// which is what this function calls and what the failure was reproduced with; it
// stands here. It is NOT a verdict about the FP32 form: src/KSPACE/rbe.cpp has
// always used `_mm512_sincos_ps` inside LAMMPS correctly (rbebench-report.md
// §6.1 lists the evidence), and the far field now uses it too -- see
// rbdmk_far_sincos16_vec at the bottom of this file, where it is measured,
// gated against the separate entry points in one binary, and switchable off with
// -DRBDMK_NO_FUSED_SINCOS. Whether the original FP64 failure was the intrinsic
// or the build it was seen in remains unresolved, and nothing here depends on
// resolving it.
inline void rbdmk_sincos(const double* ph, double* cs, double* sn, int n) {
#ifdef RBDMK_HAVE_SVML
  int k = 0;
  for (; k + 8 <= n; k += 8) {
    __m512d x = _mm512_loadu_pd(ph + k);
    _mm512_storeu_pd(sn + k, _mm512_sin_pd(x));
    _mm512_storeu_pd(cs + k, _mm512_cos_pd(x));
  }
  if (k < n) {    // masked tail: no scalar remainder loop
    const __mmask8 m = (__mmask8) ((1u << (n - k)) - 1u);
    __m512d x = _mm512_maskz_loadu_pd(m, ph + k);
    _mm512_mask_storeu_pd(sn + k, m, _mm512_sin_pd(x));
    _mm512_mask_storeu_pd(cs + k, m, _mm512_cos_pd(x));
  }
#else
  for (int k = 0; k < n; ++k) {
    cs[k] = std::cos(ph[k]);
    sn[k] = std::sin(ph[k]);
  }
#endif
}


// FP32 variant: 16 lanes per instruction, i.e. twice the throughput of the FP64
// path. Used for the production phase arrays of the NEAR-FIELD TAIL, where FP32
// is sufficient (see rbdmk_near.cpp's precision note).
//
// ===========================================================================
// THE FUSED `_mm512_sincos_ps` SHIPS HERE, AND IT SHIPS BEHIND AN **OUT-OF-LINE
// CALL BOUNDARY** THAT IS LOAD-BEARING FOR CORRECTNESS, NOT FOR STYLE.
// `rbdmk_sincos_f_fused_noinline` MUST STAY `noinline`. INLINING IT MISCOMPILES
// THE NEAR TAIL.  -DRBDMK_NO_FUSED_SINCOS_NEAR opts out (mirrors the far field's
// -DRBDMK_NO_FUSED_SINCOS).  -DRBDMK_FUSED_SINCOS_NEAR_INLINED reinstates the
// known-broken inlined shape and exists ONLY so a gate arm can assert it is
// still broken.
// ===========================================================================
//
// HISTORY, BECAUSE THE MECHANISM WAS MISDIAGNOSED ONCE AND THE MISDIAGNOSIS COST
// A REVERT. The icpx-migration task of 2026-08-11 adopted the fused form here
// inlined, the gate failed, and the failure was recorded as "the cos output,
// returned through a pointer, does not reach the caller". THAT WAS WRONG, and it
// was wrong in a way that pointed every follow-up at the intrinsic instead of at
// the call site. The 2026-08-12 fusedtail task measured the actual mechanism:
//
//   * THE SINCOS IS CORRECT.  A probe placed immediately after the inlined fused
//     call, in the failing build, found max|err| 6.7e-08 - 9.2e-08 against a
//     double reference at EVERY near-tail call site -- i.e. 1 float ulp, the same
//     as the separate form.  Both sin and cos arrive.  The generated code
//     harvests zmm0 (sin) and zmm1 (cos) correctly at all 6 call sites in
//     rbdmk_near.cpp.o; the pointer never even appears in the object, because
//     icpx knows __svml_sincosf16's two-register return ABI and elides it.
//
//   * WHAT IS DESTROYED IS THE CALLER'S OWN FLOAT.  In inject_tail's vectorized
//     branch `const float qa = (float) q[i];` is materialized BEFORE the sincos
//     and consumed AFTER it. In the failing build q[i] is exactly -0.8476 and
//     `qa` reads back as -2.291850615e-05 -- and as -3.048880535e-05 for a
//     different atom with the SAME q. A live floating-point value in a vector
//     register does not survive the inlined fused call.
//
//   * THE INJECTED COEFFICIENTS THEN COLLAPSE BY ~4e-05 IN MAGNITUDE, which is
//     what the gate reports as relRMS 1.000e+00 against the legacy chain. The
//     LEGACY chain is correct in the same binary -- and the only reason it is
//     correct is that it happens to compute `qa` AFTER its sincos.
//
// THE PROPERTY BISECTION, all at -O2 with the locked semantics flags, arbiter
// `test_headvec` TAIL-only rows in one binary (see task-fusedtail-report.md):
//
//   variant                                             failures  verdict
//   separate _mm512_sin_ps/_mm512_cos_ps                   0       baseline good
//   fused, INLINED at the caller                          50       baseline bad
//   fused via the FAR field's own rbdmk_far_sincos16_vec  50       STILL BAD
//   fused in a same-TU __attribute__((noinline)) function  0       GOOD
//   fused in a SEPARATE translation unit                   0       GOOD
//   fused inlined + asm clobber of xmm0-31 before the call 0       GOOD
//   fused inlined + asm "memory" clobber only             50       still bad
//   fused inlined, -DRBDMK_NO_AVX512 (no target attrs)    50       still bad
//   fused inlined, `qa` moved to AFTER the sincos          0       GOOD
//
// READ THE THIRD ROW TWICE. Routing the near tail through the far field's exact,
// shipping, gate-verified helper DOES NOT HELP. The fault is not in the helper
// and never was; it is in what the CALLER keeps live across the call. That is why
// this file now carries an out-of-line boundary rather than a shared helper, and
// why "it works over there" is not evidence about here.
//
// WHY `noinline` IS A FIX AND NOT A COINCIDENCE. At an opaque call the x86-64
// SysV ABI makes every xmm/zmm register caller-saved, so the caller MUST spill
// `qa` -- correctness stops depending on the compiler's clobber model for one
// intrinsic. That the register-clobber asm also fixes it, and that a "memory"
// clobber does not, is what identifies the defect as a clobber-model fault. Note
// that the clobber model is CORRECT in a small translation unit: a standalone
// probe holding eight __m512 values across an inlined fused sincos loses none of
// them at -O0/-O1/-O2/-O3. That is why bench_nearsincos.cpp could not reproduce
// this and why a small-TU test is not evidence for this call site.
//
// WHAT IT IS WORTH, AND WHAT THE BOUNDARY COSTS.
// test/rbdmk/bench_nearsincos.cpp, 5 interleaved passes, min, ns/element, at the
// near tail's OWN lengths (n = p = 20-100, one call per atom) as well as 4096:
//
//   node            n=20    n=100   n=4096      out-of-line / separate
//   Cascade Lake   1.363x   1.452x  1.454x      (inlined would be 1.389/1.473/1.471)
//   Ice Lake       1.310x   1.425x  1.379x      (inlined 1.315/1.422/1.379)
//   Genoa          1.459x   1.491x  1.344x      (inlined 1.461/1.493/1.346)
//
// THE BOUNDARY COSTS ESSENTIALLY NOTHING: worst case 1.9 % of the win, at n = 20
// on Cascade Lake; on Ice Lake and Genoa it is inside the spread, and at two
// lengths the out-of-line arm is nominally faster, which is how you know that
// difference is noise. So correctness here is not paid for in speed.
//
// AND IT IS WORTH MORE IN THE TREE THAN IN THE BENCH, for a reason worth knowing:
// the SEPARATE form lowers, in this file, to the UNSUFFIXED __svml_sinf16 /
// __svml_cosf16 -- SVML's CPUID-dispatch ifaces, an indirect call through a
// function pointer -- while the fused form inside the boundary reaches
// __svml_sincosf16_z0 DIRECTLY (verified from rbdmk_near.cpp.o with `nm -u`; the
// codegen verifier now pins it). So adopting it removes two indirect calls per 16
// phases and adds one direct one. The np=1 LAMMPS pilot at the locked operating
// point (L=80 SPC/E, head 3, pF=pN=100, worker6060 idle, 7 interleaved
// order-alternated reps, medians) measured Kspace 1.6146 s -> 1.4836 s = 8.1 %
// off the WHOLE k-space step, against a Pair control that moved 0.55 % inside its
// own 0.9 % spread and an E_long identical to every printed digit -- about 4x what
// the micro-bench ratio alone predicts.
//
// THE GATE THAT DECIDES THIS: `CXX=icpx ./run_headvec.sh`, TAIL-only channel. It
// builds the shipping form, asserts it PASSES, and separately builds
// -DRBDMK_FUSED_SINCOS_NEAR_INLINED and asserts that arm still FAILS *on the
// TAIL-only `avx512 vs legacy` row specifically*, not merely by exit code. A
// LAMMPS-level timing run does NOT catch the fault -- the broken tail computes
// near-zeros, which is FASTER, so it reads as a ~1.4 % win in every ms/step
// table. The scalar/portable control in one binary is the only thing that ever
// caught it.
//
// SCOPE OF THE FP64 VERDICT AT rbdmk_sincos ABOVE IS UNCHANGED and is now the
// only unexplained one:
//   * `_mm512_sincos_pd` in rbdmk_sincos  -- BROKEN (original report, FP64, not
//     re-measured here; that path is oracle-only).
//   * `_mm512_sincos_ps` here             -- CORRECT behind the noinline
//     boundary, BROKEN inlined. Both facts gated.
//   * `_mm512_sincos_ps` in rbdmk_far_sincos16_vec -- CORRECT inlined, because
//     the far loops keep no FP scalar live across the call (the mode-constant
//     Ar/Ai/kx are computed after the sincos pass and consumed in another loop).
//     That is a property of that CALLER and it is not portable to a new one.
//   * `_mm512_sincos_ps` in src/KSPACE/rbe.cpp -- CORRECT (rbebench §6.1).
//
// The CALLER must pass phases already reduced to [-pi,pi] in double: the raw
// dot product kappa.y reaches several hundred radians, and float32 would carry
// ~1e-4 rad of error at that magnitude. After reduction float32 gives ~1e-7 rad.

#if defined(RBDMK_HAVE_SVML) && !defined(RBDMK_NO_FUSED_SINCOS_NEAR)
#define RBDMK_NEAR_SINCOS_FUSED 1
#endif

#if defined(RBDMK_NEAR_SINCOS_FUSED) && !defined(RBDMK_FUSED_SINCOS_NEAR_INLINED)
// THE `noinline` IS THE FIX. Do not remove it, do not add always_inline, do not
// "help" it with LTO: the whole point is that the caller cannot see through this
// boundary and must therefore honour the ABI's caller-saved vector registers.
// `inline` (so one weak definition serves every TU) + `noinline` (so it is never
// inlined) is deliberate and legal, and it is what the codegen verifier checks
// for by name in rbdmk_near.cpp.o.
__attribute__((noinline)) inline void rbdmk_sincos_f_fused_noinline(const float* ph, float* cs,
                                                                   float* sn, int n) {
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m512 x = _mm512_loadu_ps(ph + k);
    __m512 c;
    const __m512 s = _mm512_sincos_ps(&c, x);
    _mm512_storeu_ps(sn + k, s);
    _mm512_storeu_ps(cs + k, c);
  }
  if (k < n) {    // masked tail: no scalar remainder loop
    const __mmask16 m = (__mmask16) ((1u << (n - k)) - 1u);
    const __m512 x = _mm512_maskz_loadu_ps(m, ph + k);
    __m512 c;
    const __m512 s = _mm512_sincos_ps(&c, x);
    _mm512_mask_storeu_ps(sn + k, m, s);
    _mm512_mask_storeu_ps(cs + k, m, c);
  }
}
#endif

inline void rbdmk_sincos_f(const float* ph, float* cs, float* sn, int n) {
#if defined(RBDMK_NEAR_SINCOS_FUSED) && !defined(RBDMK_FUSED_SINCOS_NEAR_INLINED)
  rbdmk_sincos_f_fused_noinline(ph, cs, sn, n);
#elif defined(RBDMK_HAVE_SVML)
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    __m512 x = _mm512_loadu_ps(ph + k);
#ifdef RBDMK_NEAR_SINCOS_FUSED
    // THE KNOWN-BROKEN SHAPE (-DRBDMK_FUSED_SINCOS_NEAR_INLINED). Present only
    // so run_headvec.sh can assert that it is STILL broken; if this arm ever
    // starts passing, the toolchain has changed and the boundary above can be
    // re-costed. Never build production with this macro -- the codegen verifier
    // rejects it.
    __m512 c;
    const __m512 s = _mm512_sincos_ps(&c, x);
    _mm512_storeu_ps(sn + k, s);
    _mm512_storeu_ps(cs + k, c);
#else
    _mm512_storeu_ps(sn + k, _mm512_sin_ps(x));
    _mm512_storeu_ps(cs + k, _mm512_cos_ps(x));
#endif
  }
  if (k < n) {    // masked tail: no scalar remainder loop
    const __mmask16 m = (__mmask16) ((1u << (n - k)) - 1u);
    __m512 x = _mm512_maskz_loadu_ps(m, ph + k);
#ifdef RBDMK_NEAR_SINCOS_FUSED
    __m512 c;
    const __m512 s = _mm512_sincos_ps(&c, x);
    _mm512_mask_storeu_ps(sn + k, m, s);
    _mm512_mask_storeu_ps(cs + k, m, c);
#else
    _mm512_mask_storeu_ps(sn + k, m, _mm512_sin_ps(x));
    _mm512_mask_storeu_ps(cs + k, m, _mm512_cos_ps(x));
#endif
  }
#else
  for (int k = 0; k < n; ++k) {
    cs[k] = std::cos(ph[k]);
    sn[k] = std::sin(ph[k]);
  }
#endif
}

// Which transcendental backend rbdmk_sincos_f above was COMPILED with. Exists so
// a gate arm can ASSERT the backend its label claims instead of trusting a build
// flag: `CXX=icpx ./run_farvec.sh` spent a whole campaign measuring libmvec while
// its rows were published as SVML, and the only thing that would have caught it
// was comparing a printed backend name against a per-arm expectation. Mirrors
// rbdmk_far_sincos_name() at the bottom of this file; the two can legitimately
// DIFFER (the far entry point has a libmvec arm, this one does not), which is why
// there are two names and not one.
//
// THE FUSED FORM REPORTS ITS *SHAPE*, NOT JUST ITS BACKEND. "svml-fused-x16" and
// "svml-fused-x16-inlined" are the same intrinsic and different correctness: one
// ships and one is the asserted-to-fail arm. A single name for both would let the
// broken arm be published under the shipping label, which is exactly the class of
// mistake rbdmk_far_sincos_name() exists to prevent.
inline const char* rbdmk_near_sincos_name() {
#ifdef RBDMK_HAVE_SVML
#ifdef RBDMK_NEAR_SINCOS_FUSED
#ifdef RBDMK_FUSED_SINCOS_NEAR_INLINED
  return "svml-fused-x16-inlined";
#else
  return "svml-fused-x16";
#endif
#else
  return "svml-separate-x16";
#endif
#else
  return "scalar-libm";
#endif
}

// Reduce x to [-pi,pi] in double, then narrow to float. Keeps the large-argument
// accuracy that a float32 dot product would lose.
inline float rbdmk_wrap_to_f(double x) {
  constexpr double TWO_PI = 6.283185307179586476925286766559;
  constexpr double INV_TWO_PI = 0.15915494309189533576888376337251;
  return (float) (x - TWO_PI * std::nearbyint(x * INV_TWO_PI));
}

}    // namespace LAMMPS_NS

// ===========================================================================
// NEAR-FIELD HEAD KERNELS (deterministic exact channel), AVX-512 + portable
// ===========================================================================
//
// WHY THESE EXIST AT ALL, AND WHY THEY ARE INTRINSICS.
//
// The head channel is 65.5 % of Kspace at np=1 / 54.6 % at np=8 and 28 % of the
// whole step (measured; .superpowers/sdd/2026-08-10-tree-comm-opt/
// fp32head-experiment.md §5.1), and BOTH of its kernels compiled to *scalar*
// code on AVX-512 hardware because the mode loop reaches its phase tables
// through the mode's integer triple (`txr[nm.m[0]-alo[0]]`), which gcc will not
// turn into a gather (ibid. §5.3). The remedy that report recommends is a
// mode-major layout; these are it.
//
// The mechanism is loads, not flops. The scalar mode body issues ~15 scalar
// loads per (atom, level, mode) -- 3 index loads out of a 56-byte NearMode, 6
// power-table entries, 2 coefficient words, w0 and three kappa components -- so
// at 2 loads/cycle it cannot go faster than ~7.5 cycles per mode however few
// flops it does. Both kernels below attack exactly that.
//
// MEASURED, on ccmlin078 (Cascade Lake, AVX-512F/DQ/VL), gcc 13.3.0 -O3 with NO
// -march, head 4 => |H| = 365 modes.
//
// [I1, 2026-08-13] THIS IS NOT WHAT PRODUCTION BUILDS, and the line used to say it
// was. Production is icpx with `-march=x86-64-v4 -qopt-zmm-usage=high
// -fp-model=precise -DRBDMK_ENABLE_SVML`, fixed by owner directive and enforced
// from the object code -- see cmake/Modules/RBDMKProduction.cmake, and "WHICH
// TOOLCHAIN IS PRODUCTION: icpx" further down THIS FILE. gcc is compiles-only and
// no performance claim may be made from it. The speedups below are a gcc/Cascade
// Lake DESIGN measurement: they are the reason the kernels exist and they are not
// a production figure.
//
//   kernel                          scalar     this       speedup
//   head eval, per (atom, level)    1.28 us    0.19 us    6.7x
//   head inject, per (atom, level)  0.89 us    0.155 us   5.7x
//
// WHY NOT THE AUTOVECTORIZER. Directive: intrinsics only where the compiler
// demonstrably fails. It does. The identical loop bodies written as plain C over
// LANES=8 arrays, compiled into a `target("avx512f,...")` function, measured
// 19.0 us against the scalar 10.3 us for eval -- i.e. gcc vectorised it (40 zmm
// instructions in the body) and made it *2x slower*, because it chose 256-bit
// vectors, unrolled the mode loop, and spilled the accumulators. With
// -march=native it reached 5.2 us; the intrinsics reach 1.5 us in the SAME plain
// -O3 build. `prefer-vector-width=512` in the target attribute did not change
// it. The full experiment is in the task report.
//
// WHY A TARGET ATTRIBUTE AND NOT A BUILD FLAG. A gcc DEVELOPMENT build is
// `-DCMAKE_BUILD_TYPE=Release` with no -march, so its baseline ISA is
// x86-64/SSE2 and any `#ifdef __AVX512F__` path would be dead code there.
// `__attribute__((target(...)))` plus a `__builtin_cpu_supports` dispatch puts
// AVX-512 into a plain -O3 build and still runs on a machine without it.
//
// [I1, 2026-08-13] THE PREMISE USED TO READ "production builds ... no -march
// (test/rbdmk/slurm/build_ab.sh)" AND THAT IS NOW INVERTED. Production is icpx
// with -march=x86-64-v4, so `__AVX512F__` IS defined in the build that matters
// and build_ab.sh is a gcc development script, not the production build. The
// mechanism is unchanged and still necessary -- it is what a gcc dev build needs,
// and it is harmless under production -- but pointing a maintainer at build_ab.sh
// as "the production build" is the exact mislabelling this phase's §11 register
// logged twice.
//
// GUARD DISCIPLINE (as rbdmk_sincos above): every kernel has a scalar fallback
// that is algebraically identical -- same expressions, same per-lane order of
// operations -- and is what runs when the attribute is unavailable (non-x86,
// no gcc/clang) or the CPU lacks AVX-512. The two differ only by the
// reassociation vectorisation forces on the horizontal sums in the eval kernel;
// the inject kernel's lanes are independent accumulators and do not even
// reassociate.

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(RBDMK_NO_AVX512)
#define RBDMK_HAVE_AVX512_TARGET 1
#define RBDMK_TGT_AVX512 __attribute__((target("avx512f,avx512dq,avx512vl,fma")))
#include <immintrin.h>
#endif

namespace LAMMPS_NS {

// True when this CPU can run the RBDMK_TGT_AVX512 kernels. Queried once by the
// caller and cached; `__builtin_cpu_supports` is a cheap CPUID-cache read but it
// has no business in an inner loop.
inline bool rbdmk_avx512_supported() {
#ifdef RBDMK_HAVE_AVX512_TARGET
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
      __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

// Lane count of the FP64 kernels. 8 doubles = one zmm. The tail evaluator's
// atom chunking is written against this, so it is a named constant rather than
// a literal 8 scattered through rbdmk_near.cpp.
enum { RBDMK_HEAD_LANES = 8 };

// Lane count of the FP32 head kernels. 16 floats = one zmm.
enum { RBDMK_HEAD_LANES_F = 16 };

// ===========================================================================
// THE HEAD CHANNEL'S SCALAR TYPE, AND THE ONE RULE THAT MAKES FP32 SAFE
// ===========================================================================
//
// POLICY (owner directive 2026-08-10, recorded in
// docs/superpowers/plans/2026-08-10-tree-comm-opt.md Global Constraints,
// [OWNER OVERRIDE 2026-08-10]): PRODUCTION runs FP32 for BOTH near-field
// channels, uniformly. There is NO mixed-precision production path and no
// runtime switch -- `RbdmkHeadScalar` is a compile-time type, so a default
// build does not contain a reachable FP64 head at all.
//
// THE FP64 HEAD IS A NON-DEFAULT ORACLE BACKEND. Build with
// -DRBDMK_HEAD_FP64_ORACLE and the entire head channel -- coefficients, leaf
// field, wire payload, tree interior, evaluation -- reverts to double, and the
// project's 1e-16-class head gates recover their full discrimination power.
// That build is what the head-oracle suites run under (test/rbdmk/run_*.sh
// take ORACLE=1). It is a SEPARATE BINARY: nothing in a default build calls it.
//
// WHAT IS FP32 AND WHAT IS NOT -- the rule, stated once:
//
//   *STORED, COMMUNICATED and ACCUMULATED channel data is FP32.*  The leaf
//   field, the node Q/I/J fields, the wire payload, the injected coefficients,
//   the incoming coefficients with the weight folded in, the level-l reciprocal
//   vectors the kernels multiply by, and the kernels' own accumulators.
//
//   *ARGUMENT MATH IS DOUBLE, AND THAT IS MANDATORY, NOT OPTIONAL.*  Every
//   phase argument (kappa_l . x, which reaches several hundred radians on a
//   production box) and every weight (a_level * 1/p * pairFactor / pi_pair) is
//   computed in double and narrowed ONCE, on the store into the FP32 table.
//
// WHY THE SECOND HALF IS NOT NEGOTIABLE. fp32head-experiment.md §3.3 measured
// both variants. Feeding cos/sin the raw FP32 argument gives 4.85e-06
// (L=80) -> 9.57e-06 (L=160) coefficient relRMS -- an error that GROWS WITH THE
// BOX EDGE, x1.97 for a x2 box, because the argument-reduction error inside a
// float32 sin scales with the argument. Reducing in double first removes the
// growth entirely (1.28e-06 -> 1.25e-06) and costs nothing measurable. This is
// the same rule `rbdmk_wrap_to_f` above exists for on the tail side.
//
// HOW THIS FILE AND rbdmk_near.cpp IMPLEMENT IT: the head's separable power
// tables are built by `rbdmk_pow_table_to<T>()` (rbdmk_near.cpp), whose
// RECURRENCE IS ALWAYS DOUBLE and which narrows on the store -- so in the FP32
// build the head's phase tables are the exact FP64 tables rounded once, which
// is strictly tighter than the experiment's "+wrap" variant (that one ran the
// recurrence itself in float from a float base). Everything downstream of the
// tables -- the y*z combine, the q*Wx broadcast, the run sweep, the leaf
// accumulation, the target algebra -- is FP32, which is the channel algebra.
#ifdef RBDMK_HEAD_FP64_ORACLE
using RbdmkHeadScalar = double;
enum { RBDMK_HEAD_IS_FP32 = 0 };
enum { RBDMK_EVAL_CHUNK = RBDMK_HEAD_LANES };
#else
using RbdmkHeadScalar = float;
enum { RBDMK_HEAD_IS_FP32 = 1 };
enum { RBDMK_EVAL_CHUNK = RBDMK_HEAD_LANES_F };
#endif

// The leaf-grouped evaluator visits atoms in chunks of RBDMK_EVAL_CHUNK, which
// is the HEAD kernel's lane count (16 in FP32, 8 in the oracle build). The TAIL
// evaluator is 8-lane FP64 either way, so it sweeps a chunk in
// RBDMK_EVAL_CHUNK / RBDMK_HEAD_LANES passes -- which is why its kernels take a
// lane stride. This must divide evenly.
static_assert(RBDMK_EVAL_CHUNK % RBDMK_HEAD_LANES == 0,
              "the atom chunk must be a whole number of FP64 tail lanes");

// A maximal run of head modes that is CONTIGUOUS in both the batch slot s and
// the combined (y,z) table index jyz = (m_y - alo_y)*ntz + (m_z - alo_z), at a
// fixed x index ix = m_x - alo_x.
//
// WHY THIS SHAPE. The half-space head H = {m : max_d|m_d| <= n} is built in
// lexicographic (m_x, m_y, m_z) order by RbdmkNear::init() and head_batch()
// preserves that order, so for every m_x > 0 the whole (m_y, m_z) plane is
// present and consecutive -- ONE run of (2n+1)^2 slots. At head 4 the 365 modes
// decompose into exactly FIVE runs (41 + 81 + 81 + 81 + 81), which is why the
// combined y*z table earns its keep: the per-run scalar preamble (one x-table
// lookup and one broadcast) drops from 41 to 5. Measured, head 4: 41 runs of
// mean length 8.9 gave 2.4x over scalar; 5 runs of mean length 73 gave 5.7x.
//
// The decomposition is DISCOVERED, never assumed: rbdmk_head_plan() (rbdmk_near.cpp) scans the
// batch and closes a run the moment either index stops being consecutive, so a
// batch with holes (an a0 == 0 mode dropped by init(), or any other mode set)
// simply yields more, shorter runs and the same answer.
struct RbdmkModeRun {
  int s0;     // first batch slot
  int len;    // number of slots
  int ix;     // m_x - alo_x, constant over the run
  int jyz;    // combined (y,z) index of slot s0; increments by 1 per slot
};

// Adjacent batch slots with identical x/y phase indices. Unlike injection's
// flat-YZ runs, z may jump, repeat or reverse: evaluators read iz[s] directly.
// Runs partition the original batch without changing its accumulation order.
struct RbdmkHeadEvalRun {
  int s0, len, ix, iy;
};

// ---- head INJECT: mode-lane, atom-broadcast (RBE's structure-factor shape) --
//
// wr/wi is the combined y*z power table, w = Wy^{m_y} * Wz^{m_z}, laid out
// [iy*ntz + iz]; rbdmk_head_yz_build fills it. accre/accim are the leaf block's
// SoA accumulators. Per run: one broadcast of q_i * Wx^{m_x} and then a
// straight FMA sweep with NO indexed loads at all.

inline void rbdmk_head_yz_build_scalar(int nty, int ntz, const double* __restrict tyr,
                                       const double* __restrict tyi,
                                       const double* __restrict tzr,
                                       const double* __restrict tzi, double* __restrict wr,
                                       double* __restrict wi) {
  for (int a = 0; a < nty; ++a) {
    const double yr = tyr[a], yi = tyi[a];
    double* pr = wr + (size_t) a * ntz;
    double* pi = wi + (size_t) a * ntz;
    for (int j = 0; j < ntz; ++j) {
      pr[j] = yr * tzr[j] - yi * tzi[j];
      pi[j] = yr * tzi[j] + yi * tzr[j];
    }
  }
}

inline void rbdmk_head_inject_runs_scalar(int nrun, const RbdmkModeRun* __restrict R,
                                          const double* __restrict txr,
                                          const double* __restrict txi,
                                          const double* __restrict wr,
                                          const double* __restrict wi, double qa,
                                          double* __restrict accre,
                                          double* __restrict accim) {
  for (int r = 0; r < nrun; ++r) {
    const double qwr = qa * txr[R[r].ix], qwi = qa * txi[R[r].ix];
    const double* zr = wr + R[r].jyz;
    const double* zi = wi + R[r].jyz;
    double* ar = accre + R[r].s0;
    double* ai = accim + R[r].s0;
    const int len = R[r].len;
    for (int j = 0; j < len; ++j) {
      ar[j] += qwr * zr[j] - qwi * zi[j];
      ai[j] += qwr * zi[j] + qwi * zr[j];
    }
  }
}

// ---- head EVAL: atom-lane, mode-broadcast (RBE's force-loop shape) ---------
//
// The power tables come in TRANSPOSED, t?8[k*LANES + lane], so the 8 atoms of a
// chunk read one aligned-width vector per axis per mode instead of 8 strided
// scalars -- this is what removes the gather the fp32head report identified.
// Awr/Awi are w0[s]*A[s] with the weight already folded in (one O(p) pass per
// (leaf, level), amortised over the leaf's ~100 atoms). kx/ky/kz are the
// level-l reciprocal components. The four accumulators are per-LANE, so there
// is no horizontal reduction in the mode loop at all -- the only reassociation
// against the scalar path is that each atom's mode sum now runs in a register
// rather than through memory, which is the same order.
//
// UNUSED LANES: a chunk shorter than LANES must have its unused table lanes
// ZEROED by the caller, not left as garbage -- t=0 then makes the contribution
// exactly 0 and cannot produce a NaN that the caller would have to mask out.

inline void rbdmk_head_eval_chunk_scalar(int ph, const int* __restrict ix,
                                         const int* __restrict iy, const int* __restrict iz,
                                         const double* __restrict txr8,
                                         const double* __restrict txi8,
                                         const double* __restrict tyr8,
                                         const double* __restrict tyi8,
                                         const double* __restrict tzr8,
                                         const double* __restrict tzi8,
                                         const double* __restrict Awr,
                                         const double* __restrict Awi,
                                         const double* __restrict kx, const double* __restrict ky,
                                         const double* __restrict kz, double* __restrict pacc,
                                         double* __restrict fx, double* __restrict fy,
                                         double* __restrict fz) {
  const int LN = RBDMK_HEAD_LANES;
  double pa[RBDMK_HEAD_LANES], fa[RBDMK_HEAD_LANES], fb[RBDMK_HEAD_LANES], fc[RBDMK_HEAD_LANES];
  for (int j = 0; j < LN; ++j) { pa[j] = 0.0; fa[j] = 0.0; fb[j] = 0.0; fc[j] = 0.0; }
  for (int s = 0; s < ph; ++s) {
    const double* xr = txr8 + (size_t) ix[s] * LN;
    const double* xi = txi8 + (size_t) ix[s] * LN;
    const double* yr = tyr8 + (size_t) iy[s] * LN;
    const double* yi = tyi8 + (size_t) iy[s] * LN;
    const double* zr = tzr8 + (size_t) iz[s] * LN;
    const double* zi = tzi8 + (size_t) iz[s] * LN;
    const double awr = Awr[s], awi = Awi[s];
    const double kxs = kx[s], kys = ky[s], kzs = kz[s];
    for (int j = 0; j < LN; ++j) {
      const double wr = xr[j] * yr[j] - xi[j] * yi[j];
      const double wi = xr[j] * yi[j] + xi[j] * yr[j];
      const double tr = wr * zr[j] - wi * zi[j];
      const double ti = wr * zi[j] + wi * zr[j];
      pa[j] += tr * awr - ti * awi;
      const double Zi = tr * awi + ti * awr;
      fa[j] += Zi * kxs;
      fb[j] += Zi * kys;
      fc[j] += Zi * kzs;
    }
  }
  for (int j = 0; j < LN; ++j) { pacc[j] = pa[j]; fx[j] = fa[j]; fy[j] = fb[j]; fz[j] = fc[j]; }
}

// ---- the SAME three kernels in FP32 -- the PRODUCTION head ------------------
//
// Selected by OVERLOAD on the scalar type, not by #ifdef at the call site: the
// callers in rbdmk_near.cpp are written against `RbdmkHeadScalar`, so the
// default build resolves to these and an -DRBDMK_HEAD_FP64_ORACLE build resolves
// to the double ones above, with one source text either way.
//
// Expression for expression identical to the FP64 versions -- same factorisation,
// same per-lane order -- at 16 lanes instead of 8. The float tables they read are
// the double tables narrowed once on store (rbdmk_pow_table_to; see the precision
// rule at RbdmkHeadScalar), so no argument reduction happens in FP32 anywhere.

inline void rbdmk_head_yz_build_scalar(int nty, int ntz, const float* __restrict tyr,
                                       const float* __restrict tyi, const float* __restrict tzr,
                                       const float* __restrict tzi, float* __restrict wr,
                                       float* __restrict wi) {
  for (int a = 0; a < nty; ++a) {
    const float yr = tyr[a], yi = tyi[a];
    float* pr = wr + (size_t) a * ntz;
    float* pi = wi + (size_t) a * ntz;
    for (int j = 0; j < ntz; ++j) {
      pr[j] = yr * tzr[j] - yi * tzi[j];
      pi[j] = yr * tzi[j] + yi * tzr[j];
    }
  }
}

inline void rbdmk_head_inject_runs_scalar(int nrun, const RbdmkModeRun* __restrict R,
                                          const float* __restrict txr,
                                          const float* __restrict txi, const float* __restrict wr,
                                          const float* __restrict wi, float qa,
                                          float* __restrict accre, float* __restrict accim) {
  for (int r = 0; r < nrun; ++r) {
    const float qwr = qa * txr[R[r].ix], qwi = qa * txi[R[r].ix];
    const float* zr = wr + R[r].jyz;
    const float* zi = wi + R[r].jyz;
    float* ar = accre + R[r].s0;
    float* ai = accim + R[r].s0;
    const int len = R[r].len;
    for (int j = 0; j < len; ++j) {
      ar[j] += qwr * zr[j] - qwi * zi[j];
      ai[j] += qwr * zi[j] + qwi * zr[j];
    }
  }
}

inline void rbdmk_head_eval_chunk_scalar(int ph, const int* __restrict ix,
                                         const int* __restrict iy, const int* __restrict iz,
                                         const float* __restrict txr8,
                                         const float* __restrict txi8,
                                         const float* __restrict tyr8,
                                         const float* __restrict tyi8,
                                         const float* __restrict tzr8,
                                         const float* __restrict tzi8,
                                         const float* __restrict Awr,
                                         const float* __restrict Awi, const float* __restrict kx,
                                         const float* __restrict ky, const float* __restrict kz,
                                         float* __restrict pacc, float* __restrict fx,
                                         float* __restrict fy, float* __restrict fz) {
  const int LN = RBDMK_HEAD_LANES_F;
  float pa[RBDMK_HEAD_LANES_F], fa[RBDMK_HEAD_LANES_F], fb[RBDMK_HEAD_LANES_F],
      fc[RBDMK_HEAD_LANES_F];
  for (int j = 0; j < LN; ++j) { pa[j] = 0.0f; fa[j] = 0.0f; fb[j] = 0.0f; fc[j] = 0.0f; }
  for (int s = 0; s < ph; ++s) {
    const float* xr = txr8 + (size_t) ix[s] * LN;
    const float* xi = txi8 + (size_t) ix[s] * LN;
    const float* yr = tyr8 + (size_t) iy[s] * LN;
    const float* yi = tyi8 + (size_t) iy[s] * LN;
    const float* zr = tzr8 + (size_t) iz[s] * LN;
    const float* zi = tzi8 + (size_t) iz[s] * LN;
    const float awr = Awr[s], awi = Awi[s];
    const float kxs = kx[s], kys = ky[s], kzs = kz[s];
    for (int j = 0; j < LN; ++j) {
      const float wr = xr[j] * yr[j] - xi[j] * yi[j];
      const float wi = xr[j] * yi[j] + xi[j] * yr[j];
      const float tr = wr * zr[j] - wi * zi[j];
      const float ti = wr * zi[j] + wi * zr[j];
      pa[j] += tr * awr - ti * awi;
      const float Zi = tr * awi + ti * awr;
      fa[j] += Zi * kxs;
      fb[j] += Zi * kys;
      fc[j] += Zi * kzs;
    }
  }
  for (int j = 0; j < LN; ++j) { pacc[j] = pa[j]; fx[j] = fa[j]; fy[j] = fb[j]; fz[j] = fc[j]; }
}

// Per-mode expressions and accumulator order match the original scalar kernels.
inline void rbdmk_head_eval_runs_scalar(int nrun, const RbdmkHeadEvalRun* __restrict R,
                                        const int* __restrict iz,
                                         const double* __restrict txr8,
                                         const double* __restrict txi8,
                                         const double* __restrict tyr8,
                                         const double* __restrict tyi8,
                                         const double* __restrict tzr8,
                                         const double* __restrict tzi8,
                                         const double* __restrict Awr,
                                         const double* __restrict Awi,
                                         const double* __restrict kx, const double* __restrict ky,
                                         const double* __restrict kz, double* __restrict pacc,
                                         double* __restrict fx, double* __restrict fy,
                                         double* __restrict fz) {
  const int LN = RBDMK_HEAD_LANES;
  double pa[RBDMK_HEAD_LANES], fa[RBDMK_HEAD_LANES], fb[RBDMK_HEAD_LANES], fc[RBDMK_HEAD_LANES];
  for (int j = 0; j < LN; ++j) { pa[j] = 0.0; fa[j] = 0.0; fb[j] = 0.0; fc[j] = 0.0; }
  for (int r = 0; r < nrun; ++r) {
    const double* xr = txr8 + (size_t) R[r].ix * LN;
    const double* xi = txi8 + (size_t) R[r].ix * LN;
    const double* yr = tyr8 + (size_t) R[r].iy * LN;
    const double* yi = tyi8 + (size_t) R[r].iy * LN;
    double wr_lane[RBDMK_HEAD_LANES], wi_lane[RBDMK_HEAD_LANES];
    for (int j = 0; j < LN; ++j) {
      wr_lane[j] = xr[j] * yr[j] - xi[j] * yi[j];
      wi_lane[j] = xr[j] * yi[j] + xi[j] * yr[j];
    }
    for (int s = R[r].s0; s < R[r].s0 + R[r].len; ++s) {
      const double* zr = tzr8 + (size_t) iz[s] * LN;
      const double* zi = tzi8 + (size_t) iz[s] * LN;
      const double awr = Awr[s], awi = Awi[s];
      const double kxs = kx[s], kys = ky[s], kzs = kz[s];
      for (int j = 0; j < LN; ++j) {
        const double wr = wr_lane[j], wi = wi_lane[j];
        const double tr = wr * zr[j] - wi * zi[j];
        const double ti = wr * zi[j] + wi * zr[j];
        pa[j] += tr * awr - ti * awi;
        const double Zi = tr * awi + ti * awr;
        fa[j] += Zi * kxs;
        fb[j] += Zi * kys;
        fc[j] += Zi * kzs;
      }
    }
  }
  for (int j = 0; j < LN; ++j) { pacc[j] = pa[j]; fx[j] = fa[j]; fy[j] = fb[j]; fz[j] = fc[j]; }
}

inline void rbdmk_head_eval_runs_scalar(int nrun, const RbdmkHeadEvalRun* __restrict R,
                                        const int* __restrict iz,
                                         const float* __restrict txr8,
                                         const float* __restrict txi8,
                                         const float* __restrict tyr8,
                                         const float* __restrict tyi8,
                                         const float* __restrict tzr8,
                                         const float* __restrict tzi8,
                                         const float* __restrict Awr,
                                         const float* __restrict Awi, const float* __restrict kx,
                                         const float* __restrict ky, const float* __restrict kz,
                                         float* __restrict pacc, float* __restrict fx,
                                         float* __restrict fy, float* __restrict fz) {
  const int LN = RBDMK_HEAD_LANES_F;
  float pa[RBDMK_HEAD_LANES_F], fa[RBDMK_HEAD_LANES_F], fb[RBDMK_HEAD_LANES_F],
      fc[RBDMK_HEAD_LANES_F];
  for (int j = 0; j < LN; ++j) { pa[j] = 0.0f; fa[j] = 0.0f; fb[j] = 0.0f; fc[j] = 0.0f; }
  for (int r = 0; r < nrun; ++r) {
    const float* xr = txr8 + (size_t) R[r].ix * LN;
    const float* xi = txi8 + (size_t) R[r].ix * LN;
    const float* yr = tyr8 + (size_t) R[r].iy * LN;
    const float* yi = tyi8 + (size_t) R[r].iy * LN;
    float wr_lane[RBDMK_HEAD_LANES_F], wi_lane[RBDMK_HEAD_LANES_F];
    for (int j = 0; j < LN; ++j) {
      wr_lane[j] = xr[j] * yr[j] - xi[j] * yi[j];
      wi_lane[j] = xr[j] * yi[j] + xi[j] * yr[j];
    }
    for (int s = R[r].s0; s < R[r].s0 + R[r].len; ++s) {
      const float* zr = tzr8 + (size_t) iz[s] * LN;
      const float* zi = tzi8 + (size_t) iz[s] * LN;
      const float awr = Awr[s], awi = Awi[s];
      const float kxs = kx[s], kys = ky[s], kzs = kz[s];
      for (int j = 0; j < LN; ++j) {
        const float wr = wr_lane[j], wi = wi_lane[j];
        const float tr = wr * zr[j] - wi * zi[j];
        const float ti = wr * zi[j] + wi * zr[j];
        pa[j] += tr * awr - ti * awi;
        const float Zi = tr * awi + ti * awr;
        fa[j] += Zi * kxs;
        fb[j] += Zi * kys;
        fc[j] += Zi * kzs;
      }
    }
  }
  for (int j = 0; j < LN; ++j) { pacc[j] = pa[j]; fx[j] = fa[j]; fy[j] = fb[j]; fz[j] = fc[j]; }
}

#ifdef RBDMK_HAVE_AVX512_TARGET

RBDMK_TGT_AVX512 inline void rbdmk_head_yz_build_avx512(int nty, int ntz, const double* tyr,
                                                        const double* tyi, const double* tzr,
                                                        const double* tzi, double* wr,
                                                        double* wi) {
  for (int a = 0; a < nty; ++a) {
    const __m512d yr = _mm512_set1_pd(tyr[a]), yi = _mm512_set1_pd(tyi[a]);
    double* pr = wr + (size_t) a * ntz;
    double* pi = wi + (size_t) a * ntz;
    int j = 0;
    for (; j + 8 <= ntz; j += 8) {
      const __m512d zr = _mm512_loadu_pd(tzr + j), zi = _mm512_loadu_pd(tzi + j);
      _mm512_storeu_pd(pr + j, _mm512_fnmadd_pd(yi, zi, _mm512_mul_pd(yr, zr)));
      _mm512_storeu_pd(pi + j, _mm512_fmadd_pd(yr, zi, _mm512_mul_pd(yi, zr)));
    }
    if (j < ntz) {
      const __mmask8 m = (__mmask8) ((1u << (ntz - j)) - 1u);
      const __m512d zr = _mm512_maskz_loadu_pd(m, tzr + j);
      const __m512d zi = _mm512_maskz_loadu_pd(m, tzi + j);
      _mm512_mask_storeu_pd(pr + j, m, _mm512_fnmadd_pd(yi, zi, _mm512_mul_pd(yr, zr)));
      _mm512_mask_storeu_pd(pi + j, m, _mm512_fmadd_pd(yr, zi, _mm512_mul_pd(yi, zr)));
    }
  }
}

RBDMK_TGT_AVX512 inline void rbdmk_head_inject_runs_avx512(int nrun, const RbdmkModeRun* R,
                                                           const double* txr, const double* txi,
                                                           const double* wr, const double* wi,
                                                           double qa, double* accre,
                                                           double* accim) {
  for (int r = 0; r < nrun; ++r) {
    const __m512d qwr = _mm512_set1_pd(qa * txr[R[r].ix]);
    const __m512d qwi = _mm512_set1_pd(qa * txi[R[r].ix]);
    const double* zrp = wr + R[r].jyz;
    const double* zip = wi + R[r].jyz;
    double* ar = accre + R[r].s0;
    double* ai = accim + R[r].s0;
    const int len = R[r].len;
    int j = 0;
    for (; j + 8 <= len; j += 8) {
      const __m512d zr = _mm512_loadu_pd(zrp + j), zi = _mm512_loadu_pd(zip + j);
      __m512d a = _mm512_loadu_pd(ar + j), b = _mm512_loadu_pd(ai + j);
      a = _mm512_fnmadd_pd(qwi, zi, _mm512_fmadd_pd(qwr, zr, a));
      b = _mm512_fmadd_pd(qwi, zr, _mm512_fmadd_pd(qwr, zi, b));
      _mm512_storeu_pd(ar + j, a);
      _mm512_storeu_pd(ai + j, b);
    }
    if (j < len) {
      const __mmask8 m = (__mmask8) ((1u << (len - j)) - 1u);
      const __m512d zr = _mm512_maskz_loadu_pd(m, zrp + j);
      const __m512d zi = _mm512_maskz_loadu_pd(m, zip + j);
      __m512d a = _mm512_maskz_loadu_pd(m, ar + j), b = _mm512_maskz_loadu_pd(m, ai + j);
      a = _mm512_fnmadd_pd(qwi, zi, _mm512_fmadd_pd(qwr, zr, a));
      b = _mm512_fmadd_pd(qwi, zr, _mm512_fmadd_pd(qwr, zi, b));
      _mm512_mask_storeu_pd(ar + j, m, a);
      _mm512_mask_storeu_pd(ai + j, m, b);
    }
  }
}

RBDMK_TGT_AVX512 inline void rbdmk_head_eval_chunk_avx512(
    int ph, const int* ix, const int* iy, const int* iz, const double* txr8, const double* txi8,
    const double* tyr8, const double* tyi8, const double* tzr8, const double* tzi8,
    const double* Awr, const double* Awi, const double* kx, const double* ky, const double* kz,
    double* pacc, double* fx, double* fy, double* fz) {
  __m512d pa = _mm512_setzero_pd(), fa = _mm512_setzero_pd(), fb = _mm512_setzero_pd(),
          fc = _mm512_setzero_pd();
  for (int s = 0; s < ph; ++s) {
    const size_t jx = (size_t) ix[s] * 8, jy = (size_t) iy[s] * 8, jz = (size_t) iz[s] * 8;
    const __m512d xr = _mm512_loadu_pd(txr8 + jx), xi = _mm512_loadu_pd(txi8 + jx);
    const __m512d yr = _mm512_loadu_pd(tyr8 + jy), yi = _mm512_loadu_pd(tyi8 + jy);
    const __m512d zr = _mm512_loadu_pd(tzr8 + jz), zi = _mm512_loadu_pd(tzi8 + jz);
    const __m512d wr = _mm512_fnmadd_pd(xi, yi, _mm512_mul_pd(xr, yr));
    const __m512d wi = _mm512_fmadd_pd(xr, yi, _mm512_mul_pd(xi, yr));
    const __m512d tr = _mm512_fnmadd_pd(wi, zi, _mm512_mul_pd(wr, zr));
    const __m512d ti = _mm512_fmadd_pd(wr, zi, _mm512_mul_pd(wi, zr));
    const __m512d awr = _mm512_set1_pd(Awr[s]), awi = _mm512_set1_pd(Awi[s]);
    pa = _mm512_add_pd(pa, _mm512_fnmadd_pd(ti, awi, _mm512_mul_pd(tr, awr)));
    const __m512d Zi = _mm512_fmadd_pd(tr, awi, _mm512_mul_pd(ti, awr));
    fa = _mm512_fmadd_pd(Zi, _mm512_set1_pd(kx[s]), fa);
    fb = _mm512_fmadd_pd(Zi, _mm512_set1_pd(ky[s]), fb);
    fc = _mm512_fmadd_pd(Zi, _mm512_set1_pd(kz[s]), fc);
  }
  _mm512_storeu_pd(pacc, pa);
  _mm512_storeu_pd(fx, fa);
  _mm512_storeu_pd(fy, fb);
  _mm512_storeu_pd(fz, fc);
}

// ---- FP32, 16 lanes: the three kernels the PRODUCTION head actually runs ----
// One zmm holds 16 floats, so each of these does twice the work per instruction
// its FP64 twin above does, with the same instruction count. That -- not the
// halved bytes -- is the arithmetic half of the FP32 win; the byte half is the
// leaf field, the node fields and the wire all halving.

RBDMK_TGT_AVX512 inline void rbdmk_head_yz_build_avx512(int nty, int ntz, const float* tyr,
                                                        const float* tyi, const float* tzr,
                                                        const float* tzi, float* wr, float* wi) {
  for (int a = 0; a < nty; ++a) {
    const __m512 yr = _mm512_set1_ps(tyr[a]), yi = _mm512_set1_ps(tyi[a]);
    float* pr = wr + (size_t) a * ntz;
    float* pi = wi + (size_t) a * ntz;
    int j = 0;
    for (; j + 16 <= ntz; j += 16) {
      const __m512 zr = _mm512_loadu_ps(tzr + j), zi = _mm512_loadu_ps(tzi + j);
      _mm512_storeu_ps(pr + j, _mm512_fnmadd_ps(yi, zi, _mm512_mul_ps(yr, zr)));
      _mm512_storeu_ps(pi + j, _mm512_fmadd_ps(yr, zi, _mm512_mul_ps(yi, zr)));
    }
    if (j < ntz) {
      const __mmask16 m = (__mmask16) ((1u << (ntz - j)) - 1u);
      const __m512 zr = _mm512_maskz_loadu_ps(m, tzr + j);
      const __m512 zi = _mm512_maskz_loadu_ps(m, tzi + j);
      _mm512_mask_storeu_ps(pr + j, m, _mm512_fnmadd_ps(yi, zi, _mm512_mul_ps(yr, zr)));
      _mm512_mask_storeu_ps(pi + j, m, _mm512_fmadd_ps(yr, zi, _mm512_mul_ps(yi, zr)));
    }
  }
}

RBDMK_TGT_AVX512 inline void rbdmk_head_inject_runs_avx512(int nrun, const RbdmkModeRun* R,
                                                           const float* txr, const float* txi,
                                                           const float* wr, const float* wi,
                                                           float qa, float* accre, float* accim) {
  for (int r = 0; r < nrun; ++r) {
    const __m512 qwr = _mm512_set1_ps(qa * txr[R[r].ix]);
    const __m512 qwi = _mm512_set1_ps(qa * txi[R[r].ix]);
    const float* zrp = wr + R[r].jyz;
    const float* zip = wi + R[r].jyz;
    float* ar = accre + R[r].s0;
    float* ai = accim + R[r].s0;
    const int len = R[r].len;
    int j = 0;
    for (; j + 16 <= len; j += 16) {
      const __m512 zr = _mm512_loadu_ps(zrp + j), zi = _mm512_loadu_ps(zip + j);
      __m512 a = _mm512_loadu_ps(ar + j), b = _mm512_loadu_ps(ai + j);
      a = _mm512_fnmadd_ps(qwi, zi, _mm512_fmadd_ps(qwr, zr, a));
      b = _mm512_fmadd_ps(qwi, zr, _mm512_fmadd_ps(qwr, zi, b));
      _mm512_storeu_ps(ar + j, a);
      _mm512_storeu_ps(ai + j, b);
    }
    if (j < len) {
      const __mmask16 m = (__mmask16) ((1u << (len - j)) - 1u);
      const __m512 zr = _mm512_maskz_loadu_ps(m, zrp + j);
      const __m512 zi = _mm512_maskz_loadu_ps(m, zip + j);
      __m512 a = _mm512_maskz_loadu_ps(m, ar + j), b = _mm512_maskz_loadu_ps(m, ai + j);
      a = _mm512_fnmadd_ps(qwi, zi, _mm512_fmadd_ps(qwr, zr, a));
      b = _mm512_fmadd_ps(qwi, zr, _mm512_fmadd_ps(qwr, zi, b));
      _mm512_mask_storeu_ps(ar + j, m, a);
      _mm512_mask_storeu_ps(ai + j, m, b);
    }
  }
}

RBDMK_TGT_AVX512 inline void rbdmk_head_eval_chunk_avx512(
    int ph, const int* ix, const int* iy, const int* iz, const float* txr8, const float* txi8,
    const float* tyr8, const float* tyi8, const float* tzr8, const float* tzi8, const float* Awr,
    const float* Awi, const float* kx, const float* ky, const float* kz, float* pacc, float* fx,
    float* fy, float* fz) {
  __m512 pa = _mm512_setzero_ps(), fa = _mm512_setzero_ps(), fb = _mm512_setzero_ps(),
         fc = _mm512_setzero_ps();
  for (int s = 0; s < ph; ++s) {
    const size_t jx = (size_t) ix[s] * 16, jy = (size_t) iy[s] * 16, jz = (size_t) iz[s] * 16;
    const __m512 xr = _mm512_loadu_ps(txr8 + jx), xi = _mm512_loadu_ps(txi8 + jx);
    const __m512 yr = _mm512_loadu_ps(tyr8 + jy), yi = _mm512_loadu_ps(tyi8 + jy);
    const __m512 zr = _mm512_loadu_ps(tzr8 + jz), zi = _mm512_loadu_ps(tzi8 + jz);
    const __m512 wr = _mm512_fnmadd_ps(xi, yi, _mm512_mul_ps(xr, yr));
    const __m512 wi = _mm512_fmadd_ps(xr, yi, _mm512_mul_ps(xi, yr));
    const __m512 tr = _mm512_fnmadd_ps(wi, zi, _mm512_mul_ps(wr, zr));
    const __m512 ti = _mm512_fmadd_ps(wr, zi, _mm512_mul_ps(wi, zr));
    const __m512 awr = _mm512_set1_ps(Awr[s]), awi = _mm512_set1_ps(Awi[s]);
    pa = _mm512_add_ps(pa, _mm512_fnmadd_ps(ti, awi, _mm512_mul_ps(tr, awr)));
    const __m512 Zi = _mm512_fmadd_ps(tr, awi, _mm512_mul_ps(ti, awr));
    fa = _mm512_fmadd_ps(Zi, _mm512_set1_ps(kx[s]), fa);
    fb = _mm512_fmadd_ps(Zi, _mm512_set1_ps(ky[s]), fb);
    fc = _mm512_fmadd_ps(Zi, _mm512_set1_ps(kz[s]), fc);
  }
  _mm512_storeu_ps(pacc, pa);
  _mm512_storeu_ps(fx, fa);
  _mm512_storeu_ps(fy, fb);
  _mm512_storeu_ps(fz, fc);
}

// Hoisted XY products retain the original FMA instructions.
RBDMK_TGT_AVX512 inline void rbdmk_head_eval_runs_avx512(
    int nrun, const RbdmkHeadEvalRun* R, const int* iz, const double* txr8, const double* txi8,
    const double* tyr8, const double* tyi8, const double* tzr8, const double* tzi8,
    const double* Awr, const double* Awi, const double* kx, const double* ky, const double* kz,
    double* pacc, double* fx, double* fy, double* fz) {
  __m512d pa = _mm512_setzero_pd(), fa = _mm512_setzero_pd(), fb = _mm512_setzero_pd(),
          fc = _mm512_setzero_pd();
  for (int r = 0; r < nrun; ++r) {
    const size_t jx = (size_t) R[r].ix * 8, jy = (size_t) R[r].iy * 8;
    const __m512d xr = _mm512_loadu_pd(txr8 + jx), xi = _mm512_loadu_pd(txi8 + jx);
    const __m512d yr = _mm512_loadu_pd(tyr8 + jy), yi = _mm512_loadu_pd(tyi8 + jy);
    const __m512d wr = _mm512_fnmadd_pd(xi, yi, _mm512_mul_pd(xr, yr));
    const __m512d wi = _mm512_fmadd_pd(xr, yi, _mm512_mul_pd(xi, yr));
    for (int s = R[r].s0; s < R[r].s0 + R[r].len; ++s) {
      const size_t jz = (size_t) iz[s] * 8;
      const __m512d zr = _mm512_loadu_pd(tzr8 + jz), zi = _mm512_loadu_pd(tzi8 + jz);
      const __m512d tr = _mm512_fnmadd_pd(wi, zi, _mm512_mul_pd(wr, zr));
      const __m512d ti = _mm512_fmadd_pd(wr, zi, _mm512_mul_pd(wi, zr));
      const __m512d awr = _mm512_set1_pd(Awr[s]), awi = _mm512_set1_pd(Awi[s]);
      pa = _mm512_add_pd(pa, _mm512_fnmadd_pd(ti, awi, _mm512_mul_pd(tr, awr)));
      const __m512d Zi = _mm512_fmadd_pd(tr, awi, _mm512_mul_pd(ti, awr));
      fa = _mm512_fmadd_pd(Zi, _mm512_set1_pd(kx[s]), fa);
      fb = _mm512_fmadd_pd(Zi, _mm512_set1_pd(ky[s]), fb);
      fc = _mm512_fmadd_pd(Zi, _mm512_set1_pd(kz[s]), fc);
    }
  }
  _mm512_storeu_pd(pacc, pa);
  _mm512_storeu_pd(fx, fa);
  _mm512_storeu_pd(fy, fb);
  _mm512_storeu_pd(fz, fc);
}

RBDMK_TGT_AVX512 inline void rbdmk_head_eval_runs_avx512(
    int nrun, const RbdmkHeadEvalRun* R, const int* iz, const float* txr8, const float* txi8,
    const float* tyr8, const float* tyi8, const float* tzr8, const float* tzi8, const float* Awr,
    const float* Awi, const float* kx, const float* ky, const float* kz, float* pacc, float* fx,
    float* fy, float* fz) {
  __m512 pa = _mm512_setzero_ps(), fa = _mm512_setzero_ps(), fb = _mm512_setzero_ps(),
         fc = _mm512_setzero_ps();
  for (int r = 0; r < nrun; ++r) {
    const size_t jx = (size_t) R[r].ix * 16, jy = (size_t) R[r].iy * 16;
    const __m512 xr = _mm512_loadu_ps(txr8 + jx), xi = _mm512_loadu_ps(txi8 + jx);
    const __m512 yr = _mm512_loadu_ps(tyr8 + jy), yi = _mm512_loadu_ps(tyi8 + jy);
    const __m512 wr = _mm512_fnmadd_ps(xi, yi, _mm512_mul_ps(xr, yr));
    const __m512 wi = _mm512_fmadd_ps(xr, yi, _mm512_mul_ps(xi, yr));
    for (int s = R[r].s0; s < R[r].s0 + R[r].len; ++s) {
      const size_t jz = (size_t) iz[s] * 16;
      const __m512 zr = _mm512_loadu_ps(tzr8 + jz), zi = _mm512_loadu_ps(tzi8 + jz);
      const __m512 tr = _mm512_fnmadd_ps(wi, zi, _mm512_mul_ps(wr, zr));
      const __m512 ti = _mm512_fmadd_ps(wr, zi, _mm512_mul_ps(wi, zr));
      const __m512 awr = _mm512_set1_ps(Awr[s]), awi = _mm512_set1_ps(Awi[s]);
      pa = _mm512_add_ps(pa, _mm512_fnmadd_ps(ti, awi, _mm512_mul_ps(tr, awr)));
      const __m512 Zi = _mm512_fmadd_ps(tr, awi, _mm512_mul_ps(ti, awr));
      fa = _mm512_fmadd_ps(Zi, _mm512_set1_ps(kx[s]), fa);
      fb = _mm512_fmadd_ps(Zi, _mm512_set1_ps(ky[s]), fb);
      fc = _mm512_fmadd_ps(Zi, _mm512_set1_ps(kz[s]), fc);
    }
  }
  _mm512_storeu_ps(pacc, pa);
  _mm512_storeu_ps(fx, fa);
  _mm512_storeu_ps(fy, fb);
  _mm512_storeu_ps(fz, fc);
}

#endif    // RBDMK_HAVE_AVX512_TARGET

}    // namespace LAMMPS_NS

// ===========================================================================
// NEAR-FIELD TAIL KERNELS (sampled channel), AVX-512 + portable
// ===========================================================================
//
// The tail carries p = 20 sampled modes against the head's |H| = 365, so it was
// never the headline cost -- but after the head kernels above it is what is left:
// a profile of the vectorized build (perf, np=1, L=80, gcc -O3) puts 3.35 % of
// TOTAL runtime in eval_from_incoming's own body and 1.19 % in inject_tail,
// against 2.44 % + 1.38 % in the two head kernels. So the tail is now the larger
// of the two near-field channels in the profile, and the same three levers apply.
//
// WHAT IS AND IS NOT VECTORIZED HERE. The transcendental is NOT: rbdmk_sincos_f
// stays exactly as it is (SVML under icpx, libm otherwise), because replacing
// libm's sin/cos with a polynomial is a change to the project's transcendental
// accuracy, not a change of loop shape, and is not this task's call to make. The
// measured size of that remaining item is in the task report. Everything AROUND
// the transcendental is vectorized:
//
//   rbdmk_dotwrap_f          the phase argument: 8-lane FP64 dot product with the
//                            atom broadcast, reduced mod 2pi in DOUBLE and only
//                            then narrowed -- the double reduction is not an
//                            optimisation detail, it is the correctness rule
//                            rbdmk_wrap_to_f above exists for (4x error growth
//                            without it, measured; fp32head-experiment §3.3).
//   rbdmk_square_renorm_soa  the dyadic level advance: **SCALAR ONLY -- a deliberate
//                            island, do not vectorize it.** A 16-lane FP32 version
//                            was written, measured and REMOVED in 9995a32; the note
//                            at the function says why and what it cost. Vectorizing
//                            it again would undo that, so if you are here looking
//                            for lanes, read that note first.
//   rbdmk_tail_inject        the leaf accumulation: 16-lane FP32, mode-lane, and
//                            deliberately NOT an FMA (see the note there).
//   rbdmk_tail_eval_chunk    the target algebra: 8-lane FP64, ATOM-lane, reading
//                            the FP32 chain lane-transposed and widening it in
//                            register (vcvtps2pd), so the chain keeps its FP32
//                            storage (the locked channel dtype) while the target
//                            algebra keeps its FP64 arithmetic. Exactly the split
//                            the scalar code has.
//
// LAYOUTS. The two tail kernels vectorize on opposite axes, so the caller keeps
// the phase chain in the layout each one wants: SoA (tre[s], tim[s]) for the
// mode-lane injector, and LANE-TRANSPOSED (t8r[s*LANES + lane]) for the atom-lane
// evaluator. Both are float, both are the same numbers as the legacy
// std::complex<float> chain.

namespace LAMMPS_NS {

// ph[s] = wrap_to_pi(kx[s]*x0 + ky[s]*x1 + kz[s]*x2), computed in double.
inline void rbdmk_dotwrap_f_scalar(const double* __restrict kx, const double* __restrict ky,
                                   const double* __restrict kz, double x0, double x1, double x2,
                                   int p, float* __restrict ph) {
  for (int s = 0; s < p; ++s) ph[s] = rbdmk_wrap_to_f(kx[s] * x0 + ky[s] * x1 + kz[s] * x2);
}

// re/im <- (re + i im)^2 / |(re + i im)^2|, elementwise over m entries.
// accumulate()'s hand-rolled square-and-renormalize, verbatim, on SoA storage.
//
// THERE IS DELIBERATELY NO AVX-512 VARIANT OF THIS ONE, and the reason is the most
// useful thing measured in this task. A 16-lane FP32 version is trivial to write
// and was written; it made the injected tail coefficients differ from the scalar
// chain by 4.47e-08 relative RMS, and the tail force by 6.98e-08. Bisecting the
// tail kernels one at a time showed this kernel was the ENTIRE source: with the
// scalar renormalize and everything else vectorized, the injected tail
// coefficients are **bitwise identical** to the legacy path (0.000e+00, all three
// pairings) and the tail force floor falls to 6.7e-11 -- a thousandfold tighter.
//
// WHY IT CANNOT BE FIXED BY WRITING BETTER INTRINSICS. The mismatch is
// fp-contraction, not lane arithmetic: gcc compiles this scalar body with
// -ffp-contract=fast (its default) and fuses `a*a - b*b` and `r2*r2 + i2*i2`
// into FMAs of ITS choosing, and an intrinsic sequence can only guess which of
// fmsub/fnmadd/mul-then-add it picked -- a guess that would silently change with
// the compiler version. Both the fused and the non-fused intrinsic forms were
// measured and BOTH gave 4.47e-08.
//
// WHY THAT MATTERS ENOUGH TO GIVE UP THE LANES. The chain is FP32 and 4.47e-08
// is well inside the project's documented FP32 pipeline band (2.3e-07 - 5.8e-07),
// so this is not an accuracy problem. It is an INVARIANT problem: at one rank the
// tree backend reproduces the reference solver's forces to 3.5e-13, and a
// vectorized renormalize moves that to 3.9e-08 -- five orders of the project's
// ability to tell a bug in this channel from its own rounding, spent on a kernel
// whose measured cost is ~2-3 % of the step. The same argument the fp32head
// experiment made against an FP32 head applies here, at a much better price.
// If it is ever wanted back, the honest route is to make the SCALAR side
// contraction-free too, so both sides are specified rather than inferred.
inline void rbdmk_square_renorm_soa_scalar(float* __restrict re, float* __restrict im, int m) {
  for (int k = 0; k < m; ++k) {
    const float a = re[k], b = im[k];
    const float r2 = a * a - b * b, i2 = 2.0f * a * b;
    const float n2 = r2 * r2 + i2 * i2;
    if (n2 > 0.0f) {
      const float inv = 1.0f / std::sqrt(n2);
      re[k] = r2 * inv;
      im[k] = i2 * inv;
    } else {
      re[k] = r2;
      im[k] = i2;
    }
  }
}

// accre/accim += q * conj(t): the twist formulation's source phase.
//
// NOT an FMA, on purpose. `blk[s] += qa * std::conj(t[s])` is a multiply and then
// an add, and this kernel's job is to reproduce it -- the FP32 accumulation is
// CHAIN, not algebra (see the note on rbdmk_square_renorm_soa below), so fusing
// the multiply-add here would change the stored coefficients at the FP32 level for
// no measurable speed. Because the leaf block starts zeroed and the counting sort
// is stable, `acc[s]` accumulated in the atoms' original order and then added to a
// zero block gives back exactly the scalar path's value.
inline void rbdmk_tail_inject_scalar(int p, const float* __restrict tre,
                                     const float* __restrict tim, float qa,
                                     float* __restrict accre, float* __restrict accim) {
  for (int s = 0; s < p; ++s) {
    accre[s] += qa * tre[s];
    accim[s] -= qa * tim[s];
  }
}

// Atom-lane target algebra. Awr/Awi are A_{l,s} with the whole weight
// a_level*(1/p)*pairFactor/pi_pair already folded in, kx/ky/kz the level-l
// reciprocal components. See rbdmk_head_eval_chunk_* for the shape and for why
// the unused lanes of a short chunk must be zero.
//
// `lstride` is the lane stride of the transposed chain, i.e. element (s, lane)
// lives at t8r[s*lstride + lane]. It exists because the evaluator's atom chunk
// is the HEAD kernel's width (RBDMK_EVAL_CHUNK -- 16 in the FP32 production
// build) while this kernel is 8-lane FP64 either way, so the caller sweeps a
// chunk in RBDMK_EVAL_CHUNK/RBDMK_HEAD_LANES passes, passing `t8r + off` with
// the full chunk stride. With lstride == RBDMK_HEAD_LANES and one pass this is
// bit-for-bit what the single-pass form computed.
inline void rbdmk_tail_eval_chunk_scalar(int p, const float* __restrict t8r,
                                         const float* __restrict t8i, int lstride,
                                         const double* __restrict Awr,
                                         const double* __restrict Awi,
                                         const double* __restrict kx, const double* __restrict ky,
                                         const double* __restrict kz, double* __restrict pacc,
                                         double* __restrict fx, double* __restrict fy,
                                         double* __restrict fz) {
  const int LN = RBDMK_HEAD_LANES;
  double pa[RBDMK_HEAD_LANES], fa[RBDMK_HEAD_LANES], fb[RBDMK_HEAD_LANES], fc[RBDMK_HEAD_LANES];
  for (int j = 0; j < LN; ++j) { pa[j] = 0.0; fa[j] = 0.0; fb[j] = 0.0; fc[j] = 0.0; }
  for (int s = 0; s < p; ++s) {
    const float* tr8 = t8r + (size_t) s * lstride;
    const float* ti8 = t8i + (size_t) s * lstride;
    const double awr = Awr[s], awi = Awi[s];
    const double kxs = kx[s], kys = ky[s], kzs = kz[s];
    for (int j = 0; j < LN; ++j) {
      const double tr = (double) tr8[j], ti = (double) ti8[j];
      pa[j] += tr * awr - ti * awi;
      const double Zi = tr * awi + ti * awr;
      fa[j] += Zi * kxs;
      fb[j] += Zi * kys;
      fc[j] += Zi * kzs;
    }
  }
  for (int j = 0; j < LN; ++j) { pacc[j] = pa[j]; fx[j] = fa[j]; fy[j] = fb[j]; fz[j] = fc[j]; }
}

#ifdef RBDMK_HAVE_AVX512_TARGET

RBDMK_TGT_AVX512 inline void rbdmk_dotwrap_f_avx512(const double* kx, const double* ky,
                                                    const double* kz, double x0, double x1,
                                                    double x2, int p, float* ph) {
  const __m512d b0 = _mm512_set1_pd(x0), b1 = _mm512_set1_pd(x1), b2 = _mm512_set1_pd(x2);
  const __m512d two_pi = _mm512_set1_pd(6.283185307179586476925286766559);
  const __m512d inv_two_pi = _mm512_set1_pd(0.15915494309189533576888376337251);
  int s = 0;
  for (; s + 8 <= p; s += 8) {
    __m512d d = _mm512_add_pd(_mm512_mul_pd(_mm512_loadu_pd(kx + s), b0),
                              _mm512_mul_pd(_mm512_loadu_pd(ky + s), b1));
    d = _mm512_add_pd(d, _mm512_mul_pd(_mm512_loadu_pd(kz + s), b2));
    // std::nearbyint in the default rounding mode = round to nearest even, no
    // inexact exception: roundscale imm8 = 0x08 (bit 3 suppresses, bits[1:0]=0).
    // CAVEAT: 0x08 HARDCODES nearest-even, while std::nearbyint honours the
    // CURRENT dynamic mode. They agree under the default FP environment, which is
    // the only one LAMMPS runs in, but a caller that had changed the rounding mode
    // would get a different phase here than from the scalar path. Use imm8 0x04
    // (bit 2 = use MXCSR) if this ever has to follow the dynamic mode.
    const __m512d r = _mm512_roundscale_pd(_mm512_mul_pd(d, inv_two_pi), 0x08);
    _mm256_storeu_ps(ph + s, _mm512_cvtpd_ps(_mm512_fnmadd_pd(two_pi, r, d)));
  }
  if (s < p) {
    const __mmask8 m = (__mmask8) ((1u << (p - s)) - 1u);
    __m512d d = _mm512_add_pd(_mm512_mul_pd(_mm512_maskz_loadu_pd(m, kx + s), b0),
                              _mm512_mul_pd(_mm512_maskz_loadu_pd(m, ky + s), b1));
    d = _mm512_add_pd(d, _mm512_mul_pd(_mm512_maskz_loadu_pd(m, kz + s), b2));
    const __m512d r = _mm512_roundscale_pd(_mm512_mul_pd(d, inv_two_pi), 0x08);
    _mm256_mask_storeu_ps(ph + s, m, _mm512_cvtpd_ps(_mm512_fnmadd_pd(two_pi, r, d)));
  }
}

RBDMK_TGT_AVX512 inline void rbdmk_tail_inject_avx512(int p, const float* tre, const float* tim,
                                                      float qa, float* accre, float* accim) {
  const __m512 qv = _mm512_set1_ps(qa);
  int s = 0;
  for (; s + 16 <= p; s += 16) {
    _mm512_storeu_ps(accre + s, _mm512_add_ps(_mm512_loadu_ps(accre + s),
                                              _mm512_mul_ps(qv, _mm512_loadu_ps(tre + s))));
    _mm512_storeu_ps(accim + s, _mm512_sub_ps(_mm512_loadu_ps(accim + s),
                                              _mm512_mul_ps(qv, _mm512_loadu_ps(tim + s))));
  }
  if (s < p) {
    const __mmask16 m = (__mmask16) ((1u << (p - s)) - 1u);
    _mm512_mask_storeu_ps(
        accre + s, m,
        _mm512_add_ps(_mm512_maskz_loadu_ps(m, accre + s),
                      _mm512_mul_ps(qv, _mm512_maskz_loadu_ps(m, tre + s))));
    _mm512_mask_storeu_ps(
        accim + s, m,
        _mm512_sub_ps(_mm512_maskz_loadu_ps(m, accim + s),
                      _mm512_mul_ps(qv, _mm512_maskz_loadu_ps(m, tim + s))));
  }
}

RBDMK_TGT_AVX512 inline void rbdmk_tail_eval_chunk_avx512(int p, const float* t8r,
                                                          const float* t8i, int lstride,
                                                          const double* Awr, const double* Awi,
                                                          const double* kx, const double* ky,
                                                          const double* kz, double* pacc,
                                                          double* fx, double* fy, double* fz) {
  __m512d pa = _mm512_setzero_pd(), fa = _mm512_setzero_pd(), fb = _mm512_setzero_pd(),
          fc = _mm512_setzero_pd();
  for (int s = 0; s < p; ++s) {
    // The FP32 chain widens in register: the storage stays float (the locked
    // channel dtype) and the algebra stays FP64, which is what the scalar code's
    // `(double) t[s].real() * A[s].real()` does term by term.
    const __m512d tr = _mm512_cvtps_pd(_mm256_loadu_ps(t8r + (size_t) s * lstride));
    const __m512d ti = _mm512_cvtps_pd(_mm256_loadu_ps(t8i + (size_t) s * lstride));
    const __m512d awr = _mm512_set1_pd(Awr[s]), awi = _mm512_set1_pd(Awi[s]);
    pa = _mm512_add_pd(pa, _mm512_fnmadd_pd(ti, awi, _mm512_mul_pd(tr, awr)));
    const __m512d Zi = _mm512_fmadd_pd(tr, awi, _mm512_mul_pd(ti, awr));
    fa = _mm512_fmadd_pd(Zi, _mm512_set1_pd(kx[s]), fa);
    fb = _mm512_fmadd_pd(Zi, _mm512_set1_pd(ky[s]), fb);
    fc = _mm512_fmadd_pd(Zi, _mm512_set1_pd(kz[s]), fc);
  }
  _mm512_storeu_pd(pacc, pa);
  _mm512_storeu_pd(fx, fa);
  _mm512_storeu_pd(fy, fb);
  _mm512_storeu_pd(fz, fc);
}

#endif    // RBDMK_HAVE_AVX512_TARGET

}    // namespace LAMMPS_NS

// ===========================================================================
// FAR-FIELD KERNELS (global reciprocal channel), FP32 + AVX-512
// ===========================================================================
//
// WHY. The far field was the last FP64 channel in the solver and the worst
// kernel in it: rbebench-report.md §6 measures 3.96 ns/(mode*atom) against
// RBE's 0.865 best and the head channel's 1.008, i.e. 4.6x off. The owner's
// directive (2026-08-11) is to convert it the way RBE is written -- FP32,
// 16-lane AVX-512 -- under the same precision policy the near field already
// runs: STORED/COMMUNICATED/ACCUMULATED channel data FP32, PHASE ARGUMENTS
// DOUBLE AND DOUBLE-REDUCED BEFORE NARROWING (see RbdmkHeadScalar above; the
// growth-with-box-edge hazard fp32head-experiment.md §3.3 measured is the same
// hazard here, and kappa.r is just as unbounded).
//
// WHERE THE TIME WENT, MEASURED by test/rbdmk/bench_farkernel.cpp on ccmlin078
// (Cascade Lake). THESE DIGITS ARE THE ARCHIVED ONES --
// .superpowers/sdd/2026-08-10-tree-comm-opt/far32-data/raw.*.txt -- so this table,
// the report and the raw files agree; an earlier version of this comment carried
// numbers from a throwaway standalone probe instead and matched neither.
//
//   sincos of one already-reduced phase        ns/element
//     gcc -O3, scalar libm                        11.892
//     gcc -O3, the FP64 pair the OLD far field called
//                                                 24.078     <-- what was replaced
//     gcc -O3, libmvec _ZGVeN16v_{sin,cos}f        0.627     38.4x vs that
//     icpx -O3 v4, the same FP64 pair              2.652     <-- what was replaced
//     icpx -O3 v4, _mm512_sincos_ps x16 (fused)    0.526      5.0x vs that
//     icpx -O3 native, fused                       0.467
//     icpx -O3 native, separate sin+cos            0.671      the fused form is 1.44x
//
// So on a gcc build the far field was ~100 % scalar libm (24.078 of a 30.510
// ns/(mode*atom) pass), and the single largest item in this conversion is the
// 16-lane sincos, not the FP32 algebra around it.
//
// WHICH TOOLCHAIN IS PRODUCTION: icpx, per the owner's directive. The gcc rows above
// are kept because gcc must still COMPILE and because they are what the archived
// files hold, but the production figure is the icpx one and its true zmm-width value
// is the owner's rbe_bench job to publish -- both icpx arms archived here were later
// found to carry the 256-bit __svml_sincosf8_l9 body, so they are NOT zmm numbers.
//
// THREE SINCOS BACKENDS, ONE ENTRY POINT (rbdmk_far_sincos16):
//
//  1. icpx + SVML: the FUSED `_mm512_sincos_ps`. This DELIBERATELY re-opens the
//     landmine recorded at rbdmk_sincos above -- the combined pointer-output form
//     produced garbage (E_long +1.16e6) inside LAMMPS once. That note is about
//     `_mm512_sincos_PD`; the FP32 form is what src/KSPACE/rbe.cpp has always
//     used, correctly, and rbebench-report.md §6.1 documents the evidence that
//     it is correct there (Coulomb energy within 0.007 % of PPPM, p^(-1/2) error
//     law over a 100x range of P). Measured here it is worth 1.19x (v4) to 1.32x
//     (native) over the separate entry points. It is nevertheless GATED, not
//     assumed: test_farvec.cpp compares it against the separate form and against
//     the scalar libm reference in one binary, and -DRBDMK_NO_FUSED_SINCOS falls
//     back to the separate entry points without touching anything else.
//  2. gcc/clang + glibc >= 2.22: libmvec's `_ZGVeN16v_sinf`/`_ZGVeN16v_cosf`,
//     the vector-ABI symbols the compiler itself would emit under
//     `-ffast-math -fopenmp-simd`, called directly so that the win needs NO
//     build flag (the same rule the head kernels follow: a gcc DEV build is -O3
//     with no -march, so a `#ifdef __AVX512F__` path would be dead code there --
//     [I1] this used to say "production", which since the icpx directive is
//     false; production carries -march=x86-64-v4). Runtime-dispatched through
//     rbdmk_avx512_supported(), so a non-AVX-512 machine gets the scalar path.
//     Accuracy measured against a double reference on [-pi,pi]: max |error|
//     1.10e-07 = 0.9 ulp of float, i.e. INSIDE one float ulp -- tighter than
//     libmvec's own 4-ulp contract and tighter than SVML's measured 1.1 ulp.
//     -DRBDMK_NO_LIBMVEC removes it.
//  3. Everything else: std::cos/std::sin per element. Always compiled, and it is
//     the in-binary reference the numerics gate measures the other two against.
//
// THIS WAS A NEW ENTRY POINT AND NOT A CHANGE TO rbdmk_sincos_f ON PURPOSE: the
// near-field tail is gated at its own measured floors and moving them was outside
// the far-field task's blast radius. RESOLVED 2026-08-11 (icpx-migration task):
//   * the libmvec half of the lead is CANCELLED -- gcc is compiles-only under the
//     owner's icpx directive, so a libmvec near tail would buy a toolchain nobody
//     ships;
//   * the FUSED-SINCOS half was ADOPTED, in rbdmk_sincos_f itself, with the floor
//     re-derivation the note above asks for -- then REVERTED the same day because
//     it miscompiled, then RE-ADOPTED on 2026-08-12 behind an out-of-line call
//     boundary, which is what makes it correct there.
//
// AND THE TWO ENTRY POINTS STILL MUST NOT BE MERGED, which the 2026-08-12 task
// measured rather than assumed. Routing the near tail through THIS function --
// the far field's exact, shipping, gate-verified helper -- reproduces the
// miscompilation in full (50 gate failures, unchanged from the near tail's own
// inlined form). The far field is correct because ITS callers keep no FP scalar
// live in a vector register across the sincos, not because this code is written
// differently; that is a property of rbdmk_far.cpp's loop structure and it does
// not travel to a new caller. So "share the working helper" is a refuted
// hypothesis with a number attached, not an outstanding cleanup.
//
// The two functions therefore differ in their non-SVML fallbacks -- the far entry
// point has a libmvec arm for the compiles-only gcc build, the near one does not --
// and in their SVML shape: the far one is inlined, the near one is not, and the
// near one's `noinline` is load-bearing.

#if defined(RBDMK_ENABLE_SVML) && defined(__INTEL_LLVM_COMPILER) && defined(__AVX512F__)
#define RBDMK_FAR_SINCOS_SVML 1
#elif defined(RBDMK_HAVE_AVX512_TARGET) && defined(__GLIBC__) && !defined(RBDMK_NO_LIBMVEC) && \
    (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 22))
#define RBDMK_FAR_SINCOS_LIBMVEC 1
// glibc's vector-math ABI. Declared here rather than reached through a pragma so
// that no build flag is involved; `-lm` already pulls libmvec in as-needed
// (/usr/lib64/libm.so is a linker script that names it), which is why nothing in
// the build system had to change.
extern "C" __m512 _ZGVeN16v_sinf(__m512) __attribute__((target("avx512f")));
extern "C" __m512 _ZGVeN16v_cosf(__m512) __attribute__((target("avx512f")));
#endif

namespace LAMMPS_NS {

// The portable reference. cs[k] = cos(ph[k]), sn[k] = sin(ph[k]).
inline void rbdmk_far_sincos16_scalar(const float* ph, float* cs, float* sn, int n) {
  for (int k = 0; k < n; ++k) {
    cs[k] = std::cos(ph[k]);
    sn[k] = std::sin(ph[k]);
  }
}

#if defined(RBDMK_FAR_SINCOS_SVML)
inline void rbdmk_far_sincos16_vec(const float* ph, float* cs, float* sn, int n) {
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m512 x = _mm512_loadu_ps(ph + k);
#ifdef RBDMK_NO_FUSED_SINCOS
    _mm512_storeu_ps(sn + k, _mm512_sin_ps(x));
    _mm512_storeu_ps(cs + k, _mm512_cos_ps(x));
#else
    __m512 c;
    const __m512 s = _mm512_sincos_ps(&c, x);
    _mm512_storeu_ps(sn + k, s);
    _mm512_storeu_ps(cs + k, c);
#endif
  }
  if (k < n) {    // masked tail: no scalar remainder loop
    const __mmask16 m = (__mmask16) ((1u << (n - k)) - 1u);
    const __m512 x = _mm512_maskz_loadu_ps(m, ph + k);
#ifdef RBDMK_NO_FUSED_SINCOS
    _mm512_mask_storeu_ps(sn + k, m, _mm512_sin_ps(x));
    _mm512_mask_storeu_ps(cs + k, m, _mm512_cos_ps(x));
#else
    __m512 c;
    const __m512 s = _mm512_sincos_ps(&c, x);
    _mm512_mask_storeu_ps(sn + k, m, s);
    _mm512_mask_storeu_ps(cs + k, m, c);
#endif
  }
}
#elif defined(RBDMK_FAR_SINCOS_LIBMVEC)
// The masked tail the SVML path uses is NOT available here: libmvec's vector ABI
// has no masked variant, and feeding it garbage lanes would be a real fault (a
// denormal or NaN in an unused lane is fine for sin/cos, but reading past the
// caller's buffer is not). The remainder therefore goes through the scalar path,
// which is at most 15 elements out of tens of thousands.
RBDMK_TGT_AVX512 inline void rbdmk_far_sincos16_mvec(const float* ph, float* cs, float* sn,
                                                     int n) {
  int k = 0;
  for (; k + 16 <= n; k += 16) {
    const __m512 x = _mm512_loadu_ps(ph + k);
    _mm512_storeu_ps(sn + k, _ZGVeN16v_sinf(x));
    _mm512_storeu_ps(cs + k, _ZGVeN16v_cosf(x));
  }
  for (; k < n; ++k) {
    cs[k] = std::cos(ph[k]);
    sn[k] = std::sin(ph[k]);
  }
}
inline void rbdmk_far_sincos16_vec(const float* ph, float* cs, float* sn, int n) {
  if (rbdmk_avx512_supported())
    rbdmk_far_sincos16_mvec(ph, cs, sn, n);
  else
    rbdmk_far_sincos16_scalar(ph, cs, sn, n);
}
#else
inline void rbdmk_far_sincos16_vec(const float* ph, float* cs, float* sn, int n) {
  rbdmk_far_sincos16_scalar(ph, cs, sn, n);
}
#endif

// Which backend a binary actually holds. Printed by the gates and the bench so a
// number is never quoted without the path that produced it.
inline const char* rbdmk_far_sincos_name() {
#if defined(RBDMK_FAR_SINCOS_SVML)
#ifdef RBDMK_NO_FUSED_SINCOS
  return "svml-separate-x16";
#else
  return "svml-fused-x16";
#endif
#elif defined(RBDMK_FAR_SINCOS_LIBMVEC)
  return rbdmk_avx512_supported() ? "libmvec-x16" : "scalar-libm(no-avx512-cpu)";
#else
  return "scalar-libm";
#endif
}
// ===========================================================================
// THE SHIPPING FAR PASSES: rbe.cpp's TWO LOOPS, LITERALLY
// ===========================================================================
//
// [OWNER OVERRIDE 2026-08-12] "The far field shall be implemented EXACTLY as
// RBE's kernel: single fused in-register pass, all-FP32 end to end (phase,
// sincos, structure-factor accumulation, apply) -- matching RBE's per-mode
// performance is the goal."  The target is src/KSPACE/rbe.cpp's kernel at
// 0.94 ns/(mode*atom) (rbebench-report.md §12.1, size-invariant to 0.2 % across
// L=80 and L=160, which is what validates the normalization).
//
// WHAT THIS REPLACED, AND WHY THE FOUR-KERNEL SHAPE COULD NOT REACH 0.94.
// The first FP32 far field (2026-08-11) ran FOUR kernels per mode over
// n-long arrays -- phase -> ph[], sincos -> cs[]/sn[], structure factor,
// apply -- and measured 2.31 ns/(mode*atom) at the locked operating point,
// decomposed as phase 0.86 + sincos 0.69 + sf 0.15 + apply 0.85
// (rbebench-report.md §12.2, task-far32-report.md §2.2). Three of those four
// rows are STREAMING, not arithmetic: AVX-512 bought the phase kernel 1.03x
// and the apply kernel 1.02x, which is the signature of a kernel that is
// waiting on memory. Counting the float traffic per (mode, atom) of that
// shape: phase writes 1, sincos reads 1 + writes 2, sf reads 3, apply reads 3
// and read-modify-writes 8 -- eighteen 4-byte words, ~72 B per (mode, atom),
// i.e. ~370 MB per step at pF=100 / n=51 345, against a working set that
// cannot be tiled because every array is n long.
//
// THE FUSED SHAPE CARRIES NOTHING BETWEEN KERNELS. Both passes below keep the
// phase, the sincos results and every accumulator IN REGISTERS for the whole
// inner loop; the only memory the inner loop touches is the FP32 position/charge
// SoA (16 B per atom, read once per 16-mode block in pass 1 and once per atom in
// pass 2) and one 4-float store per atom at the very end of pass 2. At pF=100 /
// n=51 345 that is ~6.5 MB per step instead of ~370 MB, and the 616 kB
// position+charge working set is L2-resident.
//
// THE PRICE, PAID DELIBERATELY: sincos IS EVALUATED TWICE PER (mode, atom).
// rbe.cpp's two passes have OPPOSITE lane axes -- pass 1 puts 16 MODES in the
// lanes and broadcasts the atom, pass 2 puts 16 ATOMS in the lanes and
// broadcasts the mode -- so neither can reuse the other's transcendental, and
// the phase table that would let them (the four-kernel shape's cs[]/sn[]) is
// exactly the thing whose streaming cost this restructure removes. Per (mode,
// atom) the count is ceil(pF/16)*16/pF + 1 = 2.12 at pF=100. Trading 2.12
// register-resident transcendentals for 1 transcendental plus 18 words of DRAM
// traffic is the whole bet, and rbe.cpp's measured 0.94 is the evidence that it
// is the right way round.
//
// PADDING. Pass 1's lanes are modes, so pF is rounded UP to a multiple of 16
// with zero-k modes whose outputs the caller discards -- 12 idle lanes of 112 at
// pF=100 (10.7 %). This is the regime rbebench-report.md §5.1 measures RBE's
// shape getting worse in, and at the LOCKED operating point (pF=100) it costs
// 10.7 % of one of two passes. At pF=20 it would cost 60 % of one pass, which is
// why the earlier four-kernel shape (atom-lane in both passes, zero waste) was
// the right call for pF=20 and is the wrong call for pF=100 -- the operating
// point moved, so the loop shape follows it. Pass 2's lanes are atoms and its
// mode loop is scalar, so it wastes nothing at any pF.
//
// PRECISION: ALL-FP32, RAW, END TO END -- and this RETIRES two rules that were
// written here as MANDATORY. Per the override:
//
//   * THE PHASE IS RAW FP32. positions are narrowed to float, k is narrowed to
//     float, the dot product is a float FMA chain, and NOTHING reduces it mod
//     2*pi before the transcendental -- SVML's own argument reduction sees the
//     full |k.x|, which reaches several hundred radians on a production box. The
//     resulting phase error is ~|k.x|*eps32, i.e. 1e-5..1e-4 rad, and it GROWS
//     LINEARLY WITH THE BOX EDGE. The owner has accepted that explicitly: it
//     sits 4+ orders below the far channel's own sampling noise (rel 0.2-0.9 at
//     the locked point, rbebench-report.md §12.1). The double-reduced phase
//     that used to be mandatory here is retained as rbdmk_far_phase_scalar
//     below, NOT SHIPPING, so the gate can keep pricing what was given up.
//
//   * THE STRUCTURE-FACTOR ACCUMULATOR IS FP32, in a zmm register, one
//     accumulator per mode-lane over all n atoms -- rbe.cpp's `Real = Real +
//     qq * Cos`. The FP64-accumulate/FP32-store rule that used to be mandatory
//     here is retired with it. That sum has ~sqrt(n) cancellation, so its
//     relative error grows like eps32*sqrt(n/2); the alternative is retained as
//     rbdmk_far_sf_scalar below, NOT SHIPPING, and test_farvec row D prices it.
//
// ***THE "ONE FLOAT ROUNDING" ERA IS OVER FOR THIS CHANNEL.*** The pre-override
// far floor was 1.27e-07 relRMS on force = 1.07 eps32, flat in the box edge. It
// is now a box-size-dependent 1e-5..1e-4-class number, DERIVED ON THE LARGEST
// SUPPORTED DECK (L=160) and with the growth-with-L printed by the gate rather
// than assumed away. test_farvec.cpp rows B and C are where those numbers live;
// do not quote the old 1.27e-07 for anything after this commit.
//
// LANE COUNT is 16 in both passes: 16 floats = one zmm, and the scalar arms
// below are written as 16-wide lane emulations of exactly the same expressions
// so that the portable arm is a genuine CONTROL -- same arithmetic, same
// per-lane order, differing only in whether the lanes are registers or an array
// (the numerics gate's row A is that comparison, and it reads at FP32 rounding).
enum { RBDMK_FAR_LANES = 16 };

// ---------------------------------------------------------------------------
// NON-SHIPPING PRECISION REFERENCES, retained on purpose.
//
// These two are what the override gave up. They are NOT called by production
// (nothing in rbdmk_far.cpp reaches them); they exist so that test_farvec.cpp
// and bench_farkernel.cpp can keep measuring the accuracy AND the cost of the
// alternative, instead of the report asserting that the trade was worth it. A
// rule that is retired without its measurement left standing cannot be revisited.
// ---------------------------------------------------------------------------

// The DOUBLE-REDUCED phase: ph[j] = wrap_to_pi(kx*X0[j] + ky*X1[j] + kz*X2[j])
// with the dot product and the mod-2*pi reduction both in double and the
// narrowing on the store. This is what the shipping raw-FP32 phase replaced; it
// is flat in the box edge where the shipping one grows linearly, and
// test_farvec row C prints both so the growth is a measurement at the gate site.
inline void rbdmk_far_phase_scalar(const double* __restrict X0, const double* __restrict X1,
                                   const double* __restrict X2, double kx, double ky, double kz,
                                   int n, float* __restrict ph) {
  for (int j = 0; j < n; ++j) ph[j] = rbdmk_wrap_to_f(kx * X0[j] + ky * X1[j] + kz * X2[j]);
}

// The FP64-ACCUMULATE / FP32-STORE structure factor:
//   sfr += sum_j q_j cos(k.x_j),  sfi -= sum_j q_j sin(k.x_j)
// accumulated in double. This is what the shipping FP32 register accumulator
// replaced. The reason it used to be mandatory still holds arithmetically -- the
// sum is atom-count long and its terms cancel by ~sqrt(n) (water's
// q_j = +-0.4238 with random phases, so |Sf| ~ sqrt(n)*|q| while sum|q_j| ~
// n*|q|: a 200x cancellation at L=80 and 640x at L=160) -- so an FP32
// accumulator's relative error grows like eps32*sqrt(n/2) and the FP64 one does
// not. test_farvec row D measures both at two box sizes and prints the ratio;
// the override accepts the FP32 one because the number it produces is still 4+
// orders under the sampling noise.
inline void rbdmk_far_sf_scalar(const float* __restrict qf, const float* __restrict cs,
                                const float* __restrict sn, int n, double* sfr, double* sfi) {
  double r = 0.0, i = 0.0;
  for (int j = 0; j < n; ++j) {
    r += (double) qf[j] * (double) cs[j];
    i -= (double) qf[j] * (double) sn[j];
  }
  *sfr = r;
  *sfi = i;
}

// ---------------------------------------------------------------------------
// PASS 1 -- STRUCTURE FACTORS. MODE-LANE, ATOM-OUTER. rbe.cpp's first loop.
//
//   for each block of 16 modes:
//     re = im = 0                                  (registers, FP32)
//     for each atom j:
//       ph  = kx*x_j + ky*y_j + kz*z_j             (raw FP32 FMA chain)
//       s,c = sincos(ph)                           (in register, fused)
//       re += q_j*c ;  im -= q_j*s
//     store re -> sfr[block], im -> sfi[block]
//
// kxm/kym/kzm and sfr/sfi are pFpad long with pFpad a multiple of 16; the
// padding entries carry k = 0 (so their phase is 0 and no NaN can enter a lane)
// and their outputs are discarded by the caller.
//
// SIGN CONVENTION is the one the whole far channel uses and it is NOT rbe.cpp's:
// Sf_s = sum_j q_j exp(-i k_s.x_j), so the imaginary part SUBTRACTS. rbe.cpp
// accumulates +q*Sin and flips the sign later in its force pass; keeping RBDMK's
// convention here is what lets the FP64 oracle pair stay the reference.
//
// THE SCALAR ARM IS AN EXACT 16-WIDE LANE EMULATION, AND IT HAS TO BE. Before the
// override, an arm that let the compiler pick its own fp-contraction was a fine
// control: the phase was double-reduced, so a 1-ulp difference in the dot product
// was 1 ulp of a number in [-pi, pi]. With a RAW FP32 phase at several hundred
// radians, 1 ulp of the dot product is ~2e-5 RAD -- the same size as the floor
// this arm exists to measure -- and an FP32 structure-factor accumulator
// n atoms deep turns a per-step contraction difference into ~eps32*sqrt(n/2) =
// 1e-5 relative as well. So both scalar pass kernels below write every multiply-
// add as an explicit std::fma, expression for expression against the AVX-512 arm.
// Consequence, stated because it is a real cost: in a build whose baseline ISA has
// no FMA (gcc -O3 with no -march, which is what the portable arm is) std::fma is a
// libm CALL. The portable arm was already slower than the FP64 path it replaced
// (task-far32-report.md §2.2) and is a correctness fallback, never a performance
// path -- but it is now slower still, and that is the price of it remaining a
// control rather than merely a second implementation.
// ---------------------------------------------------------------------------
inline void rbdmk_far_sfpass_scalar(const float* __restrict X0, const float* __restrict X1,
                                    const float* __restrict X2, const float* __restrict qf, int n,
                                    const float* __restrict kxm, const float* __restrict kym,
                                    const float* __restrict kzm, int pFpad, float* __restrict sfr,
                                    float* __restrict sfi) {
  for (int s0 = 0; s0 < pFpad; s0 += RBDMK_FAR_LANES) {
    float kx[RBDMK_FAR_LANES], ky[RBDMK_FAR_LANES], kz[RBDMK_FAR_LANES];
    float re[RBDMK_FAR_LANES], im[RBDMK_FAR_LANES];
    for (int l = 0; l < RBDMK_FAR_LANES; ++l) {
      kx[l] = kxm[s0 + l];
      ky[l] = kym[s0 + l];
      kz[l] = kzm[s0 + l];
      re[l] = 0.0f;
      im[l] = 0.0f;
    }
    for (int j = 0; j < n; ++j) {
      const float x0 = X0[j], x1 = X1[j], x2 = X2[j], qj = qf[j];
      for (int l = 0; l < RBDMK_FAR_LANES; ++l) {
        // std::fma, NOT `a*b + c`, AND THAT IS WHAT MAKES THIS ARM A CONTROL.
        // See the note above rbdmk_far_sfpass_scalar's declaration: with a raw
        // FP32 phase at several hundred radians, ONE ulp of difference in the dot
        // product is ~2e-5 rad, so a control that let the compiler choose its own
        // contraction would disagree with the vector arm at 1e-5 -- the same size
        // as the floor it is supposed to be measuring. Written as explicit FMAs
        // the two arms agree BITWISE wherever they also share a sincos backend.
        const float ph = std::fma(kz[l], x2, std::fma(ky[l], x1, kx[l] * x0));
        re[l] = std::fma(qj, std::cos(ph), re[l]);
        im[l] = std::fma(-qj, std::sin(ph), im[l]);
      }
    }
    for (int l = 0; l < RBDMK_FAR_LANES; ++l) {
      sfr[s0 + l] = re[l];
      sfi[s0 + l] = im[l];
    }
  }
}

// ---------------------------------------------------------------------------
// PASS 2 -- POTENTIAL + FORCE APPLY. ATOM-LANE, MODE-OUTER. rbe.cpp's second loop.
//
//   for each block of 16 atoms:
//     load x,y,z,q                                 (registers)
//     pa = fx = fy = fz = 0                        (registers, FP32)
//     for each mode s:
//       ph  = kx_s*x + ky_s*y + kz_s*z             (raw FP32 FMA chain)
//       s,c = sincos(ph)                           (in register, fused)
//       pa += c*Ar_s - s*Ai_s
//       ci  = q*(c*Ai_s + s*Ar_s) ;  f_a += ci*k_s[a]
//     add pa,fx,fy,fz into the caller's FP64 pot/force  (ONE add per atom)
//
// A = (Ar, Ai) is the mode's whole complex weight with everything folded in:
// A = factor*w*Sf, factor = (1/pF)*(2/V)/pi_pair -- formed in DOUBLE once per
// mode by the caller (O(pF), not O(pF*n)) and narrowed once, so no FP32 division
// or reciprocal-lattice arithmetic happens per atom. That hoist is the one piece
// of the pre-override design that survives unchanged, and it is also what
// rbdmk_head_eval_chunk_* does with Awr/Awi.
//
// THE OUTPUT GOES STRAIGHT INTO THE CALLER'S ARRAYS, with `+=` and never an
// overwrite, because the near channel writes the same pot/force. rbe.cpp stages
// its force through an n-long `F[][3]` scratch and adds it in a separate O(n)
// pass; here the staging buffer is 16 floats on the stack, which is the same
// structure with the scratch tiled to one register block and four n-long streams
// removed. EXACTLY ONE FP32->FP64 add lands per atom per call, which is what
// makes test_farvec row F2's bitwise-2x claim true.
//
// TAIL BLOCK: lanes past n are masked to zero, so their phase is 0 and their
// charge is 0 -- no NaN, no read past the buffer, and nothing stored.
// ---------------------------------------------------------------------------
inline void rbdmk_far_applypass_scalar(const float* __restrict X0, const float* __restrict X1,
                                       const float* __restrict X2, const float* __restrict qf,
                                       int n, const float* __restrict kxm,
                                       const float* __restrict kym, const float* __restrict kzm,
                                       const float* __restrict Ar, const float* __restrict Ai,
                                       int pF, double* __restrict pot, double* __restrict force) {
  for (int j0 = 0; j0 < n; j0 += RBDMK_FAR_LANES) {
    const int nl = (n - j0 < RBDMK_FAR_LANES) ? (n - j0) : RBDMK_FAR_LANES;
    float x0[RBDMK_FAR_LANES], x1[RBDMK_FAR_LANES], x2[RBDMK_FAR_LANES], qq[RBDMK_FAR_LANES];
    float pa[RBDMK_FAR_LANES], fx[RBDMK_FAR_LANES], fy[RBDMK_FAR_LANES], fz[RBDMK_FAR_LANES];
    for (int l = 0; l < RBDMK_FAR_LANES; ++l) {
      const bool live = (l < nl);
      x0[l] = live ? X0[j0 + l] : 0.0f;
      x1[l] = live ? X1[j0 + l] : 0.0f;
      x2[l] = live ? X2[j0 + l] : 0.0f;
      qq[l] = live ? qf[j0 + l] : 0.0f;
      pa[l] = fx[l] = fy[l] = fz[l] = 0.0f;
    }
    for (int s = 0; s < pF; ++s) {
      const float kx = kxm[s], ky = kym[s], kz = kzm[s], ar = Ar[s], ai = Ai[s];
      for (int l = 0; l < RBDMK_FAR_LANES; ++l) {
        // Explicit FMAs, expression for expression against the AVX-512 arm --
        // same reason as in rbdmk_far_sfpass_scalar.
        const float ph = std::fma(kz, x2[l], std::fma(ky, x1[l], kx * x0[l]));
        const float c = std::cos(ph), sv = std::sin(ph);
        pa[l] += std::fma(-sv, ai, c * ar);
        const float ci = qq[l] * std::fma(sv, ar, c * ai);
        fx[l] = std::fma(ci, kx, fx[l]);
        fy[l] = std::fma(ci, ky, fy[l]);
        fz[l] = std::fma(ci, kz, fz[l]);
      }
    }
    for (int l = 0; l < nl; ++l) {
      pot[j0 + l] += (double) pa[l];
      force[3 * (j0 + l) + 0] += (double) fx[l];
      force[3 * (j0 + l) + 1] += (double) fy[l];
      force[3 * (j0 + l) + 2] += (double) fz[l];
    }
  }
}

#ifdef RBDMK_HAVE_AVX512_TARGET

// THE PASS KERNELS' FUNCTION ATTRIBUTE, and the asymmetry is deliberate.
//
// Under icpx+SVML the SVML guard already required __AVX512F__, i.e. the whole
// translation unit is compiled at -march=x86-64-v4 with -qopt-zmm-usage=high, and
// the sincos call site's ISA context is EXACTLY what
// tools/verify_rbdmk_codegen.py pins (__svml_sincosf16_z0, the 512-bit body --
// the ISA suffix is the entire signal and an f8 form is a build failure). Adding
// __attribute__((target(...))) around that call site would change the context the
// pinned symbol is selected in for no benefit, so here the macro is EMPTY and the
// kernels take the unit's own -march, exactly as rbdmk_far_sincos16_vec has since
// the FP32 conversion landed.
//
// Under gcc there is no -march (a gcc DEV build is plain -O3, so an
// `#ifdef __AVX512F__` path would be dead code there -- [I1] this used to say
// "production", which the icpx directive made false: production is icpx with
// -march=x86-64-v4) and the target attribute is the only way AVX-512 reaches the
// emitted code under gcc -- the same rule the head kernels follow.
#if defined(RBDMK_FAR_SINCOS_SVML)
#define RBDMK_FAR_TGT
#else
#define RBDMK_FAR_TGT RBDMK_TGT_AVX512
#endif

// ---- 16-lane sincos, REGISTER IN / REGISTER OUT -----------------------------
//
// THIS IS rbe.cpp's CALL SHAPE, COPIED: `Sin = _mm512_sincos_ps(&Cos, Moment);`
// with `Cos` a loop-local __m512 that never reaches memory. The array-to-array
// rbdmk_far_sincos16_vec above cannot be used inside a fused loop -- storing the
// phase and reloading cos/sin is the traffic this restructure exists to delete --
// so this is a NEW CALL-SITE SHAPE for the fused sincos, and a new call-site
// shape for THIS intrinsic is a thing that has to be proven, not assumed:
//
//   rbdmk_sincos_f (near tail, this file) MISCOMPILES with the fused form above
//   -O0 -- relRMS 0.000e+00 at -O0 and 1.000e+00 at -O1/-O2/-O3, the cos output
//   returned THROUGH A POINTER failing to reach the caller once the optimizer
//   touches it. That is the same pointer-output shape as `__m512* c` here.
//
// WHY THIS ONE IS TRUSTED ANYWAY, and it is evidence rather than optimism:
//   (a) it is not an approximation of rbe.cpp's shape, it IS rbe.cpp's shape --
//       a loop-local __m512 whose address is taken and which the callee writes
//       once -- and rbe.cpp has shipped it inside LAMMPS for the whole project's
//       life, with an independently verified p^(-1/2) error law and Coulomb
//       energy within 0.007 % of PPPM (rbebench-report.md §6.1);
//   (b) test/rbdmk/run_farvec.sh compares it against the in-binary SCALAR
//       CONTROL (`scalar` arm: every vector backend compiled out) and against
//       the FP64 oracle, in ONE process, with the backend each arm got ASSERTED
//       from the banner -- a cos that failed to reach the caller reads as O(1)
//       there, not as a floor shift;
//   (c) that comparison is run at -O0, -O1, -O2 and -O3, because the near-tail
//       fault was invisible at -O0 and total at -O1 and above. An -O-level table
//       is the only shape of evidence that would have caught it.
// -DRBDMK_NO_FUSED_SINCOS switches this to the separate entry points without
// touching anything else, and run_farvec.sh builds that arm every run.
//
// ***IT WAS NOT TRUSTED, AND THE FAULT WAS OBSERVED HERE ONCE -- BUT SEE THE
// NON-REPRODUCTION NOTE BELOW THE TABLE BEFORE RELYING ON ANY OF IT.***
//
// Measured 2026-08-12, this node (Cascade Lake), icpx 2025.0.4, the locked flag
// set, `rbdmk_far_sfpass_avx512` against its own scalar control in ONE process:
//
//     -O level    structure factor, avx512 vs scalar (rel)
//     -O0         0            (exact, to FP32 rounding)
//     -O1         O(1) WRONG   (mode 0: -0.229 correct, -217.8 computed)
//     -O2         O(1) WRONG   (identical wrong values)
//     -O3         O(1) WRONG   (identical wrong values)
//     gcc -O2     0            (libmvec backend: correct at every level)
//
// ***THIS TABLE IS A HISTORICAL OBSERVATION AND IS NOT CURRENTLY REPRODUCIBLE.***
// Read this before drawing any conclusion from it.
//
// A later archival re-run (farrbe-data/clobber_nonreproduction.ccmlin078.log) rebuilt
// the same probe against THREE kernel shapes x 4 optimization levels x {boundary,
// no boundary} = 24 cells on the same node with the same compiler, and ALL 24 CAME
// OUT CORRECT -- including `prerebase`, which is src/KSPACE at fd21d98, the exact
// state the fault was first seen in. The same sweep on worker6060 (Ice Lake) is also
// clean.
//
// ***SCOPE: THAT PROBE EXERCISES PASS 1 ONLY.*** clobber_probe.cpp calls
// rbdmk_far_sfpass_{scalar,avx512} and nothing else, so rbdmk_far_applypass_avx512 --
// which holds the LARGER live set (eight zmm against five) and is therefore the MORE
// exposed pass -- is not in the 24 cells. It is covered in-suite by test_farvec row W2
// instead, which is bitwise. So "not reproducible" is ESTABLISHED for pass 1 and
// ASSERTED-BUT-NOT-PROBED for pass 2. The `-DRBDMK_FAR_INLINE_SINCOS` arm now carries `always_inline` and
// run_farvec.sh asserts FROM THE OBJECT that the boundary symbol is gone, so a clean
// cell means "inlined and correct", not "the compiler declined to inline".
//
// So the honest status is: THE FAULT WAS OBSERVED, the values in the table above are
// what it produced, and it cannot be re-derived today in any configuration tried.
// What changed between the observation and the re-run is not known. Nothing here may
// be presented as a live fault, and no gate may claim to detect one.
//
// ***WHY THE BOUNDARY STAYS ANYWAY, AND IT IS NOT THE 1.18x ARGUMENT THAT WAS FIRST
// WRITTEN HERE: ON THE SHIPPING TILED KERNEL THE BOUNDARY COSTS ~1 %.*** Measured
// same node, same run, adjacent (farrbe-data/bench_farkernel.worker6060.log):
// tile 16 WITH the boundary 1.132, WITHOUT it 1.119 ns/(mode*atom). The tiling
// already recovered essentially all of the boundary's cost, so keeping it buys
// insurance against an unreproducible fault for about one percent -- which is not a
// trade that needs an owner. The 1.18x figure that used to be quoted here compared
// tiled-with-boundary against UNTILED-without-boundary (0.956): two changes at once,
// exactly the cross-configuration error class this file warns about elsewhere.
//
// ***ALL THREE SIGNATURES QUOTED IN THIS TREE ARE THE SAME FAULT ON DIFFERENT
// INPUTS, AND HERE IS THE KEY***, because a reader comparing them would otherwise
// think two are stale. They differ only in the probe's atom count and which lane is
// quoted:
//
//     (-0.229 vs -217.8)   mode 0 of the n=1024 standalone probe (the table above)
//     (-503.4, 0.0)        a PAD lane of that SAME n=1024 probe -- sum q there is
//                          -0.8476 and the clobbered value read -503.4
//     (-2048.0, 0.0)       a pad lane of test_farvec row W1's n=4096 cell, where
//                          sum q is again -0.8476. verify_rbdmk_codegen.py and
//                          test_icpx_guard.sh quote this one because row W is what
//                          they gate.
//
// The invariant across all three -- and the actual signature -- is that the
// IMAGINARY part is EXACTLY right while the real part is wrong by 2-3 orders.
//
// So the near-tail fault is NOT specific to the near tail and NOT specific to
// rbdmk_sincos_f's call shape. Per task-fusedtail-report.md's corrected
// mechanism, it is an icpx REGISTER CLOBBER-MODEL FAULT: across an INLINED fused
// SVML sincos, the caller's live FP registers are not treated as clobbered, so
// caller values that were live across the call come back as garbage. The pad-lane
// evidence pins it on the CALLER's values rather than on the cos output: a
// zero-k mode must give Sf = (sum q, 0) = (-0.8476, 0) and it computed
// (-503.4, 0.0) -- the imaginary part, which depends only on sin, is EXACTLY
// right while the real part is wrong by 600x, which cannot happen if the fault
// were the cos result failing to reach the caller.
//
// WHY r.cpp-STYLE PROBES SAID "FINE": four hand-written loop shapes -- `__m512 c`
// declared inside the loop, declared outside it (rbe.cpp's literal shape), routed
// through an explicit stack slot, and the separate sin/cos entry points -- ALL
// passed at every -O level. They hold THREE live zmm across the call; the real
// kernel holds FIVE (kx, ky, kz, re, im). Resemblance to a passing probe, and
// resemblance to rbe.cpp, are both worthless as evidence here. Only the real
// kernel against its own control at every -O level is evidence.
//
// ***THE FIX IS AN OPAQUE CALL BOUNDARY, AND IT IS LOAD-BEARING.*** `noinline`
// forces the compiler to honour the ABI's clobber set at the call, which is the
// thing the inlined form gets wrong. Verified: correct at -O0, -O1, -O2 and -O3
// after this attribute, in the same probe that failed at -O1+ without it. The
// cost is a spill of the live accumulators around each call plus one stack
// round-trip for the cos output -- measured at the pass level in
// bench_farkernel, and it is the same dodge (and the same measured price band)
// task-fusedtail found for the near tail.
//
// DO NOT REMOVE THE ATTRIBUTE TO "LET IT INLINE". There is no build-level warning
// for this fault, the wrong answer is not slower, and gcc cannot see it at all --
// so the only thing standing between a removed `noinline` and a silently wrong
// far field is run_farvec.sh's -O sweep. -DRBDMK_FAR_INLINE_SINCOS drops the
// attribute and is the FAIL-FIRST PROOF for that sweep and for test_farvec's row
// W: it exists so the fault stays reproducible on a future compiler that might
// have fixed it (in which case the dodge can be retired -- with a measurement,
// not a hope). It is opt-in and a production build must not carry it, exactly as
// -DRBDMK_USE_FUSED_SINCOS_NEAR is for the near tail's own instance.
//
// DO NOT PROPAGATE THIS TO rbdmk_sincos_f EITHER. The asymmetry between the two
// units is measured and tools/verify_rbdmk_codegen.py enforces it per translation
// unit; "making them consistent" is how the broken form would ship.
// ***THE FAIL-FIRST ARM MUST FORCE INLINING, NOT MERELY PERMIT IT.*** An earlier
// version of this flag only DROPPED `noinline`, which made a green fail-first arm
// ambiguous: it was equally consistent with "the compiler inlined it and the fault
// is gone" and with "the compiler declined to inline, so nothing was tested". A
// probe that cannot distinguish those two cannot support a conclusion about either.
// `always_inline` removes the ambiguity at the source, and run_farvec.sh's sweep
// additionally ASSERTS FROM THE OBJECT that the boundary symbol is absent -- so a
// green fail-first arm now means "inlined, and correct anyway" rather than "unknown".
#ifdef RBDMK_FAR_INLINE_SINCOS
#define RBDMK_FAR_SINCOS_BOUNDARY __attribute__((always_inline))
#else
#define RBDMK_FAR_SINCOS_BOUNDARY __attribute__((noinline))
#endif
// NOTE THE ATTRIBUTE IS ON THE TILE, NOT HERE. rbdmk_far_sincos16_reg is a plain
// inline: its ONLY caller is rbdmk_far_sincos_tile below, which IS out-of-line, and
// which holds no live FP value across it -- so inlining this into that is safe for
// the same reason the intrinsic inside it is. It was `noinline` for one commit and
// that was a mistake worth 1.317 -> the number in the tile sweep: it put a call
// back per 16 lanes and defeated most of the tiling.
RBDMK_FAR_TGT inline __m512 rbdmk_far_sincos16_reg(__m512 x, __m512* c) {
#if defined(RBDMK_FAR_SINCOS_SVML)
#ifdef RBDMK_NO_FUSED_SINCOS
  *c = _mm512_cos_ps(x);
  return _mm512_sin_ps(x);
#else
  return _mm512_sincos_ps(c, x);
#endif
#elif defined(RBDMK_FAR_SINCOS_LIBMVEC)
  *c = _ZGVeN16v_cosf(x);
  return _ZGVeN16v_sinf(x);
#else
  // No 16-lane transcendental in this build (gcc with -DRBDMK_NO_LIBMVEC). The
  // FP32 vector ALGEBRA is still exercised -- which is exactly what
  // run_farvec.sh's `nolibmvec` arm is for: it isolates the backend from the
  // kernels. Correct, and slow, and never a production path.
  float b[RBDMK_FAR_LANES], cb[RBDMK_FAR_LANES], sb[RBDMK_FAR_LANES];
  _mm512_storeu_ps(b, x);
  for (int l = 0; l < RBDMK_FAR_LANES; ++l) {
    cb[l] = std::cos(b[l]);
    sb[l] = std::sin(b[l]);
  }
  *c = _mm512_loadu_ps(cb);
  return _mm512_loadu_ps(sb);
#endif
}

// ---- THE TILED OPAQUE BOUNDARY, which is why the boundary now costs ~1 % ---------
//
// rbdmk_far_sincos16_reg above sits behind an out-of-line boundary because icpx was
// once observed to miscompile the INLINED fused SVML sincos when the caller holds live
// FP registers across it (see the non-reproduction note further down -- the fault is
// NOT currently reproducible). ***UNTILED, that boundary was expensive: 1.735 against
// 0.956 ns/(mode*atom) on the same shape, i.e. 1.81x. TILED, it costs ~1 %: 1.132 with
// it against 1.119 without, same kernel, same run*** -- which is the entire point of
// this function, and the numbers are in the tile-sweep table below.
//
// SO "1.81x" IS AN UNTILED-ERA FIGURE and must not be quoted as the shipping cost, and
// the earlier claim that it was "the entire gap to rbe.cpp" is WITHDRAWN: §4 of the
// report measures the shipping gap at ~1.28x with the boundary contributing ~1 % of it.
//
// THE COST WAS MISMEASURED TWICE AND BOTH LESSONS ARE WORTH KEEPING:
//
//   +2.9 %   from a bench that calls these kernels DIRECTLY. Not the production
//            number: the direct call sites compile under different register pressure
//            and are SLOWER than the same kernels reached through
//            structure_factors_f / accumulate_f -- measured at **1.13x** (kernels-only
//            1.282 vs whole-pass 1.132) and **1.18x** (1.325 vs 1.119) in the archived
//            run. (An earlier note said "~1.8x SLOWER" on untiled-era evidence -- the
//            1.712-vs-0.956 pair -- and that FACTOR is retracted; the LESSON is not.
//            A kernel row slower than the pass that contains it is the bench's
//            context, not the kernel, so price through the solver's entry points.)
//   1.81x    correct for the UNTILED boundary, wrong for this one.
//
// WHY THE BOUNDARY COST ANYTHING AT ALL UNTILED. Pass 2 holds EIGHT live zmm across
// the call (x0,x1,x2,qq and the four accumulators) and pass 1 holds five. `noinline`
// makes the compiler honour the ABI clobber set, so all of them spill and reload ONCE
// PER MODE, and the
// call is also a hard scheduling barrier that stops one iteration's transcendental
// from overlapping the next iteration's algebra.
//
// THE FIX IS TO AMORTIZE THE BOUNDARY, NOT TO REMOVE IT. This function is `noinline`
// -- so the ABI clobber set is honoured exactly as before, and the caller's live
// values are safe -- but it does TILE many sincos evaluations per crossing. Inside
// it, the fused sincos IS inlined, and that is safe here for a reason rather than by
// luck: this function holds NO live FP value of its own across the intrinsic. Its
// entire live set is two pointers and an integer counter, so there is nothing for the
// clobber-model fault to destroy. The hazard is a property of the CALLER's live FP
// registers, and this caller has none.
//
// So the safety property is unchanged and the price falls by the tile factor. Live
// values spill once per RBDMK_FAR_TILE modes (pass 2) or atoms (pass 1) instead of
// once per one, at the cost of a stack round-trip of 3 floats per element -- L1
// resident, since a tile is RBDMK_FAR_TILE*16*3*4 bytes.
//
// THIS IS THE SAME PATTERN AS THE NEAR TAIL'S rbdmk_sincos_f_fused_noinline, AND IT
// IS DELIBERATELY A SECOND FUNCTION RATHER THAN A SHARED ONE. Both are out-of-line
// array-to-array 16-lane sincos boundaries and both exist for the identical clobber
// fault, but the near tail has ONE backend (icpx + SVML, under its own guard) while
// the far field has THREE (SVML fused, SVML separate, libmvec, and a scalar
// fallback) and must compile with none of them; sharing one function would put the
// near tail's guard chain in the far field's build matrix. The two units are also
// gated at separately measured floors on purpose -- see rbdmk_far_sincos16's note.
// If a future change makes the guards identical, merging them is the right move; do
// it with both suites green, not on the strength of the resemblance.
//
// RBDMK_FAR_TILE IS MEASURED, NOT CHOSEN. Sweep on worker6060 (Ice Lake-SP,
// Xeon Platinum 8362), icpx 2025.0.4 with the locked flags, bench_farkernel
// n=51 345 pF=100 reps=20, the whole-pass row through the solver's own entry
// points, ns/(mode*atom):
//
//     tile        4      8     16     32     64
//                 1.440  1.238  1.127  1.128  1.116
//
// It PLATEAUS at 16: 32 is flat and 64 buys 1.0 % for four times the stack, so 16
// is where the curve stops paying. Reference points from the same harness, same
// node, same flags:
//
//     no boundary, SAME (tiled) kernel -- the apples-to-apples arm         1.119
//     no boundary, UNTILED kernel (a DIFFERENT shape; do not subtract
//       this from the row above -- two changes at once)                   0.956
//     rbe.cpp itself, whole k-space (rbebench-report.md section 12.1)    0.938-0.940
//     un-tiled register-output boundary (fd21d98)                        1.735
//     tiled but with the boundary ALSO on rbdmk_far_sincos16_reg          1.317
//     tiled, boundary on the tile only -- WHAT SHIPS                      1.127
//     the four-kernel pre-restructure far field (section 12.2)            2.312
//
// ***SO THE BOUNDARY COSTS ~1 %, NOT 1.18x.*** 1.132 with it against 1.119 without
// it, same kernel, same run. An earlier version of this note read 1.18x by comparing
// the tiled+boundary row against the UNTILED no-boundary row (0.956) -- two changes
// at once, which is the same cross-configuration mistake as the 60x one below. The
// tiling recovered the boundary's cost; what is left of the gap to rbe.cpp is NOT the
// boundary. Note also that the untiled no-boundary shape (0.956) is FASTER than the
// tiled no-boundary shape (1.119), i.e. the tiling costs ~17 % when nothing has to be
// spilled and saves ~35 % when something does -- which is why it pays here and only
// here. The two-commit history is kept in this table because the middle row is a trap:
// putting the `noinline` on BOTH the tile and the per-16-lane helper looks more
// careful and costs 1.17x, since it puts a call back per 16 lanes and amortizes
// nothing.
//
// An earlier sweep with that redundant inner boundary read 2.287 at tile 1, WORSE
// than the un-tiled 1.735, because at tile 1 the stack round-trip is paid per
// sincos with nothing amortized over it. The tiling only pays from 4 upward.
//
// Override with -DRBDMK_FAR_TILE=n to re-run the sweep on another machine; a
// different L1 or a different SVML latency could move the plateau.
#ifndef RBDMK_FAR_TILE
#define RBDMK_FAR_TILE 16
#endif
static_assert(RBDMK_FAR_TILE >= 1, "RBDMK_FAR_TILE must be at least 1");

RBDMK_FAR_TGT RBDMK_FAR_SINCOS_BOUNDARY inline void rbdmk_far_sincos_tile(
    const float* __restrict ph, float* __restrict cs, float* __restrict sn, int m) {
  for (int k = 0; k < m; k += RBDMK_FAR_LANES) {
    __m512 c;
    const __m512 sv = rbdmk_far_sincos16_reg(_mm512_loadu_ps(ph + k), &c);
    _mm512_storeu_ps(cs + k, c);
    _mm512_storeu_ps(sn + k, sv);
  }
}

// ---- PASS 1, AVX-512. Lanes are MODES; the atom is broadcast. ---------------
// Line-for-line rbe.cpp's structure-factor loop, with RBDMK's Sf sign.
RBDMK_FAR_TGT inline void rbdmk_far_sfpass_avx512(const float* X0, const float* X1,
                                                  const float* X2, const float* qf, int n,
                                                  const float* kxm, const float* kym,
                                                  const float* kzm, int pFpad, float* sfr,
                                                  float* sfi) {
  for (int s0 = 0; s0 < pFpad; s0 += RBDMK_FAR_LANES) {
    const __m512 kx = _mm512_loadu_ps(kxm + s0);
    const __m512 ky = _mm512_loadu_ps(kym + s0);
    const __m512 kz = _mm512_loadu_ps(kzm + s0);
    __m512 re = _mm512_setzero_ps(), im = _mm512_setzero_ps();
    // TILED over atoms: RBDMK_FAR_TILE phases are formed, then ONE crossing of the
    // opaque sincos boundary serves all of them. kx/ky/kz/re/im are the five live
    // zmm that crossing has to spill, so tiling divides that cost by the tile.
    alignas(64) float phb[RBDMK_FAR_TILE * RBDMK_FAR_LANES];
    alignas(64) float csb[RBDMK_FAR_TILE * RBDMK_FAR_LANES];
    alignas(64) float snb[RBDMK_FAR_TILE * RBDMK_FAR_LANES];
    for (int j0 = 0; j0 < n; j0 += RBDMK_FAR_TILE) {
      const int nt = (n - j0 < RBDMK_FAR_TILE) ? (n - j0) : RBDMK_FAR_TILE;
      for (int u = 0; u < nt; ++u) {
        const int j = j0 + u;
        const __m512 ph = _mm512_fmadd_ps(
            kz, _mm512_set1_ps(X2[j]),
            _mm512_fmadd_ps(ky, _mm512_set1_ps(X1[j]),
                            _mm512_mul_ps(kx, _mm512_set1_ps(X0[j]))));
        _mm512_store_ps(phb + u * RBDMK_FAR_LANES, ph);
      }
      rbdmk_far_sincos_tile(phb, csb, snb, nt * RBDMK_FAR_LANES);
      for (int u = 0; u < nt; ++u) {
        const __m512 qj = _mm512_set1_ps(qf[j0 + u]);
        re = _mm512_fmadd_ps(qj, _mm512_load_ps(csb + u * RBDMK_FAR_LANES), re);
        im = _mm512_fnmadd_ps(qj, _mm512_load_ps(snb + u * RBDMK_FAR_LANES), im);
      }
    }
    _mm512_storeu_ps(sfr + s0, re);
    _mm512_storeu_ps(sfi + s0, im);
  }
}

// ---- PASS 2, AVX-512. Lanes are ATOMS; the mode is broadcast. ---------------
// Line-for-line rbe.cpp's force loop, plus RBDMK's per-atom potential (one extra
// FMA and one extra register accumulator; rbe.cpp gets its energy from Rho_All
// and has no per-atom potential to build).
RBDMK_FAR_TGT inline void rbdmk_far_applypass_avx512(const float* X0, const float* X1,
                                                     const float* X2, const float* qf, int n,
                                                     const float* kxm, const float* kym,
                                                     const float* kzm, const float* Ar,
                                                     const float* Ai, int pF, double* pot,
                                                     double* force) {
  for (int j0 = 0; j0 < n; j0 += RBDMK_FAR_LANES) {
    const int nl = (n - j0 < RBDMK_FAR_LANES) ? (n - j0) : RBDMK_FAR_LANES;
    const __mmask16 m =
        (__mmask16) ((nl >= RBDMK_FAR_LANES) ? 0xFFFFu : ((1u << (unsigned) nl) - 1u));
    const __m512 x0 = _mm512_maskz_loadu_ps(m, X0 + j0);
    const __m512 x1 = _mm512_maskz_loadu_ps(m, X1 + j0);
    const __m512 x2 = _mm512_maskz_loadu_ps(m, X2 + j0);
    const __m512 qq = _mm512_maskz_loadu_ps(m, qf + j0);
    __m512 pa = _mm512_setzero_ps(), fx = _mm512_setzero_ps(), fy = _mm512_setzero_ps(),
           fz = _mm512_setzero_ps();
    // TILED over modes, for the same reason and with the same safety argument as pass
    // 1 -- and it matters more here: this loop holds EIGHT live zmm across the
    // boundary (x0,x1,x2,qq and the four accumulators), the largest live set in the
    // channel.
    alignas(64) float phb[RBDMK_FAR_TILE * RBDMK_FAR_LANES];
    alignas(64) float csb[RBDMK_FAR_TILE * RBDMK_FAR_LANES];
    alignas(64) float snb[RBDMK_FAR_TILE * RBDMK_FAR_LANES];
    for (int s0 = 0; s0 < pF; s0 += RBDMK_FAR_TILE) {
      const int nt = (pF - s0 < RBDMK_FAR_TILE) ? (pF - s0) : RBDMK_FAR_TILE;
      for (int u = 0; u < nt; ++u) {
        const int s = s0 + u;
        const __m512 ph = _mm512_fmadd_ps(
            _mm512_set1_ps(kzm[s]), x2,
            _mm512_fmadd_ps(_mm512_set1_ps(kym[s]), x1,
                            _mm512_mul_ps(_mm512_set1_ps(kxm[s]), x0)));
        _mm512_store_ps(phb + u * RBDMK_FAR_LANES, ph);
      }
      rbdmk_far_sincos_tile(phb, csb, snb, nt * RBDMK_FAR_LANES);
      for (int u = 0; u < nt; ++u) {
        const int s = s0 + u;
        const __m512 c = _mm512_load_ps(csb + u * RBDMK_FAR_LANES);
        const __m512 sv = _mm512_load_ps(snb + u * RBDMK_FAR_LANES);
        const __m512 ar = _mm512_set1_ps(Ar[s]), ai = _mm512_set1_ps(Ai[s]);
        pa = _mm512_add_ps(pa, _mm512_fnmadd_ps(sv, ai, _mm512_mul_ps(c, ar)));
        const __m512 ci = _mm512_mul_ps(qq, _mm512_fmadd_ps(sv, ar, _mm512_mul_ps(c, ai)));
        fx = _mm512_fmadd_ps(ci, _mm512_set1_ps(kxm[s]), fx);
        fy = _mm512_fmadd_ps(ci, _mm512_set1_ps(kym[s]), fy);
        fz = _mm512_fmadd_ps(ci, _mm512_set1_ps(kzm[s]), fz);
      }
    }
    float pb[RBDMK_FAR_LANES], fxb[RBDMK_FAR_LANES], fyb[RBDMK_FAR_LANES], fzb[RBDMK_FAR_LANES];
    _mm512_storeu_ps(pb, pa);
    _mm512_storeu_ps(fxb, fx);
    _mm512_storeu_ps(fyb, fy);
    _mm512_storeu_ps(fzb, fz);
    for (int l = 0; l < nl; ++l) {
      pot[j0 + l] += (double) pb[l];
      force[3 * (j0 + l) + 0] += (double) fxb[l];
      force[3 * (j0 + l) + 1] += (double) fyb[l];
      force[3 * (j0 + l) + 2] += (double) fzb[l];
    }
  }
}

#endif    // RBDMK_HAVE_AVX512_TARGET

}    // namespace LAMMPS_NS

#endif    // LMP_RBDMK_SIMD_H
