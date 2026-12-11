// GATE for the far-field two-pass split (S1 of the MPI design).
//
// Under MPI the far field becomes: each rank sums PARTIAL structure factors over its owned
// atoms, one MPI_Allreduce of 2*pF doubles gives the global Sf, then each rank applies it to
// its own targets. This test proves the arithmetic of that split WITHOUT MPI, by splitting
// the atom set by hand:
//
//   reference   accumulate(..., sf_in = nullptr)          -- one pass, all atoms
//   split       structure_factors(part A) + structure_factors(part B), summed,
//               then accumulate(..., sf_in = summed)      -- two passes
//
// The hand partition stands in for the rank decomposition. If summing partial structure
// factors and feeding them back is not equivalent to the single-pass form, the distributed
// far field is wrong, and this catches it with no communicator involved.
//
// It also guards the failure mode that matters most: passing a RANK-LOCAL sf where a reduced
// one is required. Asserting that partial-only sf gives a DIFFERENT answer proves the test
// would notice.
//
//   ./run_tests.sh test_far_split.cpp
#include "check.h"
#include "rbdmk_far.h"
#include "rbdmk_kernels.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace LAMMPS_NS;

static uint64_t rs = 0x9E3779B97F4A7C15ULL;
static double urand() {
  rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27;
  return (double) ((rs * 0x2545F4914F6CDD1DULL) >> 11) / 9007199254740992.0;
}

int main() {
  const double eps = 1e-4, rc = 4.0;
  const double box[3] = {16.0, 16.0, 16.0};
  const double V = box[0] * box[1] * box[2];

  RbdmkKernels K;
  K.init(eps, rc, 5);
  RbdmkFar F;
  F.init(box, K);

  const int n = 2000;
  std::vector<double> x(3 * n), q(n);
  double qs = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int d = 0; d < 3; ++d) x[3 * i + d] = urand() * box[d];
    q[i] = (i % 2 ? 1.0 : -1.0) * (0.5 + urand());
    qs += q[i];
  }
  q[n - 1] -= qs;

  std::vector<FarMode> batch;
  F.sample(12, 0xBEEF01ULL, batch);
  const int pF = (int) batch.size();
  CHECK_TRUE(pF == 12);

  // ---- reference: single pass over all atoms ------------------------------
  std::vector<double> pot_r(n, 0.0), f_r(3 * n, 0.0);
  F.accumulate(x.data(), q.data(), n, batch, V, pot_r.data(), f_r.data());

  // ---- split: partial structure factors from two disjoint atom sets -------
  const int nA = n / 3;                        // deliberately UNEQUAL, like real subdomains
  std::vector<double> sfA(2 * pF), sfB(2 * pF), sfSum(2 * pF);
  F.structure_factors(x.data(), q.data(), nA, batch, sfA.data());
  F.structure_factors(x.data() + 3 * nA, q.data() + nA, n - nA, batch, sfB.data());
  for (int s = 0; s < 2 * pF; ++s) sfSum[s] = sfA[s] + sfB[s];

  std::vector<double> pot_s(n, 0.0), f_s(3 * n, 0.0);
  F.accumulate(x.data(), q.data(), n, batch, V, pot_s.data(), f_s.data(), sfSum.data());

  double pn = 0, pd = 0, fn = 0, fd = 0;
  for (int i = 0; i < n; ++i) { double d = pot_r[i] - pot_s[i]; pn += d * d; pd += pot_r[i] * pot_r[i]; }
  for (int k = 0; k < 3 * n; ++k) { double d = f_r[k] - f_s[k]; fn += d * d; fd += f_r[k] * f_r[k]; }
  const double prel = std::sqrt(pn / (pd > 0 ? pd : 1.0));
  const double frel = std::sqrt(fn / (fd > 0 ? fd : 1.0));
  std::printf("  reduced sf:  pot rel=%.3e  force rel=%.3e\n", prel, frel);
  CHECK_TRUE(pd > 0.0);
  CHECK_TRUE(fd > 0.0);
  // Same additions in a different order: double precision, so this is ~1e-15, not 1e-7.
  CHECK_TRUE(prel < 1e-12);
  CHECK_TRUE(frel < 1e-12);

  // ---- the failure mode: a PARTIAL sf must NOT pass -----------------------
  // If someone wires the distributed path up with a rank-local sf instead of the reduced one,
  // the answer is wrong. Confirm the comparison above is sharp enough to see that.
  std::vector<double> pot_p(n, 0.0), f_p(3 * n, 0.0);
  F.accumulate(x.data(), q.data(), n, batch, V, pot_p.data(), f_p.data(), sfA.data());
  double dn = 0.0;
  for (int i = 0; i < n; ++i) { double d = pot_r[i] - pot_p[i]; dn += d * d; }
  const double pwrong = std::sqrt(dn / pd);
  std::printf("  partial sf (must be WRONG): pot rel=%.3e\n", pwrong);
  CHECK_TRUE(pwrong > 1e-3);

  // =========================================================================
  // THE SAME SPLIT, ON THE PAIR THIS BUILD SHIPS, WITH ITS OWN WIRE DTYPE
  // =========================================================================
  // Everything above is the FP64 ORACLE pair. Production is FP32
  // (rbdmk_far.h's RbdmkFarScalar block), which changes TWO things about this
  // gate and not one:
  //
  //   (a) the two passes are the FP32 kernels, so the split's equivalence is a
  //       floor rather than the 1e-15 the FP64 rows get;
  //   (b) THE WIRE IS FP32. `sfSum` below is std::vector<RbdmkFarScalar>, i.e.
  //       the exact buffer rbdmk.cpp hands MPI_Allreduce, and summing the
  //       partials happens IN THAT DTYPE. That is the thing the brief asked to be
  //       verified rather than assumed: an FP32 MPI_SUM of per-rank partials.
  //
  // The partition is by hand and stands in for the rank decomposition, exactly as
  // the FP64 block above; test_farvec.cpp row E takes the same comparison out to
  // 12 blocks and against the FP64 oracle, which is where the np-trend would show.
  {
    std::vector<double> pot_pr(n, 0.0), f_pr(3 * n, 0.0);
    rbdmk_far_apply(F, x.data(), q.data(), n, batch, V, pot_pr.data(), f_pr.data(),
                    (const RbdmkFarScalar *) nullptr);

    std::vector<RbdmkFarScalar> psfA(2 * pF), psfB(2 * pF), psfSum(2 * pF);
    rbdmk_far_sf(F, x.data(), q.data(), nA, batch, psfA.data());
    rbdmk_far_sf(F, x.data() + 3 * nA, q.data() + nA, n - nA, batch, psfB.data());
    for (int s = 0; s < 2 * pF; ++s) psfSum[s] = psfA[s] + psfB[s];    // in the WIRE dtype

    std::vector<double> pot_ps(n, 0.0), f_ps(3 * n, 0.0);
    rbdmk_far_apply(F, x.data(), q.data(), n, batch, V, pot_ps.data(), f_ps.data(),
                    psfSum.data());

    double pn2 = 0, pd2 = 0, fn2 = 0, fd2 = 0;
    for (int i = 0; i < n; ++i) {
      double d = pot_pr[i] - pot_ps[i];
      pn2 += d * d;
      pd2 += pot_pr[i] * pot_pr[i];
    }
    for (int k = 0; k < 3 * n; ++k) {
      double d = f_pr[k] - f_ps[k];
      fn2 += d * d;
      fd2 += f_pr[k] * f_pr[k];
    }
    CHECK_TRUE(pd2 > 0.0);
    CHECK_TRUE(fd2 > 0.0);
    const double prel2 = std::sqrt(pn2 / pd2), frel2 = std::sqrt(fn2 / fd2);
    std::printf("  production pair (%s wire): split vs single-pass  pot rel=%.3e  force rel=%.3e\n",
                RBDMK_FAR_IS_FP32 ? "FP32" : "FP64", prel2, frel2);
    // DERIVATION, RE-DERIVED AFTER [OWNER OVERRIDE 2026-08-12]. In an ORACLE build
    // this is the same reordering the FP64 rows above measure at <1e-12. In a
    // production build the split re-sums the structure factor from two blocks
    // instead of one, so the difference is FP32 rounding on a quantity that
    // cancels -- and the override made that accumulator FP32 IN REGISTERS instead
    // of FP64, which is precisely the arithmetic this row splits. So the number
    // moved and the constant is re-derived rather than kept:
    //
    //     measured, FP64-accumulate era : pot 8.5e-08  force 7.9e-08   (~0.7 eps32)
    //     measured, all-FP32 era        : pot 5.1e-07  force 8.0e-07   (~6.7 eps32)
    //
    // 6x worse, in the direction and roughly the size the mechanism predicts: an
    // FP32 accumulator's error is relative to its RUNNING sum, so splitting the
    // atom range changes which partial sums get rounded, and the two block sums
    // no longer round the way the single sum did. test_farvec.cpp row E takes the
    // same comparison to 12 blocks and shows it FLAT (4.1-4.4e-06 with no trend),
    // which is what says this is rounding and not an error that grows with the
    // number of ranks.
    //
    // 5e-6 is the ceiling: ~6x the measurement, chosen so a different compiler's
    // contraction choices or a different block split cannot flip the suite, and
    // still 5 orders below the 0.84 the RED below produces. It is NOT tightened
    // toward the measurement, and it is NOT the channel's floor -- that is
    // test_farvec row B (1.24e-05 on the largest deck).
    const double tol2 = RBDMK_FAR_IS_FP32 ? 5e-6 : 1e-12;
    CHECK_TRUE(prel2 < tol2);
    CHECK_TRUE(frel2 < tol2);

    // The failure mode, again, on the production pair: a RANK-LOCAL sf must NOT
    // pass. Without this the loosened FP32 tolerance above could be hiding a real
    // wiring bug rather than rounding.
    std::vector<double> pot_pp(n, 0.0), f_pp(3 * n, 0.0);
    rbdmk_far_apply(F, x.data(), q.data(), n, batch, V, pot_pp.data(), f_pp.data(), psfA.data());
    double dn2 = 0.0;
    for (int i = 0; i < n; ++i) {
      double d = pot_pr[i] - pot_pp[i];
      dn2 += d * d;
    }
    const double pwrong2 = std::sqrt(dn2 / pd2);
    std::printf("  production pair, partial sf (must be WRONG): pot rel=%.3e\n", pwrong2);
    CHECK_TRUE(pwrong2 > 1e-3);
  }

  std::printf("test_far_split: OK\n");
  return 0;
}
