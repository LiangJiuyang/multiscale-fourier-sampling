#include "check.h"
#include "rbdmk_far.h"
#include "rbdmk_kernels.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <vector>
using namespace LAMMPS_NS;

static bool same_m(const FarMode& a, const FarMode& b) {
  return a.m[0] == b.m[0] && a.m[1] == b.m[1] && a.m[2] == b.m[2];
}

int main() {
  RbdmkKernels K;
  K.init(1e-8, 4.0, 5);    // eps, rc(=h0), L
  double box[3] = {12.0, 12.0, 12.0};
  RbdmkFar F;
  F.init(box, K);
  const auto& active = F.active();
  CHECK_TRUE(active.size() > 0);

  double KF = K.c / K.h0;
  double pisum = 0.0;
  for (const auto& fm : active) {
    // m != 0
    CHECK_TRUE(fm.m[0] != 0 || fm.m[1] != 0 || fm.m[2] != 0);
    // half-space: first nonzero component of m is > 0
    bool half = (fm.m[0] > 0) || (fm.m[0] == 0 && fm.m[1] > 0) ||
                (fm.m[0] == 0 && fm.m[1] == 0 && fm.m[2] > 0);
    CHECK_TRUE(half);
    // |k| <= K_F
    CHECK_TRUE(fm.kmag <= KF + 1e-12);
    pisum += fm.pi_pair;
  }
  CHECK_CLOSE(pisum, 1.0, 1e-12);

  // w decreases (non-strictly for equal |k|, strictly for distinct |k|) with |k|
  {
    std::vector<FarMode> sorted = active;
    std::sort(sorted.begin(), sorted.end(),
              [](const FarMode& a, const FarMode& b) { return a.kmag < b.kmag; });
    for (size_t i = 1; i < sorted.size(); ++i) {
      if (sorted[i].kmag > sorted[i - 1].kmag + 1e-9) CHECK_TRUE(sorted[i].w < sorted[i - 1].w);
    }
  }

  // sample(pF) returns pF modes, each drawn from the active set
  std::vector<FarMode> batch;
  F.sample(50, 12345ULL, batch);
  CHECK_TRUE((int) batch.size() == 50);
  for (const auto& fm : batch) {
    bool found = false;
    for (const auto& a : active) if (same_m(a, fm)) { found = true; break; }
    CHECK_TRUE(found);
  }

  // fixed seed -> identical batch
  std::vector<FarMode> batch2;
  F.sample(50, 12345ULL, batch2);
  CHECK_TRUE(batch.size() == batch2.size());
  for (size_t i = 0; i < batch.size(); ++i) CHECK_TRUE(same_m(batch[i], batch2[i]));

  // different seed -> (with overwhelming probability) a different batch
  std::vector<FarMode> batch3;
  F.sample(50, 999ULL, batch3);
  bool anydiff = false;
  for (size_t i = 0; i < batch.size(); ++i) if (!same_m(batch[i], batch3[i])) anydiff = true;
  CHECK_TRUE(anydiff);

  // loose statistical check: empirical draw frequency of the highest-pi_pair
  // modes should track pi_pair within a few percent over many draws
  {
    const int bigN = 200000;
    std::vector<FarMode> big;
    F.sample(bigN, 42ULL, big);
    auto key = [](const FarMode& fm) {
      return ((int64_t) fm.m[0] + 100000) * 40000000000LL +
             ((int64_t) fm.m[1] + 100000) * 200000LL + ((int64_t) fm.m[2] + 100000);
    };
    std::map<int64_t, int64_t> counts;
    for (const auto& fm : big) counts[key(fm)]++;

    std::vector<FarMode> byw = active;
    std::sort(byw.begin(), byw.end(),
              [](const FarMode& a, const FarMode& b) { return a.pi_pair > b.pi_pair; });
    int checked = 0;
    for (const auto& fm : byw) {
      if (checked >= 5) break;
      double freq = (double) counts[key(fm)] / (double) bigN;
      double tol = std::max(0.05 * fm.pi_pair, 5.0 / (double) bigN);
      CHECK_CLOSE(freq, fm.pi_pair, tol);
      ++checked;
    }
  }

  // --- accumulate(): deterministic exact-sum limit -------------------------
  // Tiny neutral n=4 system in a cube. Reference is a hand-written,
  // independent double sum over the FULL active (half-space) set with the
  // explicit 2*Re pair-doubling -- i.e. the deterministic far reciprocal
  // sum. accumulate() is then called with batch=active() but with each
  // mode's pi_pair temporarily overridden to 1/|active| and pF=|active|, so
  // (1/pF)/pi_pair == 1 and accumulate's importance-sampling reweighting
  // collapses to a plain sum over the full half-set -- exactly the
  // reference sum. This checks the paired 2*Re algebra, the 1/V, and the
  // force = -q*i*k structure deterministically (no statistics).
  {
    const int n = 4;
    double x[3 * n] = {
        1.0, 2.0, 3.0,
        7.5, 1.0, 8.0,
        4.0, 9.0, 2.0,
        6.0, 5.0, 5.5,
    };
    double q[n] = {1.0, -1.0, 0.5, -0.5};    // neutral

    const auto& active = F.active();
    CHECK_TRUE(active.size() > 0);
    double Vcell = box[0] * box[1] * box[2];

    // Independent hand-written reference: full reciprocal sum, doubled.
    double ref_pot[n] = {0.0, 0.0, 0.0, 0.0};
    double ref_force[3 * n] = {0.0};
    for (const auto& fm : active) {
      std::complex<double> Sf(0.0, 0.0);
      for (int j = 0; j < n; ++j) {
        double ph = fm.k[0] * x[3 * j] + fm.k[1] * x[3 * j + 1] + fm.k[2] * x[3 * j + 2];
        Sf += q[j] * std::complex<double>(std::cos(ph), -std::sin(ph));
      }
      for (int i = 0; i < n; ++i) {
        double ph = fm.k[0] * x[3 * i] + fm.k[1] * x[3 * i + 1] + fm.k[2] * x[3 * i + 2];
        std::complex<double> eik(std::cos(ph), std::sin(ph));
        std::complex<double> Z = fm.w * eik * Sf;
        ref_pot[i] += (2.0 / Vcell) * Z.real();
        double coeff = q[i] * (2.0 / Vcell);
        ref_force[3 * i + 0] += coeff * fm.k[0] * Z.imag();
        ref_force[3 * i + 1] += coeff * fm.k[1] * Z.imag();
        ref_force[3 * i + 2] += coeff * fm.k[2] * Z.imag();
      }
    }

    // batch = active(), with pi_pair overridden to a uniform 1/|active| so
    // that accumulate's (1/pF)/pi_pair reweighting is exactly 1.
    std::vector<FarMode> batch = active;
    double uniform_pi = 1.0 / (double) batch.size();
    for (auto& fm : batch) fm.pi_pair = uniform_pi;

    double got_pot[n] = {0.0, 0.0, 0.0, 0.0};
    double got_force[3 * n] = {0.0};
    F.accumulate(x, q, n, batch, Vcell, got_pot, got_force);

    for (int i = 0; i < n; ++i) CHECK_CLOSE(got_pot[i], ref_pot[i], 1e-10);
    for (int i = 0; i < 3 * n; ++i) CHECK_CLOSE(got_force[i], ref_force[i], 1e-10);

    // accumulate() must accumulate (+=), not overwrite: calling again on top
    // of existing content should exactly double it.
    F.accumulate(x, q, n, batch, Vcell, got_pot, got_force);
    for (int i = 0; i < n; ++i) CHECK_CLOSE(got_pot[i], 2.0 * ref_pot[i], 1e-10);
    for (int i = 0; i < 3 * n; ++i) CHECK_CLOSE(got_force[i], 2.0 * ref_force[i], 1e-10);

    // ---- THE SAME CHECK AGAINST THE PAIR THIS BUILD SHIPS ------------------
    // Everything above is the FP64 ORACLE pair. Production is FP32
    // (rbdmk_far.h's RbdmkFarScalar block; owner directive 2026-08-11), so the
    // deterministic exact-sum limit, the 2*Re pair algebra, the 1/V and the
    // force = -q*i*k structure all have to be gated on the pair that actually
    // runs -- otherwise this file's entire deterministic core is testing a
    // non-default backend. rbdmk_far_apply is the same overload dispatcher
    // rbdmk.cpp uses, so ORACLE=1 makes this block re-run the FP64 arm and a
    // default build runs the FP32 one, from one source text.
    //
    // TOLERANCE, DERIVED FROM THE ACCUMULATION DEPTH OF *THIS* BLOCK -- which is
    // NOT production's, and getting that wrong is how a floor gets quoted 100x
    // too tight or too loose.
    //
    // The batch here is `active()` in full: at box 12 / eps 1e-8 that is 2348
    // modes, and the FP32 apply pass accumulates all of them into one per-atom
    // register before the result is added to the FP64 output. So the depth is
    // |active|, not the production pF = 100 -- 23x deeper. A random-walk
    // accumulation of m FP32 roundings on a quantity with cancellation gives
    // ~sqrt(m)*eps32 relative:
    //
    //     sqrt(2348) * 1.1921e-07 = 5.8e-06
    //
    // and the block MEASURES pot 2.88e-06 / force 1.24e-06, i.e. inside that
    // prediction. The bound is 1.2e-05 = ~2x the prediction, which leaves room for
    // a different compiler's contraction choices and for the |active| that a
    // different (box, eps) would produce, and is still four orders below the O(1)
    // a wrong sign, a dropped 2*Re or a missing 1/V gives.
    //
    // RE-CHECKED AFTER [OWNER OVERRIDE 2026-08-12], WHICH MADE THE PHASE RAW FP32
    // AND THE STRUCTURE-FACTOR ACCUMULATOR FP32. Neither mechanism moves THIS
    // block, and the reason is the BOX, not luck: box 12 with |k| <= K_F keeps
    // |k.x| small, so the raw phase costs ~|k.x|*eps32 = almost nothing here,
    // and n = 4 atoms gives the FP32 structure-factor accumulator no depth to
    // degrade over. Measured before the override: 2.97e-06 / 1.14e-06. After:
    // 2.88e-06 / 1.24e-06 -- inside the same prediction, so the derivation above
    // stands unchanged and the sqrt(depth) mechanism is still the dominant one
    // IN THIS BLOCK. That is exactly why it is NOT the place to read the
    // channel's floor from.
    //
    // WHERE THE FLOOR LIVES, and it MOVED: test_farvec.cpp row B, which derives it
    // on the LARGEST SUPPORTED DECK (L=160, n=160 000, pF=100) and measures
    // 1.24e-05 on force -- up from 1.27e-07, and now BOX-SIZE DEPENDENT. Do not
    // read this row's 1.2e-05 as "the FP32 far floor" (it is the floor of a
    // deliberately 2348-mode-deep deterministic limit on a 12-Angstrom box) and do
    // not read the old 1.27e-07 as it either.
    {
      const double relTol = 1.2e-5;
      double prod_pot[n] = {0.0, 0.0, 0.0, 0.0};
      double prod_force[3 * n] = {0.0};
      rbdmk_far_apply(F, x, q, n, batch, Vcell, prod_pot, prod_force,
                      (const RbdmkFarScalar*) nullptr);
      double pn = 0, pd = 0, fn = 0, fd = 0;
      for (int i = 0; i < n; ++i) {
        const double d = prod_pot[i] - ref_pot[i];
        pn += d * d;
        pd += ref_pot[i] * ref_pot[i];
      }
      for (int i = 0; i < 3 * n; ++i) {
        const double d = prod_force[i] - ref_force[i];
        fn += d * d;
        fd += ref_force[i] * ref_force[i];
      }
      CHECK_TRUE(pd > 0.0);
      CHECK_TRUE(fd > 0.0);
      const double prel = std::sqrt(pn / pd), frel = std::sqrt(fn / fd);
      printf("[far32] production pair vs hand-written FP64 exact sum: pot rel=%.3e force rel=%.3e"
             "  (%s, depth=%zu modes, sqrt(depth)*eps32=%.2e, tol %.1e)\n",
             prel, frel, RBDMK_FAR_IS_FP32 ? "FP32" : "FP64 oracle", batch.size(),
             std::sqrt((double) batch.size()) * 1.1920929e-07, relTol);
      CHECK_TRUE(prel < relTol);
      CHECK_TRUE(frel < relTol);

      // += , not overwrite -- the production pair shares pot/force with the near
      // channel, so an accidental overwrite would silently delete the near field.
      rbdmk_far_apply(F, x, q, n, batch, Vcell, prod_pot, prod_force,
                      (const RbdmkFarScalar*) nullptr);
      double dn = 0.0, dd = 0.0;
      for (int i = 0; i < 3 * n; ++i) {
        const double d = prod_force[i] - 2.0 * ref_force[i];
        dn += d * d;
        dd += 4.0 * ref_force[i] * ref_force[i];
      }
      CHECK_TRUE(std::sqrt(dn / dd) < relTol);
    }
  }

  // --- Task 10 Step 1: fixed-batch finite-difference force sign check ------
  // For a SINGLE fixed batch (identical seed/modes across all three
  // evaluations below), the paired far estimator is an exact analytic
  // function of the config: U(config) = 1/2 * sum_i q_i * Phihat^far_i
  // (potential only, same batch). A central finite difference of U at fixed
  // batch must reproduce accumulate()'s force to O(delta^2), because
  // perturbing atom i's position moves BOTH its own target phase and the
  // structure factor Sf that every other atom's target phase reads from --
  // recomputing U on the full perturbed config (i.e. calling accumulate over
  // all n atoms, not just atom i) captures both.
  {
    const int n = 6;
    double x0[3 * n] = {
        1.0, 2.0, 3.0,
        7.5, 1.0, 8.0,
        4.0, 9.0, 2.0,
        6.0, 5.0, 5.5,
        2.5, 7.0, 9.5,
        10.0, 3.0, 1.5,
    };
    double q[n] = {1.0, -1.0, 0.5, -0.5, 0.25, -0.25};    // neutral
    double Vcell = box[0] * box[1] * box[2];

    // One fixed batch, used for every U() evaluation and for the analytic
    // force -- this identity holds only when the batch is identical across
    // all evaluations (it is a property of THIS batch's estimator, not of
    // the underlying physical force, which only emerges after averaging over
    // batches -- see Step 2 below).
    std::vector<FarMode> fixed_batch;
    F.sample(64, 777ULL, fixed_batch);
    CHECK_TRUE(!fixed_batch.empty());

    auto U_of = [&](const double* xx) -> double {
      double pot[n] = {0.0};
      double force_unused[3 * n] = {0.0};
      F.accumulate(xx, q, n, fixed_batch, Vcell, pot, force_unused);
      double u = 0.0;
      for (int i = 0; i < n; ++i) u += q[i] * pot[i];
      return 0.5 * u;
    };

    double pot0[n] = {0.0};
    double force0[3 * n] = {0.0};
    F.accumulate(x0, q, n, fixed_batch, Vcell, pot0, force0);

    const double delta = 1e-5;
    double fd_max_abs_err = 0.0, fd_max_rel_denom = 0.0;
    for (int i = 0; i < n; ++i) {
      for (int a = 0; a < 3; ++a) {
        double xp[3 * n], xm[3 * n];
        std::copy(x0, x0 + 3 * n, xp);
        std::copy(x0, x0 + 3 * n, xm);
        xp[3 * i + a] += delta;
        xm[3 * i + a] -= delta;
        double Up = U_of(xp);
        double Um = U_of(xm);
        double Ffd = -(Up - Um) / (2.0 * delta);
        double Fana = force0[3 * i + a];
        double tol = 1e-4 * (1.0 + std::fabs(Fana));
        CHECK_CLOSE(Fana, Ffd, tol);
        fd_max_abs_err = std::max(fd_max_abs_err, std::fabs(Fana - Ffd));
        fd_max_rel_denom = std::max(fd_max_rel_denom, 1.0 + std::fabs(Fana));
      }
    }
    printf("[Task10] FD force check: max|Fana-Ffd|=%.3g over %d (atom,axis) pairs\n",
           fd_max_abs_err, 3 * n);
  }

  // --- Task 10 Step 2: statistical mean / unbiasedness of accumulate() -----
  // Fix a config. Draw many INDEPENDENT batches (pF=8) with the REAL
  // (unmodified) active()/pi_pair importance sampler and average the
  // resulting Phihat^far_i over batches. The batch-mean must converge to the
  // deterministic far-field potential (same exact-sum reference trick used
  // above: batch=active() with pi_pair overridden to uniform so accumulate's
  // (1/pF)/pi_pair reweight collapses to 1, i.e. a plain doubled sum over the
  // full half-set) to within ~4*sample-std/sqrt(nb), and the RMS error across
  // particles must shrink as nb grows 1e3 -> 1e4 -> 1e5 (rules out a biased
  // estimator, which would plateau at a fixed offset instead of shrinking).
  {
    const int n = 6;
    double x[3 * n] = {
        1.3, 2.7, 3.1,
        7.9, 1.4, 8.6,
        4.4, 9.2, 2.8,
        6.6, 5.1, 5.9,
        2.1, 7.6, 9.1,
        10.4, 3.3, 1.2,
    };
    double q[n] = {1.0, -1.0, 0.5, -0.5, 0.25, -0.25};    // neutral
    double Vcell = box[0] * box[1] * box[2];

    // Deterministic reference potential: exact far reciprocal sum (see the
    // exact-sum-limit block above for the derivation of this trick).
    std::vector<FarMode> exact_batch = active;
    double uniform_pi = 1.0 / (double) exact_batch.size();
    for (auto& fm : exact_batch) fm.pi_pair = uniform_pi;
    double ref_pot[n] = {0.0};
    double dummy_force[3 * n] = {0.0};
    F.accumulate(x, q, n, exact_batch, Vcell, ref_pot, dummy_force);

    const int pF = 8;
    const uint64_t base_seed = 0xA5F3C91E7ULL;
    const int checkpoints[3] = {1000, 10000, 100000};
    const int nb_max = checkpoints[2];

    // Online (Welford) running mean + M2 (sum of squared deviations) per
    // particle, snapshotted at each checkpoint's batch count.
    double mean[n] = {0.0};
    double M2[n] = {0.0};
    double snap_mean[3][n];
    double snap_std[3][n];
    int cp = 0;

    for (int b = 0; b < nb_max; ++b) {
      std::vector<FarMode> batch;
      F.sample(pF, base_seed + (uint64_t) b, batch);
      double pot[n] = {0.0};
      double force_unused[3 * n] = {0.0};
      F.accumulate(x, q, n, batch, Vcell, pot, force_unused);

      int cnt = b + 1;
      for (int i = 0; i < n; ++i) {
        double d1 = pot[i] - mean[i];
        mean[i] += d1 / (double) cnt;
        double d2 = pot[i] - mean[i];
        M2[i] += d1 * d2;
      }

      if (cp < 3 && cnt == checkpoints[cp]) {
        for (int i = 0; i < n; ++i) {
          snap_mean[cp][i] = mean[i];
          snap_std[cp][i] = std::sqrt(M2[i] / (double) (cnt - 1));
        }
        ++cp;
      }
    }
    CHECK_TRUE(cp == 3);

    // Unbiasedness: batch mean within ~4*sigma/sqrt(nb) of the deterministic
    // reference, at each checkpoint.
    for (int c = 0; c < 3; ++c) {
      double nb = (double) checkpoints[c];
      for (int i = 0; i < n; ++i) {
        double tol = 4.0 * snap_std[c][i] / std::sqrt(nb);
        CHECK_CLOSE(snap_mean[c][i], ref_pot[i], tol);
      }
    }

    // Convergence: RMS error over particles should shrink (roughly ~1/sqrt(nb),
    // i.e. ~3.16x per decade) as nb grows from 1e3 to 1e4 to 1e5. Loose slack
    // (require simply a net decrease well beyond noise, not the exact factor)
    // to avoid flakiness while still catching an estimator whose error does
    // not shrink at all (a hallmark of bias rather than sampling noise).
    double err[3];
    for (int c = 0; c < 3; ++c) {
      double ss = 0.0;
      for (int i = 0; i < n; ++i) {
        double d = snap_mean[c][i] - ref_pot[i];
        ss += d * d;
      }
      err[c] = std::sqrt(ss / (double) n);
    }
    printf("[Task10] statistical mean: RMS err(nb=1e3)=%.3g  err(nb=1e4)=%.3g  err(nb=1e5)=%.3g\n",
           err[0], err[1], err[2]);
    CHECK_TRUE(err[2] < err[0]);
    CHECK_TRUE(err[2] < 0.6 * err[0]);
  }

  REPORT();
}
