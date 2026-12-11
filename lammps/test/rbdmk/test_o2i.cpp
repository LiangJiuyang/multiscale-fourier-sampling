// Deliverable B of docs/superpowers/plans/msm.md: derive and VERIFY the RBDMK
// outgoing-to-incoming (O2I) operator, and measure the separable form of its stencil.
//
// THE CLAIM BEING TESTED. The plan asks whether the colleague aggregation can be written as a
// fixed uniform-grid operator
//
//     I_{l,m}(A) = sum_{delta in D} T_{l,m}(delta) Q_{l,m}(A+delta).
//
// Reading rbdmk_near.cpp says it can, with T IDENTICALLY ONE over the 3^3 offset stencil:
// RBDMK carries ABSOLUTE phases, exp(-i k.(x_j - x_i)) = exp(-i k.x_j) exp(+i k.x_i), so the
// box-to-box translation an FMM would apply is already absorbed into the source and target
// phases. The plan says not to assume that because it is plausible, so this test derives the
// operator independently and checks it against the production evaluator.
//
// PART A. Build Q from atoms, twist the periodic pad, form I by a UNIT-WEIGHT 27-box sum, and
// evaluate targets from I alone. Compare against RbdmkNear::eval_level, which is the FP64
// reference path and reaches its answer a different way (it bins periodic IMAGE particles and
// aggregates colleagues internally). Agreement validates the stencil, the unit weights, the
// twist-as-translation-phase, and that the three force components plus the energy all come
// from ONE incoming vector.
//
// PART B. A unit-weight 3x3x3 box sum is a tensor product of three 1D 3-point sums, so it is
// SEPARABLE: 3 passes x 2 adds = 6 adds per box instead of 26. Part B checks the two agree
// exactly and measures both at sizes the production runs actually use.

#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <vector>

using namespace LAMMPS_NS;

namespace {

int failures = 0;

inline double rnd(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return (double) (s >> 11) * (1.0 / 9007199254740992.0);
}

/* ---------------------------------------------------------------------------------------
   PART A -- the operator, against the reference evaluator.
--------------------------------------------------------------------------------------- */

void part_a() {
  std::printf("=== A. O2I operator vs RbdmkNear::eval_level (FP64 reference) ===\n");

  const double boxL = 24.0, rc = 4.0;
  double box[3] = {boxL, boxL, boxL};
  const int natoms = 3000;

  RbdmkTree T;
  // n_per_leaf = 1 so the depth formula gives L = 2 and BOTH levels are exercised. With 20 it
  // gave L = 0, and the per-level loop below then ran zero times while the summary still
  // printed -- the depth-0 false green this project has now hit twice.
  T.init_topology(box, rc, natoms, 1);
  RbdmkKernels K;
  K.init(1e-4, rc, T.L);
  RbdmkNear N;
  N.init(K);

  // A small batch straight out of the active half set, so a0/pi_pair are the production
  // values and the weights below are exercised, not bypassed.
  std::vector<NearMode> batch;
  for (size_t i = 0; i < N.half().size() && batch.size() < 12; i += 7) batch.push_back(N.half()[i]);
  const int p = (int) batch.size();

  uint64_t seed = 0xBEEF1234ULL;
  std::vector<double> x(3 * (size_t) natoms), q((size_t) natoms);
  for (int a = 0; a < natoms; ++a) {
    for (int d = 0; d < 3; ++d) x[3 * (size_t) a + d] = rnd(seed) * boxL;
    q[a] = (a % 2 ? 1.0 : -1.0) * (0.5 + rnd(seed));
  }

  std::vector<Image> I_E;
  T.build_images(x.data(), natoms, I_E);

  std::printf("  depth L=%d, %d atoms, %d modes, level_dims(0)=%d\n", T.L, natoms, p,
              T.level_dims(0, 0));
  if (T.L < 1) {
    std::printf("  FAIL: depth 0 exercises no levels\n");
    ++failures;
    return;
  }

  for (int l = 0; l < T.L; ++l) {
    // --- reference: the production FP64 evaluator, via periodic image particles ---
    std::vector<double> pot_ref((size_t) natoms, 0.0), f_ref(3 * (size_t) natoms, 0.0);
    N.eval_level(l, T, I_E, x.data(), q.data(), natoms, batch, pot_ref.data(), f_ref.data());

    // --- independent O2I formulation, FP64 throughout ---
    const int dim[3] = {T.level_dims(l, 0), T.level_dims(l, 1), T.level_dims(l, 2)};
    const long nbox = (long) dim[0] * dim[1] * dim[2];
    const double scale = std::ldexp(1.0, l);    // kappa_l = 2^l kappa_0
    const int npad = 1 << l;
    int ninner[3];
    for (int d = 0; d < 3; ++d) ninner[d] = T.nroot[d] * npad;

    // Q: outgoing coefficients on INTERIOR boxes, from owned atoms, absolute phase.
    std::vector<std::complex<double>> Q((size_t) nbox * p, {0.0, 0.0});
    for (int a = 0; a < natoms; ++a) {
      const long B = T.box_index(l, &x[3 * (size_t) a]);
      for (int s = 0; s < p; ++s) {
        const double ph = -scale * (batch[s].kappa0[0] * x[3 * (size_t) a] +
                                    batch[s].kappa0[1] * x[3 * (size_t) a + 1] +
                                    batch[s].kappa0[2] * x[3 * (size_t) a + 2]);
        Q[(size_t) B * p + s] += q[a] * std::complex<double>(std::cos(ph), std::sin(ph));
      }
    }

    // Periodic pad by phase twist: Q(B + Ln) = exp(-i kappa.Ln) Q(B). This is the plan's
    // preferred form T^per(delta,n) = T(delta) * exp(-i kappa.Ln), with T(delta) = 1.
    for (int i0 = 0; i0 < dim[0]; ++i0) {
      int j0 = i0, n0 = 0;
      if (i0 < npad) { j0 = i0 + ninner[0]; n0 = -1; }
      else if (i0 >= npad + ninner[0]) { j0 = i0 - ninner[0]; n0 = 1; }
      for (int i1 = 0; i1 < dim[1]; ++i1) {
        int j1 = i1, n1 = 0;
        if (i1 < npad) { j1 = i1 + ninner[1]; n1 = -1; }
        else if (i1 >= npad + ninner[1]) { j1 = i1 - ninner[1]; n1 = 1; }
        for (int i2 = 0; i2 < dim[2]; ++i2) {
          int j2 = i2, n2 = 0;
          if (i2 < npad) { j2 = i2 + ninner[2]; n2 = -1; }
          else if (i2 >= npad + ninner[2]) { j2 = i2 - ninner[2]; n2 = 1; }
          if (!n0 && !n1 && !n2) continue;
          const long src = ((long) j0 * dim[1] + j1) * dim[2] + j2;
          const long dst = ((long) i0 * dim[1] + i1) * dim[2] + i2;
          for (int s = 0; s < p; ++s) {
            const double ph = -scale * (batch[s].kappa0[0] * n0 * box[0] +
                                        batch[s].kappa0[1] * n1 * box[1] +
                                        batch[s].kappa0[2] * n2 * box[2]);
            Q[(size_t) dst * p + s] =
                std::complex<double>(std::cos(ph), std::sin(ph)) * Q[(size_t) src * p + s];
          }
        }
      }
    }

    // I(A) = sum over the 3^3 stencil, UNIT WEIGHTS. This is the whole O2I operator.
    std::vector<std::complex<double>> I((size_t) nbox * p, {0.0, 0.0});
    long coll[27];
    int cnt = 0;
    for (long A = 0; A < nbox; ++A) {
      T.colleagues(l, A, coll, cnt);
      for (int c = 0; c < cnt; ++c)
        for (int s = 0; s < p; ++s) I[(size_t) A * p + s] += Q[(size_t) coll[c] * p + s];
    }

    // Evaluate targets from I(A) alone -- no neighbouring outgoing boxes are read here.
    std::vector<double> pot((size_t) natoms, 0.0), f(3 * (size_t) natoms, 0.0);
    for (int i = 0; i < natoms; ++i) {
      const long A = T.box_index(l, &x[3 * (size_t) i]);
      for (int s = 0; s < p; ++s) {
        if (batch[s].pi_pair <= 0.0) continue;
        const double ph = scale * (batch[s].kappa0[0] * x[3 * (size_t) i] +
                                   batch[s].kappa0[1] * x[3 * (size_t) i + 1] +
                                   batch[s].kappa0[2] * x[3 * (size_t) i + 2]);
        const std::complex<double> t(std::cos(ph), std::sin(ph));
        const std::complex<double> Z =
            RbdmkNear::a_level(batch[s].a0, l) * t * I[(size_t) A * p + s];
        const bool zero = (batch[s].m[0] == 0 && batch[s].m[1] == 0 && batch[s].m[2] == 0);
        const double fac = (1.0 / p) * (zero ? 1.0 : 2.0) / batch[s].pi_pair;
        pot[i] += fac * Z.real();
        const double cf = q[i] * fac * Z.imag();
        for (int d = 0; d < 3; ++d) f[3 * (size_t) i + d] += cf * scale * batch[s].kappa0[d];
      }
    }

    // Also exercise eval_level_fast, the HEAD path, against the same independent O2I
    // reference -- a second production evaluator checked against one derivation.
    std::vector<double> pot_fast((size_t) natoms, 0.0), f_fast(3 * (size_t) natoms, 0.0);
    N.eval_level_fast(l, T, I_E, x.data(), q.data(), natoms, batch, pot_fast.data(),
                      f_fast.data());

    double dp = 0.0, df = 0.0, sp = 0.0, sf = 0.0, dpf = 0.0, dff = 0.0;
    for (int i = 0; i < natoms; ++i) {
      dp = std::max(dp, std::fabs(pot[i] - pot_ref[i]));
      sp = std::max(sp, std::fabs(pot_ref[i]));
      dpf = std::max(dpf, std::fabs(pot_fast[i] - pot_ref[i]));
      for (int d = 0; d < 3; ++d) {
        df = std::max(df, std::fabs(f[3 * (size_t) i + d] - f_ref[3 * (size_t) i + d]));
        dff = std::max(dff, std::fabs(f_fast[3 * (size_t) i + d] - f_ref[3 * (size_t) i + d]));
        sf = std::max(sf, std::fabs(f_ref[3 * (size_t) i + d]));
      }
    }
    const double rp = dp / (sp > 0 ? sp : 1.0), rf = df / (sf > 0 ? sf : 1.0);
    const double rpf = dpf / (sp > 0 ? sp : 1.0), rff = dff / (sf > 0 ? sf : 1.0);
    const bool ok = rp < 1e-12 && rf < 1e-12 && rpf < 1e-12 && rff < 1e-12;
    if (!ok) ++failures;
    std::printf("  level %d: O2I ref pot %.2e force %.2e | eval_level_fast "
                "pot %.2e force %.2e  %s\n",
                l, rp, rf, rpf, rff, ok ? "OK" : "FAIL");
  }
  std::printf("  => verified on %d level(s): the colleague aggregation IS\n"
              "     I(A) = sum_{3^3} Q(A+delta) with T == 1, diagonal in mode,\n"
              "     target-independent, twist folded into the translation.\n", T.L);
}

/* ---------------------------------------------------------------------------------------
   PART B -- separability, and what it is worth.
--------------------------------------------------------------------------------------- */

// Direct: 26 adds per box per component.
void stencil_direct(const std::vector<double>& Q, std::vector<double>& I, int nx, int ny,
                    int nz, int W) {
  const auto idx = [&](int i, int j, int k) { return ((size_t) i * ny + j) * nz + k; };
  std::fill(I.begin(), I.end(), 0.0);
  for (int i = 1; i < nx - 1; ++i)
    for (int j = 1; j < ny - 1; ++j)
      for (int k = 1; k < nz - 1; ++k) {
        double* o = &I[idx(i, j, k) * W];
        for (int a = -1; a <= 1; ++a)
          for (int b = -1; b <= 1; ++b)
            for (int c = -1; c <= 1; ++c) {
              const double* s = &Q[idx(i + a, j + b, k + c) * W];
              for (int w = 0; w < W; ++w) o[w] += s[w];
            }
      }
}

// Separable: three 1D 3-point sums, 6 adds per box per component.
void stencil_separable(const std::vector<double>& Q, std::vector<double>& I,
                       std::vector<double>& t1, std::vector<double>& t2, int nx, int ny, int nz,
                       int W) {
  const auto idx = [&](int i, int j, int k) { return ((size_t) i * ny + j) * nz + k; };
  for (int i = 1; i < nx - 1; ++i)    // x
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k) {
        double* o = &t1[idx(i, j, k) * W];
        const double *a = &Q[idx(i - 1, j, k) * W], *b = &Q[idx(i, j, k) * W],
                     *c = &Q[idx(i + 1, j, k) * W];
        for (int w = 0; w < W; ++w) o[w] = a[w] + b[w] + c[w];
      }
  for (int i = 1; i < nx - 1; ++i)    // y
    for (int j = 1; j < ny - 1; ++j)
      for (int k = 0; k < nz; ++k) {
        double* o = &t2[idx(i, j, k) * W];
        const double *a = &t1[idx(i, j - 1, k) * W], *b = &t1[idx(i, j, k) * W],
                     *c = &t1[idx(i, j + 1, k) * W];
        for (int w = 0; w < W; ++w) o[w] = a[w] + b[w] + c[w];
      }
  for (int i = 1; i < nx - 1; ++i)    // z
    for (int j = 1; j < ny - 1; ++j)
      for (int k = 1; k < nz - 1; ++k) {
        double* o = &I[idx(i, j, k) * W];
        const double *a = &t2[idx(i, j, k - 1) * W], *b = &t2[idx(i, j, k) * W],
                     *c = &t2[idx(i, j, k + 1) * W];
        for (int w = 0; w < W; ++w) o[w] = a[w] + b[w] + c[w];
      }
}

void part_b() {
  std::printf("\n=== B. separable stencil: agreement, and measured cost ===\n");
  std::printf("  %-22s %-6s %10s %10s %8s %10s\n", "block (incl. 1 halo)", "W", "direct(ms)",
              "separ(ms)", "ratio", "max diff");

  // n is the OWNED target-box extent per axis; the array carries one halo box on each side.
  // n=2 is a 64-rank subdomain at nroot=8; n=8 is the whole grid on one rank.
  const int ns[] = {2, 4, 8};
  const int Ws[] = {40, 730};    // 2p for a p=20 tail; 2|H| for head n=4
  for (int W : Ws)
    for (int n : ns) {
      const int nx = n + 2, ny = n + 2, nz = n + 2;
      const size_t cells = (size_t) nx * ny * nz;
      std::vector<double> Q(cells * W), I1(cells * W, 0.0), I2(cells * W, 0.0),
          t1(cells * W, 0.0), t2(cells * W, 0.0);
      uint64_t s = 0x5EED;
      for (auto& v : Q) v = rnd(s) - 0.5;

      // Enough repeats that each timing is milliseconds, not noise.
      const int reps = (int) std::max(20.0, 4e6 / (double) (cells * W));
      auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) stencil_direct(Q, I1, nx, ny, nz, W);
      auto t1c = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) stencil_separable(Q, I2, t1, t2, nx, ny, nz, W);
      auto t2c = std::chrono::steady_clock::now();

      double md = 0.0;
      for (size_t i = 0; i < cells * W; ++i) md = std::max(md, std::fabs(I1[i] - I2[i]));
      const double d_ms = std::chrono::duration<double, std::milli>(t1c - t0).count() / reps;
      const double s_ms = std::chrono::duration<double, std::milli>(t2c - t1c).count() / reps;
      // Exact agreement is not expected -- the two sum the same 27 numbers in different
      // orders -- but it must be at FP64 roundoff, not merely "close".
      if (md > 1e-12) ++failures;
      char lbl[64];
      std::snprintf(lbl, sizeof lbl, "n=%d -> %dx%dx%d", n, nx, ny, nz);
      std::printf("  %-22s %-6d %10.4f %10.4f %7.2fx %10.2e\n", lbl, W, d_ms, s_ms,
                  d_ms / s_ms, md);
    }
}

}    // namespace

int main() {
  part_a();
  part_b();
  std::printf("\ntest_o2i: %s\n", failures == 0 ? "OK" : "FAIL");
  return failures == 0 ? 0 : 1;
}
