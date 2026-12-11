// GATE G2 of the MPI design (docs/superpowers/specs/2026-08-04-rbdmk-mpi-design.md):
// the phase twist must reproduce the image-built box coefficients EXACTLY.
//
//     Q_{l,m}(B' + L n) = exp(-i kappa_{l,m} . L n) * Q_{l,m}(B')
//
// Two independent constructions of the same per-box, per-mode coefficient array:
//
//   REFERENCE  build_images() forms the periodic image set I_E, then accumulates
//              q_a * exp(-i kappa_l . y_a) into box_index(l, y_a). This is what the
//              serial near field does today.
//   TWIST      accumulate only OWNED atoms into their (interior) boxes, then fill every
//              padded box from its interior translate with one complex multiply.
//
// If these disagree, the MPI near field is wrong at its foundation, because the twist is
// what replaces particle communication for periodicity. Random positions are used rather
// than a physical configuration on purpose: the identity is geometric, and uniform random
// atoms exercise every face, edge and corner pad, which a liquid configuration also would
// but with no way to confirm coverage.
//
//   ./run_tests.sh test_twist.cpp
#include "check.h"
#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace LAMMPS_NS;

static uint64_t rng_state = 0x243F6A8885A308D3ULL;
static double urand() {
  rng_state ^= rng_state >> 12;
  rng_state ^= rng_state << 25;
  rng_state ^= rng_state >> 27;
  return (double) ((rng_state * 0x2545F4914F6CDD1DULL) >> 11) / 9007199254740992.0;
}

int main() {
  const double eps = 1e-4;
  const double rc = 4.0;
  const int nz = 4;                        // box = nz * rc, nz >= 3 required
  const double box[3] = {nz * rc, nz * rc, nz * rc};

  RbdmkKernels K;
  K.init(eps, rc, 5);
  RbdmkNear N;
  N.init(K);

  // Depth is set by n/(nroot^3 * n_per_leaf), so n_per_leaf selects it: 20 -> L=1 (2-box
  // pad), 2 -> L=2 (4-box pad plus a coarse level whose colleague set spans most of the
  // cell). n_per_leaf=200 was tried first and gives L=0, i.e. NO near levels at all, which
  // makes the gate vacuous -- the assertion below is what caught that.
  for (int npl : {20, 2}) {
    const int n = 3000;
    std::vector<double> x(3 * n), q(n);
    double qsum = 0.0;
    for (int i = 0; i < n; ++i) {
      for (int d = 0; d < 3; ++d) x[3 * i + d] = urand() * box[d];
      q[i] = (i % 2 ? 1.0 : -1.0) * (0.5 + urand());
      qsum += q[i];
    }
    q[n - 1] -= qsum;                      // neutralise; not required here but keeps it physical

    RbdmkTree T;
    T.init_topology(box, rc, n, npl);
    CHECK_TRUE(T.L >= 1);
    std::printf("  depth L=%d  h_leaf=%g  level_dims(0)=%d\n", T.L, T.hL, T.level_dims(0, 0));

    std::vector<NearMode> batch;
    N.sample(24, 0xC0FFEEULL, batch);
    const int p = (int) batch.size();
    CHECK_TRUE(p == 24);

    std::vector<Image> I_E;
    T.build_images(x.data(), n, I_E);
    CHECK_TRUE((int) I_E.size() > n);       // there must BE images, or the gate is vacuous

    for (int l = 0; l < T.L; ++l) {
      const long nbox = (long) T.level_dims(l, 0) * T.level_dims(l, 1) * T.level_dims(l, 2);
      const double scale = std::ldexp(1.0, l);     // kappa_l = 2^l kappa_0

      // ---- REFERENCE: from the image set -------------------------------------
      std::vector<std::complex<float>> Pref((size_t) nbox * p, std::complex<float>(0, 0));
      for (const Image& im : I_E) {
        const long B = T.box_index(l, im.y);
        const double qa = q[im.atom];
        std::complex<float>* pb = &Pref[(size_t) B * p];
        for (int s = 0; s < p; ++s) {
          const double ph = -scale * (batch[s].kappa0[0] * im.y[0] + batch[s].kappa0[1] * im.y[1] +
                                      batch[s].kappa0[2] * im.y[2]);
          pb[s] += std::complex<float>((float) (qa * std::cos(ph)), (float) (qa * std::sin(ph)));
        }
      }

      // ---- TWIST: owned atoms into interior boxes, then pad -------------------
      std::vector<std::complex<float>> Ptw((size_t) nbox * p, std::complex<float>(0, 0));
      std::vector<unsigned char> occ((size_t) nbox, 0);
      std::vector<long> touched;
      for (int i = 0; i < n; ++i) {
        const double* xi = &x[3 * i];
        const long B = T.box_index(l, xi);
        occ[(size_t) B] = 1;
        std::complex<float>* pb = &Ptw[(size_t) B * p];
        for (int s = 0; s < p; ++s) {
          const double ph = -scale * (batch[s].kappa0[0] * xi[0] + batch[s].kappa0[1] * xi[1] +
                                      batch[s].kappa0[2] * xi[2]);
          pb[s] += std::complex<float>((float) (q[i] * std::cos(ph)), (float) (q[i] * std::sin(ph)));
        }
      }
      std::vector<std::complex<float>> tw;
      N.twist_factors(T, l, batch, tw);
      N.pad_by_twist(T, l, p, tw, Ptw, occ, touched);
      CHECK_TRUE(!touched.empty());        // the twist must have filled SOMETHING

      // ---- compare -----------------------------------------------------------
      double num = 0.0, den = 0.0, worst = 0.0;
      long npad_nonzero = 0;
      for (long b = 0; b < nbox; ++b)
        for (int s = 0; s < p; ++s) {
          const std::complex<float> a = Pref[(size_t) b * p + s];
          const std::complex<float> c = Ptw[(size_t) b * p + s];
          const double d2 = std::norm(a - c);
          num += d2;
          den += std::norm(a);
          if (std::abs(a) > 1e-6) {
            const double rel = std::abs(a - c) / std::abs(a);
            if (rel > worst) worst = rel;
          }
          if (std::abs(c) > 1e-6) ++npad_nonzero;
        }
      const double rms = std::sqrt(num / (den > 0 ? den : 1.0));
      std::printf("  L=%d level=%d  nbox=%ld  RMS rel=%.3e  worst mode rel=%.3e  nonzero=%ld\n",
                  T.L, l, nbox, rms, worst, npad_nonzero);
      CHECK_TRUE(npad_nonzero > 0);
      // float32 coefficients accumulated over ~3000 atoms: 1e-5 is roundoff, not agreement
      // to plot. The twist is exact algebra, so anything above this is a real bug.
      CHECK_TRUE(rms < 1e-5);
      CHECK_TRUE(worst < 1e-4);
    }

    // ---- GATE: full accumulate() with and without the twist ------------------
    // The Phi comparison above checks the intermediate. This checks the OUTPUT: potential
    // and force after colleague aggregation and evaluation. Both calls run the identical
    // evaluator (one code path, selected by the flag), so a difference here can only come
    // from the source construction -- which is exactly what is under test.
    {
      std::vector<double> pot_a(n, 0.0), pot_b(n, 0.0);
      std::vector<double> f_a(3 * n, 0.0), f_b(3 * n, 0.0);
      N.accumulate(T, I_E, x.data(), n, q.data(), batch, pot_a.data(), f_a.data(), false);
      std::vector<Image> none;
      N.accumulate(T, none, x.data(), n, q.data(), batch, pot_b.data(), f_b.data(), true);

      double pn = 0, pd = 0, fn = 0, fd = 0;
      for (int i = 0; i < n; ++i) {
        const double d = pot_a[i] - pot_b[i];
        pn += d * d; pd += pot_a[i] * pot_a[i];
      }
      for (int k = 0; k < 3 * n; ++k) {
        const double d = f_a[k] - f_b[k];
        fn += d * d; fd += f_a[k] * f_a[k];
      }
      const double prel = std::sqrt(pn / (pd > 0 ? pd : 1.0));
      const double frel = std::sqrt(fn / (fd > 0 ? fd : 1.0));
      std::printf("  L=%d accumulate: pot RMS rel=%.3e  force RMS rel=%.3e\n", T.L, prel, frel);
      CHECK_TRUE(pd > 0.0);          // the reference must be non-trivial
      CHECK_TRUE(fd > 0.0);
      CHECK_TRUE(prel < 1e-5);
      CHECK_TRUE(frel < 1e-5);
    }
  }
  std::printf("test_twist: OK\n");
  return 0;
}
