// NPT box rescale (RbdmkFar::rescale / RbdmkNear::rescale).
//
// Under an isotropic box scaling s, kspace rbdmk keeps the integer mode sets and scales
// every length with the box (r_c -> s*r_c). The rescaled tables must equal what a FRESH
// init() at the scaled geometry would build -- same modes, same order, same sampling
// distribution -- and must be formed from the init()-time reference, never cumulatively.
// The near set must also keep the factorization precondition kappa0 == dkappa0*m
// bit-for-bit, which the head/tail injectors check and abort on.
#include "check.h"
#include "rbdmk_far.h"
#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include <cmath>
#include <vector>
using namespace LAMMPS_NS;

static double rel(double a, double b) { return std::fabs(a - b) / std::fmax(std::fabs(b), 1e-300); }

int main() {
  const double eps = 1e-4, rc = 4.0;
  const int L = 2;
  const double box0[3] = {12.0, 16.0, 12.0};

  RbdmkKernels K;
  K.init(eps, rc, L);
  RbdmkFar F;
  F.init(box0, K);
  RbdmkNear N;
  N.init(K);

  for (double s : {0.97, 0.999, 1.0, 1.0123, 1.04}) {
    const double box[3] = {s * box0[0], s * box0[1], s * box0[2]};
    RbdmkKernels K2;
    K2.init(eps, s * rc, L);
    CHECK_TRUE(K2.c == K.c);    // the PSWF parameter is scale-free
    CHECK_TRUE(rel(K2.W0_self(), K.W0_self() / s) < 1e-14);

    // ---- far ----
    RbdmkFar Fr = F;
    Fr.rescale(box, s);
    RbdmkFar Ff;
    Ff.init(box, K2);
    const auto &a = Fr.active(), &b = Ff.active();
    CHECK_TRUE(a.size() == F.active().size());    // membership frozen
    if (a.size() == b.size()) {
      double wmax = 0.0, pmax = 0.0;
      for (size_t j = 0; j < a.size(); ++j) {
        CHECK_TRUE(a[j].m[0] == b[j].m[0] && a[j].m[1] == b[j].m[1] && a[j].m[2] == b[j].m[2]);
        for (int d = 0; d < 3; ++d) CHECK_TRUE(a[j].k[d] == b[j].k[d]);    // same formula
        CHECK_TRUE(a[j].kmag == b[j].kmag);
        wmax = std::fmax(wmax, rel(a[j].w, b[j].w));
        pmax = std::fmax(pmax, rel(a[j].pi_pair, b[j].pi_pair));
      }
      printf("  far s=%g: max rel w %.3g, max rel pi %.3g\n", s, wmax, pmax);
      // ~1.6e-12: prolate0_eval's conditioning at a 1-ulp-different argument
      CHECK_TRUE(wmax < 1e-11);
      CHECK_TRUE(pmax < 1e-11);
    } else {
      printf("  far s=%g: fresh init has %zu modes vs frozen %zu (boundary flip -- the reason "
             "rescale never re-applies the cut)\n",
             s, b.size(), a.size());
    }
    // sampling distribution is copied, not recomputed
    for (size_t j = 0; j < a.size(); ++j) CHECK_TRUE(a[j].pi_pair == F.active()[j].pi_pair);

    // ---- near ----
    RbdmkNear Nr = N;
    Nr.rescale(s);
    RbdmkNear Nf;
    Nf.init(K2);
    const auto &c = Nr.half(), &e = Nf.half();
    CHECK_TRUE(c.size() == N.half().size());
    CHECK_TRUE(rel(Nr.dkappa0, Nf.dkappa0) < 1e-14);
    for (const auto &nm : c)
      for (int d = 0; d < 3; ++d) CHECK_TRUE(nm.kappa0[d] == Nr.dkappa0 * nm.m[d]);
    if (c.size() == e.size()) {
      double amax = 0.0, kmax = 0.0;
      for (size_t j = 0; j < c.size(); ++j) {
        CHECK_TRUE(c[j].m[0] == e[j].m[0] && c[j].m[1] == e[j].m[1] && c[j].m[2] == e[j].m[2]);
        CHECK_TRUE(c[j].pi_pair == N.half()[j].pi_pair);
        amax = std::fmax(amax, rel(c[j].a0, e[j].a0));
        for (int d = 0; d < 3; ++d)
          if (e[j].kappa0[d] != 0.0) kmax = std::fmax(kmax, rel(c[j].kappa0[d], e[j].kappa0[d]));
      }
      double am = 0.0, aabs = 0.0;
      size_t jw = 0;
      for (const auto &x : e) am = std::fmax(am, std::fabs(x.a0));
      for (size_t j = 0; j < c.size(); ++j)
        if (std::fabs(c[j].a0 - e[j].a0) > aabs) aabs = std::fabs(c[j].a0 - e[j].a0), jw = j;
      printf("  near s=%g: max rel a0 %.3g, max |da0|/max|a0| %.3g at m=(%d,%d,%d) a0=%.3g\n", s,
             amax, aabs / am, e[jw].m[0], e[jw].m[1], e[jw].m[2], e[jw].a0);
      CHECK_TRUE(amax < 1e-11);    // small-|a0| entries: psit(h1)-psit(h0) cancellation
      CHECK_TRUE(aabs / am < 1e-14);
      CHECK_TRUE(kmax < 1e-14);
    } else {
      printf("  near s=%g: fresh init has %zu modes vs frozen %zu (boundary flip -- the reason "
             "rescale never re-applies the cut)\n",
             s, e.size(), c.size());
    }

    // ---- head batch from the rescaled set: same |H|, factorizable ----
    std::vector<NearMode> h0, h1;
    N.head_batch(4, h0);
    Nr.head_batch(4, h1);
    CHECK_TRUE(h0.size() == h1.size());
  }

  // ---- not cumulative: rescale(s1) then rescale(s2) == rescale(s2) ----
  {
    const double s1 = 1.03, s2 = 0.98;
    const double b1[3] = {s1 * box0[0], s1 * box0[1], s1 * box0[2]};
    const double b2[3] = {s2 * box0[0], s2 * box0[1], s2 * box0[2]};
    RbdmkFar A = F, B = F;
    A.rescale(b1, s1);
    A.rescale(b2, s2);
    B.rescale(b2, s2);
    for (size_t j = 0; j < A.active().size(); ++j) CHECK_TRUE(A.active()[j].w == B.active()[j].w);
    RbdmkNear C = N, D = N;
    C.rescale(s1);
    C.rescale(s2);
    D.rescale(s2);
    for (size_t j = 0; j < C.half().size(); ++j) CHECK_TRUE(C.half()[j].a0 == D.half()[j].a0);
  }

  REPORT();
}
