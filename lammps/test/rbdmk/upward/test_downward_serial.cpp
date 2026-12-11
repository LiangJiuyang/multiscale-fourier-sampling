// D0 and D2 gates: the downward algebra and the periodic edge cases, serially.
// docs/superpowers/plans/downwardpass_demo.md sections 2, 3, 15.
//
// D0 asks whether accumulating every level's lateral contribution through one
// downward pass and evaluating once at the leaf equals evaluating each level
// at the particle and summing. It does, exactly: the translation product from
// level l to L telescopes to exp(+i k.(c_B - c_{A_l})). So this gate is about
// the implementation matching the algebra, not about an approximation.
//
// D2 covers the wrap cases -- n=1 and n=2 axes, where several stencil offsets
// land on the same stored node with different image shifts.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../check.h"
#include "downward_serial.h"

using namespace upward;

namespace {

struct Err {
  double abs = 0.0, rel = 0.0;
  void add(double a, double b)
  {
    const double d = std::fabs(a - b);
    if (d > abs) abs = d;
    const double r = d / std::max(1.0, std::fabs(b));
    if (r > rel) rel = r;
  }
};

// --------------------------------------------------------------------------
// The image phase is identically 1 for the commensurate mode set this demo
// uses. Assert it rather than leave it as folklore: the plan treats the wrap
// phase as a distinct factor and calls the duplicate-wrapped-neighbour case an
// important gate, but with k_m = 2*pi*n_m/L the phase cannot fail that gate.
// What actually distinguishes two offsets wrapping onto one node is W.
void check_image_phase_is_trivial()
{
  const double L[3] = {1.7, 0.9, 2.3};
  const int base[3] = {1, 2, 3};
  const int procs[3] = {1, 1, 1};
  Geometry g(L, base, 2, procs);
  const Modes md = make_modes(g, 48, 4, 909u);
  const ImagePhase ph(g, md);
  printf("  image phase max |P-1| = %.3g  (trivial=%d)\n",
         ph.max_deviation_from_unity(), (int)ph.trivial());
  CHECK_TRUE(ph.trivial());
  CHECK_TRUE(ph.max_deviation_from_unity() < 1e-12);
}

// The O2I weights must actually distinguish the 27 offsets, otherwise the
// duplicate-wrapped-neighbour gate is vacuous.
void check_o2i_weights_distinguish_offsets()
{
  const double L[3] = {1.0, 1.0, 1.0};
  const int base[3] = {2, 2, 2};
  const int procs[3] = {1, 1, 1};
  Geometry g(L, base, 1, procs);
  const Modes md = make_modes(g, 16, 3, 4242u);
  const O2ITable w(g, md);
  int collisions = 0;
  for (int a = 0; a < kStencil; ++a)
    for (int b = a + 1; b < kStencil; ++b) {
      double diff = 0.0;
      for (int m = 0; m < md.M; ++m)
        diff += std::abs(w.w(0, a)[m] - w.w(0, b)[m]);
      if (diff < 1e-12) ++collisions;
    }
  printf("  O2I weights: %d colliding offset pairs of %d\n", collisions,
         kStencil * (kStencil - 1) / 2);
  CHECK_TRUE(collisions == 0);
}

// --------------------------------------------------------------------------
// D0: downward accumulation == all-level direct evaluation.
void check_downward_equals_direct(const char *name, const double L[3],
                                  const int base[3], int maxlev, int M,
                                  long long nparticles)
{
  const int procs[3] = {1, 1, 1};
  Geometry g(L, base, maxlev, procs);
  const Modes md = make_modes(g, M, 4, 31337u);
  const O2ITable w(g, md);
  const ImagePhase ph(g, md);
  const DownTranslate dt(g, md);

  const std::vector<Particles> parts = all_particles(g, 1, nparticles, 55u);
  SerialTree st;
  serial_build_Q(g, md, parts, st);
  serial_o2i(g, md, w, ph, st);
  serial_downward(g, md, dt, st);

  Err e;
  double mag = 0.0;
  for (long long i = 0; i < parts[0].n; ++i) {
    const double *u = parts[0].pos(i);
    const double ut = serial_eval_tree(g, md, st, u);
    const double ud = serial_eval_direct(g, md, st, u);
    e.add(ut, ud);
    mag = std::max(mag, std::fabs(ud));
  }
  printf("  [%s] base=%dx%dx%d lev=0..%d M=%d N=%lld  |u|max=%.3g  "
         "abs=%.3g rel=%.3g\n",
         name, base[0], base[1], base[2], maxlev, M, nparticles, mag, e.abs,
         e.rel);
  // Scaled by the field magnitude: a fixed absolute bound is not
  // scale-invariant and fails on a correct result once |u| grows with the
  // particle count. At |u| = 1 this is exactly the plan's 1e-11.
  CHECK_TRUE(e.abs < 1e-11 * std::max(1.0, mag));
  CHECK_TRUE(e.rel < 1e-10);
  // A gate that passes because everything is zero proves nothing.
  CHECK_TRUE(mag > 1e-6);
}

// --------------------------------------------------------------------------
// D2: on a coarse axis several offsets wrap onto the same stored node. Count
// them, and confirm that merging duplicate records would change the answer --
// which is what makes "communicate once, do not deduplicate records" a real
// requirement rather than a stylistic one.
void check_duplicate_wrapped_neighbours()
{
  const double L[3] = {1.0, 1.0, 1.0};
  const int base[3] = {1, 2, 3};      // n=1, n=2 and n=3 axes at level 0
  const int procs[3] = {1, 1, 1};
  Geometry g(L, base, 0, procs);
  const Modes md = make_modes(g, 24, 3, 77u);
  const O2ITable w(g, md);
  const ImagePhase ph(g, md);

  const int n0 = g.ncell(0, 0), n1 = g.ncell(0, 1), n2 = g.ncell(0, 2);
  printf("  level-0 grid %dx%dx%d\n", n0, n1, n2);

  // Histogram: how many of the 27 offsets land on each distinct stored node.
  long long merged_targets = 0, max_multiplicity = 0;
  for (int i = 0; i < n0; ++i)
    for (int j = 0; j < n1; ++j)
      for (int k = 0; k < n2; ++k) {
        std::vector<long long> hit;
        for (int s = 0; s < kStencil; ++s) {
          int dx, dy, dz, sx, sy, sz;
          stencil_offset(s, dx, dy, dz);
          const int bi = wrap_index(i + dx, n0, sx);
          const int bj = wrap_index(j + dy, n1, sy);
          const int bk = wrap_index(k + dz, n2, sz);
          hit.push_back(g.node_id(0, bi, bj, bk));
        }
        std::vector<long long> uniq = hit;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        const long long mult = (long long)hit.size() / (long long)uniq.size();
        if (uniq.size() < hit.size()) ++merged_targets;
        if (mult > max_multiplicity) max_multiplicity = mult;
      }
  printf("  %lld of %d target nodes see duplicate wrapped sources, "
         "max %lld offsets per stored node\n",
         merged_targets, n0 * n1 * n2, max_multiplicity);
  CHECK_TRUE(merged_targets > 0);
  CHECK_TRUE(max_multiplicity >= 3);   // the n=1 axis alone gives 3

  // Now the substantive check: deduplicating records changes the result.
  SerialTree st;
  const std::vector<Particles> parts = all_particles(g, 1, 500, 8u);
  serial_build_Q(g, md, parts, st);
  serial_o2i(g, md, w, ph, st);

  // Recompute I with records wrongly deduplicated by stored source node.
  NodeField wrong;
  wrong.init(whole_level(g, 0), md.M);
  for (int i = 0; i < n0; ++i)
    for (int j = 0; j < n1; ++j)
      for (int k = 0; k < n2; ++k) {
        cplx *acc = wrong.at(i, j, k);
        std::vector<long long> seen;
        for (int s = 0; s < kStencil; ++s) {
          int dx, dy, dz, sx, sy, sz;
          stencil_offset(s, dx, dy, dz);
          const int bi = wrap_index(i + dx, n0, sx);
          const int bj = wrap_index(j + dy, n1, sy);
          const int bk = wrap_index(k + dz, n2, sz);
          const long long id = g.node_id(0, bi, bj, bk);
          if (std::find(seen.begin(), seen.end(), id) != seen.end()) continue;
          seen.push_back(id);
          const cplx *Q = st.Q[0].at(bi, bj, bk);
          const cplx *W = w.w(0, s);
          const cplx *P = ph.p(stencil_index(sx, sy, sz));
          for (int m = 0; m < md.M; ++m) acc[m] += W[m] * P[m] * Q[m];
        }
      }

  double maxdiff = 0.0;
  for (long long s = 0; s < wrong.nnodes(); ++s)
    for (int m = 0; m < md.M; ++m)
      maxdiff = std::max(maxdiff,
                         std::abs(wrong.at_slot(s)[m] - st.I[0].at_slot(s)[m]));
  printf("  RED: deduplicating records shifts I_0 by %.3g (must be large)\n",
         maxdiff);
  CHECK_TRUE(maxdiff > 1e-3);
}

}  // namespace

int main()
{
  printf("=== D0/D2 downward algebra and periodic edge cases ===\n");
  check_image_phase_is_trivial();
  check_o2i_weights_distinguish_offsets();
  check_duplicate_wrapped_neighbours();

  {
    const double L[3] = {1.0, 1.0, 1.0};
    const int base[3] = {2, 2, 2};
    check_downward_equals_direct("cubic base 2^3", L, base, 3, 24, 2000);
  }
  {
    const double L[3] = {1.9, 0.6, 3.1};
    const int base[3] = {1, 2, 3};
    check_downward_equals_direct("anisotropic, n=1 and n=2 axes", L, base, 3,
                                 32, 1500);
  }
  {
    const double L[3] = {1.0, 1.0, 1.0};
    const int base[3] = {1, 1, 1};
    check_downward_equals_direct("single root", L, base, 4, 16, 1200);
  }
  {
    const double L[3] = {1.0, 1.0, 1.0};
    const int base[3] = {3, 3, 3};
    check_downward_equals_direct("single mode", L, base, 2, 1, 800);
  }
  {
    const double L[3] = {1.0, 1.0, 1.0};
    const int base[3] = {2, 2, 2};
    check_downward_equals_direct("no levels (leaf == root)", L, base, 0, 16,
                                 500);
  }
  REPORT();
}
