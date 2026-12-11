// Same-binary gate for the additional near scratch caches. The reference draw
// is independent; force/coefficient comparisons switch ONLY cache reuse while
// retaining the selected scalar/portable/AVX-512 arithmetic.
#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include "rbdmk_treegeom.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace LAMMPS_NS;

static void require(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
static bool same(double a, double b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
static uint64_t mix(uint64_t seed, uint64_t i) {
  uint64_t z = seed + i * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
static void equal_modes(const std::vector<NearMode>& a, const std::vector<NearMode>& b) {
  require(a.size() == b.size(), "tail batch size");
  for (size_t i = 0; i < a.size(); ++i) {
    for (int d = 0; d < 3; ++d)
      require(a[i].m[d] == b[i].m[d] && same(a[i].kappa0[d], b[i].kappa0[d]),
              "tail mode/vector identity");
    require(same(a[i].a0, b[i].a0) && same(a[i].pi_pair, b[i].pi_pair),
            "tail weight/probability identity");
  }
}
static std::vector<NearMode> reference_tail(const RbdmkNear& near, int head, int p,
                                           uint64_t seed) {
  std::vector<NearMode> result;
  if (p <= 0) return result;
  std::vector<size_t> index;
  const auto& half = near.half();
  double mass = 0.0;
  for (size_t j = 0; j < half.size(); ++j) {
    const auto& nm = half[j];
    const int m = std::max(std::abs(nm.m[0]), std::max(std::abs(nm.m[1]), std::abs(nm.m[2])));
    if (head >= 0 && m <= head) continue;
    index.push_back(j);
    mass += nm.pi_pair;
  }
  if (index.empty() || !(mass > 0.0)) return result;
  std::vector<double> cdf(index.size());
  double running = 0.0;
  for (size_t j = 0; j < index.size(); ++j) {
    running += half[index[j]].pi_pair / mass;
    cdf[j] = running;
  }
  cdf.back() = std::max(cdf.back(), 1.0);
  for (int i = 0; i < p; ++i) {
    const double u = (double) (mix(seed, (uint64_t) i) >> 11) * (1.0 / 9007199254740992.0);
    size_t j = (size_t) (std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
    if (j >= index.size()) j = index.size() - 1;
    result.push_back(half[index[j]]);
    result.back().pi_pair /= mass;
  }
  return result;
}
static void check_tail(RbdmkNear& near) {
  std::vector<NearMode> batch;
  for (int reuse : {0, 1}) {
    RbdmkNear::set_cache_reuse(reuse);
    for (int head : {-1, 0, 2, 4, 6, near.radius, near.radius + 1})
      for (int p : {-1, 0, 1, 19, 120})
        for (uint64_t seed : {0ULL, 1ULL, 0x123456789abcdef0ULL, 0xffffffffffffffffULL}) {
          near.sample_tail(head, p, seed, batch);
          equal_modes(batch, reference_tail(near, head, p, seed));
        }
  }
#ifndef RBDMK_DISABLE_STEP_CACHES
  near.sample_tail(3, 19, 0, batch);
  const auto cold = near.cache_reuse_stats();
  for (uint64_t seed = 1; seed < 16; ++seed) near.sample_tail(3, 19, seed, batch);
  require(near.cache_reuse_stats().tail_distribution_builds == cold.tail_distribution_builds,
          "warm tail CDF rebuilt");
#endif
}

struct Output {
  std::vector<double> coefficient, potential, force;
};
static void append_coefficients(const RbdmkLeafField<float>& field, Output& out) {
  for (long long id : field.occupied())
    for (int l = 0; l < field.nlev(); ++l) {
      const auto* block = field.find(id, l);
      for (int s = 0; s < field.nmode(); ++s) {
        out.coefficient.push_back((double) block[s].real());
        out.coefficient.push_back((double) block[s].imag());
      }
    }
}
#ifdef RBDMK_HEAD_FP64_ORACLE
static void append_coefficients(const RbdmkLeafField<double>& field, Output& out) {
  for (long long id : field.occupied())
    for (int l = 0; l < field.nlev(); ++l) {
      const auto* block = field.find(id, l);
      for (int s = 0; s < field.nmode(); ++s) {
        out.coefficient.push_back(block[s].real());
        out.coefficient.push_back(block[s].imag());
      }
    }
}
#endif
static Output pass(RbdmkNear& near, const RbdmkTreeGeom& geom, const double* prd,
                   const std::vector<double>& x, const std::vector<double>& q,
                   const std::vector<NearMode>& tail, const std::vector<NearMode>& head,
                   bool scope) {
  const int n = (int) q.size();
  RbdmkLeafField<float> jt;
  RbdmkLeafField<RbdmkHeadScalar> jh;
  jt.init(geom.nlev(), (int) tail.size());
  jh.init(geom.nlev(), (int) head.size());
  jt.begin_step();
  jh.begin_step();
  if (scope) near.begin_force_invocation();
  near.inject_tail(geom, x.data(), prd, q.data(), n, tail, jt);
  near.inject_head(geom, x.data(), prd, q.data(), n, head, jh);
  Output out;
  append_coefficients(jt, out);
  append_coefficients(jh, out);
  // Alternate sampled tail and fixed head as the production tree does. This
  // exercises separate head gather slots, repeated levels and control toggles.
  RbdmkTree tree;
  tree.L = geom.nlev();
  std::copy(prd, prd + 3, tree.box);
  std::vector<std::complex<float>> twist;
  for (int channel = 0; channel < 2; ++channel)
    for (int l = 0; l < tree.L; ++l) {
      near.twist_factors(tree, l, channel == 0 ? tail : head, twist);
      for (const auto& z : twist) {
        out.coefficient.push_back((double) z.real());
        out.coefficient.push_back((double) z.imag());
      }
    }
  out.potential.assign((size_t) n, 0.0);
  out.force.assign((size_t) n * 3, 0.0);
  near.eval_from_incoming(geom, x.data(), prd, q.data(), n, tail, head,
                         tail.empty() ? nullptr : &jt, head.empty() ? nullptr : &jh,
                         out.potential.data(), out.force.data());
  if (scope) near.end_force_invocation();
  require(near.last_eval_visits() == n && near.last_eval_missing() == 0,
          "visit/missing-block guard changed");
  return out;
}
static void equal_values(const std::vector<double>& a, const std::vector<double>& b,
                          const char* what) {
  require(a.size() == b.size(), what);
  for (size_t i = 0; i < a.size(); ++i) require(same(a[i], b[i]), what);
}
static void equal_output(const Output& a, const Output& b) {
  equal_values(a.coefficient, b.coefficient, "injection coefficients not bitwise identical");
  equal_values(a.potential, b.potential, "potential not bitwise identical");
  equal_values(a.force, b.force, "force not bitwise identical");
}
static void paired_pass(RbdmkNear& near, const RbdmkTreeGeom& geom, const double* prd,
                        const std::vector<double>& x, const std::vector<double>& q,
                        const std::vector<NearMode>& tail, const std::vector<NearMode>& head) {
  RbdmkNear::set_cache_reuse(0);
  const Output reference = pass(near, geom, prd, x, q, tail, head, false);
  RbdmkNear::set_cache_reuse(1);
  const auto before = near.cache_reuse_stats();
  equal_output(pass(near, geom, prd, x, q, tail, head, true), reference);
  equal_output(pass(near, geom, prd, x, q, tail, head, true), reference);
#ifndef RBDMK_DISABLE_STEP_CACHES
  if (RbdmkNear::vec_mode() != 0 && !q.empty()) {
    require(near.cache_reuse_stats().leaf_group_builds == before.leaf_group_builds + 2,
            "grouping was not shared within each force invocation");
    const auto warm = near.cache_reuse_stats();
    equal_output(pass(near, geom, prd, x, q, tail, head, true), reference);
    require(near.cache_reuse_stats().head_plan_builds == warm.head_plan_builds,
            "warm head plan rebuilt");
  }
#endif
  // With no explicit invocation, each arbitrary public call must rebuild its
  // groups even when the coordinate pointer matches a previous call.
  equal_output(pass(near, geom, prd, x, q, tail, head, false), reference);
}
int main() {
  RbdmkNear near;
  check_tail(near);    // uninitialised/empty tables
  RbdmkKernels kernels;
  kernels.init(1e-3, 20.0, 2);
  near.init(kernels);
  check_tail(near);
  const int nroot[3] = {4, 4, 4}, pg[3] = {1, 1, 1};
  RbdmkTreeGeom geom;
  geom.init(nroot, 2, pg);
  double prd[3] = {80.0, 80.0, 80.0};
  std::vector<double> x(3 * 67), q(67);
  for (size_t i = 0; i < q.size(); ++i) {
    for (int d = 0; d < 3; ++d) x[3 * i + d] = (0.5 + (double) ((i * 11 + d * 17) % 79));
    q[i] = (i % 3 == 0) ? -0.8476 : 0.4238;
  }
  std::vector<NearMode> head, tail;
  near.head_batch(4, head);
  near.sample_tail(4, 23, 19, tail);
  for (int vec : {0, 1, 2}) {
    RbdmkNear::set_vec_mode(vec);
    paired_pass(near, geom, prd, x, q, tail, head);
    // Same coordinate buffer, deliberately crossing a leaf boundary. No time
    // advancement is involved: run 0/repeated force calls must remain correct.
    x[0] = std::fmod(x[0] + 13.0, prd[0]);
    paired_pass(near, geom, prd, x, q, tail, head);
    // Same mode indices and kappa; only weights/probabilities changed.
    head[0].a0 = std::nextafter(head[0].a0, 1.0);
    head[1].pi_pair *= 1.125;
    head[2].pi_pair = 0.0;
    paired_pass(near, geom, prd, x, q, tail, head);
    std::reverse(head.begin(), head.end());
    paired_pass(near, geom, prd, x, q, tail, head);
    head.push_back(head.front());    // arbitrary repeated mode, changed batch size
    paired_pass(near, geom, prd, x, q, tail, head);
    NearMode mirror = near.half().back();
    for (int d = 0; d < 3; ++d) {
      mirror.m[d] = -mirror.m[d];
      mirror.kappa0[d] = -mirror.kappa0[d];
    }
    head.push_back(mirror);    // factorizable but noncanonical twist-table fallback
    paired_pass(near, geom, prd, x, q, tail, head);
    near.head_batch(4, head);
    paired_pass(near, geom, prd, x, q, {}, head);
    paired_pass(near, geom, prd, x, q, tail, {});
    paired_pass(near, geom, prd, {}, {}, tail, head);
  }
  RbdmkNear::set_vec_mode(2);
  // Rescale changes wavevector and weight identity; probabilities are invariant.
  const double scale = 1.125;
  near.rescale(scale);
  for (double& v : x) v *= scale;
  for (double& v : prd) v *= scale;
  near.head_batch(4, head);
  near.sample_tail(4, 23, 19, tail);
  equal_modes(tail, reference_tail(near, 4, 23, 19));
  paired_pass(near, geom, prd, x, q, tail, head);
  // A different level count, then new near table initialization.
  geom.init(nroot, 1, pg);
  paired_pass(near, geom, prd, x, q, tail, head);
  kernels.init(1e-4, 22.5, 1);
  near.init(kernels);
  check_tail(near);
  near.head_batch(2, head);
  near.sample_tail(2, 17, 29, tail);
  paired_pass(near, geom, prd, x, q, tail, head);
  RbdmkNear copy = near;
  paired_pass(copy, geom, prd, x, q, tail, head);
  RbdmkNear::set_vec_mode(-1);
  RbdmkNear::set_cache_reuse(-1);
  std::puts("PASS: exact tail draws, warm plans, scoped groups, moved coordinates, arbitrary batches, controls, empty atoms, rescale, reinit and copy");
}
