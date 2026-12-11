// Same-binary reference gate for natural-order head XY-product runs.
// The switch changes only head evaluation; injected fields remain identical.
#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include "rbdmk_treegeom.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace LAMMPS_NS;

static void require(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
static bool same(double a, double b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

// Build the specification's adjacent-XY partition independently of Near's
// cached implementation. Each run retains the original z index at every slot.
static std::vector<RbdmkHeadEvalRun> reference_runs(const std::vector<int>& ix,
                                                   const std::vector<int>& iy) {
  std::vector<RbdmkHeadEvalRun> out;
  for (size_t s = 0; s < ix.size(); ++s) {
    if (!out.empty() && out.back().ix == ix[s] && out.back().iy == iy[s])
      ++out.back().len;
    else
      out.push_back({(int) s, 1, ix[s], iy[s]});
  }
  return out;
}

template<class T> static void kernel_gate() {
  const int ln = sizeof(T) == sizeof(float) ? RBDMK_HEAD_LANES_F : RBDMK_HEAD_LANES;
  std::vector<T> xr(4*ln), xi(4*ln), yr(4*ln), yi(4*ln), zr(4*ln), zi(4*ln);
  for (size_t i = 0; i < xr.size(); ++i) {
    // Exact binary fractions include negative and zero entries. They probe
    // accumulator cancellation without argument-reduction differences.
    xr[i] = T(int(i%19)-9)/T(16); xi[i] = T(int(i%17)-8)/T(16);
    yr[i] = T(int(i%13)-6)/T(8); yi[i] = T(int(i%11)-5)/T(8);
    zr[i] = T(int(i%7)-3)/T(4); zi[i] = T(int(i%5)-2)/T(4);
  }
  for (int empty = 0; empty <= 1; ++empty) {
    // Disjoint repeats of XY, repeated/reversed/holey z, and single-slot runs.
    std::vector<int> ix = {0,0,0,1,1,2,0,0,3}, iy = {1,1,1,2,2,0,1,1,3};
    std::vector<int> iz = {3,1,1,0,3,2,0,2,3};
    if (empty) { ix.clear(); iy.clear(); iz.clear(); }
    const int ph = (int) ix.size();
    const auto runs = reference_runs(ix, iy);
    std::vector<T> awr(ph), awi(ph), kx(ph), ky(ph), kz(ph);
    for (int s = 0; s < ph; ++s) {
      awr[s] = T(s-3)/T(16); awi[s] = T(3-s)/T(8);
      kx[s] = T(s%3)/T(4); ky[s] = -T(s%4)/T(8); kz[s] = T(s-4)/T(8);
    }
    std::vector<T> old(4*ln), next(4*ln);
    rbdmk_head_eval_chunk_scalar(ph, ix.data(), iy.data(), iz.data(),
        xr.data(), xi.data(), yr.data(), yi.data(), zr.data(), zi.data(),
        awr.data(), awi.data(), kx.data(), ky.data(), kz.data(),
        old.data(), old.data()+ln, old.data()+2*ln, old.data()+3*ln);
    rbdmk_head_eval_runs_scalar((int) runs.size(), runs.data(), iz.data(),
        xr.data(), xi.data(), yr.data(), yi.data(), zr.data(), zi.data(),
        awr.data(), awi.data(), kx.data(), ky.data(), kz.data(),
        next.data(), next.data()+ln, next.data()+2*ln, next.data()+3*ln);
    require(std::memcmp(old.data(), next.data(), old.size()*sizeof(T)) == 0,
            "portable direct kernel/order gate");
#ifdef RBDMK_HAVE_AVX512_TARGET
    if (rbdmk_avx512_supported()) {
      rbdmk_head_eval_chunk_avx512(ph, ix.data(), iy.data(), iz.data(),
          xr.data(), xi.data(), yr.data(), yi.data(), zr.data(), zi.data(),
          awr.data(), awi.data(), kx.data(), ky.data(), kz.data(),
          old.data(), old.data()+ln, old.data()+2*ln, old.data()+3*ln);
      rbdmk_head_eval_runs_avx512((int) runs.size(), runs.data(), iz.data(),
          xr.data(), xi.data(), yr.data(), yi.data(), zr.data(), zi.data(),
          awr.data(), awi.data(), kx.data(), ky.data(), kz.data(),
          next.data(), next.data()+ln, next.data()+2*ln, next.data()+3*ln);
      require(std::memcmp(old.data(), next.data(), old.size()*sizeof(T)) == 0,
              "AVX512 direct kernel/order gate");
    }
#endif
  }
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
                        const std::vector<NearMode>& tail, const std::vector<NearMode>& head,
                        bool scope) {
  RbdmkNear::set_head_run_eval(0);
  const auto disabled = near.cache_reuse_stats();
  const Output reference = pass(near, geom, prd, x, q, tail, head, scope);
  require(near.cache_reuse_stats().head_run_eval_calls == disabled.head_run_eval_calls,
          "disabled run evaluator executed");
  RbdmkNear::set_head_run_eval(1);
  const auto before = near.cache_reuse_stats();
  equal_output(pass(near, geom, prd, x, q, tail, head, scope), reference);
  const auto warm = near.cache_reuse_stats();
  const bool expected = RbdmkNear::vec_mode() != 0 && !q.empty() && !head.empty();
  require((warm.head_run_eval_calls > before.head_run_eval_calls) == expected,
          "run evaluator execution counter");
  equal_output(pass(near, geom, prd, x, q, tail, head, scope), reference);
  require(near.cache_reuse_stats().head_run_plan_builds == warm.head_run_plan_builds,
          "unchanged head run plan rebuilt");
  // Toggle back after a warmed plan; it must still execute the old kernel.
  RbdmkNear::set_head_run_eval(0);
  const auto toggled = near.cache_reuse_stats();
  equal_output(pass(near, geom, prd, x, q, tail, head, scope), reference);
  require(near.cache_reuse_stats().head_run_eval_calls == toggled.head_run_eval_calls,
          "warm disabled run evaluator executed");
}

int main() {
  RbdmkNear::set_head_run_eval(0);
  require(RbdmkNear::head_run_eval() == 0, "runtime off override");
  RbdmkNear::set_head_run_eval(1);
  require(RbdmkNear::head_run_eval() == 1, "runtime on override");
  kernel_gate<float>(); kernel_gate<double>();
  RbdmkKernels kernels;
  kernels.init(1e-3, 20.0, 2);
  RbdmkNear near; near.init(kernels);
  const int nroot[3] = {4,4,4}, pg[3] = {1,1,1};
  RbdmkTreeGeom geom; geom.init(nroot, 2, pg);
  double prd[3] = {80,80,80};
  std::vector<double> x(3*67), q(67);
  for (size_t i = 0; i < q.size(); ++i) {
    // Many atoms occupy one leaf, producing both full and short SIMD chunks;
    // others occupy disjoint leaves, leaving most grid cells empty.
    for (int d = 0; d < 3; ++d)
      x[3*i+d] = i < 35 ? 0.25 + double((i*3+d*7)%9) : 0.5 + double((i*11+d*17)%79);
    q[i] = i%3 == 0 ? -0.8476 : 0.4238;
  }
  std::vector<NearMode> head, tail;
  for (int vec : {0,1,2}) for (int reuse : {0,1}) {
    RbdmkNear::set_vec_mode(vec); RbdmkNear::set_cache_reuse(reuse);
    near.head_batch(6, head); near.sample_tail(6, 23, 19, tail);
    paired_pass(near, geom, prd, x, q, tail, head, true);
    paired_pass(near, geom, prd, x, q, tail, head, false);
    // Same storage moves between force invocations, with no timestep key.
    x[0] = std::fmod(x[0]+33.0, prd[0]);
    paired_pass(near, geom, prd, x, q, tail, head, true);
    x[1] = std::fmod(x[1]+23.0, prd[1]);
    paired_pass(near, geom, prd, x, q, tail, head, false);
    require(head.size() >= 3, "head fixture too small");
    head[0].a0 = std::nextafter(head[0].a0, 1.0);
    head[1].pi_pair *= 1.125; head[2].pi_pair = 0.0;
    paired_pass(near, geom, prd, x, q, tail, head, true);
    std::reverse(head.begin(), head.end());
    paired_pass(near, geom, prd, x, q, tail, head, true);
    head.erase(head.begin()+1); head.push_back(head.front());
    paired_pass(near, geom, prd, x, q, tail, head, true);
    NearMode mirror = near.half().back();
    for (int d=0; d<3; ++d) { mirror.m[d] = -mirror.m[d]; mirror.kappa0[d] = -mirror.kappa0[d]; }
    head.push_back(mirror);
    paired_pass(near, geom, prd, x, q, tail, head, true);
    near.head_batch(4, head);
    paired_pass(near, geom, prd, x, q, {}, head, true);
    paired_pass(near, geom, prd, x, q, tail, {}, true);
    paired_pass(near, geom, prd, x, q, {}, {}, true);
    paired_pass(near, geom, prd, {}, {}, tail, head, true);
    // An arbitrary evaluator call observes changed contents in the same x/q
    // buffers, rather than treating a previous scoped grouping as still valid.
    x[2] = std::fmod(x[2]+43.0, prd[2]); q[0] *= -1;
    paired_pass(near, geom, prd, x, q, tail, head, false);
  }
  RbdmkNear::set_vec_mode(2); RbdmkNear::set_cache_reuse(1);
  near.rescale(1.125);
  for (double& v : x) v *= 1.125;
  for (double& v : prd) v *= 1.125;
  near.head_batch(6, head); near.sample_tail(6, 23, 19, tail);
  paired_pass(near, geom, prd, x, q, tail, head, true);
  geom.init(nroot, 1, pg);
  paired_pass(near, geom, prd, x, q, tail, head, true);
  kernels.init(1e-4, 22.5, 1); near.init(kernels);
  near.head_batch(4, head); near.sample_tail(4, 17, 29, tail);
  paired_pass(near, geom, prd, x, q, tail, head, true);
  RbdmkNear copy = near;
  paired_pass(copy, geom, prd, x, q, tail, head, true);
  RbdmkNear::set_vec_mode(-1); RbdmkNear::set_cache_reuse(-1);
  RbdmkNear::set_head_run_eval(-1);
  std::puts("PASS: direct float/double order, inject/eval, vec 0/1/2, controls, moved buffers, scope end, arbitrary head batches, empty atoms/channels, rescale, geometry, reinit and copy");
}
