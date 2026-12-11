#include "rbdmk_cheb_proxy.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace LAMMPS_NS;
using Z = std::complex<double>;
struct Result {
  double e = 0, adj = 0, zero = 0, direct = 0;
  std::vector<double> f;
};
Result measure(int p, const std::vector<double>& x, const std::vector<double>& q) {
  const double box[3] = {40., 52., 60.};
  const int root[3] = {2, 2, 2}, proc[3] = {1, 1, 1};
  RbdmkTreeGeom geom;
  geom.init(root, 2, proc);
  const double dk = .031;
  std::vector<NearMode> H, T;
  auto mode = [&](int x, int y, int z, double a, double pi) {
    NearMode m{};
    m.m[0] = x;
    m.m[1] = y;
    m.m[2] = z;
    for (int j = 0; j < 3; ++j)
      m.kappa0[j] = m.m[j] * dk;
    m.a0 = a;
    m.pi_pair = pi;
    return m;
  };
  H = {mode(0, 0, 0, .8, .25), mode(-2, 1, 0, .3, .25), mode(1, 0, 2, .9, .25),
       mode(-1, 2, 1, .4, .25)};
  T = {mode(-1, 0, 3, .7, .15), mode(0, -1, -2, -.2, .3), mode(-1, 0, 3, .7, .15)};
  RbdmkLeafField<float> source[2], incoming[2];
  for (int c = 0; c < 2; ++c) {
    const int count = c ? T.size() : H.size();
    source[c].init(2, count);
    incoming[c].init(2, count);
  }
  std::map<long long, std::vector<int>> groups;
  for (size_t i = 0; i < q.size(); ++i) {
    int loc[3];
    for (int d = 0; d < 3; ++d)
      loc[d] = geom.cell_of(1, d, x[3 * i + d] / box[d]);
    groups[geom.node_id(1, loc[0], loc[1], loc[2])].push_back(i);
  }
  std::vector<int> starts, order;
  std::vector<long long> ids;
  for (auto& e : groups) {
    starts.push_back(order.size());
    ids.push_back(e.first);
    order.insert(order.end(), e.second.begin(), e.second.end());
  }
  starts.push_back(order.size());
  RbdmkChebProxy proxy(p);
  proxy.inject(geom, dk, box, x.data(), q.data(), H, T, ids, starts, order, source[0], source[1]);
  Result res;
  res.f.resize(3 * q.size());
  std::vector<double> pot(q.size()), exact(3 * q.size());
  for (size_t g = 0; g < ids.size(); ++g)
    for (int l = 0; l < 2; ++l)
      for (int c = 0; c < 2; ++c) {
        auto& modes = c ? T : H;
        auto* a = incoming[c].block(ids[g], l);
        auto* src = source[c].find(ids[g], l);
        for (size_t j = 0; j < modes.size(); ++j) {
          const auto& m = modes[j];
          a[j] = std::complex<float>(.13 * (j + 1), -.025 * (int(j) + l + int(g) + 1));
          double w = std::ldexp(m.a0, l) * ((m.m[0] || m.m[1] || m.m[2]) ? 2. : 1.) /
                     (modes.size() * m.pi_pair);
          res.adj += w * std::real(std::conj(Z(src[j])) * Z(a[j]));
          Z coeff = 0.;
          for (int i : groups[ids[g]]) {
            double theta = 0.;
            for (int d = 0; d < 3; ++d)
              theta += x[3 * i + d] * std::ldexp(m.kappa0[d], l);
            Z v(std::cos(theta), std::sin(theta));
            coeff += q[i] * std::conj(v);
            for (int d = 0; d < 3; ++d)
              exact[3 * i + d] += q[i] * w * std::ldexp(m.kappa0[d], l) * std::imag(Z(a[j]) * v);
          }
          if (!c && !j)
            res.zero = std::max(res.zero, std::abs(Z(src[j]) - coeff));
        }
      }
  if (proxy.apply(incoming[0], incoming[1], order, q.data(), pot.data(), res.f.data()) != 0)
    std::abort();
  for (size_t i = 0; i < q.size(); ++i)
    res.e += q[i] * pot[i];
  for (size_t j = 0; j < exact.size(); ++j)
    res.direct = std::max(res.direct, std::abs(res.f[j] - exact[j]));
  return res;
}
int main() {
  // Anisotropic boxes, a coordinate exactly at a Chebyshev node and several partly occupied leaves.
  std::vector<double> x = {1.3,   2.2,  3.1,  4.,   7.2,   8.9,  29.31, 48.15,
                           58.26, 12.4, 23.9, 15.6, 24.83, 7.23, 11.4};
  std::vector<double> q = {.7, -.6, .4, -.8, .3};
  for (int p : {4, 6, 8, 10, 12, 14, 16}) {
    x[0] = 5. * (1. + std::cos(std::acos(-1.) * .5 / p));
    auto base = measure(p, x, q);
    double fd = 0.;
    for (int j = 0; j < int(x.size()); ++j) {
      const double h = .006;
      x[j] += h;
      double plus = measure(p, x, q).adj;
      x[j] -= 2 * h;
      double minus = measure(p, x, q).adj;
      x[j] += h;
      fd = std::max(fd, std::abs(base.f[j] + (plus - minus) / (2 * h)));
    }
    std::printf("p %d charge %.9g adjoint %.9g fd %.9g exact_force %.9g\n", p, base.zero,
                std::abs(base.e - base.adj), fd, base.direct);
    if (!(base.zero < 1e-5 && std::abs(base.e - base.adj) < 2e-5 && fd < 1.5e-3 &&
          (p < 8 || base.direct < 5e-5)))
      return 1;
  }
}
