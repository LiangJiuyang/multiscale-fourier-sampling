#include "rbdmk_leaf_batch.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
using namespace LAMMPS_NS;

int main() {
  std::mt19937 gen(99813);
  std::uniform_real_distribution<double> pick(-1., 1.);
  const int lo[3] = {-2, -3, -1}, hi[3] = {3, 2, 2};
  const int tlo[3] = {-4, -3, -4}, thi[3] = {3, 5, 2};
  const int nx = 6, ny = 6, nz = 4;
  const double spacing = .047;
  std::vector<RbdmkModeRun> runs;
  std::vector<std::array<int, 3>> wave, twave;
  for (int x = 0; x < nx; ++x)
    for (auto span : std::vector<std::pair<int, int>>{{0, 7}, {12, 11}}) {
      RbdmkModeRun r;
      r.ix = x;
      r.s0 = wave.size();
      r.jyz = span.first;
      r.len = span.second;
      runs.push_back(r);
      for (int j = 0; j < r.len; ++j) {
        const int y = (r.jyz + j) / nz, z = (r.jyz + j) % nz;
        wave.push_back({x + lo[0], y + lo[1], z + lo[2]});
      }
    }
  twave = {{{0, 0, 0}}, {{-4, 5, 2}}, {{0, -2, -4}}, {{2, 0, 1}}, {{-4, 5, 2}}, {{-3, 1, 0}}};
  int ncases = 0;
  double worst = 0, wtail = 0;
  for (int n : {1, 15, 16, 17, 31, 32, 65, 129, 258}) {
    const int levels = 5, first = 3;
    std::vector<int> order(n + first);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), gen);
    std::vector<double> pos(order.size() * 3), q(order.size());
    for (auto& v : pos) v = 320 * pick(gen);
    for (auto& v : q) v = pick(gen);
    auto reference = [&](auto& modes) {
      std::vector<std::complex<double>> ref(levels * modes.size());
      for (int l = 0; l < levels; ++l)
        for (size_t m = 0; m < modes.size(); ++m)
          for (int a = first; a < first + n; ++a) {
            const int i = order[a];
            const auto& w = modes[m];
            const double phase =
                -std::ldexp(spacing, l) *
                (w[0] * pos[3 * i] + w[1] * pos[3 * i + 1] + w[2] * pos[3 * i + 2]);
            ref[l * modes.size() + m] +=
                q[i] * std::complex<double>(std::cos(phase), std::sin(phase));
          }
      return ref;
    };
    const auto ref = reference(wave), tref = reference(twave);
    auto error = [&](auto& re, auto& im, auto& reference) {
      double diff = 0, norm = 0;
      for (size_t j = 0; j < re.size(); ++j) {
        diff += std::norm(reference[j] - std::complex<double>(re[j], im[j]));
        norm += std::norm(reference[j]);
      }
      return std::sqrt(diff / norm);
    };
    {
      LeafBatchScratch scratch;
      std::vector<float> real(ref.size()), imag(ref.size()), tr(tref.size()), ti(tref.size());
      LeafTailPanel tail{tlo, thi, {}, tr.data(), ti.data()};
      for (auto v : twave) tail.slots.push_back({{v[0] - tlo[0], v[1] - tlo[1], v[2] - tlo[2]}});
      for (int fuse = 0; fuse < 2; ++fuse) {
        leaf_batched_head(scratch, first, first + n, order.data(), pos.data(), q.data(), lo, hi,
                          spacing, levels, runs, wave.size(), real.data(), imag.data(),
                          fuse ? &tail : nullptr);
        double e = error(real, imag, ref);
        if (!std::isfinite(e) || e > 3e-6) return 2;
        worst = std::max(worst, e);
        if (fuse) {
          double t = error(tr, ti, tref);
          if (!std::isfinite(t) || t > 3e-6) return 3;
          wtail = std::max(wtail, t);
        }
        ++ncases;
      }
    }
  }
  std::printf("PASS %d direct-complex-FP64 checks, head max relRMS %.8g, tail %.8g\n", ncases,
              worst, wtail);
}
