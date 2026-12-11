#include "rbdmk_leaf_eval.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

using namespace LAMMPS_NS;
using Mode = std::array<int, 3>;

// Direct double-precision complex series for potential and its negative gradient.
static std::array<double, 4> reference(const std::vector<Mode>& modes,
                                       const std::vector<double>& ar, const std::vector<double>& ai,
                                       double scale, const double* pos) {
  std::array<double, 4> out{};
  for (size_t s = 0; s < modes.size(); ++s) {
    const auto& m = modes[s];
    const double theta = scale * (m[0] * pos[0] + m[1] * pos[1] + m[2] * pos[2]);
    const double cs = std::cos(theta), sn = std::sin(theta), im = ar[s] * sn + ai[s] * cs;
    out[0] += ar[s] * cs - ai[s] * sn;
    for (int k = 0; k < 3; ++k)
      out[1 + k] += scale * m[k] * im;
  }
  return out;
}

int main() {
  std::mt19937 gen(410140);
  std::uniform_real_distribution<double> dist(-1., 1.);
  const int lo[3] = {-3, -4, -5}, hi[3] = {2, 3, 2}, hlo[3] = {-1, -2, -4};
  const std::vector<Mode> head = {{0, 0, 0},   {0, 0, 1},   {0, 0, -1}, {0, 0, 1},
                                  {1, -1, -4}, {1, -1, -2}, {1, -1, 0}, {-1, 2, -1},
                                  {-1, 2, 2},  {1, -1, -4}, {1, -1, 1}};
  const std::vector<Mode> tail = {{-3, 3, 0}, {2, -4, -5}, {-3, 3, 0}, {0, 0, 0}, {1, -2, 2}};
  std::vector<int> iz;
  std::vector<RbdmkHeadEvalRun> runs;
  for (size_t s = 0; s < head.size(); ++s) {
    iz.push_back(head[s][2] - hlo[2]);
    if (!s || head[s][0] != head[s - 1][0] || head[s][1] != head[s - 1][1])
      runs.push_back({int(s), 0, head[s][0] - hlo[0], head[s][1] - hlo[1]});
    ++runs.back().len;
  }
  std::vector<Mode> slots;
  for (auto m : tail) {
    for (int k = 0; k < 3; ++k)
      m[k] -= lo[k];
    slots.push_back(m);
  }
  double worst_h = 0, worst_t = 0;
  int cases = 0;
  for (int width : {16, 32, 64, 96, 160}) {
    for (int n : {1, 7, 16, 17, 31, 32, 61, 95, 160}) {
      if (n > width)
        continue;
      LeafEvalPhases phase(width, lo, hi);
      LeafEvalPanel panel(width, 4, runs.size(), 5);
      std::vector<double> pos(3 * (n + 5));
      for (auto& v : pos)
        v = 320 * dist(gen);
      std::vector<int> order(n + 5);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), gen);
      for (int level = 0; level < 5; ++level) {
        const double base = .0487, scale = std::ldexp(base, level);
        phase.fill(level, base, pos.data(), order.data(), n);
        std::vector<float> ar(head.size()), ai(head.size()), kx(head.size()), ky(head.size());
        for (size_t s = 0; s < head.size(); ++s) {
          ar[s] = float(dist(gen));
          ai[s] = float(dist(gen));
          kx[s] = float(scale * head[s][0]);
          ky[s] = float(scale * head[s][1]);
        }
        std::vector<double> hr(ar.begin(), ar.end()), hi_im(ai.begin(), ai.end());
        std::vector<double> tr(tail.size()), ti(tail.size()), tx(tail.size()), ty(tail.size()),
            tz(tail.size());
        for (size_t s = 0; s < tail.size(); ++s) {
          tr[s] = dist(gen);
          ti[s] = dist(gen);
          tx[s] = scale * tail[s][0];
          ty[s] = scale * tail[s][1];
          tz[s] = scale * tail[s][2];
        }
        panel.pack(level, runs.size(), runs.data(), iz.data(), hlo[2], ar.data(), ai.data());
        std::vector<float> hout(4 * width);
        std::vector<double> tout(4 * width);
        leaf_eval_tail(phase, n, slots, tr.data(), ti.data(), tx.data(), ty.data(), tz.data(),
                       tout.data());
        {
          panel.head(level, phase, n, scale, runs.size(), runs.data(), hlo, kx.data(), ky.data(),
                     hout.data());
          double err[2][4]{}, norm[2][4]{};
          for (int i = 0; i < n; ++i) {
            const double* x = pos.data() + 3 * order[i];
            const auto h = reference(head, hr, hi_im, scale, x),
                       t = reference(tail, tr, ti, scale, x);
            for (int k = 0; k < 4; ++k) {
              err[0][k] += std::pow(hout[k * width + i] - h[k], 2);
              norm[0][k] += h[k] * h[k];
              err[1][k] += std::pow(tout[k * width + i] - t[k], 2);
              norm[1][k] += t[k] * t[k];
            }
          }
          for (int k = 0; k < 4; ++k) {
            const double h = std::sqrt(err[0][k] / std::max(1., norm[0][k]));
            const double t = std::sqrt(err[1][k] / std::max(1., norm[1][k]));
            if (!std::isfinite(h) || !std::isfinite(t) || h > 4e-6 || t > 4e-6) {
              std::fprintf(stderr, "width %d n %d level %d component %d errors %.8g %.8g\n", width,
                           n, level, k, h, t);
              return 1;
            }
            worst_h = std::max(worst_h, h);
            worst_t = std::max(worst_t, t);
          }
          ++cases;
        }
      }
    }
  }
  std::printf("PASS %d comparisons of potential and three force components, max normalized RMS "
              "head %.8g tail %.8g\n",
              cases, worst_h, worst_t);
}
