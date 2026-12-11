// Rank-local Chebyshev equivalent charges for the sampled tree leaf operators.
#ifndef LMP_RBDMK_CHEB_PROXY_H
#define LMP_RBDMK_CHEB_PROXY_H
#include "rbdmk_near.h"
#if defined(RBDMK_LEAF_BLAS) && !defined(RBDMK_HEAD_FP64_ORACLE) &&                                \
    !defined(RBDMK_TREE_EVAL_AUDIT) && !defined(RBDMK_TREE_EVAL_RED_DOUBLE) &&                     \
    !defined(RBDMK_RED_TREECOMM_PARTICLE)
#define RBDMK_HAS_LEAF_PROXY
#include <cblas.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
namespace LAMMPS_NS {
class RbdmkChebProxy {
  using C = std::complex<float>;
  struct ChannelMode {
    std::array<int, 3> m;
    int xy;
    double w;
  };
  struct Leaf {
    long long id;
    int start, count, stride;
    size_t offset;
    std::array<int, 3> cell;
  };
  struct Level {
    std::vector<float> x, y, z, rotation;
  };
  int p, levels = 0, width = 0, nh = 0, radius = 0;
  std::array<double, 3> cellsize{};
  std::vector<double> nodes, bary;
  std::array<double,8> inv_product{};
  std::vector<ChannelMode> modes;
  std::vector<std::array<int, 2>> pairs;
  std::vector<Leaf> leaves;
  std::vector<long long> rotation_ids;
  std::vector<std::array<int, 3>> rotation_head;
  std::array<double, 3> rotation_box{};
  std::array<int, 3> rotation_dims{};
  double rotation_spacing = 0;
  int rotation_levels = -1;
  std::vector<int> xstarts;
  std::vector<float> xproject;
  std::vector<Level> tables;
  std::vector<float> axes, grid, intermediate, xy, zbuf, work, field, output;
  std::unique_ptr<RbdmkChebProxy> child;
  std::vector<int> child_order;
  std::vector<size_t> offsets;
  std::vector<float> midz, midxy, blockxy;
  static int pad(int n) { return (n + 15) / 16 * 16; }
  void cardinal(double u, double invhalf, float* w, float* dw, int stride) const {
    double ratio[16], inv[16], sum = 0, weighted = 0;
    for (int j = 0; j < p; ++j) {
      const double d = u - nodes[j];
      if (std::abs(d) < 1e-7) {
        // Product rule is well-conditioned at a node; avoid a nearly singular barycentric quotient.
        for (int a = 0; a < p; ++a) {
          double v = 1, der = 0;
          for (int k = 0; k < p; ++k)
            if (k != a) {
              const double h = 1. / (nodes[a] - nodes[k]), f = (u - nodes[k]) * h;
              der = der * f + v * h;
              v *= f;
            }
          w[a * stride] = float(v);
          dw[a * stride] = float(invhalf * der);
        }
        return;
      }
      inv[j] = 1. / d;
      ratio[j] = bary[j] * inv[j];
      sum += ratio[j];
      weighted += ratio[j] * inv[j];
    }
    weighted /= sum;
    for (int j = 0; j < p; ++j) {
      const double v = ratio[j] / sum;
      w[j * stride] = float(v);
      dw[j * stride] = float(invhalf * v * (weighted - inv[j]));
    }
  }
#ifdef RBDMK_HAVE_AVX512_TARGET
  RBDMK_TGT_AVX512 void cardinal_lanes(const int* order, const double* x, int d, int cell, int n,
                                       float* w, float* dw, int stride) const {
    const double invhalf = 2. / cellsize[d];
    const __m512d one = _mm512_set1_pd(1.);
    for (int a = 0; a < n; a += 8) {
      const __mmask8 live = static_cast<__mmask8>((1u << std::min(8, n - a)) - 1u);
      const auto id = _mm512_cvtepi32_epi64(_mm256_maskz_loadu_epi32(live, order + a));
      const auto idx =
          _mm512_add_epi64(_mm512_add_epi64(id, _mm512_slli_epi64(id, 1)), _mm512_set1_epi64(d));
      const auto pos = _mm512_mask_i64gather_pd(_mm512_setzero_pd(), live, idx, x, 8);
      const auto u = _mm512_fmadd_pd(pos, _mm512_set1_pd(invhalf), _mm512_set1_pd(-2. * cell - 1.));
      if (p == 8) {
        // Products on either side of a node evaluate the Lagrange cardinal
        // and its derivative even when a particle is exactly at that node.
        __m512d before[8], derivative[8], factor[8];
        before[0]=one;
        derivative[0]=_mm512_setzero_pd();
        for (int j=0;j<8;++j) {
          factor[j]=_mm512_sub_pd(u,_mm512_set1_pd(nodes[j]));
          if (j<7) {
            derivative[j+1]=_mm512_fmadd_pd(derivative[j],factor[j],before[j]);
            before[j+1]=_mm512_mul_pd(before[j],factor[j]);
          }
        }
        __m512d suffix=one,dsuffix=_mm512_setzero_pd();
        for (int j=7;j>=0;--j) {
          const __m512d scale=_mm512_set1_pd(inv_product[j]);
          const __m512d val=_mm512_mul_pd(scale,_mm512_mul_pd(before[j],suffix));
          const __m512d der=_mm512_fmadd_pd(derivative[j],suffix,_mm512_mul_pd(before[j],dsuffix));
          _mm256_mask_storeu_ps(w+j*stride+a,live,_mm512_cvtpd_ps(val));
          _mm256_mask_storeu_ps(dw+j*stride+a,live,_mm512_cvtpd_ps(_mm512_mul_pd(der,_mm512_set1_pd(inv_product[j]*invhalf))));
          dsuffix=_mm512_fmadd_pd(dsuffix,factor[j],suffix);
          suffix=_mm512_mul_pd(suffix,factor[j]);
        }
        continue;
      }
      __m512d inv[16], ratio[16], sum = _mm512_setzero_pd(), weighted = sum;
      __mmask8 exact = 0;
      for (int j = 0; j < p; ++j) {
        const auto delta = _mm512_sub_pd(u, _mm512_set1_pd(nodes[j]));
        const auto close =
            _mm512_cmp_pd_mask(_mm512_abs_pd(delta), _mm512_set1_pd(1e-7), _CMP_LT_OQ);
        exact |= close;
        inv[j] = _mm512_div_pd(one, _mm512_mask_mov_pd(delta, close, one));
        ratio[j] = _mm512_mul_pd(_mm512_set1_pd(bary[j]), inv[j]);
        sum = _mm512_add_pd(sum, ratio[j]);
        weighted = _mm512_fmadd_pd(ratio[j], inv[j], weighted);
      }
      const auto regular = static_cast<__mmask8>(live & ~exact);
      const auto norm = _mm512_maskz_div_pd(regular, one, sum);
      weighted = _mm512_mul_pd(weighted, norm);
      for (int j = 0; j < p; ++j) {
        const auto v = _mm512_mul_pd(ratio[j], norm);
        const auto dv = _mm512_mul_pd(_mm512_set1_pd(invhalf),
                                      _mm512_mul_pd(v, _mm512_sub_pd(weighted, inv[j])));
        _mm256_mask_storeu_ps(w + j * stride + a, regular, _mm512_cvtpd_ps(v));
        _mm256_mask_storeu_ps(dw + j * stride + a, regular, _mm512_cvtpd_ps(dv));
      }
      if (exact & live) {
        alignas(64) double values[8];
        _mm512_store_pd(values, u);
        for (int k = 0; k < 8; ++k)
          if ((exact & live) & (1 << k))
            cardinal(values[k], invhalf, w + a + k, dw + a + k, stride);
      }
    }
  }
#endif
#ifdef RBDMK_HAVE_AVX512_TARGET
  // The box dimension is padded to 16: keep each complex accumulator in
  // registers across the entire z contraction instead of spilling by plane.
  RBDMK_TGT_AVX512 void contract_z(const float* z,const float* v) {
    for (int g=0;g<width;g+=16) {
      __m512 re=_mm512_setzero_ps(),im=_mm512_setzero_ps();
      for (int k=0;k<p;++k) {
        const __m512 x=_mm512_loadu_ps(v+k*width+g), y=_mm512_loadu_ps(v+(p+k)*width+g);
        const __m512 a=_mm512_set1_ps(z[k]), b=_mm512_set1_ps(z[p+k]);
        re=_mm512_add_ps(re,_mm512_fmsub_ps(x,a,_mm512_mul_ps(y,b)));
        im=_mm512_add_ps(im,_mm512_fmadd_ps(x,b,_mm512_mul_ps(y,a)));
      }
      _mm512_storeu_ps(field.data()+g,re);
      _mm512_storeu_ps(field.data()+width+g,im);
    }
  }
#endif
  void plan(const RbdmkTreeGeom& geom, double spacing, const double* prd,
            const std::vector<NearMode>& head, const std::vector<NearMode>& tail,
            const std::vector<long long>& ids, const std::vector<int>& starts) {
    levels = geom.nlev();
    nh = int(head.size());
    width = pad(int(ids.size()));
    // The sampled tail may repeat a wavevector. Share its xy transform row
    // but keep separate output slots, weights and contributions for each draw.
    std::map<std::array<int, 2>, int> index;
    for (const auto* batch : {&head, &tail})
      for (const auto& mode : *batch) {
        const auto& m = mode.m;
        const std::array<int, 2> key = {m[0], m[1]};
        auto it = index.emplace(key, int(pairs.size()));
        if (it.second)
          pairs.push_back(key);
        const bool zero = !m[0] && !m[1] && !m[2];
        const double w =
            mode.pi_pair > 0 ? mode.a0 * (zero ? 1. : 2.) / (batch->size() * mode.pi_pair) : 0.;
        modes.push_back({{m[0], m[1], m[2]}, it.first->second, w});
        for (int k = 0; k < 3; ++k)
          radius = std::max(radius, std::abs(m[k]));
      }
    // Group all y frequencies of each x frequency into consecutive BLAS rows.
    // The outer tree still sees the sampled modes in their original order.
    std::sort(pairs.begin(), pairs.end());
    xstarts.clear();
    for (size_t j = 0; j < pairs.size(); ++j) {
      index[pairs[j]] = int(j);
      if (!j || pairs[j][0] != pairs[j - 1][0]) xstarts.push_back(int(j));
    }
    xstarts.push_back(int(pairs.size()));
    for (auto &mode : modes) mode.xy = index.at({mode.m[0], mode.m[1]});
    xproject.resize(2 * (xstarts.size() - 1) * p * p * width);
    const int lv = geom.near_leaf_level();
    for (int k = 0; k < 3; ++k)
      cellsize[k] = prd[k] / geom.ncell(lv, k);
    std::array<int, 3> dims{};
    for (int d = 0; d < 3; ++d) dims[d] = geom.ncell(lv, d);
    const std::array<double, 3> box_now{prd[0], prd[1], prd[2]};
    const bool reuse_head = rotation_levels == levels && rotation_spacing == spacing &&
        rotation_box == box_now && rotation_dims == dims && rotation_ids == ids &&
        rotation_head.size() == head.size() &&
        std::equal(rotation_head.begin(), rotation_head.end(), modes.begin(),
                   [](const auto &old, const auto &m) {
                     return old == m.m;
                   });
    if (!reuse_head) {
      rotation_levels = levels;
      rotation_spacing = spacing;
      rotation_box = box_now;
      rotation_dims = dims;
      rotation_ids = ids;
      rotation_head.resize(head.size());
      for (size_t i = 0; i < head.size(); ++i) rotation_head[i] = modes[i].m;
    }
    size_t off = 0;
    for (size_t g = 0; g < ids.size(); ++g) {
      const int n = starts[g + 1] - starts[g];
      Leaf leaf{ids[g], starts[g], n, pad(n), off, {}};
      geom.node_coords(lv, ids[g], leaf.cell.data());
      leaves.push_back(leaf);
      off += 6 * size_t(p) * leaf.stride;
    }
    axes.resize(off);
    grid.assign(size_t(p) * p * p * width, 0.f);
    // Layout is [xy Fourier pair, z proxy node, leaf]; leaves are the
    // contiguous BLAS dimension. The centre phase restores absolute coordinates.
    intermediate.resize(2 * pairs.size() * p * width);
    tables.resize(levels);
    for (int l = 0; l < levels; ++l) {
      const double scale = std::ldexp(spacing, l);
      const int extent = 2 * radius + 1;
      std::vector<C> local[3], center[3];
      for (int d = 0; d < 3; ++d) {
        const int cells = geom.ncell(lv, d);
        local[d].resize(extent * p);
        center[d].resize(extent * cells);
        for (int m = -radius; m <= radius; ++m) {
          const double wave = scale * m * cellsize[d];
          for (int j = 0; j < p; ++j) {
            const double t = .5 * wave * nodes[j];
            local[d][(m + radius) * p + j] = C(std::cos(t), std::sin(t));
          }
          for (int j = 0; j < cells; ++j) {
            const double t = wave * (j + .5);
            center[d][(m + radius) * cells + j] = C(std::cos(t), std::sin(t));
          }
        }
      }
      auto& t = tables[l];
      t.x.resize(2 * (xstarts.size() - 1) * p);
      t.y.resize(4 * pairs.size() * p);
      t.z.resize(size_t(extent) * 2 * p);
      t.rotation.resize(2 * modes.size() * width);
      for (size_t group = 0; group + 1 < xstarts.size(); ++group) {
        const int mx = pairs[xstarts[group]][0];
        for (int j = 0; j < p; ++j) {
          const C vx = local[0][(mx + radius) * p + j];
          t.x[(2 * group) * p + j] = vx.real();
          t.x[(2 * group + 1) * p + j] = vx.imag();
        }
        for (int h = xstarts[group]; h < xstarts[group + 1]; ++h)
          for (int j = 0; j < p; ++j) {
            const C vy = local[1][(pairs[h][1] + radius) * p + j];
            float *row = t.y.data() + 4 * size_t(h) * p;
            row[j] = vy.real();
            row[p + j] = -vy.imag();
            row[2 * p + j] = vy.imag();
            row[3 * p + j] = vy.real();
          }
      }
      for (int m = 0; m < extent; ++m)
        for (int z = 0; z < p; ++z) {
          const C v = local[2][m * p + z];
          t.z[2 * m * p + z] = v.real();
          t.z[(2 * m + 1) * p + z] = v.imag();
        }
      for (size_t s = reuse_head ? head.size() : 0; s < modes.size(); ++s) {
        const auto& m = modes[s].m;
        for (size_t g = 0; g < leaves.size(); ++g) {
          C v(1, 0);
          for (int d = 0; d < 3; ++d)
            v *= center[d][(m[d] + radius) * geom.ncell(lv, d) + leaves[g].cell[d]];
          t.rotation[(2 * s) * width + g] = v.real();
          t.rotation[(2 * s + 1) * width + g] = v.imag();
        }
      }
    }
  }
  // Charge anterpolation on eight child boxes, followed by the tensor product
  // of three child-to-parent Chebyshev interpolation matrices. The downward
  // map is the exact transpose of the upward map.
  void make_children(const std::vector<int>& order, const double* x) {
    const int c = child->p;
    child->leaves.clear();
    child->offsets.clear();
    child_order.clear();
    for (int d = 0; d < 3; ++d)
      child->cellsize[d] = .5 * cellsize[d];
    size_t off = 0;
    std::array<std::vector<int>, 8> bins;
    for (size_t g = 0; g < leaves.size(); ++g) {
      const auto& leaf = leaves[g];
      for (auto& v : bins)
        v.clear();
      for (int j = 0; j < leaf.count; ++j) {
        const int i = order[leaf.start + j];
        int oct = 0;
        for (int d = 0; d < 3; ++d)
          oct = 2 * oct + int(x[3 * size_t(i) + d] >= (leaf.cell[d] + .5) * cellsize[d]);
        bins[oct].push_back(i);
      }
      for (int oct = 0; oct < 8; ++oct) {
        if (bins[oct].empty())
          continue;
        const int n = int(bins[oct].size());
        Leaf sub{leaf.id, int(child_order.size()), n, pad(n), off, {}};
        for (int d = 0; d < 3; ++d)
          sub.cell[d] = 2 * leaf.cell[d] + ((oct >> (2 - d)) & 1);
        child->leaves.push_back(sub);
        child->offsets.push_back(size_t(oct) * c * c * c * width + g);
        child_order.insert(child_order.end(), bins[oct].begin(), bins[oct].end());
        off += 6 * size_t(c) * sub.stride;
      }
    }
    child->axes.resize(off);
    child->width = width;
    child->grid.assign(8 * size_t(c) * c * c * width, 0.f);
  }
  void transfer(bool upward) {
    const int c = child->p, b = width;

    std::vector<float> linear(2 * p * c), value(p), deriv(p);
    for (int side = 0; side < 2; ++side)
      for (int j = 0; j < c; ++j) {
        cardinal(.5 * (child->nodes[j] + 2 * side - 1.), 1., value.data(), deriv.data(), 1);
        for (int i = 0; i < p; ++i)
          linear[(side * p + i) * c + j] = value[i];
      }
    // Factor the child-to-parent map into the three one-dimensional matrices.
    // Each scratch plane is contiguous in box index; the return map uses
    // the same transforms in reverse order with transposed matrices.
    const int yy = c * p * p * b, zz = c * c * p * b;
    auto &after_z = midz;
    auto &after_y = midxy;
    auto &zgrid = blockxy;
    after_z.resize(zz);
    after_y.resize(yy);
    zgrid.resize(zz);
    const auto interp = [&](int side) {
      return linear.data() + side * p * c;
    };
    for (int sx = 0; sx < 2; ++sx) {
      if (upward)
        std::fill(after_y.begin(), after_y.end(), 0.f);
      else
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, c, p * p * b, p, 1.f, interp(sx), c,
                    grid.data(), p * p * b, 0.f, after_y.data(), p * p * b);
      for (int sy = 0; sy < 2; ++sy) {
        if (upward) {
          for (int sz = 0; sz < 2; ++sz) {
            const float *src = child->grid.data() + size_t((sx * 2 + sy) * 2 + sz) * c * c * c * b;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, p, c * c * b, c, 1.f, interp(sz),
                        c, src, c * c * b, float(sz), zgrid.data(), c * c * b);
          }
          for (int z = 0; z < p; ++z)
            for (int j = 0; j < c * c; ++j)
              std::copy_n(zgrid.data() + (z * c * c + j) * b, b, after_z.data() + (j * p + z) * b);
        }
        for (int x = 0; x < c; ++x) {
          float *yz = after_y.data() + size_t(x) * p * p * b;
          float *cz = after_z.data() + size_t(x) * c * p * b;
          if (upward)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, p, p * b, c, 1.f, interp(sy), c,
                        cz, p * b, 1.f, yz, p * b);
          else
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, c, p * b, p, 1.f, interp(sy), c,
                        yz, p * b, 0.f, cz, p * b);
        }
        if (!upward) {
          for (int z = 0; z < p; ++z)
            for (int j = 0; j < c * c; ++j)
              std::copy_n(after_z.data() + (j * p + z) * b, b, zgrid.data() + (z * c * c + j) * b);
          for (int sz = 0; sz < 2; ++sz) {
            float *dest = child->grid.data() + size_t((sx * 2 + sy) * 2 + sz) * c * c * c * b;
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, c, c * c * b, p, 1.f, interp(sz),
                        c, zgrid.data(), c * c * b, 0.f, dest, c * c * b);
          }
        }
      }
      if (upward)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, p, p * p * b, c, 1.f, interp(sx), c,
                    after_y.data(), p * p * b, float(sx), grid.data(), p * p * b);
    }
  }
  size_t grid_index(size_t group, int slot) const {
    if (offsets.empty())
      return size_t(slot) * width + group;
    const int xy = slot / p, z = slot % p;
    return offsets[group] + size_t(z * p * p + xy) * width;
  }
  void spread(const std::vector<int>& order, const double* x, const double* q) {
    for (size_t g = 0; g < leaves.size(); ++g) {
      const auto& leaf = leaves[g];
      const int n = leaf.count, b = leaf.stride;
      float* a = axes.data() + leaf.offset;
#ifdef RBDMK_HAVE_AVX512_TARGET
      if (!scalar_cardinals() && rbdmk_avx512_supported()) {
        for (int d = 0; d < 3; ++d) {
          float* w = a + 2 * d * p * b;
          cardinal_lanes(order.data() + leaf.start, x, d, leaf.cell[d], n, w, w + p * b, b);
        }
      } else
#endif
        for (int i = 0; i < n; ++i)
          for (int d = 0; d < 3; ++d) {
            const double u =
                2 * (x[3 * size_t(order[leaf.start + i]) + d] / cellsize[d] - leaf.cell[d]) - 1.;
            float* w = a + 2 * d * p * b + i;
            cardinal(u, 2 / cellsize[d], w, w + p * b, b);
          }
      xy.resize(size_t(p) * p * b);
      zbuf.resize(size_t(p) * b);
      work.resize(p * p * p);
      for (int i = 0; i < p; ++i)
        for (int j = 0; j < p; ++j) {
          float* dst = xy.data() + size_t(i * p + j) * b;
          for (int k = 0; k < n; ++k)
            dst[k] = a[i * b + k] * a[(2 * p + j) * b + k];
        }
      for (int j = 0; j < p; ++j)
        for (int i = 0; i < n; ++i)
          zbuf[j * b + i] = a[(4 * p + j) * b + i] * float(q[order[leaf.start + i]]);
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, p * p, p, n, 1.f, xy.data(), b,
                  zbuf.data(), b, 0.f, work.data(), p);
      for (int j = 0; j < p * p * p; ++j)
        grid[grid_index(g, j)] = work[j];
    }
  }
#ifdef RBDMK_HAVE_AVX512_TARGET
  RBDMK_TGT_AVX512 void gather8(const std::vector<int> &order, const double *q, double *pot,
                                double *force)
  {
    constexpr int degree = 8;
    alignas(64) float res[4][16];
    for (size_t group = 0; group < leaves.size(); ++group) {
      const auto &leaf = leaves[group];
      const int b = leaf.stride;
      const float *axes0 = axes.data() + leaf.offset;
      work.resize(512);
      for (int j = 0; j < 512; ++j) work[j] = grid[grid_index(group, j)];
      for (int start = 0; start < leaf.count; start += 16) {
        const int n = std::min(16, leaf.count - start);
        const __mmask16 mask = (1u << n) - 1u;
        const float *a = axes0 + start;
        const __m512 zero = _mm512_setzero_ps();
        __m512 wz[degree], dz[degree];
        for (int k = 0; k < degree; ++k) {
          wz[k] = _mm512_maskz_loadu_ps(mask, a + (32 + k) * b);
          dz[k] = _mm512_maskz_loadu_ps(mask, a + (40 + k) * b);
        }
        __m512 val = zero, fx = zero, fy = zero, fz = zero;
        for (int i = 0; i < degree; ++i) {
          __m512 sum = zero, sy = zero, sz = zero;
          for (int j = 0; j < degree; ++j) {
            __m512 v = zero, d = zero;
#pragma unroll
            for (int k = 0; k < degree; ++k) {
              const __m512 coefficient = _mm512_set1_ps(work[(8 * i + j) * 8 + k]);
              v = _mm512_fmadd_ps(coefficient, wz[k], v);
              d = _mm512_fmadd_ps(coefficient, dz[k], d);
            }
            const __m512 wy = _mm512_maskz_loadu_ps(mask, a + (16 + j) * b);
            const __m512 dy = _mm512_maskz_loadu_ps(mask, a + (24 + j) * b);
            sum = _mm512_fmadd_ps(wy, v, sum);
            sy = _mm512_fmadd_ps(dy, v, sy);
            sz = _mm512_fmadd_ps(wy, d, sz);
          }
          const __m512 wx = _mm512_maskz_loadu_ps(mask, a + i * b);
          const __m512 dx = _mm512_maskz_loadu_ps(mask, a + (8 + i) * b);
          val = _mm512_fmadd_ps(wx, sum, val);
          fx = _mm512_fnmadd_ps(dx, sum, fx);
          fy = _mm512_fnmadd_ps(wx, sy, fy);
          fz = _mm512_fnmadd_ps(wx, sz, fz);
        }
        _mm512_store_ps(res[0], val);
        _mm512_store_ps(res[1], fx);
        _mm512_store_ps(res[2], fy);
        _mm512_store_ps(res[3], fz);
        for (int k = 0; k < n; ++k) {
          const int j = order[leaf.start + start + k];
          pot[j] += res[0][k];
          for (int d = 0; d < 3; ++d) force[3 * size_t(j) + d] += q[j] * res[d + 1][k];
        }
      }
    }
  }
#endif
  void gather(const std::vector<int>& order, const double* q, double* pot, double* force) {
#ifdef RBDMK_HAVE_AVX512_TARGET
    if (p == 8 && !scalar_cardinals() && rbdmk_avx512_supported()) {
      gather8(order, q, pot, force);
      return;
    }
#endif
    for (size_t g = 0; g < leaves.size(); ++g) {
      const auto& leaf = leaves[g];
      const int n = leaf.count, b = leaf.stride;
      const float* a = axes.data() + leaf.offset;
      work.resize(p * p * p);
      zbuf.resize(size_t(2) * p * b);
      xy.resize(size_t(p) * p * 2 * b);
      output.assign(4 * b, 0.f);
      for (int j = 0; j < p * p * p; ++j)
        work[j] = grid[grid_index(g, j)];
      for (int k = 0; k < p; ++k) {
        std::copy_n(a + (4 * p + k) * b, b, zbuf.data() + 2 * k * b);
        std::copy_n(a + (5 * p + k) * b, b, zbuf.data() + (2 * k + 1) * b);
      }
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, p * p, 2 * b, p, 1.f, work.data(), p,
                  zbuf.data(), 2 * b, 0.f, xy.data(), 2 * b);
      for (int i = 0; i < p; ++i)
        for (int j = 0; j < p; ++j) {
          const float* plane = xy.data() + size_t(i * p + j) * 2 * b;
          for (int k = 0; k < n; ++k) {
            const float wx = a[i * b + k], wy = a[(2 * p + j) * b + k], v = plane[k];
            output[k] += wx * wy * v;
            output[b + k] -= a[(p + i) * b + k] * wy * v;
            output[2 * b + k] -= wx * a[(3 * p + j) * b + k] * v;
            output[3 * b + k] -= wx * wy * plane[b + k];
          }
        }
      for (int k = 0; k < n; ++k) {
        const int i = order[leaf.start + k];
        pot[i] += output[k];
        for (int d = 0; d < 3; ++d)
          force[3 * size_t(i) + d] += q[i] * output[(d + 1) * b + k];
      }
    }
  }

public:
  // The scalar option is useful for checking the vector implementation and
  // reproducing the one-level reference timing.
  static bool scalar_cardinals() {
    static const bool scalar = [] {
      const char* e = std::getenv("RBDMK_PROXY_SCALAR");
      return e && !std::strcmp(e, "1");
    }();
    return scalar;
  }
  int node_count() const { return p; }
  static int requested() {
    static const int value = [] {
      const char* e = std::getenv("RBDMK_CHEB_PROXY");
      if (!e || !std::strcmp(e, "0"))
        return 0;
      for (int i = 3; i <= 16; ++i)
        if (std::to_string(i) == e)
          return i;
      throw std::invalid_argument("RBDMK_CHEB_PROXY must be 0 or a node count from 3 to 16");
    }();
    return value;
  }
  explicit RbdmkChebProxy(int order) : p(order), nodes(p), bary(p) {
    for (int i = 0; i < p; ++i) {
      const double t = std::acos(-1.) * (p - i - .5) / p;
      nodes[i] = std::cos(t);
      bary[i] = ((i & 1) ? -1. : 1.) * std::sin(t);
    }
    if (p == 8)
      for (int j=0; j<8; ++j) {
        double prod=1.;
        for (int k=0; k<8; ++k) if (k!=j) prod*=nodes[j]-nodes[k];
        inv_product[j]=1./prod;
      }

  }
  void inject(const RbdmkTreeGeom& geom, double dk, const double* prd, const double* x,
              const double* q, const std::vector<NearMode>& head, const std::vector<NearMode>& tail,
              const std::vector<long long>& ids, const std::vector<int>& starts,
              const std::vector<int>& order, RbdmkLeafField<float>& H, RbdmkLeafField<float>& T) {
    modes.clear();
    pairs.clear();
    leaves.clear();
    radius = 0;
    if (ids.empty())
      return;
    plan(geom, dk, prd, head, tail, ids, starts);
    const char* setting = std::getenv("RBDMK_PROXY_CHILD");
    int c = 0;
    if (setting && *setting && std::strcmp(setting, "0")) {
      for (int i = 3; i <= 16; ++i)
        if (std::to_string(i) == setting)
          c = i;
      if (!c)
        throw std::invalid_argument("Invalid proxy child node count");
    }
    if (c) {
      if (!child || child->p != c)
        child = std::make_unique<RbdmkChebProxy>(c);
      make_children(order, x);
      child->spread(child_order, x, q);
      transfer(true);
    } else {
      child.reset();
      spread(order, x, q);
    }

    // block() may relocate the backing storage when it sees a new leaf.
    // Activate every leaf before retaining any per-leaf pointers.
    for (const auto& leaf : leaves) {
      H.block(leaf.id, 0);
      T.block(leaf.id, 0);
    }
    std::vector<C*> hd(leaves.size()), td(leaves.size());
    field.resize(2 * width);
    // The source uses exp(-ikx), the conjugate of the positive-phase
    // table. The target applies its real transpose below.
    for (int l = 0; l < levels; ++l) {
      const auto& t = tables[l];
      for (size_t g = 0; g < leaves.size(); ++g) {
        hd[g] = H.block(leaves[g].id, l);
        td[g] = T.block(leaves[g].id, l);
      }
      const int cols = p * width, nx = int(xstarts.size() - 1);
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 2 * nx, p * cols, p, 1.f, t.x.data(),
                  p, grid.data(), p * cols, 0.f, xproject.data(), p * cols);
      for (int g = 0; g < nx; ++g) {
        const int start = xstarts[g], rows = 2 * (xstarts[g + 1] - start);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, cols, 2 * p, 1.f,
                    t.y.data() + size_t(4 * start) * p, 2 * p,
                    xproject.data() + size_t(2 * g) * p * cols, cols, 0.f,
                    intermediate.data() + size_t(2 * start) * cols, cols);
      }
      for (size_t s = 0; s < modes.size(); ++s) {
        const auto& mode = modes[s];
        const float* z = t.z.data() + 2 * (mode.m[2] + radius) * p;
        const float* v = intermediate.data() + 2 * size_t(mode.xy) * p * width;
#ifdef RBDMK_HAVE_AVX512_TARGET
        if (rbdmk_avx512_supported()) contract_z(z,v);
        else
#endif
        {
        std::fill(field.begin(), field.end(), 0.f);
        for (int k = 0; k < p; ++k)
          for (int g = 0; g < width; ++g) {
            float re = v[k * width + g], im = v[(p + k) * width + g];
            field[g] += re * z[k] - im * z[p + k];
            field[width + g] += re * z[p + k] + im * z[k];
          }
        }
        const float* rot = t.rotation.data() + 2 * s * width;
        C* const* dest = s < size_t(nh) ? hd.data() : td.data();
        const size_t slot = s < size_t(nh) ? s : s - nh;
        for (size_t g = 0; g < leaves.size(); ++g)
          dest[g][slot] += C(rot[g] * field[g] - rot[width + g] * field[width + g],
                             -rot[g] * field[width + g] - rot[width + g] * field[g]);
      }
    }
  }
  long long apply(const RbdmkLeafField<float>& H, const RbdmkLeafField<float>& T,
                  const std::vector<int>& order, const double* q, double* pot, double* force) {
    if (leaves.empty())
      return 0;
    std::vector<const C*> hd(leaves.size()), td(leaves.size());
    long long missing = 0;
    for (int l = 0; l < levels; ++l) {
      const auto& t = tables[l];
      std::fill(intermediate.begin(), intermediate.end(), 0.f);
      for (size_t g = 0; g < leaves.size(); ++g) {
        hd[g] = H.find(leaves[g].id, l);
        td[g] = T.find(leaves[g].id, l);
        missing += leaves[g].count * (int(!hd[g]) + int(!td[g]));
      }
      for (size_t s = 0; s < modes.size(); ++s) {
        const auto& mode = modes[s];
        const float* z = t.z.data() + 2 * (mode.m[2] + radius) * p;
        float* dst = intermediate.data() + 2 * size_t(mode.xy) * p * width;
        const float* rot = t.rotation.data() + 2 * s * width;
        const C* const* src = s < size_t(nh) ? hd.data() : td.data();
        const size_t slot = s < size_t(nh) ? s : s - nh;
        const float w = float(std::ldexp(mode.w, l));
        std::fill(field.begin(), field.end(), 0.f);
        for (size_t g = 0; g < leaves.size(); ++g) {
          const C a = src[g] ? src[g][slot] : C(0, 0);
          field[g] = w * (rot[g] * a.real() - rot[width + g] * a.imag());
          field[width + g] = w * (rot[g] * a.imag() + rot[width + g] * a.real());
        }
        for (int k = 0; k < p; ++k)
          for (int g = 0; g < width; ++g) {
            const float re = field[g], im = field[width + g];
            dst[k * width + g] += re * z[k] - im * z[p + k];
            dst[(p + k) * width + g] -= re * z[p + k] + im * z[k];
          }
      }
      const int cols = p * width, nx = int(xstarts.size() - 1);
      for (int g = 0; g < nx; ++g) {
        const int start = xstarts[g], rows = 2 * (xstarts[g + 1] - start);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 2 * p, cols, rows, 1.f,
                    t.y.data() + size_t(4 * start) * p, 2 * p,
                    intermediate.data() + size_t(2 * start) * cols, cols, 0.f,
                    xproject.data() + size_t(2 * g) * p * cols, cols);
      }
      cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, p, p * cols, 2 * nx, 1.f, t.x.data(), p,
                  xproject.data(), p * cols, float(l != 0), grid.data(), p * cols);
    }
    if (child) {
      transfer(false);
      child->gather(child_order, q, pot, force);
    } else
      gather(order, q, pot, force);
    return missing;
  }
};
// An invocation owns its scratch until the downward pass has finished. Only
// capacity survives between invocations. Nested calls borrow independent buffers.
class RbdmkChebLease {
  std::unique_ptr<RbdmkChebProxy> active;
  static std::unique_ptr<RbdmkChebProxy>& idle() {
    static thread_local std::unique_ptr<RbdmkChebProxy> storage;
    return storage;
  }

public:
  explicit RbdmkChebLease(int order) {
    auto& storage = idle();
    if (!RbdmkChebProxy::scalar_cardinals() && storage && storage->node_count() == order)
      active = std::move(storage);
    else
      active = std::make_unique<RbdmkChebProxy>(order);
  }
  RbdmkChebProxy& get() { return *active; }
  ~RbdmkChebLease() {
    if (!RbdmkChebProxy::scalar_cardinals())
      idle() = std::move(active);
  }
};
} // namespace LAMMPS_NS
#endif
#endif
