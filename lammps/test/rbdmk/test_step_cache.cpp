#include "rbdmk_far.h"
#include "rbdmk_near.h"
#include "rbdmk_kernels.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace LAMMPS_NS;

static void require(bool ok, const char* msg) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); }
}
static bool same(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }
static uint64_t mix(uint64_t seed, uint64_t i) {
  uint64_t z = seed + i * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
// Original inverse-CDF algorithm, independent of the new cache state.
template<class Mode> static std::vector<Mode> reference_draw(
    const std::vector<Mode>& modes, int count, uint64_t seed) {
  std::vector<Mode> result;
  if (modes.empty() || count <= 0) return result;
  std::vector<double> cdf;
  double sum = 0;
  for (const auto& mode : modes) { sum += mode.pi_pair; cdf.push_back(sum); }
  cdf.back() = std::max(cdf.back(), 1.0);
  for (int i = 0; i < count; ++i) {
    double u = (double)(mix(seed, (uint64_t)i) >> 11) * (1.0 / 9007199254740992.0);
    size_t j = (size_t)(std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
    if (j >= modes.size()) j = modes.size()-1;
    result.push_back(modes[j]);
  }
  return result;
}
static void equal(const FarMode& a, const FarMode& b) {
  for (int d=0; d<3; ++d) require(a.m[d]==b.m[d] && same(a.k[d],b.k[d]), "far mode/vector");
  require(same(a.kmag,b.kmag) && same(a.w,b.w) && same(a.pi_pair,b.pi_pair), "far weights");
}
static void equal(const NearMode& a, const NearMode& b) {
  for (int d=0; d<3; ++d) require(a.m[d]==b.m[d] && same(a.kappa0[d],b.kappa0[d]), "near mode/vector");
  require(same(a.a0,b.a0) && same(a.pi_pair,b.pi_pair), "near weights");
}
template<class Mode> static void equal(const std::vector<Mode>& a, const std::vector<Mode>& b) {
  require(a.size()==b.size(), "batch size");
  for (size_t i=0; i<a.size(); ++i) equal(a[i],b[i]);
}
static void check_draws(RbdmkFar& far, RbdmkNear& near) {
  std::vector<FarMode> f; std::vector<NearMode> n;
  for (uint64_t seed : {0ULL,1ULL,0x123456789abcdef0ULL,0xffffffffffffffffULL})
    for (int count : {-1,0,1,27,89,257}) {
      far.sample(count,seed,f);equal(f,reference_draw(far.active(),count,seed));
      near.sample(count,seed,n);equal(n,reference_draw(near.half(),count,seed));
    }
  for (uint64_t seed=0; seed<256; ++seed) {
    far.sample(27,seed,f);equal(f,reference_draw(far.active(),27,seed));
    near.sample(89,seed,n);equal(n,reference_draw(near.half(),89,seed));
  }
}
static void check_twist(const RbdmkNear& near,const RbdmkTree& tree,int l,
                        const std::vector<NearMode>& batch) {
  std::vector<std::complex<float>> actual;
  near.twist_factors(tree,l,batch,actual);
  require(actual.size()==27*batch.size(), "twist size");
  const double scale=std::ldexp(1.0,l), twopi=6.283185307179586476925287;
  for (int a=-1;a<=1;++a) for (int b=-1;b<=1;++b) for (int c=-1;c<=1;++c) {
    int sh=((a+1)*3+b+1)*3+c+1;
    for (size_t s=0;s<batch.size();++s) {
      float re=1,im=0;
      if (a || b || c) {
        double ph=-scale*(batch[s].kappa0[0]*a*tree.box[0]+
                         batch[s].kappa0[1]*b*tree.box[1]+
                         batch[s].kappa0[2]*c*tree.box[2]);
        ph=std::fmod(ph,twopi);re=(float)std::cos(ph);im=(float)std::sin(ph);
      }
      const float ar=actual[(size_t)sh*batch.size()+s].real();
      const float ai=actual[(size_t)sh*batch.size()+s].imag();
      require(std::memcmp(&ar,&re,sizeof re)==0 && std::memcmp(&ai,&im,sizeof im)==0,
              "twist differs from original formula");
    }
  }
}
int main() {
  RbdmkFar far;RbdmkNear near;RbdmkKernels kernels;RbdmkTree tree;
  double box[3]={160,160,160};tree.L=3;
  std::copy(box,box+3,tree.box);
  check_draws(far,near);
  for (int config=0;config<2;++config) {
    kernels.init(config ? 1e-4 : 1e-3,40,3);
    far.init(box,kernels);near.init(kernels);check_draws(far,near);
    std::vector<NearMode> batch;
    for (uint64_t seed=0;seed<12;++seed) {
      near.sample(89,seed,batch);
      for (int l=0;l<tree.L;++l) check_twist(near,tree,l,batch);
    }
    check_twist(near,tree,0,near.half());
    near.head_batch(2,batch);check_twist(near,tree,1,batch);
    near.build_full(batch);check_twist(near,tree,2,batch); // mirror-mode fallback
    near.sample(89,31,batch);
    batch.push_back(batch.front());std::reverse(batch.begin(),batch.end());
    check_twist(near,tree,0,batch); // repeats and permuted draw order
    batch[0].kappa0[0]=std::nextafter(batch[0].kappa0[0],1.0);
    check_twist(near,tree,0,batch); // same integer mode, changed actual wavevector
    near.sample(89,32,batch);
    tree.box[1]=std::nextafter(tree.box[1],1000.0);check_twist(near,tree,0,batch);
    tree.box[1]=box[1];check_twist(near,tree,0,batch);
    tree.L=4;check_twist(near,tree,3,batch);
    tree.L=1000000;check_twist(near,tree,0,batch); // bounded-memory fallback
    tree.L=3;check_twist(near,tree,0,{});
    RbdmkNear copy=near;check_twist(copy,tree,1,batch);
    const double scale=1.125;double scaled[3];
    for(int d=0;d<3;++d) tree.box[d]=scaled[d]=box[d]*scale;
    far.rescale(scaled,scale);near.rescale(scale);check_draws(far,near);
    near.sample(89,32,batch);check_twist(near,tree,1,batch);
    far.rescale(box,1.0);near.rescale(1.0);std::copy(box,box+3,tree.box);
    check_draws(far,near);near.sample(89,32,batch);check_twist(near,tree,1,batch);
  }
  std::puts("PASS: exact draws and phase factors, warm cache, reinit, rescale, geometry changes, arbitrary batches and memory fallback");
}
