// Distributed per-box FFT: serial equivalence, full-mode reference, empty ranks,
// changed occupancy, periodic seams and additive output in both precisions.
#include "rbdmk_grid_mpi.h"
#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <memory>
#include <type_traits>
#include <vector>
using namespace LAMMPS_NS;
template<class T> int check(MPI_Comm comm, double eps) {
  int me, np; MPI_Comm_rank(comm,&me); MPI_Comm_size(comm,&np);
  const double box[3]={80,80,80};
  RbdmkTree tree; tree.init_topology(box,20,4096,4);
  RbdmkKernels k; k.init(eps,20,tree.L);
  RbdmkNear near; near.init(k);
  std::vector<NearMode> full; near.head_batch(near.radius,full);
  std::vector<std::unique_ptr<RbdmkGridMPI<T,T>>> parallel;
  std::vector<std::unique_ptr<RbdmkGridLevel<T,T>>> serial;
  int failures=0;
  for(int l=0;l<tree.L;++l) {
    parallel.emplace_back(new RbdmkGridMPI<T,T>);
    parallel.back()->setup(comm,tree,near,l,std::is_same<T,float>::value?9:10,1.263);
    serial.emplace_back(new RbdmkGridLevel<T,T>);
    serial.back()->setup(tree,near,l,std::is_same<T,float>::value?9:10,1.263);
    // Check the compressed wire representation independently of force sums:
    // negative-z modes, both zero-z partners, zero mode and stale inactive data.
    auto& g=*serial.back();using C=std::complex<T>;
    std::vector<C> packet(g.nhalf()),got(g.nhalf()),expect(g.nc(),C(0,0));
    std::vector<C> stale(g.nc(),C(7,11));
    const int r=near.radius;
    auto ci=[r](int x,int y,int z){return ((x+r)*(2*r+1)+(y+r))*(r+1)+z;};
    for(int s=0;s<g.nhalf();++s) {
      const int* m=near.half()[s].m;
      packet[s]=C(T(s+.5),T(s+.25));
      if(!m[0]&&!m[1]&&!m[2])packet[s]=C(T(s+.5),0);
      const bool neg=m[2]<0;
      expect[neg?ci(-m[0],-m[1],-m[2]):ci(m[0],m[1],m[2])]=neg?std::conj(packet[s]):packet[s];
      if(m[2]==0&&(m[0]||m[1]))expect[ci(-m[0],-m[1],0)]=std::conj(packet[s]);
    }
    g.store_coef(0,stale.data());g.store_coef_half(0,packet.data());
    g.coef_half(0,got.data());
    if(got!=packet||!std::equal(expect.begin(),expect.end(),g.coef(0)))++failures;
    std::fill(packet.begin(),packet.end(),C(0,0));g.store_coef_half(0,packet.data());
    for(int c=0;c<g.nc();++c)if(g.coef(0)[c]!=C(0,0))++failures;
  }
  for(int epoch=0;epoch<4;++epoch) {
    const int n=epoch==2?0:384;
    std::mt19937 rng(143); std::uniform_real_distribution<double> U(0,80);
    std::vector<double> x(3*n),q(n);
    for(int i=0;i<n;++i) {
      for(int d=0;d<3;++d) x[3*i+d]=std::fmod(U(rng)+(epoch==1?39:0),80);
      q[i]=(i%2)?1:-1;
    }
    if(n) {x[0]=0;x[1]=80;x[2]=std::nextafter(80.,0.);x[3]=20;x[4]=40;x[5]=60;}
    std::vector<int> ids; std::vector<double> lx,lq;
    for(int i=0;i<n;++i) if((epoch==1?0:i%np)==me) {
      ids.push_back(i);lx.insert(lx.end(),x.begin()+3*i,x.begin()+3*i+3);lq.push_back(q[i]);
    }
    std::vector<double> p(ids.size(),.25),f(3*ids.size(),.125);
    for(auto& g:parallel) g->evaluate(tree,lx.data(),lq.data(),ids.size(),p.data(),f.data());
    std::vector<double> got(3*n),all(3*n),gp(n),ap(n);
    for(size_t i=0;i<ids.size();++i) {gp[ids[i]]=p[i]-.25;for(int d=0;d<3;++d)got[3*ids[i]+d]=f[3*i+d]-.125;}
    MPI_Allreduce(got.data(),all.data(),3*n,MPI_DOUBLE,MPI_SUM,comm);
    MPI_Allreduce(gp.data(),ap.data(),n,MPI_DOUBLE,MPI_SUM,comm);
    if(me==0&&n) {
      std::vector<double> sp(n),sf(3*n),rp(n),rf(3*n);
      for(auto& g:serial)g->evaluate(tree,x.data(),q.data(),n,sp.data(),sf.data());
      std::vector<Image> images;
      // Full-mode direct sum, same periodic wrapping convention as the grid.
      std::vector<double> xr=x;for(auto& z:xr)if(z==80)z=0;
      for(int l=0;l<tree.L;++l)near.eval_level_fast(l,tree,images,xr.data(),q.data(),n,full,rp.data(),rf.data(),nullptr,true,nullptr);
      double num=0,den=0,refnum=0,refden=0,pnum=0,pden=0;
      for(int i=0;i<3*n;++i){num+=std::pow(all[i]-sf[i],2);den+=sf[i]*sf[i];refnum+=std::pow(sf[i]-rf[i],2);refden+=rf[i]*rf[i];}
      for(int i=0;i<n;++i){pnum+=std::pow(ap[i]-sp[i],2);pden+=sp[i]*sp[i];}
      double rel=std::sqrt(num/den),pr=std::sqrt(pnum/pden),ref=std::sqrt(refnum/refden);
      const double tol=std::is_same<T,float>::value?2e-5:1e-12;
      std::printf("GRID_MPI np=%d fp=%zu eps=%g epoch=%d force_rel=%.9g pot_rel=%.9g full_ref_rel=%.9g\n",np,8*sizeof(T),eps,epoch,rel,pr,ref);
      if(!std::isfinite(rel)||rel>tol||pr>tol||ref>2e-5)++failures;
    }
  }
  MPI_Bcast(&failures,1,MPI_INT,0,comm);return failures;
}
int main(int argc,char** argv) {
  MPI_Init(&argc,&argv);int fail=0;
  try {for(double eps:{1e-3,1e-4}){fail+=check<float>(MPI_COMM_WORLD,eps);fail+=check<double>(MPI_COMM_WORLD,eps);}}
  catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());MPI_Abort(MPI_COMM_WORLD,2);}
  int me;MPI_Comm_rank(MPI_COMM_WORLD,&me);if(me==0)std::printf("GRID_MPI %s\n",fail?"FAIL":"ALL PASS");
  MPI_Finalize();return fail?1:0;
}
