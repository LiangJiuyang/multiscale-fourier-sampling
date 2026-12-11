#include "rbdmk_grid_mpi.h"
#include "rbdmk_tree.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <set>
#include <stdexcept>
#include <type_traits>
namespace LAMMPS_NS {
namespace {
int box_owner(int box, int nbox, int ranks) {
  return (int) ((long long) box * ranks / nbox);
}
int offsets(const std::vector<int>& c,std::vector<int>& d) {
  d.resize(c.size());long long n=0;
  for(size_t i=0;i<c.size();++i){if(c[i]<0||n+c[i]>INT_MAX)throw std::runtime_error("rbdmk grid MPI: count exceeds MPI int");d[i]=(int)n;n+=c[i];}
  return (int)n;
}
}
template<typename TF,typename T>
RbdmkGridMPI<TF,T>::~RbdmkGridMPI() {
  if(comm_!=MPI_COMM_NULL) {
    int finalized=0;MPI_Finalized(&finalized);
    if(!finalized)MPI_Comm_free(&comm_);
  }
}
template<typename TF,typename T>
void RbdmkGridMPI<TF,T>::setup(MPI_Comm comm,const RbdmkTree& tree,const RbdmkNear& near,int l,int w,double sigma) {
  // A private communicator isolates the fixed spectrum tag from other levels
  // and LAMMPS messages. All requests finish before returning from evaluate.
  if(comm_!=MPI_COMM_NULL)MPI_Comm_free(&comm_);
  MPI_Comm_dup(comm,&comm_);MPI_Comm_rank(comm_,&me_);MPI_Comm_size(comm_,&np_);
  grid_.setup(tree,near,l,w,sigma);
  for(int d=0;d<3;++d)box_[d]=tree.box[d];
  const auto& g=grid_.geom();owned_.clear();
  spectrum_send_.assign(np_,{});spectrum_recv_.assign(np_,{});
  // Balanced contiguous ownership spreads even a coarse level over all ranks/nodes.
  // Ownership is geometry-only, independent of atom migration.
  // Cache the union of remote colleague boxes needed by each destination owner.
  std::vector<std::set<int>> send(np_),recv(np_);
  for(int b=0;b<g.nbox;++b) {
    int target=box_owner(b,g.nbox,np_);
    if(target==me_)owned_.push_back(b);
    int z=b%g.nint[2],y=(b/g.nint[2])%g.nint[1],x=b/(g.nint[1]*g.nint[2]);
    for(int dx=-1;dx<=1;++dx)for(int dy=-1;dy<=1;++dy)for(int dz=-1;dz<=1;++dz) {
      int xx=(x+dx+g.nint[0])%g.nint[0],yy=(y+dy+g.nint[1])%g.nint[1],zz=(z+dz+g.nint[2])%g.nint[2];
      int source=(xx*g.nint[1]+yy)*g.nint[2]+zz,owner=box_owner(source,g.nbox,np_);
      if(owner==me_&&target!=me_)send[target].insert(source);
      if(target==me_&&owner!=me_)recv[owner].insert(source);
    }
  }
  csc_.assign(np_,0);crc_.assign(np_,0);
  for(int r=0;r<np_;++r) {
    spectrum_send_[r].assign(send[r].begin(),send[r].end());
    spectrum_recv_[r].assign(recv[r].begin(),recv[r].end());
    long long a=2LL*grid_.nhalf()*send[r].size(),b=2LL*grid_.nhalf()*recv[r].size();
    if(a>INT_MAX||b>INT_MAX)throw std::runtime_error("rbdmk grid MPI: spectrum count overflow");
    csc_[r]=(int)a;crc_[r]=(int)b;
  }
  int ns=offsets(csc_,csd_),nr=offsets(crc_,crd_);
  cs_.resize(ns/2);cr_.resize(nr/2);
  send_peers_.clear();recv_peers_.clear();
  for(int r=0;r<np_;++r) {
    if(csc_[r])send_peers_.push_back(r);
    if(crc_[r])recv_peers_.push_back(r);
  }
  requests_.resize(send_peers_.size()+recv_peers_.size(),MPI_REQUEST_NULL);
  std::vector<int> check(np_);
  MPI_Alltoall(csc_.data(),1,MPI_INT,check.data(),1,MPI_INT,comm_);
  if(check!=crc_)throw std::runtime_error("rbdmk grid MPI: inconsistent colleague schedule");
  sc_.resize(np_);rc_.resize(np_);reset_times();
}
template<typename TF,typename T>
void RbdmkGridMPI<TF,T>::evaluate(const RbdmkTree& tree,const double* x,const double* q,int n,double* pot,double* force) {
  for(int d=0;d<3;++d)if(tree.box[d]!=box_[d])throw std::runtime_error("rbdmk grid MPI: stale geometry");
  if(n<0||n>INT_MAX/4)throw std::runtime_error("rbdmk grid MPI: particle count overflow");
  auto now = [this]() {return profile_ ? MPI_Wtime() : 0.0;};
  double t=now();
  ++calls_;
  dest_.resize(n);std::fill(sc_.begin(),sc_.end(),0);int bc[3];
  for(int i=0;i<n;++i) {
    int b=grid_.geom().box_of(tree,x+3*i,bc);
    if(b<0)throw std::runtime_error("rbdmk grid MPI: unwrapped or nonfinite particle");
    dest_[i]=box_owner(b,grid_.nbox(),np_);sc_[dest_[i]]+=4;
  }
  MPI_Alltoall(sc_.data(),1,MPI_INT,rc_.data(),1,MPI_INT,comm_);
  int ns=offsets(sc_,sd_),nr=offsets(rc_,rd_);
  send_.resize(ns);recv_.resize(nr);ids_.resize(n);
  auto cursor=sd_;
  for(int i=0;i<n;++i) {
    int at=cursor[dest_[i]];cursor[dest_[i]]+=4;ids_[at/4]=i;
    for(int d=0;d<3;++d)send_[at+d]=x[3*i+d];send_[at+3]=q[i];
  }
  MPI_Alltoallv(send_.data(),sc_.data(),sd_.data(),MPI_DOUBLE,recv_.data(),rc_.data(),rd_.data(),MPI_DOUBLE,comm_);
  int count=nr/4;x_.resize(3*count);q_.resize(count);
  for(int i=0;i<count;++i){for(int d=0;d<3;++d)x_[3*i+d]=recv_[4*i+d];q_[i]=recv_[4*i+3];}
  grid_.reset_stage_seconds();grid_.bin(tree,x_.data(),count);
  const double* xb=grid_.binned_coords(tree,x_.data(),count);
  times_[ROUTE]+=now()-t;t=now();
  // Always clear an empty owned box. It may have been occupied last epoch.
  for(int b:owned_)grid_.forward_box(b,xb,q_.data());
  times_[FORWARD]+=now()-t;t=now();
  MPI_Datatype dtype=std::is_same<T,float>::value?MPI_FLOAT:MPI_DOUBLE;
  int request=0;
  for(int r:recv_peers_)
    MPI_Irecv(cr_.data()+crd_[r]/2,crc_[r],dtype,r,0,comm_,&requests_[request++]);
  for(int r:send_peers_) {
    int at=csd_[r]/2;
    for(int b:spectrum_send_[r]){
      grid_.coef_half(b,cs_.data()+at);at+=grid_.nhalf();
    }
    MPI_Isend(cs_.data()+csd_[r]/2,csc_[r],dtype,r,0,comm_,&requests_[request++]);
  }
  if(request)MPI_Waitall(request,requests_.data(),MPI_STATUSES_IGNORE);
  for(int r:recv_peers_) {
    int at=crd_[r]/2;
    for(int b:spectrum_recv_[r]) {
      grid_.store_coef_half(b,cr_.data()+at);at+=grid_.nhalf();
    }
  }
  times_[SPECTRA]+=now()-t;t=now();
  p_.assign(count,0);f_.assign(3*count,0);
  for(int b:owned_)if(grid_.box_count(b)) {
    grid_.aggregate_box(b);grid_.backward_box(b,xb,q_.data(),p_.data(),f_.data());
  }
  times_[BACKWARD]+=now()-t;t=now();
  answer_.resize(nr);returned_.resize(ns);
  for(int i=0;i<count;++i){answer_[4*i]=p_[i];for(int d=0;d<3;++d)answer_[4*i+1+d]=f_[3*i+d];}
  MPI_Alltoallv(answer_.data(),rc_.data(),rd_.data(),MPI_DOUBLE,returned_.data(),sc_.data(),sd_.data(),MPI_DOUBLE,comm_);
  for(int at=0;at<n;++at) {int i=ids_[at];pot[i]+=returned_[4*at];for(int d=0;d<3;++d)force[3*i+d]+=returned_[4*at+1+d];}
  times_[RETURN]+=now()-t;
}
template class RbdmkGridMPI<float,float>;
template class RbdmkGridMPI<double,double>;
}
