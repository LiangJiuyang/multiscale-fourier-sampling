#ifndef LMP_RBDMK_GRID_MPI_H
#define LMP_RBDMK_GRID_MPI_H
// Distributed exact-near prototype: unique geometric box owners, dynamic
// particle routing, cached sparse colleague spectra, and ordered force return.
// This transport is independent of the sampled tree's fixed-width leaf payload.
#include "rbdmk_grid.h"
#include <mpi.h>
#include <vector>
namespace LAMMPS_NS {
template<typename TF, typename T> class RbdmkGridMPI {
 public:
  RbdmkGridMPI() = default;
  ~RbdmkGridMPI();
  RbdmkGridMPI(const RbdmkGridMPI&) = delete;
  RbdmkGridMPI& operator=(const RbdmkGridMPI&) = delete;
  void setup(MPI_Comm, const RbdmkTree&, const RbdmkNear&, int level, int width, double sigma);
  void evaluate(const RbdmkTree&, const double* x, const double* q, int n, double* pot, double* force);
  const RbdmkGridLevel<TF,T>& grid() const {return grid_;}
  enum Stage {ROUTE, FORWARD, SPECTRA, BACKWARD, RETURN, NSTAGE};
  double seconds(int s) const {return times_[s];}
  void reset_times() {for(double& v:times_)v=0; calls_=0;}
  long long calls() const {return calls_;}
  void profile(bool enabled) {profile_=enabled;}
 private:
  using C=std::complex<T>;
  MPI_Comm comm_=MPI_COMM_NULL;
  int me_=0,np_=1;
  double box_[3]={0,0,0};
  RbdmkGridLevel<TF,T> grid_;
  std::vector<int> owned_,sc_,rc_,sd_,rd_,ids_,dest_;
  std::vector<std::vector<int>> spectrum_send_,spectrum_recv_;
  std::vector<int> csc_,crc_,csd_,crd_;
  std::vector<int> send_peers_,recv_peers_;
  std::vector<MPI_Request> requests_;
  std::vector<double> send_,recv_,x_,q_,p_,f_,answer_,returned_;
  std::vector<C> cs_,cr_;
  double times_[NSTAGE]={};
  long long calls_=0;
  bool profile_=false;
};
}
#endif
