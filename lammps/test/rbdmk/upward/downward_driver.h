// The complete pipeline: particles -> upward -> lateral O2I -> downward ->
// leaf redistribution -> one particle evaluation, plus the direct all-level
// baseline it is measured against.
// docs/superpowers/plans/downwardpass_demo.md sections 1 and 8.
#pragma once

#include <mpi.h>

#include <vector>

#include "downward_core.h"
#include "downward_lateral.h"
#include "downward_pass.h"
#include "upward_driver.h"

namespace upward {

struct DownConfig {
  Config up;                              // geometry, modes, particles
  Exchange exchange = Exchange::P2P;
};

struct DownTimes {
  double upward = 0.0;
  double lateral_pack = 0.0;
  double lateral_wait = 0.0;
  double o2i_local = 0.0;
  double o2i_remote = 0.0;
  double down_local = 0.0;
  double down_pack = 0.0;
  double down_wait = 0.0;
  double leaf_scatter = 0.0;
  double evaluate = 0.0;
  double total = 0.0;
  void zero() { *this = DownTimes(); }
};

struct DirectTimes {
  double scatter = 0.0;
  double evaluate = 0.0;
  double total = 0.0;
  void zero() { *this = DirectTimes(); }
};

class DownwardDriver {
 public:
  DownwardDriver(const DownConfig &cfg, MPI_Comm comm);

  const Geometry &geom() const { return up_.geom(); }
  const Modes &modes() const { return up_.modes(); }
  const Particles &particles() const { return up_.particles(); }
  int rank() const { return up_.rank(); }
  int nranks() const { return up_.nranks(); }

  // Runs upward then the lateral O2I; leaves I_l on owned nodes. Both the tree
  // and the direct path start from here, so neither gets a different input.
  void run_front(DownTimes &t, LateralStats &lat, PathStats &upst);

  // Tree: downward accumulation, leaf redistribution, one evaluation.
  void run_tree_back(DownTimes &t, DownStats &down, DownStats &leaf,
                     std::vector<double> &u);

  // Direct: every level's I_l shipped to touching particle ranks, evaluated
  // level by level and summed.
  void run_direct(DirectTimes &t, DownStats &scatter, std::vector<double> &u);

  // Overlap probes for one level (plan section 12). Call after run_front so
  // the outgoing coefficients are real data rather than zeros.
  double probe_exchange(int lev, Exchange mode);
  double probe_local(int lev);
  double probe_full(int lev, Exchange mode);

  const NodeField &incoming(int lev) const { return I_[(size_t)lev]; }
  const NodeField &accumulated(int lev) const { return J_[(size_t)lev]; }
  long long strays() const { return strays_; }
  long long plane_wave_evals() const { return evals_; }

  static double estimate_bytes(const DownConfig &cfg, int me, int nranks);

 private:
  DownConfig cfg_;
  MPI_Comm comm_;
  Driver up_;
  PhaseTables ph_;
  O2ITable w_;
  ImagePhase img_;
  DownTranslate dt_;

  std::vector<NodeField> I_, J_;          // owned_box per level
  std::vector<LateralExchange> lat_;
  std::vector<DownwardExchange> down_;
  NodeField leafJ_;                       // touch_box at the leaf level
  NodeScatter leafScatter_;

  std::vector<NodeField> Itouch_;         // touch_box per level, direct path
  std::vector<NodeScatter> scatter_;
  long long strays_ = 0;
  long long evals_ = 0;
};

}  // namespace upward
