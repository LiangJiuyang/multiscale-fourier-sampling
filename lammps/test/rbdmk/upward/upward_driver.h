// Driver for the two all-level outgoing constructions being compared
// (docs/superpowers/plans/upwardpass_demo.md sections 1 and 8).
//
//   tree:  particles -> leaf partials -> reduce to leaf owners -> octree upward
//   flat:  particles -> partials at every level -> reduce to owners per level
//
// Both share the same particles, mode set, node ownership, node indexing and
// precision, so any difference between them is the plumbing and nothing else.
#pragma once

#include <mpi.h>

#include <string>
#include <vector>

#include "upward_comm.h"
#include "upward_field.h"
#include "upward_geom.h"

namespace upward {

struct Config {
  double L[3] = {1.0, 1.0, 1.0};
  int base[3] = {3, 3, 3};
  int maxlev = 2;
  int procs[3] = {0, 0, 0};     // 0 => let the driver factor nranks
  int M = 32;
  int kmax = 8;
  long long particles_per_rank = 10000;
  unsigned seed = 20260806u;
};

// Per-path wall times, section 10. Every field is this rank's own time; the
// driver reduces with MPI_MAX for reporting (T = max_r T_r).
struct PathTimes {
  double particles = 0.0;       // particle -> node partials
  double local = 0.0;           // on-rank accumulation and translation
  double pack = 0.0;
  double wait = 0.0;
  double unpack = 0.0;
  double total = 0.0;

  void zero() { *this = PathTimes(); }
};

struct PathStats {
  PathTimes t;
  CommStats comm;                        // summed over levels
  std::vector<CommStats> per_level;      // indexed by level
};

class Driver {
 public:
  Driver(const Config &cfg, MPI_Comm comm);

  const Geometry &geom() const { return g_; }
  const Modes &modes() const { return md_; }
  const Particles &particles() const { return p_; }
  int rank() const { return me_; }
  int nranks() const { return nranks_; }

  // Complete coefficients on this rank's owned nodes, indexed by level.
  const NodeField &tree(int lev) const { return qtree_[lev]; }
  const NodeField &flat(int lev) const { return qflat_[lev]; }

  void run_tree(PathStats &st);
  void run_flat(PathStats &st);

  // Bytes of coefficient and buffer storage this rank will hold, both paths
  // resident. Plan section 11 sweeps modes up to 2048 with no memory guard;
  // callers use this to refuse a configuration instead of OOMing a node.
  static double estimate_bytes(const Config &cfg, int me, int nranks);

  // Total particle count across all ranks, and the number of particles that
  // failed to land in their own rank's advertised box (must be 0).
  long long strays() const { return strays_; }

  // Chooses a P[3] factorization of `n` with the axes as balanced as possible.
  static void factor_procs(int n, int out[3]);

 private:
  Config cfg_;
  MPI_Comm comm_;
  int me_ = 0, nranks_ = 1;
  Geometry g_;
  Modes md_;
  PhaseTables ph_;
  Particles p_;
  long long strays_ = 0;

  // tree path
  NodeField leafpart_;                       // touch_box(maxlev)
  std::vector<NodeField> qtree_;             // owned_box per level
  ReduceExchange leaf_reduce_;
  std::vector<UpwardExchange> upward_;       // indexed by parent level

  // flat path
  std::vector<NodeField> flatpart_;          // touch_box per level
  std::vector<NodeField> qflat_;             // owned_box per level
  std::vector<ReduceExchange> flat_reduce_;  // per level
};

// Sum of Q(0) over every node at a level, reduced across ranks. Mode 0 is
// k = 0, so this is the total charge and must be level-independent and equal
// between the two paths -- a control that is constant by construction and so
// catches a run that has quietly gone wrong.
double total_charge(const Driver &d, const NodeField &f, MPI_Comm comm);

}  // namespace upward
