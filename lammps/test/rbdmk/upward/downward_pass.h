// Downward accumulation, node->particle scatter, and particle evaluation.
// docs/superpowers/plans/downwardpass_demo.md sections 6, 7, 8.
#pragma once

#include <mpi.h>

#include <vector>

#include "downward_core.h"
#include "upward_comm.h"
#include "upward_field.h"
#include "upward_geom.h"

namespace upward {

struct DownStats {
  long long msgs_sent = 0;
  long long msgs_recv = 0;
  long long words_sent = 0;
  long long words_recv = 0;
  long long nodes_sent = 0;
  int peers_sent = 0;          // summed over levels
  int peers_recv = 0;
  int max_peers_sent = 0;      // maximum over levels -- an actual peer count
  int max_peers_recv = 0;
  int max_fanout = 0;          // most child representatives one parent feeds
  long long xlate_local = 0;   // parent->child translations done on-rank
  long long xlate_remote = 0;
  double t_local = 0.0, t_pack = 0.0, t_wait = 0.0, t_unpack = 0.0;

  void add(const DownStats &o)
  {
    msgs_sent += o.msgs_sent;   msgs_recv += o.msgs_recv;
    words_sent += o.words_sent; words_recv += o.words_recv;
    nodes_sent += o.nodes_sent;
    peers_sent += o.peers_sent; peers_recv += o.peers_recv;
    if (o.max_peers_sent > max_peers_sent) max_peers_sent = o.max_peers_sent;
    if (o.max_peers_recv > max_peers_recv) max_peers_recv = o.max_peers_recv;
    if (o.max_fanout > max_fanout) max_fanout = o.max_fanout;
    xlate_local += o.xlate_local; xlate_remote += o.xlate_remote;
    t_local += o.t_local; t_pack += o.t_pack;
    t_wait += o.t_wait;   t_unpack += o.t_unpack;
  }
};

// Parent representatives -> child representatives for one level pair.
//
// What crosses the wire is J_A itself, not the eight translated child
// contributions: when a peer owns several children of the same parent, one
// block serves all of them and the peer applies D(A->C) locally. That is up to
// 8x fewer bytes than shipping per-child contributions, and the plan permits
// either ("computes or packs").
class DownwardExchange {
 public:
  void build(const Geometry &g, int plev, int me, int M);
  // Jp: J at plev over owned_box(plev, me), already complete.
  // Ic: I at plev+1 over owned_box(plev+1, me).
  // Jc: output, same box as Ic.
  void run(const Geometry &g, const DownTranslate &dt, const NodeField &Jp,
           const NodeField &Ic, NodeField &Jc, MPI_Comm comm, int tag,
           DownStats &st);

 private:
  int plev_ = 0, me_ = 0, M_ = 0;
  Box3 ownedP_, ownedC_, parentsOfMine_, local_;
  std::vector<PeerBlock> sends_, recvs_;
  std::vector<cplx> sbuf_, rbuf_;
  std::vector<MPI_Request> reqs_;
  int max_fanout_ = 0;
};

// Node owner -> every rank whose subdomain touches the node.
//
// Exactly the reverse of the upward split-leaf reduction: same box sets, same
// canonical ordering, opposite direction. Used for the leaf redistribution of
// the tree path (section 7) and, applied at every level, for the whole direct
// baseline (section 8) -- which is precisely the coarse-node fan-out the tree
// is supposed to remove.
class NodeScatter {
 public:
  void build(const Geometry &g, int lev, int me, int M);
  // src: owned_box(lev, me). dst: touch_box(lev, me), overwritten.
  void run(const NodeField &src, NodeField &dst, MPI_Comm comm, int tag,
           DownStats &st);
  // Distinct remote consumers of the node with the most of them.
  int max_fanout() const { return max_fanout_; }

 private:
  int lev_ = 0, me_ = 0, M_ = 0;
  Box3 owned_, touch_, local_;
  std::vector<PeerBlock> sends_, recvs_;
  std::vector<cplx> sbuf_, rbuf_;
  std::vector<MPI_Request> reqs_;
  int max_fanout_ = 0;
};

// Evaluates sum_m J(m) exp(+i k_m.(x - c)) at local particles.
//
// The per-particle transcendentals are paid once and reused across every level
// the caller asks for, so the direct baseline is not handicapped on compute --
// the same fairness choice the upward demo made for its flat baseline.
class Evaluator {
 public:
  Evaluator(const Geometry &g, const Modes &md, const PhaseTables &ph)
      : g_(g), md_(md), ph_(ph)
  {
  }

  // fields[lev] may be null. Adds each non-null level's contribution into out,
  // which must be sized to p.n. Returns the number of particles that fell
  // outside a field's box (must be 0).
  long long evaluate(const Particles &p,
                     const std::vector<const NodeField *> &fields,
                     std::vector<double> &out);

  long long plane_wave_evals() const { return evals_; }

 private:
  const Geometry &g_;
  const Modes &md_;
  const PhaseTables &ph_;
  std::vector<cplx> buf_;
  long long evals_ = 0;
};

}  // namespace upward
