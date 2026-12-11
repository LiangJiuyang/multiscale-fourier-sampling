// Communication plans for the upward-pass demo.
// See docs/superpowers/plans/upwardpass_demo.md sections 5, 6, 7 and 8.
//
// Two exchanges:
//
//   ReduceExchange  producers -> node owner, at one level. Used for the leaf
//                   reduction of the tree path (section 5) and, applied at
//                   every level, for the whole flat baseline (section 8).
//
//   UpwardExchange  child owners -> parent owner, at one level pair
//                   (section 6). Siblings owned by the same rank are summed
//                   into a single parent partial before it goes on the wire,
//                   so the unit of communication is one translated parent
//                   partial per source rank, not one per child.
//
// Every peer's payload is a *box* of nodes, not a list. Both sides derive the
// same box from the ownership rule -- sender takes (my nodes) INTERSECT
// (owned by peer), receiver takes (my owned nodes) INTERSECT (peer's nodes) --
// and iterate it in lexicographic order, so the two agree on contents and
// ordering with nothing exchanged at setup (section 7).
#pragma once

#include <mpi.h>

#include <vector>

#include "upward_field.h"
#include "upward_geom.h"

namespace upward {

inline Box3 intersect(const Box3 &a, const Box3 &b)
{
  Box3 r;
  for (int d = 0; d < 3; ++d) {
    r.a[d].lo = std::max(a.a[d].lo, b.a[d].lo);
    r.a[d].hi = std::min(a.a[d].hi, b.a[d].hi);
    if (r.a[d].hi < r.a[d].lo) r.a[d].hi = r.a[d].lo;
  }
  return r;
}

// Box of parents of a contiguous box of children. Every parent in the result
// has at least one child in the input, because the input is contiguous.
inline Box3 parent_box(const Box3 &children)
{
  Box3 r;
  for (int d = 0; d < 3; ++d) {
    if (children.a[d].extent() == 0) return Box3{};
    r.a[d].lo = children.a[d].lo >> 1;
    r.a[d].hi = ((children.a[d].hi - 1) >> 1) + 1;
  }
  return r;
}

struct PeerBlock {
  int peer = -1;
  Box3 nodes;               // exchanged with this peer, iterated lex
  size_t offset = 0;        // into the plan's buffer, in complex words
  long long count = 0;      // nodes in the block
};

// Per-phase counters (plan section 10). Collected on each rank; the driver
// reduces them.
struct CommStats {
  long long msgs_sent = 0;
  long long msgs_recv = 0;
  long long words_sent = 0;      // complex words
  long long words_recv = 0;
  long long nodes_sent = 0;
  long long nodes_recv = 0;
  long long zero_nodes_sent = 0; // all-zero node blocks: the static-schedule tax
  int max_fanin = 0;             // max distinct peer sources over my owned nodes
  int peers_sent = 0;
  int peers_recv = 0;

  // Section 10 breakdown. t_local covers the contributions that never reach
  // the wire, and for the upward pass also the child->parent translation.
  double t_local = 0.0;
  double t_pack = 0.0;
  double t_wait = 0.0;
  double t_unpack = 0.0;

  void add(const CommStats &o)
  {
    t_local += o.t_local;
    t_pack += o.t_pack;
    t_wait += o.t_wait;
    t_unpack += o.t_unpack;
    msgs_sent += o.msgs_sent;
    msgs_recv += o.msgs_recv;
    words_sent += o.words_sent;
    words_recv += o.words_recv;
    nodes_sent += o.nodes_sent;
    nodes_recv += o.nodes_recv;
    zero_nodes_sent += o.zero_nodes_sent;
    if (o.max_fanin > max_fanin) max_fanin = o.max_fanin;
    peers_sent += o.peers_sent;
    peers_recv += o.peers_recv;
  }
};

// ---------------------------------------------------------------------------
// Producer -> owner reduction at one level.
// src box must be touch_box(lev, me); dst box must be owned_box(lev, me).
class ReduceExchange {
 public:
  void build(const Geometry &g, int lev, int me, int M);
  // dst is overwritten (not accumulated into).
  void run(const NodeField &src, NodeField &dst, MPI_Comm comm, int tag,
           CommStats &st);

  // Distinct producer ranks (excluding self) for the node with the most of
  // them among the nodes this rank owns. Counted identically for the tree and
  // flat paths so section 13's comparison is like for like.
  int max_fanin() const { return max_fanin_; }
  long long owned_nodes() const { return owned_.count(); }

 private:
  int lev_ = 0, me_ = 0, M_ = 0;
  Box3 owned_, touch_, local_;
  std::vector<PeerBlock> sends_, recvs_;
  std::vector<cplx> sbuf_, rbuf_;
  std::vector<MPI_Request> reqs_;
  int max_fanin_ = 0;
};

// ---------------------------------------------------------------------------
// Child owners -> parent owner for parent level plev (children at plev+1).
class UpwardExchange {
 public:
  void build(const Geometry &g, int plev, int me, int M);
  // children: owned_box(plev+1, me). parent: owned_box(plev, me), overwritten.
  void run(const Geometry &g, const PhaseTables &ph, const NodeField &children,
           NodeField &parent, MPI_Comm comm, int tag, CommStats &st);

  int max_fanin() const { return max_fanin_; }
  long long owned_nodes() const { return owned_.count(); }

 private:
  int plev_ = 0, me_ = 0, M_ = 0;
  Box3 childbox_, pbox_, owned_, local_;
  NodeField ppart_;                       // parent partials over pbox_
  std::vector<PeerBlock> sends_, recvs_;
  std::vector<cplx> sbuf_, rbuf_;
  std::vector<MPI_Request> reqs_;
  int max_fanin_ = 0;
};

}  // namespace upward
