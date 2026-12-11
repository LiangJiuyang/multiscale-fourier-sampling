// Same-level O2I between node representatives only.
// docs/superpowers/plans/downwardpass_demo.md sections 3, 4, 5.
//
// After the upward pass Q_l(B) lives only on owner(B). This exchange gives
// every owner the Q blocks its owned targets need, and nothing else -- no
// particle rank takes part merely because its subdomain intersects B. That is
// the architectural claim under test.
//
// Two properties the plan is explicit about, and they pull in opposite
// directions:
//
//   - each unique source block is sent at most once to a given peer, even when
//     it feeds several targets there;
//   - interaction *records* are never deduplicated. On a coarse axis, offsets
//     -1 and +1 wrap onto the same stored node, and merging those records is
//     wrong because W depends on the offset. (The periodic image phase would
//     also distinguish them in principle, but for the commensurate mode set it
//     is identically 1 -- see ImagePhase.)
//
// So the wire carries unique blocks while the local record list stays fully
// expanded. No node ids travel in the timed loop: the records are resolved to
// buffer slots at setup.
#pragma once

#include <mpi.h>

#include <vector>

#include "downward_core.h"
#include "upward_comm.h"
#include "upward_field.h"
#include "upward_geom.h"

namespace upward {

struct LateralStats {
  // Summed over levels.
  int peers_send = 0;
  int peers_recv = 0;
  // Maximum over levels. This is the quantity that answers "what is the
  // maximum representative peer count" -- the sum over levels is not a peer
  // count at all and can exceed the rank count, which is how the original
  // mislabelling of this field showed up.
  int max_peers_send = 0;
  int max_peers_recv = 0;
  long long unique_blocks_recv = 0;   // distinct remote source nodes needed
  long long msgs_sent = 0;
  long long msgs_recv = 0;
  long long words_sent = 0;
  long long words_recv = 0;
  long long records_local = 0;
  long long records_remote = 0;
  double t_pack = 0.0;
  double t_local = 0.0;      // O2I on locally owned sources
  double t_wait = 0.0;
  double t_remote = 0.0;     // O2I on received sources

  void add(const LateralStats &o)
  {
    peers_send += o.peers_send;
    peers_recv += o.peers_recv;
    if (o.max_peers_send > max_peers_send) max_peers_send = o.max_peers_send;
    if (o.max_peers_recv > max_peers_recv) max_peers_recv = o.max_peers_recv;
    unique_blocks_recv += o.unique_blocks_recv;
    msgs_sent += o.msgs_sent;
    msgs_recv += o.msgs_recv;
    words_sent += o.words_sent;
    words_recv += o.words_recv;
    records_local += o.records_local;
    records_remote += o.records_remote;
    t_pack += o.t_pack;
    t_local += o.t_local;
    t_wait += o.t_wait;
    t_remote += o.t_remote;
  }
};

enum class Exchange { P2P, Neighbor };

class LateralExchange {
 public:
  ~LateralExchange();
  void build(const Geometry &g, int lev, int me, int M, MPI_Comm comm);

  // Q: this rank's complete outgoing over owned_box(lev, me).
  // I: output, same box, overwritten.
  void run(const O2ITable &w, const ImagePhase &ph, const NodeField &Q,
           NodeField &I, MPI_Comm comm, int tag, Exchange mode,
           LateralStats &st);

  // Overlap probes, plan section 12. Whether MPI_I* actually makes progress
  // while the local O2I runs cannot be inferred from the call names, so
  // measure the three quantities separately and compare:
  //   T_exchange_only + T_local_o2i  vs  T_full
  // A full run cheaper than the sum is real overlap; equal is none.
  double probe_exchange_only(const NodeField &Q, MPI_Comm comm, int tag,
                             Exchange mode);
  double probe_local_only(const O2ITable &w, const ImagePhase &ph,
                          const NodeField &Q, NodeField &I);
  // The same work as run(), barrier-synchronised and timed the same way as
  // the two probes above, so the three numbers are actually comparable.
  double probe_full(const O2ITable &w, const ImagePhase &ph,
                    const NodeField &Q, NodeField &I, MPI_Comm comm, int tag,
                    Exchange mode);

  int peers() const { return (int)sends_.size(); }
  long long unique_remote_blocks() const;

 private:
  struct PeerList {
    int peer = -1;
    // Node linear ids, ascending. Both sides of a pair derive the same set and
    // sort it the same way, which is what keeps the schedules matched without
    // exchanging anything.
    std::vector<long long> ids;
    // The same nodes decoded to (i,j,k), in the same order, so packing is a
    // straight loop with no index arithmetic in the timed path.
    std::vector<int> ijk;
    size_t offset = 0;              // complex words into the buffer
    size_t count() const { return ids.size(); }
  };
  // A source block, either a locally owned node or a slot in the recv buffer.
  struct SrcDesc {
    bool local = false;
    int i = 0, j = 0, k = 0;        // local case
    size_t offset = 0;              // remote case, complex words into rbuf_
  };
  struct Record {
    int tgt;                        // slot index within owned box
    int src;                        // index into srcdesc_
    short soff;                     // stencil offset 0..26
    short shift;                    // image shift index 0..26
  };

  void resolve(const NodeField &Q);
  void accumulate(const O2ITable &w, const ImagePhase &ph, NodeField &I,
                  long long first, long long last);

  int lev_ = 0, me_ = 0, M_ = 0;
  Box3 owned_;
  std::vector<PeerList> sends_, recvs_;
  std::vector<SrcDesc> srcdesc_;
  std::vector<const cplx *> srcptr_;
  // Records are partitioned: [0, nlocal_) use locally owned sources and can be
  // computed while the exchange is in flight; the rest need received data.
  std::vector<Record> rec_;
  long long nlocal_ = 0;
  std::vector<cplx> sbuf_, rbuf_;
  std::vector<MPI_Request> reqs_;

  // Neighbourhood-collective backend, built once per level.
  MPI_Comm graph_ = MPI_COMM_NULL;
  std::vector<int> nb_sendcounts_, nb_sdispls_, nb_recvcounts_, nb_rdispls_;
};

}  // namespace upward
