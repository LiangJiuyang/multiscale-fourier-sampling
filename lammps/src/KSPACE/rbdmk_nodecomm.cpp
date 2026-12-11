#include "rbdmk_nodecomm.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace LAMMPS_NS {

namespace {

// Tag block for P2's six messages. Distinct per (axis, direction) because a rank can have the
// SAME peer as both its -d and its +d ring neighbour -- exactly what happens when axis d has
// two active owner blocks -- and then four messages (two sends, two receives) are in flight with
// one partner in the same pass, which only the tags keep apart.
//
// P1 and P3 (Task 4) must pick tags outside [RBDMK_P2_TAG, RBDMK_P2_TAG + 6).
constexpr int RBDMK_P2_TAG = 0x7200;
inline int p2_tag(int d, int dir) { return RBDMK_P2_TAG + d * 2 + dir; }

// One tag each is enough for P1 and P3, unlike P2's six: a route is keyed by PEER and
// RbdmkNodeSchedule::build builds `routes` from a std::map keyed by peer rank, so a peer appears
// at most once and each pass has exactly one send and one receive in flight with it. P2 needs six
// because the SAME peer can be both the -d and the +d ring neighbour.
constexpr int RBDMK_P1_TAG = 0x7210;
constexpr int RBDMK_P3_TAG = 0x7220;

}    // namespace

void rbdmk_twist_axis_fp64(const double* kappa, int nmode, const double L[3],
                           std::complex<double>* tw_axis) {
  const double TWOPI = 6.283185307179586476925287;
  for (int d = 0; d < 3; ++d)
    for (int sign = 0; sign < 2; ++sign) {
      // sign 1 is nshift +1 -> exp(-i k L); sign 0 is nshift -1 -> exp(+i k L).
      const double s = (sign == 1) ? -1.0 : +1.0;
      std::complex<double>* w = tw_axis + (size_t) (d * 2 + sign) * nmode;
      for (int m = 0; m < nmode; ++m) {
        // Reduce in DOUBLE before the trig: kappa.L is many multiples of 2*pi for large |m|.
        double ph = std::fmod(s * kappa[3 * m + d] * L[d], TWOPI);
#if defined(RBDMK_RED_TWIST_SIGN)
        // STANDING RED (see the header): the twist conjugated. Detected by any seam-crossing
        // slot with a nonzero phase, i.e. every face/edge/corner class at once.
        ph = -ph;
#endif
        w[m] = std::complex<double>(std::cos(ph), std::sin(ph));
#if defined(RBDMK_RED_NO_TWIST)
        // STANDING RED: the twist forced to 1 on every crossing.
        w[m] = std::complex<double>(1.0, 0.0);
#endif
#if defined(RBDMK_RED_TWIST_ONE_AXIS)
        // STANDING RED: axes 0 and 1 twisted, axis 2 not. Deliberately survives any geometry
        // whose seam crossings never involve axis 2 -- hence the corner requirement in the gate.
        if (d == 2) w[m] = std::complex<double>(1.0, 0.0);
#endif
      }
    }
}

void RbdmkNodeComm::layer_bounds(int d, int lo[3], int hi[3]) const {
  // Pass d's cross-section: EXTENDED on the axes already exchanged (e < d), still INTERIOR on
  // the axes not yet exchanged (e > d). This is the whole mechanism by which an edge ghost
  // arrives in two hops and a corner in three -- see the class comment.
  //
  // Axis d itself is left at -1 ON PURPOSE, not merely unset: the caller supplies the layer index
  // for that axis, and a caller that forgot to would then index at -1 and fail immediately rather
  // than silently walk layer 0 (which is a real, wrong, ghost layer).
  for (int e = 0; e < 3; ++e) lo[e] = hi[e] = -1;
  for (int e = 0; e < 3; ++e) {
    if (e == d) continue;
    lo[e] = (e < d) ? 0 : 1;
    hi[e] = (e < d) ? rn_[e] - 1 : bn_[e];
  }
}

void RbdmkNodeComm::pack_layer(int d, int ud, RbdmkWire* buf) const {
  int lo[3], hi[3];
  layer_bounds(d, lo, hi);
  const int e0 = (d == 0) ? 1 : 0;
  const int e1 = (d == 2) ? 1 : 2;
  int u[3];
  u[d] = ud;
  size_t q = 0;
  for (u[e0] = lo[e0]; u[e0] <= hi[e0]; ++u[e0])
    for (u[e1] = lo[e1]; u[e1] <= hi[e1]; ++u[e1], ++q) {
      const int s = cell_slot_[(size_t) cell_off(u[0], u[1], u[2])];
      const RbdmkWire* src = s >= 0 ? &Qown_[(size_t) s * w2_] : &Qghost_[(size_t) (-s - 1) * w2_];
      std::memcpy(buf + q * w2_, src, w2_ * sizeof(RbdmkWire));
    }
}

void RbdmkNodeComm::unpack_layer(int d, int ud, const RbdmkWire* buf,
                                 const std::complex<double>* tw) {
  int lo[3], hi[3];
  layer_bounds(d, lo, hi);
  const int e0 = (d == 0) ? 1 : 0;
  const int e1 = (d == 2) ? 1 : 2;
  int u[3];
  u[d] = ud;
  size_t q = 0;
  for (u[e0] = lo[e0]; u[e0] <= hi[e0]; ++u[e0])
    for (u[e1] = lo[e1]; u[e1] <= hi[e1]; ++u[e1], ++q) {
      const int s = cell_slot_[(size_t) cell_off(u[0], u[1], u[2])];
      RbdmkWire* dst = s >= 0 ? &Qown_[(size_t) s * w2_] : &Qghost_[(size_t) (-s - 1) * w2_];
      const RbdmkWire* src = buf + q * w2_;
      if (!tw) {
        std::memcpy(dst, src, w2_ * sizeof(RbdmkWire));
        continue;
      }
      // The twist itself is FP64 even when the wire and the storage are float: the factor is a
      // double, all four products of the complex multiply are doubles, and only the STORE
      // narrows. So each pass costs exactly ONE rounding. A corner ghost is forwarded through
      // three passes and therefore carries three of them -- that is unavoidable and is why the
      // measured corner error runs ~4x the owned-slot error on the float wire. What FP64 here
      // buys is that no pass also rounds the intermediate products on top of the store.
      for (int m = 0; m < p_; ++m) {
        const double re = (double) src[2 * m], im = (double) src[2 * m + 1];
        const double tr = tw[m].real(), ti = tw[m].imag();
        dst[2 * m] = (RbdmkWire) (re * tr - im * ti);
        dst[2 * m + 1] = (RbdmkWire) (re * ti + im * tr);
      }
    }
}

void RbdmkNodeComm::init(const RbdmkNodeGrid& g, const RbdmkNodeSchedule& sched, int nmode,
                         const std::complex<double>* tw_axis, MPI_Comm comm) {
  if (nmode <= 0) throw std::runtime_error("RbdmkNodeComm::init: nmode must be positive");

  sch_ = &sched;
  comm_ = comm;
  MPI_Comm_rank(comm_, &me_);
  p_ = nmode;
  w2_ = (size_t) (2 * nmode);

  tw_.assign(tw_axis, tw_axis + (size_t) 6 * nmode);

  have_box_ = sched.bn[0] > 0 && sched.bn[1] > 0 && sched.bn[2] > 0;
  for (int d = 0; d < 3; ++d) {
    blo_[d] = sched.blo[d];
    bn_[d] = sched.bn[d];
    rn_[d] = have_box_ ? bn_[d] + 2 : 0;
    nface_[d] = 0;
    for (int dir = 0; dir < 2; ++dir) {
      face_s_[d][dir].clear();
      face_r_[d][dir].clear();
    }
  }

  // ---- Task 4 buffers ------------------------------------------------------------------------
  // Sized and allocated BEFORE the empty-box early return below, because an empty-box rank still
  // takes full part in P1 and P3: it owns no node, so it receives no partial and sends no result,
  // but it still PRODUCES partials for nodes it touches and CONSUMES the results of those nodes.
  // Only P2 and O2I are no-ops for it.
  ntouch_ = (int) sched.touch.size();
  partial_.assign((size_t) ntouch_ * w2_, (RbdmkWire) 0);
  incoming_.assign((size_t) ntouch_ * w2_, (RbdmkWire) 0);
  // nowned_ is not computed until the cell loop below, but it is bn[0]*bn[1]*bn[2] by definition
  // and that loop THROWS if it comes out otherwise -- so sizing Iown_ from the box here cannot
  // silently disagree with the slot numbering it is indexed by.
  const int nbox_pre = have_box_ ? bn_[0] * bn_[1] * bn_[2] : 0;
  Iown_.assign((size_t) nbox_pre * w2_, (RbdmkWire) 0);
  acc_.assign(w2_, 0.0);

  {
    const int nr = (int) sched.routes.size();
    up_cnt_.assign((size_t) nr, 0);
    down_cnt_.assign((size_t) nr, 0);
    up_off_.assign((size_t) nr, 0);
    down_off_.assign((size_t) nr, 0);
    req_.assign((size_t) 2 * nr, MPI_REQUEST_NULL);
    self_route_ = -1;
    size_t tu = 0, td = 0;
    long up_total = 0;
    for (int r = 0; r < nr; ++r) {
      const RbdmkNodeRoute& R = sched.routes[(size_t) r];
      up_cnt_[(size_t) r] = (int) R.up_touch.size();
      down_cnt_[(size_t) r] = (int) R.down_owned.size();
      up_off_[(size_t) r] = tu;
      down_off_[(size_t) r] = td;
      tu += (size_t) up_cnt_[(size_t) r] * w2_;
      td += (size_t) down_cnt_[(size_t) r] * w2_;
      up_total += up_cnt_[(size_t) r];
      // MPI counts are int, checked once here for the same reason P2's face check is (a negative
      // count discovered mid-run on a problem nobody is watching).
      if ((long) up_cnt_[(size_t) r] * (long) w2_ > (long) INT_MAX ||
          (long) down_cnt_[(size_t) r] * (long) w2_ > (long) INT_MAX)
        throw std::runtime_error("RbdmkNodeComm::init: a P1/P3 route message exceeds INT_MAX reals");
      // Every index in a route is LOCAL (rbdmk_nodeown.h's RbdmkNodeRoute comment). Range-check
      // them here, once, rather than letting an out-of-range one corrupt a neighbouring node's
      // vector every step -- which is what the local/remote confusion this split replaced did.
      for (int k : R.up_touch)
        if (k < 0 || k >= ntouch_)
          throw std::runtime_error("RbdmkNodeComm::init: route up_touch index outside touch[]");
      for (int k : R.down_owned)
        if (k < 0 || k >= nbox_pre)
          throw std::runtime_error("RbdmkNodeComm::init: route down_owned index outside owned[]");
      if (R.peer == me_) {
        // The self route's two lists name the SAME node set (every node I own is a node I touch),
        // in the same ascending order, so they must be the same length -- p1()/p3() walk them in
        // lockstep as a local copy and a mismatch would silently pair up wrong nodes.
        if (R.up_touch.size() != R.down_owned.size())
          throw std::runtime_error(
              "RbdmkNodeComm::init: the self route's up_touch and down_owned differ in length");
        self_route_ = r;
      }
    }
    // The up_touch lists must PARTITION [0, ntouch): every touched node has exactly one owner, so
    // it appears in exactly one route. This is what makes "after run(), incoming() is valid for
    // every touch node" a fact rather than a hope -- a gap would leave some entry holding whatever
    // stage 5's clear put there, silently, forever. Checked as a real occupancy pass and not just
    // a count, because a count alone cannot tell "node 7 twice, node 8 never" from a partition;
    // this is one O(ntouch) pass in init(), not per step.
    if (up_total != (long) ntouch_)
      throw std::runtime_error(
          "RbdmkNodeComm::init: route up_touch lists do not cover touch[] exactly once");
    {
      std::vector<char> seen((size_t) ntouch_, 0);
      for (int r = 0; r < nr; ++r)
        for (int k : sched.routes[(size_t) r].up_touch) {
          if (seen[(size_t) k])
            throw std::runtime_error(
                "RbdmkNodeComm::init: a touch node is claimed by two routes -- ownership is not "
                "unique and P3 would deliver it twice");
          seen[(size_t) k] = 1;
        }
    }
    // A zero-length flat buffer would make .data() null, and MPI_Isend(nullptr, 0, ...) is legal
    // but needlessly close to the edge; one padding element costs nothing.
    rbuf_up_.assign(tu ? tu : 1, (RbdmkWire) 0);
    rbuf_down_.assign(td ? td : 1, (RbdmkWire) 0);
  }

  if (!have_box_) {
    // No extended box, no slots, no P2 messages -- and no ring position either (the schedule
    // invalidates all six ring fields the moment any axis is empty), so p2() is a no-op and
    // nothing else can be waiting on us. The P1/P3 buffers above are still live.
    cell_slot_.clear();
    Qown_.clear();
    Qghost_.clear();
    nowned_ = nghost_ = 0;
    return;
  }

  const long ncell = (long) rn_[0] * rn_[1] * rn_[2];
  cell_slot_.assign((size_t) ncell, 0);

  nowned_ = 0;
  nghost_ = 0;
  for (int u0 = 0; u0 < rn_[0]; ++u0)
    for (int u1 = 0; u1 < rn_[1]; ++u1)
      for (int u2 = 0; u2 < rn_[2]; ++u2) {
        const int u[3] = {u0, u1, u2};
        // GC 4's rule, literally: owned slot iff the node is mine AND nothing wrapped.
        bool mine = true, unshifted = true;
        int w[3];
        for (int d = 0; d < 3; ++d) {
          const int raw = blo_[d] - 1 + u[d];    // in [-1, n[d]], nshift()'s valid range
          w[d] = g.wrap(d, raw);
          if (g.nshift(d, raw) != 0) unshifted = false;
          if (w[d] < blo_[d] || w[d] > blo_[d] + bn_[d] - 1) mine = false;
        }
        const bool interior = (u0 >= 1 && u0 <= bn_[0]) && (u1 >= 1 && u1 <= bn_[1]) &&
                              (u2 >= 1 && u2 <= bn_[2]);
        if (mine && unshifted) {
          // Equivalence check, not an assumption (see the class comment): "mine and unshifted"
          // and "interior" coincide only while owner blocks are contiguous, which is
          // rbdmk_build_owner_axis's invariant, not this file's.
          if (!interior)
            throw std::runtime_error(
                "RbdmkNodeComm::init: a SHELL cell resolved to an owned, unshifted node -- owner "
                "blocks are not contiguous and the 3-pass exchange cannot be executed");
          const int slot = ((w[0] - blo_[0]) * bn_[1] + (w[1] - blo_[1])) * bn_[2] + (w[2] - blo_[2]);
          cell_slot_[(size_t) cell_off(u0, u1, u2)] = slot;
          ++nowned_;
        } else {
          if (interior)
            throw std::runtime_error(
                "RbdmkNodeComm::init: an INTERIOR cell did not resolve to an owned, unshifted "
                "node -- the owned box does not match the ownership map");
          cell_slot_[(size_t) cell_off(u0, u1, u2)] = -(nghost_ + 1);
          ++nghost_;
        }
      }

  const int nbox = bn_[0] * bn_[1] * bn_[2];
  if (nowned_ != nbox)
    throw std::runtime_error("RbdmkNodeComm::init: owned slot count != bn[0]*bn[1]*bn[2]");
  if ((int) sched.owned.size() != nbox)
    throw std::runtime_error(
        "RbdmkNodeComm::init: schedule owned list and owned box disagree in size");
  // Owned slot s IS sched.owned[s]: both are the same triple loop over the same inclusive
  // interval, axis 0 outermost. Checked here so the accessors' contract is a verified fact and
  // not a comment.
  for (int i = 0; i < bn_[0]; ++i)
    for (int j = 0; j < bn_[1]; ++j)
      for (int k = 0; k < bn_[2]; ++k) {
        const int slot = (i * bn_[1] + j) * bn_[2] + k;
        if (sched.owned[(size_t) slot] != g.id(blo_[0] + i, blo_[1] + j, blo_[2] + k))
          throw std::runtime_error(
              "RbdmkNodeComm::init: schedule owned[] is not row-major over the owned box");
      }

  Qown_.assign((size_t) nowned_ * w2_, (RbdmkWire) 0);
  Qghost_.assign((size_t) nghost_ * w2_, (RbdmkWire) 0);

  // Ring preconditions, checked once here rather than discovered as an MPI error (or, worse, as
  // a silently unscaled ghost layer) inside p2(). Both are invariants RbdmkNodeSchedule::build
  // promises; neither is enforced by anything in this file, and both would fail quietly:
  //   - a lone active owner is BOTH the first and the last block, so ax_self[d] implies
  //     seam_lo[d] && seam_hi[d]. If it did not, the local copy-and-scale below would copy
  //     without scaling and produce a ghost that is right in magnitude and wrong in phase.
  //   - with two or more active owners the ring neighbours are real, distinct ranks. MPI_Isend
  //     to rank -1 is an abort with an unhelpful message, and a neighbour equal to my own rank
  //     would mean the ring had collapsed without ax_self being set.
  for (int d = 0; d < 3; ++d) {
    if (sched.ax_self[d]) {
      if (!(sched.seam_lo[d] && sched.seam_hi[d]))
        throw std::runtime_error(
            "RbdmkNodeComm::init: ax_self axis is not flagged as both seam_lo and seam_hi");
    } else {
      for (int dir = 0; dir < 2; ++dir)
        if (sched.ax_nbr[d][dir] < 0 || sched.ax_nbr[d][dir] == me_)
          throw std::runtime_error(
              "RbdmkNodeComm::init: a non-ax_self axis has an absent or self ring neighbour");
    }
  }

  // Face buffers, sized from the geometry both ends share (GC 10: no count handshake). Pass d's
  // cross-section is rn on the axes below d and bn on the axes above it. The receive buffers are
  // skipped entirely on an ax_self axis, which sends nothing.
  for (int d = 0; d < 3; ++d) {
    long face = 1;
    for (int e = 0; e < 3; ++e)
      if (e != d) face *= (long) (e < d ? rn_[e] : bn_[e]);
    // MPI counts are int. Checked here, once, because the alternative is a negative count deep
    // inside p2() on a problem large enough that nobody is watching.
    if (face * (long) w2_ > (long) INT_MAX)
      throw std::runtime_error("RbdmkNodeComm::init: axis face message exceeds INT_MAX reals");
    nface_[d] = (int) face;
    for (int dir = 0; dir < 2; ++dir) {
      face_s_[d][dir].assign((size_t) face * w2_, (RbdmkWire) 0);
      if (!sched.ax_self[d]) face_r_[d][dir].assign((size_t) face * w2_, (RbdmkWire) 0);
    }
  }
}

void RbdmkNodeComm::p2() {
  if (!have_box_) return;
  const RbdmkNodeSchedule& S = *sch_;

  for (int d = 0; d < 3; ++d) {
    // Which of MY two ghost layers crossed the periodic seam is decided HERE, from my own
    // position in axis d's active-owner ring, and never from anything in the message (GC 5).
    const std::complex<double>* tw_lo = S.seam_lo[d] ? &tw_[(size_t) (d * 2 + 0) * p_] : nullptr;
    const std::complex<double>* tw_hi = S.seam_hi[d] ? &tw_[(size_t) (d * 2 + 1) * p_] : nullptr;

    if (S.ax_self[d]) {
      // Exactly one active owner on this axis: my block spans it, so both ghost layers are my
      // own opposite interior layers -- but scaled, which is why they cannot be aliased to those
      // interior slots (GC 4). seam_lo and seam_hi are both true here, so both factors apply.
      //
      // BOTH faces are packed before EITHER is written back -- but NOT because of an aliasing
      // hazard. The packed source layers are u_d in {1, bn_d} and the written layers are
      // u_d in {0, bn_d+1}, which are disjoint for EVERY bn_d >= 1, so interleaving pack and
      // unpack would in fact be safe at any block thickness including 1. Two earlier revisions of
      // this comment claimed otherwise; the ordering is kept for the two reasons that are real:
      // the spec asks for it, and it keeps this branch the SAME SHAPE as the message branch below
      // (pack both, then unpack both) so the two cannot drift apart under a later edit. It costs
      // nothing.
      //
      // For the record, since the retracted claim turned on it: bn[d] == 1 under ax_self is
      // unreachable for a TREE-PRODUCED geometry -- ax_self means one active block, so
      // bn[d] == n[d] == nroot[d] << level, and nroot[d] >= 3 is enforced by
      // RbdmkTree::init_topology. It is NOT unreachable in general: rbdmk_nodeown.h states
      // explicitly that RbdmkNodeGrid::init does no such validation, precisely so a standalone
      // gate can construct a grid directly, and such a gate can hand this class n[d] == 1.
      pack_layer(d, 1, face_s_[d][0].data());          // my LOW interior layer
      pack_layer(d, bn_[d], face_s_[d][1].data());     // my HIGH interior layer
      unpack_layer(d, 0, face_s_[d][1].data(), tw_lo);          // low ghost  <- high interior
      unpack_layer(d, rn_[d] - 1, face_s_[d][0].data(), tw_hi);  // high ghost <- low interior
      continue;
    }

    // Post both receives before packing, so the sends below meet a matching receive already
    // posted at the peer for the common case. My LOW ghost comes from the -d ring neighbour,
    // which sends its HIGH face (tag dir 1); my HIGH ghost comes from the +d neighbour, which
    // sends its LOW face (tag dir 0). Sizes are equal by construction: a ring neighbour along d
    // shares my processor coordinate on the other two axes, hence my bn/rn there.
    MPI_Request req[4];
    int nreq = 0;
    MPI_Irecv(face_r_[d][0].data(), (int) face_r_[d][0].size(), RBDMK_MPI_WIRE, S.ax_nbr[d][0],
              p2_tag(d, 1), comm_, &req[nreq++]);
    MPI_Irecv(face_r_[d][1].data(), (int) face_r_[d][1].size(), RBDMK_MPI_WIRE, S.ax_nbr[d][1],
              p2_tag(d, 0), comm_, &req[nreq++]);
    pack_layer(d, 1, face_s_[d][0].data());
    pack_layer(d, bn_[d], face_s_[d][1].data());
    MPI_Isend(face_s_[d][0].data(), (int) face_s_[d][0].size(), RBDMK_MPI_WIRE, S.ax_nbr[d][0],
              p2_tag(d, 0), comm_, &req[nreq++]);
    MPI_Isend(face_s_[d][1].data(), (int) face_s_[d][1].size(), RBDMK_MPI_WIRE, S.ax_nbr[d][1],
              p2_tag(d, 1), comm_, &req[nreq++]);
    MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);

    unpack_layer(d, 0, face_r_[d][0].data(), tw_lo);
    unpack_layer(d, rn_[d] - 1, face_r_[d][1].data(), tw_hi);
  }
}

// -------------------------------------------------------------------------------------------
// P1: producer -> owner. I pack partial(up_touch[k]) for every node I touch that `peer` owns and
// send it; I receive, from every peer that touches a node I own, that peer's partials and
// ACCUMULATE them into Qown_[down_owned[k]]. Both index lists are LOCAL to me (see
// rbdmk_nodeown.h's RbdmkNodeRoute comment); nothing on the wire identifies a node.
//
// Qown_ is NOT cleared here -- run() stage 1 does that -- so p1() is a pure accumulate and the
// clear is visible in the one place the documented state transitions live.
// -------------------------------------------------------------------------------------------
void RbdmkNodeComm::p1() {
  const std::vector<RbdmkNodeRoute>& R = sch_->routes;
  const int nr = (int) R.size();
  int nreq = 0;

  // Receives first, so a peer's send meets a posted receive. Zero-count entries are posted like
  // any other: a route always has at least one non-empty list, but not necessarily BOTH, and a
  // matched pair of zero-count messages is cheaper to reason about than a skip rule that has to
  // stay in step with the peer's own skip rule.
  for (int r = 0; r < nr; ++r) {
    if (r == self_route_) continue;
    MPI_Irecv(rbuf_down_.data() + down_off_[(size_t) r], (int) (down_cnt_[(size_t) r] * (int) w2_),
              RBDMK_MPI_WIRE, R[(size_t) r].peer, RBDMK_P1_TAG, comm_, &req_[(size_t) nreq++]);
  }
  for (int r = 0; r < nr; ++r) {
    if (r == self_route_) continue;
    RbdmkWire* sb = rbuf_up_.data() + up_off_[(size_t) r];
    const std::vector<int>& ut = R[(size_t) r].up_touch;
    for (size_t k = 0; k < ut.size(); ++k)
      std::memcpy(sb + k * w2_, &partial_[(size_t) ut[k] * w2_], w2_ * sizeof(RbdmkWire));
    MPI_Isend(sb, (int) (up_cnt_[(size_t) r] * (int) w2_), RBDMK_MPI_WIRE, R[(size_t) r].peer,
              RBDMK_P1_TAG, comm_, &req_[(size_t) nreq++]);
  }

  // The self route while the messages are in flight: a node I both own and touch, whose partial
  // therefore never leaves this rank. Same two arrays, same k, no MPI.
  if (self_route_ >= 0) {
    const RbdmkNodeRoute& S = R[(size_t) self_route_];
    for (size_t k = 0; k < S.down_owned.size(); ++k) {
      RbdmkWire* dst = &Qown_[(size_t) S.down_owned[k] * w2_];
      const RbdmkWire* src = &partial_[(size_t) S.up_touch[k] * w2_];
      for (size_t t = 0; t < w2_; ++t) dst[t] += src[t];
    }
  }

  if (nreq) MPI_Waitall(nreq, req_.data(), MPI_STATUSES_IGNORE);

  // STANDING RED (see the header): ONE P1 producer omitted -- the first non-self route's received
  // partials are received, then thrown away, so every node that peer contributes to loses part of
  // its Q. Detected by any configuration with a node that has >= 2 touching ranks, which is every
  // np > 1 configuration in test_nodecomm.cpp (at np == 1 there is only the self route and this
  // control cannot fire -- a recorded blind spot, see the header). The messages are still
  // completed above, so this is a wrong answer and not a hang.
  //
  // Written as a counter rather than an #ifdef around the loop header: in a normal build red_skip
  // is a local that is provably never nonzero, so the branch costs nothing, and the loop stays one
  // syntactic unit that a reformat or a later edit cannot silently split.
  int red_skip = 0;
#ifdef RBDMK_RED_DROP_PRODUCER
  red_skip = 1;
#endif
  for (int r = 0; r < nr; ++r) {
    if (r == self_route_) continue;
    if (red_skip) {
      red_skip = 0;
      continue;
    }
    const RbdmkWire* rb = rbuf_down_.data() + down_off_[(size_t) r];
    const std::vector<int>& dw = R[(size_t) r].down_owned;
    for (size_t k = 0; k < dw.size(); ++k) {
      RbdmkWire* dst = &Qown_[(size_t) dw[k] * w2_];
      const RbdmkWire* src = rb + k * w2_;
      for (size_t t = 0; t < w2_; ++t) dst[t] += src[t];
    }
  }
}

// -------------------------------------------------------------------------------------------
// O2I: I(A) = sum over the 27 offsets of the already-phase-scaled extended-box cell. NO TWIST IS
// APPLIED HERE -- P2 applied it, on receive, to whole ghost layers, so cell (i+a, j+b, k+c) for
// a,b,c in {0,1,2} already holds prod_d twist_d(nshift_d) * Q(wrapped node) for its own position.
// See the header's O2I paragraph. T == 1, so there is no operator to apply either: the stencil is
// a bare sum.
//
// Owned box coordinate i maps to extended cell u = i+1, so offset delta = a-1 lands on u = i+a.
// -------------------------------------------------------------------------------------------
void RbdmkNodeComm::o2i() {
  if (!have_box_) return;
  for (int i = 0; i < bn_[0]; ++i)
    for (int j = 0; j < bn_[1]; ++j)
      for (int k = 0; k < bn_[2]; ++k) {
        for (size_t t = 0; t < w2_; ++t) acc_[t] = 0.0;
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b)
            for (int c = 0; c < 3; ++c) {
              const int s = cell_slot_[(size_t) cell_off(i + a, j + b, k + c)];
              const RbdmkWire* v =
                  s >= 0 ? &Qown_[(size_t) s * w2_] : &Qghost_[(size_t) (-s - 1) * w2_];
              for (size_t t = 0; t < w2_; ++t) acc_[t] += (double) v[t];
            }
        RbdmkWire* out = &Iown_[(size_t) ((i * bn_[1] + j) * bn_[2] + k) * w2_];
        for (size_t t = 0; t < w2_; ++t) out[t] = (RbdmkWire) acc_[t];
      }
}

// -------------------------------------------------------------------------------------------
// P3: owner -> consumer. The exact reverse of P1 over the same routes, with the roles of the two
// index lists exchanged: I pack Iown_[down_owned[k]] for every node I own that `peer` touches and
// send it; I receive, for every node I touch that `peer` owns, the finished result and OVERWRITE
// incoming(up_touch[k]) with it. Overwrite, not accumulate -- a touched node has exactly one
// owner, so exactly one route writes each incoming entry (init() checks that partition).
// -------------------------------------------------------------------------------------------
void RbdmkNodeComm::p3() {
  const std::vector<RbdmkNodeRoute>& R = sch_->routes;
  const int nr = (int) R.size();
  int nreq = 0;

  for (int r = 0; r < nr; ++r) {
    if (r == self_route_) continue;
    MPI_Irecv(rbuf_up_.data() + up_off_[(size_t) r], (int) (up_cnt_[(size_t) r] * (int) w2_),
              RBDMK_MPI_WIRE, R[(size_t) r].peer, RBDMK_P3_TAG, comm_, &req_[(size_t) nreq++]);
  }
  for (int r = 0; r < nr; ++r) {
    if (r == self_route_) continue;
    RbdmkWire* sb = rbuf_down_.data() + down_off_[(size_t) r];
    const std::vector<int>& dw = R[(size_t) r].down_owned;
    for (size_t k = 0; k < dw.size(); ++k)
      std::memcpy(sb + k * w2_, &Iown_[(size_t) dw[k] * w2_], w2_ * sizeof(RbdmkWire));
    MPI_Isend(sb, (int) (down_cnt_[(size_t) r] * (int) w2_), RBDMK_MPI_WIRE, R[(size_t) r].peer,
              RBDMK_P3_TAG, comm_, &req_[(size_t) nreq++]);
  }

  if (self_route_ >= 0) {
    const RbdmkNodeRoute& S = R[(size_t) self_route_];
    for (size_t k = 0; k < S.up_touch.size(); ++k)
      std::memcpy(&incoming_[(size_t) S.up_touch[k] * w2_], &Iown_[(size_t) S.down_owned[k] * w2_],
                  w2_ * sizeof(RbdmkWire));
  }

  if (nreq) MPI_Waitall(nreq, req_.data(), MPI_STATUSES_IGNORE);

  // STANDING RED (see the header, and p1() for why this is a counter and not an #ifdef around the
  // loop header): ONE P3 consumer omitted -- the first non-self route's results arrive and are
  // discarded, so incoming() keeps stage 5's zero for every node that peer owns and I touch.
  // Detected by any configuration in which one of MY atoms sits in a node owned by that peer,
  // which the misaligned node/processor cuts and the strayed atoms both produce; at np == 1 there
  // is only the self route and it cannot fire (recorded blind spot).
  int red_skip = 0;
#ifdef RBDMK_RED_DROP_CONSUMER
  red_skip = 1;
#endif
  for (int r = 0; r < nr; ++r) {
    if (r == self_route_) continue;
    if (red_skip) {
      red_skip = 0;
      continue;
    }
    const RbdmkWire* rb = rbuf_up_.data() + up_off_[(size_t) r];
    const std::vector<int>& ut = R[(size_t) r].up_touch;
    for (size_t k = 0; k < ut.size(); ++k)
      std::memcpy(&incoming_[(size_t) ut[k] * w2_], rb + k * w2_, w2_ * sizeof(RbdmkWire));
  }
}

// -------------------------------------------------------------------------------------------
// One full step. The seven stages are exactly the ones the header documents, in that order, with
// nothing between them: a reader comparing the contract to the code should find them line for
// line. std::fill over a std::vector never allocates, so this whole function is allocation-free
// (test_nodecomm.cpp gates that with a counting operator new).
// -------------------------------------------------------------------------------------------
void RbdmkNodeComm::run() {
  std::fill(Qown_.begin(), Qown_.end(), (RbdmkWire) 0);    // 1
  p1();                                                    // 2
  std::fill(Qghost_.begin(), Qghost_.end(), (RbdmkWire) 0);// 3
#ifndef RBDMK_RED_NO_P2
  p2();                                                    // 4
#else
  // STANDING RED (see the header): the owner<->owner stage skipped. Every ghost keeps the zero
  // stage 3 just wrote, so every owned node whose 27-point stencil reaches outside the owned box
  // -- the entire surface of every rank's block, and under periodicity that includes the whole
  // grid when one rank owns an axis -- loses those terms. Fires in every configuration.
  (void) 0;
#endif
  std::fill(incoming_.begin(), incoming_.end(), (RbdmkWire) 0);    // 5
  o2i();                                                           // 6
  p3();                                                            // 7
}

}    // namespace LAMMPS_NS
