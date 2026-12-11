#include "rbdmk_comm.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace LAMMPS_NS {

namespace {

// Decodes the axis-d E-grid index out of a row-major box id
// (id = (i0*dim1 + i1)*dim2 + i2), the convention RbdmkTree::box_index encodes.
inline int axis_index(long id, int d, const int dim[3]) {
  const int i2 = (int) (id % dim[2]);
  id /= dim[2];
  const int i1 = (int) (id % dim[1]);
  const int i0 = (int) (id / dim[1]);
  return d == 0 ? i0 : (d == 1 ? i1 : i2);
}

}    // namespace

/* ------------------------------------------------------------------------------------
   Reference policy: whole-grid Allreduce.
--------------------------------------------------------------------------------------- */

void RbdmkAllreduceExchange::init(MPI_Comm comm, const RbdmkTree* tree) {
  comm_ = comm;
  T_ = tree;
}

void RbdmkAllreduceExchange::sum_partials(int l, RbdmkBoxField& f) {
  const int p = f.nmode();
  if (p <= 0) return;
  const long nbox =
      (long) T_->level_dims(l, 0) * T_->level_dims(l, 1) * T_->level_dims(l, 2);
  const size_t np = (size_t) nbox * (size_t) (2 * p);

  // This policy is O(grid), which is the point of only using it at coarse levels. Applied to a
  // fine level of a deep tree it would ask for gigabytes per rank and overflow MPI's int count
  // on the way -- e.g. depth 3 at nroot=8 is 512000 boxes, which with a 364-mode head is 3 GB.
  // Fail with the arithmetic shown rather than OOM or silently truncate a count.
  if (np > (size_t) 2000000000ULL / sizeof(RbdmkWire))
    throw std::runtime_error(
        "RbdmkAllreduceExchange: level " + std::to_string(l) + " would reduce " +
        std::to_string(nbox) + " boxes x " + std::to_string(p) + " modes = " +
        std::to_string((double) np * sizeof(RbdmkWire) / 1e9) +
        " GB per rank. This policy is for the COARSE levels; a fine level reaching it means "
        "the subdomains are too small for a face-neighbour exchange at that level, so use "
        "fewer ranks or a smaller r_c");

  buf_.assign(np, (RbdmkWire) 0);
  for (long b : f.occupied()) f.read_wire(b, &buf_[(size_t) b * (2 * p)]);
  own_ = buf_;

  MPI_Allreduce(MPI_IN_PLACE, buf_.data(), (int) np, RBDMK_MPI_WIRE, MPI_SUM, comm_);
  last_bytes_ = (double) np * sizeof(RbdmkWire);
  MPI_Comm_size(comm_, &npart_);
  npart_ -= 1;

  // Add back only the OTHER ranks' share. A box no other rank touched has an exactly zero
  // delta (MPI_SUM of a value and exact zeros is exact), so it is skipped rather than
  // rewritten -- which also keeps a single-rank run bit-identical to no exchange at all.
  for (long b = 0; b < nbox; ++b) {
    RbdmkWire* tot = &buf_[(size_t) b * (2 * p)];
    const RbdmkWire* own = &own_[(size_t) b * (2 * p)];
    bool any = false;
    for (int j = 0; j < 2 * p; ++j) {
      tot[j] -= own[j];
      if (tot[j] != (RbdmkWire) 0) any = true;
    }
    if (any) f.add_wire(b, tot);
  }
}

/* ------------------------------------------------------------------------------------
   Production policy: three-pass face-neighbour halo.
--------------------------------------------------------------------------------------- */

void RbdmkHaloExchange::init(MPI_Comm comm, const RbdmkTree* tree, const int procgrid[3],
                             const int myloc[3], const int* rank_of_gridcoord,
                             const double sublo[3], const double subhi[3],
                             const double ext_min[3], double excursion) {
  comm_ = comm;
  MPI_Comm_rank(comm_, &me_);
  T_ = tree;
  excursion_ = excursion;
  // ext_range() runs box_range over [sublo-excursion, subhi+excursion], and the E-grid only
  // covers [-rc, box+rc). Past that box_range's clamp would silently truncate the range and
  // the rank would stop asking for boxes it needs. An excursion approaching r_c means the
  // neighbour skin is comparable to the root-cube width, which is a configuration problem.
  if (excursion_ >= T_->rc)
    throw std::runtime_error(
        "RbdmkHaloExchange: atoms stray " + std::to_string(excursion_) +
        " outside their subdomain, too far for an r_c = " + std::to_string(T_->rc) +
        " pad to absorb; reduce the neighbour skin or increase r_c");
  for (int d = 0; d < 3; ++d) {
    procgrid_[d] = procgrid[d];
    myloc_[d] = myloc[d];
    sublo_[d] = sublo[d];
    subhi_[d] = subhi[d];
    ext_min_[d] = ext_min[d];
  }
  const size_t ng = (size_t) procgrid_[0] * procgrid_[1] * procgrid_[2];
  rank_map_.assign(rank_of_gridcoord, rank_of_gridcoord + ng);
  // The grid map must place THIS rank where myloc says it is. A mismatched flattening
  // convention would send every message to the wrong rank, which shows up as a subtly wrong
  // force rather than an error -- cheap to rule out here.
  if (rank_at(0, 0) != me_)
    throw std::runtime_error("RbdmkHaloExchange: rank_of_gridcoord/myloc disagree with this "
                             "rank (got " + std::to_string(rank_at(0, 0)) + ", expected " +
                             std::to_string(me_) + ")");
}

int RbdmkHaloExchange::rank_at(int d, int off) const {
  int c[3] = {myloc_[0], myloc_[1], myloc_[2]};
  c[d] = ((myloc_[d] + off) % procgrid_[d] + procgrid_[d]) % procgrid_[d];
  return rank_map_[((size_t) c[0] * procgrid_[1] + c[1]) * procgrid_[2] + c[2]];
}

void RbdmkHaloExchange::ext_range(int l, int d, int& lo, int& hi) const {
  // box_range over the subdomain GROWN BY THE EXCURSION. Not wrapped: for a rank at a domain
  // face this deliberately runs into the pad, where its strayed targets and their colleagues
  // live. box_range clamps to the grid, and init() has already refused an excursion large
  // enough for that clamp to bite.
  T_->box_range(l, d, sublo_[d] - excursion_, subhi_[d] + excursion_, lo, hi);
}

int RbdmkHaloExchange::extended_index(int l, int d, int i, int elo, int ehi) const {
#ifdef RBDMK_RED_NO_EXTENDED_INDEX
  // RED control for the strayed-atom fix: reverts to classifying boxes by their raw index, as
  // this code did before. test/rbdmk/test_halo.cpp's STRAY configurations must FAIL when this
  // is defined; if they still pass, they are not testing the thing they were added for.
  (void) elo; (void) ehi; (void) l; (void) d;
  return i;
#else
  const int ninner = T_->nroot[d] * (1 << l);
  // i is an interior E-index; i, i-ninner and i+ninner denote the SAME periodic box. Pick the
  // representative inside this rank's extended range. The range is shorter than ninner (a rank
  // does not span the box plus a wrap), so at most one qualifies.
  if (i >= elo && i <= ehi) return i;
  if (i - ninner >= elo && i - ninner <= ehi) return i - ninner;
  if (i + ninner >= elo && i + ninner <= ehi) return i + ninner;
  return i;    // not ours: a box received from a neighbour, left where it is
#endif
}

void RbdmkHaloExchange::pack_slab(int l, int d, int ilo, int ihi, int elo, int ehi,
                                  const RbdmkBoxField& f, std::vector<int>& ids,
                                  std::vector<RbdmkWire>& vals) const {
  const int p = f.nmode();
  const int dim[3] = {T_->level_dims(l, 0), T_->level_dims(l, 1), T_->level_dims(l, 2)};
  ids.clear();
  vals.clear();
  for (long b : f.occupied()) {
    const int i = extended_index(l, d, axis_index(b, d, dim), elo, ehi);
    if (i < ilo || i > ihi) continue;
    // Box ids are global E-grid ids and identical on every rank, so no translation is needed.
    ids.push_back((int) b);
    const size_t off = vals.size();
    vals.resize(off + (size_t) (2 * p));
    f.read_wire(b, &vals[off]);
  }
}

void RbdmkHaloExchange::pack_slab_union(int l, int d, int lo_bound, int hi_bound, int elo,
                                        int ehi, const RbdmkBoxField& f, std::vector<int>& ids,
                                        std::vector<RbdmkWire>& vals) const {
  // Both end slabs in ONE pass over occupied(), which is deduped by construction -- packing
  // them separately and concatenating would send a box twice when the two slabs overlap on a
  // narrow subdomain, and the receiver adds what it is sent.
  const int p = f.nmode();
  const int dim[3] = {T_->level_dims(l, 0), T_->level_dims(l, 1), T_->level_dims(l, 2)};
  ids.clear();
  vals.clear();
  for (long b : f.occupied()) {
    const int i = extended_index(l, d, axis_index(b, d, dim), elo, ehi);
    if (i > lo_bound && i < hi_bound) continue;
    ids.push_back((int) b);
    const size_t off = vals.size();
    vals.resize(off + (size_t) (2 * p));
    f.read_wire(b, &vals[off]);
  }
}

void RbdmkHaloExchange::sum_partials(int l, RbdmkBoxField& f) {
  last_bytes_ = 0.0;
  last_bytes_r_ = 0.0;
  last_msgs_ = 0;
  last_partners_ = 0;
  const int p = f.nmode();
  if (p <= 0) return;

  for (int d = 0; d < 3; ++d) {
    if (procgrid_[d] <= 1) continue;    // this rank spans the axis: nothing to exchange
    rbdmk_halo_plan(procgrid_[d], hops_for_level(l, d), steps_);

    // EXTENDED indices throughout: a rank at a domain face holds boxes for its wrapped-around
    // atoms at interior ids on the far side of the grid, and those must be classified by where
    // they sit relative to THIS rank, not by their raw index. Getting this wrong sends them to
    // the opposite neighbour and the rank that needs them never sees the charge.
    int c_lo, c_hi;
    ext_range(l, d, c_lo, c_hi);

    // Slab width in BOXES. The neighbour's needed set reaches `excursion + h_l` below its
    // subdomain start, and our own range already runs `excursion` past ours, so the overlap is
    // about 2*excursion/h_l + 1 boxes; +1 of slack removes any dependence on how box_range
    // rounds a subdomain edge that lands on a box boundary. A FIXED margin of 2 was wrong: it
    // is only sufficient while excursion <= h_l, which a deep tree breaks.
    //
    // The SAME slab serves every hop. A rank h hops away has its near edge (h-1) widths out,
    // so it needs a SUBSET of what the adjacent one needs; reusing the widest slab over-sends,
    // which is safe, and avoids computing anyone else's geometry.
    int margin = 1 + (int) std::ceil(2.0 * excursion_ / T_->h(l));
    if (margin < 2) margin = 2;
    const int lo_bound = c_lo + margin;    // boxes wanted by ranks below us
    const int hi_bound = c_hi - margin;    // boxes wanted by ranks above us

    // The plan contains one cyclic shift per distinct non-self peer. Repeated offsets
    // need no empty count handshake; peers reached from both directions get the union.
    // Counts still go to every planned peer even when this rank has no occupied boxes.
    //
    // PACK EACH DISTINCT SLAB ONCE PER AXIS, not once per (hop, direction). There are only
    // three possible payloads -- the high slab, the low slab, their union -- however many hops
    // the window spans, and packing copies 2p wire values per box. At |H| = 365 that is 2.9 kB
    // a box, so repacking the same slab for every hop was pure duplicated memcpy.
    bool want[4] = {false, false, false, false};
    for (const auto& step : steps_) want[step.slab] = true;
    if (want[1]) pack_slab(l, d, hi_bound, c_hi + 1, c_lo, c_hi, f, sid_hi_, sbuf_hi_);
    if (want[2]) pack_slab(l, d, c_lo - 1, lo_bound, c_lo, c_hi, f, sid_lo_, sbuf_lo_);
    if (want[3])
      pack_slab_union(l, d, lo_bound, hi_bound, c_lo, c_hi, f, sid_both_, sbuf_both_);
    const std::vector<int>* pid[4] = {nullptr, &sid_hi_, &sid_lo_, &sid_both_};
    const std::vector<RbdmkWire>* pval[4] = {nullptr, &sbuf_hi_, &sbuf_lo_, &sbuf_both_};

    // BATCHED, NON-BLOCKING. Blocking Sendrecv per (hop, direction) serialises 4k round trips
    // per axis; posting them all and waiting once leaves the latencies to overlap. The counts
    // must still go first -- the receiver has to size its buffers -- but that is one wait for
    // all of them instead of one per step. Counts are in BOXES, so they size both the id array
    // and the value array.
    const size_t nstep = steps_.size();
    send_counts_.resize(nstep);
    recv_counts_.resize(nstep);
    if (requests_.size() < 4 * nstep) requests_.resize(4 * nstep);
    int nreq = 0;
    // Explicit sources are unique within the pass, so one tag per axis and payload type
    // suffices regardless of the number of hops. Each pass completes before the next one.
    const int tag = 0x5B00 + d;
    for (size_t s = 0; s < nstep; ++s) {
      const auto& step = steps_[s];
      send_counts_[s] = (int) pid[step.slab]->size();
      recv_counts_[s] = 0;
      MPI_Irecv(&recv_counts_[s], 1, MPI_INT, rank_at(d, -step.offset), tag, comm_,
                &requests_[nreq++]);
      MPI_Isend(&send_counts_[s], 1, MPI_INT, rank_at(d, step.offset), tag, comm_,
                &requests_[nreq++]);
      ++last_msgs_;
    }
    MPI_Waitall(nreq, requests_.data(), MPI_STATUSES_IGNORE);

    // Receive DIRECTLY into the staging buffers -- one fewer full copy of the received volume
    // than bouncing through a scratch buffer. Grow-only, because vector::resize value-
    // initialises and that memset showed up in the profile.
    size_t nbox_recv = 0;
    for (size_t s = 0; s < nstep; ++s) nbox_recv += (size_t) recv_counts_[s];
    if (rid_.size() < nbox_recv) rid_.resize(nbox_recv);
    if (stage_.size() < nbox_recv * (size_t) (2 * p)) stage_.resize(nbox_recv * (size_t) (2 * p));
    nreq = 0;
    size_t boff = 0;
    for (size_t s = 0; s < nstep; ++s) {
      const auto& step = steps_[s];
      const int src = rank_at(d, -step.offset);
      const int dst = rank_at(d, step.offset);
      const int tid = 0x5C00 + d, tvl = 0x5D00 + d;
      if (recv_counts_[s] > 0) {
        MPI_Irecv(&rid_[boff], recv_counts_[s], MPI_INT, src, tid, comm_, &requests_[nreq++]);
        MPI_Irecv(&stage_[boff * (size_t) (2 * p)], recv_counts_[s] * 2 * p, RBDMK_MPI_WIRE,
                  src, tvl, comm_, &requests_[nreq++]);
        last_bytes_r_ += (double) recv_counts_[s] * (sizeof(int) + 2 * p * sizeof(RbdmkWire));
      }
      boff += (size_t) recv_counts_[s];
      if (send_counts_[s] > 0) {
        MPI_Isend(pid[step.slab]->data(), send_counts_[s], MPI_INT, dst, tid, comm_,
                  &requests_[nreq++]);
        MPI_Isend(pval[step.slab]->data(), send_counts_[s] * 2 * p, RBDMK_MPI_WIRE, dst, tvl,
                  comm_, &requests_[nreq++]);
        last_bytes_ += (double) send_counts_[s] * (sizeof(int) + 2 * p * sizeof(RbdmkWire));
        last_msgs_ += 2;    // the id array and the value array
        // Peers are unique within an axis; non-self peers on different axes
        // have different grid coordinates, so no allocation/sort is needed.
        ++last_partners_;
      }
    }
    MPI_Waitall(nreq, requests_.data(), MPI_STATUSES_IGNORE);

    // STAGED, not added as it arrives: every send in a pass must carry PRE-PASS values, or a
    // later hop forwards what an earlier one delivered and a rank's partial is counted twice.
    // The next axis pass re-reads f.occupied(), which now includes these boxes -- that is how
    // a diagonal neighbour's charge propagates.
    f.reserve_extra((long) nbox_recv);
    for (size_t i = 0; i < nbox_recv; ++i)
      f.add_wire((long) rid_[i], &stage_[i * (size_t) (2 * p)]);
  }

}

/* ------------------------------------------------------------------------------------
   Default policy: per-level choice between the two above.
--------------------------------------------------------------------------------------- */

void RbdmkAutoExchange::init(MPI_Comm comm, const RbdmkTree* tree, const int procgrid[3],
                             const int myloc[3], const int* rank_of_gridcoord,
                             const double sublo[3], const double subhi[3],
                             const double ext_min[3], double excursion) {
  halo_.init(comm, tree, procgrid, myloc, rank_of_gridcoord, sublo, subhi, ext_min, excursion);
  all_.init(comm, tree);
}

void RbdmkAutoExchange::sum_partials(int l, RbdmkBoxField& f) {
  if (halo_.legal_for_level(l)) {
    halo_.sum_partials(l, f);
    last_bytes_ = halo_.last_bytes();
    last_msgs_ = halo_.last_msgs();
    last_partners_ = halo_.last_partners();
  } else {
    all_.sum_partials(l, f);
    last_bytes_ = all_.last_bytes();
    last_msgs_ = all_.last_msgs();
    last_partners_ = all_.last_partners();
  }
}

}    // namespace LAMMPS_NS
