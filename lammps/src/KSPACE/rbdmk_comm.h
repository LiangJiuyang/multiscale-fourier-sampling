#ifndef LMP_RBDMK_COMM_H
#define LMP_RBDMK_COMM_H

#include "rbdmk_exchange.h"
#include "rbdmk_halo_plan.h"
#include "rbdmk_tree.h"

#include <climits>
#include <cmath>
#include <mpi.h>
#include <vector>

namespace LAMMPS_NS {

// MPI datatype matching RbdmkWire (rbdmk_exchange.h, float by default).
#ifdef RBDMK_WIRE_FP64
#define RBDMK_MPI_WIRE MPI_DOUBLE
#else
#define RBDMK_MPI_WIRE MPI_FLOAT
#endif

// Distributed near-field box-coefficient exchange (specs/2026-08-04-rbdmk-mpi-design.md, S3b).
//
// LAMMPS-free ON PURPOSE: it takes the decomposition as plain numbers (procgrid, procneigh,
// sublo/subhi) rather than reaching into Comm/Domain, so test/rbdmk/test_halo.cpp can drive it
// under mpirun with a SYNTHETIC decomposition and check it against a brute-force global sum.
// That test is the gate; a gate that can only run inside a full MD step is a gate that gets
// skipped.

// ---------------------------------------------------------------------------------------
// Reference policy: reduce the whole level-l grid across all ranks.
//
// O(nbox_l * p) communication, so NOT the production answer -- it exists because it is
// unarguably correct (every rank ends holding the total for every box), which makes it the
// oracle the halo exchange is gated against at the SAME rank count. Comparing the halo only
// against a 1-rank run would confound an exchange bug with every other difference between
// serial and parallel.
//
// It is also the honest fallback for coarse levels, where the grid is small ((nroot+2)^3 = 216
// boxes at nroot=4) and a halo's 26 messages can cost more than the reduce (design §2). Which
// side of that crossover a level sits on is measured (S5), not assumed.
class RbdmkAllreduceExchange : public RbdmkBoxExchange {
 public:
  void init(MPI_Comm comm, const RbdmkTree* tree);
  void sum_partials(int l, RbdmkBoxField& f) override;

  // Bytes moved by the last sum_partials() call (send volume, this rank).
  double last_bytes() const { return last_bytes_; }
  // One collective, whose internal message count is the MPI implementation's business. Reported
  // as 1 so the scheme comparison in test/rbdmk/bench_nodeowner.cpp has a defined number; that
  // benchmark says so in its output rather than pretending this is comparable to a point-to-
  // point count.
  int last_msgs() const { return 1; }
  int last_partners() const { return npart_; }
  double last_bytes_recv() const { return last_bytes_; }

 private:
  MPI_Comm comm_ = MPI_COMM_NULL;
  const RbdmkTree* T_ = nullptr;
  std::vector<RbdmkWire> buf_, own_;
  double last_bytes_ = 0.0;
  int npart_ = 0;
};

// ---------------------------------------------------------------------------------------
// Production policy: three-pass axis-by-axis exchange over a k-hop window per axis.
//
// WHY THREE PASSES REACH THE WHOLE BLOCK. Pass x leaves every rank holding the sum of its own
// and its 2k x-neighbours' partials, for every box in its region. Pass y then ships THAT
// (already x-summed) data along y, so after it a rank holds the sum over the (2k+1)^2 (x,y)
// block of ranks; pass z completes (2k+1)^3. A diagonal neighbour's charge therefore arrives
// in two or three hops and no 26-neighbour map is ever built. Every send in a pass uses the
// PRE-PASS values, so each rank's partial enters the window sum exactly once.
//
// WHY k HOPS AND NOT ONE. A rank must hold complete coefficients for every box within one
// colleague step (h_l) of a box its own atoms occupy, and both its targets and the contributing
// ranks may sit `excursion` outside their nominal subdomains -- so a contributing rank can be
// 2*(h_l + excursion) away. With one hop that demands subdomains of 2*rc at level 0, capping
// the rank count at nroot/2 per AXIS: 8 ranks total in the nz=4 water geometry, which is not a
// distributed solver. Measured, live, at rc=10 on 51345-atom water: 27 ranks with the halo beat
// 64 ranks with the whole-grid fallback by 1.34x, i.e. scaling ran BACKWARDS past the point
// where one hop stopped being enough. k = ceil(2*(h_l+excursion)/width) hops removes that.
// When the window wraps (2k+1 > procgrid[d]) several offsets land on the SAME rank; the pass
// collapses to one message per DISTINCT partner, which also handles a two-rank axis without a
// special case. It is always slabs between neighbours, never the whole grid.
//
// WHY NO INDEX TRANSLATION ON THE WIRE. Box ids are global E-grid ids, identical on every
// rank, so a message is just (id, values) pairs and the receiver adds by id. The periodic seam
// needs no special case: the rank at x=0 sends its lowest interior boxes to its -x face
// neighbour, which IS the rank at x=box (procneigh wraps for a periodic axis), and that rank
// stores them at their true interior ids -- exactly where its own phase twist will later read
// them as the source for its high-x pad. The twist stays a local operation; the exchange never
// applies it.
//
// OVER-SENDING IS SAFE, UNDER-SENDING IS NOT. The send slabs are derived from THIS rank's own
// subdomain with a margin, never from a neighbour's geometry. A box sent to a rank that does
// not need it just carries a correct partial sum it never reads; the three passes still sum
// each rank's partial exactly once, because the per-axis sums are over disjoint rank sets.
class RbdmkHaloExchange : public RbdmkBoxExchange {
 public:
  // myloc / rank_of_gridcoord: this rank's position in the 3D process grid, and a flattened
  // map from grid coordinates to rank, indexed (i*procgrid[1] + j)*procgrid[2] + k. In LAMMPS
  // that is `comm->grid2proc` flattened; the standalone test builds its own. It is what lets
  // the exchange reach a rank TWO hops away, which procneigh alone cannot express.
  //
  // ext_min[d] is the smallest subdomain extent along axis d over ALL ranks, and excursion the
  // largest distance any owned atom lies outside its own subdomain. Both global, so every rank
  // reaches the same conclusion in hops_for_level()/legal_for_level() without communicating.
  //
  // EXCURSION IS NOT OPTIONAL. LAMMPS migrates atoms and applies PBC only on reneighbour
  // steps; in between, verlet.cpp does forward_comm() alone, and neighbor.cpp says outright
  // that owned atoms may have moved outside their processor domain. So on most steps some
  // owned atoms sit outside [sublo,subhi) and some sit outside the periodic box entirely.
  // Every range below is widened by it.
  void init(MPI_Comm comm, const RbdmkTree* tree, const int procgrid[3], const int myloc[3],
            const int* rank_of_gridcoord, const double sublo[3], const double subhi[3],
            const double ext_min[3], double excursion);

  // How many rank hops along axis d the exchange must reach at level l.
  //
  // Reach, accumulated outward from this rank's subdomain:
  //   + excursion    a target of mine may sit that far outside my subdomain
  //   + h_l          its box extends that far past it
  //   + h_l          a colleague of that box extends one more box
  //   + excursion    a source atom in that colleague box may be owned by a rank whose own
  //                  subdomain is that much further away again
  // so a contributing RANK's subdomain can be 2*(h_l + excursion) away, which is
  // ceil(2*(h_l + excursion) / width) hops.
  //
  // ONE hop is the classic face exchange. Allowing more is what removes the cap this
  // otherwise imposes on rank count: at h_0 = rc, one hop needs subdomains of 2*rc, i.e. at
  // most nroot/2 ranks per axis. Since h_l = rc*2^-l, coarse levels are the demanding ones.
  int hops_for_level(int l, int d) const {
    if (procgrid_[d] <= 1) return 0;
    const double reach = 2.0 * (T_->h(l) + excursion_);
    int k = (int) std::ceil(reach / ext_min_[d] - 1e-9);
    return k < 1 ? 1 : k;
  }

  // ALWAYS complete, at every level, for a brick decomposition. Where the k-hop window fits in
  // the axis the exchange is hop-by-hop; where it does not, sum_partials falls back to
  // exchanging with every rank on that axis exactly once, which is exact by construction. The
  // predicate is kept because RbdmkAutoExchange is written against it and a future backend may
  // have a genuine restriction -- but the whole-grid reduce is now a SPEED option, not a
  // correctness requirement.
  bool legal_for_level(int) const { return true; }

  void sum_partials(int l, RbdmkBoxField& f) override;

  double last_bytes() const { return last_bytes_; }
  double last_bytes_recv() const { return last_bytes_r_; }
  // Point-to-point sends posted by the last sum_partials(), and the number of DISTINCT ranks
  // they went to. Instrumentation only -- nothing in the exchange reads them. They exist
  // because bytes alone cannot tell a latency-bound coarse level from a bandwidth-bound fine
  // one, and the coarse levels are where this scheme is suspected of degenerating.
  int last_msgs() const { return last_msgs_; }
  int last_partners() const { return last_partners_; }

  // This rank's EXTENDED E-grid index range along axis d: box_range over the subdomain grown
  // by the excursion, WITHOUT wrapping. For a rank at a domain face this runs into the pad,
  // which is the point -- the pad slots are where its wrapped-around targets and their
  // colleagues live, and keeping the range contiguous there is what lets needed_range stay a
  // single interval.
  void ext_range(int l, int d, int& lo, int& hi) const;

 private:
  // Maps an interior E-grid index to the representative in this rank's extended range: the
  // same periodic box, offset by 0 or +-ninner. A box a rank contributes to always has one
  // (its atoms put it there); a box received from a neighbour may not, and is then left where
  // it is. Without this a rank at x=box would classify a box holding its own wrapped-around
  // atom as belonging to its LOW slab and ship it to the wrong neighbour.
  int extended_index(int l, int d, int i, int elo, int ehi) const;

  // Packs every held box whose axis-d EXTENDED index is in [ilo,ihi] into PARALLEL arrays:
  // box ids as int, coefficients as 2p wire values each.
  //
  // Separate arrays rather than interleaved (id, values) records, because the wire is float by
  // default and a float cannot hold a box id exactly past 2^24 -- a depth-3 tree at nroot=32
  // already exceeds that. Ids get their own int array; the extra message rides in the same
  // non-blocking batch, so it costs no additional latency.
  void pack_slab(int l, int d, int ilo, int ihi, int elo, int ehi, const RbdmkBoxField& f,
                 std::vector<int>& ids, std::vector<RbdmkWire>& vals) const;

  // Both end slabs at once, for a partner reached from both directions (a wrapped window, or a
  // two-rank axis). One pass over occupied() so the union is deduped by construction.
  void pack_slab_union(int l, int d, int lo_bound, int hi_bound, int elo, int ehi,
                       const RbdmkBoxField& f, std::vector<int>& ids,
                       std::vector<RbdmkWire>& vals) const;

  // Rank at this rank's grid position offset by `off` along axis d, wrapped. The wrap is what
  // makes the periodic seam an ordinary neighbour.
  int rank_at(int d, int off) const;

  MPI_Comm comm_ = MPI_COMM_NULL;
  int me_ = 0;
  const RbdmkTree* T_ = nullptr;
  int procgrid_[3] = {1, 1, 1};
  int myloc_[3] = {0, 0, 0};
  std::vector<int> rank_map_;    // (i*procgrid[1] + j)*procgrid[2] + k -> rank
  double sublo_[3] = {0, 0, 0}, subhi_[3] = {0, 0, 0};
  double ext_min_[3] = {0, 0, 0};
  double excursion_ = 0.0;

  std::vector<int> sid_lo_, sid_hi_, sid_both_, rid_;
  std::vector<RbdmkWire> sbuf_lo_, sbuf_hi_, sbuf_both_;
  std::vector<RbdmkHaloStep> steps_;
  std::vector<int> send_counts_, recv_counts_;
  std::vector<MPI_Request> requests_;
  // Boxes received during one axis pass, folded into the field only after the pass completes.
  // Adding them as they arrive would let hop h+1 forward what hop h delivered, counting a
  // rank's partial more than once.
  std::vector<RbdmkWire> stage_;
  double last_bytes_ = 0.0, last_bytes_r_ = 0.0;
  int last_msgs_ = 0, last_partners_ = 0;
};

// ---------------------------------------------------------------------------------------
// Default policy: halo where it is complete, whole-grid reduce where it is not, decided PER
// LEVEL.
//
// The design (§2) predicted a per-level policy would be wanted for SPEED -- coarse levels have
// few boxes and a 26-message halo can cost more than reducing them. It turns out to be needed
// for CORRECTNESS first: a face-neighbour exchange is only complete when subdomains are at
// least 2*h_l wide, so without this the usable rank count would be capped at nroot/2 per axis
// (8 ranks total in the nz=4 water geometry), which is not a distributed solver.
//
// The choice is made from a GLOBAL minimum extent, so every rank picks the same policy for the
// same level without an extra collective to agree.
class RbdmkAutoExchange : public RbdmkBoxExchange {
 public:
  void init(MPI_Comm comm, const RbdmkTree* tree, const int procgrid[3], const int myloc[3],
            const int* rank_of_gridcoord, const double sublo[3], const double subhi[3],
            const double ext_min[3], double excursion);

  void sum_partials(int l, RbdmkBoxField& f) override;

  bool halo_at(int l) const { return halo_.legal_for_level(l); }
  int hops_at(int l, int d) const { return halo_.hops_for_level(l, d); }
  double last_bytes() const { return last_bytes_; }
  int last_msgs() const { return last_msgs_; }
  int last_partners() const { return last_partners_; }

 private:
  RbdmkHaloExchange halo_;
  RbdmkAllreduceExchange all_;
  double last_bytes_ = 0.0;
  int last_msgs_ = 0, last_partners_ = 0;
};

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_COMM_H
