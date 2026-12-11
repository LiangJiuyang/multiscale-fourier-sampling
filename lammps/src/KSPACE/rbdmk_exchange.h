#ifndef LMP_RBDMK_EXCHANGE_H
#define LMP_RBDMK_EXCHANGE_H

#include <vector>

namespace LAMMPS_NS {

// Precision of box coefficients ON THE WIRE.
//
// FLOAT by default, and that is not a compromise: accumulate() already stores these
// coefficients as complex<float>, so for the sampled path the narrow wire is EXACT and the
// old double wire was converting up and back for nothing. [I2, 2026-08-13] It used to add
// "For the head path (which keeps FP64 rows for its factorised math) it costs one float
// rounding per exchanged coefficient" -- that clause is retired: production's head rows are
// FP32 too since this branch's head conversion, so the narrow wire is EXACT for both channels
// in a default build and the one-float-rounding cost applies only to a
// -DRBDMK_HEAD_FP64_ORACLE build. It halves both the bytes on
// the wire and the packing memcpy, which the 64-rank profile showed costing more than the
// arithmetic.
//
// Build with -DRBDMK_WIRE_FP64 to widen it. test/rbdmk/test_halo.cpp is compiled BOTH ways:
// the FP64 build keeps an exact 1e-13 gate on the routing algorithm, and the default build
// checks that production loses no more than float rounding.
#ifdef RBDMK_WIRE_FP64
using RbdmkWire = double;
#else
using RbdmkWire = float;
#endif

// Distributed near field: the interface between the near-field evaluator (which must stay
// MPI-free, so the standalone unit tests keep linking it) and the box-coefficient exchange
// (which is MPI, and lives in rbdmk_comm.{h,cpp}).
//
// See specs/2026-08-04-rbdmk-mpi-design.md, S3b. The near field's per-level flow is
//
//   1. bin OWNED atoms into interior level-l boxes            -> PARTIAL Q_{l,m}(B)
//   2. sum partials across ranks                              <- RbdmkBoxExchange
//   3. fill the periodic halo by phase twist                  -> complete Q on the E-grid
//   4. colleague aggregate + evaluate at owned targets
//
// Step 1 is partial because LAMMPS subdomain boundaries do not align with tree box
// boundaries, so a box straddling a boundary receives charge from several ranks and no rank
// owns it. Step 2 is therefore a sum-then-share, not a gather-to-owner.

// A per-level field of p complex coefficients per box, addressed by E-grid box id.
//
// An abstraction rather than a concrete buffer because the two evaluators store it
// differently: accumulate() keeps a dense complex<float> array indexed by box id, while
// eval_level_fast() keeps split double re/im arrays indexed by a compact slot. Both are
// deliberate (FP32 phases; O(occupied) memory), and neither should be reshaped just to be
// communicable. The virtual calls here are per BOX and only for boundary boxes, so they cost
// nothing measurable against the p-long inner loops they wrap.
//
// Values are passed as 2*nmode() doubles, (re,im) interleaved, regardless of the caller's
// storage precision. Widening to double for the wire is not an accuracy claim -- it keeps one
// format on the wire and lets an FP32 caller stay FP32.
struct RbdmkBoxField {
  virtual ~RbdmkBoxField() = default;

  // p, the number of modes in the batch.
  virtual int nmode() const = 0;

  // Box ids this rank currently holds coefficients for. MUST reflect boxes created by add(),
  // because the axis-by-axis exchange re-reads it between passes: that is how a contribution
  // from a diagonal neighbour reaches this rank in two hops.
  virtual const std::vector<long>& occupied() const = 0;

  // Whether box b currently holds coefficients.
  virtual bool has(long b) const = 0;

  // Copies box b's 2*nmode() doubles out. Only called for b with has(b).
  // DOUBLE, deliberately: these two serve the LOCAL phase twist, which runs on one rank as
  // well as many and has no reason to inherit the wire's precision.
  virtual void read(long b, double* out) const = 0;

  // Adds 2*nmode() doubles into box b, creating (zero-initialising) it if absent and
  // appending it to occupied().
  virtual void add(long b, const double* in) = 0;

  // The same two at WIRE precision, for the exchange. Separate from the pair above so that
  // narrowing is a property of the communication and not of the storage.
  virtual void read_wire(long b, RbdmkWire* out) const = 0;
  virtual void add_wire(long b, const RbdmkWire* in) = 0;

  // Hint that `n` further boxes are about to be add()ed. Storage that grows per box (the
  // compact-slot layout does) can reserve once instead of reallocating and re-zeroing on the
  // way up; measured at 4.6% of total runtime at 64 ranks before this existed. A no-op for
  // dense storage, which is why it has a default.
  virtual void reserve_extra(long) {}
};

// Sums each rank's partial box coefficients so that every rank ends up holding COMPLETE
// coefficients for every box within its targets' colleague reach.
struct RbdmkBoxExchange {
  virtual ~RbdmkBoxExchange() = default;

  // Adds the other ranks' partials into f. Collective: every rank in the communicator must
  // call it, at the same level, in the same order -- including a rank with no local atoms,
  // whose partials are simply empty.
  virtual void sum_partials(int l, RbdmkBoxField& f) = 0;

  // NOTE: there is deliberately no needed_range() here. The phase-twist halo fill is
  // restricted by the bounding box of this rank's ACTUAL target boxes, computed by the caller,
  // not by a range derived from subdomain geometry. Between reneighbour steps an owned atom
  // can drift across the periodic seam and wrap to the far side of the grid, at which point
  // "the boxes near my subdomain" and "the boxes my targets read" are different sets and a
  // geometric range silently omits the second one.
};

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_EXCHANGE_H
