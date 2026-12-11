#ifndef LMP_RBDMK_NODECOMM_H
#define LMP_RBDMK_NODECOMM_H

#include "rbdmk_exchange.h"    // RbdmkWire
#include "rbdmk_nodeown.h"     // RbdmkNodeGrid, RbdmkNodeSchedule

#include <complex>
#include <mpi.h>
#include <vector>

namespace LAMMPS_NS {

// MPI datatype matching RbdmkWire (rbdmk_exchange.h; float by default, -DRBDMK_WIRE_FP64 widens).
// Guarded rather than defined unconditionally because rbdmk_comm.h defines the same macro with
// the same body, and a translation unit is allowed to include both.
#ifndef RBDMK_MPI_WIRE
#ifdef RBDMK_WIRE_FP64
#define RBDMK_MPI_WIRE MPI_DOUBLE
#else
#define RBDMK_MPI_WIRE MPI_FLOAT
#endif
#endif

// ---------------------------------------------------------------------------------------------
// Per-axis periodic phase twist (plan Task 3a; Global Constraint 3 and 5).
//
// There are only SIX nontrivial factors per mode, not 27: the 3D phase
// exp(-i kappa . (s0*L0, s1*L1, s2*L2)) FACTORISES over axes, so the 26 nontrivial shifts of the
// +-1 stencil are all products of at most three of these six. Tabulating 27*nmode entries would
// store the same information three times over and -- much worse -- would invite a consumer to
// apply a 3D factor in ONE step, which is exactly what the 3-pass exchange cannot do: pass d
// only knows about axis d's crossing, and the product must ACCUMULATE across passes as a ghost is
// forwarded from face to edge to corner (GC 5). Six factors make that composition the only
// expressible one.
//
// Layout: tw_axis[(d*2 + sign)*nmode + m], with
//   sign 1 (nshift +1) -> exp(-i * kappa[m][d] * L[d])
//   sign 0 (nshift -1) -> exp(+i * kappa[m][d] * L[d])
// which is the same sign convention RbdmkNear::twist_factors uses for its 27-entry table
// (tw[shift] = exp(-i kappa_l . (a L0, b L1, c L2)) for shift (a,b,c)), so a value produced here
// and a value produced there never need reconciling.
//
// `kappa` is 3*nmode doubles in MODE-MAJOR order -- kappa[3*m + d] is component d of mode m --
// and must already be the LEVEL-l wavevector (2^l * kappa_0 on the dyadic chain). This function
// does no level scaling of its own: a caller that has a level-0 batch must scale before calling,
// because there is no level argument here to get wrong silently.
//
// The phase is reduced mod 2*pi in DOUBLE before the trig call. kappa.L is many multiples of
// 2*pi for large |m| (that is the whole point of a dyadic mode chain), and narrowing before the
// reduction throws away exactly the low bits that carry the answer. Same reasoning, same fix, as
// RbdmkNear::twist_factors.
//
// STANDING RED CONTROLS (GC 9; the twist rows of plan Task 5's table, implemented here because
// they are properties of THIS function and its one consumer, not of anything Task 4/5 adds):
//   -DRBDMK_RED_NO_TWIST         every factor forced to 1
//   -DRBDMK_RED_TWIST_SIGN       every factor conjugated
//   -DRBDMK_RED_TWIST_ONE_AXIS   axes 0 and 1 twisted, axis 2 forced to 1
// test/rbdmk/test_nodep2.cpp must FAIL under each; see its header for the configurations that
// detect them and the per-class (face/edge/corner) signature of each.
// ---------------------------------------------------------------------------------------------
void rbdmk_twist_axis_fp64(const double* kappa, int nmode, const double L[3],
                           std::complex<double>* tw_axis);

// ---------------------------------------------------------------------------------------------
// RbdmkNodeComm -- the executing half of the static node-owner backend: it takes the schedule
// RbdmkNodeSchedule::build produced (pure geometry, no MPI) and owns the buffers and the MPI
// calls that move coefficients around it.
//
// SCOPE: the whole per-step pipeline -- P1 (producer -> owner partial sum), P2 (owner -> owner
// ghost fill), O2I (the 27-point stencil aggregation) and P3 (owner -> consumer), sequenced by
// run(). Task 3 shipped storage + twist + P2; Task 4 added the rest.
//
// STORAGE (plan Task 3b, GC 4). Two compact arrays plus an int index map:
//
//   Qown_    bn[0]*bn[1]*bn[2] vectors, ROW-MAJOR over this rank's owned box with axis 0
//            outermost -- byte-for-byte the ordering of RbdmkNodeSchedule::owned, so owned slot s
//            IS node sched.owned[s] with no lookup. init() checks that identity rather than
//            assuming it.
//   Qghost_  one vector per extended-box cell that is NOT an owned slot.
//   cell_slot_  rn[0]*rn[1]*rn[2] ints, one per cell of the EXTENDED box (the owned box grown by
//            one node on every axis): >= 0 is an owned slot, < 0 is -(ghost slot + 1).
//
// A dense (bn+2)^3 array of coefficients was tried first in the prototype and measured 1.50x
// SLOWER on the O2I (178.2 -> 267.6 ms at level 2 / 8 ranks / width 2198, +-0.5 ms over 5
// repeats; reports/2026-08-05-rbdmk-nodeowner.md S5). The 27-point O2I working set is 9*bn^2
// vectors; widening bn from 16 to 18 pushed it from 2.53 to 2.85 MB, the wrong side of that
// machine's L2. Keeping the interior compact and paying one int indirection at the shell keeps it
// on the right side. The 1.50x is measured; the cache explanation is inferred.
//
// WHY A SEAM-CROSSING GHOST NEEDS ITS OWN SLOT (GC 4, and the one thing the prototype gets
// wrong): the prototype ALIASES a wrapped ghost cell to the interior slot of the same node when
// one rank owns a whole axis, and concludes the self-wrap "needs no copy at all". That is only
// true because the prototype's twist is the IDENTITY. Here the ghost value is phase * Q, a
// DIFFERENT number from the interior Q it wraps to, so it must have its own storage. The rule
// init() implements, exactly:
//
//   a cell gets an OWNED slot iff its node is owned by me AND its nshift is zero on all three
//   axes; otherwise it gets a GHOST slot.
//
// That rule turns out to be equivalent to "owned slot iff the cell is interior to the extended
// box" -- a shell cell either wraps (nshift != 0) or steps to a coordinate outside my own owned
// interval on that axis, and owner blocks are contiguous, so it is never mine. init() asserts the
// equivalence instead of relying on it, because the two statements are only equivalent while the
// owner blocks stay contiguous, which is an invariant of rbdmk_build_owner_axis and not of this
// file.
//
// P2, THE THREE PASSES (plan Task 3c, GC 5). Pass d exchanges the two ghost layers normal to
// axis d over a cross-section that is EXTENDED on axes < d (full [0, rn[e])) and still INTERIOR
// on axes > d ([1, bn[e]]). That is precisely what makes a face ghost arrive after one pass, an
// edge ghost after two and a corner ghost after three, each accumulating the product of the axis
// factors it crossed -- and each shell cell is written by EXACTLY ONE pass, the one at
// d = max{axes on which the cell is extremal}, so nothing is written twice and nothing is left
// unwritten.
//
// Sender and receiver in pass d are neighbours ALONG d ONLY: they share this rank's processor
// coordinate on the other two axes, hence the same owned interval and the same rn/bn there, hence
// cross-sections that line up element for element. That is why no id and no count ever goes on
// the wire (GC 10) -- both ends derive the same size and the same walk order from the same static
// geometry.
//
// THE SEAM FACTOR IS THE RECEIVER'S BUSINESS (GC 5). Nothing about a shift or a phase is ever
// sent. My LOW ghost layer (u_d == 0) crossed the seam iff seam_lo[d] -- my block is the FIRST in
// axis d's active-owner ring, so blo[d] == 0 and the layer's raw coordinate is -1, nshift -1 --
// and then the whole received layer is scaled by tw_axis[(d*2 + 0)*nmode + m]. My HIGH ghost
// layer (u_d == rn[d]-1) crossed iff seam_hi[d], nshift +1, factor tw_axis[(d*2 + 1)*nmode + m].
// Uniformly, on receive, to the entire layer.
//
// ax_self[d] (EXACTLY ONE active owner on axis d -- not procgrid[d] == 1) sends no message: my
// two ghost layers are my own opposite interior layers, scaled by those same two factors. Both
// faces are packed before either is written back -- not to avoid an alias (the source layers
// u_d in {1, bn_d} and the written layers u_d in {0, bn_d+1} are disjoint at every block
// thickness), but because the spec asks for that order and because it keeps the self branch the
// same shape as the message branch, so the two cannot drift apart. See p2() for the full note.
// A rank with an empty owned box (bn[d] == 0 on any axis) has no extended box and takes no part
// in P2 at all; no rank with a box can name it as a ring neighbour, since ring neighbours are by
// construction active coordinates, so there is no deadlock to avoid.
//
// P1 AND P3, THE ROUTE PASSES (plan Task 4a). Both walk RbdmkNodeSchedule::routes, and EVERY
// index in a route is LOCAL to the rank holding it (rbdmk_nodeown.h's RbdmkNodeRoute comment --
// an earlier design flipped local/remote meaning per entry and silently produced wrong nodes):
//   P1  pack `partial(up_touch[k])` -> send;  receive -> ACCUMULATE into `Qown_[down_owned[k]]`.
//   P3  pack `Iown_[down_owned[k]]`  -> send;  receive -> OVERWRITE `incoming(up_touch[k])`.
// The peer's k-th entry names the same node as mine because both ends derive their order (ascending
// global node id) from the same static `ax[3]` geometry, so nothing but payload goes on the wire
// (GC 10). The self route (peer == my rank) is present in `routes` exactly like any other and is
// executed as a local copy/accumulate with no MPI call at all -- a node I both own and touch goes
// through the SAME partial()/incoming() interface as any other, it just travels zero hops.
//
// P1 accumulates at WIRE precision, directly into Qown_, and that is deliberate rather than an
// oversight. Two precedents in the shipped halo path, of which only the second is unconditional
// -- the distinction matters, because the obvious first answer ("sum_partials already does it")
// turns out not to be true on its own:
//   - NOT a precedent by itself: RbdmkHaloExchange::sum_partials and
//     RbdmkAllreduceExchange::sum_partials both merely delegate to RbdmkBoxField::add_wire, so the
//     accumulation precision is the FIELD's, not theirs. DenseFloatField::add_wire
//     (rbdmk_near.cpp) narrows and accumulates at wire precision, exactly as here;
//     SlotDoubleField::add_wire widens to double instead. So the existing code does it both ways
//     depending on which field is in play.
//   - A genuine, unconditional precedent: RbdmkAllreduceExchange::sum_partials also performs
//     MPI_Allreduce(..., RBDMK_MPI_WIRE, MPI_SUM, ...) (rbdmk_comm.cpp), which is a CROSS-RANK
//     summation carried out at wire precision regardless of field type. That is the same
//     operation P1 performs, at the same precision, on the same wire type.
// Not widening here is also what keeps `Qown_` a single array P2 can pack and ship without a
// conversion pass. MEASURED consequence, over test_nodecomm.cpp's whole sweep (1848
// configurations, np up to 24): worst relative error on the float wire 1.6e-7 for Q and 1.1e-7
// for I, against a 1e-5 gate -- a ~60x margin on the Q COLUMN specifically (owned slots, P1's own
// output), the one this choice actually governs; on the FP64 wire 5.6e-16 and 7.6e-16 against
// 1e-12.
//
// RECONCILED, TASK 6 (an earlier revision of this note and an earlier revision of the project
// report read as if they disagreed -- "~60x" here against "~50x" there -- and did not; they name
// two DIFFERENT gate columns of the SAME sweep; see
// docs/superpowers/reports/2026-08-06-pdmk-nodeowner-step12.md Sec5.1 for the reconciliation in
// full). test_nodecomm.cpp additionally reports Qc, every extended-box cell (owned AND ghost)
// against phase*Q_ref of the wrapped node -- a P2 localiser, not a P1 one. Its worst float-wire
// value over the same 1848 configurations is 2.0e-7 (np=8), a ~50x margin against the same 1e-5
// gate. Both numbers are correct measurements of the same build; neither supersedes the other.
// State the column when quoting either: "~60x on Q" (this paragraph, P1's accumulate) or "~50x on
// Qc" (step12.md Sec2.1 and Sec5.1, P2's ghost fill).
//
// O2I (plan Task 4, required-order item 8). I(A) = sum over the 27 offsets delta of
// [prod_d twist_d(nshift_d)] * Q(wrapped node), with the translation operator T == 1.
// IT IS A PLAIN 27-POINT SUM OVER THE EXTENDED BOX, WITH NO TWIST APPLIED HERE. The phases were
// already applied by P2, on receive, to whole ghost layers: after p2() every extended-box cell
// holds exactly `prod_d twist_d(nshift_d(raw_d)) * Q(w)` for its own position -- an owned
// (interior) cell has nshift 0 on every axis and holds a bare Q; a shell cell was written by the
// single pass d = max{axes on which it is extremal} and carries the product of the axis factors
// accumulated over the passes that forwarded it. Applying a second twist during O2I would square
// the phase on every seam-crossing neighbour. The accumulator is FP64 (a scratch of 2*nmode
// doubles allocated in init()) even on the float wire, so the 27-term sum itself costs one
// rounding at the store and not 27.
//
// run() -- THE PER-STEP SEQUENCE AND THE BUFFER LIFECYCLE (plan Task 4a, verbatim):
//
//   BEFORE run()   the caller clears or OVERWRITES EVERY partial entry -- unused touch nodes must
//                  be zero -- and accumulates each local particle's contribution into the partial
//                  of the node its CURRENT position falls in. Note the caller's partials live in
//                  partial(), NOT in Qown_: stage 1 below clears Qown_, so anything written there
//                  before run() is destroyed.
//   INSIDE run()   (1) clear owned Q; (2) P1 and sum partials; (3) clear ghost storage; (4) P2;
//                  (5) clear incoming; (6) O2I; (7) P3.
//   AFTER run()    incoming(touch_index) is valid for EVERY touch node -- P1's up_touch lists
//                  partition [0, ntouch), so every entry is written exactly once by P3 and none is
//                  left stale. Owned Q (owned_vec) and the ghost buffers (ghost_vec/cell_vec)
//                  remain readable, as does the per-owned-node result (result_vec). No allocation
//                  occurred.
//
// The object IS REUSABLE ACROSS TIMESTEPS -- that is the point of allocating in init(). `nmode` is
// FIXED after init(), so an exact-head batch and a sampled batch use SEPARATE RbdmkNodeComm
// objects, each of fixed width. A repeated call REQUIRES the caller to refill all partials first:
// run() clears Qown_ and incoming_ but deliberately does NOT clear partial_, because the caller
// has to visit every entry anyway to write its own contributions and a second full pass over the
// same array would be pure cost.
//
// ALLOCATION: every buffer is allocated in init(). p2() allocates nothing -- not even an
// MPI_Request array, which is four entries on the stack (GC 10, acceptance-14). run() allocates
// nothing either: the P1/P3 route buffers, the MPI_Request array (2 per route) and the O2I
// accumulator all come from init().
//
// STANDING RED CONTROLS OWNED BY THIS FILE'S TASK-4 HALF (GC 9; three rows of plan Task 5's
// table). Each is compiled in with -D and must make test/rbdmk/test_nodecomm.cpp exit non-zero:
//   -DRBDMK_RED_DROP_PRODUCER  P1 omits ONE producer: the first non-self route's received
//                              partials are never accumulated. Needs a node with >= 2 touching
//                              ranks. Observed to break `Q` (and everything downstream of it) in
//                              EVERY configuration at np = 2, 4, 8 and 12.
//   -DRBDMK_RED_DROP_CONSUMER  P3 omits ONE consumer: the first non-self route's received results
//                              are never written into incoming(). Needs a local atom whose node is
//                              owned by that peer. Observed to leave `Q` and the owned-node `I`
//                              CORRECT and break only `incoming`, the energy and the force, in
//                              every configuration at np = 2, 4, 8 and 12 -- which is exactly the
//                              localisation the gate's separate per-stage error columns exist for.
//   -DRBDMK_RED_NO_P2          run() skips p2() entirely, so every ghost stays at the zero stage 3
//                              wrote and every owned node whose 27-stencil reaches outside the
//                              owned box loses those terms. Fires in every configuration at every
//                              world size INCLUDING np = 1, where the periodic wrap is still a
//                              ghost fill.
// KNOWN BLIND SPOT, recorded rather than passed over: at np = 1 there is only the self route, so
// DROP_PRODUCER and DROP_CONSUMER cannot fire and test_nodecomm.cpp exits 0 under both. They are
// controls on the MESSAGE paths, and at one rank there are none. Any np >= 2 detects them.
//
// The messages are still posted and completed under DROP_PRODUCER/DROP_CONSUMER -- only the
// unpack is skipped -- so the control changes the answer without changing the message pattern and
// cannot be mistaken for a deadlock.
//
// LIFETIME: init() stores a POINTER to the schedule and reads it on every p2(), p1() and p3() --
// the ring fields for P2, `routes` for P1/P3. The schedule must outlive this object and must not
// be rebuilt underneath it; rebuild the schedule, then call init() again. A copy would be cheap
// for the ring fields but not for `routes`, which is read on every step, so one rule for both.
// init() caches only what it can validate against the schedule (sizes, offsets, self_route_);
// the index lists themselves are never copied.
// ---------------------------------------------------------------------------------------------
class RbdmkNodeComm {
 public:
  // Sizes every buffer and builds the extended-box index map. Safe to call again (e.g. after a
  // schedule rebuild): every array is reassigned, nothing accumulates.
  //
  // `nmode` is FIXED for the lifetime of the object between init() calls -- an exact-head batch
  // and a sampled batch use two separate RbdmkNodeComm objects, each of fixed width, because a
  // width that can change per step is a width that must be re-allocated per step.
  //
  // `tw_axis` is 6*nmode complex<double> in rbdmk_twist_axis_fp64's layout; it is COPIED, so the
  // caller's array need not outlive the call.
  //
  // `comm` is the communicator every P2 message travels on, and the schedule's peer ranks must be
  // ranks IN IT (RbdmkNodeSchedule::build's `rank_of_gridcoord` maps to whatever rank space the
  // caller chose; that choice and this communicator have to be the same one).
  //
  // Throws std::runtime_error if the schedule's owned box and `owned` list disagree, or if the
  // owned/ghost classification does not come out equivalent to interior/shell -- both are
  // invariants of the geometry layer, and a violation means the schedule is not one this
  // exchange can execute, which is worth a loud failure rather than silently wrong ghosts. A
  // throw leaves the object HALF-BUILT (some arrays reassigned, some not); it is not recoverable
  // and must not be caught and retried -- every one of these conditions means the geometry is
  // wrong, not that this call was.
  void init(const RbdmkNodeGrid& g, const RbdmkNodeSchedule& sched, int nmode,
            const std::complex<double>* tw_axis, MPI_Comm comm);

  // P2: fill every ghost slot with (product of the axis factors it crossed) * Q(wrapped node).
  // Collective over the ring neighbours only -- NOT over `comm` as a whole. A rank with an empty
  // owned box returns immediately and sends nothing, which is safe precisely because no rank can
  // have it as a ring neighbour.
  //
  // Reads owned slots, writes ghost slots, touches nothing else. Every ghost slot is written, so
  // there is no need to clear the ghost array first (Task 4's run() will clear it anyway, to keep
  // the documented state transitions honest if a future pass stops covering the whole shell).
  void p2();

  // One full step: clear owned Q, P1, clear ghosts, P2, clear incoming, O2I, P3. See the class
  // comment's run() section for the exact contract on either side of the call -- in particular
  // that the caller must have written EVERY partial() entry (zero included) beforehand, and must
  // do so again before a second call.
  //
  // Collective over `comm_`'s route peers and P2's ring neighbours. A rank with an empty owned box
  // still takes full part in P1 and P3 (it produces partials and consumes results); only P2 and
  // O2I are no-ops for it.
  void run();

  // ---- Task 4 accessors: the caller writes partial() before run(), reads incoming() after ------
  // Both are indexed by POSITION IN RbdmkNodeSchedule::touch -- the same index space, so a caller
  // that knows a node's touch index needs no second lookup -- and each holds 2*nmode
  // wire-precision reals, (re,im) interleaved, exactly like owned_vec/ghost_vec.
  int ntouch() const { return ntouch_; }
  RbdmkWire* partial(int k) { return &partial_[(size_t) k * w2_]; }
  const RbdmkWire* partial(int k) const { return &partial_[(size_t) k * w2_]; }
  RbdmkWire* incoming(int k) { return &incoming_[(size_t) k * w2_]; }
  const RbdmkWire* incoming(int k) const { return &incoming_[(size_t) k * w2_]; }
  RbdmkWire* partial_data() { return partial_.data(); }
  RbdmkWire* incoming_data() { return incoming_.data(); }

  // The O2I result on OWNED slot s (same slot numbering as owned_vec, i.e. s IS
  // RbdmkNodeSchedule::owned[s]). This is what P3 ships; exposed so a gate can localise a failure
  // to O2I rather than to P3's delivery.
  const RbdmkWire* result_vec(int s) const { return &Iown_[(size_t) s * w2_]; }
  RbdmkWire* result_vec(int s) { return &Iown_[(size_t) s * w2_]; }
  RbdmkWire* result_data() { return Iown_.data(); }

  // ---- accessors: the caller fills owned slots before, and reads any slot after ---------------
  bool have_box() const { return have_box_; }
  int bn(int d) const { return bn_[d]; }
  int rn(int d) const { return rn_[d]; }      // bn[d] + 2, or 0 with no box
  int blo(int d) const { return blo_[d]; }    // node coordinate of interior cell u_d == 1
  int nowned() const { return nowned_; }
  int nghost() const { return nghost_; }

  // Row-major offset of an extended-box cell, u_d in [0, rn[d]). THE CELL ACCESSORS BELOW ARE
  // ONLY MEANINGFUL WHEN have_box() -- a rank that owns nothing has rn[d]==0 and an empty index
  // map, so there is no cell to name. Callers must branch on have_box() first; this is not
  // checked per call, because the whole point of the map is to be an indirection cheap enough to
  // sit in front of the O2I's inner loop.
  long cell_off(int u0, int u1, int u2) const {
    return ((long) u0 * rn_[1] + u1) * rn_[2] + u2;
  }
  // >= 0: owned slot. < 0: ghost slot -(v+1). See the class comment for the assignment rule.
  int cell_slot(int u0, int u1, int u2) const { return cell_slot_[(size_t) cell_off(u0, u1, u2)]; }

  RbdmkWire* owned_vec(int s) { return &Qown_[(size_t) s * w2_]; }
  const RbdmkWire* owned_vec(int s) const { return &Qown_[(size_t) s * w2_]; }
  RbdmkWire* ghost_vec(int s) { return &Qghost_[(size_t) s * w2_]; }
  const RbdmkWire* ghost_vec(int s) const { return &Qghost_[(size_t) s * w2_]; }

  // Vector of an extended-box cell, resolving the owned/ghost split. 2*nmode wire-precision
  // reals, (re,im) interleaved.
  RbdmkWire* cell_vec(int u0, int u1, int u2) {
    const int s = cell_slot(u0, u1, u2);
    return s >= 0 ? owned_vec(s) : ghost_vec(-s - 1);
  }
  const RbdmkWire* cell_vec(int u0, int u1, int u2) const {
    const int s = cell_slot(u0, u1, u2);
    return s >= 0 ? owned_vec(s) : ghost_vec(-s - 1);
  }

  // Bulk handles, for a caller that wants to zero or poison a whole array without a slot loop.
  RbdmkWire* owned_data() { return Qown_.data(); }
  RbdmkWire* ghost_data() { return Qghost_.data(); }

  // Cross-section cell count of pass d -- the number of VECTORS in one axis-d face message.
  // Exposed for the structural counters plan Task 6b asks for, and used by the gate to check the
  // face sizes are what the geometry says they should be.
  int face_cells(int d) const { return nface_[d]; }

 private:
  // Packs / unpacks the pass-d cross-section at layer u_d == ud, walking the two other axes in
  // ascending-axis, row-major order. The SAME order on both ends is what lets the wire carry
  // payload only. `tw` null means no seam factor; otherwise nmode complex<double> applied to
  // every vector in the layer, in FP64 regardless of the wire's precision.
  void pack_layer(int d, int ud, RbdmkWire* buf) const;
  void unpack_layer(int d, int ud, const RbdmkWire* buf, const std::complex<double>* tw);
  void layer_bounds(int d, int lo[3], int hi[3]) const;

  // The three run() stages that are not p2(). Private because the documented state transitions
  // only hold for the whole sequence: o2i() before p2() reads stale ghosts, p3() before o2i()
  // ships stale results, and neither failure is visible from outside.
  void p1();
  void o2i();
  void p3();

  const RbdmkNodeSchedule* sch_ = nullptr;
  MPI_Comm comm_ = MPI_COMM_NULL;
  // My rank in comm_. P2 never needs it (the ring neighbours are absolute ranks and the self
  // case is ax_self, not a self-message), and it is used only for init()'s "a ring neighbour is
  // never me" precondition -- but Task 4's P1/P3 must compare it against RbdmkNodeRoute::peer to
  // recognise the self route, so it is cached here rather than re-queried per step.
  int me_ = -1;
  int p_ = 0;
  size_t w2_ = 0;    // 2*p_, reals per vector
  bool have_box_ = false;
  int blo_[3] = {0, 0, 0}, bn_[3] = {0, 0, 0}, rn_[3] = {0, 0, 0};
  int nowned_ = 0, nghost_ = 0;
  int nface_[3] = {0, 0, 0};

  std::vector<int> cell_slot_;
  std::vector<RbdmkWire> Qown_, Qghost_;
  std::vector<std::complex<double>> tw_;                // 6*p_, rbdmk_twist_axis_fp64's layout
  std::vector<RbdmkWire> face_s_[3][2], face_r_[3][2];  // [axis][0 = toward -d, 1 = toward +d]

  // ---- Task 4 state ---------------------------------------------------------------------------
  int ntouch_ = 0;
  // Index into sch_->routes of the route whose peer is me_, or -1 if this rank owns nothing it
  // touches (an empty-owned-box rank has no self route at all: `routes` only ever gets an entry
  // for a peer that owns a node I touch or touches a node I own, and such a rank owns none).
  // Cached in init() so neither p1() nor p3() has to scan for it per step.
  int self_route_ = -1;
  std::vector<RbdmkWire> partial_, incoming_, Iown_;
  // ONE flat buffer per role, sliced by per-route offsets, rather than a vector-of-vectors: one
  // allocation instead of one per route, and the offsets are what make "no allocation in run()"
  // checkable by inspection. rbuf_up_ is P1's SEND staging and P3's RECEIVE landing (both sized
  // by up_touch); rbuf_down_ is P1's RECEIVE landing and P3's SEND staging (both sized by
  // down_owned). P1 completes entirely before P3 begins, so the double duty never overlaps within
  // one run() call.
  //
  // NEITHER BUFFER IS CLEARED BETWEEN run() CALLS (accepted, see the report's known-and-accepted
  // register) -- and the failure mode that would follow from a length mismatch is stronger than
  // "stale tail data from the previous step": because rbuf_up_ is P1's OWN send staging for THIS
  // step as well as P3's receive landing, a P3 receive shorter than what P1 just wrote into that
  // same buffer would deliver THIS STEP's own P1 partials -- not some earlier step's leftovers --
  // into incoming() as if they were P3's results. Unreachable today: RbdmkNodeSchedule's route
  // symmetry invariant (rbdmk_nodeown.h) fixes up_cnt_/down_cnt_ to the same length on both ends
  // of every route for the lifetime of one schedule, so no P3 receive is ever shorter than the P1
  // send that used the same slice.
  std::vector<RbdmkWire> rbuf_up_, rbuf_down_;
  std::vector<size_t> up_off_, down_off_;    // element offsets into rbuf_up_ / rbuf_down_
  std::vector<int> up_cnt_, down_cnt_;       // VECTORS (not reals) per route
  std::vector<MPI_Request> req_;             // 2 per route: one recv, one send
  std::vector<double> acc_;                  // 2*p_ FP64 O2I accumulator
};

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_NODECOMM_H
