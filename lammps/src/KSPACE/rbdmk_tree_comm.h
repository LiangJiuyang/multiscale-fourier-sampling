#ifndef LMP_RBDMK_TREE_COMM_H
#define LMP_RBDMK_TREE_COMM_H

// MPI stages of the tree-based near-field backend
// (specs/2026-08-07-tree-nearfield-mpi). Two stages exist so far:
//
//   reduce_leaves (Task 2)  the sparse producer -> leaf-representative exchange
//     that turns per-rank PARTIAL leaf blocks (RbdmkNear's injectors, one block
//     per leaf an atom of mine fell into) into COMPLETE leaf payloads existing
//     exactly once in the world.
//   upward (Task 3)         the hierarchical child -> parent reduction that turns
//     those leaf payloads into the complete per-level coefficient fields Q(l),
//     each existing exactly once in the world on the level-l node's owner.
//   lateral (Task 4)        the SAME-LEVEL outgoing -> incoming (O2I) stage that
//     turns Q(l) into I(l), the 3x3x3 colleague sum over the PERIODICALLY WRAPPED
//     interior node grid with the production twist factors on the wrapped terms.
//   downward (Task 5)       the parent -> child routing that turns the per-level
//     I(l) into the accumulated incoming payload J(l): a node's own I block
//     concatenated after all its ancestors' -- pure copying, no arithmetic.
//   scatter_leaves (Task 5) the exact REVERSE of the injection messages: the
//     near-leaf owner sends each leaf's full J payload back to precisely the
//     ranks that sent partials for that leaf THIS STEP.
//
// NO PARTICLE DATA BEYOND INJECTION [S0]. reduce_leaves takes leaf ids and
// blocks; upward, lateral, downward and scatter_leaves take nothing at all
// beyond a level and the twist table. None of them reads a coordinate, a
// subdomain bound, or an atom count -- after leaf injection the particle
// decomposition has no further influence on the pipeline, and that is a
// structural property of these signatures, not a convention.
//
// TWO CLASSES, AND WHY [D5/R2]. RbdmkTreeSchedule holds the topology: peer
// lists, wrapped-interval schedules, owned boxes, the region coverage. All of it is
// independent of the coefficient scalar AND of the number of modes p, so it is
// built ONCE per (geometry, excursion coverage) and shared by both channels.
// RbdmkTreeComm<T> holds everything that is per-channel: payload buffers sized
// by ITS OWN p, MPI requests, the per-step injection-mirror id lists, and the
// statistics. Two instantiations exist -- one per channel -- and the WIRE TYPE OF
// A CHANNEL IS T ITSELF. [I2, 2026-08-13] This used to read "float for the
// sampled tail, double for the deterministic head"; PRODUCTION IS FP32 FOR BOTH.
// The head channel went FP64 -> FP32 (and 8 -> 16 lanes) on this branch, and a
// default build contains no reachable FP64 head at all -- the FP64 head exists
// only under -DRBDMK_HEAD_FP64_ORACLE, which no cmake path defines. See
// rbdmk_simd.h "PRODUCTION runs FP32 for BOTH near-field channels, uniformly".
// Nothing below depends on which it is; the sizing consequences are called out
// where they arise. It is
// never widened or narrowed: the legacy -DRBDMK_WIRE_FP64 knob applies to the
// halo backend's wire and has no meaning here.
//
// SYMMETRY IS THE CORRECTNESS CORE [D4]. Rank r's producer region at the near
// leaf level is, per axis, the TIGHT PER-FACE cell coverage of r's slab under
// the current excursion (rbdmk_tight_cell_range, canonicalized by
// rbdmk_wrap_range). Every rank can compute EVERY rank's region from
// (geometry, e') alone, so the send and recv schedules are two readings of ONE
// predicate:
//
//   I send to r        <=>  ProducerRegion(me) INTERSECT OwnedBox(r) != empty
//   r receives from me <=>  ProducerRegion(me) INTERSECT OwnedBox(r) != empty
//
// -- literally the same expression, evaluated from identical inputs. There is no
// negotiation and nothing to get out of step. The excursion is the only dynamic
// input, and it enters as an ALREADY-ALLREDUCED per-axis vector, so
// set_excursion's rebuild-or-not decision is identical on every rank by
// construction.
//
// The superset claim (an owned atom's leaf is always inside my producer region)
// is ENFORCED, NOT ASSUMED: reduce_leaves checks every occupied leaf id against
// the region and MPI_Aborts with the id, the region, and the excursion if one
// escapes. This is the one place the "LAMMPS owned atoms leave their subdomain
// between reneighbour steps" fact can bite silently, so it is a hard stop.
//
// ATOMS BIN BY COORDINATE; ONLY SCHEDULES USE RANK GEOMETRY. Nothing in this
// file derives an atom's leaf. It receives leaf ids that the injectors computed
// from u = xw/prd (see RbdmkNear) and routes them by the leaf's OWNER, which is
// a property of the leaf index alone. That separation is what test_treereduce's
// -DRBDMK_RED_SUBLO_BIN control exists to defend.

#include "rbdmk_treegeom.h"

#include <mpi.h>

#include <complex>
#include <cstdio>
#include <map>
#include <memory>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace LAMMPS_NS {

// Forward-declared only: the node map (docs/superpowers/plans/
// 2026-08-10-tree-comm-opt.md, D2/D3/D6) is a BORROWED pointer here, built
// once per epoch in RBDMK::init_tree_channels() and threaded into the
// transport/channels below (D11). Nothing in this file owns one or includes
// rbdmk_nodemap.h -- only rbdmk_tree_comm.cpp does, at the point it actually
// dereferences the pointer.
class RbdmkNodeMap;
// Forward-declared for the same reason, plus one of its own: rbdmk_noderelay.h
// forward-declares RbdmkTreePhase (its stage stats live in three of them), so
// including it HERE would be the cycle that arrangement exists to avoid. The
// leaf transport holds one behind a unique_ptr and only rbdmk_tree_comm.cpp
// includes the real header. `tree_scatter node` (D4/M2) is its first production
// consumer.
class RbdmkNodeRelay;

// D10/§19 -- the core (level,id)-keyed distinct-destination aggregation
// behind report_lateral_fanout() (RbdmkTreeComm<T>), extracted as a PURE,
// LOCAL (no MPI) function so test_treenode.cpp can drive it directly with
// synthetic edges. `edges` is a flat list of (level, box id, dst_node)
// triples -- one per (source-block, destination) pair this rank sends/recvs.
// NOTE: report_scatter_fanout() (RbdmkLeafTransport) keeps its own separate
// per-step aggregation in scatter() -- it spans only the single leaf level,
// so level-blind (id,node) keying is exact there and the F1 collision class
// cannot occur; it is a deliberate second implementation, not an oversight.
//
// THE (level,id) KEYING IS LOAD-BEARING, NOT COSMETIC [F1]. `node_id()` is a
// PER-LEVEL row-major index, so the same numeric id recurs at every level;
// an id that appears at two different levels is two DIFFERENT boxes and
// must never be folded into one entry. A level-BLIND version of this
// function (keyed on (id, dst) alone) silently merges such collisions,
// undercounting `distinct_pairs` and inflating the ratio a caller derives
// from `pairs / distinct_pairs` -- a real regression, caught in review
// (shipped 1.010 vs. correct 1.000 at np=6) and reproduced on purpose by
// rbdmk_fanout_census_buggy_levelblind() below, which exists ONLY so the
// regression test can show the two numbers differ at a colliding config.
struct RbdmkFanoutCensus {
  long long pairs = 0;            // edges.size() -- total (level,id,dst) tuples
  long long distinct_pairs = 0;   // sum over (level,id) of #distinct dst
  long long blocks_multi = 0;     // #(level,id) with more than one distinct dst
};
RbdmkFanoutCensus rbdmk_fanout_census(const std::vector<std::tuple<int, long long, int>> &edges);
// TEST-ONLY [F1 regression]: the buggy level-blind reference this function
// exists to be compared against. Never called from production.
long long rbdmk_fanout_census_buggy_levelblind(
    const std::vector<std::tuple<int, long long, int>> &edges);

// ===========================================================================
// D14 [tree-comm-opt Task 2] -- clock calibration for cross-rank timelines.
// ===========================================================================
// NOT synchronized clocks -- an ESTIMATE of this rank's MPI_Wtime() offset
// from rank 0's, plus its uncertainty, from 5 reps of a rank-0<->rank-r
// ping-pong (min-RTT offset estimate; uncertainty = +/- max observed RTT/2
// over those 5 reps). See rbdmk_tree_calibrate_clock()'s definition in
// rbdmk_tree_comm.cpp for the exact protocol. `offset` is SECONDS to
// SUBTRACT from this rank's raw MPI_Wtime() to align it with rank 0's
// clock: calibrated_time = MPI_Wtime() - offset. Rank 0 IS the reference:
// offset == 0, uncertainty == 0 there, exactly, not approximately -- there
// is nothing to estimate against itself.
//
// Every cross-rank quantity derived from calibrated timestamps (first-post
// skew, phase span) MUST carry `uncertainty` explicitly when printed or
// compared -- no claim of synchronized clocks is ever made [C14].
struct RbdmkClockCalib {
  double offset = 0.0;
  // The bound to quote: max(unc_systematic, unc_statistical). It was
  // 0.5 * max_rtt, which bounded a rep that was measured and then DISCARDED --
  // the kept offset comes from the MIN-RTT rep, so max_rtt/2 is not a bound on
  // the estimate in hand. That over-statement is what put campaign 6879301's
  // 16- and 32-node cross-rank rows below their own floor.
  double uncertainty = 0.0;
  // 0.5 * min_rtt: the Cristian bound of the estimate actually kept, i.e. the
  // possible one-way latency asymmetry of that exchange. IRREDUCIBLE by
  // repetition.
  double unc_systematic = 0.0;
  // Half the spread of the per-rep offset estimates: what repetition DOES
  // reduce, and what catches a clock that is wandering. Split out from the
  // total because which one dominates decides whether more reps would help,
  // and the banner says which.
  double unc_statistical = 0.0;
  // 0.5 * MAX rtt -- the SUPERSEDED rule, retained and reported only so the
  // improvement is auditable from a log instead of asserted. Nothing reads it.
  double unc_legacy_maxrtt = 0.0;
  bool done = false;
};
// COLLECTIVE. Called ONCE, at stats init inside RBDMK::setup(), strictly
// before any warm-up step [R8] -- its barriers are therefore never adjacent
// to the benchmark communication the no-barrier-before-comm rule protects.
// A no-op (offset=uncertainty=0, done=true) when size(comm) == 1.
// [REVIEW FIX] `fp`, when non-null, is where rank 0 prints the loud
// calibration banner (this file is deliberately LAMMPS-free -- test_
// treenode.cpp links it with no LAMMPS headers at all -- so this takes a
// plain FILE*, never a `utils::logmesg(lmp, ...)` call). The caller
// (RBDMK::setup()) passes its own `logfile ? logfile : screen`, the SAME
// stream every other RBDMK banner in this codebase uses -- printing to
// bare stdout instead (the previous behavior) meant every campaign cell,
// which launches LAMMPS with `-screen none`, silently DISCARDED this
// banner instead of recording it where an operator reading the log would
// look. `fp = nullptr` (the default) skips the print entirely, e.g. for
// test_treenode.cpp, which never calls this function anyway, or a future
// caller with no log stream to give it.
void rbdmk_tree_calibrate_clock(MPI_Comm comm, RbdmkClockCalib &out, FILE *fp = nullptr);
// This rank's raw MPI_Wtime() reading `wtime`, converted to a calibrated
// nanosecond timestamp aligned to rank 0's clock. NOT wall-clock time --
// MPI_Wtime()'s epoch is implementation-defined; only DIFFERENCES between
// calibrated timestamps (across ranks, or across time on one rank) are
// meaningful, and every cross-rank one carries `c.uncertainty`.
inline long long rbdmk_calibrated_ns(double wtime, const RbdmkClockCalib &c)
{
  return (long long) ((wtime - c.offset) * 1.0e9);
}

// ===========================================================================
// D15 [plans/lateral.md Step 1] -- the lateral critical-path timeline.
// ===========================================================================
// ONE record per (rank, step, level) for ONE channel: the nine instants the
// brief asks for, plus the per-peer receive-completion summary that D14 cannot
// produce (MPI_Waitall with MPI_STATUSES_IGNORE discards it by construction).
//
// INSTRUMENTATION ONLY. Nothing here changes what is sent, to whom, in what
// order, or in what order it is accumulated -- see lat_wait_observed()'s own
// header for the argument, and note that the six-timer partition assert at the
// end of lateral() keeps checking the phase either way.
//
// EVERY *_ns FIELD IS CALIBRATED (rbdmk_calibrated_ns, i.e. aligned to rank 0)
// so that cross-rank differences mean something. They are NOT wall-clock: only
// DIFFERENCES are meaningful, and every cross-rank difference carries
// RbdmkClockCalib::uncertainty, exactly as [C14] requires of D14's columns.
// Differences taken WITHIN one record on one rank (post_last-post_first,
// wait_exit-wait_enter, ...) are local intervals and are directly reliable with
// no calibration term at all -- the brief's own distinction, kept here.
struct RbdmkLatTimeline {
  int level = -1;
  int step = -1;
  // The schedule epoch this phase ran under. Stamped because init() is
  // re-entered mid-run on every set_excursion() rebuild, and the timeline now
  // SURVIVES that (see init()) -- so the epoch is what makes the discontinuity
  // visible in the rows instead of being erased by clearing them.
  long long epoch = -1;
  // ---- the brief's nine instants ------------------------------------------
  // prev_exit_ns is the end of the phase IMMEDIATELY PRECEDING lateral in
  // wall-clock time, which is `near.twist_factors()` -- a pure local compute
  // with no MPI in it (rbdmk.cpp:2276/2297). It is set by the caller.
  // data_ready_ns is when Q_[level] became readable, i.e. when deliver(level)
  // returned inside upward(). For level 0 that is the last instruction of
  // upward(). Both exist to answer the brief's question 6: is first-post skew
  // INHERITED from an earlier phase or GENERATED inside lateral?
  long long prev_exit_ns = 0;
  long long data_ready_ns = 0;
  long long enter_ns = 0;
  long long post_first_ns = 0;
  long long post_last_ns = 0;
  long long wait_enter_ns = 0;
  long long wait_exit_ns = 0;
  long long o2i_local_begin_ns = 0, o2i_local_end_ns = 0;
  long long o2i_remote_begin_ns = 0, o2i_remote_end_ns = 0;
  long long exit_ns = 0;
  // ---- per-peer receive completion ----------------------------------------
  // n_recv receives completed; the order statistics of their completion
  // instants, and the STAGGER INTEGRAL sum_j (recv_last_ns - c_j), which is the
  // quantity the go/no-go actually turns on: it is the total peer-time
  // available AHEAD of the last arrival, i.e. the ceiling on what incremental
  // consumption could ever hide, before any question of whether there is O2I
  // work to fill it. Zero when every receive completes in one batch.
  //
  // ---- THE BATCHING CONTROL, and which field actually is it ----------------
  // wait_calls is the number of Waitsome/Testsome returns it took to drain the
  // phase, counting SENDS AND RECEIVES TOGETHER. It is a cost/progress figure
  // and NOT a control: a return that completed only sends still increments it,
  // so `wait_calls == 1` is neither necessary nor sufficient for "the library
  // reported every receive in one batch". Reading it as the artifact detector
  // was wrong in both directions and is fixed.
  //
  // recv_batches is THE CONTROL. It counts only the returns that carried at
  // least one receive, so it is exactly the number of DISTINCT timestamps in
  // the completion list, and therefore:
  //
  //     recv_batches == n_recv   every receive got its own instant -- full
  //                              resolution, the order statistics mean what
  //                              they say.
  //     recv_batches <  n_recv   some receives SHARE a timestamp; every shared
  //                              instant is the moment the caller OBSERVED
  //                              them, which is >= the true arrival. So
  //                              recv_first is pulled LATE and the recorded
  //                              span is a LOWER BOUND on the true spread.
  //     recv_batches == 1        total collapse; recv_first == recv_last is an
  //                              artifact and says nothing about arrivals.
  //
  // THE DIRECTION MATTERS AND WAS DOCUMENTED BACKWARDS. Batching drives the
  // recorded span toward ZERO, so a batched row UNDERSTATES the stagger. A
  // small measured span is therefore never by itself evidence for the brief's
  // stop condition -- which is exactly the reading that would kill O2I.md for
  // the wrong reason. Mode 2 (the Testsome spin) is the cross-check.
  int n_recv = 0;
  int wait_calls = 0;
  int recv_batches = 0;
  long long recv_first_ns = 0, recv_p25_ns = 0, recv_p50_ns = 0, recv_p75_ns = 0;
  long long recv_last_ns = 0;
  long long recv_stagger_int_ns = 0;
  long long recv_bytes = 0;
};

// How lateral() drains its requests. Read once from RBDMK_TREE_LAT_TIMELINE.
//   OFF        exactly the shipping path -- tree_wait_all(), one MPI_Waitall.
//              The timeline is not recorded at all.
//   WAITSOME   MPI_Waitsome observer. Low overhead, but completion instants are
//              BATCH-granular: every request the library reports in one return
//              gets the same timestamp.
//   TESTSPIN   MPI_Testsome in a spin loop. Fine-grained, materially more
//              expensive, and it changes when the library gets to make
//              progress -- so it is a CROSS-CHECK on WAITSOME's clustering,
//              never the production measurement. If WAITSOME says "all
//              together" and TESTSPIN says "staggered", WAITSOME was batching.
enum RbdmkLatWaitMode { RBDMK_LAT_WAIT_OFF = 0, RBDMK_LAT_WAIT_WAITSOME = 1,
                        RBDMK_LAT_WAIT_TESTSPIN = 2 };
// Read once (static), so every rank and every step agrees with itself. The
// value is NOT agreed across ranks here -- RBDMK::setup() does that, by MAX and
// MIN with a hard REFUSAL when they differ, NOT by the LOR pattern
// RBDMK_TREE_STATS uses. The difference is the point: this is not a bit, it
// selects HOW MANY MPI calls each rank makes to drain its requests, so ranks
// disagreeing would run different instruments under one label rather than
// degrade.
RbdmkLatWaitMode rbdmk_lat_wait_mode();
// Cap on retained timeline records per channel, from RBDMK_TREE_LAT_TIMELINE_MAX
// (default 4096). A run that exceeds it keeps the FIRST cap records and counts
// the rest, which the report prints -- a silently truncated series would read
// as "this is the whole run" when it is not.
long long rbdmk_lat_timeline_max();
// D15b. True when RBDMK_TREE_LAT_PEER_CSV names a path, which is the ONLY thing
// that turns per-peer recording on.
//
// WHY IT IS OPT-IN AND NOT SIMPLY PART OF D15. Recording a peer row costs one
// extra MPI_Wtime() PER POSTED REQUEST -- ~52 additional clock reads per phase
// at 26 peers -- where D15 takes two for the whole posting loop. With this off,
// the posting path executes exactly the instructions D15 executed and the
// aggregate CSV is bit-identical.
//
// THE PER-STEP COST IS ABOUT WHAT THAT PARAGRAPH SAYS. Job 6883515 measured
// TREE TOTAL flat across all four OV arms at every rung (3072: 6.05 vs 6.27
// ms/step, 1.04x) and the lateral timers within 6%.
//
// *** WHAT IS EXPENSIVE IS THE REPORT, NOT THE INSTRUMENT, AND IT IS A TIMER
// ARTIFACT. *** report_lat_timeline() runs inside RBDMK::compute() (rbdmk.cpp
// :2200, last step of the run -- it has to, the report is collective and needs
// the log open), and compute() is inside LAMMPS's KSPACE TIMER. So a one-off
// MPI_Gatherv plus fprintf of 19-27 MILLION rows is charged to Kspace and then
// divided by the step count, which made D15b read as "3-4x overhead".
// Measured: the one-off cost tracks GB GATHERED (5.2-7.0 s/GB) while step
// counts FALL 401 -> 121 across the rungs. Report 11.6 has the table.
//
// CONSEQUENCES:
//   * D15b may be used on a timing arm PROVIDED it writes no CSV, or provided
//     the comparison arm writes a comparable volume. Comparing a writing arm
//     against a non-writing one measures file output, not instrumentation --
//     which is exactly the flaw in tree_latweak.sbatch's OV section.
//   * This is NOT specific to D15b. ANY once-per-run report inside compute()
//     inflates ms/step the same way, plain D15's own CSV write included.
//   * The per-peer row volume is n_recv x steps x ranks x channels. At 3072
//     ranks and a few hundred steps that is ~1 GB. Keep runs short or add a
//     step stride before pointing it at a long production run.
bool rbdmk_lat_peer_on();
// Cap on retained PER-PEER rows per channel, from RBDMK_TREE_LAT_PEER_MAX
// (default 65536). Same first-N-and-count semantics as the timeline cap, and
// same reason: n_recv rows per phase reaches the timeline cap ~26x sooner.
long long rbdmk_lat_peer_max();

// ===========================================================================
// D14/[C22] [tree-comm-opt Task 2] -- per-rank node-pair traffic matrices.
// ===========================================================================
// RBDMK_TREE_STATS_VERBOSE only. Each rank holds a full nnodes x nnodes
// matrix (row-major, src*nnodes+dst) for both directions, but only ever
// WRITES the slice that is its own: `add_send(dstnode, bytes)` touches row
// `my_node` only (this rank is always the source of its own sends);
// `add_recv(srcnode, bytes)` touches column `my_node` only (this rank is
// always the destination of its own receives). Every other entry stays 0.
// That shape is deliberate: an elementwise SUM-reduce across every rank's
// matrix (rbdmk_tree_report_node_matrix(), below) then reproduces exactly
// "row r = the sum, over every rank on node r, of that rank's sends to each
// destination node" -- [C22]'s row/column definition -- with no separate
// gather-and-group step and nothing that could disagree with it.
//
// Filled at the SAME classify_send()/classify_recv() sites that already
// increment ph.msgs_inter/bytes_inter (only the inter-node branch, which is
// exactly when src node != dst node), so per rank these matrices' nonzero
// entries sum to that phase's run totals BY CONSTRUCTION.
struct RbdmkNodePairMatrix {
  int nnodes = 0;
  int my_node = -1;
  std::vector<long long> send_bytes, send_msgs;    // [my_node*nnodes + dst]
  std::vector<long long> recv_bytes, recv_msgs;    // [src*nnodes + my_node]
  void init(int n, int mynode)
  {
    nnodes = n;
    my_node = mynode;
    const size_t sz = (size_t) (n > 0 ? n : 0) * (size_t) (n > 0 ? n : 0);
    send_bytes.assign(sz, 0);
    send_msgs.assign(sz, 0);
    recv_bytes.assign(sz, 0);
    recv_msgs.assign(sz, 0);
  }
  void add_send(int dstnode, long long bytes)
  {
    if (nnodes <= 0 || my_node < 0 || dstnode < 0 || dstnode >= nnodes) return;
    const size_t idx = (size_t) my_node * (size_t) nnodes + (size_t) dstnode;
    send_bytes[idx] += bytes;
    ++send_msgs[idx];
  }
  void add_recv(int srcnode, long long bytes)
  {
    if (nnodes <= 0 || my_node < 0 || srcnode < 0 || srcnode >= nnodes) return;
    const size_t idx = (size_t) srcnode * (size_t) nnodes + (size_t) my_node;
    recv_bytes[idx] += bytes;
    ++recv_msgs[idx];
  }
};
// COLLECTIVE (four MPI_Reduce SUMs, root 0). Sums every rank's matrices,
// prints the merged nnodes x nnodes tables ONCE (rank 0 only), and asserts
// the [C22] accounting gate: send_bytes[r][c] == recv_bytes[r][c] for every
// (r,c), and likewise for msgs -- the SAME sender-total == receiver-total
// conservation RbdmkTreePhase's own doc comment establishes for msgs/bytes
// vs. their _recv twins (see that struct's header comment), now broken out
// per node pair instead of summed globally. Fatal (MPI_Abort, naming the
// mismatched (r,c)) on failure. -DRBDMK_RED_MATRIX_SUM (classify_recv(),
// rbdmk_tree_comm.cpp) disables ONLY the receive-side accumulation
// everywhere, leaving ph.msgs_inter/bytes_inter and the send-side matrix
// untouched, so this row/column-twin check MUST fail on that build while
// every other accounting gate in the file stays green.
//
// Called ONCE, from RBDMK::tree_stats_report() at run end -- never per
// step (see check_leaf_collectives.py's structural gate). No-op (no MPI)
// when `mat.nnodes <= 0`, i.e. verbose was never turned on. `fp` is rank 0's
// output stream (screen or logfile, exactly like RbdmkTreeStats::
// print_reduced()'s `fp`); ignored on every other rank.
void rbdmk_tree_report_node_matrix(FILE *fp, MPI_Comm comm, const RbdmkNodePairMatrix &mat,
                                   const char *label);

// COLLECTIVE (two Allreduces over `comm`). §19's PACK / FORWARD / DELIVER
// decomposition for `tree_scatter node`: one row per relay stage (Stage G
// gather, Stage T trunk, Stage D distribute) with its MPI messages, bytes,
// locality split, edge count and its four disjoint timers, plus the measured
// [C4] deduplication ratio (sections per trunk block) and the per-phase
// inter-node message and byte counts §5 is about.
//
// Called ONCE, from RBDMK::tree_stats_report() at run end -- never per step
// (check_leaf_collectives.py's structural gate). Every rank must call it
// whenever any rank does; `fp` is rank 0's stream and is ignored elsewhere. The
// relay's stage phases are only populated when the relay had set_stats(true),
// so with stats off this prints an all-zero table rather than lying about it --
// which is why the caller gates on the stats flag, exactly as it does for
// print_reduced().
//
// [Task 6] `relay` MAY BE NULL and the CALLER'S GATE MUST BE THE MODE, not the
// pointer: under `tree_ranks owners` a non-tree rank holds no lateral relay while
// its peers do, and a per-rank `if (relay)` gate on a world collective is
// MPI_ERR_TRUNCATE at run end (measured, np=27, 5 of 27 tree ranks). A null relay
// contributes zeros and the printed lane/node/phase counts are MAX-reduced, so
// rank 0 needs no relay of its own to print another rank's.
void rbdmk_tree_report_relay_stages(FILE *fp, MPI_Comm comm, const RbdmkNodeRelay *relay,
                                    const char *label);

struct RbdmkTreeStats;    // defined below; only pointers are needed here
// COLLECTIVE (one Allreduce). The COMPLETE §15/[R6] inter-node total across
// every carrier: the channel phases' BYTES_INTER/MSGS_INTER plus, for every
// relay that carried part of this run's traffic, that relay's stages'.
// RbdmkTreeStats::print_reduced() can only sum its OWN phases, so under
// `tree_scatter node` / `tree_lateral node` its SECTION15 line is a component
// and not the total -- see this function's definition for the measured size of
// that gap and why the scalar matters (it is the one the campaign's acceptance
// arithmetic reads). `stats` is an array of the run's per-channel stats.
//
// [Task 5] THERE IS MORE THAN ONE RELAY NOW. The fused scatter has one; each
// lateral channel has its own (two channels x one relay). They run DIFFERENT
// NUMBERS OF PHASES PER STEP -- the fused scatter one, a lateral relay one per
// LEVEL -- so a relay's run-total inter-node bytes cannot be turned into a
// per-step number by dividing by its phase count alone. `relays[i]` is paired
// with `phases_per_step[i]`, and the per-step contribution is
// (run total / phases) * phases_per_step. Getting this wrong is the exact units
// bug the Task 4 review found twice in this one line; it is spelled out rather
// than left to the caller's memory. Null entries in `relays` are skipped.
void rbdmk_tree_report_section15_total(FILE *fp, MPI_Comm comm,
                                       const RbdmkTreeStats *const *stats, int nstats,
                                       const RbdmkNodeRelay *const *relays,
                                       const int *phases_per_step, int nrelays, const char *label);

// One comm phase's counters. Reset at the start of each phase, every step.
//
// msgs/bytes are SENT; msgs_recv/bytes_recv are RECEIVED. Both directions are
// carried because the only cheap global check on a sparse, statically-scheduled
// exchange is conservation -- sum_ranks(sent) == sum_ranks(recv) -- and that
// needs the two counted separately. They are REAL counts incremented next to
// the MPI calls that produce them (one increment per MPI_Isend/MPI_Irecv, byte
// counts from the same lengths handed to MPI), never a model of the traffic.
// Self-delivery is deliberately NOT counted: it never touches the wire.
struct RbdmkTreePhase {
  long long msgs = 0, bytes = 0, nodes = 0;
  long long msgs_recv = 0, bytes_recv = 0;
  int peers = 0, max_fanin = 0, max_fanout = 0;
  // THE FOUR TIMERS ARE DISJOINT SLICES OF ONE STAGE, and their sum is the stage.
  // That is what makes the §17 t_ms column addable down the table, so it is an
  // invariant and not a coincidence: a stage that also holds an outer timer (the
  // two leaf stages do) must charge t_local the RESIDUAL, not the whole span --
  // see RbdmkLeafTransport::slice_local, and test_treedown.cpp, which asserts
  // the partition by requiring that residual to be non-negative. t_local is
  // "local compute" in every phase except lat[l], where it is the LOCAL HALF of
  // the O2I and t_unpack is the remote half (documented again at the lat[] field
  // below).
  double t_local = 0, t_pack = 0, t_wait = 0, t_unpack = 0;
  // EDGES [S17]. Structural, counted ONCE at schedule-build time and copied in
  // here, so they cost nothing per step. The meaning is per phase and is not
  // interchangeable:
  //   up[plev]   child->parent edges of the parents I OWN: local = the child is
  //              mine too, remote = it is not. local+remote == 8*|owned_box|.
  //   down[plev] parent->child edges of the parents I OWN, same split. Identical
  //              counts to up[plev] by construction (the downward plan is the
  //              upward one read backwards) -- reported anyway, because "the two
  //              agree" is a fact worth being able to read off the table.
  //   lat[l]     SOURCE BLOCKS of my records: local = read straight out of Q(l),
  //              remote = read out of the receive buffer. NOT edges; the lateral
  //              stage has no parent/child relation. It is the same local/remote
  //              question about the same column, which is why it shares the field.
  //   inject/scatter: unused (0). Injection's routing is by leaf owner, and a
  //              "local edge" there is exactly the self-peer slot, already
  //              visible as the gap between nodes and bytes.
  long long edges_local = 0, edges_remote = 0;
  // ---- O2 envelope accounting [§18] ---------------------------------------
  // CONTROL vs DATA, split so that "the fast path sends zero id words and zero
  // separate control messages" is a MEASURED claim and not a comment.
  //
  //   ctl_bytes   header bytes + id-block bytes, over ALL envelopes.
  //   data_bytes  payload (coefficient) bytes, over ALL envelopes.
  //               ctl_bytes + data_bytes == bytes, exactly.
  //   ctl_msgs    envelopes carrying NO payload at all -- i.e. the EMPTY ones.
  //   data_msgs   envelopes carrying payload. ctl_msgs + data_msgs == msgs.
  //   id_words    long long leaf ids on the wire. THE fast-path assertion:
  //               an unchanged-membership step must produce id_words == 0.
  //   empties     EMPTY envelopes; identical to ctl_msgs today and reported
  //               under its own name because §18 asks for it per edge and the
  //               two would diverge the moment a fourth opcode appeared.
  //   news/sames  NEW / SAME envelopes, so the opcode mix is readable.
  // The _recv twins are the same quantities counted on arrival, so the
  // conservation check (sum sent == sum received) extends to every one of them.
  long long ctl_msgs = 0, ctl_bytes = 0, data_msgs = 0, data_bytes = 0;
  long long id_words = 0, empties = 0, news = 0, sames = 0;
  long long ctl_msgs_recv = 0, ctl_bytes_recv = 0, data_msgs_recv = 0, data_bytes_recv = 0;
  long long id_words_recv = 0, empties_recv = 0, news_recv = 0, sames_recv = 0;

  // ---- D11 locality classification [tree-commopt Task 1] ------------------
  // Every wire message/byte counted above is additionally classified by the
  // node map into where its OTHER endpoint lives, relative to THIS rank:
  //   local    the self edge. Structurally always 0 in msgs/bytes today
  //            (self-delivery never touches the wire, see above) -- kept for
  //            symmetry with edges_local/edges_remote, which DO have a
  //            genuine local component, and so that a future transport
  //            stage with real local memcpy handoffs (D4's relay) can be
  //            counted in the same three buckets without a shape change.
  //   intra    same node, different rank.
  //   inter    different node.
  // msgs_local + msgs_intra + msgs_inter == msgs, and likewise for bytes and
  // both recv twins -- the invariant check_locality_accounting() asserts and
  // -DRBDMK_RED_LOCALITY_SUM (a deliberate misclassification at one counting
  // site) must break.
  // intra_offsocket is a SUBSET of intra: the intra-node messages whose peer
  // sits on a DIFFERENT, KNOWN CPU socket than this rank's own (D2's
  // socket_of()). intra_socket_unknown is a DISJOINT subset of intra: intra-
  // node messages where EITHER endpoint's socket_of() is -1 (sched_getcpu()
  // or the sysfs lookup failed on that rank's platform -- see
  // RbdmkNodeMap::local_socket_id()'s doc). [C9] An unknown socket is NEVER
  // silently counted as on-socket OR off-socket -- both would be a claim
  // this class cannot back up -- so intra_offsocket + intra_socket_unknown
  // + (on-socket, not separately counted) == intra, and reading
  // intra_offsocket alone as "off-socket share" undercounts exactly the
  // unknown share, which is why the printers report both.
  long long msgs_local = 0, msgs_intra = 0, msgs_inter = 0, msgs_intra_offsocket = 0;
  long long msgs_intra_socket_unknown = 0;
  long long bytes_local = 0, bytes_intra = 0, bytes_inter = 0, bytes_intra_offsocket = 0;
  long long bytes_intra_socket_unknown = 0;
  long long msgs_local_recv = 0, msgs_intra_recv = 0, msgs_inter_recv = 0;
  long long msgs_intra_offsocket_recv = 0, msgs_intra_socket_unknown_recv = 0;
  long long bytes_local_recv = 0, bytes_intra_recv = 0, bytes_inter_recv = 0;
  long long bytes_intra_offsocket_recv = 0, bytes_intra_socket_unknown_recv = 0;
  // Locality split of edges_remote (up/down/lat only -- 0 for inject/scatter,
  // same population restriction as edges_local/edges_remote themselves; see
  // their documentation above). edges_intra + edges_inter == edges_remote.
  long long edges_intra = 0, edges_inter = 0;

  // Two more DISJOINT slices alongside t_local/t_pack/t_wait/t_unpack:
  //   t_post  time inside the MPI_Isend/MPI_Irecv POSTING loops specifically
  //           (as distinct from the packing that may precede a send, or the
  //           MPI_Waitall that follows).
  //   t_test  time inside any MPI_Test/MPI_Iprobe/MPI_Probe POLLING loop.
  //           Nothing in this file polls today (every wait is a blocking
  //           MPI_Waitall; grep-checked), so this is always 0 -- a phase
  //           with no test sites reports a 0 column, not an absent one.
  // slice_local()'s residual formula was extended to exclude both, so
  // t_local + t_pack + t_post + t_wait + t_test + t_unpack stays the stage
  // total and the §17 column is still summable.
  //
  // =========================================================================
  // THE TIMER-ATTRIBUTION RULE FOR NODE-AGGREGATED CARRIERS -- STATED ONCE
  // HERE, CITED BY BOTH CARRIERS [tree-comm-opt, Task 5 review fix 1c]
  // =========================================================================
  // A phase carried by RbdmkNodeRelay (`tree_scatter node`, `tree_lateral node`)
  // has spans the direct path does not, and both carriers charge them the SAME
  // way so their columns are comparable to each other AND to the direct arm:
  //
  //   begin()          -> t_post    it is a PREPOST (every epoch-registered
  //                                 G/T/D receive), so it belongs with the
  //                                 phase's other Irecv/Isend posting. It must
  //                                 be INSIDE the t_post window, not above it:
  //                                 a span above every timer is invisible to
  //                                 the partition assert, which is one-sided
  //                                 (it catches double-charging, never
  //                                 under-charging).
  //   staging          -> t_pack    stage()/stage_block() are pure
  //                                 serialization: the caller's sections and
  //                                 payload copied into the relay's bundles.
  //   flush()          -> t_wait    a lane rank COMPLETES its Stage-G receives
  //                                 in here before it can build a trunk.
  //   deliver()        -> t_wait    completes Stage-T then Stage-D receives.
  //                                 Its CALLBACKS (the caller's unpack) run
  //                                 interleaved with those completions and are
  //                                 charged here too -- separating them would
  //                                 cost a timer call per packet on the step
  //                                 path, and the relay's own Stage-D t_unpack
  //                                 (§19) is where that split already exists.
  //   finish()         -> t_wait    the drain.
  //
  // WHY t_wait AND NOT t_pack FOR THE MIDDLE THREE (Task 4 originally folded
  // the whole span into t_pack; Task 5's review adopted this split as the
  // convention and retrofitted the scatter): the Task 2 mechanism verdict for
  // these phases is written in t_wait -- lateral was 96 % wait -- so a mode
  // that moved all of its blocking into t_pack would make the A/B's own
  // diagnosis column incomparable between arms. The relay's three stage phases
  // still carry the finer pack/forward/deliver decomposition for §19.
  double t_post = 0, t_test = 0;

  // D14 [Task 2] -- calibrated timestamps for cross-rank timelines
  // (rbdmk_calibrated_ns(), above): first_post_ns is read at the SAME site
  // t_post's tr0 already reads (the start of this phase's FIRST
  // MPI_Isend/Irecv posting loop this step); last_complete_ns right after
  // the MPI_Waitall t_wait already times. PER-STEP, OVERWRITTEN AT reset()
  // LIKE EVERY OTHER FIELD HERE -- deliberately NOT an accumulated extreme
  // over the run: every other field in this struct is a per-step snapshot,
  // and print_reduced() already reduces per-step snapshots into cross-rank
  // MIN/MAX at print time, so an "extreme since init()" version here would
  // either duplicate that reduction or silently disagree with it. This
  // gives "how skewed were ranks' first posts THIS step", which is what a
  // sync/latency diagnosis needs (§15); a run-wide extreme is a MIN/MAX of
  // this field taken across steps by a caller that wants one.
  //
  // POPULATED AT LATERAL AND SCATTER ONLY [Task 2 scope]: the two phases
  // carrying 94.6% of TREE TOTAL at the locked np=768 baseline. INJECT/
  // UPWARD/DOWNWARD stay 0 -- extending coverage to them is the identical
  // two-line pattern at their own pre-existing tr0/t_wait sites and is
  // tracked as follow-up in the ledger, not done here.
  //
  // 0 when stats are off, when calibration never ran, or on an
  // uninstrumented phase. NEVER comparable across ranks without the
  // calibration UNCERTAINTY attached -- see RbdmkClockCalib above and
  // print_reduced()'s D14 line, which prints it every time these columns
  // are printed.
  long long first_post_ns = 0, last_complete_ns = 0;

  // Exact per-message size distribution, sent and received separately. A
  // std::map, not a log2-bin histogram: message sizes on every edge here are
  // SCHEDULE-DERIVED and take few distinct values per phase per level, so an
  // exact map is a cheap cold-path structure that gives EXACT
  // min/median/mean/p90/p99/max at print time -- no approximation anywhere
  // in the pipeline from "one message" to "the printed percentile". [C2]
  // CONVENTION, NAMED: nearest-rank with round-up indexing -- the reported
  // med/p90/p99 is the smallest size s in the map whose cumulative count is
  // >= ceil(f*n) for f in {0.5, 0.90, 0.99}. For an even n at f=0.5 this is
  // the LOWER of the two conventional "median" order statistics (never an
  // average of two sizes) -- every reported number is a size that actually
  // occurred, not an interpolation. One implementation
  // (rbdmk_tree_comm.cpp's size_stats_from_map()) computes this for both
  // the per-rank printer and print_reduced()'s cross-rank merged version.
  std::map<long long, long long> size_hist_send, size_hist_recv;

  // Stats-only per-message peer lists: (world rank, node id) of the OTHER
  // endpoint, appended at each send/recv site ONLY when stats are enabled
  // (RbdmkLeafTransport::set_stats / RbdmkTreeComm::set_stats). Unlike the
  // plain counters above, a vector append per message is not free, so this
  // follows the codebase's own `cond ? MPI_Wtime() : 0.0`-style overhead
  // convention (rbdmk.cpp's tree_stats_ guard) rather than always running.
  // Uniqueness (distinct ranks, distinct nodes) is derived at print time,
  // never stored twice.
  std::vector<std::pair<int, int>> peers_send_seen, peers_recv_seen;

  // [C8] Explicit field-by-field reset, NOT `*this = RbdmkTreePhase();`.
  // reset() runs at the top of EVERY phase, EVERY step, unconditionally
  // (stats on or off) -- the old one-liner assigned a freshly
  // default-constructed temporary over `*this`, which drops
  // size_hist_send/recv and peers_send_seen/recv_seen back to zero
  // CAPACITY every single step (their message-size/peer populations are
  // schedule-derived and typically STABLE step to step, so this forced a
  // reallocation on the very next insert under stats, every step, for no
  // reason) and paid for constructing-then-destroying a temporary holding
  // ~50 scalar fields even when stats are off and the containers are
  // already empty. `.clear()` empties a std::vector/std::map without
  // releasing its already-allocated storage, so a run whose size/peer sets
  // stay the same shape epoch to epoch (the common case) stops
  // reallocating after the first step it saw stats on.
  void reset()
  {
    msgs = bytes = nodes = 0;
    msgs_recv = bytes_recv = 0;
    peers = max_fanin = max_fanout = 0;
    t_local = t_pack = t_wait = t_unpack = 0;
    edges_local = edges_remote = 0;
    ctl_msgs = ctl_bytes = data_msgs = data_bytes = 0;
    id_words = empties = news = sames = 0;
    ctl_msgs_recv = ctl_bytes_recv = data_msgs_recv = data_bytes_recv = 0;
    id_words_recv = empties_recv = news_recv = sames_recv = 0;
    msgs_local = msgs_intra = msgs_inter = msgs_intra_offsocket = 0;
    msgs_intra_socket_unknown = 0;
    bytes_local = bytes_intra = bytes_inter = bytes_intra_offsocket = 0;
    bytes_intra_socket_unknown = 0;
    msgs_local_recv = msgs_intra_recv = msgs_inter_recv = 0;
    msgs_intra_offsocket_recv = msgs_intra_socket_unknown_recv = 0;
    bytes_local_recv = bytes_intra_recv = bytes_inter_recv = 0;
    bytes_intra_offsocket_recv = bytes_intra_socket_unknown_recv = 0;
    edges_intra = edges_inter = 0;
    t_post = t_test = 0;
    first_post_ns = last_complete_ns = 0;
    size_hist_send.clear();
    size_hist_recv.clear();
    peers_send_seen.clear();
    peers_recv_seen.clear();
  }

  // D11 ACCOUNTING GATE: msgs_local+msgs_intra+msgs_inter == msgs (and
  // bytes, and both recv twins), per phase. Diagnostic only -- called from
  // print_reduced() under stats and from the dedicated RED gate
  // (test/rbdmk/test_treenode.cpp, -DRBDMK_RED_LOCALITY_SUM). Aborts,
  // naming the mismatched field, on failure; returns silently on success.
  //
  // `check_bytes` defaults true (every existing call site: up/lat/down, the
  // RED, and every fixture that builds an unfused single-channel
  // RbdmkTreeComm). Pass false to check ONLY the msgs half (msgs/msgs_recv,
  // plus edges, which is trivially 0==0 off the up/lat/down layer) --
  // this is what print_reduced() uses for inject/scatter, whose `bytes`/
  // `bytes_recv` fields RbdmkTreeComm<T>::leaf_round_done() rewrites into a
  // PER-CHANNEL ATTRIBUTION on a fused leaf transport (see that function's
  // doc comment), invalidating the bytes half of THIS invariant there --
  // but never touching msgs/msgs_recv, so that half stays true by
  // construction (verbatim-copied for the primary channel, 0==0 for every
  // secondary) and is worth keeping checked rather than dropped along with
  // the bytes half it was found next to.
  void check_locality_accounting(const char *label, bool check_bytes = true) const;
};

struct RbdmkTreeStats {
  RbdmkTreePhase inject, scatter;
  // up[plev] is the child(plev+1) -> parent(plev) exchange, so up has nlev-1
  // entries and is empty when nlev == 1 (a one-level near tree has no upward
  // pass at all). `nodes` there counts parent-partial nodes SENT, matching the
  // upward-pass demo's nodes_sent so the two can be compared directly; the
  // received node count is bytes_recv / (2*(plev+1)*p*sizeof(T)).
  // down[plev] is the parent(plev) -> child(plev+1) routing, so down has nlev-1
  // entries and is empty when nlev == 1 (a one-level near tree has no downward
  // edge: J(0) is just I(0)). `nodes` there counts PARENT J blocks SENT, the
  // mirror of up[]'s convention; the received block count is
  // bytes_recv / (2*(plev+1)*p*sizeof(T)). max_fanout is the distinct REMOTE
  // child-owners of the owned parent that has the most, bounded by 8;
  // max_fanin is NOT used (a child has exactly one parent, so downward fan-in is
  // 1 by construction and a counter for it would carry no information).
  // lat[l] is the same-level O2I exchange at level l, so lat has nlev entries --
  // one per level, unlike up. `nodes` there counts UNIQUE SOURCE BLOCKS SENT (a
  // block feeding several of the peer's targets is one node, not several), which is
  // the downward-pass demo's unique_blocks_recv seen from the sending side; the
  // received block count is bytes_recv / (2*p*sizeof(T)). t_local is the local
  // half of the O2I (computed while the messages are in flight) and t_unpack is
  // the remote half, so the two are the same operation on different sources -- NOT
  // a pack/unpack pair like the phases above.
  std::vector<RbdmkTreePhase> up, lat, down;    // per level
  // LEAF DENSIFY + Q(lv) DELIVER, the stage between the leaf reduction and up0:
  // the sparse owned-leaf field is copied into the dense carry field up_[lv] and
  // that field's finest block is copied out into Q(lv). It communicates nothing,
  // so it is a bare duration rather than an RbdmkTreePhase.
  //
  // IT IS ITS OWN FIELD BECAUSE OF L == 1. It used to be folded into
  // up[lv-1].t_local, which works at every depth except the production one: at
  // nlev == 1 there is no upward level at all (up is empty), so the whole stage
  // vanished from the §17 table while the outer `upward` phase timer still
  // charged for it. Measured on the production deck (npl=50, L=1, 21 steps):
  // 0.142 ms/step at np=8 and 0.096 ms/step at np=27, i.e. 0.6% of TREE TOTAL --
  // small, but silently missing rather than reported as small.
  double t_leaf = 0.0;
  long long split_leaves = 0;                   // leaves fed by 2+ producer ranks
  long long parent_orphans = 0;                 // owned parents owning none of their
                                                // 8 children, summed over levels
  // Leaves this rank INJECTED partials for this step (partials.occupied().size()),
  // and distinct leaves DELIVERED to this rank as owner. The two are different
  // populations -- the first is a producer-side count and includes leaves owned by
  // somebody else, the second is an owner-side count and includes leaves this rank
  // has no atom in -- and §17's "touched leaves" is the first.
  long long touched_leaves = 0, owned_leaves = 0;
  // PRODUCER-COUNT DISTRIBUTION, over the leaves this rank OWNS: prod_hist[c] is
  // the number of owned leaves that received a partial from exactly c distinct
  // producer slots this step (self counted as a producer), c clamped into the last
  // bin. It is a real histogram of the measured contribution counts, not a model:
  // split_leaves is sum_{c>=2} prod_hist[c].
  //
  // IT IS ALSO THE SCATTER'S CONSUMERS-PER-LEAF DISTRIBUTION, exactly and not
  // approximately: scatter_leaves sends leaf id x back to precisely the slots that
  // sent a partial for x this step (the recorded mirror), so consumers(x) ==
  // producers(x) by construction. §17 asks for both; they are one measurement and
  // the table says so rather than printing the same numbers twice under two names.
  static constexpr int PROD_BINS = 17;
  long long prod_hist[PROD_BINS] = {0};

  // ---- O2 cached-membership statistics [§18, rev2 F9] ----------------------
  // All of these are per STEP unless the name says otherwise, and all of them
  // are counted next to the operation that produces them.
  //
  //   cached_leaves    ids resident in this rank's cached edge layouts, summed
  //                    over every directed edge of both phases. It is the
  //                    "cached leaves/rank" §18 asks for, and it is a SUPERSET
  //                    of the active ones (an EMPTY step leaves the layout in
  //                    place -- that is the whole point of the EMPTY opcode).
  //   active_leaves    ids actually carried this step, same summation. The
  //                    stale count is cached_leaves - active_leaves and the
  //                    stale/active ratio is derived from the two in the table
  //                    rather than stored, so it can never disagree with them.
  //   added_leaves     ids appearing in a layout this step that were not in it
  //                    last step; removed_leaves the converse. Counted during
  //                    the sorted merge, so they are the real deltas.
  //   layout_rebuilds  edges whose cached layout changed THIS step (the NEW
  //                    envelopes this rank originated). rebuild_count and
  //                    rebuild_steps are the cumulative-since-init twins, and
  //                    t_rebuild is the wall time inside the merge/repack path.
  //   epoch / epoch_steps  the schedule epoch this channel was init()ed
  //                    against, and how many steps have run in it -- the epoch
  //                    LENGTH §18 asks for. A rebuild resets it to 0 because
  //                    init() reconstructs the channel.
  //   discovery_edges  edges still in DISCOVERY at the START of the step (i.e.
  //                    that have never carried an agreed layout in this epoch).
  //                    It is (2 * edges) on the first step of an epoch and then
  //                    falls -- but NOT to zero, and reading it as a defect
  //                    counter would be wrong: an edge that has been EMPTY on
  //                    every step of the epoch has never had a layout to agree
  //                    on and correctly stays in DISCOVERY forever. At np=96 on
  //                    the production deck that is most of them, which is the
  //                    same measured fact as the EMPTY-envelope share.
  long long cached_leaves = 0, active_leaves = 0;
  long long added_leaves = 0, removed_leaves = 0;
  long long layout_rebuilds = 0, rebuild_count = 0, rebuild_steps = 0;
  double t_rebuild = 0.0;
  long long epoch = 0, epoch_steps = 0, discovery_edges = 0;

  // Per-rank raw dump -- one line per phase, no communication. For debugging a
  // single rank; the benchmark table is print_reduced().
  void print(FILE *fp, int rank) const;

  // COLLECTIVE (three Allreduces over `comm` -- MAX, SUM, and D14's MIN) §17
  // table. Diagnostic only: nothing on the hot path calls this, and every
  // quantity in it was COUNTED next to the operation that produced it -- the
  // reduction here only moves counts between ranks, it never synthesises
  // one. `footprint_bytes` is this rank's channel footprint
  // (RbdmkTreeComm::footprint()).
  // `nm`, when non-null, additionally prints the §15 per-benchmark SCALARS
  // (D11/R6): aggregate inter-node bytes/messages this step (a SUM already
  // folded into the existing reduction pass) and the MAX-over-nodes of
  // per-node injection bytes/messages (one extra Allgather -- cheap and
  // diagnostic-only, not a per-step collective). Without a node map the §15
  // line is skipped and everything else is unchanged, so every existing
  // call site keeps compiling and printing exactly what it did before D11.
  // `calib`, when non-null, additionally prints the D14 first-post SKEW
  // (max - min of FIRST_POST_NS across ranks) and phase SPAN (max
  // LAST_COMPLETE_NS - min FIRST_POST_NS) for the phases that populate
  // those fields (lateral, scatter -- see RbdmkTreePhase's doc), with
  // `calib->uncertainty` (MAX-reduced across ranks) attached explicitly.
  // Without a calibration the D14 line is skipped; no claim of synchronized
  // clocks is ever printed.
  void print_reduced(FILE *fp, MPI_Comm comm, const char *label, long long footprint_bytes,
                      const RbdmkNodeMap *nm = nullptr, const RbdmkClockCalib *calib = nullptr) const;
};

// Immutable, scalar- and p-independent topology. Built once per
// (geometry, excursion coverage) by init() + set_excursion().
class RbdmkTreeSchedule {
 public:
  RbdmkTreeSchedule() = default;
  // Owns tree_comm_ (D8), so it is non-copyable for RbdmkNodeMap's reason: a
  // copy would either double-free the communicator or silently alias it.
  RbdmkTreeSchedule(const RbdmkTreeSchedule &) = delete;
  RbdmkTreeSchedule &operator=(const RbdmkTreeSchedule &) = delete;
  // Frees tree_comm_ -- UNLESS MPI is already finalized, which is the trap
  // test_treeleaf.cpp's own header records paying for: a communicator-owning
  // object left on main()'s stack is destroyed AFTER MPI_Finalize(), and
  // MPI_Comm_free() there is "disallowed by the MPI standard" and fails the gate
  // through the exit code alone. MPI_Comm_free is collective over tree_comm_,
  // which is sound here because every rank destroys its schedule symmetrically
  // (the object is per-process state driven by collective code).
  ~RbdmkTreeSchedule();
  struct Peer {
    int cart = -1;    // index in the geometry's rank grid (RbdmkTreeGeom::rank_id)
    int rank = -1;    // MPI rank in `comm`
  };

  // rank_map[cart] = MPI rank owning that cart slot; mycart is MY cart index.
  // The indirection is not cosmetic: LAMMPS's Cartesian ordering need not match
  // RbdmkTreeGeom::rank_id, and every peer list below is built in cart space and
  // translated exactly once, here.
  void init(MPI_Comm comm, const RbdmkTreeGeom *g, const std::vector<int> &rank_map, int mycart);

  // Set the excursion the producer/consumer regions must cover, and rebuild
  // the region-dependent parts iff the coverage they need has ESCAPED the
  // coverage they were built with. Returns true iff it rebuilt.
  //
  // `e_norm[d]` is the maximum distance an owned atom may lie outside its own
  // subdomain on axis d, NORMALIZED to the box (e_phys/prd[d]) -- the same
  // [0,1) frame the binning uses, so no unit conversion happens inside. It must
  // be an already-Allreduced value: the decision below is then bit-identical on
  // every rank, which is what keeps the send and recv schedules symmetric with
  // no negotiation. [O1, plan 2026-08-09-leaf-interface-opt]
  //
  // COVERAGE IS TIGHT AND PER-FACE, NOT A WHOLE-CELL MARGIN. Each slab's cell
  // range comes from rbdmk_tight_cell_range, i.e. from the REAL interval
  // [p/P - e, (p+1)/P + e] converted with the binning's own cell_of. A face
  // gains a cell only when it sits within e (+/- 1 ulp) of a cell boundary, so
  // a sub-cell excursion costs 0-1 cells per face instead of the 2-3 the
  // `ceil(e/h)+1` margin cost -- the measured np=768 pathology.
  //
  // HYSTERESIS IS A GLOBAL DECISION [C2], and it is why this loops over EVERY
  // slab of EVERY axis rather than only over mine. Slab faces sit at
  // rank-dependent distances from cell boundaries, so a per-rank containment
  // test would let one rank rebuild while its peer kept the old universe --
  // asymmetric schedules, i.e. a deadlock or a dropped partial. The predicate
  // is therefore an O(sum_d P_d) interval loop on the Allreduced e' that every
  // rank runs identically: if ANY slab's tight interval escapes its BUILT
  // coverage, EVERY rank rebuilds. Built coverage only ever GROWS (a shrinking
  // excursion keeps the wider region), so the sequence of rebuilds is monotone
  // and cannot oscillate.
  bool set_excursion(const double e_norm[3]);

  MPI_Comm comm() const { return comm_; }
  const RbdmkTreeGeom *geom() const { return g_; }
  int mycart() const { return mycart_; }
  int myrank() const { return myrank_; }
  int ncart() const { return (int) rank_map_.size(); }
  int rank_of_cart(int cart) const { return rank_map_[(size_t) cart]; }
  bool built() const { return built_; }

  // =========================================================================
  // D8 -- THE REDUCED TREE COMMUNICATOR (`tree_ranks owners`)
  // =========================================================================
  // COLLECTIVE over comm_. Turns `tree_ranks owners` on or off: an ACTUAL
  // MPI_Comm_split of comm_ by RbdmkTreeGeom::owns_any_tree_work (color 1 for
  // the owners, MPI_UNDEFINED for everyone else, key = world rank so the tree
  // numbering is ASCENDING IN WORLD RANK and therefore locally derivable), plus
  // the world<->tree translation tables the stage p2p uses as its MPI call
  // argument.
  //
  // IDEMPOTENT, AND THAT IS WHAT MAKES IT SAFE TO CALL AT EVERY EPOCH. The
  // membership predicate reads (nroot, nlev, procgrid) and NOTHING the excursion
  // can move, so the split of a given geometry is the same set forever: a second
  // call in the same state returns without a collective. The epoch entry point
  // (RBDMK::init_tree_channels) calls it on every rebuild anyway, so a future
  // predicate that DID depend on the coverage would be re-split at exactly the
  // point D8 names -- and init(), which is the only place the geometry can
  // change, drops the split so it cannot be inherited by a different geometry.
  // This is the same argument RbdmkNodeMap's once-per-process build already
  // rests on, made explicit here because the plan's D8 says "at epoch time" and
  // this is a DEPARTURE in cost only, not in when membership is allowed to move.
  // A local, communication-free re-evaluation of MY OWN predicate on every call
  // is compared against the recorded one, so an epoch-varying predicate cannot
  // slip past this reasoning silently.
  //
  // -DRBDMK_RED_TREECOMM_SPLIT (test-only) drops one VALID owner from the SPLIT
  // itself, which must be caught by stage_rank()'s named peer guard below.
  void set_tree_ranks_owners(bool on);
  // True when the reduced communicator is active (the mode is on AND the split
  // has happened). Everything else here is meaningful only then.
  bool tree_ranks_owners() const { return owners_; }
  // Does THIS rank own any internal-tree work (the D8 predicate, evaluated for
  // my own cart)? Valid whether or not the mode is on.
  bool owns_tree_work() const { return owns_; }
  // THE GATE the stage bodies read: skip upward/lateral/downward entirely.
  // False in world mode -- a non-owner then runs its empty schedules exactly as
  // it always has, which is what keeps `tree_ranks world` bit-for-bit the
  // shipping path.
  //
  // -DRBDMK_RED_TREECOMM (test-only) makes this return true for ONE VALID OWNER:
  // that rank stays in tree_comm_, keeps a valid translation, and simply STOPS
  // PARTICIPATING -- so its peers post epoch-static receives for messages that
  // never come. The natural failure shape is a HANG, which is why the stage waits
  // are watchdogged (-DRBDMK_TREE_WATCHDOG, rbdmk_tree_comm.cpp): under both
  // flags the RED aborts fast, by name. A run that COMPLETES under the flag is a
  // test failure [C3].
  bool skip_tree_stages() const { return owners_ && (!owns_ || red_no_participate_); }
  // MPI_COMM_NULL on a non-owner, and on every rank in world mode.
  MPI_Comm tree_comm() const { return tree_comm_; }
  // THE SPLIT GENERATION -- THE IDENTITY OF tree_comm_, AND THE REASON IT IS NOT
  // ITS HANDLE. Monotone, bumped inside set_tree_ranks_owners() every time an
  // actual MPI_Comm_split happens, never reset (not by init(), not by dropping
  // the split).
  //
  // WHY A COUNTER AND NOT THE MPI_Comm VALUE [Task 6 review, BLOCKING]. Anything
  // DERIVED from tree_comm_ (the per-universe NodeMap view, a dup, a rank table)
  // has to know whether the communicator it was derived from is still the current
  // one. Caching the handle VALUE and comparing it looks like that test and is
  // not: MPI implementations RECYCLE handle values, so a communicator freed and
  // re-split -- which is exactly what a second `run` after a `change_box` does,
  // because the geometry moved -- can come back with the SAME handle value. A
  // consumer then decides "unchanged" while its own derived state is stale, and
  // if that consumer's rebuild is COLLECTIVE the ranks disagree about whether to
  // enter it. That was a reproducible hang (`tree_ranks owners` +
  // `tree_lateral node`, two runs with a change_box between them, <30 s), and the
  // §3.1 predicate-changed safeguards cannot catch it: the predicate changed
  // LEGITIMATELY with the geometry. They guard the split; this guards everything
  // derived from it.
  //
  // IDENTICAL ON EVERY RANK BY CONSTRUCTION: the split is collective over comm_
  // and every rank -- member or not -- increments on the same call. A consumer
  // that rebuilds whenever its cached generation differs therefore makes the SAME
  // decision on every rank, including a rank that has just become a member and
  // has no cached generation at all.
  long long tree_comm_gen() const { return split_gen_; }
  // THE COMMUNICATOR THE TREE STAGES' POINT-TO-POINT RUNS ON. comm_ in world
  // mode, tree_comm_ under owners. Every MPI call in upward/lateral/downward
  // takes this, and every rank argument passed alongside it must come from
  // stage_rank() -- the two are a pair and neither is meaningful alone.
  MPI_Comm stage_comm() const { return owners_ ? tree_comm_ : comm_; }
  // R7 DUAL-ID RULE, THIS IS THE ONE PLACE IT IS APPLIED. `world_rank` is the
  // IDENTITY every schedule, section, node map and diagnostic uses; the return
  // value is the same peer's rank in stage_comm() and is legal ONLY as an MPI
  // call argument on stage_comm(). In world mode it is the identity function.
  //
  // FATAL (named, collective abort) when asked to translate a peer that owns
  // tree work by the schedule but is NOT in tree_comm_: that is a membership
  // predicate that disagrees with the schedules built from the same geometry,
  // i.e. a deadlock waiting to happen, and the RED that injects it
  // (-DRBDMK_RED_TREECOMM_SPLIT) exists to prove this guard is not decorative.
  int stage_rank(int world_rank) const;
  // Ranks in tree_comm_ (0 in world mode -- ask ncart() for the world size).
  int tree_size() const { return tsize_; }
  // tree rank -> world rank, ascending. Empty in world mode.
  const std::vector<int> &tree_members() const { return t2w_; }

  // Bumped by every rebuild, so a stale peer-indexed buffer elsewhere can be
  // detected by comparing epochs. It replaces the old `margin()` identity check:
  // a rebuild can produce the same peer COUNT with a different peer SET, and
  // (unlike the margin) two different excursions can produce the SAME coverage,
  // so the excursion itself is not an identity for the built topology. The
  // epoch is.
  long long epoch() const { return epoch_; }

  // The BUILT cell coverage of slab `slab` on axis `d`, UNWRAPPED: [lo,hi) with
  // lo possibly negative and hi possibly >= n, exactly as
  // rbdmk_tight_cell_range produces it (and as the hysteresis compares it).
  // axis_producer() is rbdmk_wrap_range of this.
  void covered_cells(int d, int slab, long long &lo, long long &hi) const
  {
    lo = cov_lo_[d][(size_t) slab];
    hi = cov_hi_[d][(size_t) slab];
  }
  // Cells the coverage carries BEYOND the nominal (excursion-free) slab range,
  // maximized over the slabs of axis `d`: 0 when no face on this axis is near a
  // cell boundary, 1 when one face is, 2 when both are. The §21.1 headline
  // number, reported on every rebuild.
  int coverage_extra(int d) const { return extra_[d]; }
  // How many (axis, slab) coverages the LAST rebuild actually widened. Reported
  // alongside coverage_extra, which is a MAX over slabs and therefore often
  // unchanged by a rebuild that widened one slab out of P -- "extra 1/0/0 ->
  // 1/0/0" on its own reads as a no-op when it is not one.
  int grown_slabs() const { return grown_slabs_; }
  // The excursion the CURRENT coverage was last evaluated against, normalized.
  double excursion_norm(int d) const { return e_built_[d]; }

  const std::vector<Peer> &send_peers() const { return send_; }
  const std::vector<Peer> &recv_peers() const { return recv_; }
  // -1 when that cart is not a peer.
  int send_slot_of_cart(int cart) const { return send_slot_[(size_t) cart]; }
  int recv_slot_of_cart(int cart) const { return recv_slot_[(size_t) cart]; }

  // Producer region of `cart` at the near leaf level, per axis, canonical.
  void producer_region(int cart, RbdmkWrapSet w[3]) const;
  const RbdmkWrapSet &my_producer_axis(int d) const { return prod_[d]; }
  const RbdmkTreeBox &my_owned_leaf_box() const { return owned_; }
  bool in_my_producer_region(int i, int j, int k) const
  {
    return prod_[0].contains(i) && prod_[1].contains(j) && prod_[2].contains(k);
  }
  // Cells this rank may legitimately RECEIVE from recv peer slot `slot`:
  // ProducerRegion(peer) INTERSECT my owned box, per axis. Anything outside is a
  // schedule or wire bug, not a physics one, and is treated as fatal.
  const RbdmkWrapSet &recv_axis(int slot, int d) const
  {
    return recv_cells_[(size_t) (3 * slot + d)];
  }
  // The mirror of recv_axis for the OTHER direction: cells this rank may
  // legitimately SEND to send peer slot `slot`, i.e. my producer region
  // INTERSECT that peer's owned box, per axis. It is the same expression the
  // peer evaluates as its own recv_axis for me (§D4 symmetry), so
  //   send_leaf_bound(slot) == peer's recv_leaf_bound(my slot)
  // holds by construction and is what makes the O2 envelope bound agree on the
  // two ends of an edge with nothing exchanged.
  const RbdmkWrapSet &send_axis(int slot, int d) const
  {
    return send_cells_[(size_t) (3 * slot + d)];
  }
  // Leaves that may EVER cross a directed edge in this epoch: the product of
  // the three axis intersections. This is the O2 receive-sizing bound -- static
  // within an epoch, identical on both ends, and the quantity the epoch-rebuild
  // memory guard aggregates.
  long long send_leaf_bound(int slot) const
  {
    return (long long) send_axis(slot, 0).count() * send_axis(slot, 1).count() *
        send_axis(slot, 2).count();
  }
  long long recv_leaf_bound(int slot) const
  {
    return (long long) recv_axis(slot, 0).count() * recv_axis(slot, 1).count() *
        recv_axis(slot, 2).count();
  }

  // ---- upward pass topology (Task 3) --------------------------------------
  // MARGIN-INDEPENDENT, unlike everything above it: parent/child indexing is a
  // pure bit shift, so a level-l box never leaves the level grid and no wrapping
  // is involved [F14]. It is rebuilt along with the coverage-dependent parts only
  // because build() is the one place that knows mycart_ -- rebuilding it is
  // idempotent, not a correctness dependency.
  struct UpBlock {
    int cart = -1, rank = -1;
    RbdmkTreeBox nodes;     // parent nodes exchanged with this peer, iterated lex
    long long count = 0;    // PARENT blocks in this message -- the wire-message
                            // population (matches msgs/bytes/ph.nodes).
    // CHILD-EDGE count this specific peer contributes: how many of the up to
    // 8 children-per-owned-parent are owned by this peer's cart, summed over
    // every owned parent this recv block covers. Computed in the SAME
    // per-child walk that derives UpLevel::edges_remote [F2], so
    // sum(recvs[.].child_edges) == edges_remote EXACTLY, by construction --
    // unlike `count` (parent-blocks), which can differ from the child-edge
    // count by up to 8x (one parent's message can represent anywhere from 1
    // to 8 of that parent's remote child slots). D11's locality split uses
    // THIS field, not `count`, so its sum matches edges_remote's population.
    long long child_edges = 0;
  };
  // One parent level `plev`; the children are at plev+1.
  struct UpLevel {
    RbdmkTreeBox childbox;    // owned_box(plev+1, me) -- the children I hold
    RbdmkTreeBox pbox;        // parent_box(childbox) -- the parents I contribute to
    RbdmkTreeBox owned;       // owned_box(plev, me) -- the parents I must deliver
    RbdmkTreeBox local;       // pbox INTERSECT owned -- never touches the wire
    std::vector<UpBlock> sends, recvs;    // sorted by MPI rank; self excluded
    int max_fanin = 0;        // distinct REMOTE owners among a parent's 8 children
    long long orphans = 0;    // owned parents owning none of their 8 children
    // child->parent edges of the parents I own, split by whether the child is mine.
    // Counted in the same walk that finds max_fanin, so they cost nothing extra and
    // cannot drift from it.
    long long edges_local = 0, edges_remote = 0;
  };
  int n_up_levels() const { return (int) up_.size(); }    // nlev-1
  const UpLevel &up_level(int plev) const { return up_[(size_t) plev]; }

  // ---- lateral (same-level O2I) topology (Task 4) ---------------------------
  // MARGIN-INDEPENDENT like the upward plan, but unlike it this one WRAPS: the
  // 3x3x3 colleague stencil of a node on the edge of the interior grid reaches
  // across the periodic seam, and the wrapped term carries a twist factor.
  //
  // THE STENCIL, THE WRAP, AND THE TWIST -- derived once, here, because getting
  // the sign wrong is a silent wrong answer and not a crash.
  //
  // Node space is the INTERIOR grid n_l[d] = nroot[d]*2^l (D2); there is no
  // E-grid pad in this backend. For an owned target A and a stencil offset
  // delta in {-1,0,1}^3 the source is the box at the UNWRAPPED index u = A+delta,
  // which per axis lies in [-1, n_l]. Write
  //
  //     u = w + shift * n_l,     w in [0,n_l),   shift in {-1,0,+1}
  //
  // (exactly `wrap_index` of the downward demo, downward_core.h:49: w = u % n
  // lifted into [0,n) and shift = (u-w)/n). The box at u is then the box at w
  // DISPLACED BY `shift` WHOLE BOXES, and production's twist identity
  //
  //     Q_l(B + L.n) = tw(n) * Q_l(B),
  //     tw(n)[s] = exp(-i kappa_{l,s} . (n_0 L_0, n_1 L_1, n_2 L_2))
  //
  // (RbdmkNear::twist_factors, rbdmk_near.cpp:226) gives its coefficient as
  // tw(shift) * Q_l(w). So the twist row is indexed by the WRAP SHIFT, with the
  // SAME sign convention:
  //
  //     sh = ((shift_0+1)*3 + (shift_1+1))*3 + (shift_2+1),   sh == 13 identity.
  //
  // This is the same convention RbdmkNear::pad_by_twist_field uses for the
  // E-grid pad (rbdmk_near.cpp:417): there the LOW pad box at E-index i0 < npad
  // takes its value from interior box j0 = i0 + ninner with n0 = -1, i.e. the pad
  // box sits `ninner` boxes BELOW its source, which in interior coordinates is
  // u = w - n_l, shift = -1 -- so a colleague offset that wraps LOW uses twist row
  // shift = -1 and one that wraps HIGH uses shift = +1. The production-pad oracle
  // in test_treelat.cpp is the arbiter: it shares only the twist TABLE with the
  // code below, never this indexing.
  //
  // RECORDS ARE NEVER DEDUPLICATED ACROSS WRAP IMAGES. On a coarse axis
  // (n_l <= 2) two different offsets from one target reach the SAME wrapped
  // source node with DIFFERENT shifts, and the two terms differ by a twist
  // factor. Merging them -- or attaching the shift to the SOURCE instead of to
  // the record -- silently drops one image. All 27 records per target are kept,
  // each carrying its own shift.
  struct LatPeer {
    int cart = -1, rank = -1;
    // Source node ids exchanged with this peer: SORTED, UNIQUE, ASCENDING. A node
    // feeding several of my targets (through different offsets, or through the
    // same offset from different targets) still crosses the wire ONCE.
    std::vector<long long> ids;
    std::vector<int> ijk;    // 3 per id, decoded once so packing needs no division
    long long block = 0;     // first block index of this peer in the level's buffer
    long long count() const { return (long long) ids.size(); }
  };
  // Where a record's source coefficients live: either a node I own (read straight
  // out of Q(l)) or a block of the level's receive buffer.
  struct LatSrc {
    bool local = false;
    int i = 0, j = 0, k = 0;    // local only: coordinates in Q(l)'s box
    long long block = 0;        // remote only: block index in the receive buffer
    // NOT read by production, which takes the shift from the RECORD. It exists so
    // that -DRBDMK_RED_LAT_DEDUP (the control that proves the record/source split
    // matters) is a two-line injection instead of a rewrite. -1 = unset.
    short shift = -1;
  };
  struct LatRec {
    int tgt = 0;         // slot of the target node in I(l) (RbdmkNodeFieldT::slot order)
    int src = 0;         // index into LatLevel::src
    short soff = 0;      // stencil offset index 0..26; diagnostic only
    short shift = 13;    // twist row for this record; 13 = identity, never applied
  };
  struct LatLevel {
    RbdmkTreeBox owned;                   // owned_box(l, me): my target nodes
    std::vector<LatPeer> sends, recvs;    // sorted by MPI rank; self excluded
    std::vector<LatSrc> src;
    std::vector<LatRec> rec;              // rec[0,nlocal) are the LOCAL ones
    long long nlocal = 0;
    long long sblocks = 0, rblocks = 0;   // total blocks in each buffer
    long long dup_pairs = 0;              // record pairs sharing (target, source)
                                          // with DIFFERENT shifts -- the count the
                                          // duplicate-wrap gate pre-asserts
    // src entries by origin: local = a node of mine read out of Q(l), remote = a
    // block of the receive buffer. src_local + src_remote == src.size(), and
    // src_remote == rblocks. §17's "actual RBDMK source-node blocks".
    long long src_local = 0, src_remote = 0;
  };
  int n_lat_levels() const { return (int) lat_.size(); }    // nlev
  const LatLevel &lat_level(int l) const { return lat_[(size_t) l]; }

  // ---- downward (parent J -> child J) topology (Task 5) ---------------------
  // MARGIN-INDEPENDENT and WRAP-FREE, exactly like the upward plan and for the
  // same reason: parent/child indexing is a pure bit shift. It is the upward
  // plan read backwards, and deliberately uses the same boxes:
  //
  //   ownedP  = owned_box(plev, me)             the parents whose J I hold
  //   ownedC  = owned_box(plev+1, me)           the children whose J I must fill
  //   pofmine = parent_box(ownedC)              the parents my children need
  //   local   = ownedP INTERSECT pofmine        never touches the wire
  //   send  to  q: ownedP  INTERSECT parent_box(owned_box(plev+1, q))
  //   recv from q: pofmine INTERSECT owned_box(plev, q)
  //
  // Both sides derive their box from the OTHER side's owned boxes, i.e. from the
  // geometry alone, so my send box to q and q's recv box from me are literally
  // the same expression on the same inputs -- nothing is negotiated.
  //
  // ONE PARENT BLOCK PER PEER, NOT ONE PER CHILD. What crosses the wire is the
  // parent's J, once per peer that owns ANY of its children; the RECEIVER copies
  // it into every child of that parent it owns. A peer owning four children of
  // one parent therefore receives one block, not four -- up to 8x fewer bytes,
  // and it is the discipline the downward-pass demo (test/rbdmk/upward,
  // DownwardExchange) was proven with.
  //
  // COVERAGE IS EXACT, AND CHECKED. owned_box(plev, .) partitions level plev, so
  // local + the recv boxes partition pofmine: every child's parent arrives
  // exactly once, from exactly one place. build_downward() asserts the count
  // identity rather than leaving it as prose, because a child whose parent block
  // never arrived would keep whatever was in the buffer -- a stale answer, not a
  // crash.
  struct DownBlock {
    int cart = -1, rank = -1;
    RbdmkTreeBox nodes;     // PARENT nodes exchanged with this peer, iterated lex
    long long count = 0;    // PARENT blocks in this message (the wire-message
                            // population).
    // CHILD-EDGE count this peer's children account for -- the downward
    // mirror of UpBlock::child_edges [F2]: how many of the up to 8
    // children-per-owned-parent this peer owns, summed over every owned
    // parent this send block covers. sum(sends[.].child_edges) ==
    // DownLevel::edges_remote EXACTLY, by construction. Only `sends` carries
    // this (downward's remote population is the SEND side -- I own the
    // parent and send to remote children's owners); `recvs` leaves it 0.
    long long child_edges = 0;
  };
  // One parent level `plev`; the children are at plev+1.
  struct DownLevel {
    RbdmkTreeBox ownedP, ownedC, pofmine, local;
    std::vector<DownBlock> sends, recvs;    // sorted by MPI rank; self excluded
    int max_fanout = 0;    // distinct REMOTE child-owners among a parent's 8
                           // children, maximized over the parents I own
    // parent->child edges of the parents I own, split by whether the child is mine.
    // Counted in the same walk as max_fanout.
    long long edges_local = 0, edges_remote = 0;
  };
  int n_down_levels() const { return (int) down_.size(); }    // nlev-1
  const DownLevel &down_level(int plev) const { return down_[(size_t) plev]; }

  // Canonical leaf id <-> cell coordinates at the near leaf level.
  void leaf_coords(long long id, int c[3]) const;
  long long leaf_id(int i, int j, int k) const;

  // Human-readable "[a,b)+[c,d)" for the fatal messages.
  static void format_axis(const RbdmkWrapSet &w, char *buf, int n);

 private:
  // The same collective stop the comm layer and the transport use, spelled the
  // same way, for the same reason: a schedule invariant that fails is either
  // identical on every rank or it is a corruption, and in both cases unwinding
  // ONE rank out of a build that the others are about to follow into a
  // collective converts a diagnosable abort into a hang. init()'s argument
  // checks still throw -- those are caller-contract violations detectable before
  // any peer state exists -- but anything discovered while BUILDING the schedule
  // goes through here.
  [[noreturn]] void die(const char *what) const;
  // Owned leaf-cell range of slab `slab` on axis `d` -- the per-axis factor of
  // RbdmkTreeGeom::owned_box, extracted by asking for a cart that has this slab
  // on this axis.
  RbdmkTreeRange axis_owned(int d, int slab) const;
  RbdmkWrapSet axis_producer(int d, int slab) const;
  void build();
  void build_upward();
  void build_lateral();
  void build_downward();

  MPI_Comm comm_ = MPI_COMM_NULL;
  const RbdmkTreeGeom *g_ = nullptr;
  std::vector<int> rank_map_;
  int mycart_ = -1, myrank_ = -1;
  // ---- D8 state. All of it is a function of the GEOMETRY, not the coverage ---
  MPI_Comm tree_comm_ = MPI_COMM_NULL;    // owned; MPI_COMM_NULL off-mode/non-owner
  bool owners_ = false;                   // the mode, AND the split, are live
  bool owns_ = false;                     // my own D8 predicate
  int tsize_ = 0;                         // ranks in tree_comm_
  long long split_gen_ = 0;               // see tree_comm_gen(); MONOTONE, never reset
  bool red_no_participate_ = false;       // -DRBDMK_RED_TREECOMM only; false otherwise
  std::vector<int> w2t_;                  // world rank -> tree rank, -1 outside
  std::vector<int> t2w_;                  // tree rank -> world rank, ascending
  void free_tree_comm();
  // Built coverage, per axis, per slab: the UNWRAPPED half-open cell range.
  // These ARE the schedule's dynamic state -- everything else below is derived
  // from them plus the geometry.
  std::vector<long long> cov_lo_[3], cov_hi_[3];
  double e_built_[3] = {0.0, 0.0, 0.0};
  int extra_[3] = {0, 0, 0};
  int grown_slabs_ = 0;
  long long epoch_ = 0;
  bool built_ = false;

  RbdmkWrapSet prod_[3];    // my producer region, per axis
  RbdmkTreeBox owned_;      // my owned leaf box
  std::vector<Peer> send_, recv_;
  std::vector<int> send_slot_, recv_slot_;
  std::vector<RbdmkWrapSet> recv_cells_;    // 3 per recv peer
  std::vector<RbdmkWrapSet> send_cells_;    // 3 per send peer
  std::vector<UpLevel> up_;                 // parent level 0..nlev-2
  std::vector<LatLevel> lat_;               // level 0..nlev-1
  std::vector<DownLevel> down_;             // parent level 0..nlev-2
};

// ===========================================================================
// O2 -- THE ENVELOPE-PER-EDGE LEAF PROTOCOL. READ THIS BEFORE TOUCHING EITHER
// LEAF STAGE; IT IS THE CORRECTNESS CORE.
// ===========================================================================
//
// WHAT IT REPLACES. Until this task each directed leaf edge cost THREE messages
// per phase per step: an int count, an id list, and the payload -- 5,248 leaf
// messages out of 7,744 total at np=96 moving ~20 bytes each (§0). The
// protocol below costs ONE, unconditionally, and on a normal step that one
// message carries no ids at all.
//
// ---------------------------------------------------------------------------
// THE UNIVERSE, AND WHEN IT MOVES
// ---------------------------------------------------------------------------
// The PEER UNIVERSE is the O1 tight-region peer set: the directed pairs
// (producer, owner) with ProducerRegion(producer) INTERSECT OwnedBox(owner)
// nonempty. Both ends derive it from (geometry, e') alone, so it is symmetric
// with nothing negotiated. It changes ONLY when RbdmkTreeSchedule::set_excursion
// rebuilds -- a decision that is global, monotone and identical on every rank --
// and such a rebuild is an EPOCH TRANSITION: every channel is re-init()ed, every
// edge is reset to DISCOVERY, and the schedule's epoch counter moves. Nothing
// else in a run can add, remove, or re-index an edge. Membership churn inside
// an epoch (atoms crossing leaves, LAMMPS migrating atoms) never touches the
// universe: it only changes WHICH leaves ride a given edge.
//
// ---------------------------------------------------------------------------
// ONE ENVELOPE PER EDGE PER PHASE PER STEP -- WHY THERE IS NO PARKED STATE
// ---------------------------------------------------------------------------
// EVERY directed edge of the universe exchanges EXACTLY ONE message in each of
// the two phases (reduce: producer -> owner; scatter: owner -> producer) on
// EVERY step, whether or not it has anything to say. The message pattern is
// therefore a static function of the epoch, and both ends post exactly the
// requests the other end will satisfy -- deadlock-freedom is structural, not
// argued.
//
// The tempting alternative -- an edge with no traffic sends nothing and the
// receiver posts nothing -- was designed and REJECTED. Once a receiver has
// stopped listening on an edge, a producer that acquires a leaf on that edge
// has no in-band way to say so: any reactivation needs a second control path
// (a wildcard probe, a rendezvous, a side-channel), and every variant either
// reintroduces a per-step control message or admits a step where a rank posts
// a receive that can never arrive. An EMPTY envelope costs ONE int on the wire
// and removes the entire class of failure. (True parking for the ranks >> leaves
// regime belongs with the brief's §13 tree communicator; it is recorded as
// future work, not implemented.)
//
// ---------------------------------------------------------------------------
// THE THREE OPCODES
// ---------------------------------------------------------------------------
//   NEW(n)  n leaf ids ride along and REPLACE the edge's cached ordered list;
//           the payload is n blocks in that order. n >= 1 always: an edge that
//           has become empty says EMPTY, never NEW(0).
//   SAME    zero id words. The payload is |cached| blocks in the cached order.
//           FORBIDDEN while the edge is in DISCOVERY.
//   EMPTY   bare header, no ids, no payload. The edge carries nothing THIS
//           step. It does NOT clear the cached list -- an edge that empties and
//           refills with the same set goes EMPTY... EMPTY, SAME with no ids
//           spent at all.
//
// SENDER-DRIVEN, TOTALLY. The receiver never decides anything: it reads the
// opcode and follows. Let `cur` be the edge's current ordered id list (ascending
// canonical leaf ids) and (`cached`, `valid`) its state, with valid == false
// meaning DISCOVERY:
//
//   cur empty                                  -> EMPTY   (state untouched)
//   valid && cur == cached                     -> SAME
//   otherwise                                  -> NEW(|cur|); cached = cur, valid = true
//
// and on receipt:
//
//   EMPTY -> 0 blocks this step; state untouched
//   SAME  -> ASSERT(valid); |cached| blocks, cached order
//   NEW   -> n blocks; cached = the ids just read; valid = true
//
// Three properties fall straight out, and each has a gate:
//   (i)   valid == true implies cached is NON-EMPTY (NEW(0) is never sent), so
//         "SAME with an empty list" is not a reachable ambiguity.
//   (ii)  after an epoch rebuild both ends have valid == false, so the first
//         message on every edge is NEW or EMPTY. A SAME arriving in DISCOVERY
//         is a protocol violation and aborts -- it is the one thing a receiver
//         cannot recover from, because it would silently unpack the payload
//         against a list from the PREVIOUS epoch.
//   (iii) the two ends' `cached` lists are equal after every message, because
//         only NEW writes them and NEW carries the ids explicitly.
//
// ---------------------------------------------------------------------------
// THE WIRE FORMAT, AND WHY THE IDS COME LAST
// ---------------------------------------------------------------------------
//     [0..3]   int op            SAME | NEW | EMPTY
//     [4..7]   int n             NEW: the id/block count. SAME: 0. ABSENT when
//                                EMPTY -- an EMPTY envelope is FOUR bytes, the
//                                opcode and nothing else, so it costs exactly
//                                what the count message it replaced cost and
//                                the protocol change is not a byte regression
//                                on the edges that dominate at high rank count.
//     [8..]    T   payload[nblocks * 2 * nlev * p]      (absent when EMPTY)
//     [after]  long long ids[n]                          (NEW only)
//
// The ids sit AFTER the payload, which looks backwards and is deliberate: the
// payload then starts at a FIXED offset (8) whatever the opcode turns out to
// be, so the pack loop can write blocks into the envelope in place before the
// opcode is known -- which is what makes the unchanged step a pure refill with
// no second pass and no scratch copy. The receiver can still find the ids: n is
// in the header and the block width is a channel constant. Alignment is exact,
// not lucky: the payload width 2*nlev*p is EVEN, so n * width * sizeof(T) is a
// multiple of 8 for T = float as well as double, and the id block is 8-aligned.
//
// ---------------------------------------------------------------------------
// RECEIVE SIZING, AND WHERE THE MEMORY GUARD LIVES [F5, rev3]
// ---------------------------------------------------------------------------
// A receiver cannot know the envelope's size in advance, and the protocol
// deliberately refuses to tell it (that message is exactly the count handshake
// this task deletes). Instead every edge has a STATIC per-epoch byte BOUND
//
//     header + bound_leaves * (payload width + sizeof(long long))
//     bound_leaves = |ProducerRegion(producer) INTERSECT OwnedBox(owner)|
//
// which both ends compute from the schedule alone and therefore agree on. The
// receive is posted at that bound with MPI_BYTE and the ACTUAL length comes
// from MPI_Get_count. Capacity is grown only at epoch rebuilds.
//
// The old per-step collective memory guard is GONE. Its work moves to
// init() (the epoch transition), where the aggregate of every edge bound is
// accumulated with overflow-checked arithmetic and compared -- collectively,
// against an Allreduced maximum, BEFORE a single buffer is grown -- to the cap.
// A pathological coverage must trip that guard, not an integer overflow and not
// bad_alloc. Per step there is only a LOCAL bound check followed by MPI_Abort,
// never a collective on a subset of ranks. After this task the pre-existing
// excursion Allreduce is the only per-step collective in the leaf interface.
//
// ---------------------------------------------------------------------------
// SCATTER IS THE SAME MACHINE RUN BACKWARDS
// ---------------------------------------------------------------------------
// The scatter's edges are the reduce's edges reversed, its `cur` list on edge k
// is exactly the id list the reduce DELIVERED on edge k this step, and it uses
// the same three opcodes against its OWN cached state. It is kept as its own
// state rather than aliased onto the reduce's on purpose: the owner's record is
// then still what crosses the wire whenever it changes (D8's property), so the
// consumers == producers invariant remains a TESTED fact and not a tautology.
// In steady state that state never diverges, so the scatter's fast path is a
// SAME with zero id words too; on a membership-change step the ids ride twice
// in the step (once per direction), which is the price of keeping the mirror
// falsifiable and is paid only on change steps. The structural half of the
// invariant -- that the two directions index the same edge set -- is free, and
// the value half is checked by the §6 debug gate below.
enum RbdmkLeafOp { RBDMK_LEAF_SAME = 0x5A31, RBDMK_LEAF_NEW = 0x5A32, RBDMK_LEAF_EMPTY = 0x5A33 };

// Header, exactly as it sits on the wire. Two ints, no padding, 8 bytes, so the
// payload behind it is aligned for double as well as float. `n` is redundant
// for SAME and EMPTY (it is 0) and carries NEW's id count; encoding it in the
// sign of `op` would save four bytes on a message whose problem is that it
// EXISTS, and would cost every reader a decode.
struct RbdmkLeafHdr {
  int op;
  int n;
};
static_assert(sizeof(RbdmkLeafHdr) == 8, "the leaf envelope header must be exactly 8 bytes");

// One directed edge's cached layout + its per-step decision. `ids` is the
// agreed ordered list (ascending canonical leaf ids); `valid == false` is
// DISCOVERY. Everything else is per step and exists so the stats can be read
// off without a second pass.
struct RbdmkLeafEdge {
  std::vector<long long> ids;    // the cached ordered layout
  bool valid = false;            // false == DISCOVERY: SAME is forbidden
  int op = RBDMK_LEAF_EMPTY;     // this step's opcode
  int nblocks = 0;               // blocks carried this step (0 when EMPTY)
  long long bound_leaves = 0;    // epoch-static max ids that may cross
  long long bound_bytes = 0;     // epoch-static max envelope size
  long long empties = 0, news = 0, sames = 0;    // cumulative, per edge (§18)
  void reset_epoch(long long bl, long long bb)
  {
    ids.clear();
    valid = false;
    op = RBDMK_LEAF_EMPTY;
    nblocks = 0;
    bound_leaves = bl;
    bound_bytes = bb;
    empties = news = sames = 0;
  }
};

// ===========================================================================
// O3 -- THE FUSED HEAD/TAIL LEAF PACKET, AND THE TRANSPORT THAT OWNS THE WIRE
// ===========================================================================
//
// WHY. After O2 every directed leaf edge costs exactly one envelope per phase
// per step -- and at np=96 on the production deck 1,789 of 1,920 of them are
// EMPTY (Task 3 §5.2). The two channels (FP32 tail, FP32 head in production --
// [I2] this said FP64 head, see the header) run that whole
// round TWICE, once each, over an IDENTICAL leaf topology: Task 3 §5.4 measured
// the head and tail cached/active/stale layout counts equal at every cell,
// because both channels bin the SAME atoms with the SAME injectors. So the
// dominant term -- alpha x messages, of which 93% carry nothing -- is being paid
// twice for one topology. Fusing the two channels' payloads into ONE envelope
// per edge halves it: 7,680 -> 3,840 leaf messages at np=96, and the saving
// applies to the EMPTY envelopes too, which is where the mass is.
//
// ---------------------------------------------------------------------------
// THE FUSED WIRE FORMAT -- SEGREGATED BLOCKS, IDS STILL LAST
// ---------------------------------------------------------------------------
// C channels are registered with the transport, in a FIXED order that is a
// program constant (production: tail then head). Channel c has a per-leaf block
// width of w_c BYTES = 2 * nlev * p_c * sizeof(T_c), and P_c = sum_{c'<c} w_c'
// is its prefix. With n blocks on the edge this step and W = sum_c w_c:
//
//     [0..3]        int op                SAME | NEW | EMPTY
//     [4..7]        int n                 NEW: block count; SAME: 0; ABSENT for
//                                         EMPTY (an EMPTY envelope is 4 bytes)
//     [8 + n*P_c ..]  channel c payload   n blocks x w_c bytes, block m at
//                                         8 + n*P_c + m*w_c
//     [8 + n*W ..]  long long ids[n]      NEW only
//
// SEGREGATED, NOT INTERLEAVED, and the order is tail then head. Interleaving
// would put a block at an offset that depends on the other channel's width and
// would scatter each channel's pack into n strided pieces; segregated
// blocks keep each channel's pack a contiguous run of memcpys at a single base,
// which is the shape the O2 fast path already has.
//
// NO IMPLICIT WIDENING OR NARROWING [§8]. Each channel's bytes are ITS OWN
// scalar's bytes; the transport moves BYTES and never reads a coefficient. A
// float block is 4-byte floats on the wire and a double block is 8-byte doubles,
// exactly as before fusion. The envelope is exchanged with MPI_BYTE, which is
// what makes a mixed-precision packet expressible at all.
//
// ALIGNMENT IS EXACT, NOT LUCKY, and it is worth the two lines of arithmetic
// because a channel MAY be FP64 -- the head is FP32 in production but FP64 under
// -DRBDMK_HEAD_FP64_ORACLE ([I2]: this used to assert the head simply IS FP64) --
// and a misaligned double load is a fault on some targets and merely slow on x86.
// The derivation below holds for BOTH widths, which is why the FP32 head changed
// nothing here:
//   * w_c = 2 * nlev * p_c * sizeof(T_c). The factor 2 (re,im) makes the SLOT
//     count even, so w_c is a multiple of 2*sizeof(T_c) >= 8 for both float
//     (8 * nlev * p) and double (16 * nlev * p). Every w_c is therefore a
//     multiple of 8.
//   * hence every prefix P_c and the total W are multiples of 8, and n*P_c is
//     too, for every n. The header is exactly 8 bytes. So EVERY channel region
//     and the trailing id block start at an 8-byte boundary, for every opcode
//     and every block count.
//   * the envelope buffer itself is a std::vector<long long>, so its base is
//     8-aligned by construction.
// The tail-first ordering is NOT required by alignment (both orders align); it
// is fixed by the registration order so that the two ends of an edge agree, and
// init() Allreduces the layout signature (C, w_0..w_{C-1}) so a rank that
// registered a different p cannot silently address the wrong region.
//
// OFFSETS DEPEND ON n, AND THAT IS DELIBERATE. A layout with static per-edge
// offsets (channel c at the edge's BOUND rather than at its actual block count)
// would make the offsets constant but would force every envelope to be
// bound-sized on the wire -- trading the message win for a bandwidth blow-up on
// a phase that is latency-bound. The offsets are therefore recomputed from n
// once per edge per step, which is two multiplies, and the fast path's n is the
// cached layout size, known before the pack starts.
//
// ---------------------------------------------------------------------------
// ONE STATE MACHINE, ONE EDGE STATE, ONE LAYOUT -- CHANNEL PRESENCE IS STATIC
// ---------------------------------------------------------------------------
// The transport owns the ENTIRE O2 protocol: the peer universe, the per-edge
// (cached ids, valid) state, the opcodes, the envelope buffers, the requests,
// the bounds and the epoch guard. The channels own only their payload bytes.
// There is exactly ONE edge state per (edge, phase) no matter how many channels
// are registered -- two parallel state machines on one wire is precisely the
// divergence this design exists to make unrepresentable.
//
// That is sound because CHANNEL PRESENCE IS STATIC PER RUN: RbdmkNear::
// sample_tail returns exactly p modes or exactly none for the whole run, and
// hbatch_ is built once in setup(), so which channels exist is decided before
// the first step and never changes. And the two channels' leaf TOPOLOGY is
// identical by construction -- inject_tail and inject_head walk the same owned
// atoms and bin them with the same cell_of, so a leaf is touched by one iff it
// is touched by the other. The transport therefore drives membership from the
// PRIMARY client's touched set and CHECKS the others against it:
//   * always (cheap, O(1)): the touched-leaf COUNTS must be equal;
//   * under -DRBDMK_TREE_FUSE_GATE: the full sorted id sets must be equal.
// -DRBDMK_RED_FUSE_DIVERGE is the control that makes the two channels disagree
// on purpose and must abort.
//
// A single-channel configuration (tail-only, or the full-head p=0 case) is not
// a special path: it is C = 1, P_0 = 0, and the envelope degenerates to exactly
// the Task 3 layout, byte for byte.
class RbdmkLeafTransport;

// One payload channel of a fused leaf packet. RbdmkTreeComm<T> is the only
// implementation; the interface exists so that the transport can carry an FP32
// and an FP64 channel in one message without either being templated on the
// other's scalar.
//
// EVERY HOOK IS PER BLOCK OR PER ROUND, NEVER PER BYTE. The transport does the
// memcpys itself from the pointers `leaf_reduce_src`/`leaf_scatter_src` hand
// back; only the two operations that need the channel's TYPE -- the accumulating
// unpack (`+=` on T) and the store into a typed leaf field -- are virtual calls
// on the block, and both already cost a memcpy of 2*nlev*p scalars.
class RbdmkLeafPayload {
 public:
  virtual ~RbdmkLeafPayload() {}
  // Bytes one leaf's payload occupies for this channel: 2 * nlev * p * sizeof(T).
  // MUST be a multiple of 8 (see the alignment derivation above).
  virtual long long leaf_block_bytes() const = 0;
  virtual const char *leaf_name() const = 0;
  // Buffers this channel holds that are NOT the transport's -- the tree-interior
  // fields. Charged to the epoch memory guard as the fixed part.
  virtual long long leaf_fixed_footprint() const = 0;
  // The leaves this rank injected partials for THIS step, in the producing
  // field's activation order. The PRIMARY client's list drives routing.
  virtual const std::vector<long long> &leaf_touched() const = 0;

  virtual void leaf_reduce_begin() = 0;    // owned_.begin_step()
  // Read-only pointer to leaf `id`'s partial block, or null if this channel does
  // not have it (which is fatal in the transport, and names the channel).
  virtual const void *leaf_reduce_src(long long id) const = 0;
  // ACCUMULATE one block into this channel's owned-leaf field.
  virtual void leaf_reduce_add(long long id, const void *src) = 0;

  virtual void leaf_scatter_begin() = 0;    // incoming.begin_step()
  // Read-only pointer to this channel's J payload for the owned leaf at cell c.
  virtual const void *leaf_scatter_src(const int c[3]) const = 0;
  // STORE one block into this channel's incoming leaf field.
  virtual void leaf_scatter_store(long long id, const int c[3], const void *src) = 0;

  // Called once per round with this client's index, so the channel can copy the
  // round's counters into its own stats block. See the attribution rule at
  // RbdmkLeafTransport::client_data_bytes.
  virtual void leaf_round_done(const RbdmkLeafTransport &tr, int idx, bool is_reduce) = 0;
};

// ===========================================================================
// O4 -- PERSISTENT MPI REQUESTS FOR THE LEAF FAST PATH [EXPERIMENT, §10]
// ===========================================================================
//
// Behind -DRBDMK_TREE_PERSISTENT ONLY. Off (the default), none of this exists
// -- no member, no branch, no call -- so an unflagged build is the pre-O4
// source verbatim.
//
// THE MOTIVATING OBSERVATION. On a SAME/EMPTY step (the overwhelming majority
// -- §5.2 measured 1,789/1,920 EMPTY envelopes at np=96) the fast path posts
// the identical receive at the identical buffer, identical count, identical
// peer, identical tag, every step. That is exactly what MPI_Recv_init exists
// for: pay the request-setup cost ONCE per epoch instead of once per step, and
// replace MPI_Irecv with MPI_Start (or MPI_Startall) on a request the library
// already knows everything about.
//
// THE CENTRAL DESIGN PROBLEM, AND WHY SENDS STAY ORDINARY. A persistent
// request's byte count is fixed at MPI_Send_init/Recv_init and cannot vary
// step to step. RECEIVES already satisfy this: every recv is posted at the
// edge's epoch-static bound_bytes (the region-intersection maximum), and
// receiving FEWER bytes than the posted count is explicitly legal under the
// MPI standard -- MPI_Get_count reports the actual length exactly as it does
// today. SENDS do not have this property: an envelope's wire length depends on
// this STEP's opcode (EMPTY is 4 bytes; SAME/NEW carry the fused payload), so
// a persistent send would have to be fixed at some one of those lengths. Three
// options were on the table:
//   (a) persistent RECEIVES ONLY; sends stay ordinary MPI_Isend.
//   (b) persistent BOTH, with every send padded to the bound -- correct, but
//       every EMPTY envelope (the majority of the traffic) would move
//       bound_bytes on the wire instead of 4, which is a bandwidth
//       regression on precisely the messages this backend's whole design
//       (O2's envelope protocol, O3's fusion) exists to keep tiny.
//   (c) reject persistent sends outright and do recv-only, permanently.
// (a) is implemented. It is the only one of the three that is sound without a
// measured tradeoff attached to it, and the brief asks to investigate it
// first for exactly that reason. (b) was not implemented: its cost (padding
// every EMPTY to the bound) is visible in the wire-bytes column alone, with no
// plausible upside over (a) in the tiny-message, EMPTY-dominated regime this
// backend runs in, so it did not clear the bar for a second experimental path
// worth maintaining. If (a) measures as a negative result, that IS the §22
// negative result for O4 -- see the Task 5 report.
//
// SEPARATE REQUEST SETS PER PHASE. reduce()'s receives (owner <- producer,
// red_recv_/red_rbuf_, TAG_VAL) and scatter()'s receives (producer <- owner,
// sc_recv_/sc_rbuf_, TAG_SC_VAL) are different edges with different buffers
// and different tags, so each phase gets its own persistent request array:
// rpersist_red_ and rpersist_sc_. Both are COMPACTED (self excluded, since the
// self edge never touches the wire) and kept in ASCENDING SLOT ORDER, which is
// stable for the lifetime of an epoch because selfsend/selfrecv are schedule
// properties; rslot_red_/rslot_sc_ record the slot each compacted entry
// belongs to, computed once at init() instead of once per step.
//
// TEARDOWN AND RE-INIT. Every call to RbdmkLeafTransport::init() -- whether it
// is a genuine epoch transition (set_excursion() rebuilt) or just a channel
// re-registering against the SAME epoch (every gate's H.reinit() does this) --
// reallocates red_rbuf_/sc_rbuf_ at (possibly new) bounds. A persistent
// request bound to the OLD buffer address or the OLD count would be a
// use-after-free or a silent truncation the moment those vectors resize, so
// free_persistent() runs FIRST, before any buffer is touched, and the fresh
// set is built AFTER every buffer is sized and filled. This is why the
// teardown/re-init pairing is exercised by every existing gate that calls
// H.reinit() (test_treeleaf.cpp's T6 transition matrix, row 6) without any
// special-cased test scaffolding: persistence is transparent to every case
// that already re-inits the channel.
//
// NO REQUEST LEAK. persist_init_/persist_free_ count every MPI_Recv_init and
// every MPI_Request_free call, respectively (never a request COUNT estimate --
// the actual calls). A run with no outstanding requests at teardown satisfies
// persist_init_ == persist_free_ exactly; row 6 asserts this after an explicit
// free_persistent() call following the whole transition matrix, INCLUDING the
// epoch rebuild in case_t23 (which tears down and rebuilds the previous
// epoch's requests before the new epoch's are made).
//
// WAITALL SEMANTICS ARE UNCHANGED. A started persistent request is waited on
// exactly like an ordinary one (MPI_Waitall over the SAME rreq_/rstat_
// buffers the non-persistent path already uses) and MPI_Get_count is consulted
// identically after it completes -- the persistent request becomes INACTIVE
// after the wait and is re-started next step by MPI_Start; it is never
// recreated and never freed until the next init() or the transport's
// destructor.

// The leaf interface's wire. Owns the O2 protocol and the fused packet; carries
// 1..RBDMK_LEAF_MAX_CHANNELS payload channels.
//
// LIFECYCLE, and the order matters:
//     tr.reset();                       // drop any previous epoch's clients
//     chan_a.init(&sched, p_a, cap, &tr);   // each channel registers itself
//     chan_b.init(&sched, p_b, cap, &tr);
//     tr.init(&sched, cap);             // COLLECTIVE: the epoch transition
// then per step
//     chan_a.set_reduce_input(...); chan_b.set_reduce_input(...); tr.reduce();
//     ... each channel's tree interior ...
//     chan_a.set_scatter_output(...); chan_b.set_scatter_output(...); tr.scatter();
// A channel init()ed WITHOUT a transport pointer gets its own private one and
// drives it from reduce_leaves()/scatter_leaves(), which is exactly the Task 3
// behaviour and is what every single-channel gate and every C=1 production
// configuration uses.
class RbdmkLeafTransport {
 public:
  static constexpr int MAX_CHANNELS = 4;

  // Both are defined OUT OF LINE, in rbdmk_tree_comm.cpp, and that is a
  // requirement rather than a style choice: this class holds a
  // unique_ptr<RbdmkNodeRelay> to an INCOMPLETE type (see the forward
  // declaration at the top of this header, and the include-cycle note there),
  // and both the constructor and the destructor have to be able to run
  // ~unique_ptr, which needs the complete type. The .cpp is where it is.
  RbdmkLeafTransport();
  // Frees any persistent requests still outstanding (RBDMK_TREE_PERSISTENT
  // builds only; a no-op declaration otherwise) so a transport going out of
  // scope mid-epoch cannot leak them.
  ~RbdmkLeafTransport();

  // Drop every registered client. Must be called before re-registering after an
  // epoch rebuild; registering the same client twice is fatal.
  void reset();
  void add_client(RbdmkLeafPayload *c);

  // D11/D2 wiring: a BORROWED node map (built once per epoch by the caller,
  // e.g. RBDMK::init_tree_channels()) and the stats-enabled flag. `nm_` is
  // wired unconditionally in production regardless of RBDMK_TREE_STATS, so
  // EVERY classification site (locality counters, size histograms, peer
  // lists, the fine-grained post/test timing splits) gates on `stats_on_`
  // too -- not just on `nm_` being non-null. An earlier version gated only
  // on `nm_`, reasoning the array lookups were "as cheap as the existing
  // msgs/bytes counters"; the paired stats-off timing gate measured a real,
  // same-signed ~4.5% Kspace-time slowdown at np=8 from that alone, so this
  // is now the same `cond ? MPI_Wtime() : 0.0` idiom rbdmk.cpp's outer
  // timers already use, applied to every D11 site: off means unchanged,
  // measured, not assumed.
  void set_nodemap(const RbdmkNodeMap *nm) { nm_ = nm; }
  void set_stats(bool on) { stats_on_ = on; }
  // THE RUN'S REPORT STREAM (rank 0's logfile-or-screen), for the §19 census
  // this class prints from report_scatter_fanout(). BORROWED, may be null (then
  // stdout). It exists because a campaign cell runs `-screen none` and captures
  // the LOG: a census written to bare stdout goes to the job's stdout and is
  // invisible in the cell log, which is exactly how the Task 2 diagnosis
  // campaign came to record this census as "absent everywhere" [Task 4 review
  // FIX 3]. Same bug class as the D14 calibration banner fixed in Task 2.
  void set_report_stream(FILE *fp) { fp_ = fp; }
  const RbdmkNodeMap *nodemap() const { return nm_; }
  bool stats_on() const { return stats_on_; }
  // D14/[C22] wiring: a BORROWED clock calibration (RBDMK::setup(), stats
  // init) and a BORROWED node-pair matrix accumulator (RBDMK_TREE_STATS_
  // VERBOSE only; null otherwise). Same borrowed-pointer convention as
  // set_nodemap() -- built once by the caller, never owned here.
  void set_clock_calib(const RbdmkClockCalib *c) { calib_ = c; }
  void set_matrix(RbdmkNodePairMatrix *m) { mat_ = m; }
  const RbdmkClockCalib *clock_calib() const { return calib_; }
  int nclients() const { return (int) cl_.size(); }
  const RbdmkLeafPayload *client(int c) const { return cl_[(size_t) c]; }

  // D10/§19: reduces and prints the scatter fan-out census scatter()
  // computed locally (see ratio_pending_'s doc), if one is pending. NOT
  // per-step -- called from RBDMK::tree_stats_report(), once per `run`.
  // A no-op when nothing is pending (every rank must call it identically
  // whenever it is called at all, since the Allreduce inside is collective).
  void report_scatter_fanout();

#ifdef RBDMK_TREE_PERSISTENT
  // O4 [experiment, §10]: cumulative MPI_Recv_init / MPI_Request_free calls,
  // counted next to the call that makes them (never a request-count estimate).
  // A run with nothing outstanding satisfies persistent_init_count() ==
  // persistent_free_count() exactly -- the no-leak assertion T6 row 6 checks.
  long long persistent_init_count() const { return persist_init_; }
  long long persistent_free_count() const { return persist_free_; }
  // Frees every currently-active persistent request (both phases) and clears
  // the arrays. Called at the top of init() before any buffer is touched (the
  // teardown half of "teardown BEFORE buffer reallocation, re-init after"),
  // and exposed publicly so a gate can force a final teardown and check the
  // no-leak balance without waiting for the transport's destructor.
  void free_persistent();
#endif

  // COLLECTIVE. The EPOCH TRANSITION: sizes every edge bound against the FUSED
  // per-leaf width, Allreduces the fused layout signature so the two ends of
  // every edge agree about the block offsets, runs the (one) collective memory
  // guard over the overflow-checked aggregate BEFORE growing anything, and
  // resets every directed edge to DISCOVERY.
  void init(const RbdmkTreeSchedule *sched, long long mem_cap_bytes);

  // ===========================================================================
  // D4/M2 -- SCATTER NODE AGGREGATION (`tree_scatter node`), Task 4
  // ===========================================================================
  //
  // WHAT IT CHANGES, AND WHAT IT MUST NOT. The LOGICAL envelope stream per
  // (owner -> consumer rank) edge is PRESERVED EXACTLY: same opcode sequence
  // (SAME/NEW/EMPTY), same DISCOVERY semantics, same ids, same bytes, same
  // per-edge state machine, same `leaf_scatter_store` unpack. What changes is
  // (a) the physical carrier for OFF-NODE edges -- RbdmkNodeRelay's three-stage
  // pipeline instead of one MPI_Isend per consumer -- and (b) payload
  // multiplicity: each leaf's fused J block crosses a (source rank ->
  // destination node) trunk ONCE, however many consumers on that node want it
  // [C4], with per-section block-reference lists naming which.
  //
  // The consumer RECONSTRUCTS THE ENVELOPE BYTE-FOR-BYTE into the same
  // sc_rbuf_[j] the direct path receives into, and then runs the SAME decode
  // and the SAME unpack. That is not belt-and-braces: it is what makes the
  // plan's bitwise identity gate a statement about the transport rather than
  // about two similar-looking unpack paths, and it keeps every leaf-protocol
  // guard (the DISCOVERY violation, the wire-length disagreement, the
  // owner/producer-region check, the mirror gate) live in node mode -- which is
  // what the RED matrix [C18] re-runs under this mode to prove.
  //
  // SAME-NODE EDGES NEVER ENTER THE RELAY [R5]. They stay on the existing
  // direct per-rank path, with the existing tags, posted and drained INSIDE the
  // relay's phase window (D4's bypass ordering) -- receives preposted before
  // anything blocks, sends posted before the relay's flush, both drained by the
  // same finish(). live_direct_requests() below is this class's own half of
  // that contract [CF-2]; the relay cannot enforce it because it never sees the
  // traffic.
  //
  // THE SECTION FRAME (this class's, not the relay's -- the relay never looks
  // inside): {wire_bytes, op, n} then, for NEW, the id list. `wire_bytes` is
  // the length the DIRECT path would have put on the wire, carried explicitly
  // so the consumer's "sender's length vs my computed length" disagreement
  // check stays a real cross-check instead of comparing a number against
  // itself. Block key = the leaf id; the fused block carries EVERY channel's
  // bytes at their in-block prefix offsets, so one key covers both channels
  // (the plan's "channel-qualified key" is subsumed: with a fused envelope
  // there is one block per leaf, not one per channel).
  //
  // COLLECTIVE. Called from init_tree_channels() after init(), on every rank,
  // whenever `tree_scatter node` is active; `nm` must be the per-universe node
  // map (D8/R3 -- for scatter the universe is always the world transport's own
  // communicator). `K` is tree_lanes. Passing mode == direct tears the relay's
  // epoch down and is how a run switches back.
  void init_scatter_relay(bool node_mode, const RbdmkNodeMap *nm, int K, long long mem_cap_bytes);
  bool scatter_node_mode() const { return sc_node_; }
  const RbdmkNodeRelay *scatter_relay() const { return relay_.get(); }
  // [CF-2] Non-null MPI requests this transport holds for the SAME-NODE direct
  // bypass of the current relay phase. Mirrors RbdmkNodeRelay::live_requests()
  // and is asserted zero at the end of every node-mode scatter, so a bypass
  // send or receive left in flight past the phase window fails loudly here
  // instead of corrupting the next phase's epoch-static receive matching.
  int live_direct_requests() const;

  // One fused reduce round: producer -> owner, one envelope per directed edge,
  // every registered channel's payload inside it.
  void reduce();
  // One fused scatter round: owner -> producer, the mirror.
  void scatter();

  bool built() const { return s_ != nullptr; }
  const RbdmkTreeSchedule *sched() const { return s_; }
  long long epoch() const { return sched_epoch_; }
  long long block_bytes() const { return blk_total_; }
  // Byte offset of channel c's region within an envelope carrying `nblocks`
  // blocks, header included. ONE expression, used by the packer, the unpacker
  // and the tests, so a swapped region is a change in one place (which is what
  // makes RED-F a two-line injection).
  long long payload_offset(int c, long long nblocks) const;
  long long env_bytes(long long nblocks, long long nids) const;
  long long env_wire_bytes(int op, long long nblocks, long long nids) const;

  int n_send_peers() const { return (int) red_send_.size(); }
  int n_recv_peers() const { return (int) red_recv_.size(); }
  int send_peer_rank(int k) const { return s_->send_peers()[(size_t) k].rank; }
  int recv_peer_rank(int k) const { return s_->recv_peers()[(size_t) k].rank; }
  const RbdmkLeafEdge &reduce_send_edge(int k) const { return red_send_[(size_t) k]; }
  const RbdmkLeafEdge &reduce_recv_edge(int k) const { return red_recv_[(size_t) k]; }
  const RbdmkLeafEdge &scatter_send_edge(int k) const { return sc_send_[(size_t) k]; }
  const RbdmkLeafEdge &scatter_recv_edge(int k) const { return sc_recv_[(size_t) k]; }
  int mirror_count(int k) const { return red_recv_[(size_t) k].nblocks; }
  const long long *mirror_ids(int k) const { return red_recv_[(size_t) k].ids.data(); }

  // ---- round accounting, and how it is ATTRIBUTED to the channels ----------
  // `phase()` is the WHOLE wire: msgs, total bytes, control bytes (header +
  // ids), and data bytes summed over every channel. `client_data_bytes(c)` is
  // channel c's own payload bytes inside those envelopes.
  //
  // A channel copies the round into its own stats as:
  //     PRIMARY (c == 0):  everything, but data_bytes := client_data_bytes(0)
  //                        and bytes := ctl_bytes + client_data_bytes(0)
  //     SECONDARY:         zeros, but data_bytes = bytes = client_data_bytes(c)
  // so that SUMMING the channels reproduces the wire exactly -- messages counted
  // ONCE (the fusion is visible as the head channel reporting zero messages,
  // which is the point) and bytes partitioned. Every harness that sums the two
  // channels' inject+scatter rows therefore keeps reading the truth.
  //
  // The LEAF POPULATION counters (touched/owned/split/prod_hist) are the
  // exception and go to EVERY channel: they are not wire quantities, nothing
  // sums them across channels, and the fused packet's premise is that they are
  // identical for every channel -- so zeroing them on a secondary would turn
  // every gate that checks them into a vacuous 0 == 0. The LAYOUT/epoch
  // counters below stay on the primary, because there is genuinely one layout.
  const RbdmkTreePhase &phase(bool is_reduce) const { return is_reduce ? inject_ : scatter_; }
  long long client_data_bytes(int c) const { return cdata_[(size_t) c]; }
  long long client_data_bytes_recv(int c) const { return cdata_r_[(size_t) c]; }
  // §18 layout counters for the round, all attributed to the primary.
  long long cached_leaves = 0, active_leaves = 0;
  long long added_leaves = 0, removed_leaves = 0;
  long long layout_rebuilds = 0, rebuild_count = 0, rebuild_steps = 0;
  double t_rebuild = 0.0;
  long long epoch_steps = 0, discovery_edges = 0;
  long long touched_leaves = 0, owned_leaves = 0, split_leaves = 0;
  long long prod_hist[RbdmkTreeStats::PROD_BINS] = {0};

  // Resident bytes of the leaf-side buffers -- the fused envelopes, the layouts
  // and the request arrays. Charged to the PRIMARY channel's footprint(),
  // because with C > 1 there is one set of them for all channels.
  long long footprint() const;
  long long layout_capacity() const;

 private:
  [[noreturn]] void die(const char *what) const;
  using EnvBuf = std::vector<long long>;
  static long long env_words(long long bytes) { return (bytes + 7) / 8; }
  static void sat_add(long long &acc, long long v);
  static long long sat_add_ret(long long a, long long b)
  {
    sat_add(a, b);
    return a;
  }
  static long long sat_mul(long long a, long long b);
  // The stage's LOCAL-COMPUTE SLICE: elapsed since t_start minus whatever
  // pack/wait/unpack already claimed, so the phase's four timers stay disjoint
  // and the §17 t_ms column is summable. NOT clamped -- a negative result is a
  // double-charged sub-timer and test_treedown asserts against it. See the
  // definition for the measurement that motivated it.
  static double slice_local(double t_start, const RbdmkTreePhase &ph);
  // Where the SENDER writes channel c's blocks. Identical to payload_offset()
  // except under RED-F, which swaps the regions on the send side only.
  long long pack_offset(int c, long long nblocks) const;
  // ---- D4 node-mode scatter helpers (all unreachable when sc_node_ is false) -
  // Byte offset of channel c INSIDE one leaf's fused block (the relay's payload
  // unit). blk_pre_[c], except under RED-F, which swaps the regions on the SEND
  // side only -- exactly as pack_offset() does for the direct envelope, so the
  // fused-packet control stays live in node mode instead of being silently
  // bypassed by it.
  long long pack_blk_pre(int c) const;
  // Stage this step's OFF-NODE consumer edges into the relay: one section per
  // edge (the {wire_bytes, op, n} frame plus the ids when NEW) and each
  // referenced leaf's fused block ONCE per destination node [C4].
  void scatter_node_stage();
  // deliver() callbacks. The relay pushes, per self-contained packet, every
  // block first and then every section [G6/CF-9]; the section is what knows the
  // id order, so the blocks are parked per source edge and resolved when its
  // section arrives -- see the definitions for the ordering assumption and the
  // key equality that VERIFIES it rather than trusting it.
  void scatter_node_block(int src_grank, long long key, const void *data, size_t nbytes);
  void scatter_node_section(int src_grank, const void *data, size_t nbytes, const long long *refs,
                            int nrefs);
  void check_topology_agreement();
  void round_prologue(bool is_reduce);

  const RbdmkTreeSchedule *s_ = nullptr;
  long long sched_epoch_ = -1;
  long long mem_cap_ = 0;
  const RbdmkNodeMap *nm_ = nullptr;
  bool stats_on_ = false;
  FILE *fp_ = nullptr;    // borrowed report stream; null == stdout
  const RbdmkClockCalib *calib_ = nullptr;
  RbdmkNodePairMatrix *mat_ = nullptr;
  // §19 ratio census (D10/§19): the LOCAL half (no MPI) runs inside scatter()
  // on the first stats-enabled round after each epoch rebuild -- the scatter
  // consumer set is the reduce mirror, a per-STEP quantity, so the epoch's
  // ratio cannot be known any earlier than the first step that actually ran.
  // The COLLECTIVE half (the Allreduce + the print) is deliberately NOT run
  // there: check_leaf_collectives.py's structural gate asserts NO MPI
  // collective anywhere in scatter()'s body, and a stats-only exception
  // would still be a textual collective in that body. So scatter() only
  // stashes the five local counts and sets ratio_pending_; the caller
  // (RBDMK::tree_stats_report(), never per-step) must call
  // report_scatter_fanout() to actually reduce and print them.
  bool ratio_reported_ = false, ratio_pending_ = false;
  long long ratio_pairs_rank_ = 0, ratio_pairs_node_ = 0;
  long long ratio_hist1_ = 0, ratio_hist_msn_ = 0, ratio_hist_mn_ = 0;
  std::vector<RbdmkLeafPayload *> cl_;
  // blk_[c] = channel c's per-leaf bytes; blk_pre_[c] its prefix; blk_total_ the
  // fused per-leaf width. All multiples of 8 (see the alignment derivation).
  long long blk_[MAX_CHANNELS] = {0, 0, 0, 0};
  long long blk_pre_[MAX_CHANNELS] = {0, 0, 0, 0};
  long long blk_total_ = 0;
  long long cdata_[MAX_CHANNELS] = {0, 0, 0, 0};
  long long cdata_r_[MAX_CHANNELS] = {0, 0, 0, 0};
  RbdmkTreePhase inject_, scatter_;

  // ---- O2 leaf-interface state (moved here verbatim from RbdmkTreeComm) -----
  std::vector<RbdmkLeafEdge> red_send_, red_recv_, sc_send_, sc_recv_;
  std::vector<EnvBuf> red_sbuf_, red_rbuf_, sc_sbuf_, sc_rbuf_;
  std::vector<std::vector<long long>> smiss_;
  std::vector<int> shits_;
  std::vector<long long> merge_;
  std::vector<long long> sbase_;
  std::vector<unsigned> stamp_;
  unsigned gen_ = 0;
  std::vector<MPI_Request> req_, rreq_;
  std::vector<MPI_Status> rstat_;
  std::vector<int> rslot_;
  std::unordered_map<long long, int> contrib_;

  // ---- D4/M2: `tree_scatter node` state [Task 4] ---------------------------
  // ALL OF IT IS EPOCH-ALLOCATED AND INERT WHEN sc_node_ IS FALSE. The default
  // (direct) path's diff against the pre-Task-4 source is guard-only: every
  // site below sits behind `if (sc_node_)`, and nothing here is touched, sized
  // or reset on a direct-mode step.
  bool sc_node_ = false;
  std::unique_ptr<RbdmkNodeRelay> relay_;
  const RbdmkNodeMap *sc_nm_ = nullptr;    // borrowed; the relay's universe view
  // Per scatter edge, epoch-static: is this edge's peer off-node (i.e. does it
  // ride the relay) or same-node (the direct bypass)? Indexed like sc_send_
  // (consumer edges, k) and sc_recv_ (source edges, j) respectively. The self
  // edge is same-node by definition and stays exactly as it is.
  std::vector<char> sc_send_relay_, sc_recv_relay_;
  // world grank -> sc_recv_ slot, for the deliver() callbacks. -1 elsewhere.
  std::vector<int> sc_recv_slot_of_grank_;
  // Per source edge j, this phase: the blocks the relay pushed for it, in
  // arrival order, and their keys (kept so the section can VERIFY the order
  // rather than assume it). Reserved at epoch from bound_leaves.
  std::vector<std::vector<const void *>> nd_blk_ptr_;
  std::vector<std::vector<long long>> nd_blk_key_;
  // Per source edge j, this phase: the reconstructed envelope's wire length, or
  // -1 if this edge delivered nothing yet. Feeds the SAME decode the direct
  // path drives with MPI_Get_count.
  std::vector<long long> nd_nbytes_;
  // One leaf's fused block, staged into the relay: blk_total_ bytes, channels
  // at pack_blk_pre() offsets. One buffer, refilled per leaf -- stage_block()
  // copies out of it immediately.
  std::vector<char> nd_fused_;
  // One section's serialized bytes ({wire_bytes, op, n} + the NEW id list),
  // refilled per consumer edge -- stage() copies it out immediately.
  std::vector<char> nd_sec_;
  // Scratch for the per-destination-node union of leaf ids (sorted, uniqued) so
  // each fused block is built and staged exactly once per node. Epoch-reserved.
  std::vector<long long> nd_ids_;
  // The direct BYPASS requests of the current phase [CF-2]: sends and receives
  // kept apart from req_/rreq_ so live_direct_requests() can answer for the
  // bypass alone and the shared decode can keep indexing rslot_ as it does.
  std::vector<MPI_Request> nd_dsend_, nd_drecv_;
  std::vector<int> nd_drecv_slot_;
  std::vector<MPI_Status> nd_drecv_stat_;
  // The reserved fused-scatter phase id [D4 phase identity]. Lateral will take
  // channel*L_max + level (Task 5), so the scatter's id sits above every
  // lateral id the tag chain's depth bound allows (2*64+1 = 129).
  //
  // ITS UPPER BOUND IS CHECKED AT RUNTIME, NOT HERE [Task 4 review, item 9]:
  // the ceiling it must respect is RbdmkNodeRelay's kRelayMaxPhases, which lives
  // in that .cpp's anonymous namespace precisely so the tag layout is private to
  // the transport -- so a static_assert here cannot see it. begin() rejects any
  // phase id outside [0, kRelayMaxPhases) with a named PHASE ID FATAL, and every
  // node-mode gate drives this exact id through it on the first step of every
  // run. Raising this constant past 255 therefore fails loudly and immediately
  // rather than silently aliasing a lateral phase's tag.
  static constexpr int kScatterPhaseId = 200;
#ifdef RBDMK_TREE_PERSISTENT
  // ---- O4: persistent leaf receives [experiment] ---------------------------
  // See the class-level comment above RbdmkLeafTransport for the design; this
  // is only the state. COMPACTED (self edge excluded) and in ascending slot
  // order, both epoch-static so they are built once per init() and read every
  // step. rslot_red_[i]/rslot_sc_[i] name which red_recv_/sc_recv_ slot
  // rpersist_red_[i]/rpersist_sc_[i] belongs to.
  std::vector<MPI_Request> rpersist_red_, rpersist_sc_;
  std::vector<int> rslot_red_, rslot_sc_;
  long long persist_init_ = 0, persist_free_ = 0;
#endif
#ifdef RBDMK_TREE_FUSE_GATE
  // Gate only: sorted copies of two channels' touched sets, for the id-equality
  // assert. Allocating scratch is acceptable here and nowhere else -- the gate
  // build is not the production fast path.
  std::vector<long long> fga_, fgb_;
#endif
#ifdef RBDMK_RED_DOWN_STALE_MIRROR
  std::vector<std::vector<long long>> red_prev_mirror_;
  std::vector<int> red_prev_n_;
#endif
};

// Per-channel state: buffers sized by this channel's p, requests, mirror lists,
// stats. Holds a borrowed pointer to the schedule; the schedule must outlive it
// and must not be re-built between init() and use without re-init.
template <class T> class RbdmkTreeComm : public RbdmkLeafPayload {
 public:
  // OUT OF LINE, in rbdmk_tree_comm.cpp, for the SAME reason
  // RbdmkLeafTransport's are (see its note): this class holds a
  // unique_ptr<RbdmkNodeRelay> to an INCOMPLETE type, and ~unique_ptr needs the
  // complete type. A template's implicit destructor would be instantiated in
  // every TU that holds one -- rbdmk.cpp among them -- where the relay is only
  // forward-declared, so it has to be declared here and defined there, next to
  // the explicit instantiations.
  RbdmkTreeComm();
  ~RbdmkTreeComm();
  RbdmkTreeComm(const RbdmkTreeComm &) = delete;
  RbdmkTreeComm &operator=(const RbdmkTreeComm &) = delete;

  // mem_cap_bytes <= 0 disables the guard. It is compared against the ALLREDUCED
  // MAXIMUM per-rank footprint, so the abort decision is identical on all ranks.
  //
  // COLLECTIVE when `tr` is null, and it is then the EPOCH TRANSITION of the O2
  // protocol: it sizes every edge bound, runs the (one) collective memory guard
  // over their overflow-checked aggregate BEFORE growing anything, and resets
  // every directed edge to DISCOVERY. Every rank must call it at the same point
  // -- which is exactly what the "re-init after a set_excursion() that returned
  // true" rule already required, since that decision is global.
  //
  // `tr` NON-NULL is the O3 FUSED path: this channel registers itself as a
  // payload of the SHARED transport instead of owning one, and does NOT run the
  // collective here -- the caller runs it once, in tr->init(), after every
  // channel has registered. reduce_leaves()/scatter_leaves() are then refused
  // (they would drive a round on behalf of channels whose input is not set);
  // use set_reduce_input()/set_scatter_output() + tr->reduce()/tr->scatter().
  void init(const RbdmkTreeSchedule *sched, int p, long long mem_cap_bytes,
            RbdmkLeafTransport *tr = nullptr);

  // Stage A: sparse (leaf id, block) producer -> representative exchange under
  // the O2 ENVELOPE-PER-EDGE protocol (see the block comment above this class;
  // it is the spec, this is a pointer to it). Reads TOUCHED leaves only
  // (partials.occupied()), ACCUMULATES them into the internal owned-leaf field
  // (a leaf straddling several subdomains gets one contribution per producer),
  // and records, per producer rank, the id list received this step -- the
  // mirror the Task 5 scatter sends back along.
  //
  // COLLECTIVE in the same sense every other stage here is: every rank must
  // call it every step, and every directed edge of the universe exchanges
  // exactly one envelope. There is NO collective operation inside it any more:
  // the count handshake and its Allreduced memory guard both moved out (the
  // guard to init(), the counts into the envelope header), leaving the
  // pre-existing excursion Allreduce as the only per-step collective in the
  // leaf interface.
  //
  // CHANNEL ORDER. Both channels use the same MPI tags on the same
  // communicator, which is safe only because reduce_leaves completes its
  // MPI_Waitall before returning -- so the two channels' traffic never overlaps.
  // The corollary is a real usage constraint: every rank must invoke the
  // channels in the SAME ORDER within a step (as it must for any collective).
  void reduce_leaves(const RbdmkLeafField<T> &partials);

  // The O3 fused entry points. `set_reduce_input` names the partial field this
  // channel will contribute to the NEXT transport round; the round itself is
  // driven by the transport once every channel has been named. reduce_leaves()
  // is exactly `set_reduce_input(partials); transport()->reduce();` for a
  // channel that owns its transport.
  void set_reduce_input(const RbdmkLeafField<T> &partials);
  void set_scatter_output(RbdmkLeafField<T> &incoming);
  RbdmkLeafTransport *transport() { return tr_; }
  const RbdmkLeafTransport *transport() const { return tr_; }

  // D11/D2 wiring, mirroring RbdmkLeafTransport's. This channel's own
  // upward()/lateral()/downward() classify against `nm_`/`stats_on_`
  // directly (they never touch the leaf transport); the setters ALSO forward
  // to `tr_` (whether that is this channel's own `own_` or an externally
  // shared fused transport) so reduce_leaves()/scatter_leaves() get the same
  // wiring through ONE call, matching how every other per-channel setting
  // here is threaded.
  void set_nodemap(const RbdmkNodeMap *nm) { nm_ = nm; tr_->set_nodemap(nm); }
  // OUT OF LINE, unlike its siblings, for one reason: it must ALSO forward to the
  // lateral relay (`lat_relay_`), which is an incomplete type here. Production
  // happens to call set_stats() BEFORE init_lateral_relay() -- which picks the
  // flag up itself -- so the forward is not load-bearing today; it is here so that
  // a caller wiring stats up AFTER arming the relay (every test fixture's natural
  // order, and one refactor away in production) does not silently get an all-zero
  // §19 relay table and read it as "aggregation cost nothing".
  void set_stats(bool on);
  // Same forward-to-tr_ pattern as the two above. This channel's own §19
  // lateral census (auto-reported from init(), which has no stream argument of
  // its own) and the shared transport's scatter census both need it -- see
  // RbdmkLeafTransport::set_report_stream() for why bare stdout was wrong.
  void set_report_stream(FILE *fp) { fp_ = fp; tr_->set_report_stream(fp); }
  // ONCE PER `run` COMMAND, from RBDMK::setup(), and DIAGNOSTIC-ONLY [I18].
  //
  // `lat_reported_epoch_` de-duplicates the §19 lateral census within one run
  // (several init()s can land on the same schedule epoch). It was never reset,
  // while RbdmkTreeSchedule::init() puts `epoch_` back to 0 on every `run` -- so
  // run 2's epoch numbers REPEAT run 1's, the guard compares equal, and the census
  // prints on run 1 and PRINTS NOTHING EVER AGAIN. MEASURED (in.boxchange, np=12,
  // RBDMK_TREE_STATS=1, two `run`s with a change_box between): run 1 printed, run 2
  // printed nothing, even though nroot went 5->6 and membership 5->6 of 12. A
  // multi-`run` cell therefore measured run 2's geometry and published only run 1's
  // census -- "the log describes code it is not running", which this branch treats
  // as a defect everywhere else.
  //
  // RESET HERE AND NOT IN init(): init() runs once per EPOCH, so resetting there
  // would defeat the within-run dedup this member exists for. setup() runs once per
  // `run` command, which is exactly the scope of the collision.
  //
  // THIS DOES NOT FIX THE UNDERLYING SHARE OF THE PROBLEM, and it deliberately does
  // not try to. `RbdmkTreeSchedule::epoch_` is still reset per `run`, so the five
  // staleness guards that compare `sched_epoch_ != s_->epoch()` still compare EQUAL
  // across a cross-run rebuild. See the note at RbdmkTreeSchedule::init() in
  // rbdmk_tree_comm.cpp for why making it monotone was NOT done in this pass: it
  // would turn five currently-skipped rebuilds into rebuilds, some collective, on
  // the transport path -- a behaviour change that needs its own gate, not a
  // documentation fix.
  void reset_report_dedup() { lat_reported_epoch_ = -1; }
  const RbdmkNodeMap *nodemap() const { return nm_; }
  bool stats_on() const { return stats_on_; }
  // D14/[C22] wiring, same forward-to-tr_ pattern as set_nodemap()/
  // set_stats(): this channel's own lateral()/scatter (via the shared
  // transport) both classify against these directly.
  void set_clock_calib(const RbdmkClockCalib *c) { calib_ = c; tr_->set_clock_calib(c); }
  void set_matrix(RbdmkNodePairMatrix *m) { mat_ = m; tr_->set_matrix(m); }
  const RbdmkClockCalib *clock_calib() const { return calib_; }
  // [C6/C10] Cosmetic-only label (e.g. "tail channel (float)") remembered so
  // init() can auto-report each epoch's lateral census under a stable name,
  // with no per-call argument needed at the (many) production call sites.
  void set_channel_label(const char *label) { channel_label_ = label; }

  // D10/§19: lateral's ratio census + "#Q blocks shared >1 rank/>1 node",
  // computed directly from the CURRENT schedule (`s_`) at CALL TIME. Callable
  // two ways:
  //  * explicitly, with a `channel_label` override (what test_treenode.cpp
  //    does, and what this override existed for originally);
  //  * implicitly, via init() below, which calls this with `channel_label_`
  //    (set_channel_label()'s value) EXACTLY ONCE per genuinely NEW epoch --
  //    see init()'s own doc for why "once per epoch, at its own rebuild" is
  //    what [C6] needed: a run with more than one epoch (more than one
  //    set_excursion() rebuild) used to silently lose every census but the
  //    LAST one, because the old design deferred the whole computation to
  //    end-of-run reporting, which can only ever see the schedule as it
  //    exists then.
  // A no-op when stats are off or no node map is wired, either way. NOT
  // gated by check_leaf_collectives.py (that gate is scoped to
  // RbdmkLeafTransport::reduce()/scatter() only) -- lateral's census was
  // moved OUT of init() once already, but that was to fix a `stats_on_`
  // ordering bug (rbdmk.cpp's setup() used to read RBDMK_TREE_STATS AFTER
  // wiring the channels; fixed at the root, so init() calling this directly
  // is sound again), never a structural-gate requirement.
  void report_lateral_fanout(const char *channel_label) const;

  // The complete owned-leaf payloads delivered by the last reduce_leaves.
  const RbdmkLeafField<T> &owned_leaves() const { return owned_; }
  RbdmkLeafField<T> &owned_leaves() { return owned_; }

  // The per-step injection mirror. Slot k corresponds to schedule recv peer k.
  //
  // IT IS A VIEW, NOT A VECTOR, and that is the O2 change: the ids delivered on
  // edge k this step are the edge's CACHED list (unchanged membership never
  // re-sends them), so handing back a std::vector would mean copying the cached
  // list into a per-step container every step -- the allocation §9 exists to
  // remove. On an EMPTY step the count is 0 while the cached list stays put, so
  // read the count, never ids()[i] past it.
  //
  // These are VIEWS ON THE TRANSPORT [O3]. With one channel the transport is
  // this channel's own, so they read exactly what they read before fusion; with
  // two they read the SHARED edge state, which is the whole point -- there is
  // one layout, not one per channel, and a gate that asked the head channel for
  // "its" layout would be asking a question the fused design does not have.
  int n_recv_peers() const { return tr_->n_recv_peers(); }
  int recv_peer_rank(int k) const { return tr_->recv_peer_rank(k); }
  int mirror_count(int k) const { return tr_->mirror_count(k); }
  const long long *mirror_ids(int k) const { return tr_->mirror_ids(k); }
  // The cached (not necessarily active) layout of reduce recv edge k, for the
  // §18 staleness statistics and the transition-matrix gates.
  const RbdmkLeafEdge &reduce_recv_edge(int k) const { return tr_->reduce_recv_edge(k); }
  int n_send_peers() const { return tr_->n_send_peers(); }
  int send_peer_rank(int k) const { return tr_->send_peer_rank(k); }
  const RbdmkLeafEdge &reduce_send_edge(int k) const { return tr_->reduce_send_edge(k); }
  const RbdmkLeafEdge &scatter_send_edge(int k) const { return tr_->scatter_send_edge(k); }
  const RbdmkLeafEdge &scatter_recv_edge(int k) const { return tr_->scatter_recv_edge(k); }

  // Stage B: the UPWARD PASS. Reduces the complete owned-leaf payloads produced
  // by the last reduce_leaves up the tree, so that after it returns Q(l) is the
  // COMPLETE level-l coefficient field over this rank's owned_box(l), for every
  // near level l. Must be called after reduce_leaves, every step.
  //
  // COLLECTIVE: every rank calls it every step; the levels run
  // near_leaf_level()-1 .. 0 in lockstep and each level ends in an MPI_Waitall,
  // which (as for reduce_leaves) is what lets both channels share the tag space
  // provided every rank invokes the channels in the same order.
  //
  // THE TRANSLATION IS THE IDENTITY [D1]. Production coefficients are
  // ABSOLUTE-POSITION sums Q_l(B) = sum_{i in B} q_i exp(-i kappa_l . x_i), so
  // restricting the sum to a sub-box and re-summing is exact: the child -> parent
  // operator per level-channel is a plain add. There is no phase table and no
  // translation operator anywhere in this stage -- if one ever appears here, the
  // coefficients stopped being absolute-position sums and every other stage is
  // wrong too.
  //
  // THE MULTICHANNEL CARRY, AND ITS LAYOUT. Unlike the upward-pass demo (which
  // carried one fixed M-wide payload at every level), a near-field leaf carries a
  // block for EVERY near level. The payload a node at tree level j carries is
  // blocks l = 0..j, LEVEL-ASCENDING, block l at complex offset l*p, total width
  // (j+1)*p:
  //
  //     node at level j:   [ block 0 | block 1 | ... | block j ]
  //                          p         p             p          complex slots
  //
  // At parent level j the 8 children's blocks 0..j are summed into the parent
  // partial; block j COMPLETES there and is delivered into Q(j); blocks 0..j-1
  // continue upward. Because the layout is level-ascending, the block that was
  // just delivered is the LAST one, so "drop the delivered block" is a LENGTH
  // CHANGE ONLY -- the sender reads the first (j+1)*p slots of its (j+2)*p-wide
  // child field, the receiver stores (j+1)*p slots, and both widths come from
  // (j, p) alone. No re-layout, nothing to get out of step.
  //
  // Q(near_leaf_level()) is COPIED out of the owned-leaf field's finest block,
  // never aliased [F7]: Q(l) is p wide over a dense owned box, the leaf field is
  // nlev*p wide over a sparse id map.
  void upward();

  // Complete level-l coefficients over owned_box(l, mycart), p complex slots per
  // node, interleaved (re,im). Valid for 0 <= l <= near_leaf_level() after
  // upward(); zero-initialised before the first one.
  RbdmkNodeFieldT<T> &Q(int l);
  const RbdmkNodeFieldT<T> &Q(int l) const;

  const RbdmkTreeStats &stats() const { return stats_; }
  int nmode() const { return p_; }
  long long mem_cap_bytes() const { return mem_cap_; }
  // This channel's resident buffer bytes -- the same number the collective memory
  // guard in reduce_leaves compares against the cap. Public because §17 asks for
  // memory/rank in the metric table and the table is assembled outside this class.
  long long footprint() const;

  // Stage C: the LATERAL (same-level O2I) pass at level l. For every target node
  // A this rank owns at level l,
  //
  //     I_l(A)[s] = sum_{delta in {-1,0,1}^3} tw[sh(shift(A,delta))][s]
  //                                          * Q_l(wrap(A+delta))[s]
  //
  // -- the production O2I operator is the UNIT-WEIGHT colleague sum (the
  // `A[s] += phi[s]` loops at rbdmk_near.cpp:854 and :1098), and periodicity of
  // the interior node grid is what brings in the twist. Reads Q(l) only, so
  // upward() must have run this step; writes I(l), which is ZEROED here before
  // any accumulation.
  //
  // tw27 is RbdmkNear::twist_factors(T, l, batch, tw) for THIS channel's batch at
  // THIS level: 27*p complex<float> entries, row sh at offset sh*p, row 13 (the
  // identity shift) never applied. See RbdmkTreeSchedule's lateral section for the
  // sign derivation and why the shift lives on the record, not on the source.
  //
  // COLLECTIVE: every rank must call it, for the same level, every step. Ranks
  // owning nothing at level l have empty peer lists and empty schedules and still
  // make the same (collective-free) sequence of point-to-point calls -- message
  // completeness is a property of the schedule's symmetry, not of a barrier. Ends
  // in an MPI_Waitall before returning, which is what lets both channels share the
  // tag space provided every rank invokes them in the same order.
  void lateral(int l, const std::complex<float> *tw27);

  // ---- D15 [lateral.md Step 1]: the lateral timeline ------------------------
  // The caller stamps the end of the phase immediately preceding lateral(l) --
  // `near.twist_factors()`, which is local compute -- so the timeline can say
  // whether first-post skew was inherited or generated. Free and unconditional
  // when the timeline is off (one store).
  void set_prev_phase_exit_ns(long long ns) { tl_prev_exit_ns_ = ns; }
  // TEST-ONLY. Production reads the mode ONCE from RBDMK_TREE_LAT_TIMELINE in
  // init(), and RBDMK::setup() refuses a run whose ranks disagree about it --
  // so there is no production path that reaches this. It exists because the
  // env is cached in a function-local static, which makes it impossible for one
  // process to exercise more than one mode, and the bitwise-identity gate has
  // to compare all three IN ONE PROCESS against the same inputs. Without it the
  // observer would ship behind a gate that could not fire, which is this
  // project's own signature defect (all-in-one 20.4).
  void set_lat_wait_mode(RbdmkLatWaitMode m) { tl_mode_ = m; }
  RbdmkLatWaitMode lat_wait_mode() const { return tl_mode_; }
  const std::vector<RbdmkLatTimeline> &lat_timeline() const { return tl_; }
  long long lat_timeline_dropped() const { return tl_dropped_; }
  // D15b. One row per COMPLETED RECEIVE, with the peer identity that D15
  // discarded. PUBLIC so (T3e) can assert on it: a diagnostic whose only
  // consumer is a CSV nobody parses in a gate is a diagnostic that can be
  // silently wrong for a whole campaign.
  struct LatPeerRow {
    int level = -1, step = -1, peer = -1;
    long long post_ns = 0, comp_ns = 0, bytes = 0, epoch = -1;
  };
  const std::vector<LatPeerRow> &lat_peer_rows() const { return tl_peer_; }
  long long lat_peer_dropped() const { return tl_peer_dropped_; }
  // COLLECTIVE. One Gatherv of this channel's retained records to rank 0, which
  // prints the SECTION-D15 block: per-rank rows plus the derived cross-rank
  // quantities the brief asks for. Once per run, from RBDMK::tree_stats_report()
  // -- never per step. A no-op on every rank when the timeline is off.
  void report_lat_timeline(FILE *fp, MPI_Comm comm, const char *label) const;

  // ===========================================================================
  // D5/M3 -- LATERAL NODE DEDUPLICATION (`tree_lateral node`), Task 5
  // ===========================================================================
  //
  // WHAT IT CHANGES, AND WHAT IT MUST NOT. Nothing about the O2I OPERATOR: the
  // `LatRec` accumulation loop, its ORDER, its twist rows and its arithmetic are
  // untouched, and that is what makes the plan's bitwise identity gate a
  // statement about the transport. What changes is (a) the CARRIER for OFF-NODE
  // source blocks -- RbdmkNodeRelay's three-stage pipeline instead of one
  // MPI_Isend per destination rank -- and (b) payload multiplicity: a Q block
  // wanted by several target representatives on ONE destination node crosses
  // that (source rank -> destination node) trunk ONCE [C4].
  //
  // IT IS SCHEDULE-STATIC [D5], which is the whole reason lateral is easier than
  // scatter here: `build_lateral()` fixes every id at epoch time, so the per-node
  // id UNIONS, the section reference lists and the receive-arena layout are all
  // built ONCE, in init_lateral_relay(), and a step only copies bytes.
  //
  // THE RECEIVE ARENA [C10], the piece scatter did not need. The direct path
  // resolves `latsrc_[t]` for a remote source to `latrbuf_[l].data() +
  // block*wsc` -- a pointer that must stay valid until the LatRec loop ends.
  // Under node mode the relay owns that storage, and its delivered `data`
  // pointers are valid until the next begin()/set_epoch() (RbdmkNodeRelay's
  // documented immutability window). So the arena is a per-level POINTER TABLE
  // indexed EXACTLY like `LatSrc.block` -- `latnode_[l].arena[b]` -- whose
  // entries are prefilled at epoch time for same-node (bypass) blocks and
  // written by the deliver() block callback for relay-carried ones. NOTHING IS
  // COPIED out of the relay's buffers: the arena is addresses, and the
  // accumulation reads the relay's bytes in place. Immutable from the end of
  // Stage D until the remote accumulation completes, by construction -- the only
  // thing that invalidates it is the next begin(), which is the next level's.
  //
  // SAME-NODE PEERS STAY ON THE DIRECT PATH [R5], posted and drained inside the
  // relay's phase window (D4's bypass ordering): receives preposted right after
  // begin(), sends posted before flush(), both drained by the same finish().
  // lateral_live_direct_requests() is this class's half of that contract [CF-2].
  //
  // THE OVERLAP STRUCTURE IS PRESERVED, and where it cannot be, the cost is
  // named. Shipping lateral is delayed-wait: post, send, LOCAL O2I while the
  // messages fly, Waitall, REMOTE O2I. Node mode keeps the same shape around the
  // expensive hop:
  //     begin -> prepost bypass recvs -> pack+post bypass sends -> stage ->
  //     flush() -> LOCAL O2I -> deliver() -> bypass Waitall -> finish() ->
  //     REMOTE O2I
  // The local O2I therefore overlaps the TRUNK (inter-node) flight, which is the
  // span worth overlapping. What is NOT overlapped, and cannot be with this
  // relay API, is Stage G: flush() completes the lane rank's intra-node gather
  // receives before it can build a trunk packet, so a lane rank blocks on
  // intra-node traffic BEFORE the local O2I starts. That is a real, measurable
  // cost of the pipeline (Task 8 sees it as t_wait on the lateral phase), not a
  // correctness issue -- splitting flush() into post-G / complete-G halves would
  // recover it and is deliberately left as a possible later change rather than
  // smuggled in here.
  //
  // THE SECTION FRAME is this class's (see RbdmkLatSecHdr in the .cpp):
  // {level, nblocks} and nothing else. Unlike the scatter's it carries NO
  // wire_bytes -- lateral has no envelope whose length could disagree -- and no
  // ids: the reference list the relay already carries per section IS the id list,
  // and the consumer cross-checks it against its own schedule.
  //
  // COLLECTIVE over `universe`. Called from init_tree_channels() AFTER this
  // channel's init(), on every rank, whenever `tree_lateral node` is active.
  // `universe` is the communicator the lateral stage's p2p runs on (D8/R3: world
  // today, `tree_comm_` once `tree_ranks owners` lands -- the parameter exists so
  // Task 6 plugs in without touching this signature), and `nm` must be the
  // per-universe node map. `K` is tree_lanes. Passing node_mode == false tears
  // the epoch down and is how a run switches back to `direct`.
  void init_lateral_relay(bool node_mode, const RbdmkNodeMap *nm, MPI_Comm universe, int K,
                          long long mem_cap_bytes);
  bool lateral_node_mode() const { return lat_node_; }
  const RbdmkNodeRelay *lateral_relay() const { return lat_relay_.get(); }
  // [CF-2] Non-null MPI requests this channel holds for the SAME-NODE direct
  // bypass of the current lateral relay phase. Asserted zero at the end of every
  // node-mode lateral level, so a bypass send or receive left in flight past the
  // phase window fails loudly here instead of corrupting the next level's
  // epoch-static receive matching.
  int lateral_live_direct_requests() const;
  // D10/§19: the PUSH-VS-PULL CENSUS, per level, from the production schedule.
  // Build-time static like report_lateral_fanout() and auto-reported from the
  // same place for the same reason [C6]. COLLECTIVE (one Allreduce); a no-op
  // when stats are off or no node map is wired. See the definition for what the
  // four counts are and why they are directly comparable.
  void report_lateral_pushpull(const char *channel_label) const;

  // The level-l incoming field over owned_box(l, mycart), p complex slots per
  // node, interleaved (re,im). Valid after lateral(l); zero before the first one.
  RbdmkNodeFieldT<T> &I(int l);
  const RbdmkNodeFieldT<T> &I(int l) const;

  // Stage D: the DOWNWARD PASS. Routes the per-level incoming fields into the
  // ACCUMULATED incoming payload
  //
  //   J_l(A) = [ I_0(anc_0(A)) | I_1(anc_1(A)) | ... | I_l(A) ],  width (l+1)*p
  //
  // with anc_j(A) = A >> (l-j) per axis and block j at complex offset j*p --
  // the SAME level-ascending discipline the upward carry uses, read the other
  // way round. Reads I(0..near_leaf_level()), so lateral() must have run for
  // EVERY level this step; writes J(0..near_leaf_level()).
  //
  // THE IDENTITY THAT MAKES IT PURE ROUTING [D1]. Every ancestor of a child C at
  // levels 0..l is an ancestor of its parent A: anc_j(C) = anc_j(A) for j <= l.
  // So the child's first (l+1)*p slots are LITERALLY its parent's J, and
  //
  //     J_{l+1}(C) = concat( J_l(A), I_{l+1}(C) )
  //
  // is a memcpy of the parent's payload followed by a memcpy of the child's own
  // I block after it. NO ARITHMETIC, NO PHASE, NO TRANSLATION OPERATOR. If one
  // ever appears here, the coefficients stopped being absolute-position sums and
  // every other stage in this file is wrong too.
  //
  // L = 1 DEGENERATES CLEANLY: there is no downward edge, J(0) is a copy of
  // I(0), and stats().down is empty.
  //
  // COLLECTIVE: every rank calls it every step; the parent levels run
  // 0 .. near_leaf_level()-1 in lockstep and each ends in an MPI_Waitall, which
  // (as for every stage here) is what lets both channels share the tag space
  // provided every rank invokes them in the same order.
  void downward();

  // The accumulated incoming payload at level l over owned_box(l, mycart),
  // (l+1)*p complex slots per node, interleaved (re,im). Valid for
  // 0 <= l <= near_leaf_level() after downward(); zero before the first one.
  RbdmkNodeFieldT<T> &J(int l);
  const RbdmkNodeFieldT<T> &J(int l) const;

  // Stage E: the MIRRORED LEAF SCATTER [D8]. Sends each owned leaf's full J
  // payload (width nlev*p) back to EXACTLY the ranks that sent partials for that
  // leaf THIS STEP -- the per-producer id lists reduce_leaves recorded. It is the
  // exact reverse of the injection messages: same peers, same ids, same count
  // handshake, opposite direction. `incoming` is begin_step()ed here and then
  // filled, one block per delivered leaf.
  //
  // THE CONSUMER SET IS THE RECORDED MIRROR, NEVER GEOMETRY. Nothing here
  // re-derives "who might want this leaf" from producer regions or owned boxes.
  // That is what makes the delivered set EXACT rather than a superset: a rank
  // whose atoms left a leaf this step must not be sent that leaf, and only the
  // per-step id list knows that. The ids DO cross the wire even though the
  // receiver sent them a moment ago, for the same reason: the delivered set has
  // to be the OWNER's record of the step, not the receiver's.
  //
  // Must be called after downward() (it reads J(near_leaf_level())) and after
  // the reduce_leaves of the SAME step (it reads that step's mirror).
  //
  // COLLECTIVE: every rank must call it every step; ranks with nothing to send
  // still send zero counts, and it ends in an MPI_Waitall before returning.
  void scatter_leaves(RbdmkLeafField<T> &incoming);

  // ---- RbdmkLeafPayload, the O3 fused-packet interface ---------------------
  // Implemented out of line in the .cpp, next to the transport that calls them.
  long long leaf_block_bytes() const override { return (long long) (2 * width_) * (long long) sizeof(T); }
  const char *leaf_name() const override;
  long long leaf_fixed_footprint() const override;
  const std::vector<long long> &leaf_touched() const override;
  void leaf_reduce_begin() override;
  const void *leaf_reduce_src(long long id) const override;
  void leaf_reduce_add(long long id, const void *src) override;
  void leaf_scatter_begin() override;
  const void *leaf_scatter_src(const int c[3]) const override;
  void leaf_scatter_store(long long id, const int c[3], const void *src) override;
  void leaf_round_done(const RbdmkLeafTransport &tr, int idx, bool is_reduce) override;

 private:
  [[noreturn]] void die(const char *what) const;
  // The upward carry field at tree level l: over owned_box(l, mycart), width
  // (l+1)*p (blocks 0..l). up_[near_leaf_level] is the dense copy of the owned
  // leaf payloads; up_[l] for l < near_leaf_level is what the level-l exchange
  // delivers.
  void deliver(int l);
  // ---- D5 node-mode lateral helpers (all unreachable when lat_node_ is false) -
  // Stage level `l`'s OFF-NODE traffic into the relay: per destination NODE the
  // deduplicated union of Q blocks [C4], then one section per off-node
  // destination RANK referencing that rank's own (schedule-fixed) id list.
  void lateral_node_stage(int l);
  // deliver() callbacks. `lat_cur_level_` names the level; the callbacks capture
  // only `this`, deliberately -- a lambda capturing (this, l) is 12-16 bytes and
  // whether std::function stores it inline is an implementation detail, and this
  // is the per-step path (§9: no step-path allocation).
  void lateral_node_block(int src_grank, long long key, const void *data, size_t nbytes);
  void lateral_node_section(int src_grank, const void *data, size_t nbytes, const long long *refs,
                            int nrefs);
  // ---- THE WORLD-GRANK AUDIT'S ONE REAL FINDING, MADE STRUCTURAL [Task 6] ----
  // The node of the peer whose WORLD rank is `world_rank`, asked of a PER-UNIVERSE
  // NodeMap (D8/R3). `map->node_of()` is indexed in the map's OWN communicator's
  // rank space; under `tree_ranks owners` that space is tree_comm_, so handing it
  // a world grank reads ANOTHER RANK'S node -- silently, with no bounds error,
  // because every tree rank is also a valid world rank. Inert while the universe
  // IS world (the Task 5 state), which is exactly what made it a landmine rather
  // than a bug. Every lateral node-path node_of() goes through here.
  //
  // s_->stage_rank() is the translation AND the guard: a lateral peer owns a
  // representative by construction, so it is a tree rank by construction, and a
  // peer that is not aborts by name instead of being misclassified.
  int lat_unode_of(const RbdmkNodeMap *map, int world_rank) const;
  // The relay phase id for (this channel, level l) [D4 phase identity / D13]:
  // cidx_*kLatPhaseStride + l, so the two channels' levels can never alias even
  // if they ever came to share one relay (today each channel owns its own, whose
  // communicator dups already give it a private context). Its ceiling is
  // RbdmkNodeRelay's kRelayMaxPhases, enforced at runtime by begin() -- see
  // RbdmkLeafTransport::kScatterPhaseId's note on why not a static_assert.
  static constexpr int kLatPhaseStride = 64;    // == the relay's kRelayMaxTreeLevels
  int lat_phase_id(int l) const { return cidx_ * kLatPhaseStride + l; }

  // ---- D15 [lateral.md Step 1]: the lateral timeline ------------------------
  // Drain req_ while recording WHEN each receive completed, then return with
  // every request completed -- the identical post-condition MPI_Waitall leaves.
  // NOTHING ELSE MOVES: no buffer is read, no accumulate() call is relocated,
  // no request is consumed early. The remote O2I still runs as ONE bulk pass
  // after this returns, on the identical [nlocal, rec.size()) range, so the
  // numerical accumulation order is bit-for-bit what shipping does. This is an
  // observer, not O2I.md's Phase B.
  //
  // Carries tree_wait_all()'s watchdog contract too (same env var, same abort
  // signature): a RED that stops a peer participating must still fail fast with
  // a name rather than hang, and routing lateral around tree_wait_all() would
  // otherwise silently drop that.
#ifdef RBDMK_TREE_PERSISTENT
  // =========================================================================
  // O4-LAT -- PERSISTENT MPI REQUESTS FOR THE LATERAL PHASE [report 9.5/9.6]
  // =========================================================================
  //
  // Behind -DRBDMK_TREE_PERSISTENT, the same flag O4 uses for the leaf path.
  // Off (the default) none of this exists and an unflagged build is verbatim.
  //
  // WHY LATERAL, AND WHY IT IS A BETTER FIT THAN THE LEAF PATH O4 WAS BUILT
  // FOR. O4 could only make the leaf RECEIVES persistent: a persistent
  // request's byte count is fixed at *_init time, and a leaf envelope's wire
  // length depends on that step's opcode (EMPTY is 4 bytes, SAME/NEW carry the
  // fused payload), so persistent SENDS would have had to pad every EMPTY to
  // the bound -- a bandwidth regression on the majority of the traffic. See
  // O4's own header for that argument.
  //
  // Lateral has no such variability. `build_lateral()` fixes every peer, every
  // block list and every offset at EPOCH time ("IT IS SCHEDULE-STATIC [D5]"),
  // the wire length is `p.count() * 2 * p_` with both factors epoch-static, and
  // latsbuf_/latrbuf_ are sized once in init() and never resized -- lateral()'s
  // own source-resolution walk already depends on those addresses never moving.
  // So peer, tag, count AND buffer address are all fixed for the epoch in BOTH
  // directions, and sends can be persistent too.
  //
  // WHAT IT IS ATTACKING. Report 9.5 fits lateral's posting cost as
  // alpha*nmsg + beta*bytes and measures beta at a plain memcpy rate (0.206-
  // 0.218 ns/byte, consistent across three rungs) but alpha at 0.5-0.9 us per
  // posted message, with the per-message term 54-63% of posting and posting
  // 24.5% of the phase -- i.e. ~15% of the lateral phase is post-call cost, of
  // which this pays once per epoch instead of once per step.
  //
  // ORDER IS PRESERVED EXACTLY. MPI_Start replaces MPI_Irecv/MPI_Isend
  // one-for-one, at the same point in the same loops, so the posting ORDER,
  // the receives-before-sends rule and the pack/post interleaving are all
  // unchanged. That keeps this a measurement of the post MECHANISM and nothing
  // else, and it is what lets the (T3e) bitwise gate still apply.
  //
  // NODE MODE IS EXCLUDED: its traffic goes through the relay, not through
  // req_, and it ships OFF anyway.
  std::vector<std::vector<MPI_Request>> latpr_recv_, latpr_send_;
  long long latpr_init_ = 0, latpr_free_ = 0;    // lifetime counters, for the gate
  void init_lat_persistent();
  void free_lat_persistent();
#endif

  void lat_wait_observed(RbdmkTreePhase &ph, RbdmkLatTimeline &tl);
  // The order statistics of what lat_wait_observed() collected. SEPARATE, and
  // called only after ph.t_wait has been taken: inside the observer, the sort
  // was charged to `exposed wait` -- one of the columns this brief exists to
  // measure. Its cost now lands between wait_exit and o2i_remote_begin, i.e.
  // in no sub-timer but inside `total lateral`, which is exactly where
  // instrument overhead belongs: visible in the total, absent from the
  // decomposition it would otherwise distort.
  void lat_finish_timeline(RbdmkLatTimeline &tl);
  // Calibrated when a calibration was wired, RAW MPI_Wtime nanoseconds when it
  // was not. The distinction matters for exactly one class of number: CROSS-RANK
  // differences, which are meaningless without a calibration and which
  // report_lat_timeline() therefore prints with the uncertainty attached (-1
  // when there is none). WITHIN-rank differences -- posting duration, exposed
  // wait, the per-peer completion spread, the stagger integral -- are valid
  // either way, because a constant offset cancels. That is why the timeline
  // does NOT require a calibration to run: the go/no-go quantity is a
  // within-rank one, and demanding a calibration would have put the observer
  // behind a gate no standalone test could reach.
  long long tl_ns(double wtime) const
  {
    return calib_ ? rbdmk_calibrated_ns(wtime, *calib_) : (long long) (wtime * 1.0e9);
  }
  // Per-request identity, pushed in lockstep with req_ so a Waitsome index can
  // be resolved back to "was it a receive, from whom, how many bytes". Only
  // populated when the timeline is on; cleared with req_ every phase.
  struct LatReqMeta {
    int peer = -1;
    long long bytes = 0;
    bool is_recv = false;
    // D15b: when THIS request was posted, not when the phase's first or last
    // was. `peer` was already carried here and read by nothing -- the D15
    // completion loop kept only `is_recv` and `bytes`, pushed a bare instant
    // into a vector that was then SORTED, and so destroyed even positional
    // attribution. Adding the post instant next to the identity that was
    // already here is what makes a per-peer row possible at all.
    long long post_ns = 0;
  };
  // D15b: one completed receive, with its identity intact.
  //
  // WHY THIS REPLACED `std::vector<long long>` RATHER THAN SITTING BESIDE IT.
  // A parallel array pushed in a second statement is exactly the failure
  // RBDMK_RED_LAT_TL_METADROP exists to catch -- two containers that must stay
  // in lockstep with req_ and silently do not. One keyed record has no lockstep
  // invariant to violate. The order statistics that used to come from sorting
  // this vector in place now sort a scratch copy of the instants, so the
  // aggregate row is bit-identical to what D15 produced.
  struct LatComp {
    int peer = -1;
    long long post_ns = 0;
    long long comp_ns = 0;
    long long bytes = 0;
  };
  std::vector<LatReqMeta> tl_meta_;
  std::vector<RbdmkLatTimeline> tl_;
  std::vector<long long> tl_qready_ns_;    // per level: when deliver(l) returned
  // -1 until the first init(); thereafter the last epoch init() ran for. It is
  // what distinguishes a channel's FIRST init() (clear the timeline) from a
  // mid-run rebuild (keep it, and stamp the new epoch on subsequent rows).
  long long tl_epoch_seen_ = -1;
  std::vector<int> tl_idx_;                // Waitsome index scratch, sized once
  std::vector<LatComp> tl_comp_;           // completed receives, per phase, keyed
  std::vector<long long> tl_sort_;         // scratch: comp instants, for order stats
  // D15b: the per-peer rows, accumulated across phases exactly as tl_ is, and
  // ONLY when RBDMK_TREE_LAT_PEER_CSV names a path. Off by default: this is
  // n_recv times the row count of the aggregate timeline, and the point of
  // keeping it opt-in is that the go/no-go campaign must not pay for a
  // diagnostic it does not read.
  std::vector<LatPeerRow> tl_peer_;
  long long tl_prev_exit_ns_ = 0;
  long long tl_dropped_ = 0;
  long long tl_peer_dropped_ = 0;    // D15b, counted separately -- separate cap
  int tl_step_ = -1;
  RbdmkLatWaitMode tl_mode_ = RBDMK_LAT_WAIT_OFF;

  const RbdmkTreeSchedule *s_ = nullptr;
  int p_ = 0, nlev_ = 0;
  const RbdmkNodeMap *nm_ = nullptr;
  bool stats_on_ = false;
  FILE *fp_ = nullptr;    // borrowed report stream; null == stdout
  const RbdmkClockCalib *calib_ = nullptr;
  RbdmkNodePairMatrix *mat_ = nullptr;
  const char *channel_label_ = nullptr;
  // [C6] The last epoch report_lateral_fanout() was auto-called for from
  // init() -- so a re-init() against the SAME epoch (every gate's
  // H.reinit() does this; no rebuild happened) does not print a duplicate
  // line, while a GENUINELY new epoch always gets exactly one.
  long long lat_reported_epoch_ = -1;
  // The schedule's epoch when init() ran. A set_excursion() that rebuilds
  // invalidates every peer-indexed buffer below, and the sizes alone would not
  // always notice (a rebuild can produce the same peer COUNT with a different
  // peer SET), so the epoch is checked too.
  long long sched_epoch_ = -1;
  long long width_ = 0;      // complex slots per leaf = nlev*p
  long long mem_cap_ = 0;
  RbdmkLeafField<T> owned_;

  // ---- O3: the leaf wire lives in the transport, not here ------------------
  // `own_` is used when this channel was init()ed without a shared transport
  // (every single-channel gate, and both production channels before O3). `tr_`
  // points at whichever transport this channel is a client of, and `cidx_` is
  // its registration index -- 0 means PRIMARY, which is what decides the stats
  // attribution and which client's touched set drives the routing.
  RbdmkLeafTransport own_;
  RbdmkLeafTransport *tr_ = &own_;
  int cidx_ = 0;
  bool fused_ = false;
  // The fields named for the next transport round. Cleared by the round, so a
  // second round without a fresh set_reduce_input() is a hard error rather than
  // a silent re-send of last step's partials.
  const RbdmkLeafField<T> *pending_in_ = nullptr;
  RbdmkLeafField<T> *pending_out_ = nullptr;
  // Request scratch for the TREE INTERIOR stages (upward / lateral / downward).
  // The leaf stages have their own inside the transport: the two must not share,
  // because with a fused transport one leaf round serves several channels while
  // each channel's interior is its own.
  std::vector<MPI_Request> req_;

  // ---- upward pass state (Task 3) ------------------------------------------
  // up_[l]: the carry field at level l, width (l+1)*p over owned_box(l).
  // ppart_[plev]: parent partials over up_level(plev).pbox, width (plev+1)*p --
  // the sibling pre-summation buffer, so ONE partial per parent per peer goes on
  // the wire instead of one message per child.
  // Q_[l]: the delivered level-l field, width p over owned_box(l).
  std::vector<RbdmkNodeFieldT<T>> up_, ppart_, Q_;
  std::vector<std::vector<T>> upsbuf_, uprbuf_;    // per level, peer blocks back to back

  // ---- lateral state (Task 4) ----------------------------------------------
  // I_[l]: the incoming field at level l, width p over owned_box(l).
  // latsbuf_/latrbuf_[l]: the level's unique SOURCE BLOCKS, peer blocks back to
  // back in peer order, each peer's blocks in ascending node-id order -- the order
  // both sides derive from the same sorted id list.
  // latsrc_: scratch, one resolved pointer per LatSrc of the widest level. Sized
  // once in init() so the per-step path allocates nothing.
  std::vector<RbdmkNodeFieldT<T>> I_;
  std::vector<std::vector<T>> latsbuf_, latrbuf_;
  std::vector<const T *> latsrc_;

  // ---- D5/M3: `tree_lateral node` state [Task 5] ---------------------------
  // ALL OF IT IS EPOCH-ALLOCATED AND INERT WHEN lat_node_ IS FALSE, exactly like
  // Task 4's scatter state: every site in lateral() sits behind `if (lat_node_)`,
  // and nothing here is touched, sized or reset on a direct-mode step.
  bool lat_node_ = false;
  std::unique_ptr<RbdmkNodeRelay> lat_relay_;
  const RbdmkNodeMap *lat_nm_ = nullptr;    // borrowed; the relay's universe view
  int lat_lanes_ = 1;
  int lat_cur_level_ = -1;    // the level whose phase is in flight, for the callbacks
  // The schedule epoch `latnode_` and the relay's edge registration were built
  // for. lateral() REFUSES to run a node-mode phase against a different one
  // rather than silently falling back to the direct carrier.
  long long lat_node_epoch_ = -1;
  // One destination NODE's deduplicated send set at one level: the UNION of the
  // Q-block ids every off-node target representative on that node needs from me
  // [D5]. Sorted ascending and unique, with each id's Q coordinates decoded once
  // (merged out of the peers' own `LatPeer::ijk`, so nothing re-derives geometry).
  struct LatNodeSend {
    int node = -1;
    std::vector<long long> ids;
    std::vector<int> ijk;    // 3 per id
  };
  // One level's node-mode plan. Everything here is epoch-static except `arena`'s
  // relay entries and `secs_seen`, which are per phase.
  struct LatNodeLevel {
    std::vector<LatNodeSend> nsend;                // off-node destination nodes only
    std::vector<char> send_relay, recv_relay;      // parallel to LatLevel::sends/recvs
    // THE RECEIVE ARENA [C10]: one entry per remote source block, indexed
    // EXACTLY like LatSrc.block. Same-node (bypass) entries are prefilled at
    // epoch time with latrbuf_ addresses (which never move after init()); relay
    // entries are nulled at begin() and written by the block callback, so "every
    // block I need arrived" is exactly "no null left in here" -- the consumer's
    // BLOCK-PRESENCE GATE.
    std::vector<const T *> arena;
    std::vector<int> recv_slot_of_grank;    // world grank -> recvs[] slot, -1 elsewhere
    long long relay_blocks = 0;             // remote blocks carried by the relay
    long long bypass_blocks = 0;            // remote blocks carried by the direct bypass
    int relay_srcs = 0;                     // off-node recv peers (== sections owed)
    int secs_seen = 0;                      // sections delivered this phase
  };
  std::vector<LatNodeLevel> latnode_;
  // The direct BYPASS requests of the current lateral phase [CF-2], kept apart
  // from req_ so lateral_live_direct_requests() can answer for the bypass alone.
  std::vector<MPI_Request> lat_dreq_;

  // ---- downward / scatter state (Task 5) -----------------------------------
  // J_[l]: the accumulated incoming payload at level l, width (l+1)*p over
  // owned_box(l) -- the same shape as the upward carry up_[l], deliberately, so
  // that "block j at offset j*p" means one thing in this file and not two.
  // dnsbuf_/dnrbuf_[plev]: the level's parent J blocks, peer blocks back to back
  // in peer order, each block iterated lexicographically.
  std::vector<RbdmkNodeFieldT<T>> J_;
  std::vector<std::vector<T>> dnsbuf_, dnrbuf_;
  RbdmkTreeStats stats_;
};

// Only these two instantiations exist; they are defined in rbdmk_tree_comm.cpp.
extern template class RbdmkTreeComm<float>;
extern template class RbdmkTreeComm<double>;

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_TREE_COMM_H
