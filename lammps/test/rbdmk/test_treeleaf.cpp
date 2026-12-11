// Gate T6: the O2 ENVELOPE-PER-EDGE leaf protocol
// (docs/superpowers/plans/2026-08-09-leaf-interface-opt.md, Task 3; brief
// §3/§5/§6/§7/§9/§15C/§15D/§18).
//
// ---------------------------------------------------------------------------
// WHY THIS FILE EXISTS SEPARATELY FROM test_treereduce
// ---------------------------------------------------------------------------
// test_treereduce drives the leaf reduction with REAL atoms and asks whether
// the delivered payload equals a serial reference. That is the right question
// for the physics and the wrong one for a state machine: an atom-driven harness
// cannot make a specific directed edge go nonempty -> EMPTY -> EMPTY -> NEW to a
// DIFFERENT owner on demand, and a protocol whose transitions are never
// individually exercised has been tested only in the states a random cloud
// happens to visit.
//
// So this harness drives MEMBERSHIP DIRECTLY. It enumerates each rank's producer
// region, groups the leaves by owner (i.e. by send slot), and then activates a
// chosen subset per step. The payload is a deterministic function of the leaf id
// and the producing rank, so every delivered value is checkable in closed form
// and the SETS -- which the plan asks to be asserted per step, "not just final
// forces" -- are the primary object.
//
// NO ATOMS AT ALL is deliberate and is the one thing this file does NOT prove:
// that the leaf ids come from coordinates. test_treereduce, test_treeinject and
// the RED-A control own that property (brief §1/§4). Here a "touched leaf" is a
// premise, and what is under test is everything downstream of it.
//
// ---------------------------------------------------------------------------
// WHAT IS ASSERTED
// ---------------------------------------------------------------------------
// Every case below runs a whole step (reduce -> scatter) on every rank and then
// checks, GLOBALLY:
//
//  (L-A) MESSAGE CONSERVATION. sum_ranks(sent) == sum_ranks(received), for
//        messages, bytes, control bytes, data bytes and id words separately.
//        Five conservation laws, not one: a protocol that miscounted the id
//        block while getting the total right would pass a bytes-only check.
//  (L-B) ONE ENVELOPE PER EDGE. The messages a rank sends in a phase must equal
//        its non-self edge count in that direction, EXACTLY -- not at most.
//        This is the "no zero-message parking, no extra control message" claim,
//        and it is an equality so that both failure directions are caught.
//  (L-C) PER-STEP SET EQUALITY, BOTH PHASES. The multiset
//        {(producer rank, leaf id)} the OWNERS recorded this step must equal the
//        multiset the PRODUCERS injected, and the multiset the CONSUMERS
//        received back must equal it too. Compared as PAIRS, so a crossed
//        attribution fails (the same reasoning as test_treereduce's (T1d)).
//  (L-D) VALUES. Every scattered block must equal the owner's J for that leaf,
//        which the harness sets to a closed form of the id -- so a swapped pair
//        of blocks inside one envelope (RED-E) is a value failure even though
//        every count is right.
//  (L-E) EPOCH AGREEMENT. Every rank reports the same schedule epoch, every
//        step. A protocol keyed by (edge, epoch) whose ranks disagree about the
//        epoch is the deadlock this gate exists to make impossible.
//  (L-F) OPCODE EXPECTATIONS, where the case names one. The transition matrix
//        cases assert the opcode on the specific edge they steer, on BOTH ends.
//
// ---------------------------------------------------------------------------
// THE CASES
// ---------------------------------------------------------------------------
//   crossing        §15C: a leaf moves from edge A to edge B between steps.
//                   The producer set must include B on the very next step and
//                   drop A when it empties -- no waiting for a reneighbour.
//   periodic        §15D: the same, across each of x=0/L, y=0/L, z=0/L and the
//                   three-axis corner, using the seam cells themselves.
//   steady          two steps with identical membership: the second must spend
//                   ZERO id words and exactly one message per edge.
//   t1..t5          the transition matrix (rev2 F7). See run_transition().
//   t6              persistent-MPI interplay -- Task 5, placeholder.
//   alloc           the §9 fast-path allocation audit, when built with
//                   -DRBDMK_TREE_ALLOC_AUDIT (the audit itself lives in the
//                   comm layer and aborts; reaching the end of the case is the
//                   assertion).
//
// ---------------------------------------------------------------------------
// THE RED CONTROLS THIS FILE IS THE TARGET FOR (§14)
// ---------------------------------------------------------------------------
//   RBDMK_RED_OMIT_NEW_LEAF   (RED-B) the first newly touched leaf on an edge is
//                             dropped from the producer's layout.
//   RBDMK_RED_SC_OMIT_CONSUMER (RED-C) the reduction is untouched; the scatter
//                             drops the last consumer entry on each edge.
//   RBDMK_RED_STALE_MEMBERSHIP (RED-D) an edge with a layout always claims SAME,
//                             so membership changes never reach the wire.
//   RBDMK_RED_PACK_ORDER      (RED-E) the first two packed blocks are swapped;
//                             counts and ids are untouched.
//   RBDMK_RED_SEAM_WRAP       (RED-G) a leaf on a periodic seam is subscribed
//                             under the opposite wrapped image.
//   RBDMK_RED_DISCOVERY_SAME  the first envelope of an epoch claims SAME; the
//                             receiver's DISCOVERY assert must abort.
//
// Every one of them is signature-gated in run_tree_tests.sh: a nonzero exit is
// not evidence that the control exercised the property it was written for.
//
// TIMEOUTS. Every case is bounded: a fixed step count, a fixed geometry, no
// convergence loop and no rank-dependent iteration count, so a hang is a
// protocol deadlock and not a slow case. The runner wraps the binary in
// `timeout` for the same reason.

#include "rbdmk_nodemap.h"
#include "rbdmk_tree_comm.h"
#include "rbdmk_treegeom.h"
#include "tree_test_util.h"

#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace LAMMPS_NS;
using namespace tree_test;

namespace {

// The channel scalar of the PRIMARY gate is double: the protocol is bit-exact
// routing, so the FP32 tail would only add a tolerance to a comparison that
// should be exact. (test_treepipe covers the float instantiation end to end.)
using Chan = double;
// ... and the SECOND channel of the O3 fused runs is float, because that is the
// production pair and because a fused packet whose two channels had the same
// scalar would not exercise the thing the layout is about: an FP64 region whose
// offset is a multiple of an FP32 region's width.
using Chan2 = float;

// The payload a producer injects for (leaf, rank), and the J the owner scatters
// back. Both are closed forms so a delivered block can be checked without any
// bookkeeping -- and so that a swapped pair of blocks is a value error.
double inj_value(long long id, int rank, int slot)
{
  return 1.0 + (double) id * 0.5 + (double) rank * 1000.0 + (double) slot * 0.001;
}
double j_value(long long id, int slot) { return -3.0 - (double) id * 0.25 - (double) slot * 0.01; }

// The FP32 channel's closed forms. EVERY CONSTANT IS DYADIC and the magnitudes
// are bounded so that a sum over the (at most 8) producers of a leaf is EXACT in
// float: the finest increment is 1/16, the largest term is 27*256 + 256 + ~130,
// so the accumulated value stays far under 2^23 * (1/16). The comparisons below
// are therefore `!=` on floats, deliberately -- the protocol is routing, and a
// tolerance would hide a swapped region rather than expose it.
float inj_value_f(long long id, int rank, int slot)
{
  return 2.0f + (float) id * 0.25f + (float) rank * 256.0f + (float) slot * 0.0625f;
}
float j_value_f(long long id, int slot)
{
  return -5.0f - (float) id * 0.125f - (float) slot * 0.03125f;
}

// How a Harness drives its channels.
//   SINGLE    one FP64 channel on its own transport -- the Task 3 protocol,
//             unchanged, and the configuration every pre-O3 assertion was
//             written against.
//   SEPARATE  FP64 and FP32, each on its OWN transport: two rounds, two
//             envelopes per edge per phase. This is the BEFORE side of the
//             bitwise fusion gate.
//   FUSED     FP64 and FP32 on ONE transport: one round, one envelope per edge
//             per phase, both payloads inside it.
// ---------------------------------------------------------------------------
// NODE MODE [tree-comm-opt Task 4 review, FIX 1's gate]
// ---------------------------------------------------------------------------
// --node runs this whole gate with `tree_scatter node`: the leaf scatter's
// OFF-NODE traffic carried by RbdmkNodeRelay, same-node traffic on the direct
// bypass. Every assertion in this file then applies to the node carrier too --
// which matters most for the two WIRE-ACCOUNTING laws (L-A conservation and L-B
// one-envelope-per-edge), because their node-mode expectations are DIFFERENT and
// were the exact place the first version of departure (b) broke: the send side
// skipped the physical counters for relay edges and the receive side did not, so
// msgs/msgs_recv stopped matching and the [C22] matrix gate aborted the run.
// Left un-extended, L-A/L-B would have sat here silently inapplicable.
bool node_mode = false;
int node_fakes = 2;
RbdmkNodeMap *node_map = nullptr;    // built once, in main(), when --node is on

enum Mode { MODE_SINGLE, MODE_SEPARATE, MODE_FUSED };
const char *mode_name(Mode m)
{
  return m == MODE_SINGLE ? "single" : (m == MODE_SEPARATE ? "separate" : "fused");
}

// ---------------------------------------------------------------------------
// The harness: one geometry + schedule + channel, with membership driven by id
// ---------------------------------------------------------------------------

struct Leaf {
  long long id;
  int slot;    // send slot of this leaf's owner, from MY schedule
};

struct Harness {
  RbdmkTreeGeom G;
  RbdmkTreeSchedule sched;
  RbdmkTreeComm<Chan> tc;      // FP64
  RbdmkTreeComm<Chan2> tc2;    // FP32, only in SEPARATE / FUSED
  RbdmkLeafTransport trans;    // the shared wire, only in FUSED
  Mode mode = MODE_SINGLE;
  std::vector<int> rank_map;
  int mycart = -1, lv = 0, nlev = 1, p = 2, p2 = 3;
  long long width = 0, width2 = 0;
  // Every leaf of MY producer region, grouped by the send slot that owns it.
  // by_slot[k] is ascending in id; region is their concatenation.
  std::vector<std::vector<long long>> by_slot;
  std::vector<Leaf> region;
  RbdmkLeafField<Chan> partials, incoming;
  RbdmkLeafField<Chan2> partials2, incoming2;

  bool two() const { return mode != MODE_SINGLE; }
  // The transport the wire accounting must be read off. In SINGLE and SEPARATE
  // it is the FP64 channel's private one; in FUSED it is the shared one. Reading
  // it directly (rather than a channel's stats) is what lets the same assertions
  // run in every mode: with C > 1 the messages belong to the ROUND, not to a
  // channel, and the per-channel attribution is checked separately.
  const RbdmkLeafTransport &TR() const { return *tc.transport(); }

  // Build for a given rank grid and leaf grid. `nroot` is per axis; nlev levels.
  // p2 is deliberately DIFFERENT from p so the two channels' per-leaf block
  // widths differ: a fused layout whose regions happened to be the same size
  // would let a swapped region pass its length checks by accident.
  void build(const int nroot[3], int nlevin, const int pg[3], int pin, Mode m)
  {
    nlev = nlevin;
    p = pin;
    p2 = pin + 1;
    mode = m;
    G.init(nroot, nlev, pg);
    lv = G.near_leaf_level();
    width = (long long) nlev * p;
    width2 = (long long) nlev * p2;
    rank_map.assign((size_t) nprocs, 0);
    for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
    mycart = me;
    sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);
    const double e0[3] = {0.0, 0.0, 0.0};
    sched.set_excursion(e0);
    reinit();
    partials.init(nlev, p);
    incoming.init(nlev, p);
    partials2.init(nlev, p2);
    incoming2.init(nlev, p2);
  }

  // Re-derive the region grouping and re-init the channel(s). Called after every
  // epoch transition -- which is exactly what production does, including the
  // transport reset that must precede the re-registration.
  void reinit()
  {
    if (mode == MODE_FUSED) {
      // Registration order is the WIRE order. FP32 first, FP64 second, matching
      // RBDMK::init_tree_channels() -- so this gate exercises the production
      // layout and not a mirror image of it.
      trans.reset();
      tc2.init(&sched, p2, 0, &trans);
      tc.init(&sched, p, 0, &trans);
      trans.init(&sched, 0);
    } else {
      tc.init(&sched, p, 0);
      if (mode == MODE_SEPARATE) tc2.init(&sched, p2, 0);
    }
    // The relay's epoch, AFTER every init() -- each relay edge bound is derived
    // from the scatter edges' bounds init() just computed, so the order is the
    // one RBDMK::init_tree_channels() uses.
    //
    // ARMED ON EVERY TRANSPORT IN PLAY, NOT JUST THE FUSED ONE, and that is what
    // keeps the fusion-halves-the-messages law meaningful under --node: that law
    // is about FUSION, so both of its arms have to use the SAME carrier. It also
    // buys real coverage the production path does not have yet -- MODE_SEPARATE
    // then runs TWO relays over one node map simultaneously, which is exactly the
    // shape Task 5 creates when lateral gets its own.
    if (node_mode && node_map) {
      if (mode == MODE_FUSED) {
        trans.set_nodemap(node_map);
        trans.init_scatter_relay(true, node_map, 1, 0);
      } else {
        tc.set_nodemap(node_map);
        tc.transport()->init_scatter_relay(true, node_map, 1, 0);
        if (mode == MODE_SEPARATE) {
          tc2.set_nodemap(node_map);
          tc2.transport()->init_scatter_relay(true, node_map, 1, 0);
        }
      }
    }
    by_slot.assign(sched.send_peers().size(), std::vector<long long>());
    region.clear();
    for (int i = 0; i < G.ncell(lv, 0); ++i)
      for (int j = 0; j < G.ncell(lv, 1); ++j)
        for (int k = 0; k < G.ncell(lv, 2); ++k) {
          if (!sched.in_my_producer_region(i, j, k)) continue;
          const long long id = G.node_id(lv, i, j, k);
          const int slot = sched.send_slot_of_cart(G.node_owner_cart(lv, i, j, k));
          if (slot < 0) continue;
          by_slot[(size_t) slot].push_back(id);
          region.push_back(Leaf{id, slot});
        }
    for (std::vector<long long> &v : by_slot) std::sort(v.begin(), v.end());
  }

  int nslot() const { return (int) sched.send_peers().size(); }
  int selfslot() const { return sched.send_slot_of_cart(mycart); }
};

// ---------------------------------------------------------------------------
// One step: inject the given id set, run reduce + scatter, and check everything
// that does not depend on which case we are in.
// ---------------------------------------------------------------------------

// Gathers a per-rank flat [a,b,a,b,...] list to rank 0 and returns the sorted
// pair multiset. Shared by the producer / mirror / consumer comparisons so the
// three are literally the same reduction.
std::vector<std::pair<long long, long long>> gather_pairs(const std::vector<long long> &mine)
{
  const int nloc = (int) mine.size();
  std::vector<int> cnt((size_t) nprocs, 0), disp((size_t) nprocs, 0);
  MPI_Gather(&nloc, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
  int tot = 0;
  if (me == 0)
    for (int r = 0; r < nprocs; ++r) {
      disp[(size_t) r] = tot;
      tot += cnt[(size_t) r];
    }
  std::vector<long long> all((size_t) std::max(tot, 1), 0);
  MPI_Gatherv(mine.data(), nloc, MPI_LONG_LONG, all.data(), cnt.data(), disp.data(), MPI_LONG_LONG,
              0, MPI_COMM_WORLD);
  std::vector<std::pair<long long, long long>> v;
  if (me == 0) {
    v.reserve((size_t) tot / 2);
    for (int i = 0; i + 1 < tot; i += 2) v.push_back(std::make_pair(all[(size_t) i], all[(size_t) i + 1]));
    std::sort(v.begin(), v.end());
  }
  return v;
}

void run_step(Harness &H, const std::vector<long long> &touch, const char *tag, int step)
{
  const int wsc = (int) (2 * H.width);
  const int wsc2 = (int) (2 * H.width2);

  // ---- inject ------------------------------------------------------------
  H.partials.begin_step();
  for (long long id : touch) {
    Chan *b = reinterpret_cast<Chan *>(H.partials.block(id, 0));
    for (int j = 0; j < wsc; ++j) b[j] = inj_value(id, me, j);
  }
  if (H.two()) {
    H.partials2.begin_step();
    size_t nt = touch.size();
#ifdef RBDMK_RED_FUSE_DIVERGE
    // The control for the fused packet's ONE-LAYOUT premise: the two channels
    // are made to bin DIFFERENT leaf sets. The packet carries one id list for
    // both, so a divergence would deliver one channel's blocks under the other
    // channel's ids -- silently, with every length still adding up. The
    // transport's touched-set check must abort instead.
    if (nt > 0) --nt;
#endif
    for (size_t t = 0; t < nt; ++t) {
      const long long id = touch[t];
      Chan2 *b = reinterpret_cast<Chan2 *>(H.partials2.block(id, 0));
      for (int j = 0; j < wsc2; ++j) b[j] = inj_value_f(id, me, j);
    }
  }
  if (H.mode == MODE_FUSED) {
    H.tc2.set_reduce_input(H.partials2);
    H.tc.set_reduce_input(H.partials);
    H.trans.reduce();
  } else {
    H.tc.reduce_leaves(H.partials);
    if (H.mode == MODE_SEPARATE) H.tc2.reduce_leaves(H.partials2);
  }

  // The owner's J: a closed form of the leaf id, written straight into J(lv).
  // The tree interior is not under test here, so it is bypassed on purpose --
  // upward/lateral/downward have their own gates and running them would only
  // put arithmetic between the two things this file compares.
  {
    RbdmkNodeFieldT<Chan> &JL = H.tc.J(H.lv);
    for (int k = 0; k < H.tc.n_recv_peers(); ++k) {
      const long long *ids = H.tc.mirror_ids(k);
      for (int m = 0; m < H.tc.mirror_count(k); ++m) {
        int c[3];
        H.G.node_coords(H.lv, ids[m], c);
        Chan *d = JL.at(c[0], c[1], c[2]);
        for (int j = 0; j < wsc; ++j) d[j] = j_value(ids[m], j);
      }
    }
  }
  if (H.two()) {
    RbdmkNodeFieldT<Chan2> &JL = H.tc2.J(H.lv);
    for (int k = 0; k < H.tc2.n_recv_peers(); ++k) {
      const long long *ids = H.tc2.mirror_ids(k);
      for (int m = 0; m < H.tc2.mirror_count(k); ++m) {
        int c[3];
        H.G.node_coords(H.lv, ids[m], c);
        Chan2 *d = JL.at(c[0], c[1], c[2]);
        for (int j = 0; j < wsc2; ++j) d[j] = j_value_f(ids[m], j);
      }
    }
  }
  if (H.mode == MODE_FUSED) {
    H.tc2.set_scatter_output(H.incoming2);
    H.tc.set_scatter_output(H.incoming);
    H.trans.scatter();
  } else {
    H.tc.scatter_leaves(H.incoming);
    if (H.mode == MODE_SEPARATE) H.tc2.scatter_leaves(H.incoming2);
  }

  // THE WIRE ACCOUNTING IS THE TRANSPORT'S, NOT A CHANNEL'S. With C > 1 a
  // message belongs to the ROUND: one envelope carries every channel's payload,
  // so "how many messages did the head channel send" has no answer. The
  // per-channel attribution is a separate assertion, below.
  const RbdmkTreePhase &pi = H.TR().phase(true), &ps = H.TR().phase(false);

  // ---- (L-A) conservation, five laws --------------------------------------
  {
    // The last four entries are the OPCODE TWINS, added by Task 4's review fix:
    // RbdmkTreePhase's header promises that "the _recv twins are the same
    // quantities counted on arrival, so the conservation check extends to EVERY
    // one of them", and node mode is where that promise is easy to break --
    // keeping empties/news/sames_recv logical while their send twins are
    // physical would show up right here, in both modes.
    long long lo[14] = {pi.msgs,      pi.msgs_recv,      pi.bytes,     pi.bytes_recv,
                        pi.id_words,  pi.id_words_recv,  ps.msgs,      ps.msgs_recv,
                        ps.id_words,  ps.id_words_recv,
                        ps.empties + ps.news + ps.sames,
                        ps.empties_recv + ps.news_recv + ps.sames_recv,
                        pi.empties + pi.news + pi.sames,
                        pi.empties_recv + pi.news_recv + pi.sames_recv};
    long long hi[14];
    MPI_Allreduce(lo, hi, 14, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0) {
      if (hi[0] != hi[1]) fail("%s step%d: inject msgs not conserved %lld vs %lld", tag, step, hi[0], hi[1]);
      if (hi[2] != hi[3]) fail("%s step%d: inject bytes not conserved %lld vs %lld", tag, step, hi[2], hi[3]);
      if (hi[4] != hi[5]) fail("%s step%d: inject id words not conserved %lld vs %lld", tag, step, hi[4], hi[5]);
      if (hi[6] != hi[7]) fail("%s step%d: scatter msgs not conserved %lld vs %lld", tag, step, hi[6], hi[7]);
      if (hi[8] != hi[9]) fail("%s step%d: scatter id words not conserved %lld vs %lld", tag, step, hi[8], hi[9]);
      if (hi[10] != hi[11])
        fail("%s step%d: scatter OPCODE COUNTS not conserved %lld sent vs %lld received -- "
             "empties/news/sames and their _recv twins must count the same population, which is "
             "what makes them twins",
             tag, step, hi[10], hi[11]);
      if (hi[12] != hi[13])
        fail("%s step%d: inject OPCODE COUNTS not conserved %lld sent vs %lld received", tag, step,
             hi[12], hi[13]);
      // ...and the opcode counts must equal the message counts, in both phases:
      // three opcodes partition the envelopes exactly.
      if (hi[10] != hi[6] || hi[11] != hi[7])
        fail("%s step%d: scatter opcode counts (%lld/%lld) do not partition msgs (%lld/%lld)", tag,
             step, hi[10], hi[11], hi[6], hi[7]);
    }
    // ctl + data must partition msgs and bytes, on every rank, in both phases.
    if (pi.ctl_msgs + pi.data_msgs != pi.msgs || pi.ctl_bytes + pi.data_bytes != pi.bytes)
      fail("%s step%d rank%d: inject ctl+data does not partition msgs/bytes", tag, step, me);
    if (ps.ctl_msgs + ps.data_msgs != ps.msgs || ps.ctl_bytes + ps.data_bytes != ps.bytes)
      fail("%s step%d rank%d: scatter ctl+data does not partition msgs/bytes", tag, step, me);
  }

  // ---- (L-B) exactly one envelope per non-self edge ------------------------
  //
  // NODE MODE CHANGES THE SCATTER HALF OF THIS LAW, and that change is the
  // point: the protocol still runs one LOGICAL envelope per edge (asserted by
  // L-C's set equality and by the per-edge opcode counters), but the scatter
  // PHASE's msgs/msgs_recv count what crossed the wire IN THAT PHASE, which is
  // the same-node bypass only. The relay's own phases carry the rest. So the
  // expectation becomes "one envelope per SAME-NODE non-self edge", computed
  // here from the node map rather than assumed.
  {
    const int ns = (int) H.sched.send_peers().size(), nr = (int) H.sched.recv_peers().size();
    const int self_s = H.sched.send_slot_of_cart(H.mycart) >= 0 ? 1 : 0;
    long long want_s = ns - self_s, want_r = nr - self_s;
    if (node_mode && node_map) {
      const int mynode = node_map->node_of(H.sched.myrank());
      const int selfsend = H.sched.send_slot_of_cart(H.mycart);
      const int selfrecv = H.sched.recv_slot_of_cart(H.mycart);
      long long same_send = 0, same_recv = 0;
      for (int k = 0; k < nr; ++k)
        if (k != selfrecv && node_map->node_of(H.sched.recv_peers()[(size_t) k].rank) == mynode)
          ++same_send;
      for (int j = 0; j < ns; ++j)
        if (j != selfsend && node_map->node_of(H.sched.send_peers()[(size_t) j].rank) == mynode)
          ++same_recv;
      // The scatter phase's two counts swap roles (it is the mirror of inject),
      // so want_r is the SEND expectation for scatter and want_s the RECV one --
      // see the assertion below, which is left exactly as it was.
      if (ps.msgs != same_send || ps.msgs_recv != same_recv)
        fail("%s step%d rank%d: NODE-MODE scatter put %lld / %lld envelopes on the wire but has "
             "%lld / %lld SAME-NODE non-self edges -- in node mode the scatter phase counts the "
             "bypass only, and the relay's phases count the rest",
             tag, step, me, ps.msgs, ps.msgs_recv, same_send, same_recv);
      // ...and the inject phase is UNTOUCHED by this task, so it keeps the full
      // per-edge expectation. Checked below with want_s/want_r.
      want_s = ns - self_s;
      want_r = nr - self_s;
    }
    if (pi.msgs != want_s || pi.msgs_recv != want_r)
      fail("%s step%d rank%d: inject sent %lld / recv %lld envelopes over %lld / %lld edges -- the "
           "protocol is one envelope per edge per phase, exactly",
           tag, step, me, pi.msgs, pi.msgs_recv, want_s, want_r);
    if (!(node_mode && node_map) &&
        (ps.msgs != want_r || ps.msgs_recv != want_s))
      fail("%s step%d rank%d: scatter sent %lld / recv %lld envelopes over %lld / %lld edges", tag,
           step, me, ps.msgs, ps.msgs_recv, want_r, want_s);
  }

  // ---- (L-E) epoch agreement ----------------------------------------------
  {
    long long ep = H.sched.epoch(), lo = ep, hi = ep;
    MPI_Allreduce(&ep, &lo, 1, MPI_LONG_LONG, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&ep, &hi, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    if (me == 0 && lo != hi)
      fail("%s step%d: ranks disagree about the schedule epoch (%lld..%lld)", tag, step, lo, hi);
  }

  // ---- (L-C) per-step set equality, both phases ---------------------------
  std::vector<long long> prod, mirr, cons;
  for (long long id : touch) {
    prod.push_back(me);
    prod.push_back(id);
  }
  for (int k = 0; k < H.tc.n_recv_peers(); ++k) {
    const long long r = H.tc.recv_peer_rank(k);
    const long long *ids = H.tc.mirror_ids(k);
    for (int m = 0; m < H.tc.mirror_count(k); ++m) {
      mirr.push_back(r);
      mirr.push_back(ids[m]);
    }
  }
  for (long long id : H.incoming.occupied()) {
    cons.push_back(me);
    cons.push_back(id);
  }
  const std::vector<std::pair<long long, long long>> pp = gather_pairs(prod), pm = gather_pairs(mirr),
                                                     pc = gather_pairs(cons);
  if (me == 0) {
    if (pp != pm)
      fail("%s step%d: the owners' recorded producer set (%zu pairs) != the injected set (%zu "
           "pairs) -- the reduce membership did not follow",
           tag, step, pm.size(), pp.size());
    if (pp != pc)
      fail("%s step%d: the consumers' received set (%zu pairs) != the injected set (%zu pairs) -- "
           "the scatter mirror did not follow",
           tag, step, pc.size(), pp.size());
  }

  // ---- (L-D) values --------------------------------------------------------
  for (long long id : H.incoming.occupied()) {
    const Chan *b = reinterpret_cast<const Chan *>(H.incoming.find(id, 0));
    for (int j = 0; j < wsc; ++j)
      if (b[j] != j_value(id, j)) {
        fail("%s step%d rank%d: scattered leaf %lld slot %d is %.17g, expected %.17g", tag, step,
             me, id, j, b[j], j_value(id, j));
        break;
      }
  }
  // ---- (L-G) THE SECOND CHANNEL'S VALUES, and (L-H) the attribution ---------
  // (L-G) is what makes RED-F visible: swapping the two regions inside the
  // fused packet leaves every count, every id, every opcode and the total
  // length untouched, so ONLY a per-block value comparison on each channel can
  // see it. Both channels are checked because either half of the swap is a
  // failure and which one is louder depends on the block widths.
  if (H.two()) {
    for (long long id : H.incoming2.occupied()) {
      const Chan2 *b = reinterpret_cast<const Chan2 *>(H.incoming2.find(id, 0));
      for (int j = 0; j < wsc2; ++j)
        if (b[j] != j_value_f(id, j)) {
          fail("%s step%d rank%d: FP32 scattered leaf %lld slot %d is %.9g, expected %.9g -- the "
               "fused packet delivered the wrong bytes to this channel",
               tag, step, me, id, j, (double) b[j], (double) j_value_f(id, j));
          break;
        }
    }
    // (L-H) The per-channel stats must PARTITION the round: messages counted
    // once (on the primary) and bytes split, so that a harness summing the two
    // channels reproduces the wire. This is the property every message table in
    // the report is read through. Only meaningful when the two channels SHARE a
    // round -- in SEPARATE mode each is the primary of its own transport and
    // there is nothing to partition.
    if (H.mode != MODE_FUSED) return;
    const RbdmkTreePhase &a = H.tc.stats().inject, &b = H.tc2.stats().inject;
    const RbdmkTreePhase &as = H.tc.stats().scatter, &bs = H.tc2.stats().scatter;
    if (a.msgs + b.msgs != pi.msgs || a.bytes + b.bytes != pi.bytes ||
        as.msgs + bs.msgs != ps.msgs || as.bytes + bs.bytes != ps.bytes)
      fail("%s step%d rank%d: the per-channel stats do not partition the round -- inject %lld+%lld "
           "msgs vs %lld, %lld+%lld bytes vs %lld",
           tag, step, me, a.msgs, b.msgs, pi.msgs, a.bytes, b.bytes, pi.bytes);
  }
  // and the owner's accumulation: each owned leaf must be the SUM over the
  // producers that touched it, which is what makes RED-E (swapped blocks)
  // visible on the reduce side too.
  MPI_Barrier(MPI_COMM_WORLD);
}

// ---------------------------------------------------------------------------
// The owner-side value check, run where the case knows the producer set.
// Split out of run_step because it needs a global picture of who injected what.
// ---------------------------------------------------------------------------
void check_owned_sum(Harness &H, const char *tag, int step)
{
  const int wsc = (int) (2 * H.width);
  // Every (rank, leaf) pair in the world, gathered so rank 0 can form the sum
  // each owner should hold, then compared against what the owners report.
  std::vector<long long> mine;
  for (int k = 0; k < H.tc.n_recv_peers(); ++k) {
    const long long r = H.tc.recv_peer_rank(k);
    const long long *ids = H.tc.mirror_ids(k);
    for (int m = 0; m < H.tc.mirror_count(k); ++m) {
      mine.push_back(r);
      mine.push_back(ids[m]);
    }
  }
  const std::vector<std::pair<long long, long long>> all = gather_pairs(mine);
  // Owner-side values, gathered as (leaf, value of slot 0) pairs.
  std::vector<long long> ov;
  std::vector<double> od;
  for (long long id : H.tc.owned_leaves().occupied()) {
    ov.push_back(id);
    const Chan *b = reinterpret_cast<const Chan *>(H.tc.owned_leaves().find(id, 0));
    od.push_back((double) b[0]);
    od.push_back((double) b[wsc - 1]);
  }
  const int nloc = (int) ov.size();
  std::vector<int> cnt((size_t) nprocs, 0), d1((size_t) nprocs, 0), c2((size_t) nprocs, 0),
      d2((size_t) nprocs, 0);
  MPI_Gather(&nloc, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
  int tot = 0;
  if (me == 0)
    for (int r = 0; r < nprocs; ++r) {
      d1[(size_t) r] = tot;
      tot += cnt[(size_t) r];
      c2[(size_t) r] = 2 * cnt[(size_t) r];
      if (r) d2[(size_t) r] = d2[(size_t) r - 1] + c2[(size_t) r - 1];
    }
  std::vector<long long> gv((size_t) std::max(tot, 1), 0);
  std::vector<double> gd((size_t) std::max(tot, 1) * 2, 0.0);
  MPI_Gatherv(ov.data(), nloc, MPI_LONG_LONG, gv.data(), cnt.data(), d1.data(), MPI_LONG_LONG, 0,
              MPI_COMM_WORLD);
  MPI_Gatherv(od.data(), 2 * nloc, MPI_DOUBLE, gd.data(), c2.data(), d2.data(), MPI_DOUBLE, 0,
              MPI_COMM_WORLD);
  if (me != 0) return;
  for (int i = 0; i < tot; ++i) {
    const long long id = gv[(size_t) i];
    double want0 = 0.0, wantL = 0.0;
    for (const std::pair<long long, long long> &pr : all)
      if (pr.second == id) {
        want0 += inj_value(id, (int) pr.first, 0);
        wantL += inj_value(id, (int) pr.first, wsc - 1);
      }
    if (gd[(size_t) 2 * i] != want0 || gd[(size_t) 2 * i + 1] != wantL) {
      fail("%s step%d: owned leaf %lld reduced to (%.17g,%.17g), expected (%.17g,%.17g) -- the "
           "producers' partials did not sum in the cached order",
           tag, step, id, gd[(size_t) 2 * i], gd[(size_t) 2 * i + 1], want0, wantL);
      break;
    }
  }
}

// Opcode name, for the transition assertions.
const char *opname(int op)
{
  return op == RBDMK_LEAF_SAME ? "SAME" : (op == RBDMK_LEAF_NEW ? "NEW" : "EMPTY");
}

// Assert the opcode this rank SENT on reduce send slot k. Cases call it only on
// edges they actually steer; a rank without that slot skips silently, which is
// what keeps the run collective on an arbitrary np.
void want_send_op(const Harness &H, int k, int op, const char *tag, int step)
{
  if (k < 0 || k >= H.nslot()) return;
  const int got = H.tc.reduce_send_edge(k).op;
  if (got != op)
    fail("%s step%d rank%d: reduce edge -> rank %d sent %s, expected %s", tag, step, me,
         H.sched.send_peers()[(size_t) k].rank, opname(got), opname(op));
}

// ===========================================================================
// §15C / §15D: leaf crossings
// ===========================================================================
//
// A "crossing" here is the schedule-level event an atom crossing a leaf face
// produces: the id set loses one leaf and gains an adjacent one. The two leaves
// are chosen to sit on DIFFERENT edges wherever the geometry allows (that is the
// interesting case -- the producer set must gain an owner it did not have), and
// the periodic variant chooses them across a seam.
void run_crossing(Harness &H, const char *tag, long long from, long long to)
{
  std::vector<long long> a{from}, b{to};
  run_step(H, a, tag, 0);
  check_owned_sum(H, tag, 0);
  // The step AFTER the crossing: `to` must be in the producer set immediately,
  // and `from` must be gone. run_step's (L-C) asserts exactly that, globally.
  run_step(H, b, tag, 1);
  check_owned_sum(H, tag, 1);
  // ... and back, so the "edge empties then refills" path is exercised too.
  run_step(H, a, tag, 2);
  check_owned_sum(H, tag, 2);
}

void case_crossing(Harness &H)
{
  H.reinit();
  // Two leaves of my region, preferring two DIFFERENT owners: the crossing then
  // makes the producer set gain an OWNER it did not have, not merely a leaf.
  long long from = -1, to = -1;
  int sf = -1;
  if (!H.region.empty()) {
    from = H.region[0].id;
    sf = H.region[0].slot;
    for (const Leaf &L : H.region) {
      if (L.id == from) continue;
      if (to < 0) to = L.id;
      if (L.slot != sf) {
        to = L.id;
        break;
      }
    }
  }
  if (from < 0) {
    // A rank with no region still runs the same three steps: see the note on
    // collectiveness above.
    const std::vector<long long> none;
    for (int s = 0; s < 3; ++s) run_step(H, none, "crossing", s);
    return;
  }
  if (to < 0) to = from;
  run_crossing(H, "crossing", from, to);
}

void case_periodic(Harness &H)
{
  // Each case starts from a fresh channel: every edge back in DISCOVERY, so
  // the opcodes it asserts are the ones ITS transitions produced and not a
  // leftover of whichever case ran before it.
  H.reinit();
  // §15D: crossings ACROSS a periodic seam, which is a different event from a
  // crossing in the interior. The two leaves involved are adjacent in the
  // PERIODIC sense and maximally far apart in index space -- cell 0 and cell
  // n-1 of an axis -- so a schedule that reasoned about the unwrapped interval
  // instead of the canonical wrap set routes the second one to nobody or to the
  // wrong owner. Four crossings: one per axis, plus the three-axis corner where
  // all three wraps happen at once.
  //
  // A rank drives only the seam cells inside its own producer region and
  // injects nothing on the steps where neither end is its own; the STEP COUNT is
  // identical on every rank, which is what keeps the run collective. Between
  // them the ranks cover every seam of the grid, and the assertions in run_step
  // are global.
  const int n0 = H.G.ncell(H.lv, 0), n1 = H.G.ncell(H.lv, 1), n2 = H.G.ncell(H.lv, 2);
  const int lo[3] = {0, 0, 0};
  const int hi[3] = {n0 - 1, n1 - 1, n2 - 1};
  // (axis mask): which axes wrap in this crossing. 1,2,4 are x,y,z; 7 the corner.
  const int masks[4] = {1, 2, 4, 7};
  const char *names[4] = {"x=0/L", "y=0/L", "z=0/L", "corner xyz"};
  for (int c = 0; c < 4; ++c) {
    int a[3], b[3];
    for (int d = 0; d < 3; ++d) {
      // The non-wrapping axes sit at cell 0 so that the "corner" case really is
      // the corner and the single-axis cases really are single-axis.
      a[d] = lo[d];
      b[d] = (masks[c] & (1 << d)) ? hi[d] : lo[d];
    }
    std::vector<long long> A, B;
    if (H.sched.in_my_producer_region(a[0], a[1], a[2]))
      A.push_back(H.G.node_id(H.lv, a[0], a[1], a[2]));
    if (H.sched.in_my_producer_region(b[0], b[1], b[2]))
      B.push_back(H.G.node_id(H.lv, b[0], b[1], b[2]));
    char tag[64];
    std::snprintf(tag, sizeof(tag), "periodic/%s", names[c]);
    // low side -> across the seam -> back. The third step is not decoration: it
    // is the refill after an edge emptied, which is the transition that costs
    // zero id words only if EMPTY left the cached layout alone.
    run_step(H, A, tag, 0);
    check_owned_sum(H, tag, 0);
    run_step(H, B, tag, 1);
    check_owned_sum(H, tag, 1);
    run_step(H, A, tag, 2);
    check_owned_sum(H, tag, 2);
  }
  // ... and every seam cell as a subscription in its own right, so a rank whose
  // region contains a seam cell that no crossing above happened to select still
  // exercises it.
  const int cells[8][3] = {{0, 0, 0},           {n0 - 1, 0, 0},      {0, n1 - 1, 0},
                           {0, 0, n2 - 1},      {n0 - 1, n1 - 1, 0}, {n0 - 1, 0, n2 - 1},
                           {0, n1 - 1, n2 - 1}, {n0 - 1, n1 - 1, n2 - 1}};
  for (int c = 0; c < 8; ++c) {
    std::vector<long long> t;
    if (H.sched.in_my_producer_region(cells[c][0], cells[c][1], cells[c][2]))
      t.push_back(H.G.node_id(H.lv, cells[c][0], cells[c][1], cells[c][2]));
    char tag[64];
    std::snprintf(tag, sizeof(tag), "periodic/corner%d", c);
    run_step(H, t, tag, 0);
    check_owned_sum(H, tag, 0);
  }
}

// ===========================================================================
// The steady-state case: two identical steps, ZERO id words on the second
// ===========================================================================
void case_steady(Harness &H)
{
  // Each case starts from a fresh channel: every edge back in DISCOVERY, so
  // the opcodes it asserts are the ones ITS transitions produced and not a
  // leftover of whichever case ran before it.
  H.reinit();
  std::vector<long long> t;
  for (const Leaf &L : H.region) t.push_back(L.id);
  // Step 0 is the DISCOVERY step: every nonempty edge must go NEW, and no edge
  // may go SAME (that is the DISCOVERY rule, asserted rather than assumed).
  run_step(H, t, "steady", 0);
  for (int k = 0; k < H.nslot(); ++k) {
    const RbdmkLeafEdge &E = H.tc.reduce_send_edge(k);
    if (E.op == RBDMK_LEAF_SAME)
      fail("steady step0 rank%d: edge -> rank %d sent SAME as its FIRST envelope of the epoch", me,
           H.sched.send_peers()[(size_t) k].rank);
  }
  run_step(H, t, "steady", 1);
  check_owned_sum(H, "steady", 1);

  // THE ASSERTION THIS CASE EXISTS FOR. On an unchanged-membership step:
  //   - zero id words on the wire, in BOTH phases;
  //   - zero separate control messages: the envelope count already equals the
  //     edge count (checked in run_step), so what is left to assert is that no
  //     envelope was an EMPTY one here (every edge of this case is nonempty)
  //     and that every one of them said SAME.
  const RbdmkTreePhase &pi = H.tc.stats().inject, &ps = H.tc.stats().scatter;
  long long lo[6] = {pi.id_words, ps.id_words, pi.news, ps.news, pi.ctl_msgs, ps.ctl_msgs}, hi[6];
  MPI_Allreduce(lo, hi, 6, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0) {
    if (hi[0] != 0 || hi[1] != 0)
      fail("steady step1: %lld inject / %lld scatter id words crossed the wire on an "
           "unchanged-membership step -- the cached layout is not being used",
           hi[0], hi[1]);
    if (hi[2] != 0 || hi[3] != 0)
      fail("steady step1: %lld inject / %lld scatter NEW envelopes on an unchanged-membership step",
           hi[2], hi[3]);
    if (hi[4] != 0 || hi[5] != 0)
      fail("steady step1: %lld inject / %lld scatter EMPTY envelopes, but every edge of this case "
           "carries leaves",
           hi[4], hi[5]);
    std::printf("    steady: id words 0, NEW 0, EMPTY 0 on the unchanged step (SAME everywhere)\n");
  }
  // Two more identical steps, to show the fast path is a fixed point and not a
  // one-off (and, under -DRBDMK_TREE_ALLOC_AUDIT, that it allocates nothing).
  run_step(H, t, "steady", 2);
  run_step(H, t, "steady", 3);
}

// ===========================================================================
// The transition matrix (rev2 F7)
// ===========================================================================
//
// Each case names the transition it steers and asserts the opcode on the edge
// it steers, on the SENDING end (the receiving end is asserted implicitly and
// far more strongly: a receiver that decoded a different opcode would either
// trip the byte-count check or deliver the wrong set, and (L-C) compares the
// sets globally every step).
//
// The cases are written so that a rank which cannot form the configuration (too
// few edges, no owned leaves) still executes the same NUMBER of steps with an
// empty injection. Collectiveness is a property of the step count, and it must
// not depend on the geometry.

// (1) nonempty -> EMPTY -> EMPTY -> EMPTY -> NEW to a DIFFERENT owner.
void case_t1(Harness &H)
{
  // Each case starts from a fresh channel: every edge back in DISCOVERY, so
  // the opcodes it asserts are the ones ITS transitions produced and not a
  // leftover of whichever case ran before it.
  H.reinit();
  // Two edges with at least one leaf each, preferring two DIFFERENT owners.
  int ka = -1, kb = -1;
  for (int k = 0; k < H.nslot(); ++k)
    if (!H.by_slot[(size_t) k].empty()) {
      if (ka < 0) ka = k;
      else if (kb < 0) kb = k;
    }
  const bool can = (ka >= 0 && kb >= 0);
  std::vector<long long> A, B;
  if (can) {
    A.push_back(H.by_slot[(size_t) ka][0]);
    B.push_back(H.by_slot[(size_t) kb][0]);
  }
  run_step(H, A, "t1", 0);
  if (can) want_send_op(H, ka, RBDMK_LEAF_NEW, "t1", 0);
  const std::vector<long long> none;
  for (int s = 1; s <= 3; ++s) {
    run_step(H, none, "t1", s);
    if (can) {
      want_send_op(H, ka, RBDMK_LEAF_EMPTY, "t1", s);
      want_send_op(H, kb, RBDMK_LEAF_EMPTY, "t1", s);
    }
  }
  run_step(H, B, "t1", 4);
  if (can) {
    want_send_op(H, ka, RBDMK_LEAF_EMPTY, "t1", 4);
    want_send_op(H, kb, RBDMK_LEAF_NEW, "t1", 4);
    // ... and the cached layout on ka SURVIVED the three EMPTY steps, which is
    // the property that makes EMPTY cheap: refilling it costs no ids.
    if (H.tc.reduce_send_edge(ka).ids.size() != 1)
      fail("t1 rank%d: three EMPTY steps discarded edge ka's cached layout (%zu ids left)", me,
           H.tc.reduce_send_edge(ka).ids.size());
  }
  run_step(H, A, "t1", 5);
  if (can) want_send_op(H, ka, RBDMK_LEAF_SAME, "t1", 5);
  check_owned_sum(H, "t1", 5);
  if (me == 0) std::printf("    t1: nonempty -> EMPTY x3 -> NEW elsewhere -> SAME on refill\n");
}

// (2) an epoch rebuild that ADDS edges absent from the old universe: the first
//     envelope on every edge -- old and new alike -- must be NEW or EMPTY.
// (3) an epoch rebuild taken while an existing edge is EMPTY.
void case_t23(Harness &H)
{
  // Each case starts from a fresh channel: every edge back in DISCOVERY, so
  // the opcodes it asserts are the ones ITS transitions produced and not a
  // leftover of whichever case ran before it.
  H.reinit();
  std::vector<long long> all;
  for (const Leaf &L : H.region) all.push_back(L.id);
  run_step(H, all, "t23", 0);
  const size_t peers_before = H.sched.send_peers().size();

  // (3) leave one edge EMPTY across the transition: inject nothing at all.
  const std::vector<long long> none;
  run_step(H, none, "t23", 1);

  // The epoch transition. A 1.5-cell excursion is far past any face, so every
  // rank's coverage grows and the universe genuinely widens.
  double e[3];
  excursion_for_cells(H.G, 1.5, e);
  const long long ep0 = H.sched.epoch();
  const bool rebuilt = H.sched.set_excursion(e);
  if (!rebuilt) {
    if (me == 0) std::printf("    t23: SKIP -- a 1.5-cell excursion did not widen this geometry\n");
    return;
  }
  if (H.sched.epoch() == ep0) fail("t23: set_excursion rebuilt but did not bump the epoch");
  H.reinit();

  // Every edge is in DISCOVERY now. The first envelope must be NEW or EMPTY on
  // every one of them -- including the ones that existed before and had a
  // perfectly good layout a moment ago. Sending SAME there is exactly the bug
  // the DISCOVERY rule exists to make impossible, and it would address the
  // PREVIOUS epoch's layout.
  {
    long long disc = 0;
    for (int k = 0; k < H.nslot(); ++k) disc += H.tc.reduce_send_edge(k).valid ? 1 : 0;
    if (disc != 0)
      fail("t23 rank%d: %lld edges kept a valid layout across an epoch rebuild", me, disc);
  }
  std::vector<long long> all2;
  for (const Leaf &L : H.region) all2.push_back(L.id);
  run_step(H, all2, "t23", 2);
  for (int k = 0; k < H.nslot(); ++k) {
    const int op = H.tc.reduce_send_edge(k).op;
    if (op == RBDMK_LEAF_SAME)
      fail("t23 step2 rank%d: edge -> rank %d sent SAME as its first envelope of epoch %lld", me,
           H.sched.send_peers()[(size_t) k].rank, H.sched.epoch());
  }
  check_owned_sum(H, "t23", 2);
  run_step(H, all2, "t23", 3);
  check_owned_sum(H, "t23", 3);
  if (me == 0)
    std::printf("    t23: epoch %lld -> %lld, send peers %zu -> %zu, every first envelope NEW or "
                "EMPTY (case 3's edge was EMPTY across the transition)\n",
                ep0, H.sched.epoch(), peers_before, H.sched.send_peers().size());
}

// (4) A -> B activates while B -> A empties, in the SAME step. Achieved by
//     making the injection depend on rank parity: even ranks fill on even steps,
//     odd ranks on odd ones, so every mixed pair flips in opposite directions
//     simultaneously.
void case_t4(Harness &H)
{
  // Each case starts from a fresh channel: every edge back in DISCOVERY, so
  // the opcodes it asserts are the ones ITS transitions produced and not a
  // leftover of whichever case ran before it.
  H.reinit();
  std::vector<long long> all;
  for (const Leaf &L : H.region) all.push_back(L.id);
  const std::vector<long long> none;
  for (int s = 0; s < 4; ++s) {
    const bool on = ((s + me) % 2) == 0;
    run_step(H, on ? all : none, "t4", s);
    check_owned_sum(H, "t4", s);
  }
  if (me == 0) std::printf("    t4: opposite-parity activation/emptying on both directions\n");
}

// (5) a rank flips from all-send/no-recv to no-send/multi-recv. Step A: every
//     rank injects ONLY leaves owned by cart 0, so cart 0 receives from everyone
//     and sends nothing remote while everybody else sends and receives nothing.
//     Step B: every rank injects only leaves it owns itself, so the remote edge
//     traffic inverts. Both steps still exchange one envelope per edge.
void case_t5(Harness &H)
{
  // Each case starts from a fresh channel: every edge back in DISCOVERY, so
  // the opcodes it asserts are the ones ITS transitions produced and not a
  // leftover of whichever case ran before it.
  H.reinit();
  const int slot0 = H.sched.send_slot_of_cart(0);
  std::vector<long long> toz, mine;
  if (slot0 >= 0) toz = H.by_slot[(size_t) slot0];
  const int selfs = H.selfslot();
  if (selfs >= 0) mine = H.by_slot[(size_t) selfs];
  for (int s = 0; s < 4; ++s) {
    run_step(H, (s % 2 == 0) ? toz : mine, "t5", s);
    check_owned_sum(H, "t5", s);
  }
  if (me == 0)
    std::printf("    t5: all-send/no-recv <-> no-send/multi-recv flip, %d steps\n", 4);
}

// (6) persistent-MPI interplay -- Task 5 (O4).
//
// The plan's transition matrix lists a sixth row: run every case above with
// MPI_Send_init/Recv_init persistent requests active, so that the teardown and
// re-init on a layout change and on an epoch transition are exercised.
//
// UNFLAGGED BUILD: unchanged from before Task 5 -- O4 does not exist, and this
// prints the same placeholder it always has.
//
// -DRBDMK_TREE_PERSISTENT BUILD: there is nothing bespoke to drive. Every case
// above (case_steady .. case_t23) already calls H.reinit(), which calls
// tc.init() (and, in FUSED mode, trans.init()) -- and under the flag THAT is
// exactly the teardown-before-reallocation / re-init-after sequence the row
// asks for, exercised across all five transitions AND across case_t23's
// genuine epoch rebuild, with no special-cased persistent path in the test.
// What row 6 adds is the CHECK: that not one MPI_Recv_init this harness's
// transport(s) ever issued went unfreed. check_t6_persistent() forces a final
// free_persistent() (the teardown init() would otherwise defer to the NEXT
// call) and asserts persistent_init_count() == persistent_free_count()
// exactly -- "a counter suffices" is the brief's own words, and this is that
// counter, checked rather than assumed.
#ifdef RBDMK_TREE_PERSISTENT
long long g_t6_init = 0, g_t6_free = 0;    // aggregated across every harness, for the summary line

void check_t6_persistent(Harness &H)
{
  RbdmkLeafTransport *tr1 = H.tc.transport();
  const long long i1_before = tr1->persistent_init_count();
  tr1->free_persistent();
  if (tr1->persistent_init_count() != tr1->persistent_free_count())
    fail("t6 rank%d: persistent request LEAK on the FP64 channel's transport (mode=%s) -- %lld "
         "init'd, %lld freed after the final teardown",
         me, mode_name(H.mode), tr1->persistent_init_count(), tr1->persistent_free_count());
  g_t6_init += i1_before;
  g_t6_free += tr1->persistent_free_count();

  // SEPARATE is the only mode with a SECOND, independent transport (tc2's
  // own_); FUSED's tc2 shares tc's transport and would double-count if checked
  // again here.
  if (H.mode == MODE_SEPARATE) {
    RbdmkLeafTransport *tr2 = H.tc2.transport();
    const long long i2_before = tr2->persistent_init_count();
    tr2->free_persistent();
    if (tr2->persistent_init_count() != tr2->persistent_free_count())
      fail("t6 rank%d: persistent request LEAK on the FP32 channel's transport -- %lld init'd, "
           "%lld freed after the final teardown",
           me, tr2->persistent_init_count(), tr2->persistent_free_count());
    g_t6_init += i2_before;
    g_t6_free += tr2->persistent_free_count();
  }
}
#else
void case_t6_placeholder()
{
  if (me == 0)
    std::printf("    t6: PLACEHOLDER -- persistent-MPI (O4) teardown/re-init across every "
                "transition above. Task 5 wires it by re-running this file's cases under "
                "-DRBDMK_TREE_PERSISTENT; there is no persistent path to exercise yet.\n");
}
#endif

// ===========================================================================
// O3: FUSED vs SEPARATE, BITWISE
// ===========================================================================
//
// THE CENTRAL CLAIM OF THE FUSION, stated as a test rather than as an argument:
// putting both channels' payloads in one envelope changes WHICH MESSAGE a block
// arrives in and nothing else. Routing is exact and the accumulation order is
// the same (edges in ascending slot order, blocks in the cached order), so every
// delivered value must be BITWISE identical -- for the FP32 channel too, where
// a reassociation would show up immediately.
//
// The comparison is run over a sequence of steps that includes membership
// CHANGES, not just a steady state: the interesting divergence would be an edge
// that goes NEW in one mode and SAME in the other, which only a change step can
// produce.
//
// It is a real A/B: the SEPARATE side runs two independent transports, i.e. the
// Task 3 protocol twice, which is exactly the code this task is asking to
// replace.
struct Snap {
  std::vector<long long> ids;
  std::vector<double> d;    // FP64 channel blocks, in id order
  std::vector<float> f;     // FP32 channel blocks, in id order
  bool operator!=(const Snap &o) const { return ids != o.ids || d != o.d || f != o.f; }
};

// Serialize both channels' incoming fields plus both owned fields, in ASCENDING
// ID order so the snapshot does not depend on activation order (which is a
// property of the harness, not of the protocol).
void snapshot(Harness &H, Snap &S)
{
  const int wsc = (int) (2 * H.width), wsc2 = (int) (2 * H.width2);
  S.ids.assign(H.incoming.occupied().begin(), H.incoming.occupied().end());
  std::sort(S.ids.begin(), S.ids.end());
  S.d.clear();
  S.f.clear();
  for (long long id : S.ids) {
    const Chan *b = reinterpret_cast<const Chan *>(H.incoming.find(id, 0));
    for (int j = 0; j < wsc; ++j) S.d.push_back(b[j]);
    const Chan2 *b2 = reinterpret_cast<const Chan2 *>(H.incoming2.find(id, 0));
    if (!b2) {
      S.f.push_back(0.0f);
      continue;
    }
    for (int j = 0; j < wsc2; ++j) S.f.push_back(b2[j]);
  }
  // ... and the OWNER side, which the scatter does not re-derive: a fused
  // reduce that summed in a different order would show here and nowhere else.
  std::vector<long long> oid(H.tc.owned_leaves().occupied().begin(),
                             H.tc.owned_leaves().occupied().end());
  std::sort(oid.begin(), oid.end());
  for (long long id : oid) {
    S.ids.push_back(-1 - id);    // tagged so the two populations cannot alias
    const Chan *b = reinterpret_cast<const Chan *>(H.tc.owned_leaves().find(id, 0));
    for (int j = 0; j < wsc; ++j) S.d.push_back(b[j]);
    const Chan2 *b2 = reinterpret_cast<const Chan2 *>(H.tc2.owned_leaves().find(id, 0));
    if (!b2) {
      S.f.push_back(0.0f);
      continue;
    }
    for (int j = 0; j < wsc2; ++j) S.f.push_back(b2[j]);
  }
}

// The membership sequence both modes replay: full, drop half, empty, refill,
// full again. Deterministic and identical on both sides by construction.
std::vector<long long> bitwise_touch(const Harness &H, int step)
{
  std::vector<long long> t;
  switch (step) {
    case 0:
    case 4:
      for (const Leaf &L : H.region) t.push_back(L.id);
      break;
    case 1:
      for (size_t i = 0; i < H.region.size(); i += 2) t.push_back(H.region[i].id);
      break;
    case 2: break;    // empty: every edge EMPTY
    case 3:
      for (size_t i = 1; i < H.region.size(); i += 2) t.push_back(H.region[i].id);
      break;
    default: break;
  }
  return t;
}

void case_fused_bitwise(const int nroot[3], int nlev, const int pg[3])
{
  const int kSteps = 5;
  std::vector<Snap> sep((size_t) kSteps), fus((size_t) kSteps);
  {
    Harness H;
    H.build(nroot, nlev, pg, 2, MODE_SEPARATE);
    for (int s = 0; s < kSteps; ++s) {
      run_step(H, bitwise_touch(H, s), "bitwise/separate", s);
      snapshot(H, sep[(size_t) s]);
    }
  }
  {
    Harness H;
    H.build(nroot, nlev, pg, 2, MODE_FUSED);
    for (int s = 0; s < kSteps; ++s) {
      run_step(H, bitwise_touch(H, s), "bitwise/fused", s);
      snapshot(H, fus[(size_t) s]);
    }
  }
  int bad = 0;
  for (int s = 0; s < kSteps; ++s)
    if (sep[(size_t) s] != fus[(size_t) s]) ++bad;
  if (bad)
    fail("bitwise rank%d: %d of %d steps differ between the SEPARATE and FUSED transports -- "
         "fusion must change which message a block rides in and nothing else",
         me, bad, kSteps);
  // ... and the message count must actually have HALVED, which is the point.
  // Counted globally over the whole sequence, from the transports themselves.
  {
    Harness A, B;
    A.build(nroot, nlev, pg, 2, MODE_SEPARATE);
    B.build(nroot, nlev, pg, 2, MODE_FUSED);
    long long ma = 0, mb = 0;
    for (int s = 0; s < kSteps; ++s) {
      run_step(A, bitwise_touch(A, s), "bitwise/countA", s);
      run_step(B, bitwise_touch(B, s), "bitwise/countB", s);
      // SEPARATE runs two transports: the FP64 one is A.TR(), the FP32 one is
      // A.tc2's. Both are counted, because both are on the wire.
      ma += A.TR().phase(true).msgs + A.TR().phase(false).msgs +
          A.tc2.transport()->phase(true).msgs + A.tc2.transport()->phase(false).msgs;
      mb += B.TR().phase(true).msgs + B.TR().phase(false).msgs;
    }
    long long g[2] = {ma, mb}, gt[2];
    MPI_Allreduce(g, gt, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0 && gt[0] == 0) {
      // np == 1: everything is self-delivered and nothing touches the wire, so
      // there is no ratio to assert. Said out loud rather than passing silently.
      std::printf("    bitwise: %d steps identical to the bit; no wire traffic at this np\n",
                  kSteps);
    } else if (me == 0) {
      if (gt[1] * 2 != gt[0])
        fail("bitwise: fusing two channels sent %lld leaf messages against %lld separate -- the "
             "fused count must be EXACTLY half, since the topology is identical and every edge "
             "sends one envelope per phase either way",
             gt[1], gt[0]);
      else
        std::printf("    bitwise: %d steps identical to the bit, leaf messages %lld -> %lld "
                    "(exactly 2.00x)\n",
                    kSteps, gt[0], gt[1]);
    }
  }
}

// ===========================================================================
// Driver
// ===========================================================================

void run_all(const int nroot[3], int nlev, const int pg[3], const char *gridtag, Mode mode)
{
  Harness H;
  H.build(nroot, nlev, pg, 2, mode);
  if (me == 0) {
    std::printf("  --- leaf grid %dx%dx%d (nlev %d)  pg=%s  channels=%s  ---\n",
                H.G.ncell(H.lv, 0), H.G.ncell(H.lv, 1), H.G.ncell(H.lv, 2), nlev, gridtag,
                mode_name(mode));
    std::fflush(stdout);
  }
  case_steady(H);
  case_crossing(H);
  case_periodic(H);
  case_t1(H);
  case_t4(H);
  case_t5(H);
  case_t23(H);    // last: it changes the epoch
#ifdef RBDMK_TREE_PERSISTENT
  check_t6_persistent(H);    // row 6: no persistent-request leak across any of the above
#endif
}

}    // namespace

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  // --node [tree-comm-opt Task 4]: run the ENTIRE gate with `tree_scatter node`.
  // The fake-node count is set before the map is built, exactly as production
  // does it (RbdmkNodeMap reads the env in init()), and clamps to nprocs.
  for (int a = 1; a < argc; ++a)
    if (std::strcmp(argv[a], "--node") == 0) node_mode = true;
  // ON THE HEAP AND DELETED EXPLICITLY BEFORE MPI_Finalize(), not a stack object
  // in main(): RbdmkNodeMap and RbdmkNodeRelay both free MPI communicators in
  // their destructors, and a stack object declared here is destroyed AFTER
  // MPI_Finalize() -- "The MPI_Comm_free() function was called after
  // MPI_FINALIZE was invoked. This is disallowed by the MPI standard." That is
  // exactly what the first version of this did, and the lesson is the one worth
  // recording: the gate's own PASSED line printed first, so grepping for PASSED
  // said green while the EXIT CODE said 1. run_tree_tests.sh checks the exit
  // code, which is how it was caught.
  RbdmkNodeMap *nm_storage = nullptr;
  if (node_mode) {
    if (nprocs < 2) {
      if (me == 0)
        std::printf("=== test_treeleaf --node (np=%d): SKIPPED, node mode needs nprocs>=2 ===\n",
                    nprocs);
      delete nm_storage;
      node_map = nullptr;
      MPI_Finalize();
      return 0;
    }
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%d", node_fakes < nprocs ? node_fakes : nprocs);
    setenv("RBDMK_TREE_FAKE_NODES", buf, 1);
    setenv("RBDMK_TREE_FAKE_LAYOUT", "block", 1);
    nm_storage = new RbdmkNodeMap();
    nm_storage->init(MPI_COMM_WORLD);
    node_map = nm_storage;
  }

  if (me == 0) {
    std::printf("=== test_treeleaf (np=%d) -- O2 envelope-per-edge protocol%s ===\n", nprocs,
                node_mode ? ", tree_scatter NODE over 2 fake nodes" : "");
#ifdef RBDMK_TREE_ALLOC_AUDIT
    std::printf("    build: RBDMK_TREE_ALLOC_AUDIT (fast-path layout/buffer allocations abort)\n");
#endif
#ifdef RBDMK_TREE_MIRROR_GATE
    std::printf("    build: RBDMK_TREE_MIRROR_GATE (consumers==producers checked every step)\n");
#endif
#ifdef RBDMK_TREE_PERSISTENT
    std::printf("    build: RBDMK_TREE_PERSISTENT (O4 experiment -- persistent recv requests)\n");
#endif
    std::fflush(stdout);
  }

  const std::vector<int> gf = factorizations(nprocs);
  const int nroot1[3] = {4, 4, 4};
  const int nroot2[3] = {5, 3, 2};    // misaligned, non-cubic: no axis divides np in general
  for (size_t g = 0; g + 2 < gf.size(); g += 3) {
    const int pg[3] = {gf[g], gf[g + 1], gf[g + 2]};
    char tag[32];
    std::snprintf(tag, sizeof(tag), "%dx%dx%d", pg[0], pg[1], pg[2]);
    // The WHOLE case matrix runs twice: once single-channel (the Task 3
    // protocol, so every pre-O3 assertion still gates the code it was written
    // for) and once through the O3 FUSED packet with an FP32 and an FP64
    // channel sharing one envelope per edge.
    run_all(nroot1, 1, pg, tag, MODE_SINGLE);
    run_all(nroot2, 2, pg, tag, MODE_SINGLE);
    run_all(nroot1, 1, pg, tag, MODE_FUSED);
    run_all(nroot2, 2, pg, tag, MODE_FUSED);
    case_fused_bitwise(nroot1, 1, pg);
    case_fused_bitwise(nroot2, 2, pg);
  }
#ifdef RBDMK_TREE_PERSISTENT
  {
    long long lo[2] = {g_t6_init, g_t6_free}, hi[2];
    MPI_Allreduce(lo, hi, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0)
      std::printf("    t6: persistent-MPI (O4) teardown/re-init exercised inline by every case's "
                  "H.reinit() above (including case_t23's epoch rebuild) -- %lld requests init'd, "
                  "%lld freed across every harness in this run, no leak\n",
                  hi[0], hi[1]);
  }
#else
  case_t6_placeholder();
#endif

  int tot = 0;
  MPI_Allreduce(&failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0)
    std::printf("\n%s (np=%d, %d failure%s)\n", tot ? "FAILED" : "PASSED", nprocs, tot,
                tot == 1 ? "" : "s");
  // Communicators before finalize -- see nm_storage's note above.
  delete nm_storage;
  node_map = nullptr;
  MPI_Finalize();
  return tot ? 1 : 0;
}
