#include "rbdmk_tree_comm.h"

#include "rbdmk_nodemap.h"
#include "rbdmk_noderelay.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace LAMMPS_NS {

namespace {

// The wire type of a channel is T itself -- never widened, never narrowed. The
// legacy -DRBDMK_WIRE_FP64 knob is about the HALO backend's wire and has no
// meaning in this file.
template <class T> MPI_Datatype wire_dt();
template <> MPI_Datatype wire_dt<float>() { return MPI_FLOAT; }
template <> MPI_Datatype wire_dt<double>() { return MPI_DOUBLE; }

// ===========================================================================
// THE TREE STAGES' PROGRESS WATCHDOG [C3, tree-comm-opt Task 6]
// ===========================================================================
// In production this IS MPI_Waitall -- one call, no polling, nothing added to the
// hot path (the `#else` branch below is textually the statement it replaced).
//
// Under -DRBDMK_TREE_WATCHDOG it becomes an MPI_Testall poll with a wall
// deadline and then a NAMED MPI_Abort. That exists for one reason: the natural
// failure shape of a participation bug in a two-sided, epoch-static stage
// schedule is a HANG -- a receive posted for a message the peer decided not to
// send -- and the Global Constraints' fail-first rule requires such a RED to FAIL
// FAST with a signature instead of being killed by a shell timeout with nothing
// to attribute it to. RED-TREECOMM (a valid tree owner that stops participating)
// is exactly that shape, and this is its detector.
//
// The deadline is RBDMK_TREE_WATCHDOG_S seconds (default 15), read once. It is
// deliberately NOT collective and NOT agreed across ranks: it is a local
// liveness bound, and a rank that trips it aborts the job for everyone.
inline void tree_wait_all(std::vector<MPI_Request> &reqs, const char *what, int myrank)
{
  if (reqs.empty()) return;
#ifdef RBDMK_TREE_WATCHDOG
  static double deadline_s = -1.0;
  if (deadline_s < 0.0) {
    const char *e = std::getenv("RBDMK_TREE_WATCHDOG_S");
    deadline_s = (e && e[0] != '\0') ? std::atof(e) : 15.0;
    if (deadline_s <= 0.0) deadline_s = 15.0;
  }
  const double t0 = MPI_Wtime();
  for (;;) {
    int done = 0;
    MPI_Testall((int) reqs.size(), reqs.data(), &done, MPI_STATUSES_IGNORE);
    if (done) return;
    if (MPI_Wtime() - t0 > deadline_s) {
      std::fprintf(stderr,
                   "RBDMK TREE WATCHDOG (rank %d): %s did not complete within %.1f s with %d "
                   "outstanding request(s). A tree stage's receive graph is EPOCH-STATIC and "
                   "two-sided, so a wait that cannot finish means a peer that owes a message "
                   "stopped participating -- which is the D8 participation failure this watchdog "
                   "exists to turn into a fast, named abort.\n",
                   myrank, what, deadline_s, (int) reqs.size());
      std::fflush(stderr);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
#else
  (void) what;
  (void) myrank;
  MPI_Waitall((int) reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
#endif
}

// Distinct tag base from the legacy halo (which uses 0x5B00-0x5D00), so a
// mis-scheduled message cannot be silently absorbed by the other backend during
// the transition when both may be linked into one binary.
const int TAG_CNT = 0x7E00;
const int TAG_ID = 0x7E40;
const int TAG_VAL = 0x7E80;
// One tag per parent level. The levels are separated by MPI_Waitall so a single
// tag would already be safe; distinct tags make a mis-levelled message an
// unmatched one instead of a silently absorbed one. TAG_UP_MAX bounds the tree
// depth this scheme can carry and is checked, not assumed.
const int TAG_UP = 0x7F00;
const int TAG_UP_MAX = 0x40;
// One tag per level for the lateral exchange. 0x7F40-0x7F7F, clear of the leaf
// reduction's three tags, of the upward range 0x7F00-0x7F3F, and of the legacy
// halo's 0x5B00-0x5D00. Bound-checked in init(), not assumed.
const int TAG_LAT = 0x7F40;
const int TAG_LAT_MAX = 0x40;
// One tag per PARENT level for the downward exchange, 0x7F80-0x7FBF, and three
// fixed tags for the mirrored leaf scatter, 0x7FC0-0x7FC2. Both ranges are clear
// of the leaf reduction's 0x7E00/0x7E40/0x7E80, of the upward 0x7F00-0x7F3F, of
// the lateral 0x7F40-0x7F7F, and of the legacy halo's 0x5B00-0x5D00. The depth
// bound is checked in init(), not assumed.
const int TAG_DOWN = 0x7F80;
const int TAG_DOWN_MAX = 0x40;
const int TAG_SC_CNT = 0x7FC0;
const int TAG_SC_ID = 0x7FC1;
const int TAG_SC_VAL = 0x7FC2;
// MPI guarantees MPI_TAG_UB >= 32767 (== 0x7FFF; some implementations offer
// more, but nothing above this is portable). Everything above must fit
// under it or the tags are not portable -- a compile-time fact, so it is a
// compile-time check. [C5] This is the chain's ONE 0x7FFF-class bound --
// the D13 chain below does not re-assert it a second time under the
// 0x7FFF spelling of the same literal.
static_assert(TAG_SC_VAL <= 32767, "rbdmk tree comm tag space exceeds the guaranteed MPI_TAG_UB");
// D13 -- THE FULL ADJACENT-PAIR CHAIN. Before this task only downward->scatter
// and the final 32767-class bound above existed; the leaf reduction's own
// three fixed tags (CNT/ID/VAL) and the scatter's own three (SC_CNT/SC_ID/
// SC_VAL) were laid out by inspection and never checked against their
// neighbours. Every adjacent pair in the wire order
//   CNT < ID < VAL < UP(+MAX) <= LAT(+MAX) <= DOWN(+MAX) <= SC_CNT < SC_ID < SC_VAL (<= 32767 above)
// is now asserted, so widening any range, or reordering the fixed tags, fails
// this wall at compile time instead of aliasing one stage's traffic onto
// another's at run time. [C5] `VAL < UP`, strictly: TAG_VAL is a SINGLE tag,
// not a range end like TAG_UP/TAG_LAT/TAG_DOWN are (those use `<=` against
// the NEXT range's start because a range end and the next range's start
// legitimately coincide -- `[UP, UP+MAX) ends exactly where LAT begins` is
// the no-gap, no-overlap property `<=` states); `VAL <= UP` would instead
// PERMIT TAG_VAL to alias the upward range's first tag, which is exactly
// the collision this chain exists to make impossible. The chain does NOT
// reserve anything for the node relay (D4/D13/R2): the relay's Stage-T
// traffic runs on a DUPLICATED communicator (its own private tag context),
// so it needs no slice of this world tag space at all -- that reservation
// belongs to the task that builds the relay, not to this chain.
static_assert(TAG_CNT < TAG_ID, "leaf-reduce CNT/ID tags out of order");
static_assert(TAG_ID < TAG_VAL, "leaf-reduce ID/VAL tags out of order");
static_assert(TAG_VAL < TAG_UP, "leaf-reduce VAL tag aliases the upward range's first tag");
static_assert(TAG_UP + TAG_UP_MAX <= TAG_LAT, "upward tag range overlaps the lateral's");
static_assert(TAG_LAT + TAG_LAT_MAX <= TAG_DOWN, "lateral tag range overlaps the downward's");
static_assert(TAG_DOWN + TAG_DOWN_MAX <= TAG_SC_CNT, "downward tag range overlaps the scatter's");
static_assert(TAG_SC_CNT < TAG_SC_ID, "leaf-scatter CNT/ID tags out of order");
static_assert(TAG_SC_ID < TAG_SC_VAL, "leaf-scatter ID/VAL tags out of order");

// The 27-point stencil, the periodic wrap, and the twist row index. All three are
// the downward-pass demo's (test/rbdmk/upward/downward_core.h:34-55) verbatim,
// and the twist row index is byte-for-byte RbdmkNear::twist_factors' own
// sh = ((n0+1)*3 + (n1+1))*3 + (n2+1). The derivation of WHICH shift belongs to
// which wrapped colleague is in rbdmk_tree_comm.h's lateral section.
const int LAT_STENCIL = 27;
const int LAT_IDENTITY_SH = 13;    // sh(0,0,0); tw row 13 is never applied

inline void lat_offset(int s, int d[3])
{
  d[2] = s % 3 - 1;
  d[1] = (s / 3) % 3 - 1;
  d[0] = s / 9 - 1;
}
inline int lat_sh(int s0, int s1, int s2) { return ((s0 + 1) * 3 + (s1 + 1)) * 3 + (s2 + 1); }

// Wrap an unwrapped level-l cell index into [0,n) and report the periodic image
// shift: u = w + shift*n with w in [0,n) and shift in {-1,0,1} (u is in [-1,n]
// because the offset is in {-1,0,1} and A is in [0,n) -- which is why 27 twist
// rows suffice). n == 1 and n == 2 are the interesting cases: there several
// offsets share a w and are told apart ONLY by the shift.
inline int lat_wrap(int u, int n, int &shift)
{
  int w = u % n;
  if (w < 0) w += n;
  shift = (u - w) / n;
  return w;
}

// Lexicographic node order over a box: x outermost, z innermost. SENDER AND
// RECEIVER BOTH USE THIS AND NOTHING ELSE -- the two derive the same box from the
// ownership rule and then walk it in this order, which is what makes the wire
// format agree with no metadata exchanged. Identical to the upward-pass demo's
// for_box, deliberately: the demo's proven schedule is the reference for this
// one, and a different traversal would make the two incomparable.
template <class F> inline void for_box(const RbdmkTreeBox &b, F f)
{
  for (int i = b.a[0].lo; i < b.a[0].hi; ++i)
    for (int j = b.a[1].lo; j < b.a[1].hi; ++j)
      for (int k = b.a[2].lo; k < b.a[2].hi; ++k) f(i, j, k);
}

// ---------------------------------------------------------------------------
// D11 -- locality classification, shared by every phase's send/recv sites.
// ---------------------------------------------------------------------------
//
// EVERYTHING here is gated on `stats_on`, not just on `nm` being non-null --
// unlike the plain msgs/bytes counters, these array lookups (node_of/
// socket_of, plus the branches they feed) are new instructions on every
// send/recv site in all five phases, and a paired stats-off timing check
// (Task 1's overhead gate) measured a small but real, consistently-signed
// slowdown at np=8 when this ran unconditionally on `nm` alone -- gating on
// `stats_on` restored it to noise. `nm` is wired in unconditionally in
// production (RBDMK::init_tree_channels()), so without this gate the hot
// path would pay for classification on every step whether or not anyone
// ever reads the result.
//
// `count_locality` defaults to true at every call site; exactly ONE site
// (the leaf-reduce send loop, RbdmkLeafTransport::reduce()) can pass false
// under -DRBDMK_RED_LOCALITY_SUM, which is the ACCOUNTING GATE's fail-first
// control: a site that stops classifying (an omission -- the real-world
// failure mode this gate exists to catch, e.g. a future send site added
// without wiring in D11) leaves `ph.msgs` incremented as always but its
// locality buckets untouched, so msgs_local+msgs_intra+msgs_inter < msgs and
// RbdmkTreePhase::check_locality_accounting() must abort. (The RED is only
// meaningful with stats on, which is how test_treenode.cpp's RED case
// drives it.)
inline void classify_send(RbdmkTreePhase &ph, const RbdmkNodeMap *nm, int myrank, int peer_rank,
                          long long bytes, bool stats_on, bool count_locality = true,
                          RbdmkNodePairMatrix *mat = nullptr)
{
  if (!nm || !stats_on) return;
  const int peernode = nm->node_of(peer_rank);
  if (count_locality) {
    if (myrank == peer_rank) {
      ++ph.msgs_local;
      ph.bytes_local += bytes;
    } else if (nm->node_of(myrank) == peernode) {
      ++ph.msgs_intra;
      ph.bytes_intra += bytes;
      // [C9] An unknown socket (-1, either endpoint) is its OWN bucket,
      // never folded into on-socket OR off-socket -- see the field's doc.
      const int mysock = nm->socket_of(myrank), peersock = nm->socket_of(peer_rank);
      if (mysock < 0 || peersock < 0) {
        ++ph.msgs_intra_socket_unknown;
        ph.bytes_intra_socket_unknown += bytes;
      } else if (mysock != peersock) {
        ++ph.msgs_intra_offsocket;
        ph.bytes_intra_offsocket += bytes;
      }
    } else {
      ++ph.msgs_inter;
      ph.bytes_inter += bytes;
      // D14/[C22]: the node-pair SEND matrix, VERBOSE-only, fed from the
      // SAME branch (and the same `count_locality` guard) as bytes_inter/
      // msgs_inter just above, so its row sums equal those fields' run
      // totals by construction -- see RbdmkNodePairMatrix's header doc.
      if (mat) mat->add_send(peernode, bytes);
    }
  }
  // stats_on is already asserted true by the early return above; the
  // classification counters and this bookkeeping share one guard.
  ph.size_hist_send[bytes]++;
  ph.peers_send_seen.emplace_back(peer_rank, peernode);
}

inline void classify_recv(RbdmkTreePhase &ph, const RbdmkNodeMap *nm, int myrank, int peer_rank,
                          long long bytes, bool stats_on, RbdmkNodePairMatrix *mat = nullptr)
{
  if (!nm || !stats_on) return;
  const int peernode = nm->node_of(peer_rank);
  if (myrank == peer_rank) {
    ++ph.msgs_local_recv;
    ph.bytes_local_recv += bytes;
  } else if (nm->node_of(myrank) == peernode) {
    ++ph.msgs_intra_recv;
    ph.bytes_intra_recv += bytes;
    const int mysock = nm->socket_of(myrank), peersock = nm->socket_of(peer_rank);
    if (mysock < 0 || peersock < 0) {
      ++ph.msgs_intra_socket_unknown_recv;
      ph.bytes_intra_socket_unknown_recv += bytes;
    } else if (mysock != peersock) {
      ++ph.msgs_intra_offsocket_recv;
      ph.bytes_intra_offsocket_recv += bytes;
    }
  } else {
    ++ph.msgs_inter_recv;
    ph.bytes_inter_recv += bytes;
    // D14/[C22]: the node-pair RECV matrix, the [C22] "column twin" of the
    // send matrix above -- see RbdmkNodePairMatrix's header doc for the
    // conservation this must satisfy.
#ifdef RBDMK_RED_MATRIX_SUM
    // RED [C22]: this ONE accumulation is disabled, everywhere, while
    // msgs_inter_recv/bytes_inter_recv (and the send-side matrix) continue
    // normally -- the matrix's own row/column-twin check must fail.
    (void) mat;
#else
    if (mat) mat->add_recv(peernode, bytes);
#endif
  }
  ph.size_hist_recv[bytes]++;
  ph.peers_recv_seen.emplace_back(peer_rank, peernode);
}

// The up/lat/down locality-split EDGE counts: a plain split of the existing
// edges_remote population (schedule-derived peer blocks, at most 26 of them
// for lateral and 8 for up/down) by whether the remote endpoint shares this
// rank's node. Gated on `stats_on` for the same reason classify_send/recv
// are -- see their doc comment; the paired timing check is what found this,
// not a-priori reasoning about cost.
// [F2] `count_locality` defaults to true; the upward recv site (the only
// call site under -DRBDMK_RED_LOCALITY_SUM_EDGES) can pass false, which is
// a SIBLING RED to -DRBDMK_RED_LOCALITY_SUM (that one breaks msgs/bytes
// classification; this one breaks edges classification ALONE, leaving
// msgs/bytes/msgs_recv/bytes_recv correct) -- otherwise the msgs check
// inside check_locality_accounting() would abort first and the edges-
// specific assertion this function's own doc comment added would never
// actually be exercised.
inline void classify_edges_remote(RbdmkTreePhase &ph, const RbdmkNodeMap *nm, bool stats_on,
                                  int myrank, int peer_rank, long long count,
                                  bool count_locality = true)
{
  if (!nm || !stats_on || !count_locality) return;
  if (nm->node_of(myrank) == nm->node_of(peer_rank)) ph.edges_intra += count;
  else ph.edges_inter += count;
}

// D11/[C2]: the exact per-message size distribution, and its ONE percentile
// implementation -- print_phase() (per-rank) and print_reduced()'s merged,
// cross-rank version (via merged_size_stats(), below) both call
// size_stats_from_map(); there is deliberately no second copy of this
// arithmetic anywhere in this file.
//
// PERCENTILE CONVENTION, NAMED EXPLICITLY SO "EXACT" MEANS SOMETHING
// PRECISE: nearest-rank with ROUND-UP indexing -- for a target fraction f
// (0.5 for the median, 0.90, 0.99), the reported value is the smallest
// size s such that the cumulative count up to and including s is >=
// ceil(f * n). This is the LOWER of the two order statistics conventions
// when n is even and f = 0.5 (e.g. n=4: the 2nd of the 4 sorted values, not
// an average of the 2nd and 3rd) -- a real, deterministic choice, not an
// approximation: every reported number is a SIZE THAT ACTUALLY OCCURRED
// in the map, never an interpolated value between two of them.
struct SizeStats {
  long long n = 0, mn = 0, med = 0, p90 = 0, p99 = 0, mx = 0;
  double mean = 0.0;
};
inline SizeStats size_stats_from_map(const std::map<long long, long long> &m)
{
  SizeStats s;
  for (const auto &kv : m) s.n += kv.second;
  if (s.n == 0) return s;
  s.mn = m.begin()->first;
  s.mx = m.rbegin()->first;
  s.med = s.mn;
  s.p90 = s.mx;
  s.p99 = s.mx;
  double sum = 0.0;
  long long cum = 0;
  bool hm = false, h90 = false, h99 = false;
  for (const auto &kv : m) {
    cum += kv.second;
    sum += (double) kv.first * (double) kv.second;
    if (!hm && cum >= (s.n + 1) / 2) { s.med = kv.first; hm = true; }
    if (!h90 && cum >= (s.n * 90 + 99) / 100) { s.p90 = kv.first; h90 = true; }
    if (!h99 && cum >= (s.n * 99 + 99) / 100) { s.p99 = kv.first; h99 = true; }
  }
  s.mean = sum / (double) s.n;
  return s;
}

}    // namespace

RbdmkFanoutCensus rbdmk_fanout_census(const std::vector<std::tuple<int, long long, int>> &edges)
{
  // key: (level, box id) -> set of distinct destination/source node ids.
  // One entry per DISTINCT (level,id) -- see this function's header-doc for
  // why the level is part of the key and cannot be dropped [F1].
  std::map<std::pair<int, long long>, std::set<int>> by_box;
  for (const auto &e : edges) by_box[{std::get<0>(e), std::get<1>(e)}].insert(std::get<2>(e));
  RbdmkFanoutCensus c;
  c.pairs = (long long) edges.size();
  for (const auto &kv : by_box) {
    c.distinct_pairs += (long long) kv.second.size();
    if (kv.second.size() > 1) ++c.blocks_multi;
  }
  return c;
}

long long rbdmk_fanout_census_buggy_levelblind(
    const std::vector<std::tuple<int, long long, int>> &edges)
{
  std::map<long long, std::set<int>> by_id;    // NO level in the key -- the bug, on purpose
  for (const auto &e : edges) by_id[std::get<1>(e)].insert(std::get<2>(e));
  long long total = 0;
  for (const auto &kv : by_id) total += (long long) kv.second.size();
  return total;
}

// ===========================================================================
// D15 -- the lateral timeline's two environment knobs
// ===========================================================================
// Both read ONCE into a function-local static, the pattern every other env
// read in this file uses: a value that changed under a running job would make
// different steps of the same run mean different things.
RbdmkLatWaitMode rbdmk_lat_wait_mode()
{
  static int cached = -1;
  if (cached < 0) {
    const char *e = std::getenv("RBDMK_TREE_LAT_TIMELINE");
    // Unset, empty, "0" -> OFF, which takes the SHIPPING tree_wait_all() path
    // and records nothing. That is what makes an OFF/ON A/B a paired
    // measurement inside ONE binary and ONE allocation -- which all-in-one
    // 19.6 requires, since a single absolute quoted across allocations can be
    // off by more than 2x on Kspace while paired ratios stay sound.
    if (!e || e[0] == '\0' || (e[0] == '0' && e[1] == '\0'))
      cached = RBDMK_LAT_WAIT_OFF;
    else if (e[0] == '2' && e[1] == '\0')
      cached = RBDMK_LAT_WAIT_TESTSPIN;
    else
      cached = RBDMK_LAT_WAIT_WAITSOME;
  }
  return (RbdmkLatWaitMode) cached;
}
long long rbdmk_lat_timeline_max()
{
  static long long cached = -1;
  if (cached < 0) {
    const char *e = std::getenv("RBDMK_TREE_LAT_TIMELINE_MAX");
    if (!e || e[0] == '\0') {
      cached = 4096;
    } else {
      // REFUSED, not coerced. std::atoll("all") is 0, which retained NOTHING
      // and then reported it as "DROPPED past ... 0" -- an operator typo
      // becoming a silently empty measurement.
      char *end = nullptr;
      const long long v = std::strtoll(e, &end, 10);
      if (end == e || *end != '\0' || v < 0) {
        // A free function, so no member die() here -- same shape as the aborts
        // in this file's other file-scope helpers.
        std::fprintf(stderr,
                     "RBDMK FATAL: RBDMK_TREE_LAT_TIMELINE_MAX='%s' is not a non-negative "
                     "integer. A value that is not one would silently retain zero records and "
                     "then report that as a full run.\n",
                     e);
        std::fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
      cached = v;
    }
  }
  return cached;
}
bool rbdmk_lat_peer_on()
{
  static int cached = -1;
  if (cached < 0) {
    const char *e = std::getenv("RBDMK_TREE_LAT_PEER_CSV");
    cached = (e && e[0] != '\0') ? 1 : 0;
  }
  return cached != 0;
}
long long rbdmk_lat_peer_max()
{
  static long long cached = -1;
  if (cached < 0) {
    const char *e = std::getenv("RBDMK_TREE_LAT_PEER_MAX");
    if (!e || e[0] == '\0') {
      cached = 65536;
    } else {
      // REFUSED, not coerced -- identical reasoning to
      // RBDMK_TREE_LAT_TIMELINE_MAX above. A typo that parses as 0 retains
      // nothing and then reports the emptiness as if it were the run.
      char *end = nullptr;
      const long long v = std::strtoll(e, &end, 10);
      if (end == e || *end != '\0' || v < 0) {
        std::fprintf(stderr,
                     "RBDMK FATAL: RBDMK_TREE_LAT_PEER_MAX='%s' is not a non-negative "
                     "integer. A value that is not one would silently retain zero per-peer "
                     "rows and then report that as a full run.\n",
                     e);
        std::fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
      cached = v;
    }
  }
  return cached;
}

// ===========================================================================
// D14 -- clock calibration
// ===========================================================================
// PROTOCOL. 5 reps, ONE whole-communicator MPI_Barrier per rep -- EVERY rank
// calls MPI_Barrier(comm) exactly NREPS times, in the same relative order;
// this is load-bearing, not a style choice [see the FATAL BUG note below].
// Inside one rep's barrier window, rank 0 walks every other rank r
// SEQUENTIALLY with a plain point-to-point ping-pong (no further
// collective): timestamps t_send, sends it to r; r receives, timestamps
// t_r, sends t_r back; rank 0 timestamps t_recv on receipt and derives
// round-trip time rtt = t_recv - t_send. Every non-zero rank does exactly
// ONE receive-then-send per rep, matching whichever point in rank 0's
// sequential walk addresses it -- rank 0 addresses each by explicit rank
// number, so the two ends never need to agree on an order beyond that.
// Assuming symmetric latency, rank 0's estimate of "its own clock reading
// when r's message arrived" is the midpoint t_send + rtt/2, so r's OFFSET
// from rank 0 (r's clock reading minus that midpoint) is
// `t_r - (t_send + rtt/2)`. The rep with the SMALLEST rtt (least
// queuing/scheduling noise) gives the kept offset estimate, PER r; the
// uncertainty is +/- the LARGEST observed rtt/2 over the 5 reps, PER r (a
// deliberately conservative bound: the true one-way latency could be
// anywhere within the widest round trip actually seen). After the 5 reps,
// rank 0 sends r its own two numbers -- r cannot compute them itself,
// having no access to rank 0's t_send/t_recv -- and r is the one who must
// know them, since only r can correct r's own future timestamps.
//
// FATAL BUG, FOUND AND FIXED BEFORE THIS EVER SHIPPED: an earlier version
// of this function put the MPI_Barrier INSIDE rank 0's `for r` loop (one
// barrier per (r, rep) pair, so rank 0 called it (size-1)*NREPS times)
// while every other rank called it only NREPS times (once per rep, no
// outer loop over peers). MPI_Barrier(comm) needs EVERY rank in `comm` to
// call it the same number of times, in step -- a rank that has already
// finished its own NREPS barriers and moved on to waiting on the final
// payload Recv no longer calls Barrier at all, so rank 0's LATER
// (r, rep) barriers (for every r after the first) HANG FOREVER waiting for
// ranks that will never call them again. This is invisible to every gate
// that does not run a REAL multi-rank RBDMK_TREE_STATS=1 LAMMPS invocation
// end to end: test_treenode.cpp never calls this function (it wires a
// default-constructed RbdmkClockCalib directly), and the standalone probes
// used to verify D14's PRINTED format (this file's own header doc, and the
// diag report) also called RbdmkTreeStats::print_reduced() directly rather
// than going through RBDMK::setup(). It surfaced as a genuine hang the
// first time this code ran inside an actual multi-rank `lmp -in in.scale`
// invocation with RBDMK_TREE_STATS=1 (single-node diagnosis, np=8) --
// caught by that run, not by any of the unit-level gates. The fix moves
// the Barrier to the OUTERMOST loop (one call per rep, shared by literally
// every rank, rank 0's per-peer walk nested inside it with no collective
// of its own), so the barrier COUNT matches exactly, on every rank, always.
void rbdmk_tree_calibrate_clock(MPI_Comm comm, RbdmkClockCalib &out, FILE *fp)
{
  out.offset = 0.0;
  out.uncertainty = 0.0;
  out.done = false;
  int rank = 0, size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  if (size <= 1) {
    out.done = true;    // nothing to calibrate against; rank 0 IS the world
    return;
  }
  // A private tag pair, well clear of this file's own tree tag space
  // (0x7E00 and up) -- this runs once, at setup(), long before any tree
  // phase posts anything, so collision risk is theoretical, not observed,
  // but there is no reason to share a tag range regardless.
  const int CALIB_TAG_PING = 0x7D00, CALIB_TAG_PONG = 0x7D01;
  // ---- THE REP LOOP IS INSIDE THE RANK LOOP, and that is the fix -----------
  // It used to be outside: five passes, each walking every rank in turn, one
  // barrier per pass. At 3072 ranks a pass is 3071 sequential round trips, so a
  // given rank's five measurements were spread over ~5 whole walks -- hundreds
  // of milliseconds -- and the spread between them measured CLOCK DRIFT AND
  // MACHINE NOISE OVER THAT WINDOW rather than the quality of the estimate.
  //
  // That is not speculation: with the two uncertainty terms separated (below),
  // the systematic term is 1.2-1.9 us and FLAT in rank count while the
  // statistical term is 0.9 us at np=8, ~18 us at np=32 and 20-83 us at np=64
  // -- i.e. it grows with the length of the walk, which is exactly what a
  // window-length effect looks like and not what per-exchange noise looks like.
  //
  // With the loops swapped, one rank's NREPS exchanges are back-to-back,
  // typically within a few hundred microseconds, so the spread measures the
  // thing it is supposed to measure. The barrier is no longer needed per rep --
  // Cristian's estimator never required synchronised reps, only a clean RTT --
  // so ONE barrier now opens the whole calibration.
  const int NREPS = 9;
  const int NBEST = 3;    // the spread is taken over the NBEST cleanest reps
  if (rank == 0) {
    std::vector<double> best_offset((size_t) size, 0.0), min_rtt((size_t) size, -1.0),
        off_lo((size_t) size, 0.0), off_hi((size_t) size, 0.0),
        legacy_maxrtt((size_t) size, 0.0);
    std::vector<std::pair<double, double>> rr((size_t) NREPS);    // (rtt, offset)
    MPI_Barrier(comm);
    for (int r = 1; r < size; ++r) {
      for (int rep = 0; rep < NREPS; ++rep) {
        const double t_send = MPI_Wtime();
        MPI_Send(&t_send, 1, MPI_DOUBLE, r, CALIB_TAG_PING, comm);
        double t_r = 0.0;
        MPI_Recv(&t_r, 1, MPI_DOUBLE, r, CALIB_TAG_PONG, comm, MPI_STATUS_IGNORE);
        const double t_recv = MPI_Wtime();
        const double rtt = t_recv - t_send;
        rr[(size_t) rep] = std::make_pair(rtt, t_r - (t_send + 0.5 * rtt));
      }
      // The offset is the cleanest rep's (smallest RTT) -- unchanged. The
      // spread is taken over the NBEST cleanest, NOT over all: a rep in which
      // the peer was descheduled has both a huge RTT and a wild offset, and
      // including it would report the deschedule as clock uncertainty. What is
      // wanted is "do the measurements I would actually trust agree with each
      // other".
      std::sort(rr.begin(), rr.end());
      // The metric this replaced, computed alongside PURELY so the improvement
      // is auditable in a log rather than asserted in a commit message. Not used
      // for anything.
      legacy_maxrtt[(size_t) r] = 0.5 * rr[(size_t) (NREPS - 1)].first;
      min_rtt[(size_t) r] = rr[0].first;
      best_offset[(size_t) r] = rr[0].second;
      off_lo[(size_t) r] = off_hi[(size_t) r] = rr[0].second;
      for (int k = 1; k < NBEST && k < NREPS; ++k) {
        off_lo[(size_t) r] = std::min(off_lo[(size_t) r], rr[(size_t) k].second);
        off_hi[(size_t) r] = std::max(off_hi[(size_t) r], rr[(size_t) k].second);
      }
    }
    // ---- THE UNCERTAINTY, AND WHY IT IS NO LONGER max_rtt/2 [D14 fix] -------
    // The offset kept above is the one from the SMALLEST-RTT rep -- Cristian's
    // estimator, whose own error bound is +/- (that rep's RTT)/2. The reported
    // uncertainty was `0.5 * max_rtt`: the half-RTT of a rep that was measured
    // and then DISCARDED. That is not a bound on the estimate in hand, it is a
    // bound on one nobody used, and it has two bad properties: a single slow
    // round trip out of five sets it, and MORE REPS CAN ONLY INFLATE IT even
    // though more reps make the kept estimate better.
    //
    // Measured consequence, campaign 6879301: 105 us at 768 ranks, 1752 us at
    // 1536, and 648-10249 us at 3072 -- larger than the cross-rank skews being
    // quoted at 16 and 32 nodes, so those rows were not measurements (report
    // section 7), and unstable 16x run-to-run on one allocation (section 9.3).
    //
    // Reported now, as the max of two terms that mean different things:
    //   SYSTEMATIC  0.5 * min_rtt -- the Cristian bound of the estimate actually
    //               kept. Irreducible by repetition: it is the possible one-way
    //               latency asymmetry of that exchange.
    //   STATISTICAL half the spread of the per-rep offset estimates. This is
    //               what repetition does reduce, and it is what actually
    //               catches a rank whose clock is wandering.
    // Both are sent so the banner can say which one dominates -- an operator
    // seeing SYSTEMATIC dominate knows more reps will not help, and one seeing
    // STATISTICAL dominate knows they will.
    for (int r = 1; r < size; ++r) {
      const double sys = 0.5 * min_rtt[(size_t) r];
      const double stat = 0.5 * (off_hi[(size_t) r] - off_lo[(size_t) r]);
      const double payload[5] = {best_offset[(size_t) r], std::max(sys, stat), sys, stat,
                                 legacy_maxrtt[(size_t) r]};
      MPI_Send(payload, 5, MPI_DOUBLE, r, CALIB_TAG_PING, comm);
    }
    out.offset = 0.0;
    out.uncertainty = 0.0;    // rank 0 IS the reference; nothing to estimate
  } else {
    // ONE barrier, matching rank 0's, then NREPS back-to-back exchanges when
    // rank 0 reaches this rank in its walk. The per-rep barrier is gone with the
    // loop swap above -- every rank still calls MPI_Barrier exactly once, which
    // is the property that made the old arrangement safe and is preserved.
    MPI_Barrier(comm);
    for (int rep = 0; rep < NREPS; ++rep) {
      double t_send = 0.0;
      MPI_Recv(&t_send, 1, MPI_DOUBLE, 0, CALIB_TAG_PING, comm, MPI_STATUS_IGNORE);
      const double t_r = MPI_Wtime();
      MPI_Send(&t_r, 1, MPI_DOUBLE, 0, CALIB_TAG_PONG, comm);
    }
    double payload[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    MPI_Recv(payload, 5, MPI_DOUBLE, 0, CALIB_TAG_PING, comm, MPI_STATUS_IGNORE);
    out.offset = payload[0];
    out.uncertainty = payload[1];
    out.unc_systematic = payload[2];
    out.unc_statistical = payload[3];
    out.unc_legacy_maxrtt = payload[4];
  }
  out.done = true;
  // Loud banner [D3-style]: rank 0 gathers every offset/uncertainty and
  // prints them once, so a run can be verified to have calibrated at all
  // and so an operator can see whether the uncertainty is small compared to
  // the timings being compared against it -- never assumed.
  double mine[5] = {out.offset, out.uncertainty, out.unc_systematic, out.unc_statistical,
                    out.unc_legacy_maxrtt};
  std::vector<double> all((size_t) size * 5, 0.0);
  MPI_Gather(mine, 5, MPI_DOUBLE, all.data(), 5, MPI_DOUBLE, 0, comm);
  if (rank == 0 && fp) {
    double max_unc = 0.0, max_sys = 0.0, max_stat = 0.0, max_legacy = 0.0;
    for (int r = 1; r < size; ++r) {
      max_unc = std::max(max_unc, all[(size_t) r * 5 + 1]);
      max_sys = std::max(max_sys, all[(size_t) r * 5 + 2]);
      max_stat = std::max(max_stat, all[(size_t) r * 5 + 3]);
      max_legacy = std::max(max_legacy, all[(size_t) r * 5 + 4]);
    }
    // WHICH TERM DOMINATES IS ACTIONABLE, so it is printed rather than left for
    // someone to infer: SYSTEMATIC dominating means more reps will not help (it
    // is the one-way latency asymmetry of the kept exchange), STATISTICAL
    // dominating means they will.
    std::fprintf(fp,
                 "RBDMK TREE STATS D14 clock calibration: %d ranks, %d reps vs rank 0, "
                 "max uncertainty +/- %.3g us  [systematic %.3g us (min-RTT/2, irreducible), "
                 "statistical %.3g us (per-rep offset spread, reducible)] -- %s DOMINATES. "
                 "The superseded max-RTT/2 rule would have reported %.3g us here (%.1fx larger). "
                 "Rank 0 is the reference, offset=0 exactly.\n",
                 size, NREPS, max_unc * 1e6, max_sys * 1e6, max_stat * 1e6,
                 max_sys >= max_stat ? "SYSTEMATIC" : "STATISTICAL", max_legacy * 1e6,
                 max_legacy > 0.0 ? max_legacy / max_unc : 0.0);
    std::fflush(fp);
  }
}

// ===========================================================================
// D14/[C22] -- node-pair matrix report
// ===========================================================================
void rbdmk_tree_report_node_matrix(FILE *fp, MPI_Comm comm, const RbdmkNodePairMatrix &mat,
                                   const char *label)
{
  if (mat.nnodes <= 0) return;
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  const size_t sz = (size_t) mat.nnodes * (size_t) mat.nnodes;
  std::vector<long long> sb(sz, 0), sm(sz, 0), rb(sz, 0), rm(sz, 0);
  MPI_Reduce(mat.send_bytes.data(), sb.data(), (int) sz, MPI_LONG_LONG, MPI_SUM, 0, comm);
  MPI_Reduce(mat.send_msgs.data(), sm.data(), (int) sz, MPI_LONG_LONG, MPI_SUM, 0, comm);
  MPI_Reduce(mat.recv_bytes.data(), rb.data(), (int) sz, MPI_LONG_LONG, MPI_SUM, 0, comm);
  MPI_Reduce(mat.recv_msgs.data(), rm.data(), (int) sz, MPI_LONG_LONG, MPI_SUM, 0, comm);
  if (rank == 0 && fp) {
    std::fprintf(fp, "\nRBDMK TREE STATS node-pair matrix [%s] (%d nodes, run total)\n",
                 label ? label : "?", mat.nnodes);
    for (int r = 0; r < mat.nnodes; ++r) {
      std::fprintf(fp, "  send node %2d ->", r);
      for (int c = 0; c < mat.nnodes; ++c)
        std::fprintf(fp, " [%d]=%lldB/%lldm", c, sb[(size_t) r * (size_t) mat.nnodes + (size_t) c],
                     sm[(size_t) r * (size_t) mat.nnodes + (size_t) c]);
      std::fprintf(fp, "\n");
    }
    std::fflush(fp);
  }
  if (rank != 0) return;
  // [C22] ACCOUNTING GATE: send_bytes[r][c] == recv_bytes[r][c] (and msgs),
  // for EVERY (r,c) -- the sender-total == receiver-total conservation
  // RbdmkTreePhase's own doc comment establishes for msgs/bytes vs. their
  // _recv twins, broken out per node pair. Fatal on the first mismatch
  // found, naming it. Checked (and can abort) even when `fp` is null, so a
  // caller that suppresses printing still gets the correctness gate.
  for (int r = 0; r < mat.nnodes; ++r)
    for (int c = 0; c < mat.nnodes; ++c) {
      const size_t idx = (size_t) r * (size_t) mat.nnodes + (size_t) c;
      if (sb[idx] != rb[idx] || sm[idx] != rm[idx]) {
        std::fprintf(stderr,
                     "RBDMK TREE NODE MATRIX ACCOUNTING FATAL [%s] node %d->%d: "
                     "send %lldB/%lldm != recv %lldB/%lldm -- the send-side and "
                     "receive-side matrices disagree about the SAME traffic\n",
                     label ? label : "?", r, c, sb[idx], sm[idx], rb[idx], rm[idx]);
        std::fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
    }
}

// ===========================================================================
// §19 -- the relay's PACK / FORWARD / DELIVER decomposition [D4/D11, Task 4]
// ===========================================================================
// A dedicated reducer + printer, next to rbdmk_tree_report_node_matrix() above
// and following it exactly (a free function in this file, called ONCE from
// RBDMK::tree_stats_report(), never per step, no-op when there is nothing to
// report). It is NOT folded into RbdmkTreeStats::print_reduced(): that function
// prints one RbdmkTreeStats, whose phase set is a fixed
// inject/up*/lat*/down*/scatter shape with generated names, and the relay's
// three stages are neither a level of anything nor a channel's -- they are the
// CARRIER underneath one phase. Squeezing them into up[]/lat[]/down[] would
// print them under names that mean something else.
//
// WHAT THE COLUMNS ARE, AND WHY THEY ARE THE ONES §19 ASKS FOR:
//   G  gather  = the source-side PACK cost: serializing sections and
//                deduplicated blocks, plus the intra-node hop to the lane rank.
//   T  trunk   = the FORWARD cost: the inter-node packets, one per
//                (source node, destination node, lane) per phase.
//   D  distr   = the DELIVER cost: the deputy's routing + the intra-node hop to
//                each consumer, plus the consumer's own unpack.
// msgs/bytes are MPI only (a LOCAL self-G / self-D handoff is a memcpy and is
// counted in the local columns, never in msgs), so "how much did aggregation
// actually cost on the wire" is readable straight off the T row and "what did it
// cost inside the node" off G and D.
// `relay` MAY BE NULL, and that is a Task 6 requirement rather than politeness:
// under `tree_ranks owners` a non-tree rank has NO lateral relay object at all,
// while its peers do -- so the CALLER's gate must be the collectively-agreed MODE
// and a rank without a relay must still enter this function and contribute zeros.
// A local `if (relay)` gate at the call site is a MISMATCHED COLLECTIVE, i.e.
// MPI_ERR_TRUNCATE or a hang at run end; that is exactly what it did before this
// change (measured at np=27 with 5 of 27 tree ranks and RBDMK_TREE_STATS=1).
// Consequently `phases`, `lanes` and `nnodes` -- which rank 0 used to read off
// its OWN object -- are MAX-reduced too: rank 0 may be the rank without one.
void rbdmk_tree_report_relay_stages(FILE *fp, MPI_Comm comm, const RbdmkNodeRelay *relay,
                                    const char *label)
{
  int rank = 0, nranks = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &nranks);
  // 12 SUM slots + 5 MAX (timer) slots per stage, then the relay's own
  // always-on content counters.
  const int NS = 12, NT = 5, NC = 9;
  std::vector<long long> ls((size_t) 3 * NS + NC, 0), gs((size_t) 3 * NS + NC, 0);
  std::vector<double> lt((size_t) 3 * NT, 0.0), gt((size_t) 3 * NT, 0.0);
  const RbdmkRelayStage stages[3] = {RbdmkRelayStage::G, RbdmkRelayStage::T, RbdmkRelayStage::D};
  const RbdmkTreePhase zero_phase;
  for (int s = 0; s < 3; ++s) {
    const RbdmkTreePhase &p = relay ? relay->phase(stages[s]) : zero_phase;
    long long *o = ls.data() + (size_t) s * NS;
    o[0] = p.msgs;
    o[1] = p.bytes;
    o[2] = p.msgs_local;
    o[3] = p.bytes_local;
    o[4] = p.msgs_intra;
    o[5] = p.bytes_intra;
    o[6] = p.msgs_inter;
    o[7] = p.bytes_inter;
    o[8] = p.msgs_recv;
    o[9] = p.bytes_recv;
    o[10] = p.edges_local + p.edges_remote;
    o[11] = p.msgs_intra_offsocket;
    double *t = lt.data() + (size_t) s * NT;
    t[0] = p.t_pack;
    t[1] = p.t_post;
    t[2] = p.t_wait;
    t[3] = p.t_unpack;
    t[4] = p.t_pack + p.t_post + p.t_wait + p.t_unpack;
  }
  const RbdmkRelayCounters zero_counters;
  const RbdmkRelayCounters &c = relay ? relay->counters() : zero_counters;
  long long *k = ls.data() + (size_t) 3 * NS;
  k[0] = c.phases;
  k[1] = c.staged_sections;
  k[2] = c.staged_blocks;
  k[3] = c.dedup_hits;
  k[4] = c.trunk_blocks;
  k[5] = c.trunk_sections;
  k[6] = c.d_blocks;
  k[7] = c.d_sections;
  k[8] = c.g_empty + c.t_empty + c.d_empty;
  // The relay's SHAPE, MAX-reduced: identical on every rank that has the relay,
  // 0 on the ranks that do not, so the MAX is the shape and rank 0 needs no local
  // object to print it [Task 6].
  long long lshape[3] = {c.phases, relay ? (long long) relay->lanes() : 0,
                         relay ? (long long) relay->nnodes() : 0};
  long long gshape[3] = {0, 0, 0};
  MPI_Allreduce(ls.data(), gs.data(), (int) ls.size(), MPI_LONG_LONG, MPI_SUM, comm);
  MPI_Allreduce(lt.data(), gt.data(), (int) lt.size(), MPI_DOUBLE, MPI_MAX, comm);
  MPI_Allreduce(lshape, gshape, 3, MPI_LONG_LONG, MPI_MAX, comm);
  if (rank != 0 || !fp) return;
  // The per-phase divisor. Every rank THAT HAS THE RELAY runs the same number of
  // phases (it is driven from a collective stage), so the MAX is that number and
  // the SUM slot for it is not used.
  const long long ph = gshape[0] > 0 ? gshape[0] : 1;
  std::fprintf(fp,
               "\nRBDMK TREE STATS section19 relay stages [%s] (%d lane(s), %d node(s))\n",
               label ? label : "?", (int) gshape[1], (int) gshape[2]);
  // UNITS, SPELLED OUT [Task 4 review, item 7]. These rows sit next to §17's
  // table, whose t_ms column is PER STEP -- these are RUN TOTALS, so the two
  // must not be compared column to column without dividing. Divide by `phases`
  // (printed on the DEDUP line, one phase per step for the fused scatter) to get
  // per-step figures.
  std::fprintf(fp,
               "  UNITS    msgs/bytes/edges are SUMS over ranks over the WHOLE RUN (not per step "
               "-- divide by `phases` below); t_*_ms are MAX over ranks, also run totals in ms.\n");
  std::fprintf(fp,
               "  %-6s %10s %14s %10s %14s %10s %14s %8s %9s %9s %9s %9s %9s\n", "stage", "msgs",
               "bytes", "msgs_recv", "bytes_recv", "loc_msgs", "loc_bytes", "edges", "t_pack_ms",
               "t_post_ms", "t_wait_ms", "t_unpk_ms", "t_ms");
  static const char *nm[3] = {"G:pack", "T:fwd", "D:dlvr"};
  for (int s = 0; s < 3; ++s) {
    const long long *o = gs.data() + (size_t) s * NS;
    const double *t = gt.data() + (size_t) s * NT;
    std::fprintf(fp, "  %-6s %10lld %14lld %10lld %14lld %10lld %14lld %8lld %9.3f %9.3f %9.3f "
                     "%9.3f %9.3f\n",
                 nm[s], o[0], o[1], o[8], o[9], o[2], o[3], o[10], 1e3 * t[0], 1e3 * t[1],
                 1e3 * t[2], 1e3 * t[3], 1e3 * t[4]);
  }
  std::fprintf(fp,
               "  LOCALITY  G intra %lld msgs/%lld B (off-socket %lld)  T inter %lld msgs/%lld B  "
               "D intra %lld msgs/%lld B (off-socket %lld)\n",
               gs[4], gs[5], gs[11], gs[(size_t) NS + 6], gs[(size_t) NS + 7],
               gs[(size_t) 2 * NS + 4], gs[(size_t) 2 * NS + 5], gs[(size_t) 2 * NS + 11]);
  // THE DEDUPLICATION, MEASURED. staged_blocks is what the caller offered,
  // dedup_hits is what a repeated key saved before serialization, trunk_blocks
  // is what actually crossed a trunk and trunk_sections is how many consumers
  // asked for those blocks -- so trunk_sections/trunk_blocks IS the [C4]
  // multiplicity the node aggregation removed, measured rather than modelled.
  std::fprintf(fp,
               "  DEDUP    phases %lld  staged %lld sections / %lld blocks (dedup hits %lld)  "
               "trunk %lld blocks / %lld sections (%.2fx sections per trunk block)  StageD copies "
               "%lld blocks / %lld sections  EMPTY packets %lld\n",
               gshape[0], gs[(size_t) 3 * NS + 1], gs[(size_t) 3 * NS + 2],
               gs[(size_t) 3 * NS + 3], gs[(size_t) 3 * NS + 4], gs[(size_t) 3 * NS + 5],
               gs[(size_t) 3 * NS + 4] > 0
                   ? (double) gs[(size_t) 3 * NS + 5] / (double) gs[(size_t) 3 * NS + 4]
                   : 0.0,
               gs[(size_t) 3 * NS + 6], gs[(size_t) 3 * NS + 7], gs[(size_t) 3 * NS + 8]);
  // The number Sec.5 is about: inter-node messages per phase, world-wide. In
  // direct mode the same quantity is the scatter phase's own msgs_inter; the two
  // rows side by side are the message-count win (or loss) with nothing derived.
  std::fprintf(fp,
               "  PERPHASE world trunk msgs/phase %.2f  trunk bytes/phase %.1f  (%lld phases, %d "
               "ranks)\n",
               (double) gs[(size_t) NS] / (double) ph, (double) gs[(size_t) NS + 1] / (double) ph,
               ph, nranks);
  std::fflush(fp);
}

// ===========================================================================
// §15/[R6] -- THE COMPLETE inter-node total, across every carrier [Task 4 fix]
// ===========================================================================
// COLLECTIVE (one Allreduce). RbdmkTreeStats::print_reduced()'s own SECTION15
// line sums BYTES_INTER/MSGS_INTER over the phases of ONE RbdmkTreeStats, and
// under `tree_scatter node` the leaf scatter's inter-node traffic does not live
// there -- it lives in the relay's Stage-T phase. Summing only the channel
// phases therefore under-reports node mode's inter-node bytes by ~3x and turns
// the mode's real effect into a much larger apparent "win". Since this is the
// scalar the campaign's acceptance arithmetic reads, the complete figure gets
// its own line, printed adjacent, with BOTH components broken out so nobody has
// to trust the addition.
//
// Called once, from RBDMK::tree_stats_report(), where every channel's stats AND
// every relay are in scope -- which is the only place they are. Every entry of
// `relays` may be null (direct mode), in which case this prints the same total
// the per-channel lines already imply and says so.
//
// [Task 5] TWO KINDS OF RELAY, TWO DIFFERENT PHASE RATES. The fused scatter runs
// ONE relay phase per step; a lateral relay runs one per LEVEL per step. So
// "run total / phases" is a PER-PHASE average for both, and only the scatter's
// per-phase number is also its per-step number. `phases_per_step[i]` closes that
// gap: the per-step contribution is (run total / phases) * phases_per_step[i].
// The §15 line has now had TWO units bugs found in it by review (a component read
// as a total, then a per-step number added to a run total); this is the third
// place the same class of mistake could hide, so the arithmetic is explicit and
// the printed line names both the per-step figure and the run total it came from.
void rbdmk_tree_report_section15_total(FILE *fp, MPI_Comm comm,
                                      const RbdmkTreeStats *const *stats, int nstats,
                                      const RbdmkNodeRelay *const *relays,
                                      const int *phases_per_step, int nrelays, const char *label)
{
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  long long loc[2] = {0, 0};    // channel-phase bytes, channel-phase msgs
  for (int c = 0; c < nstats; ++c) {
    if (!stats[c]) continue;
    const RbdmkTreeStats &st = *stats[c];
    const RbdmkTreePhase *ph[2] = {&st.inject, &st.scatter};
    for (int i = 0; i < 2; ++i) {
      loc[0] += ph[i]->bytes_inter;
      loc[1] += ph[i]->msgs_inter;
    }
    for (const RbdmkTreePhase &p : st.up) { loc[0] += p.bytes_inter; loc[1] += p.msgs_inter; }
    for (const RbdmkTreePhase &p : st.lat) { loc[0] += p.bytes_inter; loc[1] += p.msgs_inter; }
    for (const RbdmkTreePhase &p : st.down) { loc[0] += p.bytes_inter; loc[1] += p.msgs_inter; }
  }
  // ---- THE UNITS HAVE TO BE MADE TO MATCH, AND THEY DO NOT NATURALLY ------
  // The channel phases are RESET EVERY STEP (round_prologue()), so their
  // bytes_inter is THIS STEP's. The relay's stage phases accumulate over the
  // WHOLE RUN (that is what §19's decomposition wants). Adding them raw would
  // add a per-step number to a run total -- the exact class of error this
  // function exists to fix, one layer down. So each relay's contribution is
  // scaled by phases_per_step / its own phase count, giving a per-step AVERAGE,
  // and the line says which is which.
  //
  // THE SCALING IS PER RELAY, and that is Task 5's addition: the fused scatter
  // runs one phase per step (scale 1/phases * 1) while a lateral relay runs one
  // per LEVEL (scale 1/phases * nlev). Using one divisor for both would
  // under-report a lateral relay's per-step bytes by exactly nlev.
  // ---- ONE Allreduce, 2 + 2*nrelays slots [review fix 5e] -----------------
  // The per-relay version made one collective PER RELAY inside a loop whose trip
  // count is a caller argument. It is safe today (every rank passes the same
  // relays in the same order, from the same code path) but it is a hang surface
  // that costs nothing to remove: one rank disagreeing about how many relays exist
  // -- a future per-channel mode keyword would be exactly that -- deadlocks
  // instead of aborting. A single fixed-shape reduction cannot.
  std::vector<long long> lv, gv;
  lv.reserve((size_t) (2 + 2 * (nrelays > 0 ? nrelays : 0)));
  lv.push_back(loc[0]);
  lv.push_back(loc[1]);
  for (int i = 0; i < nrelays; ++i) {
    long long lb = 0, lm = 0;
    if (relays[i]) {
      const RbdmkRelayStage sg[3] = {RbdmkRelayStage::G, RbdmkRelayStage::T, RbdmkRelayStage::D};
      for (int q = 0; q < 3; ++q) {
        lb += relays[i]->phase(sg[q]).bytes_inter;
        lm += relays[i]->phase(sg[q]).msgs_inter;
      }
    }
    lv.push_back(lb);
    lv.push_back(lm);
  }
  gv.assign(lv.size(), 0);
  MPI_Allreduce(lv.data(), gv.data(), (int) lv.size(), MPI_LONG_LONG, MPI_SUM, comm);
  // ---- the PHASE RATES, MAX-reduced [Task 6] -------------------------------
  // A SECOND fixed-shape reduction, and it exists because `tree_ranks owners`
  // made "rank 0 holds every relay this run has" false: a non-tree rank has NO
  // lateral relay at all, so rank 0 could have a null pointer for a relay that
  // other ranks are running -- and the print loop below, which reads `phases`
  // off the LOCAL pointer, would then silently DROP that relay's whole
  // contribution from the total. MAX because `phases` is identical on every rank
  // that has the relay and 0 on the ranks that do not.
  //
  // It is a second collective, not a second collective IN A LOOP: the shape is
  // nrelays, fixed by the caller's array, so the hang surface review fix 5e
  // removed is not reintroduced.
  std::vector<long long> lph((size_t) (nrelays > 0 ? nrelays : 1), 0), gph;
  for (int i = 0; i < nrelays; ++i)
    lph[(size_t) i] = relays[i] ? relays[i]->counters().phases : 0;
  gph.assign(lph.size(), 0);
  MPI_Allreduce(lph.data(), gph.data(), (int) lph.size(), MPI_LONG_LONG, MPI_MAX, comm);
  if (rank != 0 || !fp) return;

  const long long g[2] = {gv[0], gv[1]};
  // WORLD-WIDE, from the MAX-reduced phase counts, not from rank 0's own
  // pointers -- see the reduction above [Task 6].
  int any_relay = 0;
  for (int i = 0; i < nrelays; ++i)
    if (gph[(size_t) i] > 0) ++any_relay;
  double rb = 0.0, rm = 0.0;
  std::fprintf(fp, "  SECTION15-TOTAL [%s]", label ? label : "?");
  // PER RELAY, because the run totals CANNOT be summed across relays: each has its
  // own phases-per-step, so a single "over N phases" figure across relays with
  // different rates is a number with no units [review fix 5d -- it used to be
  // printed, and it was decorative at best]. Each relay states its own.
  for (int i = 0; i < nrelays; ++i) {
    // NOT `if (!relays[i]) continue;` [Task 6]: under `tree_ranks owners` rank 0
    // may legitimately hold no relay for a relay other ranks are running. The
    // REDUCED phase count is the existence test, and it is world-wide.
    const long long bi = gv[(size_t) (2 + 2 * i)], mi = gv[(size_t) (3 + 2 * i)];
    const long long ph = gph[(size_t) i];
    if (ph <= 0) continue;
    const int pps = phases_per_step ? phases_per_step[i] : 1;
    const double sc = ph > 0 ? (double) pps / (double) ph : 0.0;
    rb += (double) bi * sc;
    rm += (double) mi * sc;
    std::fprintf(fp, " [relay %d: run %lld B / %lld msg over %lld phases at %d phase(s)/step -> "
                     "%.0f B / %.1f msg per step]",
                 i, bi, mi, ph, pps, (double) bi * sc, (double) mi * sc);
  }
  std::fprintf(fp,
               " PER STEP inter-node bytes %.0f (%.3f MB)  messages %.1f  = channel phases %lld B "
               "/ %lld msg (this step) + %d relay(s) %.0f B / %.1f msg%s\n",
               (double) g[0] + rb, 1e-6 * ((double) g[0] + rb), (double) g[1] + rm, g[0], g[1],
               any_relay, rb, rm,
               any_relay ? "" : "  (no relay this run: the total IS the channel phases)");
  std::fflush(fp);
}

void RbdmkTreePhase::check_locality_accounting(const char *label, bool check_bytes) const
{
  auto check = [&](const char *what, long long total, long long l, long long i, long long e) {
    if (l + i + e != total) {
      std::fprintf(stderr,
                   "RBDMK TREE LOCALITY ACCOUNTING FATAL [%s/%s]: local(%lld) + intra(%lld) + "
                   "inter(%lld) = %lld != %s(%lld) -- a counting site stopped classifying (or "
                   "double-classified) this quantity\n",
                   label, what, l, i, e, l + i + e, what, total);
      std::fflush(stderr);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  };
  check("msgs", msgs, msgs_local, msgs_intra, msgs_inter);
  check("msgs_recv", msgs_recv, msgs_local_recv, msgs_intra_recv, msgs_inter_recv);
  // See the header doc comment: `bytes`/`bytes_recv` are the half a fused
  // leaf transport's per-channel attribution (RbdmkTreeComm<T>::
  // leaf_round_done()) rewrites away from this phase's own locality split,
  // so callers that know they are looking at inject/scatter on a fused
  // channel pass check_bytes=false to skip only these two, still-checking
  // msgs/msgs_recv/edges above and below.
  if (check_bytes) {
    check("bytes", bytes, bytes_local, bytes_intra, bytes_inter);
    check("bytes_recv", bytes_recv, bytes_local_recv, bytes_intra_recv, bytes_inter_recv);
  }
  // [F2] edges_intra + edges_inter == edges_remote (no "local" term here --
  // edges_local is a SEPARATE, already-disjoint same-rank population, never
  // part of edges_remote at all; the two-way split is the whole invariant).
  // This is only meaningful for up/down/lat, where edges_remote is
  // populated (0 for inject/scatter, so the check is trivially satisfied
  // there too). Extended to cover exactly the invariant the reviewer found
  // false for up/down (UpBlock/DownBlock's `count` is a PARENT-block
  // population, edges_remote a CHILD-EDGE one, off by up to 8x) -- fixed by
  // giving UpBlock/DownBlock their own `child_edges` field (see their doc
  // comments) so the classified split and edges_remote now count the SAME
  // population by construction, and this assertion is what pins that down
  // permanently rather than letting it drift again.
  if (edges_intra + edges_inter != edges_remote) {
    std::fprintf(stderr,
                 "RBDMK TREE LOCALITY ACCOUNTING FATAL [%s/edges]: intra(%lld) + inter(%lld) = "
                 "%lld != edges_remote(%lld) -- the edge-locality split and edges_remote are "
                 "counting DIFFERENT populations\n",
                 label, edges_intra, edges_inter, edges_intra + edges_inter, edges_remote);
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

// ---------------------------------------------------------------------------
// RbdmkTreeStats
// ---------------------------------------------------------------------------

static void print_phase(FILE *fp, int rank, const char *name, const RbdmkTreePhase &p)
{
  std::fprintf(fp,
               "  [%4d] %-8s peers %4d  nodes %8lld  sent %6lld msg / %10lld B  "
               "recv %6lld msg / %10lld B  fan %5d/%5d  "
               "t local/pack/post/wait/test/unpack %.3f/%.3f/%.3f/%.3f/%.3f/%.3f ms\n",
               rank, name, p.peers, p.nodes, p.msgs, p.bytes, p.msgs_recv, p.bytes_recv,
               p.max_fanin, p.max_fanout, 1e3 * p.t_local, 1e3 * p.t_pack, 1e3 * p.t_post,
               1e3 * p.t_wait, 1e3 * p.t_test, 1e3 * p.t_unpack);
  // D11 per-rank locality + exact size distribution -- RBDMK_TREE_STATS_PERRANK
  // extends THIS printer (rbdmk.cpp's tree_stats_report()), so the per-rank
  // §3 requirement is met and not just the print_reduced() aggregates.
  std::fprintf(fp,
               "  [%4d] %-8s loc(send) local/intra/inter %lld/%lld/%lld msg "
               "(%lld/%lld/%lld B, %lld intra off-socket, %lld intra socket-unknown)  "
               "loc(recv) %lld/%lld/%lld msg (%lld/%lld/%lld B, %lld intra off-socket, "
               "%lld intra socket-unknown)  edges intra/inter %lld/%lld\n",
               rank, name, p.msgs_local, p.msgs_intra, p.msgs_inter, p.bytes_local, p.bytes_intra,
               p.bytes_inter, p.msgs_intra_offsocket, p.msgs_intra_socket_unknown,
               p.msgs_local_recv, p.msgs_intra_recv, p.msgs_inter_recv, p.bytes_local_recv,
               p.bytes_intra_recv, p.bytes_inter_recv, p.msgs_intra_offsocket_recv,
               p.msgs_intra_socket_unknown_recv, p.edges_intra, p.edges_inter);
  // [C2] size_stats_from_map() is the ONE percentile implementation in this
  // file (nearest-rank, round-up -- see its own doc comment); this per-rank
  // printer and print_reduced()'s merged, cross-rank version both call it.
  if (!p.size_hist_send.empty() || !p.size_hist_recv.empty()) {
    auto pctl = [&](const std::map<long long, long long> &m, const char *dir) {
      if (m.empty()) return;
      const SizeStats s = size_stats_from_map(m);
      std::fprintf(fp,
                   "  [%4d] %-8s size(%s) n=%lld min=%lld med=%lld mean=%.1f p90=%lld p99=%lld "
                   "max=%lld\n",
                   rank, name, dir, s.n, s.mn, s.med, s.mean, s.p90, s.p99, s.mx);
    };
    pctl(p.size_hist_send, "send");
    pctl(p.size_hist_recv, "recv");
  }
  // D11/§3: unique rank/node peers, derived from the stats-only peer lists
  // (populated only under RbdmkLeafTransport::set_stats(true) /
  // RbdmkTreeComm::set_stats(true) -- see those fields' doc comment) --
  // never stored twice, always computed here at print time.
  if (!p.peers_send_seen.empty() || !p.peers_recv_seen.empty()) {
    auto uniq = [&](const std::vector<std::pair<int, int>> &v, long long &uranks,
                    long long &unodes) {
      std::set<int> rset;
      std::set<int> nset;
      for (const auto &rn : v) { rset.insert(rn.first); nset.insert(rn.second); }
      uranks = (long long) rset.size();
      unodes = (long long) nset.size();
    };
    long long ur_s = 0, un_s = 0, ur_r = 0, un_r = 0;
    uniq(p.peers_send_seen, ur_s, un_s);
    uniq(p.peers_recv_seen, ur_r, un_r);
    std::fprintf(fp,
                 "  [%4d] %-8s unique peers: send %lld ranks/%lld nodes  recv %lld ranks/%lld "
                 "nodes\n",
                 rank, name, ur_s, un_s, ur_r, un_r);
  }
}

void RbdmkTreeStats::print(FILE *fp, int rank) const
{
  if (!fp) return;
  print_phase(fp, rank, "inject", inject);
  std::fprintf(fp, "  [%4d] %-8s %s t %.3f ms\n", rank, "leafdns",
               "(densify + Q(lv) deliver; no wire)", 1e3 * t_leaf);
  for (size_t l = 0; l < up.size(); ++l) {
    char nm[16];
    std::snprintf(nm, sizeof(nm), "up%d", (int) l);
    print_phase(fp, rank, nm, up[l]);
  }
  for (size_t l = 0; l < lat.size(); ++l) {
    char nm[16];
    std::snprintf(nm, sizeof(nm), "lat%d", (int) l);
    print_phase(fp, rank, nm, lat[l]);
  }
  for (size_t l = 0; l < down.size(); ++l) {
    char nm[16];
    std::snprintf(nm, sizeof(nm), "down%d", (int) l);
    print_phase(fp, rank, nm, down[l]);
  }
  print_phase(fp, rank, "scatter", scatter);
  std::fprintf(fp, "  [%4d] split_leaves %lld  parent_orphans %lld\n", rank, split_leaves,
               parent_orphans);
  // §18 O2 layer, per rank. `stale` is cached - active by definition, so it is
  // printed rather than stored: two fields that must agree are one field.
  std::fprintf(fp,
               "  [%4d] O2 epoch %lld step %lld  cached %lld active %lld stale %lld  "
               "+%lld/-%lld  rebuilds %lld (cum %lld over %lld steps, %.3f ms)  "
               "discovery %lld\n",
               rank, epoch, epoch_steps, cached_leaves, active_leaves,
               cached_leaves - active_leaves, added_leaves, removed_leaves, layout_rebuilds,
               rebuild_count, rebuild_steps, 1e3 * t_rebuild, discovery_edges);
  std::fprintf(fp,
               "  [%4d] O2 inject  ctl %lld msg / %lld B   data %lld msg / %lld B   "
               "ids %lld   NEW/SAME/EMPTY %lld/%lld/%lld\n",
               rank, inject.ctl_msgs, inject.ctl_bytes, inject.data_msgs, inject.data_bytes,
               inject.id_words, inject.news, inject.sames, inject.empties);
  std::fprintf(fp,
               "  [%4d] O2 scatter ctl %lld msg / %lld B   data %lld msg / %lld B   "
               "ids %lld   NEW/SAME/EMPTY %lld/%lld/%lld\n",
               rank, scatter.ctl_msgs, scatter.ctl_bytes, scatter.data_msgs, scatter.data_bytes,
               scatter.id_words, scatter.news, scatter.sames, scatter.empties);
}

// ---------------------------------------------------------------------------
// The §17 table (collective)
// ---------------------------------------------------------------------------
//
// EVERY NUMBER BELOW IS A COUNT SOMEBODY INCREMENTED, moved between ranks by two
// Allreduces and nothing else. Not one of them is derived from a peer count, a
// region volume, or a mode width -- §17 exists precisely because "bounded peer
// count does not imply bounded byte volume", so a table that inferred bytes from
// structure would defeat its own purpose. The only DERIVED entries are labelled
// as such (imbalance = max/mean of a measured column, median of a measured
// histogram), and they are derived from the reduced counts, not from a model.
//
// TWO REDUCTIONS, NOT ONE PER FIELD: the whole vector goes through MAX and
// through SUM, and each field then reads whichever of the two answers its
// question. Some fields are meaningful under both (bytes: SUM is the volume, MAX
// is the worst endpoint), which is exactly what §17 asks to see side by side.
//
// LEVEL COUNTS ARE MAX-REDUCED FIRST so that a rank whose vectors are short (it
// never ran a stage) contributes zeros rather than truncating the table or
// mismatching the reduction length.
namespace {
struct PhaseRed {
  enum {
    MSGS = 0, BYTES, MSGS_R, BYTES_R, NODES, PEERS, FANIN, FANOUT, EDGE_L, EDGE_R,
    // D11: the four legacy timers plus the two new disjoint slices, kept
    // SEPARATE (not pre-summed) so print_reduced() can grow the timer
    // columns individually, per the brief.
    T_LOCAL_NS, T_PACK_NS, T_POST_NS, T_WAIT_NS, T_TEST_NS, T_UNPACK_NS,
    // D11 locality split, send side then recv side.
    MSGS_LOCAL, MSGS_INTRA, MSGS_INTER, MSGS_INTRA_OFFSOCK, MSGS_INTRA_UNKSOCK,
    BYTES_LOCAL, BYTES_INTRA, BYTES_INTER, BYTES_INTRA_OFFSOCK, BYTES_INTRA_UNKSOCK,
    MSGS_LOCAL_R, MSGS_INTRA_R, MSGS_INTER_R, MSGS_INTRA_OFFSOCK_R, MSGS_INTRA_UNKSOCK_R,
    BYTES_LOCAL_R, BYTES_INTRA_R, BYTES_INTER_R, BYTES_INTRA_OFFSOCK_R, BYTES_INTRA_UNKSOCK_R,
    // D11 edge locality split.
    EDGE_INTRA, EDGE_INTER,
    // D14 [Task 2]: calibrated per-step timestamps (0 on phases that do not
    // populate them -- see RbdmkTreePhase's own doc). MIN-reduced for
    // FIRST_POST_NS (earliest start) and MAX-reduced for LAST_COMPLETE_NS
    // (latest finish); both are ALSO carried through the MAX/SUM reductions
    // like every other field so a caller can print those too, but the
    // meaningful skew/span numbers below read the dedicated MIN pass.
    FIRST_POST_NS, LAST_COMPLETE_NS,
    LOAD, N
  };
};
inline void fill_phase(long long *v, const RbdmkTreePhase &p)
{
  v[PhaseRed::MSGS] = p.msgs;
  v[PhaseRed::BYTES] = p.bytes;
  v[PhaseRed::MSGS_R] = p.msgs_recv;
  v[PhaseRed::BYTES_R] = p.bytes_recv;
  v[PhaseRed::NODES] = p.nodes;
  v[PhaseRed::PEERS] = p.peers;
  v[PhaseRed::FANIN] = p.max_fanin;
  v[PhaseRed::FANOUT] = p.max_fanout;
  v[PhaseRed::EDGE_L] = p.edges_local;
  v[PhaseRed::EDGE_R] = p.edges_remote;
  v[PhaseRed::T_LOCAL_NS] = (long long) (1e9 * p.t_local);
  v[PhaseRed::T_PACK_NS] = (long long) (1e9 * p.t_pack);
  v[PhaseRed::T_POST_NS] = (long long) (1e9 * p.t_post);
  v[PhaseRed::T_WAIT_NS] = (long long) (1e9 * p.t_wait);
  v[PhaseRed::T_TEST_NS] = (long long) (1e9 * p.t_test);
  v[PhaseRed::T_UNPACK_NS] = (long long) (1e9 * p.t_unpack);
  v[PhaseRed::MSGS_LOCAL] = p.msgs_local;
  v[PhaseRed::MSGS_INTRA] = p.msgs_intra;
  v[PhaseRed::MSGS_INTER] = p.msgs_inter;
  v[PhaseRed::MSGS_INTRA_OFFSOCK] = p.msgs_intra_offsocket;
  v[PhaseRed::MSGS_INTRA_UNKSOCK] = p.msgs_intra_socket_unknown;
  v[PhaseRed::BYTES_LOCAL] = p.bytes_local;
  v[PhaseRed::BYTES_INTRA] = p.bytes_intra;
  v[PhaseRed::BYTES_INTER] = p.bytes_inter;
  v[PhaseRed::BYTES_INTRA_OFFSOCK] = p.bytes_intra_offsocket;
  v[PhaseRed::BYTES_INTRA_UNKSOCK] = p.bytes_intra_socket_unknown;
  v[PhaseRed::MSGS_LOCAL_R] = p.msgs_local_recv;
  v[PhaseRed::MSGS_INTRA_R] = p.msgs_intra_recv;
  v[PhaseRed::MSGS_INTER_R] = p.msgs_inter_recv;
  v[PhaseRed::MSGS_INTRA_OFFSOCK_R] = p.msgs_intra_offsocket_recv;
  v[PhaseRed::MSGS_INTRA_UNKSOCK_R] = p.msgs_intra_socket_unknown_recv;
  v[PhaseRed::BYTES_LOCAL_R] = p.bytes_local_recv;
  v[PhaseRed::BYTES_INTRA_R] = p.bytes_intra_recv;
  v[PhaseRed::BYTES_INTER_R] = p.bytes_inter_recv;
  v[PhaseRed::BYTES_INTRA_OFFSOCK_R] = p.bytes_intra_offsocket_recv;
  v[PhaseRed::BYTES_INTRA_UNKSOCK_R] = p.bytes_intra_socket_unknown_recv;
  v[PhaseRed::EDGE_INTRA] = p.edges_intra;
  v[PhaseRed::EDGE_INTER] = p.edges_inter;
  v[PhaseRed::FIRST_POST_NS] = p.first_post_ns;
  v[PhaseRed::LAST_COMPLETE_NS] = p.last_complete_ns;
  v[PhaseRed::LOAD] = p.bytes + p.bytes_recv;
}

// D11/[C2]: merges every rank's size map via ONE MPI_Gatherv of flattened
// (size,count) pairs per phase -- diagnostic only, called once per phase
// from the once-per-run print_reduced(), never per step -- then feeds the
// merged map through the SAME size_stats_from_map() print_phase() uses
// (declared above, in the first anonymous namespace, so there is exactly
// one percentile implementation in this file, not two). Only rank 0's
// result is meaningful (that is who prints it).
inline SizeStats merged_size_stats(const std::map<long long, long long> &local, MPI_Comm comm,
                                   int myrank)
{
  std::vector<long long> flat;
  flat.reserve(local.size() * 2);
  for (const auto &kv : local) {
    flat.push_back(kv.first);
    flat.push_back(kv.second);
  }
  int nranks = 1;
  MPI_Comm_size(comm, &nranks);
  const int mycount = (int) flat.size();
  std::vector<int> counts((size_t) nranks, 0), displs((size_t) nranks, 0);
  MPI_Gather(&mycount, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
  int total = 0;
  if (myrank == 0) {
    for (int r = 0; r < nranks; ++r) {
      displs[(size_t) r] = total;
      total += counts[(size_t) r];
    }
  }
  std::vector<long long> all((size_t) (myrank == 0 ? total : 0));
  MPI_Gatherv(flat.data(), mycount, MPI_LONG_LONG, myrank == 0 ? all.data() : nullptr,
              counts.data(), displs.data(), MPI_LONG_LONG, 0, comm);
  std::map<long long, long long> merged;
  if (myrank == 0)
    for (size_t i = 0; i + 1 < all.size(); i += 2) merged[all[i]] += all[i + 1];
  return size_stats_from_map(merged);
}
}    // namespace

void RbdmkTreeStats::print_reduced(FILE *fp, MPI_Comm comm, const char *label,
                                   long long footprint_bytes, const RbdmkNodeMap *nm,
                                   const RbdmkClockCalib *calib) const
{
  int nranks = 1, myrank = 0;
  MPI_Comm_size(comm, &nranks);
  MPI_Comm_rank(comm, &myrank);

  // D11 ACCOUNTING GATE, on EVERY rank, before anything is reduced: this
  // rank's own msgs_local+msgs_intra+msgs_inter must equal its own msgs (and
  // bytes, and both recv twins), per phase -- for up/lat/down here; for
  // inject/scatter, equivalently but elsewhere, see the note just below.
  // -DRBDMK_RED_LOCALITY_SUM's deliberate omission (see classify_send()'s
  // doc) must abort here.
  //
  // [C7] GATED ON `nm` (this function's own parameter) BEING NON-NULL. The
  // classification counters this checks are only ever populated when the
  // channel that produced this RbdmkTreeStats had a node map wired via
  // set_nodemap() AND stats on via set_stats() (see classify_send()'s own
  // stats_on_ gate) -- calling print_reduced() with the advertised
  // `nm = nullptr` default (or from a caller/test that never wired either)
  // leaves every locality field at 0 while `msgs` etc. are genuinely
  // nonzero, and the check would abort SPURIOUSLY on a phase that was never
  // asked to classify anything, not on a real accounting bug. This is the
  // same coupling every call site in this codebase already has (rbdmk.cpp
  // passes the SAME `&nodemap_` both into the channels' set_nodemap() and
  // into this function's `nm`), so gating on it here is not a new
  // assumption, just making an implicit one checkable.
  // inject/scatter get the MSGS HALF ONLY here [FATAL BUG note, found by
  // the Task 2 diagnosis run's first real multi-rank RBDMK_TREE_STATS=1
  // production invocation -- test_treenode.cpp's own single-channel
  // synthetic pipeline never triggers this, see below]: RbdmkTreeComm<T>::
  // leaf_round_done() rewrites `bytes`/`data_bytes` (and their _recv twins)
  // on THESE two phases' RbdmkTreeStats copies into a PER-CHANNEL
  // ATTRIBUTION -- "PRIMARY: bytes := ctl_bytes + this channel's own data;
  // SECONDARY: bytes := this channel's own data, locality fields left at 0
  // from reset()" (see that function's own doc comment) -- so that summing
  // the two channels' printed "bytes" columns reproduces the true fused
  // wire total. bytes_local/intra/inter, however, are copied VERBATIM from
  // the shared RbdmkLeafTransport's phase for the primary channel (the
  // TRUE, un-attributed wire classification) and are left at 0 (from
  // reset()) for the secondary -- so for BOTH channels,
  // bytes_local+intra+inter no longer equals the (deliberately smaller,
  // for primary; deliberately nonzero-but-locality-blind, for secondary)
  // `.bytes` this rewrite produces, EVERY time more than one channel is
  // actually fused (i.e. every real two-channel production run; never in
  // test_treenode.cpp's own fixtures, which build an UNFUSED, single-
  // channel RbdmkTreeComm and so never exercise this rewrite at all).
  //
  // msgs_local+intra+inter == msgs, however, DOES still hold here: msgs/
  // msgs_recv are never touched by leaf_round_done() -- the primary
  // channel gets them verbatim-copied from the shared transport phase
  // (`dst = src` before the bytes fields are overwritten) and every
  // secondary gets them all zeroed together by `dst.reset()` (0+0+0==0,
  // trivially) -- so this half is valid on both channels of a fused pair
  // and is worth keeping checked here rather than dropped along with the
  // invalid bytes half it was found next to. check_locality_accounting()'s
  // `check_bytes` parameter (see its header doc) exists for exactly this:
  // pass false to check ONLY msgs/msgs_recv/edges. The CORRECT bytes check
  // for inject/scatter still runs once, against the shared, un-attributed
  // RbdmkLeafTransport phase directly, from RBDMK::tree_stats_report()
  // (see that function) -- up/lat/down are unaffected by any of this (they
  // are per-channel by construction, no leaf-transport fusion at that
  // layer) and keep getting the full msgs+bytes check here exactly as
  // before.
  if (nm) {
    inject.check_locality_accounting("inject", /*check_bytes=*/false);
    for (size_t l = 0; l < up.size(); ++l) up[l].check_locality_accounting("up");
    for (size_t l = 0; l < lat.size(); ++l) lat[l].check_locality_accounting("lat");
    for (size_t l = 0; l < down.size(); ++l) down[l].check_locality_accounting("down");
    scatter.check_locality_accounting("scatter", /*check_bytes=*/false);
  }

  long long nl[3] = {(long long) up.size(), (long long) lat.size(), (long long) down.size()};
  long long ng[3];
  MPI_Allreduce(nl, ng, 3, MPI_LONG_LONG, MPI_MAX, comm);
  const int nup = (int) ng[0], nlat = (int) ng[1], ndown = (int) ng[2];
  const int nph = 2 + nup + nlat + ndown;    // inject, up*, lat*, down*, scatter

  // 6 scalars + the producer histogram + the 24-entry O2 block (see O2X
  // below -- entry 23 is D14's calibration uncertainty, not an O2 quantity,
  // appended here for the same reason o[22] was).
  const int NGO2 = 24;
  const int NG = 6 + PROD_BINS + NGO2;
  std::vector<long long> loc((size_t) nph * PhaseRed::N + NG, 0);
  int slot = 0;
  static const RbdmkTreePhase kEmptyPhase;
  std::vector<const RbdmkTreePhase *> phases;    // same order as put() below, for the D11 merges
  phases.reserve((size_t) nph);
  auto put = [&](const RbdmkTreePhase &p) {
    fill_phase(loc.data() + (size_t) (slot++) * PhaseRed::N, p);
    phases.push_back(&p);
  };
  put(inject);
  for (int l = 0; l < nup; ++l) put(l < (int) up.size() ? up[(size_t) l] : kEmptyPhase);
  for (int l = 0; l < nlat; ++l) put(l < (int) lat.size() ? lat[(size_t) l] : kEmptyPhase);
  for (int l = 0; l < ndown; ++l) put(l < (int) down.size() ? down[(size_t) l] : kEmptyPhase);
  put(scatter);
  long long *g = loc.data() + (size_t) nph * PhaseRed::N;
  g[0] = touched_leaves;
  g[1] = owned_leaves;
  g[2] = split_leaves;
  g[3] = parent_orphans;
  g[4] = footprint_bytes;
  // MAX ENDPOINT LOAD needs this rank's (sent + received) over the WHOLE step:
  // the max of the per-phase maxima would be wrong, because the worst rank of one
  // phase need not be the worst rank of another. So the per-rank total is formed
  // HERE, before the reduction, and MAX-reduced as a single quantity.
  g[5] = 0;
  for (int i = 0; i < nph; ++i) g[5] += loc[(size_t) i * PhaseRed::N + PhaseRed::LOAD];
  for (int b = 0; b < PROD_BINS; ++b) g[6 + b] = prod_hist[b];
  // ---- O2X: the §18 cached-membership block -------------------------------
  // Same two reductions as everything else; each field then reads whichever of
  // MAX / SUM answers its question. Ratios are formed from the reduced counts
  // at print time, never stored, so they cannot disagree with them.
  long long *o = g + 6 + PROD_BINS;
  o[0] = cached_leaves;
  o[1] = active_leaves;
  o[2] = added_leaves;
  o[3] = removed_leaves;
  o[4] = layout_rebuilds;
  o[5] = rebuild_count;
  o[6] = rebuild_steps;
  o[7] = epoch_steps;
  o[8] = discovery_edges;
  o[9] = (long long) (1e9 * t_rebuild);
  o[10] = inject.ctl_msgs;
  o[11] = inject.ctl_bytes;
  o[12] = inject.data_msgs;
  o[13] = inject.data_bytes;
  o[14] = inject.id_words;
  o[15] = scatter.ctl_msgs;
  o[16] = scatter.ctl_bytes;
  o[17] = scatter.data_msgs;
  o[18] = scatter.data_bytes;
  o[19] = scatter.id_words;
  o[20] = inject.empties;
  o[21] = scatter.empties;
  // The leaf densify + Q(lv) deliver duration, in ns so it rides the same
  // long long reduction as everything else. It is not an O2 quantity; it lives
  // here only because appending to this block leaves the PHASE indices (inject
  // at 0, scatter at nph-1) undisturbed.
  o[22] = (long long) (1e9 * t_leaf);
  // D14 [C14]: this rank's calibration uncertainty (ns), MAX-reduced below so
  // the printed cross-rank skew/span numbers carry the WORST uncertainty in
  // play, never the best case. -1 (not 0 -- a real calibration can be exact
  // to the ns) when no calibration was wired at all.
  o[23] = calib ? (long long) (1e9 * calib->uncertainty) : -1;

  std::vector<long long> vmax(loc.size(), 0), vsum(loc.size(), 0), vmin(loc.size(), 0);
  MPI_Allreduce(loc.data(), vmax.data(), (int) loc.size(), MPI_LONG_LONG, MPI_MAX, comm);
  MPI_Allreduce(loc.data(), vsum.data(), (int) loc.size(), MPI_LONG_LONG, MPI_SUM, comm);
  // D14: a THIRD reduction, MIN, so the FIRST_POST_NS column can report the
  // earliest (not just the latest) rank -- the max-min spread is the
  // cross-rank skew §15 asks for. Diagnostic-only, once per run, like the
  // two reductions above; not a new per-step collective.
  MPI_Allreduce(loc.data(), vmin.data(), (int) loc.size(), MPI_LONG_LONG, MPI_MIN, comm);

  // ---- D11/C12: exact per-message size distribution, merged across every
  // rank -- COLLECTIVE (one Gather + one Gatherv per phase per direction), so
  // it must run here, before the rank-0-only early return below, even though
  // only rank 0 ever uses the merged result.
  std::vector<SizeStats> sz_send((size_t) nph), sz_recv((size_t) nph);
  for (int i = 0; i < nph; ++i) {
    sz_send[(size_t) i] = merged_size_stats(phases[(size_t) i]->size_hist_send, comm, myrank);
    sz_recv[(size_t) i] = merged_size_stats(phases[(size_t) i]->size_hist_recv, comm, myrank);
  }

  // ---- D11/R6/§15: max-per-node injection bytes/messages. A plain Allreduce
  // cannot express "sum per node, then max over nodes", so this is the ONE
  // extra collective the §15 scalars need -- an Allgather of two longs per
  // rank, at report time (once per run), never per step. Skipped (both stay
  // 0) when no node map was provided, so every pre-D11 caller keeps working.
  long long node_max_inj_bytes = 0, node_max_inj_msgs = 0;
  if (nm) {
    long long mine[2] = {inject.bytes + inject.bytes_recv, inject.msgs + inject.msgs_recv};
    std::vector<long long> allg((size_t) nranks * 2, 0);
    MPI_Allgather(mine, 2, MPI_LONG_LONG, allg.data(), 2, MPI_LONG_LONG, comm);
    if (myrank == 0) {
      std::vector<long long> per_node_bytes((size_t) nm->nnodes(), 0);
      std::vector<long long> per_node_msgs((size_t) nm->nnodes(), 0);
      for (int r = 0; r < nranks; ++r) {
        const int nd = nm->node_of(r);
        per_node_bytes[(size_t) nd] += allg[(size_t) r * 2 + 0];
        per_node_msgs[(size_t) nd] += allg[(size_t) r * 2 + 1];
      }
      for (long long v : per_node_bytes) node_max_inj_bytes = std::max(node_max_inj_bytes, v);
      for (long long v : per_node_msgs) node_max_inj_msgs = std::max(node_max_inj_msgs, v);
    }
  }

  if (myrank != 0 || !fp) return;

  const long long *gx = vmax.data() + (size_t) nph * PhaseRed::N;
  const long long *gs = vsum.data() + (size_t) nph * PhaseRed::N;

  std::fprintf(fp,
               "\nRBDMK tree comm metrics [%s]  (LAST STEP of the run, %d ranks; sums are over "
               "ranks, maxima are over ranks)\n",
               label, nranks);
  std::fprintf(fp,
               "  %-8s %6s %6s %12s %12s %10s %10s %12s %12s %12s %7s %6s %6s %12s %12s %8s\n",
               "phase", "peers", "peers", "msgs", "msgs", "blocks", "blocks", "bytes", "bytes",
               "bytes", "imbal", "fanin", "fanout", "edge/src", "edge/src", "t_ms");
  std::fprintf(fp,
               "  %-8s %6s %6s %12s %12s %10s %10s %12s %12s %12s %7s %6s %6s %12s %12s %8s\n",
               "", "max", "sum", "sent sum", "recv sum", "sum", "max", "sent sum", "sent max",
               "recv max", "max/mean", "max", "max", "local sum", "remote sum", "max");

  // D11: t_ms is now the SUM of six separately-tracked ns fields rather than
  // one pre-summed field, so the columns below can be grown individually.
  auto tms = [&](const long long *mx) {
    return 1e-6 *
        (double) (mx[PhaseRed::T_LOCAL_NS] + mx[PhaseRed::T_PACK_NS] + mx[PhaseRed::T_POST_NS] +
                  mx[PhaseRed::T_WAIT_NS] + mx[PhaseRed::T_TEST_NS] + mx[PhaseRed::T_UNPACK_NS]);
  };
  auto row = [&](const char *name, int idx) {
    const long long *mx = vmax.data() + (size_t) idx * PhaseRed::N;
    const long long *sm = vsum.data() + (size_t) idx * PhaseRed::N;
    const long long *mn = vmin.data() + (size_t) idx * PhaseRed::N;
    const double mean = (double) sm[PhaseRed::BYTES] / (double) nranks;
    const double imb = mean > 0.0 ? (double) mx[PhaseRed::BYTES] / mean : 0.0;
    std::fprintf(fp,
                 "  %-8s %6lld %6lld %12lld %12lld %10lld %10lld %12lld %12lld %12lld %7.2f %6lld "
                 "%6lld %12lld %12lld %8.3f\n",
                 name, mx[PhaseRed::PEERS], sm[PhaseRed::PEERS], sm[PhaseRed::MSGS],
                 sm[PhaseRed::MSGS_R], sm[PhaseRed::NODES], mx[PhaseRed::NODES],
                 sm[PhaseRed::BYTES], mx[PhaseRed::BYTES],
                 mx[PhaseRed::BYTES_R], imb, mx[PhaseRed::FANIN], mx[PhaseRed::FANOUT],
                 sm[PhaseRed::EDGE_L], sm[PhaseRed::EDGE_R], tms(mx));
    // D11: the timer breakdown (all six, separately), the locality split
    // (send + recv), the locality-split edge counts, and the exact merged
    // payload-size percentiles -- one extra line per phase rather than
    // widening the fixed table above past readability.
    std::fprintf(fp,
                 "  %-8s   t_ms local/pack/post/wait/test/unpack(max) "
                 "%.3f/%.3f/%.3f/%.3f/%.3f/%.3f  loc(sum) local/intra/inter msg "
                 "%lld/%lld/%lld B %lld/%lld/%lld (intra-offsock %lld, intra-socket-unknown "
                 "%lld)  edges(sum) intra/inter %lld/%lld\n",
                 name, 1e-6 * (double) mx[PhaseRed::T_LOCAL_NS],
                 1e-6 * (double) mx[PhaseRed::T_PACK_NS], 1e-6 * (double) mx[PhaseRed::T_POST_NS],
                 1e-6 * (double) mx[PhaseRed::T_WAIT_NS], 1e-6 * (double) mx[PhaseRed::T_TEST_NS],
                 1e-6 * (double) mx[PhaseRed::T_UNPACK_NS], sm[PhaseRed::MSGS_LOCAL],
                 sm[PhaseRed::MSGS_INTRA], sm[PhaseRed::MSGS_INTER], sm[PhaseRed::BYTES_LOCAL],
                 sm[PhaseRed::BYTES_INTRA], sm[PhaseRed::BYTES_INTER],
                 sm[PhaseRed::MSGS_INTRA_OFFSOCK], sm[PhaseRed::MSGS_INTRA_UNKSOCK],
                 sm[PhaseRed::EDGE_INTRA], sm[PhaseRed::EDGE_INTER]);
    // D14 [C14]: cross-rank first-post SKEW (max - min FIRST_POST_NS) and
    // phase SPAN (max LAST_COMPLETE_NS - min FIRST_POST_NS), only on phases
    // that populate the fields (lateral, scatter -- FIRST_POST_NS == 0 on
    // every uninstrumented phase, and a real MPI_Wtime() reading is never
    // exactly 0). The calibration UNCERTAINTY (worst over ranks) is printed
    // on the SAME line, explicitly, every time -- never a bare number that
    // could be mistaken for exact synchronization.
    //
    // [REVIEW FIX] BOTH mx AND mn must be nonzero, not just mx. kEmptyPhase
    // (the level-count padding a rank with FEWER up/lat/down levels than
    // the cross-rank max contributes for the missing trailing levels, just
    // above in this function) is all-zero, INCLUDING FIRST_POST_NS -- so a
    // padded slot's 0 is not "neutral" under MIN the way it is under the
    // MAX/SUM reductions everywhere else in this table (0 never wins a MAX
    // or contributes falsely to a SUM, but 0 unconditionally wins a MIN
    // against any real, positive calibrated timestamp). Checking mx alone
    // does not catch this: mx could be genuinely nonzero (a real rank DID
    // populate this level) while mn is 0 from a padded rank, which would
    // print a "skew" of mx itself -- the padding rank's absence
    // masquerading as a real, enormous cross-rank disagreement. This is
    // believed UNREACHABLE for lat[]/scatter today (nlev_ is shared
    // geometry, identical on every rank, so no rank is ever actually
    // padded for THESE two phases in current production usage) but the
    // check costs nothing and removes the failure mode outright rather
    // than resting on that invariant continuing to hold under a future
    // change.
    if (calib && mx[PhaseRed::FIRST_POST_NS] != 0 && mn[PhaseRed::FIRST_POST_NS] != 0) {
      const long long unc_ns = gx[6 + PROD_BINS + 23];
      std::fprintf(fp,
                   "  %-8s   D14 first-post skew(max-min) %.3f us  phase span(last_complete_max - "
                   "first_post_min) %.3f us  [calibration uncertainty +/- %.3f us, worst rank]\n",
                   name, 1e-3 * (double) (mx[PhaseRed::FIRST_POST_NS] - mn[PhaseRed::FIRST_POST_NS]),
                   1e-3 * (double) (mx[PhaseRed::LAST_COMPLETE_NS] - mn[PhaseRed::FIRST_POST_NS]),
                   unc_ns >= 0 ? 1e-3 * (double) unc_ns : -1.0);
    }
    const SizeStats &ss = sz_send[(size_t) idx], &sr = sz_recv[(size_t) idx];
    if (ss.n > 0 || sr.n > 0)
      std::fprintf(fp,
                   "  %-8s   size(send,merged) n=%lld min=%lld med=%lld mean=%.1f p90=%lld "
                   "p99=%lld max=%lld    size(recv,merged) n=%lld min=%lld med=%lld mean=%.1f "
                   "p90=%lld p99=%lld max=%lld\n",
                   name, ss.n, ss.mn, ss.med, ss.mean, ss.p90, ss.p99, ss.mx, sr.n, sr.mn, sr.med,
                   sr.mean, sr.p90, sr.p99, sr.mx);
  };
  char pname[16];
  int idx = 0;
  row("inject", idx++);
  // The leaf densify + Q(lv) deliver, which sits between inject and up0 and moves no bytes.
  // Its counting columns are structurally zero, but it gets a row rather than a footnote so
  // that the t_ms column stays a complete decomposition of the pipeline AT EVERY DEPTH -- at
  // nlev == 1 there is no up0 row for it to hide in, and that is the production depth. Printed
  // with the same 16 fields as every other row so a column-count parser reads it as a phase.
  std::fprintf(fp,
               "  %-8s %6d %6d %12d %12d %10d %10d %12d %12d %12d %7.2f %6d %6d %12d %12d %8.3f\n",
               "leafdns", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0, 0, 0, 0,
               1e-6 * (double) gx[6 + PROD_BINS + 22]);
  for (int l = 0; l < nup; ++l) {
    std::snprintf(pname, sizeof(pname), "up%d", l);
    row(pname, idx++);
  }
  for (int l = 0; l < nlat; ++l) {
    std::snprintf(pname, sizeof(pname), "lat%d", l);
    row(pname, idx++);
  }
  for (int l = 0; l < ndown; ++l) {
    std::snprintf(pname, sizeof(pname), "down%d", l);
    row(pname, idx++);
  }
  row("scatter", idx++);
  // The one place the columns do not share a convention, said out loud rather than left for a
  // reader to trip over: peers/msgs/bytes count WIRE traffic only, because self-delivery is a
  // local copy, while fanin/fanout are per-slot block counts that include the self slot. So
  // "peers 0, fanout 64" is not a contradiction -- it is a phase that delivered all 64 of its
  // blocks to itself, which is exactly what an aligned rank grid does to leaf injection.
  std::fprintf(fp,
               "  NOTE     peers/msgs/bytes exclude self-delivery (a local copy, never the "
               "wire); fanin/fanout include the self slot.\n");
  // `blocks` is RbdmkTreePhase::nodes, and its population is phase-specific by design (see the
  // field's documentation in rbdmk_tree_comm.h). Printing one column under one heading without
  // saying which population each row counts would be worse than not printing it: `lat` is
  // §17's "unique source blocks sent" -- a block feeding several of a peer's targets crosses
  // the wire ONCE and is counted once -- while `inject`/`scatter` are receive-side delivery
  // counts and `up`/`down` are send-side node counts.
  std::fprintf(fp,
               "  NOTE     `blocks` is per-phase: inject/scatter = payload blocks DELIVERED to "
               "this rank; up/down = nodes SENT; lat = UNIQUE SOURCE BLOCKS SENT (a block "
               "feeding several of a peer's targets crosses the wire once).\n");
  // Said out loud because the column invites exactly one arithmetic mistake. Every row's t_ms
  // is that phase's SIX DISJOINT timers added up (local compute + pack + post + wait + test +
  // unpack -- D11 split post out of what used to be charged to wait, and added test, which is
  // always 0 today), so the rows partition the step and adding the column down is meaningful --
  // but each entry is a MAX over ranks, and the worst rank of one phase need not be the worst
  // rank of another, so the sum is an upper bound on the step, not the step.
  std::fprintf(fp,
               "  NOTE     t_ms is (local + pack + post + wait + test + unpack), disjoint, per "
               "phase -- the rows partition the step. Each entry is a max over ranks, so their "
               "sum bounds the step from above rather than equalling it.\n");
  std::fprintf(fp,
               "  NOTE     loc(sum)/edges(sum) are SUMS over ranks (a volume), unlike the t_ms "
               "columns above them (a max); size(...,merged) percentiles are EXACT, merged "
               "across every rank via one Gatherv per phase per direction, at report time.\n");

  // ---- totals -------------------------------------------------------------
  long long tot_msgs = 0, tot_bytes = 0;
  for (int i = 0; i < nph; ++i) {
    const long long *sm = vsum.data() + (size_t) i * PhaseRed::N;
    tot_msgs += sm[PhaseRed::MSGS];
    tot_bytes += sm[PhaseRed::BYTES];
  }
  const long long maxload = gx[5];

  std::fprintf(fp,
               "  TOTAL    MPI messages %lld   MPI bytes %lld (%.3f MB)   max endpoint load "
               "%lld B (%.3f MB)\n",
               tot_msgs, tot_bytes, 1e-6 * (double) tot_bytes, maxload, 1e-6 * (double) maxload);
  // ---- D11/R6/§15: per-benchmark SCALARS, normal stats mode (no verbose
  // matrices needed) -- aggregate inter-node traffic this step, and (with a
  // node map) the worst-loaded PHYSICAL/fake node's injection share.
  {
    long long agg_inter_bytes = 0, agg_inter_msgs = 0;
    for (int i = 0; i < nph; ++i) {
      agg_inter_bytes += vsum[(size_t) i * PhaseRed::N + PhaseRed::BYTES_INTER];
      agg_inter_msgs += vsum[(size_t) i * PhaseRed::N + PhaseRed::MSGS_INTER];
    }
    // NAMED "channel phases" SINCE TASK 4, and the rename is the fix, not
    // cosmetics: this sum runs over THIS RbdmkTreeStats' phases only, and under
    // `tree_scatter node` the leaf scatter's inter-node traffic is NOT in them
    // -- it is in the relay's own G/T/D phases (departure (b)). A cell that read
    // this line as "the run's inter-node bytes" under node mode under-reported
    // by ~3x (measured: 329,188 printed where the honest total is 538,936, which
    // turns a true -14.4% inter-node byte change into a printed -47.7% "win").
    // That is the [R6] scalar Task 8's acceptance arithmetic uses, so the line
    // now says what it covers and rbdmk_tree_report_section15_total() prints the
    // complete figure next to it.
    std::fprintf(fp,
                 "  SECTION15 aggregate inter-node bytes %lld (%.3f MB)  messages %lld  "
                 "[channel phases only -- under tree_scatter node the relay's stages are extra; "
                 "the complete figure is the TOTAL line]\n",
                 agg_inter_bytes, 1e-6 * (double) agg_inter_bytes, agg_inter_msgs);
    if (nm)
      std::fprintf(fp,
                   "  SECTION15 max-per-node injection bytes %lld (%.3f MB)  messages %lld  "
                   "(%d nodes)\n",
                   node_max_inj_bytes, 1e-6 * (double) node_max_inj_bytes, node_max_inj_msgs,
                   nm->nnodes());
    else
      std::fprintf(fp,
                   "  SECTION15 max-per-node injection: no node map provided -- skipped\n");
  }
  std::fprintf(fp,
               "  MEMORY   channel footprint/rank: max %lld B (%.3f MB), sum %lld B (%.3f MB)\n",
               gx[4], 1e-6 * (double) gx[4], gs[4], 1e-6 * (double) gs[4]);
  std::fprintf(fp,
               "  LEAVES   touched sum %lld (max/rank %lld)   owned sum %lld   split sum %lld   "
               "parent-orphans sum %lld\n",
               gs[0], gx[0], gs[1], gs[2], gs[3]);

  // Producer count distribution == consumers-per-leaf distribution (see the
  // header): one histogram, printed once, over every owned leaf in the world.
  long long nleaf = 0;
  for (int b = 0; b < PROD_BINS; ++b) nleaf += gs[6 + b];
  int pmin = -1, pmax_ = -1, pmed = -1;
  long long cum = 0;
  for (int b = 0; b < PROD_BINS; ++b) {
    if (gs[6 + b] == 0) continue;
    if (pmin < 0) pmin = b;
    pmax_ = b;
    const long long before = cum;
    cum += gs[6 + b];
    if (pmed < 0 && before < (nleaf + 1) / 2 && cum >= (nleaf + 1) / 2) pmed = b;
  }
  std::fprintf(fp, "  PRODUCERS/LEAF (== consumers/leaf) over %lld owned leaves: min %d med %d "
                   "max %d%s   hist",
               nleaf, pmin, pmed, pmax_, pmax_ == PROD_BINS - 1 ? "+" : "");
  for (int b = 0; b < PROD_BINS; ++b)
    if (gs[6 + b]) std::fprintf(fp, " %d%s:%lld", b, b == PROD_BINS - 1 ? "+" : "", gs[6 + b]);
  std::fprintf(fp, "\n");

  // ---- O2: the cached-membership table (§18) -------------------------------
  const long long *ox = gx + 6 + PROD_BINS, *os = gs + 6 + PROD_BINS;
  const double stale_ratio = os[1] > 0 ? (double) (os[0] - os[1]) / (double) os[1] : 0.0;
  std::fprintf(fp,
               "  O2 LAYOUT  cached %lld (max/rank %lld)  active %lld  stale %lld "
               "(stale/active %.3f)  added %lld  removed %lld\n",
               os[0], ox[0], os[1], os[0] - os[1], stale_ratio, os[2], os[3]);
  std::fprintf(fp,
               "  O2 EPOCH   epoch length %lld steps  rebuilds this step %lld  cumulative %lld "
               "over %lld steps (%.3f ms max/rank)  edges still in DISCOVERY %lld\n",
               ox[7], os[4], os[5], ox[6], 1e-6 * (double) ox[9], os[8]);
  // CONTROL vs DATA. `ctl msgs` are the EMPTY envelopes (a message with no
  // payload at all); `ctl bytes` are headers + id words over EVERY envelope.
  // `ids` is the fast-path assertion: on an unchanged-membership step it is 0.
  {
    struct { const char *nm; int b; int ph; } rows[2] = {{"inject", 10, 0}, {"scatter", 15, nph - 1}};
    for (int r = 0; r < 2; ++r) {
      const int b = rows[r].b;
      const long long msgs = os[b] + os[b + 2];
      const long long bytes = os[b + 1] + os[b + 3];
      const long long blocks = vsum[(size_t) rows[r].ph * PhaseRed::N + PhaseRed::NODES];
      std::fprintf(fp,
                   "  O2 %-8s msgs %lld (ctl/EMPTY %lld, data %lld)  bytes %lld "
                   "(ctl %lld, data %lld)  id words %lld  blocks/msg %.2f  bytes/msg %.1f\n",
                   rows[r].nm, msgs, os[b], os[b + 2], bytes, os[b + 1], os[b + 3], os[b + 4],
                   msgs > 0 ? (double) blocks / (double) msgs : 0.0,
                   msgs > 0 ? (double) bytes / (double) msgs : 0.0);
    }
  }
  std::fprintf(fp,
               "  O2 MAXRANK inject msgs %lld bytes %lld   scatter msgs %lld bytes %lld\n",
               vmax[(size_t) 0 * PhaseRed::N + PhaseRed::MSGS],
               vmax[(size_t) 0 * PhaseRed::N + PhaseRed::BYTES],
               vmax[(size_t) (nph - 1) * PhaseRed::N + PhaseRed::MSGS],
               vmax[(size_t) (nph - 1) * PhaseRed::N + PhaseRed::BYTES]);
}

// ---------------------------------------------------------------------------
// RbdmkTreeSchedule
// ---------------------------------------------------------------------------

void RbdmkTreeSchedule::die(const char *what) const
{
  std::fprintf(stderr, "RBDMK tree schedule FATAL (rank %d): %s\n", myrank_, what);
  std::fflush(stderr);
  MPI_Abort(comm_ == MPI_COMM_NULL ? MPI_COMM_WORLD : comm_, 1);
  std::abort();    // MPI_Abort is not declared noreturn everywhere
}

// ---------------------------------------------------------------------------
// D8 -- the reduced tree communicator
// ---------------------------------------------------------------------------

void RbdmkTreeSchedule::free_tree_comm()
{
  if (tree_comm_ != MPI_COMM_NULL) MPI_Comm_free(&tree_comm_);
  tree_comm_ = MPI_COMM_NULL;
  owners_ = false;
  red_no_participate_ = false;
  tsize_ = 0;
  w2t_.clear();
  t2w_.clear();
}

RbdmkTreeSchedule::~RbdmkTreeSchedule()
{
  // See the header: freeing a communicator after MPI_Finalize() is illegal and
  // the only symptom is a nonzero exit code long after the gate printed PASSED.
  int fin = 0;
  MPI_Finalized(&fin);
  if (fin) return;
  free_tree_comm();
}

void RbdmkTreeSchedule::set_tree_ranks_owners(bool on)
{
  if (!g_) throw std::runtime_error("RbdmkTreeSchedule::set_tree_ranks_owners before init");
  // MY OWN predicate, re-derived on every call. It is recorded even in world
  // mode, because skip_tree_stages() is the only thing that reads it and a mode
  // flip must not need a second source of truth.
  const bool own_now = g_->owns_any_tree_work(mycart_);
  if (owners_ && own_now != owns_)
    die("set_tree_ranks_owners: my own D8 tree-work predicate CHANGED while the reduced "
        "communicator was live. The predicate reads (nroot, nlev, procgrid) only, so this is "
        "either a geometry that moved without an init() or a predicate that has acquired a "
        "coverage dependency -- and in both cases tree_comm_'s membership is now stale, which is "
        "a deadlock in the next stage");
  owns_ = own_now;
  if (!on) {
    free_tree_comm();
    return;
  }
  // IDEMPOTENT: same geometry, same predicate, same set. No collective.
  if (owners_) return;

  // ---- the LOCAL membership table, from geometry alone ---------------------
  // Ascending in WORLD rank, which is exactly the ordering MPI_Comm_split
  // produces for key = world rank -- that agreement is what makes the table a
  // translation for tree_comm_ and not merely a list, and it is CHECKED below
  // rather than trusted.
  const int nw = (int) rank_map_.size();
  w2t_.assign((size_t) nw, -1);
  t2w_.clear();
  {
    // cart -> owns, then walked in WORLD rank order (rank_map_ is a permutation
    // of [0,nw), verified in init(), so this inverse walk is total).
    std::vector<char> own_of_rank((size_t) nw, 0);
    for (int c = 0; c < nw; ++c)
      if (g_->owns_any_tree_work(c)) own_of_rank[(size_t) rank_map_[(size_t) c]] = 1;
#ifdef RBDMK_RED_TREECOMM_SPLIT
    // RED: drop the HIGHEST-numbered VALID owner from the SPLIT (not merely from
    // participation -- that is RBDMK_RED_TREECOMM's job). Applied identically on
    // every rank, so the split itself stays consistent and the ONLY observable is
    // that a rank the SCHEDULES still name as a peer has no tree rank at all --
    // which stage_rank()'s named peer guard must catch.
    for (int r = nw - 1; r >= 0; --r)
      if (own_of_rank[(size_t) r]) {
        own_of_rank[(size_t) r] = 0;
        if (myrank_ == 0)
          std::fprintf(stderr,
                       "RBDMK RED-TREECOMM-SPLIT: dropping VALID tree owner world rank %d from "
                       "the tree_comm_ split\n",
                       r);
        break;
      }
#endif
    for (int r = 0; r < nw; ++r)
      if (own_of_rank[(size_t) r]) {
        w2t_[(size_t) r] = (int) t2w_.size();
        t2w_.push_back(r);
      }
    // My own membership must agree with the table built from every cart, or the
    // two readings of one predicate disagree.
    const bool tbl = w2t_[(size_t) myrank_] >= 0;
#ifdef RBDMK_RED_TREECOMM_SPLIT
    owns_ = tbl;    // the dropped owner also stops participating, by the table
#else
    if (tbl != owns_)
      die("set_tree_ranks_owners: the D8 predicate read for MY cart disagrees with the same "
          "predicate read for every cart -- one of the two readings of owns_any_tree_work() is "
          "wrong");
#endif
  }
  tsize_ = (int) t2w_.size();

#ifdef RBDMK_RED_TREECOMM
  // RED-TREECOMM: remove ONE VALID OWNER from PARTICIPATION -- not from the
  // split, not from the translation, not from the schedules. Everything about
  // tree_comm_ stays consistent on every rank; the victim just returns early from
  // every stage body, so its peers wait for messages that will never be sent. The
  // deliberately chosen victim is the HIGHEST-numbered owner, identically on every
  // rank, and it reports its own stage-peer count so a VACUOUS injection (an owner
  // nobody exchanges with) is visible rather than silently passing as "the RED did
  // not fire".
  if (tsize_ >= 2 && myrank_ == t2w_.back()) {
    red_no_participate_ = true;
    long long peers = 0;
    for (const UpLevel &u : up_) peers += (long long) (u.sends.size() + u.recvs.size());
    for (const LatLevel &l : lat_) peers += (long long) (l.sends.size() + l.recvs.size());
    for (const DownLevel &d : down_) peers += (long long) (d.sends.size() + d.recvs.size());
    if (peers > 0)
      std::fprintf(stderr,
                   "RBDMK RED-TREECOMM: world rank %d is a VALID tree owner (tree rank %d of %d) "
                   "with %lld stage peer entries and is NOW REFUSING TO PARTICIPATE -- its peers "
                   "must hit the stage watchdog\n",
                   myrank_, tsize_ - 1, tsize_, peers);
    else
      std::fprintf(stderr,
                   "RBDMK RED-TREECOMM: *** NOT INJECTED *** world rank %d owns tree work but has "
                   "ZERO stage peer entries, so nobody is waiting for it and dropping its "
                   "participation cannot be observed. Pin the cell to a geometry where the highest "
                   "owner has peers.\n",
                   myrank_);
    std::fflush(stderr);
  } else if (tsize_ < 2) {
    if (myrank_ == 0)
      std::fprintf(stderr,
                   "RBDMK RED-TREECOMM: *** NOT INJECTED *** only %d rank owns tree work, so there "
                   "is no peer to strand\n",
                   tsize_);
  }
#endif

  // ---- the ACTUAL split ----------------------------------------------------
  const int color = (w2t_[(size_t) myrank_] >= 0) ? 1 : MPI_UNDEFINED;
  MPI_Comm_split(comm_, color, myrank_, &tree_comm_);
  // THE GENERATION MOVES HERE AND NOWHERE ELSE: one bump per actual split, on
  // every rank of comm_ (member or not), so it is the collectively-consistent
  // identity of tree_comm_ that its handle value is not. See tree_comm_gen().
  ++split_gen_;
  owners_ = true;

  // ---- and the CHECK that the local table IS MPI's numbering ---------------
  // The whole no-communication argument rests on "key = world rank makes the
  // split ascending in world rank". That is a documented MPI property, but this
  // codebase has been bitten by independently-derived-and-assumed-equal often
  // enough (RbdmkNodeMap's node_of_ agreement check) that one epoch-time
  // Allgather over the SMALL communicator is worth having. Members only.
  if (tree_comm_ != MPI_COMM_NULL) {
    int tr = -1, ts = 0;
    MPI_Comm_rank(tree_comm_, &tr);
    MPI_Comm_size(tree_comm_, &ts);
    if (ts != tsize_ || tr != w2t_[(size_t) myrank_]) {
      char msg[320];
      std::snprintf(msg, sizeof(msg),
                    "set_tree_ranks_owners: MPI_Comm_split produced rank %d of %d but the local "
                    "geometry-derived table says rank %d of %d -- the world<->tree translation "
                    "would misroute every stage message",
                    tr, ts, w2t_[(size_t) myrank_], tsize_);
      die(msg);
    }
    std::vector<int> gathered((size_t) ts, -1);
    MPI_Allgather(&myrank_, 1, MPI_INT, gathered.data(), 1, MPI_INT, tree_comm_);
    for (int i = 0; i < ts; ++i)
      if (gathered[(size_t) i] != t2w_[(size_t) i]) {
        char msg[320];
        std::snprintf(msg, sizeof(msg),
                      "set_tree_ranks_owners: tree rank %d is world rank %d in MPI's numbering but "
                      "world rank %d in the locally-derived table -- the D8 translation is not a "
                      "translation",
                      i, gathered[(size_t) i], t2w_[(size_t) i]);
        die(msg);
      }
  }
}

int RbdmkTreeSchedule::stage_rank(int world_rank) const
{
  if (!owners_) return world_rank;
  const int t = (world_rank >= 0 && world_rank < (int) w2t_.size())
      ? w2t_[(size_t) world_rank]
      : -1;
  if (t < 0) {
    char msg[320];
    std::snprintf(msg, sizeof(msg),
                  "TREECOMM PEER FATAL: world rank %d appears in one of my tree stage schedules "
                  "but is NOT a member of tree_comm_ (%d of %d ranks). The schedules and the D8 "
                  "membership predicate are derived from the SAME geometry, so they cannot "
                  "legitimately disagree; every stage peer owns a representative by construction",
                  world_rank, tsize_, (int) w2t_.size());
    die(msg);
  }
  return t;
}

void RbdmkTreeSchedule::init(MPI_Comm comm, const RbdmkTreeGeom *g,
                             const std::vector<int> &rank_map, int mycart)
{
  if (!g) throw std::runtime_error("RbdmkTreeSchedule::init: null geometry");
  int sz = 0;
  MPI_Comm_size(comm, &sz);
  if ((int) rank_map.size() != g->nranks())
    throw std::runtime_error("RbdmkTreeSchedule::init: rank_map size != geometry rank count");
  if (sz != g->nranks())
    throw std::runtime_error("RbdmkTreeSchedule::init: comm size != geometry rank count");
  if (mycart < 0 || mycart >= (int) rank_map.size())
    throw std::runtime_error("RbdmkTreeSchedule::init: mycart out of range");
  // The map must be a PERMUTATION -- in particular INJECTIVE. Everything below
  // indexes peer state by cart and posts one message per peer rank; two carts
  // sharing an MPI rank would put two same-tag messages in flight between the
  // same pair of ranks and match them in the wrong order. That is a silent wrong
  // answer, not a crash, so it is a hard stop that NAMES THE COLLISION rather
  // than a bare "not a permutation".
  //
  // MPI_Abort, not throw: the condition is identical on every rank (the map is
  // an input, not a derived quantity), but a throw out of init() would unwind
  // one rank while the others went on to a collective and hung.
  {
    std::vector<int> owner(rank_map.size(), -1);
    for (size_t c = 0; c < rank_map.size(); ++c) {
      const int r = rank_map[c];
      if (r < 0 || r >= (int) rank_map.size()) {
        std::fprintf(stderr,
                     "RBDMK tree schedule FATAL: rank_map[%zu] = %d is outside [0,%zu)\n", c, r,
                     rank_map.size());
        std::fflush(stderr);
        MPI_Abort(comm, 1);
      }
      if (owner[(size_t) r] >= 0) {
        std::fprintf(stderr,
                     "RBDMK tree schedule FATAL: rank_map is not injective -- carts %d and %zu "
                     "both map to MPI rank %d. Every peer list here is built in cart space and "
                     "posts one message per peer RANK, so two carts on one rank would put two "
                     "same-tag messages in flight between the same pair and match them in the "
                     "wrong order.\n",
                     owner[(size_t) r], c, r);
        std::fflush(stderr);
        MPI_Abort(comm, 1);
      }
      owner[(size_t) r] = (int) c;
    }
  }

  // D8: init() is the ONE place the geometry can change, so the reduced tree
  // communicator -- whose membership is a function of that geometry -- must not
  // survive it. Dropped here (collective over the OLD tree_comm_, which every
  // rank that had one is leaving symmetrically); the caller re-arms the mode
  // afterwards through set_tree_ranks_owners(), which is where a fresh split is
  // decided against the NEW geometry.
  free_tree_comm();
  comm_ = comm;
  g_ = g;
  rank_map_ = rank_map;
  mycart_ = mycart;
  myrank_ = rank_map_[(size_t) mycart];
  owns_ = g->owns_any_tree_work(mycart);
  for (int d = 0; d < 3; ++d) {
    cov_lo_[d].assign((size_t) g->procs(d), 0);
    cov_hi_[d].assign((size_t) g->procs(d), 0);
    e_built_[d] = 0.0;
    extra_[d] = 0;
  }
  // ================= NOT FIXED, AND IT IS NOT A CORRECTNESS RISK [I18] =======
  // Re-derived 2026-08-13 after the first version of this note OVERSTATED it. The
  // corrected analysis is here in full, because the overstatement was the sort that
  // turns into a merge blocker.
  //
  // THE FACT: init() runs on every `run` command (RBDMK::setup()), so run 2's epoch
  // numbers REPEAT run 1's. `split_gen_` (:1777) got this branch's post-boxchange
  // rule -- "a monotone GENERATION ... never reset by init()" -- and `epoch_` did
  // not.
  //
  // WHAT THE EPOCH IS ACTUALLY CONSUMED FOR. Every comparison against
  // `s_->epoch()` in this file was enumerated. There are exactly four, and ALL FOUR
  // ARE `die()` REFUSALS, not rebuild triggers:
  //     RbdmkLeafTransport::round_prologue()   "...re-init the channel after a
  //     RbdmkTreeComm<T>::upward()              set_excursion() that returned true"
  //     RbdmkTreeComm<T>::lateral()
  //     RbdmkTreeComm<T>::downward()
  // plus one node-mode-only refusal on `lat_node_epoch_` in lateral(). NOT ONE OF
  // THEM REBUILDS ANYTHING. The FIRST version of this note claimed a monotone
  // `epoch_` would "flip five guards from SKIP to REBUILD" and add three collectives
  // per run. THAT WAS WRONG -- there is no such rebuild path to flip.
  //
  // THE ONLY SKIP-WHEN-EQUAL EPOCH CACHE IN THIS FILE is `lat_reported_epoch_`, the
  // §19 census de-duplication, which is DIAGNOSTIC and is fixed at its own site
  // (RbdmkTreeComm<T>::reset_report_dedup(), called from RBDMK::setup()).
  //
  // WHY NO STALE SCHEDULE CAN BE REUSED, on the default path or any other. Both
  // set_excursion() call sites are immediately followed by init_tree_channels() --
  // rbdmk.cpp:895->:896 in setup(), and :2114->:2119 in compute() under
  // `if (rebuilt)`. RbdmkTreeComm<T>::init() then REBUILDS every level-indexed
  // buffer from the current schedule (up_, Q_, I_, J_, ppart_, upsbuf_, uprbuf_,
  // latsbuf_, latrbuf_, latsrc_, dnsbuf_, dnrbuf_, stats_.lat, stats_.down) and
  // REASSIGNS sched_epoch_ = s_->epoch() in the same call. So
  // `sched_epoch_ == s_->epoch()` is an INVARIANT on every path, the four refusals
  // are unreachable by construction, and there is no lazy epoch-keyed rebuild for a
  // stale epoch number to suppress.
  //
  // MEASURED, because "unreachable by construction" is the reasoning this phase
  // keeps getting burned by. Two arms at np=12, `tree_ranks owners`, box scaled 1.2
  // (nroot 5->6, tree_comm membership 5->6 of 12), IDENTICAL coordinates and an
  // identical batch (rbdmk_seed is counter-based on the timestep):
  //     A  run 0 / change_box / run 0     -- schedule state CARRIED across a run
  //     B  change_box / run 0             -- state NEVER carried
  //   TREE      A vs B   relRMS 5.311e-08   max|df| 8.26e-05
  //   ADAPTIVE  A vs B   relRMS 5.309e-08   max|df| 8.34e-05   <-- CONTROL
  // The ADAPTIVE backend has no tree schedule, no channels and no epoch at all, and
  // it shows THE SAME difference to three significant figures. So the cross-run
  // delta is LAMMPS-level summation order (two exchange/borders rounds instead of
  // one), not schedule staleness -- and for scale, tree-vs-adaptive on the same
  // fresh start differ by only 6.5e-09, i.e. 8x LESS than either backend's own
  // two-run-vs-fresh delta. Both figures are below one FP32 ulp (1.19e-07).
  //   Independent check from the same runs: the near-field bridge guard
  //   (last_eval_missing(), live on the default vectorized path since C2) did not
  //   fire in any arm -- so no atom lost a leaf block, which is the shape a stale
  //   peer set would produce and is nothing like a 5e-08 reassociation.
  //
  // SO WHAT DOES THE RESET COST? Only that the four refusals are WEAKER across a
  // run boundary: if a future edit adds a third set_excursion() site without an
  // init_tree_channels() after it, the refusal still fires WITHIN a run (the epoch
  // bumps while sched_epoch_ does not) but could miss the case where run N+1's fresh
  // epoch coincides with run N's last one. That is a detector-weakening, the same
  // family as C2 -- worth closing, not worth blocking a merge.
  //
  // MAKING IT MONOTONE IS A BEHAVIOURAL NO-OP, which is the corrected conclusion:
  // init() reassigns sched_epoch_ on every epoch either way, so every comparison
  // above lands the same. Delete this line, and add to run_g4.sh's `boxchange` cells
  // an assertion that run 2's reported epoch is GREATER than run 1's -- that is the
  // gate, and it is a log assertion rather than a force comparison, because forces
  // cannot see this.
  epoch_ = 0;
  built_ = false;
  send_.clear();
  recv_.clear();
  recv_cells_.clear();
  send_cells_.clear();
  send_slot_.assign(rank_map_.size(), -1);
  recv_slot_.assign(rank_map_.size(), -1);
  prod_[0] = prod_[1] = prod_[2] = RbdmkWrapSet();
  owned_ = RbdmkTreeBox();
}

bool RbdmkTreeSchedule::set_excursion(const double e_norm[3])
{
  if (!g_) throw std::runtime_error("RbdmkTreeSchedule::set_excursion before init");
  const int lv = g_->near_leaf_level();

  // Pass 1: the GLOBAL containment test. Every slab of every axis, on every
  // rank, from the Allreduced e' alone -- see the header for why a per-rank
  // test is not merely wasteful but wrong. Nothing is mutated here, so a `false`
  // return leaves the schedule bit-identical.
  bool need = !built_;
  for (int d = 0; d < 3 && !need; ++d) {
    const int n = g_->ncell(lv, d), P = g_->procs(d);
    for (int s = 0; s < P; ++s) {
      // A slab already covering the WHOLE axis contains every possible range,
      // and it is stored canonically as [0,n) -- so the unwrapped endpoints of
      // a smaller range can legitimately fall outside it and the raw lo/hi
      // comparison would demand a spurious rebuild forever.
      if (cov_hi_[d][(size_t) s] - cov_lo_[d][(size_t) s] >= (long long) n) continue;
      long long lo = 0, hi = 0;
      rbdmk_tight_cell_range(n, P, s, e_norm[d], lo, hi);
      if (lo < cov_lo_[d][(size_t) s] || hi > cov_hi_[d][(size_t) s]) {
        need = true;
        break;
      }
    }
  }
  for (int d = 0; d < 3; ++d) e_built_[d] = e_norm[d];
  if (!need) return false;

  // Pass 2: grow the built coverage to the union of old and new. GROW, never
  // shrink: a shrinking excursion keeps the wider region, so the rebuild
  // sequence is monotone and a jittering excursion cannot make the schedule
  // oscillate (and cannot invalidate a channel's buffers on alternate steps).
  grown_slabs_ = 0;
  for (int d = 0; d < 3; ++d) {
    const int n = g_->ncell(lv, d), P = g_->procs(d);
    extra_[d] = 0;
    for (int s = 0; s < P; ++s) {
      long long lo = 0, hi = 0;
      const long long was_lo = cov_lo_[d][(size_t) s], was_hi = cov_hi_[d][(size_t) s];
      rbdmk_tight_cell_range(n, P, s, e_norm[d], lo, hi);
      if (built_) {
        if (cov_hi_[d][(size_t) s] - cov_lo_[d][(size_t) s] >= (long long) n) {
          lo = 0;    // already the whole axis; it never gives a cell back
          hi = n;
        } else {
          lo = std::min(lo, cov_lo_[d][(size_t) s]);
          hi = std::max(hi, cov_hi_[d][(size_t) s]);
          if (hi - lo > (long long) n) {    // re-canonicalize a grown whole axis
            lo = 0;
            hi = n;
          }
        }
      }
      if (built_ && (lo != was_lo || hi != was_hi)) ++grown_slabs_;
      cov_lo_[d][(size_t) s] = lo;
      cov_hi_[d][(size_t) s] = hi;
      // Cells beyond the nominal (excursion-free) slab range -- what the
      // rebuild report prints, and the §21.1 number the tight regions exist to
      // keep at 0-1 per face.
      const long long nlo = ((long long) s * n) / P;
      const long long nhi = ((long long) (s + 1) * n + P - 1) / P;
      const long long ex = (hi - lo) - (nhi - nlo);
      if (ex > (long long) extra_[d]) extra_[d] = (int) ex;
    }
  }
  build();
  built_ = true;
  ++epoch_;
  return true;
}

RbdmkTreeRange RbdmkTreeSchedule::axis_owned(int d, int slab) const
{
  int c[3] = {0, 0, 0};
  c[d] = slab;
  return g_->owned_box(g_->near_leaf_level(), g_->rank_id(c[0], c[1], c[2])).a[d];
}

RbdmkWrapSet RbdmkTreeSchedule::axis_producer(int d, int slab) const
{
  // The BUILT coverage, canonicalized. Read out of the table rather than
  // recomputed from e' so that every consumer of a region -- the send scan, the
  // recv scan, the stray-escape check, a peer's mirror of my region -- sees the
  // same set between rebuilds even if e' has moved since.
  const int n = g_->ncell(g_->near_leaf_level(), d);
  return rbdmk_wrap_range(cov_lo_[d][(size_t) slab], cov_hi_[d][(size_t) slab], n);
}

void RbdmkTreeSchedule::producer_region(int cart, RbdmkWrapSet w[3]) const
{
  int c[3];
  g_->rank_coords(cart, c);
  for (int d = 0; d < 3; ++d) w[d] = axis_producer(d, c[d]);
}

void RbdmkTreeSchedule::build()
{
  const int lv = g_->near_leaf_level();
  int mc[3];
  g_->rank_coords(mycart_, mc);
  for (int d = 0; d < 3; ++d) prod_[d] = axis_producer(d, mc[d]);
  owned_ = g_->owned_box(lv, mycart_);

  // THE AXIS-FACTORIZATION ASSUMPTION, CHECKED [T1 review]. Everything below --
  // the per-axis send/recv scans, the claim that the two schedules are one
  // predicate read twice -- rests on owned_box factorizing into three per-axis
  // ranges that depend only on that axis's slab index. axis_owned(d, slab) asks
  // for that factor by querying a DIFFERENT cart (one that shares only slab d),
  // so if the factorization ever failed the two would disagree here. A failure
  // is structural and identical on every rank, so aborting is safe.
  for (int d = 0; d < 3; ++d) {
    const RbdmkTreeRange r = axis_owned(d, mc[d]);
    if (r.lo != owned_.a[d].lo || r.hi != owned_.a[d].hi) {
      std::fprintf(stderr,
                   "RBDMK tree schedule FATAL (cart %d): owned_box does not factorize on axis %d: "
                   "axis_owned(%d,%d) = [%d,%d) but owned_box(%d,%d).a[%d] = [%d,%d). Every "
                   "send/recv scan in this file assumes those are the same set.\n",
                   mycart_, d, d, mc[d], r.lo, r.hi, lv, mycart_, d, owned_.a[d].lo,
                   owned_.a[d].hi);
      std::fflush(stderr);
      MPI_Abort(comm_, 1);
    }
  }

  const int nc = (int) rank_map_.size();
  send_.clear();
  recv_.clear();
  recv_cells_.clear();
  send_cells_.clear();
  send_slot_.assign((size_t) nc, -1);
  recv_slot_.assign((size_t) nc, -1);

  // ONE predicate, two readings. Both sets factorize over axes because a
  // producer region and an owned box are both Cartesian products, and each
  // axis factor depends only on that axis's slab index:
  //
  //   send:  ProducerRegion(me).axis_d  INTERSECT  OwnedBox(q).axis_d
  //   recv:  ProducerRegion(q).axis_d   INTERSECT  OwnedBox(me).axis_d
  //
  // so the 3D set is nonempty iff all three axis factors are, and the peer list
  // is the Cartesian product of the qualifying per-axis slabs. Rank r's send
  // test for me and my recv test for r evaluate the SAME expression from the
  // SAME inputs (geometry + the Allreduced excursion), which is why the schedules
  // are symmetric without any exchange.
  std::vector<int> sax[3], rax[3];
  for (int d = 0; d < 3; ++d) {
    const int P = g_->procs(d);
    for (int q = 0; q < P; ++q) {
      if (!rbdmk_wrap_intersect_range(prod_[d], axis_owned(d, q)).empty()) sax[d].push_back(q);
      if (!rbdmk_wrap_intersect_range(axis_producer(d, q), owned_.a[d]).empty()) rax[d].push_back(q);
    }
  }

  for (int a : sax[0])
    for (int b : sax[1])
      for (int c : sax[2]) {
        Peer p;
        p.cart = g_->rank_id(a, b, c);
        p.rank = rank_map_[(size_t) p.cart];
        send_.push_back(p);
      }
  for (int a : rax[0])
    for (int b : rax[1])
      for (int c : rax[2]) {
        Peer p;
        p.cart = g_->rank_id(a, b, c);
        p.rank = rank_map_[(size_t) p.cart];
        recv_.push_back(p);
      }

  // Sorted by MPI rank so that the unpack order -- and therefore the order the
  // owner sums float partials in -- is deterministic across runs.
  auto by_rank = [](const Peer &x, const Peer &y) { return x.rank < y.rank; };
  std::sort(send_.begin(), send_.end(), by_rank);
  std::sort(recv_.begin(), recv_.end(), by_rank);
  for (size_t k = 0; k < send_.size(); ++k) send_slot_[(size_t) send_[k].cart] = (int) k;
  for (size_t k = 0; k < recv_.size(); ++k) recv_slot_[(size_t) recv_[k].cart] = (int) k;

  recv_cells_.assign(recv_.size() * 3, RbdmkWrapSet());
  for (size_t k = 0; k < recv_.size(); ++k) {
    int c[3];
    g_->rank_coords(recv_[k].cart, c);
    for (int d = 0; d < 3; ++d)
      recv_cells_[k * 3 + (size_t) d] =
          rbdmk_wrap_intersect_range(axis_producer(d, c[d]), owned_.a[d]);
  }
  // The same intersection read from the other end -- MY region against the
  // peer's owned box. It is what bounds the O2 envelope I SEND on that edge,
  // and it is the identical expression the peer evaluates as its recv_cells_
  // for me, so the two ends' bounds agree with nothing exchanged.
  send_cells_.assign(send_.size() * 3, RbdmkWrapSet());
  for (size_t k = 0; k < send_.size(); ++k) {
    int c[3];
    g_->rank_coords(send_[k].cart, c);
    for (int d = 0; d < 3; ++d)
      send_cells_[k * 3 + (size_t) d] =
          rbdmk_wrap_intersect_range(prod_[d], axis_owned(d, c[d]));
  }

  build_upward();
  build_lateral();
  build_downward();
}

// The upward-pass box plan, one entry per PARENT level. Every formula here is the
// upward-pass demo's UpwardExchange::build verbatim (test/rbdmk/upward, proven at
// np 3/4/7/9/27 and to 768 ranks), because that schedule is the one this task's
// gate compares against:
//
//   childbox = owned_box(plev+1, me)        the children I hold
//   pbox     = parent_box(childbox)         the parents I can contribute to
//   owned    = owned_box(plev, me)          the parents I must deliver
//   local    = pbox INTERSECT owned         contributions that skip the wire
//   send  to  q: pbox  INTERSECT owned_box(plev, q)
//   recv from q: owned INTERSECT parent_box(owned_box(plev+1, q))
//
// Both sides derive their box from the OTHER side's owned boxes, i.e. from the
// geometry alone, so my send box to q and q's recv box from me are literally the
// same expression evaluated on the same inputs -- there is nothing to negotiate
// and nothing to get out of step. NO WRAPPING IS INVOLVED: parent/child indexing
// is a pure bit shift, so a level-l box never leaves the level grid (unlike the
// excursion-expanded producer regions above, which do and therefore need wrap sets).
//
// pbox is a COVERING box, so it can contain a parent none of whose children I
// own; the partial sent for such a parent is exactly zero. That is the static
// schedule's tax, paid deliberately in exchange for needing no per-step metadata.
void RbdmkTreeSchedule::build_upward()
{
  const int nlev = g_->nlev();
  const int nup = nlev > 1 ? nlev - 1 : 0;
  up_.assign((size_t) nup, UpLevel());
  const int nc = (int) rank_map_.size();

  for (int plev = 0; plev < nup; ++plev) {
    UpLevel &U = up_[(size_t) plev];
    U.childbox = g_->owned_box(plev + 1, mycart_);
    U.pbox = rbdmk_parent_box(U.childbox);
    U.owned = g_->owned_box(plev, mycart_);
    U.local = rbdmk_box_intersect(U.pbox, U.owned);

    for (int q = 0; q < nc; ++q) {
      if (q == mycart_) continue;    // self is U.local, and never touches the wire
      const RbdmkTreeBox s = rbdmk_box_intersect(U.pbox, g_->owned_box(plev, q));
      if (!s.empty()) {
        UpBlock b;
        b.cart = q;
        b.rank = rank_map_[(size_t) q];
        b.nodes = s;
        b.count = s.count();
        U.sends.push_back(b);
      }
      const RbdmkTreeBox r =
          rbdmk_box_intersect(U.owned, rbdmk_parent_box(g_->owned_box(plev + 1, q)));
      if (!r.empty()) {
        UpBlock b;
        b.cart = q;
        b.rank = rank_map_[(size_t) q];
        b.nodes = r;
        b.count = r.count();
        U.recvs.push_back(b);
      }
    }
    // Sorted by MPI rank so the order the owner sums partials in -- and hence the
    // float channel's rounding -- is the same on every run.
    auto by_rank = [](const UpBlock &x, const UpBlock &y) { return x.rank < y.rank; };
    std::sort(U.sends.begin(), U.sends.end(), by_rank);
    std::sort(U.recvs.begin(), U.recvs.end(), by_rank);

    // Fan-in: distinct REMOTE owners among a parent's 8 children, maximized over
    // the parents I own; bounded by 8 by construction, which the gate asserts.
    // orphans: parents I own that own NONE of their 8 children. Normal, not an
    // error -- ownership is per-axis argmax, so a parent's axis-owner need not be
    // the axis-owner of either child -- and it is why the local term and the wire
    // term are accumulated independently below.
    U.max_fanin = 0;
    U.orphans = 0;
    U.edges_local = 0;
    U.edges_remote = 0;
    // [F2] Per-cart remote CHILD-EDGE tally, filled in the SAME per-child
    // walk that derives edges_remote, so the two are the same population by
    // construction. Distributed into U.recvs below (a recv block for cart q
    // is guaranteed to exist whenever q owns any child of any parent I own --
    // that parent is then, by definition, in q's contribution to `r` in the
    // loop above).
    std::vector<long long> remote_child_edges((size_t) nc, 0);
    for_box(U.owned, [&](int i, int j, int k) {
      int seen[8];
      int n = 0;
      bool mine_any = false;
      for (int bx = 0; bx < 2; ++bx)
        for (int by = 0; by < 2; ++by)
          for (int bz = 0; bz < 2; ++bz) {
            const int o = g_->node_owner_cart(plev + 1, RbdmkTreeGeom::child_index(i, bx),
                                              RbdmkTreeGeom::child_index(j, by),
                                              RbdmkTreeGeom::child_index(k, bz));
            // One edge per (owned parent, child), classified by who owns the child.
            // This is the EDGE count, deliberately not the distinct-owner count the
            // fan-in below takes: §17 asks for both and they answer different
            // questions (how much is carried vs how many partners carry it).
            if (o == mycart_) ++U.edges_local; else ++U.edges_remote;
            if (o == mycart_) {
              mine_any = true;
              continue;
            }
            ++remote_child_edges[(size_t) o];
            bool dup = false;
            for (int t = 0; t < n; ++t)
              if (seen[t] == o) dup = true;
            if (!dup) seen[n++] = o;
          }
      if (n > U.max_fanin) U.max_fanin = n;
      if (!mine_any) ++U.orphans;
    });
    for (UpBlock &b : U.recvs) b.child_edges = remote_child_edges[(size_t) b.cart];
  }
}

// The lateral (same-level O2I) plan, one entry per level. Adapted from the
// downward-pass demo's LateralExchange::build (test/rbdmk/upward, proven at np
// 3/4/6/7/9/27), with three differences, all of them deliberate:
//
//   * the source blocks are the CHANNEL's scalar rather than complex<double>, and
//     the buffer offsets here are in BLOCKS so that the plan stays p-independent
//     and both channels can share it [D5];
//   * the demo's image-phase table is production's twist table, and it is indexed
//     by the WRAP SHIFT with production's sign convention (see the header);
//   * no neighbourhood-collective variant [D7].
//
// THE MIRROR RULE, WHICH IS WHY NOTHING IS NEGOTIATED. Peer q needs my node B iff
// some target A that q owns has B in its wrapped stencil, i.e. iff
// A = wrap(B - delta) for some delta -- so I can derive q's need list from the
// geometry alone by walking MY OWN box and applying the offsets BACKWARDS. Both
// sides then sort by node id, so my send list to q and q's receive list from me
// agree in content AND in order with no metadata exchanged. That is the same
// symmetry argument the leaf and upward schedules rest on, read through the
// inverse of the stencil instead of through parent/child.
void RbdmkTreeSchedule::build_lateral()
{
  const int nlev = g_->nlev();
  lat_.assign((size_t) nlev, LatLevel());

  for (int l = 0; l < nlev; ++l) {
    LatLevel &L = lat_[(size_t) l];
    L.owned = g_->owned_box(l, mycart_);
    const int n[3] = {g_->ncell(l, 0), g_->ncell(l, 1), g_->ncell(l, 2)};

    // ---- what I need from whom, and what others need from me ----------------
    // Both scans walk MY owned box; the first applies the offsets forwards (my
    // targets' sources), the second backwards (the mirror). An empty owned box
    // produces two empty maps and therefore an empty schedule in both directions,
    // which is the whole special-casing an idle rank needs.
    std::unordered_map<int, std::vector<long long>> need, give;
    for_box(L.owned, [&](int i, int j, int k) {
      for (int s = 0; s < LAT_STENCIL; ++s) {
        int d[3], t[3], b[3];
        lat_offset(s, d);
        for (int a = 0; a < 3; ++a) {
          const int base = (a == 0) ? i : (a == 1 ? j : k);
          b[a] = lat_wrap(base + d[a], n[a], t[a]);
        }
        const int o = g_->node_owner_cart(l, b[0], b[1], b[2]);
        if (o != mycart_) need[o].push_back(g_->node_id(l, b[0], b[1], b[2]));

        int a3[3];
        for (int a = 0; a < 3; ++a) {
          const int base = (a == 0) ? i : (a == 1 ? j : k);
          a3[a] = lat_wrap(base - d[a], n[a], t[a]);
        }
        const int oa = g_->node_owner_cart(l, a3[0], a3[1], a3[2]);
        if (oa != mycart_) give[oa].push_back(g_->node_id(l, i, j, k));
      }
    });

    auto finish = [&](std::unordered_map<int, std::vector<long long>> &m,
                      std::vector<LatPeer> &out, bool recv_side) {
      out.clear();
      for (std::pair<const int, std::vector<long long>> &kv : m) {
        std::vector<long long> &v = kv.second;
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        LatPeer p;
        p.cart = kv.first;
        p.rank = rank_map_[(size_t) p.cart];
        p.ids = std::move(v);
        p.ijk.resize(3 * p.ids.size());
        for (size_t t = 0; t < p.ids.size(); ++t) {
          int c[3];
          g_->node_coords(l, p.ids[t], c);
          for (int a = 0; a < 3; ++a) p.ijk[3 * t + (size_t) a] = c[a];
          // THE UNIQUE-BLOCK PROPERTY, ENFORCED RATHER THAN ASSERTED IN PROSE. A
          // duplicate id would put the same block on the wire twice while the
          // other side expected it once, so every later block offset would be
          // wrong -- silently. Ascending order is the other half of the wire
          // format, and the two sides only agree because both sort.
          if (t > 0 && !(p.ids[t - 1] < p.ids[t])) {
            std::fprintf(stderr,
                         "RBDMK tree schedule FATAL (cart %d): lateral level %d peer cart %d id "
                         "list is not strictly ascending at %zu (%lld then %lld)\n",
                         mycart_, l, p.cart, t, p.ids[t - 1], p.ids[t]);
            std::fflush(stderr);
            MPI_Abort(comm_, 1);
          }
          // A received block must be a node the PEER owns; a sent block must be a
          // node I own. Both sides derive the list from the same rule, so a
          // violation here means the two readings of the mirror have diverged.
          const int own = g_->node_owner_cart(l, c[0], c[1], c[2]);
          const int want = recv_side ? p.cart : mycart_;
          if (own != want) {
            std::fprintf(stderr,
                         "RBDMK tree schedule FATAL (cart %d): lateral level %d %s block %lld "
                         "(cell %d,%d,%d) is owned by cart %d, not by cart %d\n",
                         mycart_, l, recv_side ? "recv" : "send", p.ids[t], c[0], c[1], c[2], own,
                         want);
            std::fflush(stderr);
            MPI_Abort(comm_, 1);
          }
        }
        out.push_back(p);
      }
      std::sort(out.begin(), out.end(),
                [](const LatPeer &a, const LatPeer &b) { return a.rank < b.rank; });
      long long off = 0;
      for (LatPeer &p : out) {
        p.block = off;
        off += p.count();
      }
      return off;
    };
    L.rblocks = finish(need, L.recvs, true);
    L.sblocks = finish(give, L.sends, false);

    // ---- source descriptors -------------------------------------------------
    // The remote sources come first and in buffer order, so a received block's
    // descriptor index and its wire position are the same enumeration.
    L.src.clear();
    L.rec.clear();
    std::unordered_map<long long, int> srcmap;
    for (const LatPeer &r : L.recvs)
      for (long long t = 0; t < r.count(); ++t) {
        LatSrc d;
        d.local = false;
        d.block = r.block + t;
        srcmap[r.ids[(size_t) t]] = (int) L.src.size();
        L.src.push_back(d);
      }

    // ---- interaction records, LOCAL FIRST -----------------------------------
    // Partitioned so the local O2I can run while the messages are in flight [D7].
    // The target index is the node's slot in RbdmkNodeFieldT's box ordering, which
    // is the same lexicographic walk for_box does -- so `tgt` is just a counter.
    std::vector<LatRec> local_rec, remote_rec;
    LatRec mine_rec[LAT_STENCIL];    // this target's records, for the census below
    int nmine = 0;
    int tgt = 0;
    L.dup_pairs = 0;
    for_box(L.owned, [&](int i, int j, int k) {
#ifdef RBDMK_RED_LAT_DEDUP
      int seen[LAT_STENCIL];
      int nseen = 0;
#endif
      nmine = 0;
      for (int s = 0; s < LAT_STENCIL; ++s) {
        int d[3], t[3], b[3];
        lat_offset(s, d);
        for (int a = 0; a < 3; ++a) {
          const int base = (a == 0) ? i : (a == 1 ? j : k);
          b[a] = lat_wrap(base + d[a], n[a], t[a]);
        }
        LatRec r;
        r.tgt = tgt;
        r.soff = (short) s;
#ifdef RBDMK_RED_LAT_SHIFTSIGN
        // RED: the wrap shift is NEGATED before it indexes the twist table, i.e.
        // a colleague that wrapped low is charged the high image's phase. Must
        // fail the production-pad oracle.
        r.shift = (short) lat_sh(-t[0], -t[1], -t[2]);
#else
        r.shift = (short) lat_sh(t[0], t[1], t[2]);
#endif
        const long long id = g_->node_id(l, b[0], b[1], b[2]);
        const bool mine = g_->node_owner_cart(l, b[0], b[1], b[2]) == mycart_;
        if (mine) {
          std::unordered_map<long long, int>::iterator it = srcmap.find(id);
          if (it == srcmap.end()) {
            LatSrc dd;
            dd.local = true;
            dd.i = b[0];
            dd.j = b[1];
            dd.k = b[2];
            it = srcmap.emplace(id, (int) L.src.size()).first;
            L.src.push_back(dd);
          }
          r.src = it->second;
        } else {
          // The remote source MUST already be in srcmap: the remote pass below
          // registered every wrapped colleague this rank does not own before this
          // second pass ran. A miss means the two passes disagree about the
          // colleague set -- a schedule-construction bug, not a data condition.
          //
          // .at() would have raised std::out_of_range here, and an exception is
          // the wrong instrument: it unwinds THIS rank while every other rank
          // walks on into the next collective, so the symptom is a hang whose
          // stack is on a rank nobody is looking at. die() aborts the job and
          // names the cell.
          const std::unordered_map<long long, int>::const_iterator sit = srcmap.find(id);
          if (sit == srcmap.end()) {
            char msg[224];
            std::snprintf(msg, sizeof(msg),
                          "build_lateral: level %d source cell (%d,%d,%d) (node %lld) is a remote "
                          "colleague of an owned target but was never registered by the remote "
                          "pass -- the two passes disagree about the colleague set",
                          l, b[0], b[1], b[2], id);
            die(msg);
          }
          r.src = sit->second;
        }
#ifdef RBDMK_RED_LAT_DEDUP
        // RED: records are MERGED by wrapped source id and the shift rides on the
        // SOURCE (first writer wins) instead of on the record. Both halves of the
        // same mistake: it drops one of two wrap images of a coarse axis (the
        // duplicate-wrap gate) and it charges one target's seam colleague the
        // shift another target's record happened to set first (the oracle).
        if (L.src[(size_t) r.src].shift < 0) L.src[(size_t) r.src].shift = r.shift;
        bool dup = false;
        for (int q = 0; q < nseen; ++q)
          if (seen[q] == r.src) dup = true;
        if (dup) continue;
        seen[nseen++] = r.src;
#endif
        if (mine) local_rec.push_back(r);
        else remote_rec.push_back(r);
        mine_rec[nmine++] = r;
      }
      // THE DUPLICATE-WRAP CENSUS, per target, over at most 27 records -- so it is
      // an O(27^2) scan with no allocation and no sort, not a pass over the whole
      // level. Counts record pairs that share a SOURCE but carry DIFFERENT shifts:
      // 0 when every axis has n_l >= 3, positive as soon as one has n_l <= 2. The
      // duplicate-wrap gate pre-asserts this number against an independent
      // enumeration of the wrap map, which is how a schedule that quietly merged
      // wrap images is caught even when its values happen to look plausible.
      for (int x = 0; x < nmine; ++x)
        for (int y = x + 1; y < nmine; ++y)
          if (mine_rec[x].src == mine_rec[y].src && mine_rec[x].shift != mine_rec[y].shift)
            ++L.dup_pairs;
      ++tgt;
    });
    L.nlocal = (long long) local_rec.size();
    L.rec = std::move(local_rec);
    L.rec.insert(L.rec.end(), remote_rec.begin(), remote_rec.end());

    // ---- every source must be referenced ------------------------------------
    // A source no record reads is a block crossing the wire for nothing, which
    // means the need scan and the record scan disagreed about which colleagues
    // this rank actually consumes -- so the receive buffer's block offsets and the
    // sender's would be describing different lists.
    {
      std::vector<char> used(L.src.size(), 0);
      for (const LatRec &r : L.rec) used[(size_t) r.src] = 1;
      for (size_t t = 0; t < used.size(); ++t)
        if (!used[t]) {
          std::fprintf(stderr,
                       "RBDMK tree schedule FATAL (cart %d): lateral level %d source %zu is in the "
                       "schedule but no record reads it\n",
                       mycart_, l, t);
          std::fflush(stderr);
          MPI_Abort(comm_, 1);
        }
    }

    // ---- §17: source blocks by origin ---------------------------------------
    // Counted here rather than per step because the source list is part of the
    // plan: it changes only when the plan is rebuilt.
    L.src_local = 0;
    L.src_remote = 0;
    for (const LatSrc &d : L.src) {
      if (d.local) ++L.src_local; else ++L.src_remote;
    }
    if (L.src_remote != L.rblocks) {
      std::fprintf(stderr,
                   "RBDMK tree schedule FATAL (cart %d): lateral level %d has %lld remote sources "
                   "but %lld receive blocks -- the source list and the receive buffer describe "
                   "different sets\n",
                   mycart_, l, L.src_remote, L.rblocks);
      std::fflush(stderr);
      MPI_Abort(comm_, 1);
    }
  }
}

// The downward box plan, one entry per PARENT level. Every formula is the
// downward-pass demo's DownwardExchange::build verbatim (test/rbdmk/upward,
// proven at np 3/4/6/7/9/27), because that schedule is the reference this task's
// routing is modelled on:
//
//   ownedP  = owned_box(plev, me)                the parents whose J I hold
//   ownedC  = owned_box(plev+1, me)              the children whose J I must fill
//   pofmine = parent_box(ownedC)                 the parents my children need
//   local   = ownedP INTERSECT pofmine           never touches the wire
//   send  to  q: ownedP  INTERSECT parent_box(owned_box(plev+1, q))
//   recv from q: pofmine INTERSECT owned_box(plev, q)
//
// This is the upward plan with the two directions exchanged, and it is symmetric
// for the same reason: both sides evaluate the same expression on the same
// inputs (the geometry alone -- no excursion, no wrapping, since parent/child
// indexing is a pure bit shift and a level-l box never leaves the level grid).
//
// A SEND BOX IS A COVERING BOX. `parent_box(owned_box(plev+1,q))` can contain a
// parent none of whose children q owns; that parent's J is sent anyway and the
// receiver simply finds no child of it in its own box. Same tax the upward plan
// pays for its all-zero partials, paid for the same reason: no per-step metadata.
void RbdmkTreeSchedule::build_downward()
{
  const int nlev = g_->nlev();
  const int ndown = nlev > 1 ? nlev - 1 : 0;
  down_.assign((size_t) ndown, DownLevel());
  const int nc = (int) rank_map_.size();

  for (int plev = 0; plev < ndown; ++plev) {
    DownLevel &D = down_[(size_t) plev];
    D.ownedP = g_->owned_box(plev, mycart_);
    D.ownedC = g_->owned_box(plev + 1, mycart_);
    D.pofmine = rbdmk_parent_box(D.ownedC);
    D.local = rbdmk_box_intersect(D.ownedP, D.pofmine);

    for (int q = 0; q < nc; ++q) {
      if (q == mycart_) continue;    // self is D.local, and never touches the wire
      const RbdmkTreeBox s =
          rbdmk_box_intersect(D.ownedP, rbdmk_parent_box(g_->owned_box(plev + 1, q)));
      if (!s.empty()) {
        DownBlock b;
        b.cart = q;
        b.rank = rank_map_[(size_t) q];
        b.nodes = s;
        b.count = s.count();
        D.sends.push_back(b);
      }
      const RbdmkTreeBox r = rbdmk_box_intersect(D.pofmine, g_->owned_box(plev, q));
      if (!r.empty()) {
        DownBlock b;
        b.cart = q;
        b.rank = rank_map_[(size_t) q];
        b.nodes = r;
        b.count = r.count();
        D.recvs.push_back(b);
      }
    }
    auto by_rank = [](const DownBlock &x, const DownBlock &y) { return x.rank < y.rank; };
    std::sort(D.sends.begin(), D.sends.end(), by_rank);
    std::sort(D.recvs.begin(), D.recvs.end(), by_rank);

    // COVERAGE, ENFORCED RATHER THAN ARGUED. owned_box(plev, .) partitions the
    // level, so `local` and the recv boxes are disjoint and their union is
    // exactly pofmine -- every parent my children need arrives exactly once. If
    // the count identity ever failed, some child's J would keep whatever was in
    // the buffer: a stale answer, not a crash, and one that would look plausible.
    {
      long long got = D.local.count();
      for (const DownBlock &b : D.recvs) got += b.count;
      if (got != D.pofmine.count()) {
        std::fprintf(stderr,
                     "RBDMK tree schedule FATAL (cart %d): downward level %d covers %lld of the "
                     "%lld parents my children need (local %lld + %zu recv blocks) -- the owned "
                     "boxes do not partition level %d, so some child's J would never arrive\n",
                     mycart_, plev, got, D.pofmine.count(), D.local.count(), D.recvs.size(), plev);
        std::fflush(stderr);
        MPI_Abort(comm_, 1);
      }
    }

    // Fan-out: distinct REMOTE child-owners among a parent's 8 children,
    // maximized over the parents I own. Bounded by 8 by construction, which the
    // gate asserts; it is the downward mirror of UpLevel::max_fanin.
    D.max_fanout = 0;
    D.edges_local = 0;
    D.edges_remote = 0;
    // [F2] Per-cart remote CHILD-EDGE tally, mirroring UpLevel's -- but
    // distributed into D.sends (downward's remote population is the SEND
    // side: I own the parent and send its J to each remote child's owner).
    std::vector<long long> remote_child_edges((size_t) nc, 0);
    for_box(D.ownedP, [&](int i, int j, int k) {
      int seen[8];
      int n = 0;
      for (int bx = 0; bx < 2; ++bx)
        for (int by = 0; by < 2; ++by)
          for (int bz = 0; bz < 2; ++bz) {
            const int o = g_->node_owner_cart(plev + 1, RbdmkTreeGeom::child_index(i, bx),
                                              RbdmkTreeGeom::child_index(j, by),
                                              RbdmkTreeGeom::child_index(k, bz));
            if (o == mycart_) ++D.edges_local; else ++D.edges_remote;
            if (o == mycart_) continue;
            ++remote_child_edges[(size_t) o];
            bool dup = false;
            for (int t = 0; t < n; ++t)
              if (seen[t] == o) dup = true;
            if (!dup) seen[n++] = o;
          }
      if (n > D.max_fanout) D.max_fanout = n;
    });
    for (DownBlock &b : D.sends) b.child_edges = remote_child_edges[(size_t) b.cart];
  }
}

void RbdmkTreeSchedule::leaf_coords(long long id, int c[3]) const
{
  g_->node_coords(g_->near_leaf_level(), id, c);
}

long long RbdmkTreeSchedule::leaf_id(int i, int j, int k) const
{
  return g_->node_id(g_->near_leaf_level(), i, j, k);
}

void RbdmkTreeSchedule::format_axis(const RbdmkWrapSet &w, char *buf, int n)
{
  if (w.niv == 0) {
    std::snprintf(buf, (size_t) n, "empty");
  } else if (w.niv == 1) {
    std::snprintf(buf, (size_t) n, "[%d,%d)%s", w.iv[0].lo, w.iv[0].hi,
                  w.full_axis ? " (full axis)" : "");
  } else {
    std::snprintf(buf, (size_t) n, "[%d,%d)+[%d,%d)", w.iv[0].lo, w.iv[0].hi, w.iv[1].lo,
                  w.iv[1].hi);
  }
}

// ---------------------------------------------------------------------------
// RbdmkTreeComm<T>
// ---------------------------------------------------------------------------

template <class T> void RbdmkTreeComm<T>::die(const char *what) const
{
  std::fprintf(stderr, "RBDMK tree comm FATAL (rank %d): %s\n", s_ ? s_->myrank() : -1, what);
  std::fflush(stderr);
  MPI_Abort(s_ ? s_->comm() : MPI_COMM_WORLD, 1);
  std::abort();    // MPI_Abort is not declared noreturn everywhere
}

// The buffers this CHANNEL holds -- everything except the leaf wire, which
// belongs to the transport and (with C > 1 channels fused) is shared. It is the
// fixed part the epoch memory guard charges per client.
template <class T> long long RbdmkTreeComm<T>::leaf_fixed_footprint() const
{
  long long b = owned_.bytes();
  for (const RbdmkNodeFieldT<T> &f : up_) b += f.bytes();
  for (const RbdmkNodeFieldT<T> &f : ppart_) b += f.bytes();
  for (const RbdmkNodeFieldT<T> &f : Q_) b += f.bytes();
  for (const RbdmkNodeFieldT<T> &f : I_) b += f.bytes();
  for (const RbdmkNodeFieldT<T> &f : J_) b += f.bytes();
  for (const std::vector<T> &v : upsbuf_) b += (long long) v.capacity() * (long long) sizeof(T);
  for (const std::vector<T> &v : uprbuf_) b += (long long) v.capacity() * (long long) sizeof(T);
  for (const std::vector<T> &v : latsbuf_) b += (long long) v.capacity() * (long long) sizeof(T);
  for (const std::vector<T> &v : latrbuf_) b += (long long) v.capacity() * (long long) sizeof(T);
  for (const std::vector<T> &v : dnsbuf_) b += (long long) v.capacity() * (long long) sizeof(T);
  for (const std::vector<T> &v : dnrbuf_) b += (long long) v.capacity() * (long long) sizeof(T);
  b += (long long) latsrc_.capacity() * (long long) sizeof(const T *);
  b += (long long) req_.capacity() * (long long) sizeof(MPI_Request);
  return b;
}

// The channel's total resident bytes. The leaf wire is charged to the PRIMARY
// client, because with a fused transport there is ONE set of envelope buffers
// serving every channel -- adding it to each would report memory that does not
// exist. The head channel's footprint therefore FALLS when it is fused as a
// secondary and the tail's rises by the fused envelope width; the SUM is the
// truth and is the number the memory table should be read on.
// Both out of line, where RbdmkNodeRelay is a complete type -- see the header's
// note. The bodies are empty: every member cleans itself up, and the relay's own
// destructor asserts its drain contract.
template <class T> RbdmkTreeComm<T>::RbdmkTreeComm() = default;
#ifdef RBDMK_TREE_PERSISTENT
template <class T> RbdmkTreeComm<T>::~RbdmkTreeComm() { free_lat_persistent(); }
#else
template <class T> RbdmkTreeComm<T>::~RbdmkTreeComm() = default;
#endif

#ifdef RBDMK_TREE_PERSISTENT
// O4-LAT. Freed FIRST on every init(), before latsbuf_/latrbuf_ are reassigned:
// a persistent request bound to the OLD buffer address would be a use-after-free
// the moment those vectors are re-assign()ed, which init() does unconditionally.
// Same ordering rule, and the same reason, as O4's free_persistent().
template <class T> void RbdmkTreeComm<T>::free_lat_persistent()
{
  for (std::vector<MPI_Request> &v : latpr_recv_)
    for (MPI_Request &r : v)
      if (r != MPI_REQUEST_NULL) { MPI_Request_free(&r); ++latpr_free_; }
  for (std::vector<MPI_Request> &v : latpr_send_)
    for (MPI_Request &r : v)
      if (r != MPI_REQUEST_NULL) { MPI_Request_free(&r); ++latpr_free_; }
  latpr_recv_.clear();
  latpr_send_.clear();
}

// Built ONCE per epoch, in exactly the order lateral()'s two loops visit peers
// and skipping the same words == 0 peers they skip, so entry k of each vector is
// the request lateral() would have created with its k-th MPI_Irecv/MPI_Isend.
// That alignment is what makes MPI_Start a one-for-one replacement rather than a
// re-ordering, and lateral() asserts the counts match before using them.
template <class T> void RbdmkTreeComm<T>::init_lat_persistent()
{
  free_lat_persistent();
  const int wsc = 2 * p_;
  latpr_recv_.assign((size_t) nlev_, std::vector<MPI_Request>());
  latpr_send_.assign((size_t) nlev_, std::vector<MPI_Request>());
  for (int l = 0; l < nlev_; ++l) {
    const RbdmkTreeSchedule::LatLevel &L = s_->lat_level(l);
    const int tag = TAG_LAT + l;
    std::vector<T> &rbuf = latrbuf_[(size_t) l];
    std::vector<T> &sbuf = latsbuf_[(size_t) l];
    for (size_t j = 0; j < L.recvs.size(); ++j) {
      const RbdmkTreeSchedule::LatPeer &r = L.recvs[j];
      const long long words = r.count() * wsc;
      if (words == 0) continue;
      if (words > (long long) INT_MAX) die("init_lat_persistent: receive block exceeds an MPI int");
      MPI_Request q = MPI_REQUEST_NULL;
      MPI_Recv_init(rbuf.data() + r.block * wsc, (int) words, wire_dt<T>(),
                    s_->stage_rank(r.rank), tag, s_->stage_comm(), &q);
      latpr_recv_[(size_t) l].push_back(q);
      ++latpr_init_;
    }
    for (size_t k = 0; k < L.sends.size(); ++k) {
      const RbdmkTreeSchedule::LatPeer &p = L.sends[k];
      const long long words = p.count() * wsc;
      if (words == 0) continue;
      if (words > (long long) INT_MAX) die("init_lat_persistent: send block exceeds an MPI int");
      MPI_Request q = MPI_REQUEST_NULL;
      MPI_Send_init(sbuf.data() + p.block * wsc, (int) words, wire_dt<T>(),
                    s_->stage_rank(p.rank), tag, s_->stage_comm(), &q);
      latpr_send_[(size_t) l].push_back(q);
      ++latpr_init_;
    }
  }
}
#endif

// Out of line for the same reason (see the header): the lateral relay is an
// incomplete type there, and this has to forward to it.
template <class T> void RbdmkTreeComm<T>::set_stats(bool on)
{
  stats_on_ = on;
  tr_->set_stats(on);
  if (lat_relay_) lat_relay_->set_stats(on);
}

template <class T> long long RbdmkTreeComm<T>::footprint() const
{
  // [Task 5] The lateral relay's epoch buffers are THIS channel's (one relay per
  // channel, unlike the shared leaf transport), so they are charged here
  // unconditionally rather than to the primary -- §17's memory column would
  // otherwise miss the node mode's whole resident cost.
  return leaf_fixed_footprint() + (cidx_ == 0 ? tr_->footprint() : 0) +
      (lat_relay_ ? lat_relay_->footprint() : 0);
}

// ===========================================================================
// RbdmkLeafTransport -- the O2 protocol and the O3 fused packet
// ===========================================================================

// THE FOUR PHASE TIMERS MUST BE DISJOINT, so that t_local + t_pack + t_wait +
// t_unpack is the stage and the §17 t_ms column can be summed down the table.
// reduce()/scatter() are the two stages that also hold an OUTER timer (they have
// prologue and epilogue work outside all three sub-timers), and charging that
// outer span to t_local made those two rows the whole stage while every up/lat/
// down row was a slice -- so the column over-counted by roughly the sum of the
// two stages. Measured before the fix, np=27, npl=50 (L=1), last step: the
// inject row read 6.182 ms against a 2.995 ms/step reduce_leaves phase timer and
// the scatter row 1.204 ms against 0.707 ms.
//
// t_local is therefore the RESIDUAL: everything between t_start and here that
// pack/wait/unpack did not already claim.
//
// IT IS NOT CLAMPED, AND THAT IS THE POINT. Each sub-timer is a closed MPI_Wtime
// pair strictly inside the outer span, so in exact arithmetic the residual is
// non-negative and floating point can only perturb it by ~1e-19 s. A residual
// that comes out MEANINGFULLY NEGATIVE therefore means a sub-timer claimed an
// interval twice -- which has happened here before (the count handshake was once
// charged to t_wait twice, caught by test_treedown's partition check at
// 0.030 ms of parts against a 0.021 ms stage). Clamping would have hidden that
// class of bug behind a zero. Leaving the sign visible keeps the gate: the same
// assertion is now "t_local >= 0", which is the same statement about the same
// arithmetic, and the test asserts exactly that.
double RbdmkLeafTransport::slice_local(double t_start, const RbdmkTreePhase &ph)
{
  // EXTENDED for t_post/t_test (D11): both are carved out of what used to be
  // charged to t_wait (t_post, at the pure send/recv posting loops) or were
  // never timed at all (t_test, which stays 0 -- nothing here polls). Either
  // way the residual must exclude them too, or their time would silently
  // flow back into "local compute" the moment they were introduced -- the
  // exact bug this residual mechanism exists to make visible (see above).
  return (MPI_Wtime() - t_start) -
      (ph.t_pack + ph.t_post + ph.t_wait + ph.t_test + ph.t_unpack);
}

void RbdmkLeafTransport::die(const char *what) const
{
  std::fprintf(stderr, "RBDMK leaf transport FATAL (rank %d): %s\n", s_ ? s_->myrank() : -1, what);
  std::fflush(stderr);
  MPI_Abort(s_ ? s_->comm() : MPI_COMM_WORLD, 1);
  std::abort();    // MPI_Abort is not declared noreturn everywhere
}

// Saturating helpers for the epoch memory guard [rev3]. A degenerate coverage
// must reach the cap comparison as an absurd number, never as a wrapped small
// positive one and never as a bad_alloc that happened first.
void RbdmkLeafTransport::sat_add(long long &acc, long long v)
{
  if (acc > LLONG_MAX - v) acc = LLONG_MAX;
  else acc += v;
}

long long RbdmkLeafTransport::sat_mul(long long a, long long b)
{
  if (a <= 0 || b <= 0) return 0;
  if (a > LLONG_MAX / b) return LLONG_MAX;
  return a * b;
}

// Out of line for the unique_ptr<RbdmkNodeRelay>-to-incomplete-type reason the
// header's declaration explains; there is nothing else to do here.
RbdmkLeafTransport::RbdmkLeafTransport() = default;

RbdmkLeafTransport::~RbdmkLeafTransport()
{
#ifdef RBDMK_TREE_PERSISTENT
  free_persistent();
#endif
}

// ===========================================================================
// D4 / M2 -- `tree_scatter node`: the SAME envelopes, a node-aggregated carrier
// ===========================================================================
// See the block comment on init_scatter_relay() in rbdmk_tree_comm.h for the
// design; this is the implementation, and the ONE thing worth repeating here is
// what the consumer does, because it is what makes the identity gate meaningful:
// it reassembles the byte-exact envelope into the same sc_rbuf_[j] the direct
// path would have received into, and then the SAME decode and the SAME unpack
// run over it. Node mode adds a carrier; it does not add an unpack path.

// The relay's payload unit is ONE leaf's FUSED block: every channel's bytes for
// that leaf, contiguous, channel c at blk_pre_[c]. Under RED-F the SEND side
// swaps the channel regions -- here, inside the block, the same way
// pack_offset() swaps them inside the direct envelope. Without this the fused
// packet's own control would be silently inert in node mode, i.e. the mode would
// be exempt from the one RED written for the fusion.
long long RbdmkLeafTransport::pack_blk_pre(int c) const
{
#ifdef RBDMK_RED_FUSE_SWAP
  if ((int) cl_.size() >= 2) return blk_pre_[(size_t) ((int) cl_.size() - 1 - c)];
#endif
  return blk_pre_[(size_t) c];
}

// The node section's fixed head, as it sits inside the relay's section payload.
// `wire_bytes` is the length the DIRECT path would have sent, carried so the
// consumer's length-disagreement check compares the SENDER's number against its
// own derivation instead of comparing its derivation with itself.
namespace {
struct RbdmkNodeSecHdr {
  long long wire_bytes;
  int op;
  int n;
};
static_assert(sizeof(RbdmkNodeSecHdr) == 16, "the node-mode section head must be 16 bytes");
}    // namespace

int RbdmkLeafTransport::live_direct_requests() const
{
  int n = 0;
  for (MPI_Request r : nd_dsend_)
    if (r != MPI_REQUEST_NULL) ++n;
  for (MPI_Request r : nd_drecv_)
    if (r != MPI_REQUEST_NULL) ++n;
  return n;
}

void RbdmkLeafTransport::init_scatter_relay(bool node_mode, const RbdmkNodeMap *nm, int K,
                                            long long mem_cap_bytes)
{
  if (!s_) die("init_scatter_relay: no schedule -- init() must run first");
  if (!node_mode) {
    // Switching back to direct: drop the epoch (which asserts drained) and the
    // per-edge classification, so a later step cannot half-use the relay.
    sc_node_ = false;
    sc_nm_ = nullptr;
    sc_send_relay_.clear();
    sc_recv_relay_.clear();
    relay_.reset();
    return;
  }
  if (!nm) die("init_scatter_relay: tree_scatter node needs a node map");
  if (cl_.empty()) die("init_scatter_relay: no channel registered");
#ifdef RBDMK_TREE_PERSISTENT
  // O4's persistent receives are bound, at init(), to EVERY non-self scatter
  // edge's buffer -- including the edges node mode never receives on the wire.
  // Rather than teach that experiment about a second carrier (it is an
  // experiment, and Sec.10's question is about the direct path), the combination
  // is refused: measure one or the other.
  die("init_scatter_relay: -DRBDMK_TREE_PERSISTENT (O4) and `tree_scatter node` are mutually "
      "exclusive -- the persistent receive set is built for the direct carrier's edges");
#endif
  sc_nm_ = nm;
  if (!relay_) relay_.reset(new RbdmkNodeRelay());
  relay_->set_stats(stats_on_);

  const size_t ns = red_send_.size(), nr = red_recv_.size();
  const int selfsend = s_->send_slot_of_cart(s_->mycart());
  const int selfrecv = s_->recv_slot_of_cart(s_->mycart());
  const int myrank = s_->myrank();
  const int mynode = nm->node_of(myrank);

  // ---- edge classification: relay (off-node) vs direct bypass (same node) ---
  // The self edge is same-node by definition and is not a wire edge at all; the
  // rest split on node identity, which both endpoints of every edge derive from
  // the same global map (D2), so the two ends of an edge NEVER disagree about
  // which carrier it uses.
  sc_send_relay_.assign(nr, 0);
  sc_recv_relay_.assign(ns, 0);
  std::vector<RbdmkRelayEdge> out_edges, in_edges;
  for (size_t k = 0; k < nr; ++k) {
    if ((int) k == selfrecv) continue;
    const int peer = s_->recv_peers()[k].rank;
    if (nm->node_of(peer) == mynode) continue;
    sc_send_relay_[k] = 1;
    RbdmkRelayEdge e;
    e.grank = peer;
    // [CF-3] max_bytes IS the edge's envelope bound, and that is not a
    // coincidence to be re-derived by eye: D7 defines max_bytes as the section
    // payload plus the bytes of every block the section references, counted
    // once per referencing edge, and for this protocol that is
    //   hdr + nblocks*sizeof(id)      (the section: head + the NEW id list)
    // + nblocks*blk_total_            (the referenced fused blocks)
    // = sizeof(RbdmkLeafHdr) + nblocks*(blk_total_ + sizeof(long long))
    // which is exactly RbdmkLeafEdge::bound_bytes as init() computes it. The
    // section head is 16 B rather than the envelope's 8 (it carries the
    // sender's wire length too), so the extra 8 B is added explicitly instead
    // of being absorbed into a fudge.
    e.max_bytes = sc_send_[k].bound_bytes + (long long) sizeof(RbdmkNodeSecHdr) -
        (long long) sizeof(RbdmkLeafHdr);
    e.max_sections = 1;
    e.max_refs = (int) sc_send_[k].bound_leaves;
    out_edges.push_back(e);
  }
  for (size_t j = 0; j < ns; ++j) {
    if ((int) j == selfsend) continue;
    const int peer = s_->send_peers()[j].rank;
    if (nm->node_of(peer) == mynode) continue;
    sc_recv_relay_[j] = 1;
    RbdmkRelayEdge e;
    e.grank = peer;
    // The MIRROR of the producer's arithmetic, on the mirror bound: sc_recv_[j]
    // rides send_leaf_bound(j) and the owner's sc_send_ for this edge rides its
    // own recv_leaf_bound, and the schedule's send/recv symmetry is what makes
    // the two numbers equal. If they ever are not, D7 step 4's two-sided trunk
    // signature aborts at epoch time -- which is the point of registering the
    // bound rather than a max.
    e.max_bytes = sc_recv_[j].bound_bytes + (long long) sizeof(RbdmkNodeSecHdr) -
        (long long) sizeof(RbdmkLeafHdr);
    e.max_sections = 1;
    e.max_refs = (int) sc_recv_[j].bound_leaves;
    in_edges.push_back(e);
  }

  // ---- the relay epoch [D7]. COLLECTIVE over the universe ------------------
  // D8: the scatter's relay universe is ALWAYS the leaf transport's own
  // communicator (every particle rank is a consumer), never a reduced one --
  // `tree_ranks owners` reduces the TREE stages, and the leaf interface is the
  // bridge that stays on the world transport.
  relay_->set_epoch(nm, s_->comm(), K, out_edges, in_edges, mem_cap_bytes);
  sc_node_ = true;

  // ---- per-step scratch, sized ONCE, here ---------------------------------
  // Same discipline as the direct path's envelope buffers: a node-mode step
  // allocates nothing (§9's rule applied to the new carrier).
  {
    int wsize = 1;
    MPI_Comm_size(s_->comm(), &wsize);
    sc_recv_slot_of_grank_.assign((size_t) wsize, -1);
  }
  for (size_t j = 0; j < ns; ++j)
    if (sc_recv_relay_[j]) sc_recv_slot_of_grank_[(size_t) s_->send_peers()[j].rank] = (int) j;
  nd_blk_ptr_.assign(ns, std::vector<const void *>());
  nd_blk_key_.assign(ns, std::vector<long long>());
  for (size_t j = 0; j < ns; ++j)
    if (sc_recv_relay_[j]) {
      nd_blk_ptr_[j].reserve((size_t) sc_recv_[j].bound_leaves);
      nd_blk_key_[j].reserve((size_t) sc_recv_[j].bound_leaves);
    }
  nd_nbytes_.assign(ns, -1);
  nd_fused_.assign((size_t) (blk_total_ > 0 ? blk_total_ : 1), 0);
  // The section scratch: ONE buffer, staged (and therefore copied out of by the
  // relay) before the next edge reuses it. Sized for the widest edge's
  // {wire_bytes, op, n} head plus its full NEW id list. Deliberately NOT
  // sc_sbuf_[k]: that buffer is sized for an ENVELOPE, and an edge whose leaf
  // bound is 0 has an 8-byte envelope, which a 16-byte section head overruns.
  long long widest_sec = (long long) sizeof(RbdmkNodeSecHdr);
  for (size_t k = 0; k < nr; ++k)
    widest_sec = std::max(widest_sec, (long long) sizeof(RbdmkNodeSecHdr) +
                              sc_send_[k].bound_leaves * (long long) sizeof(long long));
  nd_sec_.assign((size_t) widest_sec, 0);
  long long widest = 0;
  for (size_t k = 0; k < nr; ++k) widest += sc_send_[k].bound_leaves;
  nd_ids_.clear();
  nd_ids_.reserve((size_t) (widest > 0 ? widest : 1));
  nd_dsend_.clear();
  nd_dsend_.reserve(nr);
  nd_drecv_.clear();
  nd_drecv_.reserve(ns);
  nd_drecv_slot_.assign(ns, -1);
  nd_drecv_stat_.assign(ns, MPI_Status());
}

// ---------------------------------------------------------------------------
// Owner side: stage this step's OFF-NODE consumer edges into the relay
// ---------------------------------------------------------------------------
// Called from scatter() after the per-edge state machine has decided every
// edge's opcode, ids and block count -- so nothing here re-derives a protocol
// decision; it only chooses the carrier and deduplicates the payload.
//
// TWO PASSES, PER DESTINATION NODE, AND THE ORDER IS LOAD-BEARING:
//   1. the union of every off-node consumer-on-that-node's delivered leaf ids,
//      sorted and uniqued, staged as ONE fused block each [C4]. This is the
//      whole payload win: a leaf wanted by twelve consumers on a node crosses
//      the trunk once. It also means each fused block is BUILT once (C memcpys
//      out of the channels) instead of once per consumer.
//   2. one section per consumer edge, referencing that consumer's own ids in
//      the SAME order the direct envelope's block region uses -- which is what
//      lets the consumer rebuild the envelope byte-for-byte.
void RbdmkLeafTransport::scatter_node_stage()
{
  const int C = (int) cl_.size();
  const int nr = (int) red_recv_.size();
  const int nnodes = sc_nm_->nnodes();
#ifdef RBDMK_RED_NODE_SCATTER_DST
  // A RED THAT CANNOT INJECT MUST NOT REPORT SUCCESS [Task 4 review FIX 4]. The
  // swap below needs TWO off-node consumers with a non-empty layout on ONE
  // destination node; at np=8 on the review's deck no rank ever has that, so the
  // injection silently did nothing and the row still "passed" as a control. It
  // now says so, per rank, per phase, and red_node.sh requires at least one real
  // swap banner world-wide (and pins the row's np).
  int red_swaps = 0;
#endif
  for (int dn = 0; dn < nnodes; ++dn) {
    // Pass 1: the node's deduplicated block set.
    nd_ids_.clear();
    bool any = false;
    for (int k = 0; k < nr; ++k) {
      if (!sc_send_relay_[(size_t) k]) continue;
      if (sc_nm_->node_of(s_->recv_peers()[(size_t) k].rank) != dn) continue;
      any = true;
      const RbdmkLeafEdge &E = sc_send_[(size_t) k];
      for (int m = 0; m < E.nblocks; ++m) nd_ids_.push_back(E.ids[(size_t) m]);
    }
    if (!any) continue;
    std::sort(nd_ids_.begin(), nd_ids_.end());
    nd_ids_.erase(std::unique(nd_ids_.begin(), nd_ids_.end()), nd_ids_.end());
    for (long long id : nd_ids_) {
      int c[3];
      s_->leaf_coords(id, c);
      char *fb = nd_fused_.data();
      for (int q = 0; q < C; ++q)
        std::memcpy(fb + pack_blk_pre(q), cl_[(size_t) q]->leaf_scatter_src(c),
                    (size_t) blk_[(size_t) q]);
      relay_->stage_block(dn, id, fb, (size_t) blk_total_);
    }
    // Pass 2: one section per consumer edge on this node.
#ifdef RBDMK_RED_NODE_SCATTER_DST
    // RED-NODE-SCATTER-DST: the section's DESTINATION is corrupted -- the first
    // two off-node consumers on this node get each other's sections. Every
    // count, every length, every opcode and the whole staged block set are
    // UNCHANGED, and both destinations are registered edges, so nothing
    // structural in the relay can see it: this is the failure mode a
    // node-aggregating carrier has and a per-rank one does not (the direct path
    // cannot mis-address an envelope, since the address IS the MPI destination),
    // and it is therefore the control the mode has to ship with. It must be
    // caught by the bitwise identity gate (run_g4.sh nodeid) and, where the
    // swapped ids fall outside the wrong consumer's producer region, by the
    // unpack's own owner/region check.
    int red_swap_a = -1, red_swap_b = -1;
    for (int k = 0; k < nr; ++k) {
      if (!sc_send_relay_[(size_t) k]) continue;
      if (sc_nm_->node_of(s_->recv_peers()[(size_t) k].rank) != dn) continue;
      if (sc_send_[(size_t) k].nblocks <= 0) continue;    // an EMPTY swap is invisible
      if (red_swap_a < 0) red_swap_a = k;
      else if (red_swap_b < 0) { red_swap_b = k; break; }
    }
    if (red_swap_b >= 0) {
      ++red_swaps;
      std::fprintf(stderr,
                   "RBDMK RED-NODE-SCATTER-DST: swapping the section destinations of scatter edges "
                   "%d and %d (ranks %d and %d) on node %d\n",
                   red_swap_a, red_swap_b, s_->recv_peers()[(size_t) red_swap_a].rank,
                   s_->recv_peers()[(size_t) red_swap_b].rank, dn);
    }
#endif
    for (int k = 0; k < nr; ++k) {
      if (!sc_send_relay_[(size_t) k]) continue;
      if (sc_nm_->node_of(s_->recv_peers()[(size_t) k].rank) != dn) continue;
      const RbdmkLeafEdge &E = sc_send_[(size_t) k];
      const long long nid = (E.op == RBDMK_LEAF_NEW) ? E.nblocks : 0;
      char *sb = nd_sec_.data();
      RbdmkNodeSecHdr *h = reinterpret_cast<RbdmkNodeSecHdr *>(sb);
      h->wire_bytes = env_wire_bytes(E.op, E.nblocks, nid);
      h->op = E.op;
      h->n = (int) nid;
      long long sbytes = (long long) sizeof(RbdmkNodeSecHdr);
      if (nid) {
        std::memcpy(sb + sbytes, E.ids.data(), (size_t) nid * sizeof(long long));
        sbytes += nid * (long long) sizeof(long long);
      }
      // The reference list is the edge's OWN id order -- block m of the
      // rebuilt envelope is ids[m], exactly as the direct packer wrote it.
      int dst_k = k;
#ifdef RBDMK_RED_NODE_SCATTER_DST
      if (k == red_swap_a && red_swap_b >= 0) dst_k = red_swap_b;
      else if (k == red_swap_b && red_swap_a >= 0) dst_k = red_swap_a;
#endif
      relay_->stage(s_->recv_peers()[(size_t) dst_k].rank, sb, (size_t) sbytes,
                    E.nblocks > 0 ? E.ids.data() : nullptr, E.nblocks);
#ifdef RBDMK_RED_NODE_OVERSTAGE
      // [Task 4 review, item 5] CF-3's fail-first: stage the SAME edge's section
      // twice. Every edge registers max_sections = 1, so the second call must be
      // refused BY THAT EDGE, naming it -- which is the whole point of moving the
      // bound check to the culprit instead of letting a packet capacity blow up
      // three hops downstream.
      relay_->stage(s_->recv_peers()[(size_t) dst_k].rank, sb, (size_t) sbytes,
                    E.nblocks > 0 ? E.ids.data() : nullptr, E.nblocks);
#endif
    }
  }
#ifdef RBDMK_RED_NODE_SCATTER_DST
  if (red_swaps == 0)
    std::fprintf(stderr,
                 "RBDMK RED-NODE-SCATTER-DST: *** NOT INJECTED on this rank this phase *** -- no "
                 "destination node had TWO off-node consumers with a non-empty layout, so there "
                 "was no pair of sections to swap. A control that cannot inject proves nothing; "
                 "the runner must require a real swap banner somewhere in the world.\n");
#endif
}

// ---------------------------------------------------------------------------
// Consumer side: rebuild the byte-exact envelope out of the delivered packet
// ---------------------------------------------------------------------------
// The relay pushes, per self-contained packet, every BLOCK first and then every
// SECTION [G6/CF-9]. Only the section knows the id ORDER, so blocks are parked
// per source edge here and consumed when that edge's section arrives.
//
// THE ORDERING ASSUMPTION, AND WHY IT IS CHECKED RATHER THAN TRUSTED. Blocks of
// one source rank arrive in that group's wire order, which is first-reference
// order, which for this protocol is the section's own id order. Relying on that
// silently would be exactly the "two texts that happen to agree" pattern this
// project keeps getting burned by -- so the rebuild below compares each parked
// block's KEY against the id it is about to be placed at, and a mismatch is
// fatal and named. One comparison per block; if the relay's delivery order ever
// changes, this fails loudly instead of scattering the wrong leaf's field.
void RbdmkLeafTransport::scatter_node_block(int src_grank, long long key, const void *data,
                                            size_t nbytes)
{
  const int j = (src_grank >= 0 && src_grank < (int) sc_recv_slot_of_grank_.size())
      ? sc_recv_slot_of_grank_[(size_t) src_grank]
      : -1;
  if (j < 0)
    die("scatter node: a relay block arrived from a rank that is not one of my off-node scatter "
        "sources");
  if ((long long) nbytes != blk_total_)
    die("scatter node: a relay block is not one fused leaf block wide -- the two ends disagree "
        "about the fused layout, which init()'s layout Allreduce is supposed to have caught");
  nd_blk_ptr_[(size_t) j].push_back(data);
  nd_blk_key_[(size_t) j].push_back(key);
}

void RbdmkLeafTransport::scatter_node_section(int src_grank, const void *data, size_t nbytes,
                                              const long long *refs, int nrefs)
{
  const int C = (int) cl_.size();
  const int j = (src_grank >= 0 && src_grank < (int) sc_recv_slot_of_grank_.size())
      ? sc_recv_slot_of_grank_[(size_t) src_grank]
      : -1;
  if (j < 0)
    die("scatter node: a relay section arrived from a rank that is not one of my off-node scatter "
        "sources");
  if (nbytes < sizeof(RbdmkNodeSecHdr)) die("scatter node: a relay section is shorter than its head");
  const RbdmkNodeSecHdr *h = reinterpret_cast<const RbdmkNodeSecHdr *>(data);
  const long long nblocks = (h->op == RBDMK_LEAF_EMPTY) ? 0 : (long long) nrefs;
  if (nd_nbytes_[(size_t) j] >= 0)
    die("scatter node: two sections arrived for one scatter source edge in one phase -- the leaf "
        "protocol is exactly one envelope per directed edge per phase");
  // Rebuild INTO sc_rbuf_[j], at the direct path's own layout, so the decode
  // and unpack below see precisely the bytes the wire would have delivered.
  char *env = reinterpret_cast<char *>(sc_rbuf_[(size_t) j].data());
  RbdmkLeafHdr *eh = reinterpret_cast<RbdmkLeafHdr *>(env);
  eh->op = h->op;
  eh->n = h->n;
  if (nblocks != (long long) nd_blk_key_[(size_t) j].size())
    die("scatter node: the delivered section references a different number of blocks than the "
        "packet carried for this source -- the relay's per-section reference list and its block "
        "directory disagree");
  for (long long m = 0; m < nblocks; ++m) {
    if (nd_blk_key_[(size_t) j][(size_t) m] != refs[m])
      die("scatter node: block %lld of this packet is not the block the section's reference list "
          "names -- the relay delivered a source's blocks in an order other than its section's "
          "reference order, which the envelope rebuild depends on");
    const char *src = reinterpret_cast<const char *>(nd_blk_ptr_[(size_t) j][(size_t) m]);
    for (int q = 0; q < C; ++q)
      std::memcpy(env + payload_offset(q, nblocks) + m * blk_[(size_t) q],
                  src + blk_pre_[(size_t) q], (size_t) blk_[(size_t) q]);
  }
  if (h->op == RBDMK_LEAF_NEW)
    std::memcpy(env + (long long) sizeof(RbdmkLeafHdr) + nblocks * blk_total_,
                reinterpret_cast<const char *>(data) + sizeof(RbdmkNodeSecHdr),
                (size_t) h->n * sizeof(long long));
  nd_nbytes_[(size_t) j] = h->wire_bytes;
}

#ifdef RBDMK_TREE_PERSISTENT
// O4 [experiment, §10]: free every currently-active persistent request (both
// phases) and drop the compacted arrays. Safe to call when nothing is built
// (both arrays already empty -- the loops below simply do not execute). Must
// run BEFORE red_rbuf_/sc_rbuf_ are resized: a persistent request's buffer
// address and byte count are fixed at MPI_Recv_init and a resize could move or
// shrink the buffer out from under a still-active request.
void RbdmkLeafTransport::free_persistent()
{
  for (MPI_Request &r : rpersist_red_)
    if (r != MPI_REQUEST_NULL) {
      MPI_Request_free(&r);
      ++persist_free_;
    }
  for (MPI_Request &r : rpersist_sc_)
    if (r != MPI_REQUEST_NULL) {
      MPI_Request_free(&r);
      ++persist_free_;
    }
  rpersist_red_.clear();
  rpersist_sc_.clear();
  rslot_red_.clear();
  rslot_sc_.clear();
}
#endif

void RbdmkLeafTransport::reset()
{
  cl_.clear();
  s_ = nullptr;
  sched_epoch_ = -1;
  blk_total_ = 0;
  for (int c = 0; c < MAX_CHANNELS; ++c) blk_[c] = blk_pre_[c] = cdata_[c] = cdata_r_[c] = 0;
}

void RbdmkLeafTransport::add_client(RbdmkLeafPayload *c)
{
  if (!c) die("add_client: null payload channel");
  for (RbdmkLeafPayload *e : cl_)
    if (e == c)
      die("add_client: this channel is already a client of this transport -- reset() must run "
          "before the channels re-register, which is what an epoch rebuild does");
  if ((int) cl_.size() >= MAX_CHANNELS)
    die("add_client: more payload channels than one fused packet carries");
  cl_.push_back(c);
}

// The TRUE fused layout: channel c's region base inside an envelope carrying
// `nblocks` blocks. Header, then the channels in registration order, then the
// ids. Every term is a multiple of 8 (see the alignment derivation in the
// header), so every base is 8-aligned for every nblocks.
long long RbdmkLeafTransport::payload_offset(int c, long long nblocks) const
{
  return (long long) sizeof(RbdmkLeafHdr) + nblocks * blk_pre_[(size_t) c];
}

// What the SENDER writes at. Identical to payload_offset except under RED-F.
long long RbdmkLeafTransport::pack_offset(int c, long long nblocks) const
{
#ifdef RBDMK_RED_FUSE_SWAP
  // RED-F. The sender writes channel c's blocks into channel (C-1-c)'s region;
  // the receiver still decodes by the true layout. Every count, every id, every
  // opcode and the total byte length are UNCHANGED -- the head's doubles simply
  // arrive where the tail's floats belong. That is precisely the failure mode a
  // fused packet has and two separate messages do not, so it is the control the
  // fusion has to ship with. (It is applied here, on the send side only: a swap
  // applied at both ends is self-consistent and therefore invisible.)
  if ((int) cl_.size() >= 2)
    return (long long) sizeof(RbdmkLeafHdr) +
        nblocks * blk_pre_[(size_t) ((int) cl_.size() - 1 - c)];
#endif
  return payload_offset(c, nblocks);
}

long long RbdmkLeafTransport::env_bytes(long long nblocks, long long nids) const
{
  return (long long) sizeof(RbdmkLeafHdr) + nblocks * blk_total_ +
      nids * (long long) sizeof(long long);
}

// The wire length of an envelope, opcode included. EMPTY is the special case
// and the only one: it carries neither ids nor payload, so the `n` word would
// be four bytes of nothing on the message type that is the MAJORITY of the
// traffic at high rank count (1789 of 1920 at np=96 live). The receiver never
// reads `n` for EMPTY, so not sending it is safe as well as free.
long long RbdmkLeafTransport::env_wire_bytes(int op, long long nblocks, long long nids) const
{
  return op == RBDMK_LEAF_EMPTY ? (long long) sizeof(int) : env_bytes(nblocks, nids);
}

// The O2 layout + envelope capacity, split out of footprint() because it is
// ALSO the quantity the fast-path allocation audit watches (§9): a step that
// changed no membership must leave this number bit-identical.
long long RbdmkLeafTransport::layout_capacity() const
{
  long long b = 0;
  const std::vector<RbdmkLeafEdge> *es[4] = {&red_send_, &red_recv_, &sc_send_, &sc_recv_};
  for (int q = 0; q < 4; ++q)
    for (const RbdmkLeafEdge &e : *es[q]) b += (long long) e.ids.capacity() * sizeof(long long);
  const std::vector<EnvBuf> *bs[4] = {&red_sbuf_, &red_rbuf_, &sc_sbuf_, &sc_rbuf_};
  for (int q = 0; q < 4; ++q)
    for (const EnvBuf &v : *bs[q]) b += (long long) v.capacity() * (long long) sizeof(long long);
  for (const std::vector<long long> &v : smiss_) b += (long long) v.capacity() * sizeof(long long);
  return b;
}

long long RbdmkLeafTransport::footprint() const
{
  long long b = layout_capacity();
  b += (long long) req_.capacity() * (long long) sizeof(MPI_Request);
  b += (long long) rreq_.capacity() * (long long) sizeof(MPI_Request);
  b += (long long) rstat_.capacity() * (long long) sizeof(MPI_Status);
  b += (long long) rslot_.capacity() * (long long) sizeof(int);
  b += (long long) stamp_.capacity() * (long long) sizeof(unsigned);
  b += (long long) sbase_.capacity() * (long long) sizeof(long long);
  b += (long long) merge_.capacity() * (long long) sizeof(long long);
  return b;
}

// COLLECTIVE, at the epoch transition only. The two ends of an edge address the
// fused packet's regions with offsets derived from (C, w_0..w_{C-1}); if two
// ranks disagreed about that tuple every byte of every payload would land in the
// wrong channel and NOTHING in the protocol would notice -- the lengths would
// still add up. So the tuple is compared globally, once, here, rather than
// trusted because "both sides run the same source".
void RbdmkLeafTransport::check_topology_agreement()
{
  long long v[1 + MAX_CHANNELS];
  v[0] = (long long) cl_.size();
  for (int c = 0; c < MAX_CHANNELS; ++c) v[1 + c] = (c < (int) cl_.size()) ? blk_[c] : 0;
  long long lo[1 + MAX_CHANNELS], hi[1 + MAX_CHANNELS];
  MPI_Allreduce(v, lo, 1 + MAX_CHANNELS, MPI_LONG_LONG, MPI_MIN, s_->comm());
  MPI_Allreduce(v, hi, 1 + MAX_CHANNELS, MPI_LONG_LONG, MPI_MAX, s_->comm());
  for (int i = 0; i < 1 + MAX_CHANNELS; ++i)
    if (lo[i] != hi[i]) {
      char msg[448];
      std::snprintf(msg, sizeof(msg),
                    "init: the ranks disagree about the FUSED PACKET LAYOUT -- %s is %lld here but "
                    "ranges [%lld..%lld] across the communicator. Every channel's region offset is "
                    "derived from this tuple, so a disagreement routes a channel's payload into "
                    "another channel's bytes with every length still adding up.",
                    i == 0 ? "the channel count" : "a channel's per-leaf block width", v[i], lo[i],
                    hi[i]);
      die(msg);
    }
}

void RbdmkLeafTransport::init(const RbdmkTreeSchedule *sched, long long mem_cap_bytes)
{
#ifdef RBDMK_TREE_PERSISTENT
  // O4 [experiment, §10]: teardown BEFORE any buffer is touched. init() is
  // called both on a genuine epoch transition and on a plain re-registration
  // against the same epoch (every gate's H.reinit() does the latter), and
  // either way red_rbuf_/sc_rbuf_ below are about to be reassigned -- possibly
  // at a different address, possibly at a different size. A persistent
  // request bound to the OLD buffer must not survive that.
  free_persistent();
#endif
  s_ = sched;
  if (!s_) die("init: null schedule");
  if (!s_->built()) die("init: schedule has no region coverage yet -- call set_excursion() first");
  if (cl_.empty()) die("init: no payload channel registered -- add_client() must run before init()");
  mem_cap_ = mem_cap_bytes;
  sched_epoch_ = s_->epoch();
  ratio_reported_ = false;    // D10/§19: re-measure the scatter fan-out every epoch

  // ---- the fused layout ----------------------------------------------------
  blk_total_ = 0;
  for (size_t c = 0; c < cl_.size(); ++c) {
    const long long w = cl_[c]->leaf_block_bytes();
    if (w <= 0 || (w % 8) != 0)
      die("init: a channel's per-leaf block is not a positive multiple of 8 bytes. The fused "
          "layout's alignment argument is that 2*nlev*p is an EVEN slot count, so every block "
          "width is a multiple of 8 and every region -- including the head's -- starts "
          "8-aligned whatever the block count turns out to be.");
    blk_[c] = w;
    blk_pre_[c] = blk_total_;
    blk_total_ += w;
    cdata_[c] = cdata_r_[c] = 0;
  }
  check_topology_agreement();

  const size_t ns = s_->send_peers().size(), nr = s_->recv_peers().size();
  req_.clear();
  rreq_.clear();
  inject_.reset();
  scatter_.reset();
  cached_leaves = active_leaves = added_leaves = removed_leaves = 0;
  layout_rebuilds = rebuild_count = rebuild_steps = 0;
  t_rebuild = 0.0;
  epoch_steps = discovery_edges = 0;
  touched_leaves = owned_leaves = split_leaves = 0;
  for (int b = 0; b < RbdmkTreeStats::PROD_BINS; ++b) prod_hist[b] = 0;

  // ---- the EPOCH TRANSITION ------------------------------------------------
  // Every directed edge gets its static bound at the FUSED per-leaf width; the
  // aggregate is checked COLLECTIVELY against the cap BEFORE a single envelope
  // buffer is grown, with saturating arithmetic so a whole-grid coverage trips
  // the guard rather than the allocator or an integer wrap [rev3]. Each client's
  // tree-interior buffers are already resident and are charged as the fixed part.
  std::vector<long long> sbound(ns, 0), rbound(nr, 0);
  long long need = 0;
  for (RbdmkLeafPayload *c : cl_) sat_add(need, c->leaf_fixed_footprint());
  const long long per_leaf = blk_total_ + (long long) sizeof(long long);
  // WHAT THE PER-EDGE TERMS BELOW DO AND DO NOT CHARGE. The guard is a cap on the
  // ENVELOPE bytes, which are the term that scales with the payload width and the
  // only one that can run away. HOW MUCH it dominates depends on the channel mix,
  // and the honest range matters if you are sizing a cap: per_leaf is the FUSED
  // block total, so with the FP64 head ORACLE build active it is kilobytes per leaf and the id
  // bookkeeping beside it is noise, while a tail-only run at small p (p=8 gives
  // 2*nlev*p*4 = a few hundred bytes) leaves the uncharged id storage at the
  // several-percent level. So the send-side factor of 2 is an UNDER-COUNT, not the
  // exact figure -- said out loud, because a reader who assumes it is exact will
  // mis-size a cap:
  //
  //   send edge k reserves THREE bound-sized id vectors, not two --
  //     red_send_[k].ids, sc_recv_[k].ids and smiss_[k] -- plus 4 B/leaf of
  //     stamp_ (stamp_ is sized sum_k sbound[k]). Charged 16 B/leaf, reserved 28.
  //   recv edge k reserves exactly TWO -- red_recv_[k].ids and sc_send_[k].ids --
  //     so the recv line is exact.
  //   NOT PER EDGE AT ALL, and charged nowhere: merge_.reserve(widest), i.e.
  //     8 B per bounded leaf of the single widest edge. One vector for the whole
  //     transport, so it does not scale with the edge count -- which is why it is
  //     named here rather than folded into a per-edge factor.
  //
  // The per-edge gap is 12 B per bounded leaf per send edge. Widening the factor
  // would change the abort threshold of a shipped, gate-covered guard, so the
  // comment is corrected and the arithmetic is left alone -- but "well under a
  // percent" is only true of the head-bearing configurations, and this is the
  // first thing to revisit if a cap is ever tuned against a tail-only run.
  for (size_t k = 0; k < ns; ++k) {
    sbound[k] = s_->send_leaf_bound((int) k);
    // reduce SEND envelope + scatter RECV envelope ride the same bound.
    const long long e = sat_add_ret((long long) sizeof(RbdmkLeafHdr), sat_mul(sbound[k], per_leaf));
    sat_add(need, sat_mul(2, e));
    // ids: red_send_[k] + sc_recv_[k] + smiss_[k] is three, and stamp_ adds 4 B
    // more -- see the UNDER-COUNT note above.
    sat_add(need, sat_mul(sbound[k], (long long) (2 * sizeof(long long))));
  }
  for (size_t k = 0; k < nr; ++k) {
    rbound[k] = s_->recv_leaf_bound((int) k);
    // reduce RECV envelope + scatter SEND envelope, and exactly two id vectors:
    // red_recv_[k].ids + sc_send_[k].ids.
    const long long e = sat_add_ret((long long) sizeof(RbdmkLeafHdr), sat_mul(rbound[k], per_leaf));
    sat_add(need, sat_mul(2, e));
    sat_add(need, sat_mul(rbound[k], (long long) (2 * sizeof(long long))));
  }
  {
    long long worst = need;
    MPI_Allreduce(&need, &worst, 1, MPI_LONG_LONG, MPI_MAX, s_->comm());
    if (mem_cap_ > 0 && worst > mem_cap_) {
      if (s_->myrank() == 0)
        std::fprintf(stderr,
                     "RBDMK tree comm: leaf-interface footprint %lld B (worst rank) exceeds the "
                     "cap of %lld B; this rank needs %lld B for %d fused channel(s) of %lld B/leaf "
                     "over %zu send / %zu recv edges with coverage extra %d/%d/%d cells\n",
                     worst, mem_cap_, need, (int) cl_.size(), blk_total_, ns, nr,
                     s_->coverage_extra(0), s_->coverage_extra(1), s_->coverage_extra(2));
      die("init: memory cap exceeded at the epoch rebuild (collective)");
    }
  }

  // The per-edge byte bound, saturating and int-checked HERE rather than per
  // step: env_bytes() multiplies a leaf count by the fused payload width, and
  // the guard above only saturated its own aggregate -- a pathological coverage
  // that passed the cap (or ran with the cap disabled) could still wrap this
  // product and hand MPI_Irecv a negative length. The MPI int-count limit is
  // likewise an epoch-static property of the bound.
  auto edge_bytes = [&](long long nleaves) {
    const long long b =
        sat_add_ret((long long) sizeof(RbdmkLeafHdr), sat_mul(nleaves, per_leaf));
    if (b > (long long) INT_MAX)
      die("init: an edge's envelope bound exceeds an MPI int count -- the region intersection for "
          "this epoch is too large to address with a single message");
    return b;
  };
  red_send_.assign(ns, RbdmkLeafEdge());
  sc_recv_.assign(ns, RbdmkLeafEdge());
  red_recv_.assign(nr, RbdmkLeafEdge());
  sc_send_.assign(nr, RbdmkLeafEdge());
  red_sbuf_.assign(ns, EnvBuf());
  red_rbuf_.assign(nr, EnvBuf());
  sc_rbuf_.assign(ns, EnvBuf());
  sc_sbuf_.assign(nr, EnvBuf());
  smiss_.assign(ns, std::vector<long long>());
  shits_.assign(ns, 0);
  sbase_.assign(ns + 1, 0);
  long long widest = 0;
  for (size_t k = 0; k < ns; ++k) {
    const long long bb = edge_bytes(sbound[k]);
    red_send_[k].reset_epoch(sbound[k], bb);
    sc_recv_[k].reset_epoch(sbound[k], bb);
    red_send_[k].ids.reserve((size_t) sbound[k]);
    sc_recv_[k].ids.reserve((size_t) sbound[k]);
    red_sbuf_[k].assign((size_t) env_words(bb), 0);
    sc_rbuf_[k].assign((size_t) env_words(bb), 0);
    smiss_[k].reserve((size_t) sbound[k]);
    sbase_[k + 1] = sbase_[k] + sbound[k];
    widest = std::max(widest, sbound[k]);
  }
  for (size_t k = 0; k < nr; ++k) {
    const long long bb = edge_bytes(rbound[k]);
    red_recv_[k].reset_epoch(rbound[k], bb);
    sc_send_[k].reset_epoch(rbound[k], bb);
    red_recv_[k].ids.reserve((size_t) rbound[k]);
    sc_send_[k].ids.reserve((size_t) rbound[k]);
    red_rbuf_[k].assign((size_t) env_words(bb), 0);
    sc_sbuf_[k].assign((size_t) env_words(bb), 0);
    widest = std::max(widest, rbound[k]);
  }
  merge_.reserve((size_t) widest);
  stamp_.assign((size_t) sbase_[ns], 0u);
  gen_ = 0;
  const size_t nedge = ns + nr;
  req_.reserve(nedge);
  rreq_.reserve(nedge);
  rstat_.assign(nedge, MPI_Status());
  rslot_.assign(nedge, -1);
#ifdef RBDMK_TREE_PERSISTENT
  // O4 [experiment, §10]: re-init AFTER every buffer above is sized and its
  // final address is settled (MPI_Recv_init binds to that exact buffer/count
  // for the request's lifetime). Compacted, self excluded, ascending slot
  // order -- see the class-level comment. selfsend/selfrecv are schedule
  // properties, stable for the epoch, so this order is safe to reuse in
  // reduce()/scatter() every step without recomputing it.
  {
    const int selfsend = s_->send_slot_of_cart(s_->mycart());
    const int selfrecv = s_->recv_slot_of_cart(s_->mycart());
    rpersist_red_.reserve(nr);
    rslot_red_.reserve(nr);
    for (size_t k = 0; k < nr; ++k) {
      if ((int) k == selfrecv) continue;
      MPI_Request r;
      MPI_Recv_init(red_rbuf_[k].data(), (int) red_recv_[k].bound_bytes, MPI_BYTE,
                    s_->recv_peers()[k].rank, TAG_VAL, s_->comm(), &r);
      rpersist_red_.push_back(r);
      rslot_red_.push_back((int) k);
      ++persist_init_;
    }
    rpersist_sc_.reserve(ns);
    rslot_sc_.reserve(ns);
    for (size_t k = 0; k < ns; ++k) {
      if ((int) k == selfsend) continue;
      MPI_Request r;
      MPI_Recv_init(sc_rbuf_[k].data(), (int) sc_recv_[k].bound_bytes, MPI_BYTE,
                    s_->send_peers()[k].rank, TAG_SC_VAL, s_->comm(), &r);
      rpersist_sc_.push_back(r);
      rslot_sc_.push_back((int) k);
      ++persist_init_;
    }
  }
#endif
#ifdef RBDMK_RED_DOWN_STALE_MIRROR
  red_prev_mirror_.assign(nr, std::vector<long long>());
  red_prev_n_.assign(nr, 0);
#endif
}

// Per-round bookkeeping shared by reduce() and scatter(): the schedule
// staleness check, the touched-set agreement between fused channels, and the
// §18 counters that both stages contribute to.
void RbdmkLeafTransport::round_prologue(bool is_reduce)
{
  if (!s_ || !s_->built()) die("leaf round: schedule not built");
  if (red_send_.size() != s_->send_peers().size() ||
      red_recv_.size() != s_->recv_peers().size() || sched_epoch_ != s_->epoch())
    die("leaf round: the schedule was rebuilt after init() -- every peer-indexed buffer here is "
        "stale; re-init the channel after a set_excursion() that returned true");
  (is_reduce ? inject_ : scatter_).reset();
  for (size_t c = 0; c < cl_.size(); ++c) cdata_[c] = cdata_r_[c] = 0;
}

template <class T>
void RbdmkTreeComm<T>::init(const RbdmkTreeSchedule *sched, int p, long long mem_cap_bytes,
                            RbdmkLeafTransport *tr)
{
  s_ = sched;
  if (!s_) die("init: null schedule");
  if (!s_->built()) die("init: schedule has no region coverage yet -- call set_excursion() first");
  if (p <= 0) die("init: p must be positive");
  p_ = p;
  nlev_ = s_->geom()->nlev();
  width_ = (long long) nlev_ * (long long) p_;
  mem_cap_ = mem_cap_bytes;
  sched_epoch_ = s_->epoch();
  owned_.init(nlev_, p_);

  req_.clear();
  req_.reserve(s_->send_peers().size() + s_->recv_peers().size());
  stats_ = RbdmkTreeStats();
  stats_.epoch = sched_epoch_;
  pending_in_ = nullptr;
  pending_out_ = nullptr;

  // ---- upward pass storage, sized once ------------------------------------
  // up_[l] is the carry field at level l: width (l+1)*p over owned_box(l), i.e.
  // blocks 0..l level-ascending. Q_[l] is the delivered level-l field, width p.
  // ppart_[plev] holds the sibling pre-sums over the covering parent box.
  const RbdmkTreeGeom &G = *s_->geom();
  up_.assign((size_t) nlev_, RbdmkNodeFieldT<T>());
  Q_.assign((size_t) nlev_, RbdmkNodeFieldT<T>());
  I_.assign((size_t) nlev_, RbdmkNodeFieldT<T>());
  J_.assign((size_t) nlev_, RbdmkNodeFieldT<T>());
  for (int l = 0; l < nlev_; ++l) {
    up_[(size_t) l].init(G.owned_box(l, s_->mycart()), (l + 1) * p_);
    Q_[(size_t) l].init(G.owned_box(l, s_->mycart()), p_);
    I_[(size_t) l].init(G.owned_box(l, s_->mycart()), p_);
    // Same shape as the upward carry, deliberately: block j at complex offset
    // j*p, width (l+1)*p. J_ is a SEPARATE allocation rather than a reuse of
    // up_[l], which would be exactly the right size -- downward reads I(l) and
    // writes J(l) while nothing reads up_ any more, so the reuse is sound but it
    // would alias two stages' state under one name for a saving that is small
    // next to the leaf field. Revisit only with a measurement.
    J_[(size_t) l].init(G.owned_box(l, s_->mycart()), (l + 1) * p_);
  }
  const int nup = s_->n_up_levels();
  if (nup != (nlev_ > 1 ? nlev_ - 1 : 0)) die("init: schedule upward level count != nlev-1");
  if (nup > TAG_UP_MAX) die("init: tree too deep for the upward tag space");
  ppart_.assign((size_t) nup, RbdmkNodeFieldT<T>());
  upsbuf_.assign((size_t) nup, std::vector<T>());
  uprbuf_.assign((size_t) nup, std::vector<T>());
  for (int plev = 0; plev < nup; ++plev) {
    const RbdmkTreeSchedule::UpLevel &U = s_->up_level(plev);
    const int wsc = 2 * (plev + 1) * p_;
    ppart_[(size_t) plev].init(U.pbox, (plev + 1) * p_);
    long long ns_words = 0, nr_words = 0;
    for (const RbdmkTreeSchedule::UpBlock &b : U.sends) ns_words += b.count * wsc;
    for (const RbdmkTreeSchedule::UpBlock &b : U.recvs) nr_words += b.count * wsc;
    upsbuf_[(size_t) plev].assign((size_t) ns_words, T(0));
    uprbuf_[(size_t) plev].assign((size_t) nr_words, T(0));
  }

  // ---- D15 timeline storage, sized once -----------------------------------
  // The mode is read once, here, so every step of this channel agrees with
  // itself; RBDMK::setup() is what makes the ranks agree with each other.
  // tl_qready_ns_ is per LEVEL (when deliver(l) returned inside upward()) and
  // must be re-sized with every other level-indexed buffer, because the
  // staleness refusal at the top of lateral() counts on exactly that.
  tl_mode_ = rbdmk_lat_wait_mode();
  tl_qready_ns_.assign((size_t) nlev_, 0);
  // ---- THE TIMELINE SURVIVES A SCHEDULE REBUILD ---------------------------
  // tl_/tl_dropped_/tl_step_ are DELIBERATELY NOT reset here, and that is a
  // correction. init() is re-entered mid-run every time set_excursion() returns
  // true (rbdmk.cpp: `if (rebuilt) init_tree_channels();`) -- a normal,
  // documented production event, not an error path. Clearing here made `tl_`
  // the ONLY run-long accumulator in the whole report block that a rebuild
  // destroyed: `tstat_steps_` and the phase timers all survive it, so
  // SECTION-D15 would have described the post-rebuild tail of the run while
  // every timer printed beside it described the whole run, with nothing saying
  // so. It also made the "DROPPED past the cap -- this is the FIRST N phases"
  // note actively false (a run that overflowed before a rebuild reported zero
  // dropped), and re-based the CSV `step` column mid-run with no discontinuity
  // marker.
  //
  // What DOES change across a rebuild is the schedule, so the epoch is stamped
  // on every row (RbdmkLatTimeline::epoch) and the discontinuity is visible in
  // the data instead of being erased from it. The level-indexed buffers above
  // are still re-sized, which is what the rebuild actually requires.
  //
  // Cleared only on the FIRST init() of a channel, which is the one that is not
  // a rebuild.
  if (tl_epoch_seen_ < 0) {
    tl_.clear();
    tl_dropped_ = 0;
    tl_peer_.clear();          // D15b: same survives-a-rebuild rule, same reason
    tl_peer_dropped_ = 0;
    tl_step_ = -1;
  }
  tl_epoch_seen_ = sched_epoch_;

  // ---- lateral storage, sized once ----------------------------------------
  // The per-level block counts are the SCHEDULE's, so the buffers exist even for
  // a level at which this rank owns nothing (they are then empty). latsrc_ is one
  // scratch pointer array sized by the widest level's source count, so the
  // per-step path never allocates.
  if ((int) s_->n_lat_levels() != nlev_) die("init: schedule lateral level count != nlev");
  if (nlev_ > TAG_LAT_MAX) die("init: tree too deep for the lateral tag space");
  stats_.lat.assign((size_t) nlev_, RbdmkTreePhase());
#ifdef RBDMK_TREE_PERSISTENT
  // BEFORE the assign() below, not after: a persistent request still bound to
  // the old latsbuf_/latrbuf_ storage would dangle the moment these vectors are
  // reallocated. O4's free_persistent() has the same ordering rule.
  free_lat_persistent();
#endif
  latsbuf_.assign((size_t) nlev_, std::vector<T>());
  latrbuf_.assign((size_t) nlev_, std::vector<T>());
  size_t max_src = 0;
  for (int l = 0; l < nlev_; ++l) {
    const RbdmkTreeSchedule::LatLevel &L = s_->lat_level(l);
    latsbuf_[(size_t) l].assign((size_t) (L.sblocks * 2 * p_), T(0));
    latrbuf_[(size_t) l].assign((size_t) (L.rblocks * 2 * p_), T(0));
    max_src = std::max(max_src, L.src.size());
  }
#ifdef RBDMK_TREE_PERSISTENT
  // AFTER the buffers exist at their final addresses, and after sched_epoch_ is
  // set, since every request binds to both.
  init_lat_persistent();
#endif
  latsrc_.assign(max_src, nullptr);

  // ---- downward storage, sized once ---------------------------------------
  const int ndown = s_->n_down_levels();
  if (ndown != (nlev_ > 1 ? nlev_ - 1 : 0)) die("init: schedule downward level count != nlev-1");
  if (ndown > TAG_DOWN_MAX) die("init: tree too deep for the downward tag space");
  stats_.down.assign((size_t) ndown, RbdmkTreePhase());
  dnsbuf_.assign((size_t) ndown, std::vector<T>());
  dnrbuf_.assign((size_t) ndown, std::vector<T>());
  for (int plev = 0; plev < ndown; ++plev) {
    const RbdmkTreeSchedule::DownLevel &D = s_->down_level(plev);
    const int wsc = 2 * (plev + 1) * p_;    // one PARENT J block, interleaved
    long long ns_words = 0, nr_words = 0;
    for (const RbdmkTreeSchedule::DownBlock &b : D.sends) ns_words += b.count * wsc;
    for (const RbdmkTreeSchedule::DownBlock &b : D.recvs) nr_words += b.count * wsc;
    dnsbuf_[(size_t) plev].assign((size_t) ns_words, T(0));
    dnrbuf_[(size_t) plev].assign((size_t) nr_words, T(0));
  }

  // ---- O2/O3: hand the leaf wire to the transport --------------------------
  // Standalone (tr == null): this channel owns its transport, registers itself
  // as its single client, and runs the COLLECTIVE epoch transition here -- byte
  // for byte the Task 3 behaviour, since C == 1 makes the fused layout the
  // single-block one.
  //
  // Fused (tr != null): this channel becomes a client of the SHARED transport
  // and runs NO collective here. The caller must reset() the transport before
  // the first channel init()s and init() it once after the last, so that the
  // epoch transition -- the memory guard, the bounds, the DISCOVERY reset --
  // happens once for a layout that knows every channel's width.
  cidx_ = 0;
  fused_ = (tr != nullptr);
  if (!fused_) {
    tr_ = &own_;
    own_.reset();
    own_.add_client(this);
    own_.init(s_, mem_cap_);
  } else {
    tr_ = tr;
    cidx_ = tr_->nclients();
    tr_->add_client(this);
  }

  // [C6] Auto-report the §19 lateral census for this epoch, exactly once --
  // guarded so a re-init() against the SAME epoch (no rebuild; every gate's
  // H.reinit() does this) does not reprint. Sound here (unlike the version
  // that used to live inline in this function and was moved out) because
  // RBDMK::setup() now reads RBDMK_TREE_STATS and wires set_stats() BEFORE
  // ever calling init_tree_channels() -- stats_on_ is never stale at this
  // point, on the first epoch or any other.
  if (sched_epoch_ != lat_reported_epoch_) {
    report_lateral_fanout(channel_label_ ? channel_label_ : "?");
    // D10 [Task 5]: the push-vs-pull census rides the SAME once-per-epoch guard,
    // for the same [C6] reason -- it is a property of the schedule that has just
    // been (re)built, and a run with several epochs must report all of them.
    report_lateral_pushpull(channel_label_ ? channel_label_ : "?");
    lat_reported_epoch_ = sched_epoch_;
  }
  // A schedule rebuild invalidates every per-level node plan (and the relay's
  // epoch-static receive graph with it). It is NOT silently dropped here -- a
  // silent fall back to `direct` is exactly how a campaign cell comes to measure
  // the direct path under a node-mode label. The plan's epoch is recorded instead
  // and lateral() refuses to run a stale one, by name.
}

template <class T> RbdmkNodeFieldT<T> &RbdmkTreeComm<T>::Q(int l)
{
  if (l < 0 || l >= nlev_) die("Q(l): level out of range");
  return Q_[(size_t) l];
}

template <class T> const RbdmkNodeFieldT<T> &RbdmkTreeComm<T>::Q(int l) const
{
  if (l < 0 || l >= nlev_) die("Q(l): level out of range");
  return Q_[(size_t) l];
}

template <class T> RbdmkNodeFieldT<T> &RbdmkTreeComm<T>::I(int l)
{
  if (l < 0 || l >= (int) I_.size()) die("I(l): level out of range");
  return I_[(size_t) l];
}

template <class T> const RbdmkNodeFieldT<T> &RbdmkTreeComm<T>::I(int l) const
{
  if (l < 0 || l >= (int) I_.size()) die("I(l): level out of range");
  return I_[(size_t) l];
}

template <class T> RbdmkNodeFieldT<T> &RbdmkTreeComm<T>::J(int l)
{
  if (l < 0 || l >= (int) J_.size()) die("J(l): level out of range");
  return J_[(size_t) l];
}

template <class T> const RbdmkNodeFieldT<T> &RbdmkTreeComm<T>::J(int l) const
{
  if (l < 0 || l >= (int) J_.size()) die("J(l): level out of range");
  return J_[(size_t) l];
}

// Copy the FINEST block of the level-l carry field into Q(l). The carry's layout
// is level-ascending with block m at complex offset m*p and total width
// (l+1)*p, so the block that completes at level l is the LAST one -- offset l*p.
// This is a COPY, never an alias [F7]: Q(l) is p wide over a dense owned box,
// while up_[l] is (l+1)*p wide and keeps carrying blocks 0..l-1 upward.
template <class T> void RbdmkTreeComm<T>::deliver(int l)
{
  const RbdmkNodeFieldT<T> &src = up_[(size_t) l];
  RbdmkNodeFieldT<T> &dst = Q_[(size_t) l];
  const size_t nb = (size_t) (2 * p_) * sizeof(T);
  const int off = 2 * l * p_;
  for_box(dst.box, [&](int i, int j, int k) {
    std::memcpy(dst.at(i, j, k), src.at(i, j, k) + off, nb);
  });
  // ---- D15 [lateral.md Step 1]: `t_data_ready` for level l ------------------
  // This is the ONLY writer of Q_[l], and lateral(l)'s send side is the only
  // reader, so the instant this returns IS "where all source data required for
  // outgoing lateral packets becomes ready". upward() walks levels finest-1 -> 0
  // and lateral() is then called 0 -> L-1, so for level 0 -- the row the 19
  // campaigns quote -- this is the LAST deliver() of the step. It is NOT
  // literally upward()'s last instruction: the per-level stats block still runs
  // after it, including an O(nranks) peer scan that is microseconds at 3072
  // ranks, the same order as the skews SECTION-D15 prints. data_ready_ns
  // remains exactly "when Q(l) became readable", which is what the brief asks
  // for; it is simply not a proxy for upward()'s exit.
  if (tl_mode_ != RBDMK_LAT_WAIT_OFF && stats_on_ && l < (int) tl_qready_ns_.size())
    tl_qready_ns_[(size_t) l] = tl_ns(MPI_Wtime());
}

// ---------------------------------------------------------------------------
// Stage A: the leaf reduction, under the O2 envelope-per-edge protocol with the
// O3 FUSED PACKET
// ---------------------------------------------------------------------------
//
// The state machine, the wire format, the sizing rule and the reason there is
// no parked state are written out at RbdmkLeafEdge in the header; the fused
// packet's layout and its alignment argument are written out at
// RbdmkLeafTransport. THIS is the implementation of that spec; if the two ever
// disagree the header wins and this file is the bug.
//
// SHAPE OF A STEP. Receives go up first (their sizes are epoch-static, so
// nothing has to be computed to post them), then the pack decides each send
// edge's opcode and posts it, then the receives are waited on and unpacked. An
// unchanged step therefore executes: one binary search and C memcpys per touched
// leaf, one header store per edge, ONE Isend/Irecv per edge FOR ALL CHANNELS.
// No counts, no ids, no sort, no map construction, no allocation.
//
// WHY THE IN-PLACE WRITE ASSUMES n == |cached|. With C > 1 a channel's region
// base depends on the block count (segregated blocks), and the block count is
// not known until the opcode is decided. The pack therefore writes at the base
// implied by the CACHED layout size -- which is the true n exactly when the edge
// ends up SAME, and SAME is the only opcode for which those bytes are the ones
// sent: an edge that gains or loses a leaf goes NEW and is repacked whole (as it
// already had to be, because the surviving blocks move). With C == 1 the prefix
// is zero and the base does not depend on n at all, so this reduces to the Task
// 3 code exactly.
#ifdef RBDMK_RED_OMIT_NEW_LEAF
// THE RED'S ACTIVE WINDOW, in reduce() calls -- i.e. in timesteps, since reduce() runs once per
// step. TEST-ONLY CODE: the whole thing is inside the RED macro, so it does not exist in any
// build that does not already carry the injected fault.
//
// WHY A WINDOW. RED-B below drops charge on EVERY step, and an every-step fault elevates the
// BACKGROUND (the median of the per-step deviation), which is what dyn_check.py's tight
// assertion reads. That proves the gate catches persistent faults and nothing more. A fault
// bounded to a MINORITY of steps -- one bad epoch rebuild, a window between two schedule
// rebuilds -- leaves the median alone by construction, so whether the gate catches THAT is a
// separate question and needs a separate injection. RBDMK_RED_WINDOW="lo:hi" is that injection:
// the fault is active only for calls in [lo, hi].
//
// Unset (the default) = active on every call, i.e. RED-B's original every-step behaviour,
// unchanged. Parsed ONCE into a function-local static; the counter is bumped once per reduce()
// and is a step index because reduce() is the once-per-step leaf round.
static bool rbdmk_red_window_active(long long call)
{
  static const bool parsed = true;
  static long long lo = -1, hi = -1;
  static bool init = false;
  if (!init) {
    init = parsed;
    const char *e = std::getenv("RBDMK_RED_WINDOW");
    if (e && *e) {
      const char *colon = std::strchr(e, ':');
      if (colon) {
        lo = std::atoll(e);
        hi = std::atoll(colon + 1);
      }
    }
  }
  if (lo < 0 || hi < lo) return true;    // no window => every step, as before
  return call >= lo && call <= hi;
}
#endif

void RbdmkLeafTransport::reduce()
{
#ifdef RBDMK_RED_OMIT_NEW_LEAF
  // Step index for the RED window above. Only compiled into an injected build.
  static long long red_call = -1;
  ++red_call;
  const bool red_on = rbdmk_red_window_active(red_call);
#endif
  round_prologue(true);
  const int C = (int) cl_.size();
  const RbdmkTreeGeom &G = *s_->geom();
  const int lv = G.near_leaf_level();
  const long long nleaf = G.nnodes(lv);
  const int ns = (int) red_send_.size(), nr = (int) red_recv_.size();
  const int selfsend = s_->send_slot_of_cart(s_->mycart());
  const int selfrecv = s_->recv_slot_of_cart(s_->mycart());
  if ((selfsend < 0) != (selfrecv < 0))
    die("reduce_leaves: self is a peer in one direction only -- the send/recv predicate is not "
        "the same expression on both sides");

  RbdmkTreePhase &ph = inject_;
  split_leaves = 0;
  owned_leaves = 0;
  for (int b = 0; b < RbdmkTreeStats::PROD_BINS; ++b) prod_hist[b] = 0;
  // The per-step layout counters are reset HERE and accumulated by BOTH leaf
  // stages, because a step's membership churn is one event seen from two
  // directions and reporting it twice under two names would double-count it.
  layout_rebuilds = 0;
  added_leaves = 0;
  removed_leaves = 0;
  cached_leaves = 0;
  active_leaves = 0;
  t_rebuild = 0.0;
  ++epoch_steps;
  discovery_edges = 0;
  for (int k = 0; k < ns; ++k)
    discovery_edges += (red_send_[(size_t) k].valid ? 0 : 1) + (sc_recv_[(size_t) k].valid ? 0 : 1);
  for (int k = 0; k < nr; ++k)
    discovery_edges += (red_recv_[(size_t) k].valid ? 0 : 1) + (sc_send_[(size_t) k].valid ? 0 : 1);

  const double t_start = MPI_Wtime();
#ifdef RBDMK_TREE_ALLOC_AUDIT
  // Only under the audit: layout_capacity() walks every edge vector and every
  // envelope buffer, which is exactly the kind of per-step bookkeeping this
  // path exists to not do. Production must not pay for its own audit.
  const long long cap_before = layout_capacity();
#endif

  // ---- the touched set, and the FUSED CHANNELS' AGREEMENT ON IT ------------
  // The primary client's touched leaves drive the routing. Every other channel
  // must have touched EXACTLY the same leaves -- which it does by construction
  // (the injectors walk the same owned atoms and bin them with the same
  // cell_of), and which is CHECKED rather than trusted, because a fused packet
  // whose channels disagreed about which leaves it carries would deliver one
  // channel's blocks under the other channel's ids.
  const std::vector<long long> &touch = cl_[0]->leaf_touched();
  for (int c = 1; c < C; ++c) {
    const std::vector<long long> &o = cl_[(size_t) c]->leaf_touched();
    if (o.size() != touch.size()) {
      char msg[288];
      std::snprintf(msg, sizeof(msg),
                    "reduce_leaves: FUSED CHANNEL DIVERGENCE -- channel '%s' touched %zu leaves "
                    "this step and channel '%s' touched %zu. The fused packet carries ONE leaf "
                    "layout for every channel, so the two must bin the same atoms into the same "
                    "leaves.",
                    cl_[0]->leaf_name(), touch.size(), cl_[(size_t) c]->leaf_name(), o.size());
      die(msg);
    }
#ifdef RBDMK_TREE_FUSE_GATE
    // The full set check, gate builds only: O(K log K) with scratch, which the
    // fast path may not pay. The size check above runs always and is what
    // production has.
    fga_.assign(touch.begin(), touch.end());
    fgb_.assign(o.begin(), o.end());
    std::sort(fga_.begin(), fga_.end());
    std::sort(fgb_.begin(), fgb_.end());
    if (fga_ != fgb_)
      die("reduce_leaves: FUSED CHANNEL DIVERGENCE -- the channels touched the same NUMBER of "
          "leaves but not the same SET");
#endif
  }
  touched_leaves = (long long) touch.size();
  for (int c = 0; c < C; ++c) cl_[(size_t) c]->leaf_reduce_begin();

  // One counter increment clears every hit mark. gen_ == 0 is the "never
  // stamped" value the array is initialised with, so a wrap skips it.
  if (++gen_ == 0u) {
    std::fill(stamp_.begin(), stamp_.end(), 0u);
    gen_ = 1u;
  }
  for (int k = 0; k < ns; ++k) {
    smiss_[(size_t) k].clear();
    shits_[(size_t) k] = 0;
  }

  // ---- post the receives -------------------------------------------------
  // Their sizes are the epoch-static per-edge bounds, so this happens before
  // anything is computed: the actual length comes back from MPI_Get_count.
  double t0 = MPI_Wtime();
  int nrq = 0;
#ifdef RBDMK_TREE_PERSISTENT
  // O4 [experiment, §10]: the requests already exist (MPI_Recv_init at the
  // last init()), at the same buffers and the same epoch-static bounds an
  // ordinary MPI_Irecv would use here -- MPI_Start (via a batched Startall)
  // replaces the per-step Irecv instead of creating a fresh request. rreq_ is
  // a cheap handle copy (a few pointer-sized ints), not a request creation, so
  // the Waitall/MPI_Get_count code below is untouched.
  rreq_ = rpersist_red_;
  nrq = (int) rreq_.size();
  for (int i = 0; i < nrq; ++i) rslot_[(size_t) i] = rslot_red_[(size_t) i];
  if (nrq > 0) MPI_Startall(nrq, rreq_.data());
#else
  rreq_.clear();
  for (int k = 0; k < nr; ++k) {
    if (k == selfrecv) continue;
    RbdmkLeafEdge &E = red_recv_[(size_t) k];
    MPI_Request r;    // bound_bytes was int-checked at the epoch rebuild
    MPI_Irecv(red_rbuf_[(size_t) k].data(), (int) E.bound_bytes, MPI_BYTE,
              s_->recv_peers()[(size_t) k].rank, TAG_VAL, s_->comm(), &r);
    rreq_.push_back(r);
    rslot_[(size_t) nrq++] = k;
  }
#endif
  ph.t_post += MPI_Wtime() - t0;    // pure posting -- see the D11 field doc

  // ---- pack: bucket the TOUCHED leaves by their owner ----------------------
  // The route comes from the LEAF INDEX (node_owner_cart), never from the
  // producing rank's geometry; the leaf index itself was derived by the
  // injectors from u = xw/prd. That is the whole separation this stage rests on.
  //
  // A touched leaf that is ALREADY in its edge's cached layout is written
  // straight into the envelope at its cached block offset, in EVERY channel's
  // region, and marked with this step's generation stamp. One that is not is
  // recorded in smiss_ and forces that edge (and only that edge) to rebuild.
  t0 = MPI_Wtime();
  for (const long long id : touch) {
    if (id < 0 || id >= nleaf) {
      char msg[192];
      std::snprintf(msg, sizeof(msg), "reduce_leaves: leaf id %lld outside [0,%lld) at level %d",
                    id, nleaf, lv);
      die(msg);
    }
    int c[3];
    s_->leaf_coords(id, c);
    if (!s_->in_my_producer_region(c[0], c[1], c[2])) {
      // D4 stray escape. An owned atom binned into a leaf this rank does not
      // advertise, so no schedule carries it and its charge would vanish. Hard
      // stop: the coverage is too small for this step's actual excursion.
      char ax[3][64];
      for (int d = 0; d < 3; ++d)
        RbdmkTreeSchedule::format_axis(s_->my_producer_axis(d), ax[d], (int) sizeof(ax[d]));
      char msg[768];
      std::snprintf(msg, sizeof(msg),
                    "reduce_leaves: STRAY ESCAPE -- occupied leaf id %lld (cell %d,%d,%d at level "
                    "%d) is outside my producer region x=%s y=%s z=%s, built to cover an "
                    "excursion of (%.6g,%.6g,%.6g) normalized = (%.4g,%.4g,%.4g) leaf cells. The "
                    "excursion fed to set_excursion() was too small for this step.",
                    id, c[0], c[1], c[2], lv, ax[0], ax[1], ax[2], s_->excursion_norm(0),
                    s_->excursion_norm(1), s_->excursion_norm(2),
                    s_->excursion_norm(0) * G.ncell(lv, 0), s_->excursion_norm(1) * G.ncell(lv, 1),
                    s_->excursion_norm(2) * G.ncell(lv, 2));
      die(msg);
    }
    long long route = id;
#ifdef RBDMK_RED_SEAM_WRAP
    // RED-G: a leaf sitting ON the periodic seam (cell 0 of an axis) is
    // subscribed under its OPPOSITE wrapped image (cell n-1) instead. Counts
    // are unchanged; only the wrap is wrong, which is exactly the seam bug the
    // canonical wrap-set exists to exclude.
    {
      int rc[3] = {c[0], c[1], c[2]};
      bool seam = false;
      for (int d = 0; d < 3; ++d)
        if (rc[d] == 0) {
          rc[d] = G.ncell(lv, d) - 1;
          seam = true;
        }
      if (seam) route = G.node_id(lv, rc[0], rc[1], rc[2]);
    }
    s_->leaf_coords(route, c);
#endif
    const int ocart = G.node_owner_cart(lv, c[0], c[1], c[2]);
    const int slot = s_->send_slot_of_cart(ocart);
    if (slot < 0) {
      char msg[256];
      std::snprintf(msg, sizeof(msg),
                    "reduce_leaves: leaf %lld (cell %d,%d,%d) is owned by cart %d, which is not in "
                    "my send schedule -- the producer region and the owned boxes disagree",
                    route, c[0], c[1], c[2], ocart);
      die(msg);
    }
    RbdmkLeafEdge &E = red_send_[(size_t) slot];
    const std::vector<long long>::const_iterator it =
        std::lower_bound(E.ids.begin(), E.ids.end(), route);
    if (it != E.ids.end() && *it == route) {
      const long long pos = (long long) (it - E.ids.begin());
      unsigned &st = stamp_[(size_t) (sbase_[(size_t) slot] + pos)];
      if (st == gen_)
        die("reduce_leaves: the same leaf id appeared twice in one step's occupied() set");
      st = gen_;
      ++shits_[(size_t) slot];
      char *env = reinterpret_cast<char *>(red_sbuf_[(size_t) slot].data());
      const long long nb = (long long) E.ids.size();    // the SAME-opcode block count
      for (int q = 0; q < C; ++q) {
        const void *b = cl_[(size_t) q]->leaf_reduce_src(id);
        if (!b) die("reduce_leaves: a channel does not hold a partial for a touched leaf");
        std::memcpy(env + pack_offset(q, nb) + pos * blk_[q], b, (size_t) blk_[q]);
      }
    } else {
#ifdef RBDMK_RED_OMIT_NEW_LEAF
      // RED-B: the FIRST newly touched leaf on each edge is dropped. Its charge
      // never reaches the owner and the consumer never gets the field back --
      // "an atom crossed into a leaf and the schedule did not follow".
      //
      // `red_on` is TRUE on every step unless RBDMK_RED_WINDOW bounds it (see the
      // note at rbdmk_red_window_active): with no window this is RED-B exactly as
      // it was, and with one the same fault becomes BURST-shaped.
      if (red_on && smiss_[(size_t) slot].empty() && !E.ids.empty()) continue;
#endif
      smiss_[(size_t) slot].push_back(route);
    }
  }

  // ---- decide each send edge's opcode, and rebuild the ones that changed ---
  for (int k = 0; k < ns; ++k) {
    RbdmkLeafEdge &E = red_send_[(size_t) k];
    const long long cur = (long long) shits_[(size_t) k] + (long long) smiss_[(size_t) k].size();
    bool same = E.valid && smiss_[(size_t) k].empty() &&
        (long long) shits_[(size_t) k] == (long long) E.ids.size();
#ifdef RBDMK_RED_STALE_MEMBERSHIP
    // RED-D: pretend the membership never changed. The cached layout is sent
    // verbatim (SAME, with whatever payload the refill left behind) even after
    // a migration moved atoms between leaves -- the "stale producer membership"
    // control. It can only fire once a layout exists, so DISCOVERY is exempt.
    if (E.valid && !E.ids.empty()) same = true;
#endif
    if (cur == 0 && !same) {
      E.op = RBDMK_LEAF_EMPTY;
      E.nblocks = 0;
      ++E.empties;
    } else if (same) {
      E.op = RBDMK_LEAF_SAME;
      E.nblocks = (int) E.ids.size();
      ++E.sames;
    } else {
      // LAYOUT CHANGE, one edge only. The new ordered list is the SORTED MERGE
      // of the survivors (already ascending: they are the stamped entries of an
      // ascending list) and the newly touched ids.
      const double tr0 = MPI_Wtime();
      std::vector<long long> &miss = smiss_[(size_t) k];
      std::sort(miss.begin(), miss.end());
      merge_.clear();
      size_t a = 0, bidx = 0;
      const long long base = sbase_[(size_t) k];
      while (a < E.ids.size() || bidx < miss.size()) {
        if (a < E.ids.size() && stamp_[(size_t) (base + (long long) a)] != gen_) {
          ++a;    // dropped: cached but not touched this step
          continue;
        }
        if (a >= E.ids.size()) merge_.push_back(miss[bidx++]);
        else if (bidx >= miss.size()) merge_.push_back(E.ids[a++]);
        else if (E.ids[a] < miss[bidx]) merge_.push_back(E.ids[a++]);
        else if (miss[bidx] < E.ids[a]) merge_.push_back(miss[bidx++]);
        else die("reduce_leaves: a leaf id is both cached and 'newly touched' on the same edge");
      }
      added_leaves += (long long) miss.size();
      removed_leaves += (long long) E.ids.size() - (long long) shits_[(size_t) k];
      if ((long long) merge_.size() > E.bound_leaves) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "reduce_leaves: %zu leaves want edge -> rank %d, whose region-intersection "
                      "bound for this epoch is only %lld -- the schedule and the binning disagree",
                      merge_.size(), s_->send_peers()[(size_t) k].rank, E.bound_leaves);
        die(msg);
      }
      E.ids.assign(merge_.begin(), merge_.end());
      E.valid = true;
      E.op = RBDMK_LEAF_NEW;
      E.nblocks = (int) E.ids.size();
      ++E.news;
      ++layout_rebuilds;
      // Repack the WHOLE edge, every channel: the surviving blocks moved, and
      // with C > 1 so did every region base.
      char *env = reinterpret_cast<char *>(red_sbuf_[(size_t) k].data());
      for (int m = 0; m < E.nblocks; ++m)
        for (int q = 0; q < C; ++q) {
          const void *b = cl_[(size_t) q]->leaf_reduce_src(E.ids[(size_t) m]);
          if (!b) die("reduce_leaves: an id in the rebuilt layout is not in this step's partials");
          std::memcpy(env + pack_offset(q, E.nblocks) + (long long) m * blk_[q], b,
                      (size_t) blk_[q]);
        }
      // The ids ride AFTER every channel's payload; see the wire format.
      std::memcpy(env + (long long) sizeof(RbdmkLeafHdr) + (long long) E.nblocks * blk_total_,
                  E.ids.data(), (size_t) E.nblocks * sizeof(long long));
      t_rebuild += MPI_Wtime() - tr0;
    }
#ifdef RBDMK_RED_DISCOVERY_SAME
    // The DISCOVERY control: the very first envelope of an epoch claims SAME.
    // The receiver has no layout to unpack it against and its assert must fire.
    // Self is exempt on purpose -- the local mirror would trip its own copy of
    // the assert first and the WIRE-side receiver, which is the one that could
    // otherwise unpack against the previous epoch's layout, would never be
    // reached.
    if (k != selfsend && E.op == RBDMK_LEAF_NEW && E.news == 1) E.op = RBDMK_LEAF_SAME;
#endif
#ifdef RBDMK_RED_PACK_ORDER
    // RED-E: swap the first two packed blocks, in every channel. The COUNT is
    // unchanged, the id list is unchanged, only the payload order is wrong --
    // the failure mode a cached ordering has that a per-step id list does not.
    if (E.nblocks >= 2) {
      char *env = reinterpret_cast<char *>(red_sbuf_[(size_t) k].data());
      for (int q = 0; q < C; ++q) {
        char *pay = env + pack_offset(q, E.nblocks);
        for (long long j = 0; j < blk_[q]; ++j) std::swap(pay[j], pay[blk_[q] + j]);
      }
    }
#endif
    RbdmkLeafHdr *h = reinterpret_cast<RbdmkLeafHdr *>(red_sbuf_[(size_t) k].data());
    h->op = E.op;
    h->n = (E.op == RBDMK_LEAF_NEW) ? E.nblocks : 0;
  }
  ph.t_pack = MPI_Wtime() - t0;

  // ---- post the sends: exactly one envelope per non-self edge, ALL CHANNELS -
  t0 = MPI_Wtime();
  req_.clear();
  for (int k = 0; k < ns; ++k) {
    if (k == selfsend) continue;
    RbdmkLeafEdge &E = red_send_[(size_t) k];
    const long long nid = (E.op == RBDMK_LEAF_NEW) ? E.nblocks : 0;
    const long long len = env_wire_bytes(E.op, E.nblocks, nid);
    // The per-step guard is LOCAL and fatal: a collective here would be a
    // collective on a subset of ranks, which is a deadlock, not a diagnostic.
    if (len > E.bound_bytes) die("reduce_leaves: envelope exceeds this edge's epoch byte bound");
    MPI_Request r;
    MPI_Isend(red_sbuf_[(size_t) k].data(), (int) len, MPI_BYTE,
              s_->send_peers()[(size_t) k].rank, TAG_VAL, s_->comm(), &r);
    req_.push_back(r);
    ++ph.msgs;
    ph.bytes += len;
    ph.ctl_bytes += len - (long long) E.nblocks * blk_total_;
    ph.data_bytes += (long long) E.nblocks * blk_total_;
    for (int q = 0; q < C; ++q) cdata_[(size_t) q] += (long long) E.nblocks * blk_[q];
    ph.id_words += nid;
    if (E.op == RBDMK_LEAF_EMPTY) {
      ++ph.ctl_msgs;
      ++ph.empties;
    } else {
      ++ph.data_msgs;
      if (E.op == RBDMK_LEAF_NEW) ++ph.news;
      else ++ph.sames;
    }
    // D11: the ONE site the accounting-gate RED targets (see the classifier's
    // own doc comment) -- everywhere else always classifies.
#ifdef RBDMK_RED_LOCALITY_SUM
    classify_send(ph, nm_, s_->myrank(), s_->send_peers()[(size_t) k].rank, len, stats_on_, false,
                  mat_);
#else
    classify_send(ph, nm_, s_->myrank(), s_->send_peers()[(size_t) k].rank, len, stats_on_, true,
                  mat_);
#endif
  }
  ph.t_post += MPI_Wtime() - t0;    // pure posting

  // ---- self-delivery: the same state machine, no wire ----------------------
  if (selfrecv >= 0) {
    const RbdmkLeafEdge &SE = red_send_[(size_t) selfsend];
    RbdmkLeafEdge &RE = red_recv_[(size_t) selfrecv];
    RE.op = SE.op;
    RE.nblocks = SE.nblocks;
    if (SE.op == RBDMK_LEAF_NEW) {
      RE.ids.assign(SE.ids.begin(), SE.ids.end());
      RE.valid = true;
      ++RE.news;
    } else if (SE.op == RBDMK_LEAF_SAME) {
      if (!RE.valid) die("reduce_leaves: SAME on the self edge while it is still in DISCOVERY");
      ++RE.sames;
    } else {
      ++RE.empties;
    }
  }

  // ---- wait for the envelopes and decode their headers ---------------------
  t0 = MPI_Wtime();
  if (!rreq_.empty()) MPI_Waitall((int) rreq_.size(), rreq_.data(), rstat_.data());
  ph.t_wait += MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  for (int i = 0; i < nrq; ++i) {
    const int k = rslot_[(size_t) i];
    RbdmkLeafEdge &E = red_recv_[(size_t) k];
    int nbytes = 0;
    MPI_Get_count(&rstat_[(size_t) i], MPI_BYTE, &nbytes);
    const RbdmkLeafHdr *h = reinterpret_cast<const RbdmkLeafHdr *>(red_rbuf_[(size_t) k].data());
    long long nid = 0;
    if (h->op == RBDMK_LEAF_EMPTY) {
      E.nblocks = 0;
      ++E.empties;
    } else if (h->op == RBDMK_LEAF_SAME) {
      if (!E.valid) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "reduce_leaves: DISCOVERY VIOLATION -- rank %d sent SAME on an edge with no "
                      "agreed layout in epoch %lld. The first envelope of an epoch must be NEW or "
                      "EMPTY; unpacking this one would address a layout from the PREVIOUS epoch.",
                      s_->recv_peers()[(size_t) k].rank, sched_epoch_);
        die(msg);
      }
      E.nblocks = (int) E.ids.size();
      ++E.sames;
    } else if (h->op == RBDMK_LEAF_NEW) {
      if (h->n <= 0 || (long long) h->n > E.bound_leaves)
        die("reduce_leaves: NEW envelope declares a block count outside this edge's epoch bound");
      nid = h->n;
      E.nblocks = h->n;
      const long long *ids = reinterpret_cast<const long long *>(
          reinterpret_cast<const char *>(red_rbuf_[(size_t) k].data()) +
          (long long) sizeof(RbdmkLeafHdr) + (long long) E.nblocks * blk_total_);
      // The delta is counted before the list is replaced; both are sorted, so
      // it is one linear pass.
      {
        size_t a = 0, b = 0;
        while (a < E.ids.size() || b < (size_t) E.nblocks) {
          if (a >= E.ids.size()) { ++added_leaves; ++b; }
          else if (b >= (size_t) E.nblocks) { ++removed_leaves; ++a; }
          else if (E.ids[a] < ids[b]) { ++removed_leaves; ++a; }
          else if (ids[b] < E.ids[a]) { ++added_leaves; ++b; }
          else { ++a; ++b; }
        }
      }
      E.ids.assign(ids, ids + E.nblocks);
      E.valid = true;
      ++E.news;
      ++layout_rebuilds;
    } else {
      die("reduce_leaves: unknown envelope opcode");
    }
    const long long want = env_wire_bytes(h->op, E.nblocks, nid);
    if ((long long) nbytes != want) {
      char msg[256];
      std::snprintf(msg, sizeof(msg),
                    "reduce_leaves: rank %d sent a %d-byte envelope but opcode 0x%X with %d blocks "
                    "requires %lld -- the two ends disagree about the cached layout",
                    s_->recv_peers()[(size_t) k].rank, nbytes, h->op, E.nblocks, want);
      die(msg);
    }
    ++ph.msgs_recv;
    ph.bytes_recv += nbytes;
    ph.ctl_bytes_recv += want - (long long) E.nblocks * blk_total_;
    ph.data_bytes_recv += (long long) E.nblocks * blk_total_;
    for (int q = 0; q < C; ++q) cdata_r_[(size_t) q] += (long long) E.nblocks * blk_[q];
    ph.id_words_recv += nid;
    classify_recv(ph, nm_, s_->myrank(), s_->recv_peers()[(size_t) k].rank, nbytes, stats_on_,
                  mat_);
    if (h->op == RBDMK_LEAF_EMPTY) {
      ++ph.ctl_msgs_recv;
      ++ph.empties_recv;
    } else {
      ++ph.data_msgs_recv;
      if (h->op == RBDMK_LEAF_NEW) ++ph.news_recv;
      else ++ph.sames_recv;
    }
  }

  // ---- unpack, ACCUMULATING -----------------------------------------------
  // A leaf straddling several subdomains gets one partial per producer, so the
  // owner ADDS. Slots are visited in ascending MPI-rank order and, within a
  // slot, blocks in the cached order -- which fixes the summation order of the
  // float channel run to run, and makes the fused result BITWISE identical to
  // the unfused one (fusion changes which message a block arrives in, never the
  // order in which blocks are added).
  contrib_.clear();    // keeps the buckets; see the member's declaration
  long long total_blocks = 0;
  for (int k = 0; k < nr; ++k) {
    const RbdmkLeafEdge &E = red_recv_[(size_t) k];
    const bool self = (k == selfrecv);
    const int cnt = E.nblocks;
    const long long *ids = E.ids.data();
    const char *env = self
        ? reinterpret_cast<const char *>(red_sbuf_[(size_t) selfsend].data())
        : reinterpret_cast<const char *>(red_rbuf_[(size_t) k].data());
    for (int m = 0; m < cnt; ++m) {
      const long long id = ids[m];
      if (id < 0 || id >= nleaf) die("reduce_leaves: received a leaf id outside the grid");
      int c[3];
      s_->leaf_coords(id, c);
      if (!(s_->recv_axis(k, 0).contains(c[0]) && s_->recv_axis(k, 1).contains(c[1]) &&
            s_->recv_axis(k, 2).contains(c[2])) ||
          G.node_owner_cart(lv, c[0], c[1], c[2]) != s_->mycart()) {
        char msg[320];
        std::snprintf(msg, sizeof(msg),
                      "reduce_leaves: rank %d sent me leaf %lld (cell %d,%d,%d) which is not in "
                      "(its producer region INTERSECT my owned box) -- the two sides derived "
                      "different schedules",
                      s_->recv_peers()[(size_t) k].rank, id, c[0], c[1], c[2]);
        die(msg);
      }
      for (int q = 0; q < C; ++q)
        cl_[(size_t) q]->leaf_reduce_add(id, env + payload_offset(q, cnt) + (long long) m * blk_[q]);
      ++contrib_[id];
      ++total_blocks;
    }
  }
  ph.t_unpack = MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  if (!req_.empty()) MPI_Waitall((int) req_.size(), req_.data(), MPI_STATUSES_IGNORE);
  ph.t_wait += MPI_Wtime() - t0;

  // ---- statistics: measured counts, not estimates -------------------------
  ph.nodes = total_blocks;
  for (int k = 0; k < ns; ++k) {
    ph.max_fanout = std::max(ph.max_fanout, red_send_[(size_t) k].nblocks);
    cached_leaves += (long long) red_send_[(size_t) k].ids.size();
    active_leaves += red_send_[(size_t) k].nblocks;
  }
  for (int k = 0; k < nr; ++k) {
    ph.max_fanin = std::max(ph.max_fanin, red_recv_[(size_t) k].nblocks);
    cached_leaves += (long long) red_recv_[(size_t) k].ids.size();
    active_leaves += red_recv_[(size_t) k].nblocks;
  }
  {
    std::vector<char> seen((size_t) s_->ncart(), 0);
    for (int k = 0; k < ns; ++k)
      if (k != selfsend && red_send_[(size_t) k].nblocks > 0)
        seen[(size_t) s_->send_peers()[(size_t) k].cart] = 1;
    for (int k = 0; k < nr; ++k)
      if (k != selfrecv && red_recv_[(size_t) k].nblocks > 0)
        seen[(size_t) s_->recv_peers()[(size_t) k].cart] = 1;
    int np = 0;
    for (char v : seen) np += v ? 1 : 0;
    ph.peers = np;
  }
  // The producer-count distribution over the leaves I OWN, and split_leaves as its
  // c >= 2 tail. One pass over a map that was built anyway; nothing here is
  // modelled from peer counts or region volumes.
  owned_leaves = (long long) contrib_.size();
  for (const std::pair<const long long, int> &e : contrib_) {
    if (e.second >= 2) ++split_leaves;
    int b = e.second;
    if (b < 0) b = 0;
    if (b >= RbdmkTreeStats::PROD_BINS) b = RbdmkTreeStats::PROD_BINS - 1;
    ++prod_hist[b];
  }
  if (layout_rebuilds > 0) {
    rebuild_count += layout_rebuilds;
    ++rebuild_steps;
  }
#ifdef RBDMK_RED_FASTPATH_ALLOC
  // The audit's own control: grow a layout vector on an unchanged step. If the
  // audit cannot see this, it cannot see a real regression either.
  if (layout_rebuilds == 0 && !red_send_.empty())
    red_send_[0].ids.reserve(red_send_[0].ids.capacity() + 8);
#endif
#ifdef RBDMK_TREE_ALLOC_AUDIT
  // §9, scoped exactly as rev3 does: LAYOUT and BUFFER-CAPACITY allocations.
  // A step that rebuilt no layout must not have moved a single capacity. (The
  // RbdmkLeafField hash-node churn is deliberately NOT in this number -- it is
  // measured in the Task 1 microbench, not asserted here.)
  if (layout_rebuilds == 0 && layout_capacity() != cap_before)
    die("reduce_leaves: FAST-PATH ALLOCATION -- an unchanged-membership step changed a layout or "
        "envelope buffer capacity");
#endif
  ph.t_local = slice_local(t_start, ph);
  for (int q = 0; q < C; ++q) cl_[(size_t) q]->leaf_round_done(*this, q, true);
}

// ---------------------------------------------------------------------------
// The channel side of a leaf round: the RbdmkLeafPayload hooks
// ---------------------------------------------------------------------------
template <class T> const char *RbdmkTreeComm<T>::leaf_name() const
{
  return std::is_same<T, double>::value ? "fp64" : "fp32";
}

template <class T> const std::vector<long long> &RbdmkTreeComm<T>::leaf_touched() const
{
  if (!pending_in_)
    die("leaf round: no partial field was named for this channel -- call set_reduce_input() (or "
        "reduce_leaves(), which does it) before the transport's reduce()");
  return pending_in_->occupied();
}

template <class T> void RbdmkTreeComm<T>::leaf_reduce_begin() { owned_.begin_step(); }

template <class T> const void *RbdmkTreeComm<T>::leaf_reduce_src(long long id) const
{
  return pending_in_->find(id, 0);
}

template <class T> void RbdmkTreeComm<T>::leaf_reduce_add(long long id, const void *src)
{
  // block() may reallocate when it activates a new id, so the destination
  // pointer is re-fetched every block and never held across the loop.
  T *d = reinterpret_cast<T *>(owned_.block(id, 0));
  const T *s = reinterpret_cast<const T *>(src);
  const int wsc = (int) (2 * width_);
  for (int j = 0; j < wsc; ++j) d[j] += s[j];
}

template <class T> void RbdmkTreeComm<T>::leaf_scatter_begin()
{
  if (!pending_out_)
    die("leaf round: no incoming field was named for this channel -- call set_scatter_output() (or "
        "scatter_leaves(), which does it) before the transport's scatter()");
  pending_out_->begin_step();
}

template <class T> const void *RbdmkTreeComm<T>::leaf_scatter_src(const int c[3]) const
{
  const RbdmkNodeFieldT<T> &JL = J_[(size_t) s_->geom()->near_leaf_level()];
  if (!JL.box.contains(c[0], c[1], c[2])) {
    char msg[224];
    std::snprintf(msg, sizeof(msg),
                  "scatter_leaves: delivered leaf (cell %d,%d,%d) is not in my owned leaf box -- "
                  "reduce_leaves accepted a leaf this rank does not own",
                  c[0], c[1], c[2]);
    die(msg);
  }
  return JL.at(c[0], c[1], c[2]);
}

template <class T>
void RbdmkTreeComm<T>::leaf_scatter_store(long long id, const int c[3], const void *src)
{
  (void) c;
  T *d = reinterpret_cast<T *>(pending_out_->block(id, 0));
  std::memcpy(d, src, (size_t) (2 * width_) * sizeof(T));
}

// The round's counters, attributed per the rule at
// RbdmkLeafTransport::client_data_bytes: the PRIMARY carries the wire (messages
// and control bytes) plus its own payload bytes; a SECONDARY carries ONLY its
// payload bytes. Summing the channels then reproduces the wire exactly, and the
// fusion is visible in the table as the secondary channel reporting zero
// messages -- which is what fusing them means.
template <class T>
void RbdmkTreeComm<T>::leaf_round_done(const RbdmkLeafTransport &tr, int idx, bool is_reduce)
{
  RbdmkTreePhase &dst = is_reduce ? stats_.inject : stats_.scatter;
  const RbdmkTreePhase &src = tr.phase(is_reduce);
  const long long d = tr.client_data_bytes(idx), dr = tr.client_data_bytes_recv(idx);
  if (idx == 0) {
    dst = src;
    dst.data_bytes = d;
    dst.bytes = src.ctl_bytes + d;
    dst.data_bytes_recv = dr;
    dst.bytes_recv = src.ctl_bytes_recv + dr;
    stats_.epoch = tr.epoch();
    stats_.epoch_steps = tr.epoch_steps;
    stats_.discovery_edges = tr.discovery_edges;
    stats_.cached_leaves = tr.cached_leaves;
    stats_.active_leaves = tr.active_leaves;
    stats_.added_leaves = tr.added_leaves;
    stats_.removed_leaves = tr.removed_leaves;
    stats_.layout_rebuilds = tr.layout_rebuilds;
    stats_.rebuild_count = tr.rebuild_count;
    stats_.rebuild_steps = tr.rebuild_steps;
    stats_.t_rebuild = tr.t_rebuild;
  } else {
    dst.reset();
    dst.data_bytes = dst.bytes = d;
    dst.data_bytes_recv = dst.bytes_recv = dr;
  }
  // THE LEAF POPULATION IS NOT A WIRE QUANTITY, so unlike the message counters
  // it goes to EVERY channel rather than to the primary alone. touched/owned/
  // split/prod_hist describe the leaves themselves -- which this rank injected
  // for, which it owns, and how many producers each owned leaf had -- and the
  // fused packet's whole premise is that those are IDENTICAL for every channel
  // (§the touched-set check in reduce()). Nothing sums them across channels, so
  // reporting them per channel duplicates no total; zeroing them on secondaries
  // instead would make every gate that checks them (test_treepipe's histogram
  // identities) a vacuous 0 == 0 on the fused path.
  if (is_reduce) {
    stats_.touched_leaves = tr.touched_leaves;
    stats_.owned_leaves = tr.owned_leaves;
    stats_.split_leaves = tr.split_leaves;
    for (int b = 0; b < RbdmkTreeStats::PROD_BINS; ++b) stats_.prod_hist[b] = tr.prod_hist[b];
  }
  // THE PENDING FIELD IS CONSUMED BY THE ROUND. Clearing it here is what makes
  // the header's claim true and is not bookkeeping: without it, a step that
  // forgot to call set_reduce_input() would silently re-send LAST step's
  // partials -- correct-looking, stale physics, no diagnostic. With it, the
  // next round's leaf_touched() dies naming the API that was not called.
  if (is_reduce) pending_in_ = nullptr;
  else pending_out_ = nullptr;
}

template <class T> void RbdmkTreeComm<T>::set_reduce_input(const RbdmkLeafField<T> &partials)
{
  if (partials.nmode() != p_ || partials.nlev() != nlev_) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "reduce_leaves: leaf field is (nlev=%d,p=%d) but this channel is (nlev=%d,p=%d)"
                  " -- block offsets would silently address the wrong mode slots",
                  partials.nlev(), partials.nmode(), nlev_, p_);
    die(msg);
  }
  pending_in_ = &partials;
}

template <class T> void RbdmkTreeComm<T>::set_scatter_output(RbdmkLeafField<T> &incoming)
{
  if (incoming.nmode() != p_ || incoming.nlev() != nlev_) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "scatter_leaves: the destination leaf field is (nlev=%d,p=%d) but this channel "
                  "is (nlev=%d,p=%d) -- block offsets would silently address the wrong mode slots",
                  incoming.nlev(), incoming.nmode(), nlev_, p_);
    die(msg);
  }
  pending_out_ = &incoming;
}

template <class T> void RbdmkTreeComm<T>::reduce_leaves(const RbdmkLeafField<T> &partials)
{
  if (fused_)
    die("reduce_leaves: this channel shares a FUSED leaf transport with another channel -- one "
        "packet carries both payloads, so the round cannot be driven from one channel. Call "
        "set_reduce_input() on every channel and then transport()->reduce().");
  set_reduce_input(partials);
  tr_->reduce();
}

// ---------------------------------------------------------------------------
// Stage B: the upward pass
// ---------------------------------------------------------------------------
//
// NOTHING BELOW READS PARTICLE DATA [S0]. The only input is the owned-leaf field
// that reduce_leaves delivered, plus the geometry; there is no coordinate, no
// subdomain bound and no atom count anywhere in this function.
//
// SUMMATION ONLY [D1]. The child -> parent operator is `acc[m] += child[m]` per
// level-channel. No phase table, no translation operator, no per-octant factor.
//
// THE CARRY WIDTH, ONCE, SO SENDER AND RECEIVER CANNOT DISAGREE. At parent level
// plev the payload is blocks 0..plev, level-ascending, width cw = (plev+1)*p:
//
//   * the CHILD field up_[plev+1] is (plev+2)*p wide (blocks 0..plev+1); its
//     block plev+1 was already delivered into Q(plev+1), so the parent-bound
//     portion is its FIRST cw slots -- a length change, not a re-layout;
//   * the parent partial, the wire block and up_[plev] are all cw wide;
//   * block plev completes at this level and is copied into Q(plev) by
//     deliver(); blocks 0..plev-1 are the first plev*p slots and go on upward.
//
// Every one of those widths is derived from (plev, p) alone on both sides of
// every message, which is what makes the truncation safe.
template <class T> void RbdmkTreeComm<T>::upward()
{
  if (!s_ || !s_->built()) die("upward: schedule not built");
  if (sched_epoch_ != s_->epoch() || (int) up_.size() != nlev_ ||
      (int) ppart_.size() != s_->n_up_levels())
    die("upward: the schedule was rebuilt after init() -- every level-indexed buffer here is stale; "
        "re-init the channel after a set_excursion() that returned true");

  // D15: upward() runs exactly once per step per channel, so it is this
  // channel's step counter. Incremented ABOVE the D8 gate, so a rank that owns
  // nothing still agrees with every other rank about which step it is on --
  // otherwise the gathered timeline could not be joined across ranks.
  ++tl_step_;

  const RbdmkTreeGeom &G = *s_->geom();
  const int lv = G.near_leaf_level();
  const int nup = s_->n_up_levels();
  stats_.up.assign((size_t) nup, RbdmkTreePhase());
  stats_.parent_orphans = 0;

  // ---- D8 GATE: a non-tree rank runs no part of this stage ------------------
  // ABOVE every timer and every buffer touch, but BELOW the stats sizing: the
  // §17 printer is collective over WORLD (leaf reduce/scatter still are), so its
  // per-level vectors must exist on every rank even when the level itself is
  // somebody else's work. What is skipped is the BODY -- the leaf densify, the
  // Q(lv) deliver, every sibling pre-sum and every message.
  //
  // WHY SKIPPING IS SAFE AND WHY IT CHANGES NOTHING NUMERICALLY: a rank with no
  // representative at any level has an EMPTY owned box at every level, hence an
  // empty childbox, empty sends, empty recvs and empty fields -- so in world mode
  // this whole function is already a structural no-op for it. That is why the
  // bitwise identity gate between `tree_ranks world` and `owners` is expected to
  // pass trivially rather than by luck, and it is the honest reason the mode
  // cannot help on one box.
  if (s_->skip_tree_stages()) return;

  // ---- level lv: the leaf payloads, densified, and Q(lv) delivered ---------
  // The sparse owned-leaf field becomes the dense carry field up_[lv]. Every
  // occupied id is inside my owned box by construction (reduce_leaves refuses to
  // accept a leaf it does not own), which is re-checked here because a violation
  // would corrupt memory through at() rather than produce a wrong number.
  // Reported as stats_.t_leaf, its OWN row in the §17 table. Not folded into
  // up[lv-1].t_local: at nlev == 1 the loop below runs zero times, and the fold
  // silently dropped this stage from the table at exactly the production depth.
  double t_leaf = 0.0;
  {
    const double t0 = MPI_Wtime();
    up_[(size_t) lv].zero();
    const int wsc = (int) (2 * width_);    // == 2*(lv+1)*p
    for (const long long lid : owned_.occupied()) {
      int c[3];
      G.node_coords(lv, lid, c);
      if (!up_[(size_t) lv].box.contains(c[0], c[1], c[2])) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "upward: owned leaf %lld (cell %d,%d,%d) is outside my owned box -- "
                      "reduce_leaves delivered a leaf this rank does not own",
                      lid, c[0], c[1], c[2]);
        die(msg);
      }
      const std::complex<T> *b = owned_.find(lid, 0);
      std::memcpy(up_[(size_t) lv].at(c[0], c[1], c[2]), reinterpret_cast<const T *>(b),
                  (size_t) wsc * sizeof(T));
    }
    deliver(lv);
    t_leaf = MPI_Wtime() - t0;
  }
  stats_.t_leaf = t_leaf;

  // ---- levels lv-1 .. 0 ---------------------------------------------------
  for (int plev = lv - 1; plev >= 0; --plev) {
    const RbdmkTreeSchedule::UpLevel &U = s_->up_level(plev);
    RbdmkTreePhase &ph = stats_.up[(size_t) plev];
    ph.reset();
    stats_.parent_orphans += U.orphans;

    const int cw = (plev + 1) * p_;    // carry width at THIS (parent) level
    const int wsc = 2 * cw;            // interleaved scalars per node
    RbdmkNodeFieldT<T> &pp = ppart_[(size_t) plev];
    const RbdmkNodeFieldT<T> &kids = up_[(size_t) (plev + 1)];
    RbdmkNodeFieldT<T> &dst = up_[(size_t) plev];

    // ---- sibling pre-summation ---------------------------------------------
    // One partial per parent, not one message per child: the up-to-8 children I
    // own are summed here, so what goes on the wire is a single cw-wide block per
    // (parent, peer). Reading only the first wsc scalars of the child node is the
    // truncation of the block that was already delivered at level plev+1.
    double t0 = MPI_Wtime();
    pp.zero();
    for_box(U.childbox, [&](int ci, int cj, int ck) {
      T *acc = pp.at(RbdmkTreeGeom::parent_index(ci), RbdmkTreeGeom::parent_index(cj),
                     RbdmkTreeGeom::parent_index(ck));
#ifdef RBDMK_UP_RED_CARRY_END
      // RED: the CARRY IS TRUNCATED AT THE WRONG END. The child field is
      // (plev+2)*p wide and the parent-bound portion is its FIRST cw slots; this
      // reads the LAST cw instead, i.e. blocks 1..plev+1 where blocks 0..plev
      // belong. Every length is unchanged -- the read stays exactly in bounds,
      // because the two widths differ by precisely one block -- so nothing
      // structural can see it and only the per-level identity comparison can.
      // That is the point: this is the production-side twin of
      // RBDMK_UP_RED_BLOCK_SHIFT, which injects the same class of mistake into
      // the test's REFERENCE. A gate that catches one and not the other would be
      // pinning its own arithmetic rather than the implementation's.
      const T *src = kids.at(ci, cj, ck) + 2 * p_;
#else
      const T *src = kids.at(ci, cj, ck);
#endif
      for (int m = 0; m < wsc; ++m) acc[m] += src[m];
    });

    // The parents I both contribute to and own never touch the wire.
    dst.zero();
    for_box(U.local, [&](int i, int j, int k) {
      T *d = dst.at(i, j, k);
      const T *src = pp.at(i, j, k);
      for (int m = 0; m < wsc; ++m) d[m] += src[m];
    });
    ph.t_local += MPI_Wtime() - t0;

    // ---- exchange ----------------------------------------------------------
    // Peer blocks lie back to back in one buffer, in peer order, each block
    // iterated lexicographically -- the demo's assign_offsets/for_box discipline,
    // so the two sides agree bitwise with nothing exchanged at setup.
    const int tag = TAG_UP + plev;
    req_.clear();
    {
      const double tr0 = stats_on_ ? MPI_Wtime() : 0.0;
      size_t off = 0;
      for (const RbdmkTreeSchedule::UpBlock &b : U.recvs) {
        const long long words = b.count * wsc;
        if (words > (long long) INT_MAX) die("upward: receive block exceeds an MPI int count");
        MPI_Request r;
        // R7 DUAL-ID: `b.rank` stays the WORLD identity everywhere below (the
        // classification, the peer lists, the matrices); s_->stage_rank() is the
        // comm-local rank and appears ONLY as this MPI call's argument, on the
        // communicator s_->stage_comm() returns. [D8]
        MPI_Irecv(uprbuf_[(size_t) plev].data() + off, (int) words, wire_dt<T>(),
                  s_->stage_rank(b.rank), tag, s_->stage_comm(), &r);
        req_.push_back(r);
        ++ph.msgs_recv;
        const long long bytes = words * (long long) sizeof(T);
        ph.bytes_recv += bytes;
        classify_recv(ph, nm_, s_->myrank(), b.rank, bytes, stats_on_, mat_);
        // [F2] b.child_edges, NOT b.count -- see UpBlock's own doc comment.
        // b.count is PARENT blocks (the wire-message population, matching
        // msgs/bytes); edges_remote's population is CHILD SLOTS, up to 8 per
        // parent, and only b.child_edges sums to it exactly.
#ifdef RBDMK_RED_LOCALITY_SUM_EDGES
        // The [F2] sibling RED: edges classification alone stops (an
        // omission, same shape as RBDMK_RED_LOCALITY_SUM), leaving
        // msgs/bytes untouched -- so it is check_locality_accounting()'s
        // NEW edges_intra+edges_inter==edges_remote assertion that must
        // fire, not the pre-existing msgs one.
        classify_edges_remote(ph, nm_, stats_on_, s_->myrank(), b.rank, b.child_edges, false);
#else
        classify_edges_remote(ph, nm_, stats_on_, s_->myrank(), b.rank, b.child_edges);
#endif
        off += (size_t) words;
      }
      if (stats_on_) ph.t_post += MPI_Wtime() - tr0;
    }

    t0 = MPI_Wtime();
    double send_post_acc = 0.0;
    {
      size_t off = 0;
      for (const RbdmkTreeSchedule::UpBlock &b : U.sends) {
        const long long words = b.count * wsc;
        if (words > (long long) INT_MAX) die("upward: send block exceeds an MPI int count");
        T *out = upsbuf_[(size_t) plev].data() + off;
        size_t w = 0;
        for_box(b.nodes, [&](int i, int j, int k) {
          std::memcpy(out + w, pp.at(i, j, k), (size_t) wsc * sizeof(T));
          w += (size_t) wsc;
        });
        // The pack (memcpy above) and the post (MPI_Isend) share this loop;
        // splitting their timing costs one extra MPI_Wtime pair PER PEER
        // BLOCK, so -- like every other D11 addition here -- it runs only
        // when stats are on. Off, this is exactly the pre-D11 single-timer
        // loop (see ph.t_pack below).
        const double tp0 = stats_on_ ? MPI_Wtime() : 0.0;
        MPI_Request r;
        MPI_Isend(out, (int) words, wire_dt<T>(), s_->stage_rank(b.rank), tag,
                  s_->stage_comm(), &r);
        if (stats_on_) send_post_acc += MPI_Wtime() - tp0;
        req_.push_back(r);
        ++ph.msgs;
        const long long bytes = words * (long long) sizeof(T);
        ph.bytes += bytes;
        ph.nodes += b.count;
        ph.max_fanout = std::max(ph.max_fanout, (int) b.count);
        classify_send(ph, nm_, s_->myrank(), b.rank, bytes, stats_on_, true, mat_);
        off += (size_t) words;
      }
    }
    // t_pack is the OUTER elapsed MINUS whatever this loop's own posting just
    // claimed -- the same residual discipline slice_local() uses, applied
    // locally so the two stay disjoint even though they interleave per
    // iteration. `ph.t_post` accumulates ACROSS the recv-post loop above and
    // this send-post loop, so the subtraction uses the local accumulator, not
    // ph.t_post itself. When stats are off, send_post_acc stayed 0.0 and this
    // is exactly the pre-D11 assignment.
    ph.t_pack = MPI_Wtime() - t0 - send_post_acc;
    ph.t_post += send_post_acc;

    t0 = MPI_Wtime();
    tree_wait_all(req_, "upward", s_->myrank());
    ph.t_wait = MPI_Wtime() - t0;

    // ---- unpack, ACCUMULATING ---------------------------------------------
    t0 = MPI_Wtime();
    {
      size_t off = 0;
      for (const RbdmkTreeSchedule::UpBlock &b : U.recvs) {
        const T *in = uprbuf_[(size_t) plev].data() + off;
        size_t w = 0;
        for_box(b.nodes, [&](int i, int j, int k) {
          T *d = dst.at(i, j, k);
          for (int m = 0; m < wsc; ++m) d[m] += in[w + (size_t) m];
          w += (size_t) wsc;
        });
        off += (size_t) (b.count * wsc);
      }
    }
    ph.t_unpack = MPI_Wtime() - t0;

    deliver(plev);

    // ---- statistics: measured counts, not estimates ------------------------
    ph.max_fanin = U.max_fanin;
    ph.edges_local = U.edges_local;
    ph.edges_remote = U.edges_remote;
    {
      std::vector<char> seen((size_t) s_->ncart(), 0);
      for (const RbdmkTreeSchedule::UpBlock &b : U.sends) seen[(size_t) b.cart] = 1;
      for (const RbdmkTreeSchedule::UpBlock &b : U.recvs) seen[(size_t) b.cart] = 1;
      int np = 0;
      for (char v : seen) np += v ? 1 : 0;
      ph.peers = np;
    }
  }
}

// ---------------------------------------------------------------------------
// Stage C: the lateral (same-level O2I) pass
// ---------------------------------------------------------------------------
//
// NOTHING HERE READS PARTICLE DATA [S0]. The inputs are Q(l), the schedule, and
// the twist table.
//
// THE OPERATOR IS A UNIT-WEIGHT COLLEAGUE SUM. Production's O2I at both call
// sites (rbdmk_near.cpp:854 and :1098) is literally `A[s] += phi[s]` over the up
// to 27 colleague boxes -- there is no per-offset weight, because the difference
// kernel is already folded into a_level and the target phase. The only factor
// this stage applies is the periodic twist on a WRAPPED colleague, and the twist
// row is chosen by the wrap shift (derivation: rbdmk_tree_comm.h, lateral
// section; arbiter: the production-pad oracle in test_treelat.cpp).
//
// ORDER OF OPERATIONS [D7], exactly as written below: post every Irecv, pack and
// post every Isend, THEN zero I(l) and resolve the source pointers, compute the
// LOCAL records while the messages are in flight, MPI_Waitall, and finally the
// remote records. The zeroing sits after the sends because packing reads Q(l) and
// never I(l), so nothing gains by doing it earlier; the local records are a prefix
// of the record list precisely so that this ordering costs nothing to express.
#if defined(RBDMK_TREE_LAT_IMMEDIATE) && defined(RBDMK_TREE_LAT_TESTPROGRESS)
#error "RBDMK_TREE_LAT_IMMEDIATE and RBDMK_TREE_LAT_TESTPROGRESS are mutually exclusive §16 A/B variants"
#endif

namespace {
// §16 A/B [C15], RBDMK_TREE_LAT_TESTPROGRESS only: how many LOCAL O2I
// records to accumulate between MPI_Testall polls, from env
// RBDMK_TREE_LAT_TESTN (read once per process; unset or non-positive falls
// back to 64, a middling chunk that polls a few times on a typical
// np=768-scale local record count without polling every single record).
inline long long rbdmk_tree_lat_testn()
{
  static long long n = -1;
  if (n < 0) {
    const char *e = std::getenv("RBDMK_TREE_LAT_TESTN");
    const long long v = (e && *e) ? std::atoll(e) : 0;
    n = v > 0 ? v : 64;
  }
  return n;
}
// D5 [Task 5]: the lateral node-mode SECTION FRAME, as it sits inside the
// relay's section payload. TWO WORDS, and deliberately not more:
//   level    the tree level this section belongs to. Redundant with the phase
//            tag (the relay's own PHASE FATAL would catch a level crossing) and
//            kept anyway, because it costs 8 bytes on a schedule-static path and
//            it makes a mis-plumbed phase id fail with a message naming the
//            level instead of a tag mismatch three layers down.
//   nblocks  the number of blocks this section references. The relay already
//            carries nrefs; carrying it again is what turns "the two must agree"
//            into "the two are checked to agree".
// NO wire_bytes (lateral has no envelope whose length could disagree -- T5-3)
// and NO id list: the reference list the relay carries per section IS the id
// list, and the consumer cross-checks it against its own schedule, which for a
// schedule-static exchange is a stronger check than re-sending it would be.
struct RbdmkLatSecHdr {
  long long level;
  long long nblocks;
};
static_assert(sizeof(RbdmkLatSecHdr) == 16, "the lateral node-mode section head must be 16 bytes");
}    // namespace

// ===========================================================================
// D5/M3 -- `tree_lateral node`: THE EPOCH BUILD
// ===========================================================================
// COLLECTIVE over `universe` (through RbdmkNodeRelay::set_epoch()). Everything
// the node path needs at step time is built HERE, once per epoch, because the
// lateral schedule is static for the whole epoch [D5]: the per-destination-node
// id unions, the per-peer relay/bypass classification, the arena layout and its
// same-node prefill, and the relay's own two-sided edge registration.
//
// THE BOUNDS ARE PER LOGICAL EDGE AND MUST MATCH ON BOTH ENDPOINTS (D7 step 2 /
// the relay's header). For edge (me -> q) they are derived from the PER-PEER id
// count, never from the per-node union: the unions differ between the two
// endpoints of an edge (they are unions over DIFFERENT peer sets), while
// `LatPeer::ids` for (me -> q) is the same list on both sides by build_lateral()'s
// need/give symmetry. Maximised over LEVELS, because a phase carries one level:
//   max_refs  = max_l |ids(me -> q, l)|
//   max_bytes = sizeof(RbdmkLatSecHdr) + max_refs * (2*p*sizeof(T))
// Deduplication only ever makes the real traffic smaller, so counting a shared
// block once per referencing edge is the saturating bound D7 step 4 asks for.
// See the header for why this exists at all: node_of() is indexed in the MAP's
// communicator, and under `tree_ranks owners` that is tree_comm_, not world.
template <class T>
int RbdmkTreeComm<T>::lat_unode_of(const RbdmkNodeMap *map, int world_rank) const
{
  return map->node_of(s_->stage_rank(world_rank));
}

template <class T>
void RbdmkTreeComm<T>::init_lateral_relay(bool node_mode, const RbdmkNodeMap *nm,
                                          MPI_Comm universe, int K, long long mem_cap_bytes)
{
  if (!s_ || !s_->built()) die("init_lateral_relay: schedule not built -- init() must run first");
  if (!node_mode) {
    // Switching back to direct: drop the epoch (set_epoch()/the destructor both
    // assert drained) and the per-level plan, so a later step cannot half-use it.
    lat_node_ = false;
    lat_node_epoch_ = -1;
    lat_nm_ = nullptr;
    latnode_.clear();
    lat_dreq_.clear();
    lat_relay_.reset();
    return;
  }
#ifdef RBDMK_TREE_PERSISTENT
  // O4-LAT binds a persistent request to EVERY wire edge of the lateral
  // schedule at init(). Node mode moves most of that traffic onto the relay, so
  // those requests would be started for messages nobody sends. Refused at ARM
  // time, exactly where init_scatter_relay() refuses the same combination for
  // O4 -- a mode that cannot work should fail when it is switched on.
  if (node_mode)
    die("init_lateral_relay: -DRBDMK_TREE_PERSISTENT (O4-LAT) and `tree_lateral node` are "
        "mutually exclusive -- node mode's traffic goes through the relay, not through req_, so "
        "the persistent requests O4-LAT binds to the direct edges would never be matched");
#endif
  if (!nm) die("init_lateral_relay: tree_lateral node needs a node map");
  if (universe == MPI_COMM_NULL) die("init_lateral_relay: null universe communicator");
#if defined(RBDMK_TREE_LAT_IMMEDIATE) || defined(RBDMK_TREE_LAT_TESTPROGRESS)
  // The §16 A/B wait-ordering controls are EXPERIMENTS about the direct
  // carrier's overlap structure, and node mode has a different one by
  // construction (flush()/deliver() are where the waits live). Rather than teach
  // an experiment about a second carrier, the combination is refused: measure one
  // or the other. Same reasoning, same shape, as Task 4's refusal of
  // -DRBDMK_TREE_PERSISTENT + `tree_scatter node`.
  die("init_lateral_relay: -DRBDMK_TREE_LAT_IMMEDIATE / -DRBDMK_TREE_LAT_TESTPROGRESS (the §16 "
      "wait-ordering controls) and `tree_lateral node` are mutually exclusive -- those controls "
      "move the direct carrier's Waitall, and node mode's waits are the relay's");
#endif
  // D8/R3: the relay's universe must be the communicator the phase it carries
  // actually runs on. Lateral p2p (and the same-node bypass) runs on
  // s_->stage_comm() -- world under `tree_ranks world`, tree_comm_ under
  // `owners` -- so the universe must be congruent with THAT, and the check below
  // is what makes the two impossible to change apart. [Task 6: this used to
  // compare against s_->comm(), which is the same handle only in world mode.]
  {
    int cmp = MPI_UNEQUAL;
    MPI_Comm_compare(universe, s_->stage_comm(), &cmp);
    if (cmp != MPI_IDENT && cmp != MPI_CONGRUENT)
      die("init_lateral_relay: the relay universe is not congruent with the communicator the "
          "lateral stage runs its point-to-point on. The two must be the same rank space (D8/R3): "
          "the same-node bypass rides the stage's communicator and the relay translates peer ranks "
          "through the universe, so a mismatch would misroute the bypass, the trunk, or both");
  }
  if (nlev_ > kLatPhaseStride)
    die("init_lateral_relay: the tree is deeper than the lateral relay's phase-id stride -- "
        "channel*kLatPhaseStride + level would collide with the next channel's range");
  lat_nm_ = nm;
  // NOTE, and it is why there is no `lat_universe_` member any more [Task 6 review
  // hazard sweep]: a STORED communicator handle that nothing reads is the seed of
  // the next handle-identity bug. The universe is used here, passed to the relay,
  // and not remembered.
  lat_lanes_ = K;
  if (!lat_relay_) lat_relay_.reset(new RbdmkNodeRelay());
  lat_relay_->set_stats(stats_on_);

  const int wsc = 2 * p_;
  const long long bw = (long long) wsc * (long long) sizeof(T);
  // MY node, asked of the map DIRECTLY rather than through node_of(s_->myrank()).
  // [Task 6, the world-grank-indexed-array audit] `nm` is the PER-UNIVERSE view
  // (D8/R3): its node_of() is indexed in the UNIVERSE's rank space, which is
  // world only while the universe IS world. my_node() needs no index at all and
  // is therefore correct in both modes; every OTHER node_of() call in this
  // function goes through lat_unode_of(), which translates the world identity
  // into the universe rank first. (This is also why s_->myrank() is no longer
  // read here at all.)
  const int mynode = nm->my_node();
  // WORLD size, not the UNIVERSE's [review fix 2 -- a Task 6 landmine].
  // N.recv_slot_of_grank is indexed by WORLD granks (the R7 dual-id rule: identity
  // is always the world rank; only the MPI call argument is ever a
  // communicator-local rank). Sizing it by the UNIVERSE's size is inert TODAY only
  // because the universe IS world; the day `tree_ranks owners` makes the universe
  // a strict subset, a world grank above the universe size would index out of
  // bounds -- or, worse, the bounds check in the callbacks would classify a
  // legitimate source as "not one of my off-node lateral sources" and abort a
  // correct run. Sized like Task 4's twin (sc_recv_slot_of_grank_).
  int wsize = 1;
  MPI_Comm_size(s_->comm(), &wsize);

  latnode_.assign((size_t) nlev_, LatNodeLevel());
  // grank -> max over levels of the id count on that logical edge.
  std::map<int, int> out_refs, in_refs;
  // The [C10]/census cross-check accumulators (see below).
  long long union_blocks = 0, census_node_blocks = 0;

  for (int l = 0; l < nlev_; ++l) {
    const RbdmkTreeSchedule::LatLevel &L = s_->lat_level(l);
    LatNodeLevel &N = latnode_[(size_t) l];
    N.send_relay.assign(L.sends.size(), 0);
    N.recv_relay.assign(L.recvs.size(), 0);
    N.recv_slot_of_grank.assign((size_t) wsize, -1);
    N.arena.assign((size_t) L.rblocks, nullptr);

    // ---- classify the send peers and group them by destination NODE ---------
    std::map<int, std::vector<int>> by_node;    // dst node -> indices into L.sends
    for (size_t k = 0; k < L.sends.size(); ++k) {
      const RbdmkTreeSchedule::LatPeer &p = L.sends[k];
      const int dn = lat_unode_of(nm, p.rank);
      by_node[dn].push_back((int) k);    // MY node included, for the cross-check below
      if (dn == mynode) continue;
      N.send_relay[k] = 1;
      int &r = out_refs[p.rank];
      r = std::max(r, (int) p.count());
    }
    // ---- classify the recv peers; prefill the arena for the bypass ones -----
    for (size_t j = 0; j < L.recvs.size(); ++j) {
      const RbdmkTreeSchedule::LatPeer &r = L.recvs[j];
      if (lat_unode_of(nm, r.rank) == mynode) {
        // Same-node: the direct path delivers it into latrbuf_ at exactly the
        // block offset LatSrc.block names, so the arena entry is that address --
        // fixed for the epoch (the buffers are sized once, in init()).
        for (long long t = 0; t < r.count(); ++t)
          N.arena[(size_t) (r.block + t)] = latrbuf_[(size_t) l].data() + (r.block + t) * wsc;
        N.bypass_blocks += r.count();
        continue;
      }
      N.recv_relay[j] = 1;
      N.recv_slot_of_grank[(size_t) r.rank] = (int) j;
      N.relay_blocks += r.count();
      ++N.relay_srcs;
      int &c = in_refs[r.rank];
      c = std::max(c, (int) r.count());
    }

    // ---- the per-destination-node id UNIONS [D5/C4] -------------------------
    // A Q block wanted by several target representatives on ONE node crosses
    // that node's trunk once. The union's coordinates are MERGED OUT OF THE
    // PEERS' OWN `ijk`, never re-derived from geometry: the schedule already
    // decoded them, and a second decode is a second chance to disagree.
    struct IdC {
      long long id;
      int i, j, k;
    };
    std::vector<IdC> v;
    for (const auto &kv : by_node) {
      v.clear();
      for (int k : kv.second) {
        const RbdmkTreeSchedule::LatPeer &p = L.sends[(size_t) k];
        for (long long t = 0; t < p.count(); ++t)
          v.push_back({p.ids[(size_t) t], p.ijk[3 * (size_t) t], p.ijk[3 * (size_t) t + 1],
                       p.ijk[3 * (size_t) t + 2]});
      }
      std::sort(v.begin(), v.end(), [](const IdC &a, const IdC &b) { return a.id < b.id; });
      v.erase(std::unique(v.begin(), v.end(),
                          [](const IdC &a, const IdC &b) { return a.id == b.id; }),
              v.end());
#ifdef RBDMK_RED_NODE_LAT_CENSUS
      // RED [review fix 5a]: the FAIL-FIRST for the union-vs-census cross-check
      // below, which had none -- RBDMK_RED_NODE_LAT_DEDUP cannot trip it (it
      // perturbs STEP-time staging, while this gate compares two BUILD-time
      // computations of the same quantity). Drop one id from a non-trivial union.
      // Both the union AND its count shrink together, so the staging plan stays
      // self-consistent and nothing downstream notices -- which is the point: the
      // ONLY thing that can see it is the independent census, and if that gate were
      // ever silently satisfied this injection would sail through.
      if (v.size() > 1) {
        std::fprintf(stderr,
                     "RBDMK RED-NODE-LAT-CENSUS: dropping id %lld from level %d's union for "
                     "destination node %d (%zu -> %zu blocks)\n",
                     v.back().id, l, kv.first, v.size(), v.size() - 1);
        v.pop_back();
      }
#endif
      // EVERY node, my own included, contributes to the cross-check total; only
      // the OFF-NODE ones become staging plans.
      union_blocks += (long long) v.size();
      if (kv.first == mynode) continue;
      LatNodeSend ns;
      ns.node = kv.first;
      ns.ids.reserve(v.size());
      ns.ijk.reserve(3 * v.size());
      for (const IdC &e : v) {
        ns.ids.push_back(e.id);
        ns.ijk.push_back(e.i);
        ns.ijk.push_back(e.j);
        ns.ijk.push_back(e.k);
      }
      N.nsend.push_back(std::move(ns));
    }
  }

  // ---- THE UNION COUNTS, CROSS-CHECKED AGAINST THE §19 RATIO CENSUS --------
  // Two INDEPENDENT computations of #(source box, destination node), which is
  // the number of blocks node aggregation puts on the wire:
  //   (a) the sum of the per-node union sizes just built (a sort+unique per
  //       (level, destination node), which is the code the STEP PATH actually
  //       stages from);
  //   (b) rbdmk_fanout_census()'s distinct_pairs over the flat (level, id, dst
  //       node) edge list -- Task 1's §19 machinery, the same function
  //       report_lateral_fanout() feeds and test_treenode.cpp drives with
  //       synthetic edges.
  // They must agree exactly. UNGATED (not behind stats): it is epoch-time work
  // proportional to the schedule, and the whole payload story rests on this
  // number, so a build that quietly stopped deduplicating should not be able to
  // hide behind a stats flag.
  {
    std::vector<std::tuple<int, long long, int>> by_node_edges;
    for (int l = 0; l < nlev_; ++l) {
      const RbdmkTreeSchedule::LatLevel &L = s_->lat_level(l);
      for (const RbdmkTreeSchedule::LatPeer &p : L.sends) {
        const int dn = lat_unode_of(nm, p.rank);
        for (long long id : p.ids) by_node_edges.emplace_back(l, id, dn);
      }
    }
    census_node_blocks = rbdmk_fanout_census(by_node_edges).distinct_pairs;
    if (union_blocks != census_node_blocks) {
      char msg[320];
      std::snprintf(msg, sizeof(msg),
                    "init_lateral_relay: the per-destination-node id UNIONS total %lld blocks but "
                    "the §19 ratio census counts %lld distinct (source box, destination node) "
                    "pairs -- two independent computations of the SAME quantity disagree, so the "
                    "staging plan and the reported deduplication describe different traffic",
                    union_blocks, census_node_blocks);
      die(msg);
    }
  }

  // ---- register the logical edges and run the relay's epoch [D7] -----------
  std::vector<RbdmkRelayEdge> out_edges, in_edges;
  out_edges.reserve(out_refs.size());
  in_edges.reserve(in_refs.size());
  for (const auto &kv : out_refs) {
    RbdmkRelayEdge e;
    e.grank = kv.first;
    e.max_refs = kv.second;
    e.max_bytes = (long long) sizeof(RbdmkLatSecHdr) + (long long) kv.second * bw;
    e.max_sections = 1;
    out_edges.push_back(e);
  }
  for (const auto &kv : in_refs) {
    RbdmkRelayEdge e;
    e.grank = kv.first;
    e.max_refs = kv.second;
    e.max_bytes = (long long) sizeof(RbdmkLatSecHdr) + (long long) kv.second * bw;
    e.max_sections = 1;
    in_edges.push_back(e);
  }
  lat_relay_->set_epoch(nm, universe, K, out_edges, in_edges, mem_cap_bytes);
  lat_node_ = true;
  lat_node_epoch_ = sched_epoch_;

  // ---- per-step scratch, sized ONCE, here ---------------------------------
  // A node-mode step allocates nothing (§9's rule applied to the new carrier):
  // the bypass request array is reserved for the widest level's peer count, and
  // everything else the step touches is either epoch-static above or lives
  // inside the relay's own epoch-reserved buffers.
  size_t widest = 0;
  for (int l = 0; l < nlev_; ++l)
    widest = std::max(widest, s_->lat_level(l).sends.size() + s_->lat_level(l).recvs.size());
  lat_dreq_.clear();
  lat_dreq_.reserve(widest);
}

template <class T> int RbdmkTreeComm<T>::lateral_live_direct_requests() const
{
  int n = 0;
  for (MPI_Request r : lat_dreq_)
    if (r != MPI_REQUEST_NULL) ++n;
  return n;
}

// ---------------------------------------------------------------------------
// D5 step time, source side: stage level `l`'s off-node traffic
// ---------------------------------------------------------------------------
// TWO PASSES, PER DESTINATION NODE, AND THE ORDER IS LOAD-BEARING (the same
// shape as scatter_node_stage(), for the same reason):
//   1. the node's DEDUPLICATED Q blocks, straight out of Q(l) -- stage_block()
//      copies immediately, so no staging buffer is needed and no block is built
//      twice however many of that node's targets read it [C4];
//   2. one section per off-node destination RANK, referencing that rank's own
//      schedule-fixed id list IN THE SCHEDULE'S ORDER -- which is what lets the
//      consumer resolve every reference against `LatSrc.block` without any
//      per-step metadata.
// Everything here is schedule-static [D5]; the only per-step input is the
// CONTENTS of Q(l).
template <class T> void RbdmkTreeComm<T>::lateral_node_stage(int l)
{
  const RbdmkTreeSchedule::LatLevel &L = s_->lat_level(l);
  const LatNodeLevel &N = latnode_[(size_t) l];
  const int wsc = 2 * p_;
  const size_t bw = (size_t) wsc * sizeof(T);
  const RbdmkNodeFieldT<T> &src = Q_[(size_t) l];
#ifdef RBDMK_RED_NODE_LAT_DEDUP
  // RED-NODE-LATERAL. THE DEDUPLICATION DOMAIN IS (source rank -> destination
  // NODE) [C4]; this collapses it to (source rank) alone, i.e. a Q block wanted
  // by targets on TWO different nodes is staged for the FIRST node only. The
  // reference is stripped from the second node's sections too, so the source's
  // own DANGLING REF check (which catches the ref-kept variant of this bug at
  // flush(), on the producing rank) stays silent and the failure has to be caught
  // by the CONSUMER -- which is the point: this is the failure mode a
  // node-deduplicating carrier has and a per-rank one does not, and the consumer
  // is where "I did not receive a block I need" is knowable.
  //
  // TWO SETS, AND THE SECOND ONE IS THE WHOLE POINT (learned by measurement: the
  // first version of this RED kept `red_seen` only and fired at the relay's
  // SOURCE-SIDE "DANGLING REF FATAL" instead, because a ref kept in node B's
  // section still names a block that is missing from node B's BUNDLE). To make the
  // failure silent at the source and visible only at the consumer, the section's
  // reference list is filtered against what was actually staged FOR THAT NODE --
  // so every bundle is self-consistent, the deputy routes happily, and the
  // consumer is the first place the missing block is knowable. The ref-KEPT
  // variant of the same bug is already covered by the relay's own dangling-ref
  // gate (Task 3, tested), which is why this one deliberately targets the harder
  // shape.
  std::set<long long> red_seen;                          // staged to ANY node
  std::set<std::pair<int, long long>> red_seen_by_node;    // (node, id) actually staged
  std::vector<long long> red_refs;
  long long red_dropped = 0;
#endif
  for (const LatNodeSend &ns : N.nsend) {
    for (size_t t = 0; t < ns.ids.size(); ++t) {
      const T *q = src.at(ns.ijk[3 * t], ns.ijk[3 * t + 1], ns.ijk[3 * t + 2]);
#ifdef RBDMK_RED_NODE_LAT_DEDUP
      if (!red_seen.insert(ns.ids[t]).second) {
        ++red_dropped;
        continue;
      }
      red_seen_by_node.insert(std::make_pair(ns.node, ns.ids[t]));
#endif
      lat_relay_->stage_block(ns.node, ns.ids[t], q, bw);
    }
  }
  for (size_t k = 0; k < L.sends.size(); ++k) {
    if (!N.send_relay[k]) continue;
    const RbdmkTreeSchedule::LatPeer &p = L.sends[k];
    RbdmkLatSecHdr h;
    h.level = l;
    h.nblocks = p.count();
    const long long *refs = p.ids.data();
    int nrefs = (int) p.count();
#ifdef RBDMK_RED_NODE_LAT_DEDUP
    red_refs.clear();
    {
      const int dn = lat_unode_of(lat_nm_, p.rank);
      for (long long t = 0; t < p.count(); ++t)
        if (red_seen_by_node.count(std::make_pair(dn, p.ids[(size_t) t])))
          red_refs.push_back(p.ids[(size_t) t]);
    }
    // The header keeps saying what the SCHEDULE says, so the consumer's
    // block-presence gate sees a section that references fewer blocks than the
    // level needs from this rank -- not a self-consistent short section.
    refs = red_refs.empty() ? nullptr : red_refs.data();
    nrefs = (int) red_refs.size();
#endif
    lat_relay_->stage(p.rank, &h, sizeof(h), refs, nrefs);
  }
#ifdef RBDMK_RED_NODE_LAT_DEDUP
  // A RED THAT CANNOT INJECT MUST NOT REPORT SUCCESS [the RBDMK_RED_NODE_
  // SCATTER_DST lesson, Task 4 review item 4]. The collapse only bites when ONE
  // of my Q blocks is wanted by targets on TWO DIFFERENT nodes, which needs at
  // least two off-node destination nodes with overlapping unions. Say so, per
  // rank per phase, and let the runner require a real drop somewhere.
  if (red_dropped > 0)
    std::fprintf(stderr,
                 "RBDMK RED-NODE-LAT-DEDUP: level %d, dropped %lld cross-node duplicate block "
                 "stagings (%zu destination nodes)\n",
                 l, red_dropped, N.nsend.size());
  else
    std::fprintf(stderr,
                 "RBDMK RED-NODE-LAT-DEDUP: *** NOT INJECTED on this rank at level %d *** -- no Q "
                 "block of mine is wanted by targets on two different destination nodes (%zu "
                 "off-node destination nodes here), so there was no cross-node duplicate to "
                 "collapse. A control that cannot inject proves nothing; the runner must require a "
                 "real drop somewhere in the world.\n",
                 l, N.nsend.size());
#endif
}

// ---------------------------------------------------------------------------
// D5 step time, consumer side: the deliver() callbacks
// ---------------------------------------------------------------------------
// The relay pushes, per self-contained packet, every BLOCK first and then every
// SECTION [G6/CF-9]. Lateral needs NO parking between the two (unlike the
// scatter, whose envelope rebuild depends on the section's id ORDER): a block's
// destination in the arena is a pure function of (source rank, key) and the
// EPOCH-STATIC schedule, so it is placed the moment it arrives and the section is
// a pure cross-check.
//
// NOTHING IS COPIED. `data` points into the relay's own receive storage, valid
// until the next begin() [the D5 immutability window], and the arena entry IS
// that pointer -- which is what makes the accumulation read the same bytes, in
// the same order, as the direct path's `latrbuf_` would have held.
template <class T>
void RbdmkTreeComm<T>::lateral_node_block(int src_grank, long long key, const void *data,
                                          size_t nbytes)
{
  const int l = lat_cur_level_;
  LatNodeLevel &N = latnode_[(size_t) l];
  const int j = (src_grank >= 0 && src_grank < (int) N.recv_slot_of_grank.size())
      ? N.recv_slot_of_grank[(size_t) src_grank]
      : -1;
  if (j < 0)
    die("lateral node: a relay block arrived from a rank that is not one of my off-node lateral "
        "sources at this level");
  if (nbytes != (size_t) (2 * p_) * sizeof(T))
    die("lateral node: a relay block is not one source-node Q block wide -- the two ends disagree "
        "about this channel's p, which init()'s own layout checks are supposed to have caught");
  // ALIGNMENT, CHECKED RATHER THAN ASSUMED. Every relay payload starts on an
  // 8-byte boundary (the packets are long long arrays and every header is a whole
  // number of words), so a T* into one is well-defined for both float and double
  // -- but "is" and "is by accident" are different claims, and reading a double
  // through a misaligned pointer is undefined behaviour, not a wrong answer.
  if ((reinterpret_cast<std::uintptr_t>(data) % alignof(T)) != 0)
    die("lateral node: a relay block payload is not aligned for this channel's coefficient type -- "
        "the arena points INTO the relay's buffers, so the alignment has to hold");
  const RbdmkTreeSchedule::LatPeer &r = s_->lat_level(l).recvs[(size_t) j];
  // The block's arena slot from its key, against the SORTED id list the schedule
  // fixed at build time. Not "the blocks arrive in reference order" -- that would
  // be an assumption about the relay's internals; this is a lookup.
  const std::vector<long long>::const_iterator it =
      std::lower_bound(r.ids.begin(), r.ids.end(), key);
  if (it == r.ids.end() || *it != key)
    die("lateral node: a relay block's key is not one of the source nodes this level's schedule "
        "expects from that rank");
  const long long b = r.block + (long long) (it - r.ids.begin());
  if (N.arena[(size_t) b] != nullptr)
    die("lateral node: two relay blocks arrived for one source node in one phase -- the [C4] dedup "
        "domain is (source rank -> destination node) and a consumer must see each block once");
  N.arena[(size_t) b] = reinterpret_cast<const T *>(data);
}

template <class T>
void RbdmkTreeComm<T>::lateral_node_section(int src_grank, const void *data, size_t nbytes,
                                            const long long *refs, int nrefs)
{
  const int l = lat_cur_level_;
  LatNodeLevel &N = latnode_[(size_t) l];
  const int j = (src_grank >= 0 && src_grank < (int) N.recv_slot_of_grank.size())
      ? N.recv_slot_of_grank[(size_t) src_grank]
      : -1;
  if (j < 0)
    die("lateral node: a relay section arrived from a rank that is not one of my off-node lateral "
        "sources at this level");
  if (nbytes < sizeof(RbdmkLatSecHdr))
    die("lateral node: a relay section is shorter than its head");
  const RbdmkLatSecHdr *h = reinterpret_cast<const RbdmkLatSecHdr *>(data);
  if (h->level != (long long) l)
    die("lateral node: a relay section declares a different tree level than the phase it arrived "
        "in -- the phase id and the level have come apart");
  const RbdmkTreeSchedule::LatPeer &r = s_->lat_level(l).recvs[(size_t) j];
  // ---- THE CONSUMER'S BLOCK-PRESENCE GATE, first half ---------------------
  // The section must reference EVERY source block this level's schedule says I
  // need from that rank, in the schedule's own order. This is where a carrier
  // that deduplicated across DESTINATION NODES instead of per (source rank ->
  // destination node) is caught: the second node's consumers get a section that
  // is missing the blocks the first node already "used up".
  if (h->nblocks != (long long) nrefs || nrefs != (int) r.count()) {
    char msg[320];
    std::snprintf(msg, sizeof(msg),
                  "lateral node: BLOCK-PRESENCE -- the section from rank %d at level %d declares "
                  "%lld and references %d blocks, but this level's schedule needs %lld source "
                  "nodes from that rank. A block wanted on more than one destination node must "
                  "cross once PER NODE [C4]",
                  src_grank, l, h->nblocks, nrefs, r.count());
    die(msg);
  }
  for (int m = 0; m < nrefs; ++m)
    if (refs[m] != r.ids[(size_t) m])
      die("lateral node: BLOCK-PRESENCE -- the section's reference list is not this level's sorted "
          "source-id list for that rank; the two sides derived different schedules");
  ++N.secs_seen;
}

// ---------------------------------------------------------------------------
// §16 A/B [C15] -- shipping is ALREADY delayed-wait, verified here:
// ---------------------------------------------------------------------------
// receives posted (below) -> sends packed+posted -> LOCAL O2I
// (accumulate(0,L.nlocal)) -> MPI_Waitall -> REMOTE O2I
// (accumulate(L.nlocal,size)). Two experimental variants, mutually
// exclusive with shipping and with each other, NEITHER changing the
// ACCUMULATION ORDER (accumulate() is called on the identical [0,nlocal)
// then [nlocal,size) ranges in every variant -- only WHEN the Waitall runs
// moves) so all three are bitwise identical on a fixed schedule:
//   RBDMK_TREE_LAT_IMMEDIATE     post -> Waitall IMMEDIATELY -> local O2I ->
//                                remote O2I. The naive ordering shipping's
//                                delayed wait was chosen over.
//   RBDMK_TREE_LAT_TESTPROGRESS  shipping's ORDER (local O2I first), but
//                                MPI_Testall is polled every
//                                RBDMK_TREE_LAT_TESTN local records, to
//                                give the MPI library a chance to progress
//                                the in-flight sends/recvs on
//                                implementations without a progress thread.
//                                The polling time is charged to `t_test`
//                                (NOT `t_local`), so the four-timer-plus-
//                                t_post/t_test partition stays additive.
// Both are EXPERIMENT flags: no keyword, default-off, never wired to a
// kspace_style option.
// ---------------------------------------------------------------------------
// D15 -- the receive-completion observer
// ---------------------------------------------------------------------------
//
// WHAT IT IS. A drop-in replacement for tree_wait_all(req_, ...) that leaves
// the identical post-condition -- every request in req_ completed and set to
// MPI_REQUEST_NULL -- and additionally records WHEN each receive completed.
//
// WHAT IT DOES NOT DO, because this is lateral.md Step 1 and not O2I.md.
// It does not consume a completed receive early, does not touch rbuf, does not
// move or split any accumulate() call, and does not change the order or the
// count of anything posted. The remote O2I still runs as ONE bulk pass over
// [nlocal, rec.size()) after this returns. So the numerical accumulation order
// is bit-for-bit shipping's, which is what makes the brief's correctness gate
// ("numerical accumulation ordering must remain unchanged") checkable rather
// than merely intended.
//
// THE ONE THING THAT DOES CHANGE, stated plainly because it is the instrument's
// own limitation: MPI_Waitall becomes a loop of MPI_Waitsome. That is a
// different call sequence into the library, and it is why the brief demands the
// OFF-vs-ON overhead measurement -- see 2026-08-14-lateral-critical-path.md 5.
//
// THE BATCHING ARTIFACT, and the control for it. Every request the library
// reports in ONE Waitsome return gets ONE timestamp, because that is the only
// instant the caller can observe. If the library batches all completions into a
// single return, recv_first == recv_last and the phase reads "everything
// arrived together" -- which would trip the brief's own stop condition on an
// ARTIFACT. `wait_calls` makes that visible (it reads 1), and mode TESTSPIN
// re-measures the same phase with MPI_Testsome in a spin loop, which resolves
// completions as fast as the library will admit them at the cost of burning a
// core and perturbing progress. Disagreement between the two modes is the
// finding; agreement is the result.
template <class T> void RbdmkTreeComm<T>::lat_wait_observed(RbdmkTreePhase &ph,
                                                            RbdmkLatTimeline &tl)
{
  const int n = (int) req_.size();
  tl.wait_calls = 0;
  tl.recv_batches = 0;
  // CLEARED BEFORE THE EARLY RETURN, and that ordering is the whole point.
  // tl_comp_ is a member, reused across phases to keep its capacity, so a phase
  // with NO requests that returned before the clear would leave the PREVIOUS
  // phase's completion instants in it -- and lat_finish_timeline() would then
  // report them as this phase's. Measured, not hypothesised: at np=7 rank 3
  // owns nothing at level 1 of nroot3-d2, posts nothing, and reported level 0's
  // 2 completions against 0 wait calls. The (T3e) gate caught it as
  // "recorded 2 receive completion(s) but the phase posted 0".
  tl_comp_.clear();
  if (n == 0) {
    // Still checked on the empty path: a phase that posted nothing must also
    // have counted nothing, and this is the one place that can say so.
    if (ph.msgs_recv != 0 || ph.msgs != 0)
      die("lat_wait_observed: req_ is empty but the phase counted messages -- the request "
          "array and the wire accounting disagree about whether anything was posted");
    return;
  }
  // ---- THE IDENTITY LIST MUST MATCH req_ IN COUNT *AND* COMPOSITION --------
  // The count check alone was a count check wearing an alignment check's
  // comment: a mis-paired push that preserved the total was invisible to it,
  // and RBDMK_RED_LAT_TL_METADROP only ever perturbed the count. Checking the
  // send/receive composition against the phase's own independently-maintained
  // counters closes that: tl_meta_ is built by the push sites, ph.msgs/
  // ph.msgs_recv by separate increments a few lines later, so agreement between
  // them is two derivations of the same quantity rather than one restated.
  {
    long long nr = 0;
    for (size_t i = 0; i < tl_meta_.size(); ++i) nr += tl_meta_[i].is_recv ? 1 : 0;
    const long long ns = (long long) tl_meta_.size() - nr;
    if ((int) tl_meta_.size() != n || nr != ph.msgs_recv || ns != ph.msgs) {
      char msg[320];
      std::snprintf(msg, sizeof(msg),
                    "lat_wait_observed: the per-request identity list and req_ have diverged -- "
                    "%d meta (%lld recv, %lld send) against %d request(s) and the phase's own "
                    "%lld recv / %lld send. Every req_.push_back() in lateral() must push its "
                    "LatReqMeta in the same statement, or a Waitsome index resolves to the wrong "
                    "peer",
                    (int) tl_meta_.size(), nr, ns, n, ph.msgs_recv, ph.msgs);
      die(msg);
    }
  }
  tl_idx_.resize((size_t) n);

  // ---- THE WATCHDOG CONTRACT, WHICH MODE 1 SILENTLY DID NOT HAVE ----------
  // tree_wait_all() spins on MPI_Testall under -DRBDMK_TREE_WATCHDOG so that a
  // peer which stops participating aborts by name instead of hanging. The first
  // version of this function consulted the deadline ONLY in the TESTSPIN
  // branch, so `RBDMK_TREE_LAT_TIMELINE=1` in a watchdog build converted
  // lateral's named 15-second abort into an indefinite hang -- removing the
  // protection, and only in the instrumented configuration.
  //
  // Under the watchdog build BOTH modes now spin on MPI_Testsome, which is
  // exactly what tree_wait_all() already does there, so the watchdog build's
  // timing characteristics are unchanged in kind. Without the watchdog, mode 1
  // keeps its blocking MPI_Waitsome and has no deadline -- the same as
  // MPI_Waitall, which is the thing it replaces.
  const double t0 = MPI_Wtime();
  bool spin = (tl_mode_ == RBDMK_LAT_WAIT_TESTSPIN);
  double deadline_s = 0.0;
#ifdef RBDMK_TREE_WATCHDOG
  {
    static double cached = -1.0;
    if (cached < 0.0) {
      const char *e = std::getenv("RBDMK_TREE_WATCHDOG_S");
      cached = (e && e[0] != '\0') ? std::atof(e) : 15.0;
      if (cached <= 0.0) cached = 15.0;
    }
    deadline_s = cached;
    spin = true;    // the watchdog needs a non-blocking probe in BOTH modes
  }
#endif

  int done_total = 0;
  while (done_total < n) {
    int outcount = 0;
    if (spin) {
      MPI_Testsome(n, req_.data(), &outcount, tl_idx_.data(), MPI_STATUSES_IGNORE);
      // Testsome returns outcount == 0 as often as the loop spins; only a
      // return that actually completed something advances the timeline. The
      // deadline is checked on EVERY iteration, not only the empty ones: a
      // library that keeps returning small non-zero outcounts must not be able
      // to outrun the watchdog.
      if (deadline_s > 0.0 && MPI_Wtime() - t0 > deadline_s) {
        std::fprintf(stderr,
                     "RBDMK TREE WATCHDOG (rank %d): lateral (D15 observer) did not complete "
                     "within %.1f s with %d of %d request(s) outstanding. A tree stage's receive "
                     "graph is EPOCH-STATIC and two-sided, so a wait that cannot finish means a "
                     "peer that owes a message stopped participating -- which is the D8 "
                     "participation failure this watchdog exists to turn into a fast, named "
                     "abort.\n",
                     s_->myrank(), deadline_s, n - done_total, n);
        std::fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
      if (outcount == 0) continue;
    } else {
      MPI_Waitsome(n, req_.data(), &outcount, tl_idx_.data(), MPI_STATUSES_IGNORE);
    }
    // MPI_UNDEFINED means no active requests remain. It should be unreachable
    // while done_total < n (every request was active when we entered and only
    // this loop completes them), so reaching it means the request array was
    // mutated underneath us -- break rather than spin forever, and let the
    // post-condition check below name it.
    if (outcount == MPI_UNDEFINED) break;
    ++tl.wait_calls;
    const long long now = tl_ns(MPI_Wtime());
    int got = 0;
    for (int i = 0; i < outcount; ++i) {
      const LatReqMeta &m = tl_meta_[(size_t) tl_idx_[i]];
      if (!m.is_recv) continue;
      // D15b: identity, post instant and bytes travel with the completion. The
      // peer was always in tl_meta_ and was always thrown away here.
      tl_comp_.push_back(LatComp{m.peer, m.post_ns, now, m.bytes});
      tl.recv_bytes += m.bytes;
      ++got;
    }
    // THE ACTUAL BATCHING CONTROL. `wait_calls` counts every return, INCLUDING
    // send-only ones, so it is not a statement about receive resolution at all
    // -- reading `wait_calls == 1` as "the library batched everything" was
    // wrong in both directions. `recv_batches` counts only the returns that
    // carried at least one receive, so it is exactly the number of DISTINCT
    // timestamps in tl_comp_, and `recv_batches < n_recv` is precisely the
    // condition "some receives share a timestamp". Full collapse is
    // `recv_batches == 1`.
    if (got > 0) ++tl.recv_batches;
    done_total += outcount;
  }
  if (done_total != n)
    die("lat_wait_observed: the observer left MPI request(s) outstanding -- it must leave "
        "exactly the post-condition MPI_Waitall does, or the next level's epoch-static receive "
        "matching runs against live requests from this one");
  // The cross-check that caught the tl_comp_ staleness bug, now in PRODUCTION
  // and not only in test_treelat: on the direct carrier this identity is exact,
  // and a run has otherwise no guard at all against a recurrence of the exact
  // bug class this instrument already shipped once.
  if ((long long) tl_comp_.size() != ph.msgs_recv) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "lat_wait_observed: recorded %zu receive completion(s) but the phase posted "
                  "%lld -- the timeline is describing traffic this phase did not do",
                  tl_comp_.size(), ph.msgs_recv);
    die(msg);
  }
}

// The order statistics of the completions lat_wait_observed() collected.
// SEPARATE FROM THE DRAIN, and called only AFTER ph.t_wait has been taken:
// folding the sort into the observer charged it to `exposed wait`, which is one
// of the columns this brief exists to measure. It is a sort of ~26 elements, so
// the bias was small -- but "small" is not a thing a profiler gets to decide
// about the quantity it is profiling.
template <class T> void RbdmkTreeComm<T>::lat_finish_timeline(RbdmkLatTimeline &tl)
{
  tl.n_recv = (int) tl_comp_.size();
  if (tl.n_recv > 0) {
    // D15b: sort a SCRATCH COPY of the instants. The order statistics below are
    // unchanged bit for bit, but tl_comp_ keeps completion order and peer
    // identity, which sorting in place used to destroy.
    tl_sort_.clear();
    tl_sort_.reserve(tl_comp_.size());
    for (size_t j = 0; j < tl_comp_.size(); ++j) tl_sort_.push_back(tl_comp_[j].comp_ns);
    std::sort(tl_sort_.begin(), tl_sort_.end());
    const size_t k = tl_sort_.size();
    tl.recv_first_ns = tl_sort_.front();
    tl.recv_last_ns = tl_sort_.back();
    tl.recv_p25_ns = tl_sort_[(k - 1) / 4];
    tl.recv_p50_ns = tl_sort_[(k - 1) / 2];
    tl.recv_p75_ns = tl_sort_[(3 * (k - 1)) / 4];
    // THE GO/NO-GO QUANTITY. sum_j (last - c_j) is the total peer-time ahead of
    // the last arrival: the ceiling on what incremental consumption could hide,
    // before any question of whether there is O2I work to fill it. Exactly 0
    // when every receive completes in one batch -- which is the brief's stop
    // condition, and why wait_calls has to be read next to it.
    long long acc = 0;
    for (size_t j = 0; j < k; ++j) acc += tl.recv_last_ns - tl_sort_[j];
    tl.recv_stagger_int_ns = acc;
  }
}

template <class T> void RbdmkTreeComm<T>::lateral(int l, const std::complex<float> *tw27)
{
  if (!s_ || !s_->built()) die("lateral: schedule not built");
  if (l < 0 || l >= nlev_) die("lateral: level out of range");
  if (!tw27) die("lateral: null twist table");
  if (sched_epoch_ != s_->epoch() || (int) I_.size() != nlev_ ||
      (int) s_->n_lat_levels() != nlev_ || (int) stats_.lat.size() != nlev_)
    die("lateral: the schedule was rebuilt after init() -- every level-indexed buffer here is "
        "stale; re-init the channel after a set_excursion() that returned true");

  const RbdmkTreeSchedule::LatLevel &L = s_->lat_level(l);
  RbdmkTreePhase &ph = stats_.lat[(size_t) l];
  ph.reset();
  // ---- D8 GATE (see upward() for the full argument) ------------------------
  // After the per-level phase RESET (so the §17 world-collective printer reads
  // zeros rather than nothing) and before any timer or buffer touch. A rank with
  // no representative at any level has no lateral records, no source blocks and
  // no peers, so this is the same structural no-op world mode already runs -- and
  // in node mode it is also why such a rank must NOT be in the lateral relay's
  // universe: it does not reach lat_relay_->begin() at all, so it can never be a
  // lane or a deputy. That is the per-universe NodeMap's whole job [D8/R3].
  if (s_->skip_tree_stages()) return;
  // The phase's own wall-clock span, for the timer-partition assert at the end.
  const double t_phase0 = MPI_Wtime();

  // ---- D15 [lateral.md Step 1]: the timeline record for this phase ---------
  // NODE MODE IS EXCLUDED, deliberately and not by oversight: `tree_lateral
  // node` was measured and rejected (all-in-one 18, 19.2) and ships OFF, so the
  // production path this brief is about is the DIRECT carrier. Instrumenting
  // the relay's split wait as if it were one would produce a timeline whose
  // wait_enter..wait_exit covers flush()+deliver()+finish() and is not
  // comparable to the direct path's, which is worse than not measuring it.
#if defined(RBDMK_TREE_LAT_IMMEDIATE) || defined(RBDMK_TREE_LAT_TESTPROGRESS)
  // D15 instruments the SHIPPING order only. Those two 16 A/B experiment
  // builds move the Waitall, so a half-populated timeline record from one of
  // them would be a set of instants that do not describe the phase they came
  // from -- worse than the absence of one. Off, unconditionally, by build.
  const bool tl_on = false;
#else
  const bool tl_on = (tl_mode_ != RBDMK_LAT_WAIT_OFF) && stats_on_ && !lat_node_;
#endif
  // D15b. Strictly narrower than tl_on: per-peer rows are meaningless without
  // the aggregate record they decompose, so this can never be on when tl_on is
  // off. It gates the ONE thing that costs per request -- a clock read at each
  // post -- so a plain D15 run executes exactly the instructions it did before.
  const bool tl_peer_on = tl_on && rbdmk_lat_peer_on();
  RbdmkLatTimeline tl;
  if (tl_on) {
    tl.level = l;
    tl.step = tl_step_;
    tl.epoch = sched_epoch_;
    tl.enter_ns = tl_ns(t_phase0);
    tl.prev_exit_ns = tl_prev_exit_ns_;
    tl.data_ready_ns = tl_qready_ns_[(size_t) l];
  }

  const int wsc = 2 * p_;    // interleaved scalars per source block
  const int tag = TAG_LAT + l;
#ifdef RBDMK_TREE_PERSISTENT
  // O4-LAT binds the tag into the request at MPI_Recv_init/Send_init time, so
  // the post sites below no longer name it. Kept (rather than #ifdef'd out of
  // existence) so the two builds differ in as few lines as possible.
  (void) tag;
#endif
  RbdmkNodeFieldT<T> &out = I_[(size_t) l];
  const RbdmkNodeFieldT<T> &src = Q_[(size_t) l];
  std::vector<T> &rbuf = latrbuf_[(size_t) l];
  std::vector<T> &sbuf = latsbuf_[(size_t) l];
  // ---- D5 node mode: the phase's plan pointer, before any timing -----------
  // Free (no MPI, O(1)): the staleness refusal and the per-level plan pointer.
  // Everything with a cost -- begin()'s prepost and the arena reset -- is INSIDE
  // the t_post window below, per the ONE timer-attribution rule stated in
  // RbdmkTreePhase's header.
  LatNodeLevel *N = nullptr;
  if (lat_node_) {
    if ((int) latnode_.size() != nlev_ || lat_node_epoch_ != sched_epoch_)
      die("lateral: tree_lateral node is active but its per-level node plan was built for a "
          "DIFFERENT epoch -- the per-node id unions, the arena layout and the relay's "
          "epoch-static receive graph are all stale. Re-run init_lateral_relay() after any "
          "set_excursion() that returned true (this is a REFUSAL, deliberately: falling back to "
          "the direct carrier would measure the wrong path under a node-mode label)");
    N = &latnode_[(size_t) l];
    lat_cur_level_ = l;
  }

  // ---- receives first, so a fast peer's send cannot go unmatched ------------
  req_.clear();
  if (tl_on) tl_meta_.clear();    // D15: pushed in lockstep with req_, below
#ifdef RBDMK_TREE_PERSISTENT
  // Cursors into this level's epoch-static request lists. They advance only on
  // the peers the post loops actually post, which is what keeps them aligned.
  // The O4-LAT x node-mode exclusion is refused at ARM time in
  // init_lateral_relay(), matching O4's own placement in init_scatter_relay():
  // a mode that cannot work should fail when it is switched on, not on the
  // first phase that happens to run under it.
  size_t pr_r = 0, pr_s = 0;
  if ((int) latpr_recv_.size() != nlev_ || (int) latpr_send_.size() != nlev_)
    die("lateral: the persistent request lists were not built for this epoch -- "
        "init_lat_persistent() must run in init(), after the lateral buffers are sized");
#endif
  {
    const double tr0 = stats_on_ ? MPI_Wtime() : 0.0;
    // D14: first_post_ns is read HERE, at the same tr0 that already times
    // t_post -- the start of this phase's FIRST posting loop this step. In NODE
    // MODE the first posting is the relay's, immediately below, which is why
    // begin() lives inside this window and not above it.
    if (stats_on_ && calib_) ph.first_post_ns = rbdmk_calibrated_ns(tr0, *calib_);
    // D15 reads the SAME tr0, so post_first_ns and D14's first_post_ns are the
    // same instant by construction and the two instruments cannot disagree.
    // Derived from tr0 rather than copied from ph.first_post_ns, because that
    // field is additionally gated on a calibration being wired and the timeline
    // deliberately is not (see tl_ns()).
    if (tl_on) tl.post_first_ns = tl_ns(tr0);
    // ---- D4 step 1: OPEN THE PHASE, THEN PREPOST EVERYTHING ---------------
    // begin() asserts the relay drained the previous phase (the previous LEVEL, or
    // the previous step's last level) and preposts every epoch-registered G/T/D
    // receive. The direct SAME-NODE bypass receives are posted in the loop right
    // after, inside the same window and before this rank blocks on anything --
    // D4's bypass-ordering rule [R5-fix]. They travel on this phase's EXISTING tag
    // (TAG_LAT + l) on the stage's own communicator, which cannot cross-match relay
    // traffic (the relay's contexts are dups).
    //
    // CHARGED TO t_post, WHICH IT WAS NOT [review fix 1b]. This block used to sit
    // ABOVE the tr0 capture, so the prepost span was charged to NO timer at all and
    // node-mode lateral's §17 t_ms silently UNDER-reported the phase. The
    // partition assert at the end of this function is one-sided (it catches a span
    // charged twice, not one charged never), so nothing in production could see it
    // -- test_treelat's own sum-vs-wall-clock check is what can, and does now that
    // the span is inside a timer.
    if (lat_node_) {
      lat_relay_->begin(lat_phase_id(l));
      lat_dreq_.clear();
      N->secs_seen = 0;
      // Only the RELAY-carried arena entries are per-phase; the same-node ones were
      // prefilled at epoch time with latrbuf_ addresses that never move.
      for (size_t j = 0; j < L.recvs.size(); ++j) {
        if (!N->recv_relay[j]) continue;
        const RbdmkTreeSchedule::LatPeer &r = L.recvs[j];
        for (long long t = 0; t < r.count(); ++t) N->arena[(size_t) (r.block + t)] = nullptr;
      }
    }
    for (size_t j = 0; j < L.recvs.size(); ++j) {
      const RbdmkTreeSchedule::LatPeer &r = L.recvs[j];
      // NODE MODE: this source's blocks arrive through the relay, not on the
      // wire, so no receive is posted for it -- and none is owed, because the
      // owner will not send one. The two ends classify the edge from the same
      // global node map (D2), so they cannot disagree about which carrier it uses.
      if (lat_node_ && N->recv_relay[j]) continue;
      const long long words = r.count() * wsc;
      if (words > (long long) INT_MAX) die("lateral: receive block exceeds an MPI int count");
      if (words == 0) continue;
      MPI_Request q;
      // R7 DUAL-ID: identity is r.rank (world) everywhere else on this line's
      // accounting; only the MPI argument is translated, and it pairs with
      // s_->stage_comm() [D8].
#ifdef RBDMK_TREE_PERSISTENT
      // O4-LAT: the same request, created once at epoch time. MPI_Start
      // replaces MPI_Irecv AT THIS EXACT POINT so the posting order is
      // untouched. pr_r walks latpr_recv_[l] in lockstep with this loop
      // because init_lat_persistent() built it with the identical skip rule.
      if (pr_r >= latpr_recv_[(size_t) l].size())
        die("lateral: persistent receive list is shorter than this level's recv schedule -- "
            "init_lat_persistent() and this loop disagree about which peers are skipped");
      q = latpr_recv_[(size_t) l][pr_r++];
      MPI_Start(&q);
#else
      MPI_Irecv(rbuf.data() + r.block * wsc, (int) words, wire_dt<T>(), s_->stage_rank(r.rank), tag,
                s_->stage_comm(), &q);
#endif
      // In node mode this is a same-node BYPASS receive: same tag, same buffer,
      // same bytes as ever, kept in the bypass's own request array so [CF-2] can
      // assert the phase window drained it.
      if (lat_node_) lat_dreq_.push_back(q);
      else req_.push_back(q);
      const long long bytes = words * (long long) sizeof(T);
      // D15: same statement as the push above, per lat_wait_observed()'s
      // divergence refusal. `tl_on` is false in node mode, where the push went
      // to lat_dreq_ instead and req_ did not grow.
#ifdef RBDMK_RED_LAT_TL_METADROP
      // RED: drop the FIRST receive's identity entry, so tl_meta_ and req_ go
      // out of step by one and every Waitsome index after it resolves to the
      // wrong peer. Must trip lat_wait_observed()'s divergence refusal. This is
      // the fail-first for the one invariant the observer cannot check any
      // other way -- that the two arrays are pushed in the same statement.
      if (!(tl_on && ph.msgs_recv == 0))
#endif
      if (tl_on)
        tl_meta_.push_back(
            LatReqMeta{r.rank, bytes, true, tl_peer_on ? tl_ns(MPI_Wtime()) : 0});
      ++ph.msgs_recv;
      ph.bytes_recv += bytes;
      ph.max_fanin = std::max(ph.max_fanin, (int) r.count());
      classify_recv(ph, nm_, s_->myrank(), r.rank, bytes, stats_on_, mat_);
      classify_edges_remote(ph, nm_, stats_on_, s_->myrank(), r.rank, r.count());
    }
    if (stats_on_) ph.t_post += MPI_Wtime() - tr0;
  }

  // ---- pack the UNIQUE source blocks and send ------------------------------
  // One block per (peer, node) even when several of that peer's targets read it:
  // the id list was made unique at build time. Blocks go out in ascending node-id
  // order, which is the order the receiver's list is in too.
  double t0 = MPI_Wtime();
  double send_post_acc = 0.0;
  for (size_t k = 0; k < L.sends.size(); ++k) {
    const RbdmkTreeSchedule::LatPeer &p = L.sends[k];
    // NODE MODE: staged into the relay below, not packed or sent here. The
    // per-node deduplicated union is what crosses the trunk, so packing this
    // peer's own block list would be exactly the duplication the mode removes.
    //
    // WIRE ACCOUNTING IS PHYSICAL, PER PHASE, AND STAYS THAT WAY [Task 4's
    // departure N2, applied verbatim]. This phase's msgs/bytes/locality/peers
    // columns count what THIS phase put on the wire, which in node mode is the
    // same-node bypass only; the relay's own G/T/D phases count the rest. Adding
    // the un-sent blocks here as well would double-count every byte in the
    // SECTION15 aggregate and break the send==recv conservation the [C22] matrix
    // gate asserts -- and the receive side above skips the SAME edges, which is
    // the half the Task 4 review found missing the hard way.
    if (lat_node_ && N->send_relay[k]) continue;
    const long long words = p.count() * wsc;
    if (words > (long long) INT_MAX) die("lateral: send block exceeds an MPI int count");
    if (words == 0) continue;
    T *o = sbuf.data() + p.block * wsc;
    for (long long t = 0; t < p.count(); ++t)
      std::memcpy(o + t * wsc, src.at(p.ijk[3 * (size_t) t], p.ijk[3 * (size_t) t + 1],
                                     p.ijk[3 * (size_t) t + 2]),
                  (size_t) wsc * sizeof(T));
    const double tp0 = stats_on_ ? MPI_Wtime() : 0.0;
    MPI_Request q;
#ifdef RBDMK_TREE_PERSISTENT
    // O4-LAT. Started AFTER this peer's own pack, exactly where the MPI_Isend
    // was, so the pack/post interleaving is preserved and the persistent send
    // reads the bytes this step's memcpy just wrote into its fixed window.
    if (pr_s >= latpr_send_[(size_t) l].size())
      die("lateral: persistent send list is shorter than this level's send schedule -- "
          "init_lat_persistent() and this loop disagree about which peers are skipped");
    q = latpr_send_[(size_t) l][pr_s++];
    MPI_Start(&q);
#else
    MPI_Isend(o, (int) words, wire_dt<T>(), s_->stage_rank(p.rank), tag, s_->stage_comm(), &q);
#endif
    if (stats_on_) send_post_acc += MPI_Wtime() - tp0;
    if (lat_node_) lat_dreq_.push_back(q);
    else req_.push_back(q);
    const long long bytes = words * (long long) sizeof(T);
    if (tl_on)
      tl_meta_.push_back(
          LatReqMeta{p.rank, bytes, false, tl_peer_on ? tl_ns(MPI_Wtime()) : 0});
    ++ph.msgs;
    ph.bytes += bytes;
    ph.nodes += p.count();    // unique source blocks SENT
    ph.max_fanout = std::max(ph.max_fanout, (int) p.count());
    classify_send(ph, nm_, s_->myrank(), p.rank, bytes, stats_on_, true, mat_);
  }
  const double t_post_last = MPI_Wtime();
  ph.t_pack = t_post_last - t0 - send_post_acc;
  ph.t_post += send_post_acc;
  // D15: the LAST post of this phase. Note this is the end of the pack+post
  // loop, not the return of the final MPI_Isend -- there is no instant between
  // them to read, and the difference is one loop-exit test.
  if (tl_on) tl.post_last_ns = tl_ns(t_post_last);

  // ---- D4 steps 2-3 (node mode): stage, then flush -------------------------
  // Posted AFTER the direct bypass sends above, exactly as D4 step 2 orders it
  // (bypass sends and relay G sends are both posted before this rank blocks on
  // anything).
  //
  // THE TWO SPANS ARE CHARGED SEPARATELY, and that is a deliberate refinement of
  // Task 4's choice (which folded the whole stage+flush+deliver span into
  // t_pack). Lateral is the phase the Task 2 mechanism verdict calls
  // SYNC-DOMINATED -- wait was 96% of its t_ms -- so t_wait has to keep meaning
  // "blocked on communication" in BOTH modes or the campaign's own diagnosis
  // column stops being comparable across the A/B. Staging is pure serialization
  // (t_pack); flush() is where the lane rank completes its Stage-G receives
  // (t_wait). The six timers stay disjoint slices either way, which the partition
  // assert at the end of this function checks in both modes.
  if (lat_node_) {
    const double ts0 = MPI_Wtime();
    lateral_node_stage(l);
    ph.t_pack += MPI_Wtime() - ts0;
    const double tf0 = MPI_Wtime();
    lat_relay_->flush();
    ph.t_wait += MPI_Wtime() - tf0;
  }

  // ---- resolve the sources ---------------------------------------------------
  // Remote pointers address the receive buffer. Under shipping/TESTPROGRESS its
  // CONTENTS are still in flight when this runs (only the addresses are needed
  // here, and they never move -- the buffers are sized once in init()); under
  // IMMEDIATE the Waitall below has already completed by this point, which
  // changes nothing here since no value is read yet.
  //
  // [REVIEW FIX, critical] t_resolve0 is captured HERE, before out.zero(),
  // matching e1c21d9's shipping-only `t0 = MPI_Wtime(); out.zero(); ...`
  // EXACTLY -- an earlier version of this three-variant split moved the t0
  // capture to just before accumulate(0, L.nlocal) in all three branches,
  // which silently dropped out.zero() and the latsrc_ resolution walk out
  // of every timer (not just t_local: out of the whole six-timer
  // partition), so the phase's own t_ms stopped covering the phase and
  // silently became a DIFFERENT, narrower quantity than the pre-Task-2
  // baseline the campaign compares against. t_resolve (below) is this
  // span's elapsed time; every variant folds it into ph.t_local, keeping
  // t_local's MEANING ("zero + resolve + local O2I") identical across
  // shipping/IMMEDIATE/TESTPROGRESS and identical to e1c21d9's own
  // t_local, even though IMMEDIATE's Waitall now sits, in wall-clock
  // time, BETWEEN the resolve span and the local-accumulate span it is
  // added to (see that branch below for how the split is kept additive).
  //
  // NODE MODE resolves only the LOCAL sources here. A remote source's address is
  // the receive ARENA entry latnode_[l].arena[block] [C10], which for a
  // relay-carried block is only known after deliver() -- so the remote half of
  // this walk moves below the wait, next to the block-presence gate. The
  // accumulate() lambda and both of its record ranges are UNTOUCHED: what changes
  // is where the pointers come from, never the order they are read in, which is
  // the whole basis of the bitwise identity gate.
  const double t_resolve0 = MPI_Wtime();
  out.zero();
  for (size_t t = 0; t < L.src.size(); ++t) {
    const RbdmkTreeSchedule::LatSrc &d = L.src[t];
    if (lat_node_ && !d.local) continue;    // resolved from the arena, after deliver()
    latsrc_[t] = d.local ? src.at(d.i, d.j, d.k) : rbuf.data() + d.block * wsc;
  }

  // One record: acc += tw[sh] * Q[source]. The twist table is complex<float> for
  // both channels (it is production's, and production stores it that way), but the
  // multiply is done in DOUBLE and narrowed on store -- exactly what
  // pad_by_twist_field does through RbdmkBoxField::read/add, so the FP32 channel
  // here and the FP32 channel there round the same way.
  auto accumulate = [&](long long first, long long last) {
    for (long long t = first; t < last; ++t) {
      const RbdmkTreeSchedule::LatRec &r = L.rec[(size_t) t];
      T *a = out.c.data() + (long long) r.tgt * wsc;
      const T *qv = latsrc_[(size_t) r.src];
#ifdef RBDMK_RED_LAT_DEDUP
      const int sh = L.src[(size_t) r.src].shift;
#else
      const int sh = r.shift;
#endif
#ifdef RBDMK_RED_LAT_NOTWIST
      // RED: the twist is skipped on wrapped records, i.e. the periodic images are
      // treated as if kappa were commensurate with the box. Must fail the
      // production-pad oracle, whose kappa is not.
      const bool identity = true;
#else
      const bool identity = (sh == LAT_IDENTITY_SH);
#endif
      if (identity) {
        for (int j = 0; j < wsc; ++j) a[j] += qv[j];
      } else {
        const std::complex<float> *w = tw27 + (size_t) sh * (size_t) p_;
        for (int j = 0; j < p_; ++j) {
          const double wr = (double) w[j].real(), wi = (double) w[j].imag();
          const double sr = (double) qv[2 * j], si = (double) qv[2 * j + 1];
          a[2 * j] += (T) (wr * sr - wi * si);
          a[2 * j + 1] += (T) (wr * si + wi * sr);
        }
      }
    }
  };

#if defined(RBDMK_TREE_LAT_IMMEDIATE)
  // §16 A -- immediate-wait control: Waitall right after posting, BEFORE
  // either half of the O2I. The resolve span (t_resolve0..here) sits, in
  // wall-clock time, BEFORE the wait -- t_resolve banks its duration so it
  // can be added into ph.t_local below, additively, without perturbing
  // ph.t_wait (which times ONLY the Waitall span, unchanged).
  const double t_resolve = MPI_Wtime() - t_resolve0;
  t0 = MPI_Wtime();
  tree_wait_all(req_, "lateral (IMMEDIATE)", s_->myrank());
  ph.t_wait = MPI_Wtime() - t0;
  if (stats_on_ && calib_) ph.last_complete_ns = rbdmk_calibrated_ns(MPI_Wtime(), *calib_);

  t0 = MPI_Wtime();
  accumulate(0, L.nlocal);
  ph.t_local = t_resolve + (MPI_Wtime() - t0);

  t0 = MPI_Wtime();
  accumulate(L.nlocal, (long long) L.rec.size());
  ph.t_unpack = MPI_Wtime() - t0;
#elif defined(RBDMK_TREE_LAT_TESTPROGRESS)
  // §16 B -- periodic-progress control: shipping's ORDER (local O2I before
  // the wait), but MPI_Testall is polled every RBDMK_TREE_LAT_TESTN local
  // records so the library gets a chance to progress the in-flight
  // sends/recvs while the local half runs. Polling time is excluded from
  // t_local and charged to t_test, mirroring how send_post_acc is excluded
  // from t_pack above. t0 = t_resolve0 (contiguous with the resolve span
  // just above -- no Waitall intervenes here, unlike IMMEDIATE), so
  // ph.t_local covers zero+resolve+local-O2I exactly like shipping does.
  t0 = t_resolve0;
  {
    const long long testn = rbdmk_tree_lat_testn();
    long long pos = 0;
    double test_acc = 0.0;
    while (pos < L.nlocal) {
      const long long chunk_end = std::min(pos + testn, L.nlocal);
      accumulate(pos, chunk_end);
      pos = chunk_end;
      if (pos < L.nlocal && !req_.empty()) {
        const double tt0 = stats_on_ ? MPI_Wtime() : 0.0;
        int done = 0;
        MPI_Testall((int) req_.size(), req_.data(), &done, MPI_STATUSES_IGNORE);
        if (stats_on_) test_acc += MPI_Wtime() - tt0;
      }
    }
    ph.t_local = MPI_Wtime() - t0 - test_acc;
    ph.t_test += test_acc;
  }

  t0 = MPI_Wtime();
  tree_wait_all(req_, "lateral", s_->myrank());
  ph.t_wait = MPI_Wtime() - t0;
  if (stats_on_ && calib_) ph.last_complete_ns = rbdmk_calibrated_ns(MPI_Wtime(), *calib_);

  t0 = MPI_Wtime();
  accumulate(L.nlocal, (long long) L.rec.size());
  ph.t_unpack = MPI_Wtime() - t0;
#else
  // Shipping: LOCAL O2I while the messages are in flight, THEN Waitall,
  // THEN the REMOTE O2I -- the delayed-wait order [C15] verified above.
  // t0 = t_resolve0 (contiguous with the resolve span just above), so
  // ph.t_local covers zero+resolve+local-O2I, matching e1c21d9 exactly.
  //
  // NODE MODE KEEPS THIS SHAPE around the expensive hop: flush() (above) has
  // posted the trunk sends, so the local O2I here overlaps the INTER-NODE flight,
  // and deliver() -- which completes the trunk receives -- comes after it, in the
  // slot the direct path's Waitall occupies. See init_lateral_relay()'s header for
  // the one span node mode cannot overlap (Stage G, inside flush()) and why that
  // is a measured cost rather than a correctness question.
  t0 = t_resolve0;
  // D15: o2i_local_begin is t_resolve0, i.e. it INCLUDES out.zero() and the
  // latsrc_ resolution walk -- the same span ph.t_local covers, so the timeline
  // and the six-timer partition describe the same thing and can be differenced.
  if (tl_on) tl.o2i_local_begin_ns = tl_ns(t_resolve0);
  accumulate(0, L.nlocal);
  {
    const double t_lo_end = MPI_Wtime();
    ph.t_local = t_lo_end - t0;
    if (tl_on) tl.o2i_local_end_ns = tl_ns(t_lo_end);
  }

  t0 = MPI_Wtime();
  if (tl_on) tl.wait_enter_ns = tl_ns(t0);
  if (lat_node_) {
    // ---- D4 steps 4-6: deliver, drain the bypass, close the phase ---------
    lat_relay_->deliver(
        [this](int src_g, const void *d, size_t n, const long long *refs, int nrefs) {
          lateral_node_section(src_g, d, n, refs, nrefs);
        },
        [this](int src_g, long long key, const void *d, size_t n) {
          lateral_node_block(src_g, key, d, n);
        });
    // The same-node bypass of THIS phase, drained inside the phase window [D4
    // bypass ordering]. Sends and receives together: this is the point the direct
    // path drains both, and the remote O2I below reads the bypass blocks.
#ifdef RBDMK_RED_NODE_LAT_NODRAIN
    // [CF-2]'s fail-first for the LATERAL bypass, the twin of
    // RBDMK_RED_NODE_NODRAIN on the scatter side: skip the drain entirely. D4's
    // bypass ordering makes the same-node traffic part of the SAME phase and the
    // relay cannot enforce that -- it never sees this traffic -- so the caller's
    // own live-direct-request assert below is the only thing between a leaked
    // bypass request and the NEXT LEVEL's epoch-static receive matching.
    std::fprintf(stderr, "RBDMK RED-NODE-LAT-NODRAIN: skipping the %zu bypass wait(s) at level %d\n",
                 lat_dreq_.size(), l);
#else
    if (!lat_dreq_.empty())
      MPI_Waitall((int) lat_dreq_.size(), lat_dreq_.data(), MPI_STATUSES_IGNORE);
#endif
    lat_relay_->finish();
    // Checked on the LIVE array, before the next phase's begin() clears it, so a
    // wait this level forgot to make is still visible as a non-null request.
    if (lateral_live_direct_requests() != 0)
      die("lateral node: the same-node DIRECT BYPASS left live MPI request(s) at the end of the "
          "relay phase -- D4's bypass ordering makes the bypass part of the SAME phase, and its "
          "sends/receives must be drained by the same finish() window [CF-2]");
    if (lat_relay_->live_requests() != 0)
      die("lateral node: the relay left live MPI request(s) after finish()");
  } else if (tl_on) {
    // D15: the observer. Same post-condition, same requests, nothing consumed
    // early -- see lat_wait_observed()'s header.
    lat_wait_observed(ph, tl);
  } else {
    tree_wait_all(req_, "lateral (direct carrier)", s_->myrank());
  }
  // LEFT EXACTLY AS SHIPPING WROTE IT, two MPI_Wtime() calls and all: with the
  // timeline OFF this function must be behaviourally identical to the pre-D15
  // build, and folding these into one call would move ph.last_complete_ns by
  // the cost of a clock read on a column all-in-one 19.5 already quotes.
  ph.t_wait += MPI_Wtime() - t0;
  if (stats_on_ && calib_) ph.last_complete_ns = rbdmk_calibrated_ns(MPI_Wtime(), *calib_);
  // Its own clock read, for the same reason post_first_ns has one: ph's copy is
  // additionally gated on a calibration the timeline does not require.
  if (tl_on) tl.wait_exit_ns = tl_ns(MPI_Wtime());
  // AFTER ph.t_wait and tl.wait_exit_ns are both taken -- see the function's
  // own header for why the sort must not land inside the wait it measures.
  if (tl_on) lat_finish_timeline(tl);

  t0 = MPI_Wtime();
  if (tl_on) tl.o2i_remote_begin_ns = tl_ns(t0);
  if (lat_node_) {
    // ---- THE CONSUMER'S BLOCK-PRESENCE GATE, second half ------------------
    // Every registered in-edge owes exactly one section per phase (D4's
    // one-packet-per-edge rule), and every source block this level's schedule
    // names must have an arena address: prefilled for the bypass, written by the
    // block callback for the relay. A null here is a block that never arrived,
    // and reading it would be a stale (or wild) pointer, not a crash -- which is
    // exactly why this is a gate and not a comment.
    if (N->secs_seen != N->relay_srcs) {
      char msg[256];
      std::snprintf(msg, sizeof(msg),
                    "lateral node: BLOCK-PRESENCE -- %d of %d off-node source ranks delivered a "
                    "section at level %d; every registered edge owes exactly one per phase",
                    N->secs_seen, N->relay_srcs, l);
      die(msg);
    }
    for (size_t t = 0; t < L.src.size(); ++t) {
      const RbdmkTreeSchedule::LatSrc &d = L.src[t];
      if (d.local) continue;
      const T *a = N->arena[(size_t) d.block];
      if (a == nullptr) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "lateral node: BLOCK-PRESENCE -- source block %lld of level %d never arrived "
                      "(no arena address). A Q block wanted on more than one destination node must "
                      "cross once PER NODE [C4]",
                      d.block, l);
        die(msg);
      }
      latsrc_[t] = a;
    }
  }
  accumulate(L.nlocal, (long long) L.rec.size());
  {
    const double t_ro_end = MPI_Wtime();
    ph.t_unpack = t_ro_end - t0;
    if (tl_on) tl.o2i_remote_end_ns = tl_ns(t_ro_end);
  }
#endif

  ph.edges_local = L.src_local;
  // PHYSICAL, like every other column of this phase: in node mode only the
  // bypass's remote sources arrived on this phase's wire, and edges_intra +
  // edges_inter (classified in the receive loop, which skips relay edges) must
  // equal this or RbdmkTreePhase::check_locality_accounting()'s [F2] edge
  // invariant fires. The SCHEDULE's own remote-source count is unchanged and
  // still readable from LatLevel::src_remote.
  ph.edges_remote = lat_node_ ? N->bypass_blocks : L.src_remote;
  {
    // `peers` is a WIRE quantity, so node mode's relay peers are excluded for the
    // same reason self-delivery always was: their traffic is on the relay's own
    // stages, not on this phase's.
    std::vector<char> seen((size_t) s_->ncart(), 0);
    for (size_t k = 0; k < L.sends.size(); ++k)
      if (!(lat_node_ && N->send_relay[k])) seen[(size_t) L.sends[k].cart] = 1;
    for (size_t j = 0; j < L.recvs.size(); ++j)
      if (!(lat_node_ && N->recv_relay[j])) seen[(size_t) L.recvs[j].cart] = 1;
    int np = 0;
    for (char v : seen) np += v ? 1 : 0;
    ph.peers = np;
  }
  if (lat_node_) lat_cur_level_ = -1;
  // ---- THE TIMER PARTITION, ASSERTED, IN BOTH MODES [Task 4 review item 10] -
  // The six timers are disjoint slices of the stage, which is what makes §17's
  // t_ms column addable. Node mode adds two new spans (stage -> t_pack,
  // flush/deliver/finish -> t_wait) and t_local is NOT a residual here (it is
  // measured directly), so the check is the other way round from scatter's: the
  // five measured sub-timers must not exceed the phase's own wall-clock span.
  // That is what catches a span charged twice.
  if (stats_on_) {
    const double sum = ph.t_local + ph.t_pack + ph.t_post + ph.t_wait + ph.t_test + ph.t_unpack;
    const double span = MPI_Wtime() - t_phase0;
    // 1 us + 5% absorbs the MPI_Wtime() calls the partition itself costs; a
    // double-charged span is a whole sub-timer, orders of magnitude above this.
    if (sum > span + std::max(1e-6, 0.05 * span)) {
      char msg[512];
      std::snprintf(msg, sizeof(msg),
                    "lateral: TIMER PARTITION BROKEN at level %d -- the six timers sum to %.6f ms "
                    "but the phase's own wall-clock span is %.6f ms, so some span was charged to "
                    "two of the six disjoint timers (local/pack/post/wait/test/unpack = "
                    "%.6f/%.6f/%.6f/%.6f/%.6f/%.6f ms). The §17 t_ms column is a sum of these.",
                    l, 1e3 * sum, 1e3 * span, 1e3 * ph.t_local, 1e3 * ph.t_pack, 1e3 * ph.t_post,
                    1e3 * ph.t_wait, 1e3 * ph.t_test, 1e3 * ph.t_unpack);
      die(msg);
    }
  }

  // ---- D15: retain the record, or count it as dropped ----------------------
  // AFTER the partition assert, so a phase that failed its own timer check
  // never contributes a row. The cap keeps a long production run from growing
  // this vector without bound; exceeding it is COUNTED and printed, because a
  // silently truncated series reads as "this is the whole run" when it is not.
  if (tl_on) {
    tl.exit_ns = tl_ns(MPI_Wtime());
    if ((long long) tl_.size() < rbdmk_lat_timeline_max()) tl_.push_back(tl);
    else ++tl_dropped_;
    // D15b: the per-peer decomposition of the row just retained. Gated on the
    // SAME cap decision would be wrong -- the two caps are independent because
    // a peer row is ~26x more frequent -- but the ORDER is not: these are the
    // completions of the phase whose aggregate was just accepted, so a phase
    // dropped above must not contribute peer rows either, or the two files
    // would describe different sets of phases.
    if (tl_peer_on && (long long) tl_.size() <= rbdmk_lat_timeline_max()) {
      for (size_t j = 0; j < tl_comp_.size(); ++j) {
        if ((long long) tl_peer_.size() >= rbdmk_lat_peer_max()) { ++tl_peer_dropped_; continue; }
        const LatComp &c = tl_comp_[j];
#ifdef RBDMK_RED_LAT_PEER_NOID
        // RED: throw the peer identity away again -- exactly the state D15 was
        // in before D15b, where `peer` was carried in LatReqMeta and read by
        // nothing. Must trip (T3e-peer)'s `peer < 0` assertion. Without this
        // control, that assertion is a line nobody has ever seen fail, which is
        // the same thing as not having it.
        tl_peer_.push_back(LatPeerRow{l, tl.step, -1, c.post_ns, c.comp_ns, c.bytes, tl.epoch});
#else
        tl_peer_.push_back(LatPeerRow{l, tl.step, c.peer, c.post_ns, c.comp_ns, c.bytes,
                                      tl.epoch});
#endif
      }
    }
  }
}

// ===========================================================================
// D15 -- SECTION-D15, the lateral timeline report
// ===========================================================================
//
// Insert `.<tag>` before the basename's extension. FACTORED OUT AT D15b RATHER
// THAN COPIED: the naive rfind('.') over the whole path turned
// .../run.32n/tl into .../run.<tag>.32n/tl -- a directory that does not exist,
// so the fopen failed and the run silently lost every row. The campaign only
// worked because its basename happened to carry a dot. One more call site for
// the per-peer file meant either one helper or two chances to reintroduce that.
static std::string rbdmk_tag_csv_path(const std::string &path, const char *label)
{
  std::string fn(path);
  const size_t slash = fn.find_last_of('/');
  const size_t dot0 = fn.find_last_of('.');
  const size_t dot = (dot0 == std::string::npos ||
                      (slash != std::string::npos && dot0 < slash))
                         ? std::string::npos : dot0;
  std::string tag(label ? label : "channel");
  for (size_t i = 0; i < tag.size(); ++i)
    if (!std::isalnum((unsigned char) tag[i])) tag[i] = '_';
  return (dot == std::string::npos) ? (fn + "." + tag + ".csv")
                                    : (fn.substr(0, dot) + "." + tag + fn.substr(dot));
}
//
// COLLECTIVE, ONCE PER RUN, from RBDMK::tree_stats_report(). One Gatherv of
// this channel's retained records to rank 0. Never per step: the brief forbids
// adding a global barrier to make timestamps comparable, and a per-step
// collective would be exactly that in effect.
//
// TWO OUTPUTS, deliberately split.
//   * A COMPACT SUMMARY to the log, enough to read the go/no-go off the page.
//   * The COMPLETE per-(rank,step,level) row set to a CSV, when
//     RBDMK_TREE_LAT_TIMELINE_CSV names a path. Everything the brief asks for
//     beyond the summary -- full rank distributions, correlations, per-step
//     tables -- is derived from that file by
//     test/rbdmk/slurm/parse_lattimeline.py, the same division of labour
//     parse_campaign.py and parse_treediag.py already use. A printer that
//     tried to be the analysis would be a second, divergent implementation of
//     it.
//
// EVERY CROSS-RANK NUMBER PRINTED HERE CARRIES THE CALIBRATION UNCERTAINTY,
// MAX-reduced over ranks, on the same line [C14]. A skew smaller than that
// uncertainty is not a measurement, and the printer says so in as many words
// rather than leaving the reader to do the comparison.
namespace {
// Order statistics of an ALREADY SORTED vector. Empty -> 0.
inline long long lat_pct(const std::vector<long long> &v, int num, int den)
{
  if (v.empty()) return 0;
  const size_t k = v.size();
  return v[(size_t) ((long long) (k - 1) * num / den)];
}
// Pearson r between two equal-length samples. Returns 0 when either sample has
// no spread -- which is a real answer here ("this quantity does not vary across
// ranks at this step"), and is printed alongside the spread so it cannot be
// mistaken for "uncorrelated".
inline double lat_pearson(const std::vector<double> &x, const std::vector<double> &y)
{
  const size_t n = x.size();
  if (n < 2 || y.size() != n) return 0.0;
  double sx = 0.0, sy = 0.0;
  for (size_t i = 0; i < n; ++i) { sx += x[i]; sy += y[i]; }
  const double mx = sx / (double) n, my = sy / (double) n;
  double sxx = 0.0, syy = 0.0, sxy = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double dx = x[i] - mx, dy = y[i] - my;
    sxx += dx * dx; syy += dy * dy; sxy += dx * dy;
  }
  if (sxx <= 0.0 || syy <= 0.0) return 0.0;
  return sxy / std::sqrt(sxx * syy);
}
}    // namespace

template <class T>
void RbdmkTreeComm<T>::report_lat_timeline(FILE *fp, MPI_Comm comm, const char *label) const
{
  // The mode is agreed across ranks by RBDMK::setup(), so this predicate is
  // uniform and the Gatherv below is safe to enter.
  if (tl_mode_ == RBDMK_LAT_WAIT_OFF) return;

  int nranks = 1, myrank = 0;
  MPI_Comm_size(comm, &nranks);
  MPI_Comm_rank(comm, &myrank);

  // ---- pack, gather -------------------------------------------------------
  // Serialised to a flat long long array rather than sent as a struct: the
  // record has mixed int/long long members and its padding is a compiler
  // property, not a wire format.
  const int NF = 25;
  const int nrec = (int) tl_.size();
  std::vector<long long> mine((size_t) nrec * NF, 0);
  for (int i = 0; i < nrec; ++i) {
    const RbdmkLatTimeline &r = tl_[(size_t) i];
    long long *v = mine.data() + (size_t) i * NF;
    v[0] = r.level;                 v[1] = r.step;
    v[2] = r.prev_exit_ns;          v[3] = r.data_ready_ns;
    v[4] = r.enter_ns;              v[5] = r.post_first_ns;
    v[6] = r.post_last_ns;          v[7] = r.wait_enter_ns;
    v[8] = r.wait_exit_ns;          v[9] = r.o2i_local_begin_ns;
    v[10] = r.o2i_local_end_ns;     v[11] = r.o2i_remote_begin_ns;
    v[12] = r.o2i_remote_end_ns;    v[13] = r.exit_ns;
    v[14] = r.n_recv;               v[15] = r.wait_calls;
    v[23] = r.recv_batches;         v[24] = r.epoch;
    v[16] = r.recv_first_ns;        v[17] = r.recv_p25_ns;
    v[18] = r.recv_p50_ns;          v[19] = r.recv_p75_ns;
    v[20] = r.recv_last_ns;         v[21] = r.recv_stagger_int_ns;
    v[22] = r.recv_bytes;
  }
  // CHECKED BEFORE THE GATHER, in long long. `nrec * NF` as int overflows for a
  // large retention cap, and the old `total > INT_MAX` refusal ran on rank 0
  // AFTER the Gather -- by which point the overflowed count was already on the
  // wire. Every rank refuses for itself, first.
  const long long mycount_ll = (long long) nrec * (long long) NF;
  if (mycount_ll > (long long) INT_MAX)
    die("report_lat_timeline: this rank's timeline exceeds an MPI int count -- lower "
        "RBDMK_TREE_LAT_TIMELINE_MAX");
  const int mycount = (int) mycount_ll;
  std::vector<int> counts((size_t) nranks, 0), displs((size_t) nranks, 0);
  MPI_Gather(&mycount, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
  long long total = 0;
  if (myrank == 0) {
    for (int r = 0; r < nranks; ++r) { displs[(size_t) r] = (int) total; total += counts[(size_t) r]; }
    if (total > (long long) INT_MAX)
      die("report_lat_timeline: the gathered timeline exceeds an MPI int count -- lower "
          "RBDMK_TREE_LAT_TIMELINE_MAX");
  }
  std::vector<long long> all((size_t) (myrank == 0 ? total : 0), 0);
  MPI_Gatherv(mine.data(), mycount, MPI_LONG_LONG, all.data(), counts.data(), displs.data(),
              MPI_LONG_LONG, 0, comm);

  // ---- D15b: the same gather for the per-peer rows -------------------------
  // EVERY RANK MUST REACH THIS, including ranks with zero rows, because it is a
  // collective. It is placed here, above the `myrank != 0` return, for exactly
  // that reason -- putting it in the rank-0-only CSV block below would hang.
  const int PNF = 7;    // level, step, peer, post_ns, comp_ns, bytes, epoch
  std::vector<long long> pmine, pall;
  std::vector<int> pcounts((size_t) nranks, 0), pdispls((size_t) nranks, 0);
  long long ptotal = 0, peer_dropped = tl_peer_dropped_;
  const bool peer_on = rbdmk_lat_peer_on();
  if (peer_on) {
    pmine.reserve(tl_peer_.size() * (size_t) PNF);
    for (size_t i = 0; i < tl_peer_.size(); ++i) {
      const LatPeerRow &q = tl_peer_[i];
      pmine.push_back(q.level);
      pmine.push_back(q.step);
      pmine.push_back(q.peer);
      pmine.push_back(q.post_ns);
      pmine.push_back(q.comp_ns);
      pmine.push_back(q.bytes);
      pmine.push_back(q.epoch);
    }
    const long long pmy_ll = (long long) pmine.size();
    if (pmy_ll > (long long) INT_MAX)
      die("report_lat_timeline: this rank's per-peer rows exceed an MPI int count -- lower "
          "RBDMK_TREE_LAT_PEER_MAX");
    const int pmy = (int) pmy_ll;
    MPI_Gather(&pmy, 1, MPI_INT, pcounts.data(), 1, MPI_INT, 0, comm);
    if (myrank == 0) {
      for (int r = 0; r < nranks; ++r) {
        pdispls[(size_t) r] = (int) ptotal;
        ptotal += pcounts[(size_t) r];
      }
      if (ptotal > (long long) INT_MAX)
        die("report_lat_timeline: the gathered per-peer rows exceed an MPI int count -- lower "
            "RBDMK_TREE_LAT_PEER_MAX");
    }
    pall.assign((size_t) (myrank == 0 ? ptotal : 0), 0);
    MPI_Gatherv(pmine.data(), pmy, MPI_LONG_LONG, pall.data(), pcounts.data(), pdispls.data(),
                MPI_LONG_LONG, 0, comm);
    long long pd = peer_dropped, pdmax = 0;
    MPI_Reduce(&pd, &pdmax, 1, MPI_LONG_LONG, MPI_MAX, 0, comm);
    peer_dropped = pdmax;
  }

  // The worst calibration uncertainty in play, and the dropped-record count, so
  // both are on the same page as the numbers they qualify.
  long long unc_ns = calib_ ? (long long) (1e9 * calib_->uncertainty) : -1;
  long long dropped = tl_dropped_;
  long long g[2] = {unc_ns, dropped}, gmax[2] = {0, 0};
  MPI_Reduce(g, gmax, 2, MPI_LONG_LONG, MPI_MAX, 0, comm);
  if (myrank != 0) return;
  unc_ns = gmax[0];
  dropped = gmax[1];
  const long long nrows = total / NF;

  // ---- the complete row set, for the parser -------------------------------
  {
    const char *path = std::getenv("RBDMK_TREE_LAT_TIMELINE_CSV");
    if (path && path[0] != '\0') {
      // One file per channel: the two channels have different p, different byte
      // volumes over the same schedule and different regimes at 32 nodes
      // (all-in-one 19.5), so merging them would hide exactly the comparison
      // this task needs.
      // The dot must be sought in the BASENAME only -- see rbdmk_tag_csv_path().
      const std::string fn = rbdmk_tag_csv_path(path, label);
      FILE *cf = std::fopen(fn.c_str(), "w");
      if (!cf) {
        std::fprintf(fp ? fp : stdout,
                     "  RBDMK SECTION-D15: could NOT open '%s' for the timeline CSV -- the "
                     "summary below is all there is for this run\n", fn.c_str());
      } else {
        std::fprintf(cf, "# RBDMK D15 lateral timeline -- channel=%s ranks=%d rows=%lld "
                         "calib_uncertainty_ns=%lld dropped=%lld mode=%d\n",
                     label ? label : "?", nranks, nrows, unc_ns, dropped, (int) tl_mode_);
        std::fprintf(cf, "rank,level,step,prev_exit_ns,data_ready_ns,enter_ns,post_first_ns,"
                         "post_last_ns,wait_enter_ns,wait_exit_ns,o2i_local_begin_ns,"
                         "o2i_local_end_ns,o2i_remote_begin_ns,o2i_remote_end_ns,exit_ns,"
                         "n_recv,wait_calls,recv_first_ns,recv_p25_ns,recv_p50_ns,recv_p75_ns,"
                         "recv_last_ns,recv_stagger_int_ns,recv_bytes,recv_batches,epoch\n");
        for (int r = 0; r < nranks; ++r) {
          const int base = displs[(size_t) r], cnt = counts[(size_t) r];
          for (int i = 0; i < cnt; i += NF) {
            const long long *v = all.data() + base + i;
            std::fprintf(cf, "%d", r);
            for (int f = 0; f < NF; ++f) std::fprintf(cf, ",%lld", v[f]);
            std::fputc('\n', cf);
          }
        }
        std::fclose(cf);
        std::fprintf(fp ? fp : stdout, "  RBDMK SECTION-D15: %lld row(s) written to %s\n", nrows,
                     fn.c_str());
      }
    }
  }

  // ---- D15b: the per-peer rows --------------------------------------------
  // A SEPARATE FILE, deliberately. The aggregate CSV above is what the campaign
  // parser and every existing analysis script read; appending columns to it, or
  // interleaving row kinds into it, would break all of them for a diagnostic
  // most runs do not enable. This file is n_recv times longer and is read by a
  // different tool.
  if (peer_on) {
    const char *ppath = std::getenv("RBDMK_TREE_LAT_PEER_CSV");
    const long long prows = ptotal / PNF;
    const std::string pfn = rbdmk_tag_csv_path(ppath, label);
    FILE *pf = std::fopen(pfn.c_str(), "w");
    if (!pf) {
      std::fprintf(fp ? fp : stdout,
                   "  RBDMK SECTION-D15b: could NOT open '%s' for the per-peer CSV -- there is "
                   "NO per-peer data for this run\n", pfn.c_str());
    } else {
      std::fprintf(pf, "# RBDMK D15b lateral per-peer receive completions -- channel=%s "
                       "ranks=%d rows=%lld calib_uncertainty_ns=%lld dropped=%lld mode=%d\n",
                   label ? label : "?", nranks, prows, unc_ns, peer_dropped, (int) tl_mode_);
      // post_ns and comp_ns are stamped ON THIS RANK, so post->comp is a LOCAL
      // interval carrying no calibration term. Comparing a peer's comp_ns
      // against another rank's clock does carry it -- the header records the
      // uncertainty for that reason.
      std::fprintf(pf, "rank,level,step,peer,post_ns,comp_ns,bytes,epoch\n");
      for (int r = 0; r < nranks; ++r) {
        const int base = pdispls[(size_t) r], cnt = pcounts[(size_t) r];
        for (int i = 0; i < cnt; i += PNF) {
          const long long *v = pall.data() + base + i;
          std::fprintf(pf, "%d", r);
          for (int f = 0; f < PNF; ++f) std::fprintf(pf, ",%lld", v[f]);
          std::fputc('\n', pf);
        }
      }
      std::fclose(pf);
      std::fprintf(fp ? fp : stdout,
                   "  RBDMK SECTION-D15b: %lld per-peer row(s) written to %s%s\n", prows,
                   pfn.c_str(),
                   peer_dropped > 0 ? "  [SOME DROPPED -- see RBDMK_TREE_LAT_PEER_MAX]" : "");
    }
  }

  if (!fp) return;
  std::fprintf(fp, "\nRBDMK SECTION-D15 lateral timeline -- %s  (%d ranks, %lld row(s), mode %s)\n",
               label ? label : "?", nranks, nrows,
               tl_mode_ == RBDMK_LAT_WAIT_TESTSPIN ? "TESTSPIN (cross-check)" : "WAITSOME");
  if (dropped > 0)
    std::fprintf(fp, "  NOTE: %lld record(s) DROPPED past RBDMK_TREE_LAT_TIMELINE_MAX -- this is "
                     "the FIRST %lld phase(s) of the run, not a sample of it\n",
                 dropped, (long long) rbdmk_lat_timeline_max());
  if (nrows == 0) { std::fprintf(fp, "  (no records)\n"); return; }
  std::fprintf(fp, "  clock-calibration uncertainty (MAX over ranks): %.3f us -- ANY cross-rank "
                   "number below that is not a measurement\n", 1e-3 * (double) unc_ns);

  // ---- local intervals: directly reliable, no calibration term -------------
  // The brief's own distinction. These are differences taken WITHIN one record
  // on one rank, so the offset cancels exactly and the uncertainty above does
  // not apply to them.
  struct Col { const char *name; std::vector<long long> v; };
  Col cols[7] = {{"posting duration", {}}, {"exposed wait", {}}, {"O2I local", {}},
                 {"O2I remote", {}},       {"total lateral", {}}, {"recv span(last-first)", {}},
                 {"stagger integral", {}}};
  // THE RECEIVE COLUMNS ARE POPULATED ONLY FROM ROWS THAT HAD RECEIVES, and
  // the batching control only from rows that posted something. Pushing a
  // literal 0 for a phase with n_recv == 0 -- which happens routinely, e.g. a
  // rank that owns no node at a coarse level, or one with only outgoing edges
  // -- dragged the min/p25/p50 of exactly the two columns the go/no-go is read
  // from, and pushed wait_calls == 0 into the control so it could fire
  // spuriously. parse_lattimeline.py always filtered these; this printer, which
  // is what an operator reads first, did not, so the log and the parser
  // reported different distributions from the same data with nothing saying why.
  std::vector<long long> ncalls, nrecv, nbatch;
  long long n_norecv = 0;
  for (long long i = 0; i < nrows * NF; i += NF) {
    const long long *v = all.data() + i;
    cols[0].v.push_back(v[6] - v[5]);
    cols[1].v.push_back(v[8] - v[7]);
    cols[2].v.push_back(v[10] - v[9]);
    cols[3].v.push_back(v[12] - v[11]);
    cols[4].v.push_back(v[13] - v[4]);
    if (v[14] > 0) {
      cols[5].v.push_back(v[20] - v[16]);
      cols[6].v.push_back(v[21]);
      ncalls.push_back(v[15]);
      nrecv.push_back(v[14]);
      nbatch.push_back(v[23]);
    } else {
      ++n_norecv;
    }
  }
  std::fprintf(fp, "  LOCAL INTERVALS (us), distribution over all (rank,step,level) rows -- these "
                   "carry NO calibration term\n");
  if (n_norecv > 0)
    std::fprintf(fp, "  (%lld of %lld row(s) posted no receive; they are in the first five rows "
                     "below and EXCLUDED from the two receive rows and the control)\n",
                 n_norecv, nrows);
  std::fprintf(fp, "    %-22s %10s %10s %10s %10s %10s\n", "quantity", "min", "p25", "p50", "p75",
               "max");
  for (int c = 0; c < 7; ++c) {
    std::sort(cols[c].v.begin(), cols[c].v.end());
    std::fprintf(fp, "    %-22s %10.3f %10.3f %10.3f %10.3f %10.3f\n", cols[c].name,
                 1e-3 * (double) lat_pct(cols[c].v, 0, 1), 1e-3 * (double) lat_pct(cols[c].v, 1, 4),
                 1e-3 * (double) lat_pct(cols[c].v, 1, 2), 1e-3 * (double) lat_pct(cols[c].v, 3, 4),
                 1e-3 * (double) lat_pct(cols[c].v, 1, 1));
  }

  // ---- the batching control ------------------------------------------------
  // READ recv_batches, NOT wait_calls. wait_calls counts every Waitsome return
  // including send-only ones, so it is a progress figure and cannot detect
  // batching in either direction. recv_batches is the number of DISTINCT
  // completion timestamps, so recv_batches < n_recv is exactly "some receives
  // share an instant" and recv_batches == 1 is total collapse.
  std::sort(ncalls.begin(), ncalls.end());
  std::sort(nrecv.begin(), nrecv.end());
  std::sort(nbatch.begin(), nbatch.end());
  const long long recv_med = lat_pct(nrecv, 1, 2), batch_med = lat_pct(nbatch, 1, 2);
  long long shared = 0, collapsed = 0;
  for (size_t i = 0; i < nbatch.size(); ++i) {
    if (nbatch[i] < nrecv[i]) ++shared;    // both sorted: a population count, not paired
    if (nbatch[i] == 1) ++collapsed;
  }
  std::fprintf(fp, "  BATCHING CONTROL (read recv_batches, not wait_calls)\n");
  std::fprintf(fp, "    recv_batches per phase min/p50/max = %lld/%lld/%lld against %lld "
                   "receive(s) at the median\n",
               lat_pct(nbatch, 0, 1), batch_med, lat_pct(nbatch, 1, 1), recv_med);
  std::fprintf(fp, "    wait_calls (sends+receives, a cost figure only) min/p50/max = "
                   "%lld/%lld/%lld\n",
               lat_pct(ncalls, 0, 1), lat_pct(ncalls, 1, 2), lat_pct(ncalls, 1, 1));
  if (!nbatch.empty())
    std::fprintf(fp, "    phases with any shared instant: %lld of %zu (%.2f %%); FULLY COLLAPSED "
                     "(recv_batches == 1): %lld (%.2f %%)\n",
                 shared, nbatch.size(), 100.0 * (double) shared / (double) nbatch.size(),
                 collapsed, 100.0 * (double) collapsed / (double) nbatch.size());
  if (collapsed > 0 && tl_mode_ != RBDMK_LAT_WAIT_TESTSPIN)
    std::fprintf(fp, "    ** %lld phase(s) collapsed onto ONE instant. Batching pulls recv_first "
                     "LATE, so their recorded span is a LOWER BOUND on the true spread -- a small "
                     "span there is NOT evidence that arrivals were simultaneous, and must not be "
                     "read as the stop condition. Cross-check with "
                     "RBDMK_TREE_LAT_TIMELINE=2.\n",
                 collapsed);

  // ---- cross-rank skews, per (step,level), then summarised over them -------
  // Rows arrive grouped by rank, so they are re-keyed here. The groups are what
  // the brief calls "data readiness skew / first-post skew / last-post skew",
  // and the phase span is max(exit) - min(enter) within the group.
  std::map<std::pair<int, int>, std::vector<const long long *>> byphase;
  for (long long i = 0; i < nrows * NF; i += NF) {
    const long long *v = all.data() + i;
    byphase[std::make_pair((int) v[1], (int) v[0])].push_back(v);
  }
  std::vector<long long> sk_ready, sk_first, sk_last, sk_waiten, span;
  std::vector<double> r_enter, r_ready, r_prev;
  for (std::map<std::pair<int, int>, std::vector<const long long *>>::const_iterator it =
           byphase.begin(); it != byphase.end(); ++it) {
    const std::vector<const long long *> &G = it->second;
    if (G.size() < 2) continue;
    long long mn[5], mx[5];
    for (int f = 0; f < 5; ++f) { mn[f] = LLONG_MAX; mx[f] = LLONG_MIN; }
    static const int fld[5] = {3, 5, 6, 7, 4};    // ready, post_first, post_last, wait_enter, enter
    std::vector<double> x, ye, yr, yp;
    long long ex_max = LLONG_MIN;
    for (size_t r = 0; r < G.size(); ++r) {
      for (int f = 0; f < 5; ++f) {
        const long long q = G[r][fld[f]];
        if (q < mn[f]) mn[f] = q;
        if (q > mx[f]) mx[f] = q;
      }
      if (G[r][13] > ex_max) ex_max = G[r][13];
      x.push_back((double) G[r][5]);
      ye.push_back((double) G[r][4]);
      yr.push_back((double) G[r][3]);
      yp.push_back((double) G[r][2]);
    }
    sk_ready.push_back(mx[0] - mn[0]);
    sk_first.push_back(mx[1] - mn[1]);
    sk_last.push_back(mx[2] - mn[2]);
    sk_waiten.push_back(mx[3] - mn[3]);
    span.push_back(ex_max - mn[4]);
    r_enter.push_back(lat_pearson(x, ye));
    r_ready.push_back(lat_pearson(x, yr));
    r_prev.push_back(lat_pearson(x, yp));
  }
  if (!sk_first.empty()) {
    Col sk[5] = {{"data-readiness skew", sk_ready}, {"first-post skew", sk_first},
                 {"last-post skew", sk_last},       {"wait-entry skew", sk_waiten},
                 {"phase span", span}};
    std::fprintf(fp, "  CROSS-RANK (us), per (step,level) group, distribution over %zu group(s) -- "
                     "each carries the +/- %.3f us above\n", sk_first.size(),
                 1e-3 * (double) unc_ns);
    std::fprintf(fp, "    %-22s %10s %10s %10s %10s %10s\n", "quantity", "min", "p25", "p50",
                 "p75", "max");
    for (int c = 0; c < 5; ++c) {
      std::sort(sk[c].v.begin(), sk[c].v.end());
      std::fprintf(fp, "    %-22s %10.3f %10.3f %10.3f %10.3f %10.3f\n", sk[c].name,
                   1e-3 * (double) lat_pct(sk[c].v, 0, 1), 1e-3 * (double) lat_pct(sk[c].v, 1, 4),
                   1e-3 * (double) lat_pct(sk[c].v, 1, 2), 1e-3 * (double) lat_pct(sk[c].v, 3, 4),
                   1e-3 * (double) lat_pct(sk[c].v, 1, 1));
    }
    // The brief's question 6, answered as a number: is first-post skew
    // INHERITED (high r against an upstream instant) or GENERATED inside
    // lateral (low r against all three)?
    std::sort(r_enter.begin(), r_enter.end());
    std::sort(r_ready.begin(), r_ready.end());
    std::sort(r_prev.begin(), r_prev.end());
    const size_t m = r_enter.size();
    std::fprintf(fp, "  INHERITANCE: median Pearson r of post_first across ranks vs "
                     "lateral_enter %.3f, data_ready %.3f, prev_phase_exit %.3f  (over %zu group(s))\n",
                 r_enter[(m - 1) / 2], r_ready[(m - 1) / 2], r_prev[(m - 1) / 2], m);
  }
  std::fflush(fp);
}

// D10/D11/§19: lateral's ratio census + #Q blocks shared. BUILD-TIME
// STATIC, unlike scatter's (D10/D11 note this explicitly): the lateral
// schedule (LatLevel.sends/recvs) is fixed for the whole epoch, so this
// reads straight from `s_` at CALL TIME rather than from anything cached at
// init() -- see this method's header-doc for why that matters. Two
// directions, both requested by §3/§19:
//   SEND side  (source box, dst rank) vs (source box, dst node) -- push
//              traffic: how many of my own Q blocks fan out to more than
//              one rank, and of those, more than one NODE.
//   RECV side  (target box, src rank) vs (target box, src node) -- the
//              mirror question from the receiving end.
// "#Q blocks sent to >1 rank / >1 node" falls out of the SAME per-source
// grouping (rbdmk_fanout_census()'s `blocks_multi`): a block with >1
// distinct dst rank is shared across ranks; a block with >1 distinct dst
// NODE is shared across nodes (necessarily a superset of the rank-shared
// ones once collapsed by node, so it is reported as ITS OWN count, not
// implied by the first). The aggregation itself -- and why it keys on
// (level, box id), never box id alone -- is documented once, at
// rbdmk_fanout_census()'s declaration in the header [F1].
template <class T> void RbdmkTreeComm<T>::report_lateral_fanout(const char *channel_label) const
{
  if (!stats_on_ || !nm_ || !s_ || !s_->built()) return;
  // Four flat (level,id,dst) edge lists -- send/recv x rank/node -- fed to
  // the ONE shared aggregator (rbdmk_fanout_census(), declared in the
  // header next to the [F1] explanation of why the level MUST be part of
  // the key). Using the shared function here, on real schedule data, is
  // what lets test_treenode.cpp's regression test drive the SAME code with
  // synthetic edges instead of re-implementing (and possibly re-diverging
  // from) this aggregation a second time.
  std::vector<std::tuple<int, long long, int>> send_by_rank, send_by_node, recv_by_rank,
      recv_by_node;
  for (int l = 0; l < nlev_; ++l) {
    const RbdmkTreeSchedule::LatLevel &L = s_->lat_level(l);
    for (const RbdmkTreeSchedule::LatPeer &pr : L.sends) {
      const int dnode = nm_->node_of(pr.rank);
      for (long long id : pr.ids) {
        send_by_rank.emplace_back(l, id, pr.rank);
        send_by_node.emplace_back(l, id, dnode);
      }
    }
    for (const RbdmkTreeSchedule::LatPeer &r : L.recvs) {
      const int snode = nm_->node_of(r.rank);
      for (long long id : r.ids) {
        recv_by_rank.emplace_back(l, id, r.rank);
        recv_by_node.emplace_back(l, id, snode);
      }
    }
  }
  const RbdmkFanoutCensus csr = rbdmk_fanout_census(send_by_rank);
  const RbdmkFanoutCensus csn = rbdmk_fanout_census(send_by_node);
  const RbdmkFanoutCensus crr = rbdmk_fanout_census(recv_by_rank);
  const RbdmkFanoutCensus crn = rbdmk_fanout_census(recv_by_node);
  // csr.pairs == csn.pairs (same edge stream, rank vs. node dst label); kept
  // as csr.pairs/crr.pairs below rather than cross-asserted, since that
  // equality is a property of node_of() being a function, not something
  // this report needs to re-verify every call.
  long long g[6] = {csr.pairs, csn.distinct_pairs,  crr.pairs,
                    crn.distinct_pairs, csr.blocks_multi, csn.blocks_multi};
  long long gs[6] = {0, 0, 0, 0, 0, 0};
  MPI_Allreduce(g, gs, 6, MPI_LONG_LONG, MPI_SUM, s_->comm());
  if (s_->myrank() == 0) {
    // THE RUN'S OWN STREAM, NOT BARE stdout [Task 4 review FIX 3]. A campaign
    // cell launches LAMMPS with `-screen none` and captures the LOG; anything
    // written to stdout lands in the job's stdout and never in the cell log,
    // which is why the Task 2 diagnosis campaign found this census "absent
    // everywhere" and why the epoch-tracking hypothesis recorded in the ledger
    // for that absence was WRONG -- the census ran every time and was printed
    // where nothing was looking. Identical bug class, and identical fix, to the
    // D14 calibration banner corrected in Task 2.
    FILE *out = fp_ ? fp_ : stdout;
    std::fprintf(out,
                 "RBDMK TREE STATS section19 lateral fan-out [%s] (epoch %lld, build-time "
                 "static): SEND #(srcbox,dst rank)=%lld #(srcbox,dst node)=%lld ratio=%.3f   "
                 "RECV #(tgtbox,src rank)=%lld #(tgtbox,src node)=%lld ratio=%.3f   "
                 "Q blocks shared >1 rank=%lld >1 node=%lld\n",
                 channel_label ? channel_label : "?", sched_epoch_, gs[0], gs[1],
                 gs[1] > 0 ? (double) gs[0] / (double) gs[1] : 0.0, gs[2], gs[3],
                 gs[3] > 0 ? (double) gs[2] / (double) gs[3] : 0.0, gs[4], gs[5]);
    std::fflush(out);
  }
}

// ===========================================================================
// D10/§7/§19 -- THE PUSH-VS-PULL CENSUS. A CENSUS FIRST, NOT AN IMPLEMENTATION.
// ===========================================================================
// COLLECTIVE (one Allreduce). Build-time static, like report_lateral_fanout()
// and for the same reason: the lateral schedule is fixed for the epoch.
//
// THE TWO DESIGNS, AND WHY THEIR COUNTS ARE DIRECTLY COMPARABLE.
//
//   PULL (what ships). The owner of a source box B sends B's Q block to every
//   rank that owns a target reading it. Wire population = distinct
//   (B, destination rank) pairs; under node aggregation, distinct
//   (B, destination NODE) pairs. Each item is ONE Q block: 2*p scalars.
//
//   PUSH (§7's alternative). The owner of B applies the twist and accumulates
//   into a PARTIAL I block for each remote target A it contributes to, then
//   sends the partials; the target ADDS them. Wire population = distinct
//   (A, contributing source rank) pairs, and under node aggregation
//   (A, source NODE) -- one partial per (target, remote contributor), because a
//   contributor can pre-sum all of its own boxes' contributions to one target.
//   Each item is ONE I block: also 2*p scalars.
//
// SAME ITEM SIZE, so comparing COUNTS is comparing bytes AND messages, with no
// modelling in between. That is the whole point of doing this as a census.
//
// THE ANSWER IS A TIE, AND IT IS STRUCTURAL -- MEASURED FIRST, THEN EXPLAINED.
// The colleague stencil is SYMMETRIC: delta ranges over {-1,0,1}^3, so A reads B
// exactly when B reads A (and the wrap does not break it -- wrapping A+delta by
// -shift is wrapping B-delta by +shift). Therefore
//     pull = { (B, rank(A)) : A reads B, rank(A) != rank(B) }
//     push = { (A, rank(B)) : A reads B, rank(A) != rank(B) }
// are the SAME SET under the relabelling (A,B) -> (B,A), and |pull| == |push|
// exactly -- per rank, per level, and identically after collapsing the second
// coordinate to its NODE. Measured at np=12 / 3 fake nodes / L=1:
// 766 == 766 by rank, 270 == 270 by node.
// So push moves exactly as many blocks of exactly the same size as pull, while
// REORDERING AND RE-ASSOCIATING the O2I sum (the target adds partials from
// several sources instead of summing sources in the schedule's order). Equal
// traffic, strictly worse numerics: the census answers D10 with "do not
// implement push", and this printer is the deliverable.
//
// WHAT IS NOT IN THE COUNT, stated because it is the reason push is not a free
// lunch even if it wins here: push makes the target ADD partials from several
// sources, which REORDERS AND RE-ASSOCIATES THE O2I SUM. The Global Constraints'
// numerical-identity rule forbids that without controller escalation, so a
// favourable census is an input to a decision, not a decision. D10 says so
// explicitly: push is implemented only as a new controller-approved task.
template <class T> void RbdmkTreeComm<T>::report_lateral_pushpull(const char *channel_label) const
{
  if (!stats_on_ || !nm_ || !s_ || !s_->built()) return;
  // 4 counts per level: pull-rank, pull-node, push-rank, push-node.
  std::vector<long long> loc((size_t) (4 * nlev_), 0), tot((size_t) (4 * nlev_), 0);
  for (int l = 0; l < nlev_; ++l) {
    const RbdmkTreeSchedule::LatLevel &L = s_->lat_level(l);
    long long *o = loc.data() + (size_t) (4 * l);
    // ---- PULL, from the SEND side (this rank's own outgoing blocks) --------
    // ids are unique per peer, so the pair count is just the total id count; the
    // node collapse is the per-destination-node union, computed here INDEPENDENTLY
    // of init_lateral_relay()'s (which uses sort+unique on (id,ijk) tuples).
    {
      std::set<std::pair<long long, int>> by_node;
      for (const RbdmkTreeSchedule::LatPeer &p : L.sends) {
        o[0] += p.count();
        const int dn = nm_->node_of(p.rank);
        for (long long id : p.ids) by_node.insert(std::make_pair(id, dn));
      }
      o[1] = (long long) by_node.size();
    }
    // ---- PUSH, from the RECV side (partials I would be sent) ---------------
    // For each target A this rank owns, the distinct REMOTE contributors among
    // its 27 colleagues' owners -- by rank, and by node. A remote source block's
    // owner is found from its arena/buffer block index, which lies in exactly one
    // recv peer's [block, block+count) range: the schedule's own enumeration,
    // not a second ownership derivation.
    {
      // block index -> owning recv peer, from the schedule's own disjoint,
      // ascending [block, block+count) ranges. -1 anywhere afterwards would mean
      // the receive-buffer layout and the source list describe different sets.
      std::vector<int> block_owner((size_t) L.rblocks, -1);
      for (size_t j = 0; j < L.recvs.size(); ++j) {
        const RbdmkTreeSchedule::LatPeer &q = L.recvs[j];
        for (long long t = 0; t < q.count(); ++t) block_owner[(size_t) (q.block + t)] = (int) j;
      }
      std::set<std::pair<int, int>> by_rank, by_node;    // (target slot, peer rank / node)
      for (const RbdmkTreeSchedule::LatRec &r : L.rec) {
        const RbdmkTreeSchedule::LatSrc &d = L.src[(size_t) r.src];
        if (d.local) continue;    // a local source is not wire traffic in either design
        const int owner = (d.block >= 0 && d.block < L.rblocks)
            ? block_owner[(size_t) d.block]
            : -1;
        if (owner < 0)
          die("report_lateral_pushpull: a remote source block lies outside every recv peer's block "
              "range -- the receive-buffer layout and the source list disagree");
        const int orank = L.recvs[(size_t) owner].rank;
        by_rank.insert(std::make_pair(r.tgt, orank));
        by_node.insert(std::make_pair(r.tgt, nm_->node_of(orank)));
      }
      o[2] = (long long) by_rank.size();
      o[3] = (long long) by_node.size();
    }
  }
  MPI_Allreduce(loc.data(), tot.data(), 4 * nlev_, MPI_LONG_LONG, MPI_SUM, s_->comm());
  if (s_->myrank() != 0) return;
  // THE RUN'S OWN STREAM, NOT BARE stdout [Task 4 review FIX 3] -- a campaign cell
  // runs LAMMPS with `-screen none` and captures the LOG.
  FILE *out = fp_ ? fp_ : stdout;
  long long sp[4] = {0, 0, 0, 0};
  std::fprintf(out,
               "RBDMK TREE STATS section19 lateral push-vs-pull [%s] (epoch %lld, build-time "
               "static, D10; blocks are 2*p scalars in BOTH designs, so counts compare directly)\n",
               channel_label ? channel_label : "?", sched_epoch_);
  for (int l = 0; l < nlev_; ++l) {
    const long long *o = tot.data() + (size_t) (4 * l);
    for (int q = 0; q < 4; ++q) sp[q] += o[q];
    std::fprintf(out,
                 "  L%-2d PULL #(B,dst rank)=%-9lld #(B,dst node)=%-9lld | PUSH #(A,src rank)="
                 "%-9lld #(A,src node)=%-9lld | push/pull rank=%.3f node=%.3f\n",
                 l, o[0], o[1], o[2], o[3], o[0] > 0 ? (double) o[2] / (double) o[0] : 0.0,
                 o[1] > 0 ? (double) o[3] / (double) o[1] : 0.0);
  }
  std::fprintf(out,
               "  ALL PULL #(B,dst rank)=%-9lld #(B,dst node)=%-9lld | PUSH #(A,src rank)=%-9lld "
               "#(A,src node)=%-9lld | push/pull rank=%.3f node=%.3f -- VERDICT: push %s pull "
               "(per-rank), %s (per-node)\n",
               sp[0], sp[1], sp[2], sp[3], sp[0] > 0 ? (double) sp[2] / (double) sp[0] : 0.0,
               sp[1] > 0 ? (double) sp[3] / (double) sp[1] : 0.0,
               sp[2] < sp[0] ? "BEATS" : (sp[2] > sp[0] ? "LOSES TO" : "ties"),
               sp[3] < sp[1] ? "BEATS" : (sp[3] > sp[1] ? "LOSES TO" : "ties"));
  if (sp[0] == sp[2] && sp[1] == sp[3])
    std::fprintf(out,
                 "  NOTE the tie is STRUCTURAL, not a coincidence of this geometry: the colleague "
                 "stencil is symmetric (A reads B <=> B reads A), so the pull and push edge sets "
                 "are the same set relabelled and their sizes are equal at every level and under "
                 "either collapse. Push would move identical traffic while re-associating the O2I "
                 "sum -- equal bytes, strictly worse numerics. D10 verdict: DO NOT IMPLEMENT.\n");
  std::fflush(out);
}

// ---------------------------------------------------------------------------
// Stage D: the downward pass
// ---------------------------------------------------------------------------
//
// NOTHING HERE READS PARTICLE DATA [S0]. The inputs are I(0..lv) and the
// schedule.
//
// PURE ROUTING [D1]. The only operations below are two memcpys per node:
//
//     J_{l+1}(C) = concat( J_l(parent(C)), I_{l+1}(C) )
//
// -- the child's ancestor blocks 0..l ARE its parent's, because anc_j(C) =
// anc_j(parent(C)) for every j <= l. No addition, no phase, no per-octant
// factor. That is also why the gate can assert BITWISE equality against a serial
// ancestor walk instead of a tolerance: there is nothing here to round.
//
// THE LAYOUT, ONCE, SO SENDER AND RECEIVER CANNOT DISAGREE. At parent level plev
// the parent payload is blocks 0..plev, level-ascending, width cw = (plev+1)*p:
//
//   * the PARENT field J_[plev] is cw wide and is what goes on the wire, ONE
//     BLOCK PER PEER that owns any of that parent's children -- the receiver
//     copies it into every child of that parent it owns;
//   * the CHILD field J_[plev+1] is (plev+2)*p wide; its first cw slots are the
//     copy and its LAST p slots are I_{plev+1}(C). The two writes are disjoint,
//     which is why the child's own block can be appended before the parent's
//     copy arrives and no zeroing is needed anywhere.
//
// Every width comes from (plev, p) alone on both sides of every message.
//
// ORDER OF OPERATIONS, exactly as written: post every Irecv, pack and post every
// Isend, append every child's own I block and copy the LOCAL parents while the
// messages are in flight, MPI_Waitall, then copy the remote parents.
template <class T> void RbdmkTreeComm<T>::downward()
{
  if (!s_ || !s_->built()) die("downward: schedule not built");
  const int ndown = s_->n_down_levels();
  if (sched_epoch_ != s_->epoch() || (int) J_.size() != nlev_ || (int) I_.size() != nlev_ ||
      (int) dnsbuf_.size() != ndown || (int) stats_.down.size() != ndown)
    die("downward: the schedule was rebuilt after init() -- every level-indexed buffer here is "
        "stale; re-init the channel after a set_excursion() that returned true");

  // ---- D8 GATE (see upward() for the full argument) ------------------------
  // downward()'s per-level phases are sized in init(), not here, so there is no
  // stats shaping to do first and the gate is the first statement of the body.
  // J(0)=I(0) below is a memcpy between two EMPTY fields on such a rank.
  if (s_->skip_tree_stages()) {
    for (RbdmkTreePhase &ph : stats_.down) ph.reset();
    return;
  }

  // J_0 = I_0: level 0 has no ancestor, so its accumulated payload is its own
  // incoming block and nothing else. This is also the whole of downward() when
  // nlev == 1.
  {
    RbdmkNodeFieldT<T> &J0 = J_[0];
    const RbdmkNodeFieldT<T> &I0 = I_[0];
    if (J0.c.size() != I0.c.size()) die("downward: J(0) and I(0) have different extents");
    if (!J0.c.empty()) std::memcpy(J0.c.data(), I0.c.data(), J0.c.size() * sizeof(T));
  }

  for (int plev = 0; plev < ndown; ++plev) {
    const RbdmkTreeSchedule::DownLevel &D = s_->down_level(plev);
    RbdmkTreePhase &ph = stats_.down[(size_t) plev];
    ph.reset();

    const int cw = (plev + 1) * p_;    // PARENT payload width at this level
    const int wsc = 2 * cw;            // interleaved scalars per parent block
    const RbdmkNodeFieldT<T> &Jp = J_[(size_t) plev];
    RbdmkNodeFieldT<T> &Jc = J_[(size_t) (plev + 1)];
    const RbdmkNodeFieldT<T> &Ic = I_[(size_t) (plev + 1)];
    const int tag = TAG_DOWN + plev;

#ifdef RBDMK_RED_DOWN_WRONG_ANC
    // RED: the child takes the parent's J ONE BLOCK SHORT and appends its own I
    // over the parent's deepest block -- the off-by-one ancestor. Deterministic
    // because the field is zeroed first, so the top block reads as 0 rather than
    // as stale memory. Must fail the ancestor-walk gate at every level >= 1.
    Jc.zero();
    const int copyw = wsc - 2 * p_;
#else
    const int copyw = wsc;
#endif
    const int appoff = copyw;    // where the child's own I block lands

    // ---- receives first, so a fast peer's send cannot go unmatched ----------
    req_.clear();
    {
      const double tr0 = stats_on_ ? MPI_Wtime() : 0.0;
      size_t off = 0;
      for (const RbdmkTreeSchedule::DownBlock &b : D.recvs) {
        const long long words = b.count * wsc;
        if (words > (long long) INT_MAX) die("downward: receive block exceeds an MPI int count");
        MPI_Request r;
        // R7 DUAL-ID, exactly as in upward(): world identity for accounting,
        // stage_rank()/stage_comm() as the MPI pair [D8].
        MPI_Irecv(dnrbuf_[(size_t) plev].data() + off, (int) words, wire_dt<T>(),
                  s_->stage_rank(b.rank), tag, s_->stage_comm(), &r);
        req_.push_back(r);
        ++ph.msgs_recv;
        const long long bytes = words * (long long) sizeof(T);
        ph.bytes_recv += bytes;
        classify_recv(ph, nm_, s_->myrank(), b.rank, bytes, stats_on_, mat_);
        off += (size_t) words;
      }
      if (stats_on_) ph.t_post += MPI_Wtime() - tr0;
    }

    // ---- pack the parent blocks and send ------------------------------------
    // ONE BLOCK PER PEER PER PARENT, never one per child: a peer owning four
    // children of the same parent gets that parent's J once and expands it
    // itself. Blocks go out in the peer box's lexicographic order, which is the
    // order the receiver walks its (identically derived) box in.
    double t0 = MPI_Wtime();
    double send_post_acc = 0.0;
    {
      size_t off = 0;
      for (const RbdmkTreeSchedule::DownBlock &b : D.sends) {
        const long long words = b.count * wsc;
        if (words > (long long) INT_MAX) die("downward: send block exceeds an MPI int count");
        T *out = dnsbuf_[(size_t) plev].data() + off;
        size_t w = 0;
        for_box(b.nodes, [&](int i, int j, int k) {
          std::memcpy(out + w, Jp.at(i, j, k), (size_t) wsc * sizeof(T));
          w += (size_t) wsc;
        });
        const double tp0 = stats_on_ ? MPI_Wtime() : 0.0;
        MPI_Request r;
        MPI_Isend(out, (int) words, wire_dt<T>(), s_->stage_rank(b.rank), tag, s_->stage_comm(),
                  &r);
        if (stats_on_) send_post_acc += MPI_Wtime() - tp0;
        req_.push_back(r);
        ++ph.msgs;
        const long long bytes = words * (long long) sizeof(T);
        ph.bytes += bytes;
        ph.nodes += b.count;
        classify_send(ph, nm_, s_->myrank(), b.rank, bytes, stats_on_, true, mat_);
        // [F2] b.child_edges, NOT b.count -- see DownBlock's own doc comment
        // (the downward mirror of UpBlock's).
        classify_edges_remote(ph, nm_, stats_on_, s_->myrank(), b.rank, b.child_edges);
        off += (size_t) words;
      }
    }
    ph.t_pack = MPI_Wtime() - t0 - send_post_acc;
    ph.t_post += send_post_acc;

    // ---- the child's own block, and the parents that never touch the wire ---
    t0 = MPI_Wtime();
    const size_t pbytes = (size_t) (2 * p_) * sizeof(T);
    for_box(Jc.box, [&](int i, int j, int k) {
      std::memcpy(Jc.at(i, j, k) + appoff, Ic.at(i, j, k), pbytes);
    });

    long long filled = 0;
    auto expand = [&](const T *jp, int i, int j, int k) {
      for (int b = 0; b < 8; ++b) {
        const int ci = RbdmkTreeGeom::child_index(i, (b >> 2) & 1);
        const int cj = RbdmkTreeGeom::child_index(j, (b >> 1) & 1);
        const int ck = RbdmkTreeGeom::child_index(k, b & 1);
        if (!Jc.box.contains(ci, cj, ck)) continue;
        std::memcpy(Jc.at(ci, cj, ck), jp, (size_t) copyw * sizeof(T));
        ++filled;
      }
    };
    for_box(D.local, [&](int i, int j, int k) { expand(Jp.at(i, j, k), i, j, k); });
    ph.t_local = MPI_Wtime() - t0;

    t0 = MPI_Wtime();
    tree_wait_all(req_, "downward", s_->myrank());
    ph.t_wait = MPI_Wtime() - t0;

    // ---- the remote parents -------------------------------------------------
    t0 = MPI_Wtime();
    {
      size_t off = 0;
      for (const RbdmkTreeSchedule::DownBlock &b : D.recvs) {
        const T *in = dnrbuf_[(size_t) plev].data() + off;
        size_t w = 0;
        for_box(b.nodes, [&](int i, int j, int k) {
          expand(in + w, i, j, k);
          w += (size_t) wsc;
        });
        off += (size_t) (b.count * wsc);
      }
    }
    ph.t_unpack = MPI_Wtime() - t0;

    // EVERY CHILD MUST HAVE BEEN FILLED EXACTLY ONCE. The schedule's coverage
    // check makes the parents arrive exactly once; this is the same statement
    // seen from the children, and it is the one that would notice if a parent
    // block arrived for a parent whose children are not where they were
    // expected. A child left unfilled would carry a stale payload, so a count
    // mismatch is fatal rather than a warning.
    if (filled != Jc.box.count()) {
      char msg[224];
      std::snprintf(msg, sizeof(msg),
                    "downward: level %d filled %lld of my %lld children -- some child's parent J "
                    "never arrived (or arrived twice)",
                    plev, filled, Jc.box.count());
      die(msg);
    }

    ph.max_fanout = D.max_fanout;
    ph.edges_local = D.edges_local;
    ph.edges_remote = D.edges_remote;
    {
      std::vector<char> seen((size_t) s_->ncart(), 0);
      for (const RbdmkTreeSchedule::DownBlock &b : D.sends) seen[(size_t) b.cart] = 1;
      for (const RbdmkTreeSchedule::DownBlock &b : D.recvs) seen[(size_t) b.cart] = 1;
      int np = 0;
      for (char v : seen) np += v ? 1 : 0;
      ph.peers = np;
    }
  }
}

// ---------------------------------------------------------------------------
// Stage E: the mirrored leaf scatter
// ---------------------------------------------------------------------------
//
// THE EXACT REVERSE OF THE INJECTION ENVELOPES [D8, under O2]. reduce_leaves
// delivered, per producer rank, the leaf id list that rank sent THIS STEP
// (red_recv_[k].ids, the first nblocks of them). Here the owner sends each of
// those leaves' full J payload back along the same edge, with the injection's
// RECV peers as this stage's destinations and its SEND peers as its sources --
// one envelope per edge, the same three opcodes, the same DISCOVERY rule.
//
// THE CONSUMER SET IS THE RECORD, NOT THE GEOMETRY. Nothing below asks "which
// ranks could want this leaf" -- that question has a static answer (the producer
// regions), and a static answer is a SUPERSET. The exactness the plan's section 8
// rests on is precisely that a rank whose atoms left a leaf between two steps
// stops receiving it, and only the per-step delivered list knows that.
//
// WHY THE SCATTER KEEPS ITS OWN EDGE STATE. sc_send_[k] mirrors red_recv_[k] and
// in steady state never differs from it, so this could have been aliased onto
// the reduce's state and the scatter would then be SAME/EMPTY forever, with the
// ids never crossing in this direction at all. It is NOT, deliberately: the
// owner's record is then still what goes on the wire whenever it changes, so
// "consumers == producers" stays a falsifiable claim (RED-C and the per-step
// set-equality gates can see a divergence) instead of a tautology of the
// implementation. The cost is the id list riding a second time on a
// MEMBERSHIP-CHANGE step only; the fast path is a SAME with zero id words,
// exactly like the reduce's.
//
// WHAT IS CHECKED ON ARRIVAL is only what cannot be true of a correct message:
// the id is a real leaf, the peer that sent it actually owns it, and it lies in
// MY producer region (so it is a leaf I could conceivably have injected). None
// of those three reconstructs the set; they bound it.
void RbdmkLeafTransport::scatter()
{
  round_prologue(false);
  const int C = (int) cl_.size();
  const RbdmkTreeGeom &G = *s_->geom();
  const int lv = G.near_leaf_level();
  const long long nleaf = G.nnodes(lv);
  const int ns = (int) red_send_.size();    // injection send peers -> my SOURCES here
  const int nr = (int) red_recv_.size();    // injection recv peers -> my DESTINATIONS
  const int selfsend = s_->send_slot_of_cart(s_->mycart());
  const int selfrecv = s_->recv_slot_of_cart(s_->mycart());

  RbdmkTreePhase &ph = scatter_;
  const double t_start = MPI_Wtime();
#ifdef RBDMK_TREE_ALLOC_AUDIT
  const long long cap_before = layout_capacity();
#endif
  const long long rebuilds_before = layout_rebuilds;
  for (int q = 0; q < C; ++q) cl_[(size_t) q]->leaf_scatter_begin();

  // ---- D10/§19 ratio census: scatter's consumer-set fan-out (LOCAL half) --
  // #(leaf,consumer rank)/#(leaf,consumer node), from the reduce mirror
  // (red_recv_) -- the CONSUMER set is a per-STEP quantity (D11/§19 notes
  // this explicitly), so unlike lateral's build-time ratio (RbdmkTreeComm::
  // init()), this one can only be measured on an actual step, and is
  // measured ONCE, on the first stats-enabled scatter() after an epoch
  // rebuild. ONLY the local counts are computed here -- NO MPI collective:
  // check_leaf_collectives.py's structural gate asserts scatter()'s body
  // contains none, and a stats-only exception would still be a textual
  // collective in that body. The Allreduce + print are deferred to
  // report_scatter_fanout(), called from RBDMK::tree_stats_report() (never
  // per-step).
  if (stats_on_ && nm_ && !ratio_reported_) {
    long long pairs_rank = 0;
    std::set<std::pair<long long, int>> pairs_node;
    // §3: the consumer-sharing histogram, per leaf -- 1 rank / >1 rank same
    // node / >1 node. Built from the SAME per-edge walk, grouped by leaf id.
    std::map<long long, std::set<int>> ranks_of_leaf, nodes_of_leaf;
    for (int k = 0; k < nr; ++k) {
      if (k == selfrecv) continue;
      const RbdmkLeafEdge &R = red_recv_[(size_t) k];
      const int peer = s_->recv_peers()[(size_t) k].rank;
      const int node = nm_->node_of(peer);
      for (long long id : R.ids) {
        ++pairs_rank;
        pairs_node.insert(std::make_pair(id, node));
        ranks_of_leaf[id].insert(peer);
        nodes_of_leaf[id].insert(node);
      }
    }
    long long hist1 = 0, hist_multi_same_node = 0, hist_multi_node = 0;
    for (const auto &kv : ranks_of_leaf) {
      const long long id = kv.first;
      const size_t nr_ranks = kv.second.size();
      const size_t nr_nodes = nodes_of_leaf[id].size();
      if (nr_ranks <= 1) ++hist1;
      else if (nr_nodes <= 1) ++hist_multi_same_node;
      else ++hist_multi_node;
    }
    ratio_pairs_rank_ = pairs_rank;
    ratio_pairs_node_ = (long long) pairs_node.size();
    ratio_hist1_ = hist1;
    ratio_hist_msn_ = hist_multi_same_node;
    ratio_hist_mn_ = hist_multi_node;
    ratio_pending_ = true;
    ratio_reported_ = true;
  }

#ifdef RBDMK_RED_DOWN_STALE_MIRROR
  // RED: scatter along the PREVIOUS step's delivered lists instead of this
  // step's. The swap also stashes this step's, so step n uses step n-1's --
  // exactly what "skip the per-step reset" would produce.
  for (int k = 0; k < nr; ++k) {
    red_recv_[(size_t) k].ids.swap(red_prev_mirror_[(size_t) k]);
    std::swap(red_recv_[(size_t) k].nblocks, red_prev_n_[(size_t) k]);
  }
#endif

  // ---- post the receives: epoch-static bounds, nothing to compute ----------
  double t0 = MPI_Wtime();
  // D14 [Task 2]: first_post_ns, at the start of this phase's FIRST posting
  // loop this step -- scatter()'s existing t_post is unconditional (predates
  // D11's stats_on_ gating convention), so this follows suit rather than
  // introducing a new branch where none existed.
  if (stats_on_ && calib_) ph.first_post_ns = rbdmk_calibrated_ns(t0, *calib_);
  int nrq = 0;
  // ---- D4 step 1 (node mode): OPEN THE PHASE, THEN PREPOST EVERYTHING ------
  // begin() asserts the relay drained the previous phase and preposts every
  // epoch-registered G/T/D receive; the direct SAME-NODE bypass receives are
  // posted immediately below, inside the same window and before this rank
  // blocks on anything -- D4's bypass-ordering rule [R5-fix]. They travel on
  // the phase's EXISTING tag (TAG_SC_VAL) on the universe communicator, which
  // cannot cross-match relay traffic (the relay's contexts are dups).
  if (sc_node_) {
    relay_->begin(kScatterPhaseId);
    for (size_t j = 0; j < (size_t) ns; ++j) nd_nbytes_[j] = -1;
    for (size_t j = 0; j < (size_t) ns; ++j) {
      nd_blk_ptr_[j].clear();
      nd_blk_key_[j].clear();
    }
    nd_dsend_.clear();
    nd_drecv_.clear();
  }
#ifdef RBDMK_TREE_PERSISTENT
  // O4 [experiment, §10]: same reasoning as reduce()'s receive post -- the
  // scatter phase's persistent requests were built at the last init() against
  // sc_rbuf_ at their final addresses and bounds.
  rreq_ = rpersist_sc_;
  nrq = (int) rreq_.size();
  for (int i = 0; i < nrq; ++i) rslot_[(size_t) i] = rslot_sc_[(size_t) i];
  if (nrq > 0) MPI_Startall(nrq, rreq_.data());
#else
  rreq_.clear();
  for (int j = 0; j < ns; ++j) {
    if (j == selfsend) continue;
    // NODE MODE: this source's envelope arrives through the relay, not on the
    // wire, so no receive is posted for it -- and none is owed, because the
    // owner will not send one. The two ends classify the edge from the same
    // global node map (D2), so they cannot disagree about which carrier it uses.
    if (sc_node_ && sc_recv_relay_[(size_t) j]) continue;
    RbdmkLeafEdge &E = sc_recv_[(size_t) j];
    MPI_Request r;    // bound_bytes was int-checked at the epoch rebuild
    MPI_Irecv(sc_rbuf_[(size_t) j].data(), (int) E.bound_bytes, MPI_BYTE,
              s_->send_peers()[(size_t) j].rank, TAG_SC_VAL, s_->comm(), &r);
    if (sc_node_) {
      // The bypass keeps its own request/status arrays [CF-2] so
      // live_direct_requests() can answer for the bypass alone.
      nd_drecv_.push_back(r);
      nd_drecv_slot_[nd_drecv_.size() - 1] = j;
    } else {
      rreq_.push_back(r);
      rslot_[(size_t) nrq++] = j;
    }
  }
#endif
  ph.t_post += MPI_Wtime() - t0;    // pure posting

  // ---- pack: every channel's J for every leaf this edge delivered ----------
  t0 = MPI_Wtime();
  for (int k = 0; k < nr; ++k) {
    const RbdmkLeafEdge &R = red_recv_[(size_t) k];
    RbdmkLeafEdge &E = sc_send_[(size_t) k];
    int cnt = R.nblocks;
#ifdef RBDMK_RED_SC_OMIT_CONSUMER
    // RED-C: the reduction stays correct but the LAST consumer entry on each
    // edge is dropped from the scatter. That rank contributed charge and never
    // gets its field back.
    if (cnt > 0) --cnt;
#endif
    // Does the owner's record still match this edge's cached scatter layout?
    bool same = E.valid && (int) E.ids.size() == cnt;
    if (same)
      for (int m = 0; m < cnt; ++m)
        if (E.ids[(size_t) m] != R.ids[(size_t) m]) {
          same = false;
          break;
        }
    if (cnt == 0) {
      E.op = RBDMK_LEAF_EMPTY;
      E.nblocks = 0;
      ++E.empties;
    } else if (same) {
      E.op = RBDMK_LEAF_SAME;
      E.nblocks = cnt;
      ++E.sames;
    } else {
      const double tr0 = MPI_Wtime();
      if ((long long) cnt > E.bound_leaves)
        die("scatter_leaves: the delivered list exceeds this edge's epoch bound");
      E.ids.assign(R.ids.begin(), R.ids.begin() + cnt);
      E.valid = true;
      E.op = RBDMK_LEAF_NEW;
      E.nblocks = cnt;
      ++E.news;
      ++layout_rebuilds;
      t_rebuild += MPI_Wtime() - tr0;
    }
    // FILL THE ENVELOPE -- BUT NOT THE SELF ONE.
    //
    // The self edge runs the state machine above (its opcode and block count are
    // what the self-delivery block below mirrors), and it stores its header for
    // uniformity, but its BUFFER is never sent (the send loop skips selfrecv)
    // and never read (the self unpack copies straight out of the owner's J).
    // Packing it is pure waste, and not a small one: at np=32 frozen every leaf
    // is self-owned, so this was ~93 kB/rank/step of memcpy into a buffer
    // nothing reads -- on a phase whose entire remote traffic is 4-byte EMPTY
    // envelopes. The per-block ownership check is not lost: a self leaf is
    // validated in the unpack, where `owner != mycart` is fatal.
    // NODE MODE adds one more edge class that must not be packed here: an
    // off-node consumer's payload goes into the relay as per-node DEDUPLICATED
    // fused blocks (scatter_node_stage(), below), so packing its envelope would
    // be the same waste as packing the self edge -- and a bigger one, since it
    // is exactly the payload the deduplication exists to send once.
    if (k != selfrecv && !(sc_node_ && sc_send_relay_[(size_t) k])) {
      char *env = reinterpret_cast<char *>(sc_sbuf_[(size_t) k].data());
      for (int m = 0; m < E.nblocks; ++m) {
        const long long id = E.ids[(size_t) m];
        int c[3];
        s_->leaf_coords(id, c);
        for (int q = 0; q < C; ++q)
          std::memcpy(env + pack_offset(q, E.nblocks) + (long long) m * blk_[q],
                      cl_[(size_t) q]->leaf_scatter_src(c), (size_t) blk_[q]);
      }
      if (E.op == RBDMK_LEAF_NEW)
        std::memcpy(env + (long long) sizeof(RbdmkLeafHdr) + (long long) E.nblocks * blk_total_,
                    E.ids.data(), (size_t) E.nblocks * sizeof(long long));
    }
#ifdef RBDMK_RED_DISCOVERY_SAME
    // The DISCOVERY control, scatter side. Self is exempt for the same reason the
    // reduce side exempts it (see the matching block there), and the reason is
    // sharper here: the self edge is mirrored a few lines below, BEFORE any wire
    // envelope is decoded, and its own guard has a DIFFERENT message ("SAME on
    // the self edge while it is still in DISCOVERY"). Without the exemption a
    // self edge that reaches this line first aborts the job on the local mirror,
    // the wire-side receiver -- the one that could otherwise unpack against the
    // previous epoch's layout, and the one this control exists to provoke -- is
    // never reached, and the run dies with a signature the RED does not accept.
    if (k != selfrecv && E.op == RBDMK_LEAF_NEW && E.news == 1) E.op = RBDMK_LEAF_SAME;
#endif
    RbdmkLeafHdr *h = reinterpret_cast<RbdmkLeafHdr *>(sc_sbuf_[(size_t) k].data());
    h->op = E.op;
    h->n = (E.op == RBDMK_LEAF_NEW) ? E.nblocks : 0;
  }
  ph.t_pack = MPI_Wtime() - t0;

  // ---- post the sends ------------------------------------------------------
  t0 = MPI_Wtime();
  req_.clear();
  for (int k = 0; k < nr; ++k) {
    if (k == selfrecv) continue;
    // NODE MODE: staged into the relay below, not sent here. The per-edge
    // opcode/id/layout state machine above already ran for it -- that is the
    // logical protocol and it is mode-independent; only the carrier differs.
    //
    // WIRE ACCOUNTING IS PHYSICAL, PER PHASE, AND STAYS THAT WAY. The scatter
    // phase's msgs/bytes/ctl/data/locality columns count what THIS phase put on
    // the wire, which in node mode is the same-node bypass only; the relay's own
    // G/T/D phases (RbdmkNodeRelay::phase(), printed by
    // rbdmk_tree_report_relay_stages()) count the gather/trunk/distribute
    // traffic that replaced the rest. Counting the un-sent logical envelopes
    // here as well would double-count every byte in the SECTION15 aggregate and
    // break ctl+data==bytes; the LOGICAL stream stays readable in the per-edge
    // empties/news/sames counters, which are incremented in the pack loop above
    // for every edge regardless of carrier.
    if (sc_node_ && sc_send_relay_[(size_t) k]) continue;
    RbdmkLeafEdge &E = sc_send_[(size_t) k];
    const long long nid = (E.op == RBDMK_LEAF_NEW) ? E.nblocks : 0;
    const long long len = env_wire_bytes(E.op, E.nblocks, nid);
    if (len > E.bound_bytes) die("scatter_leaves: envelope exceeds this edge's epoch byte bound");
    MPI_Request r;
    MPI_Isend(sc_sbuf_[(size_t) k].data(), (int) len, MPI_BYTE,
              s_->recv_peers()[(size_t) k].rank, TAG_SC_VAL, s_->comm(), &r);
    // In node mode this is a same-node BYPASS send: same bytes, same tag, same
    // buffer as ever, kept in the bypass's own request array so [CF-2] can
    // assert the phase window drained it.
    if (sc_node_) nd_dsend_.push_back(r);
    else req_.push_back(r);
    ++ph.msgs;
    ph.bytes += len;
    ph.ctl_bytes += len - (long long) E.nblocks * blk_total_;
    ph.data_bytes += (long long) E.nblocks * blk_total_;
    for (int q = 0; q < C; ++q) cdata_[(size_t) q] += (long long) E.nblocks * blk_[q];
    ph.id_words += nid;
    if (E.op == RBDMK_LEAF_EMPTY) {
      ++ph.ctl_msgs;
      ++ph.empties;
    } else {
      ++ph.data_msgs;
      if (E.op == RBDMK_LEAF_NEW) ++ph.news;
      else ++ph.sames;
    }
    classify_send(ph, nm_, s_->myrank(), s_->recv_peers()[(size_t) k].rank, len, stats_on_, true,
                  mat_);
  }
  ph.t_post += MPI_Wtime() - t0;    // pure posting: the bypass sends, nothing else

  // ---- D4 steps 2-5 (node mode): stage, flush, deliver ---------------------
  // Posted AFTER the direct bypass sends above, exactly as D4 step 2 orders it
  // (bypass sends and relay G sends are both posted before this rank blocks on
  // anything). deliver()'s callbacks rebuild each off-node source's envelope
  // byte-for-byte into sc_rbuf_ and record its wire length in nd_nbytes_, which
  // the shared decode below then reads instead of MPI_Get_count.
  if (sc_node_) {
    // THE SPAN IS SPLIT, NOT FOLDED [review fix 1a -- Task 5's convention,
    // retrofitted here]. Task 4 charged staging + flush + deliver entirely to
    // t_pack. That keeps the six timers disjoint (which is what makes the §17 t_ms
    // column addable) but it empties t_wait on the very phase whose diagnosis is
    // about waiting: the Task 2 mechanism verdict is written in t_wait, and a mode
    // that moves all of its blocking into t_pack cannot be compared against the
    // direct arm column-for-column. So the ONE rule now (stated once, in
    // RbdmkTreePhase's header, and cited by both carriers):
    //   staging/serialization -> t_pack;  prepost -> t_post;
    //   flush/deliver/finish  -> t_wait   (that is where the relay blocks).
    // The relay's own phases still carry the finer pack/forward/deliver split
    // (§19), so nothing is lost by not re-splitting further here.
    const double tn0 = MPI_Wtime();
    scatter_node_stage();
    ph.t_pack += MPI_Wtime() - tn0;
    const double tw0 = MPI_Wtime();
    relay_->flush();
    relay_->deliver(
        [this](int src, const void *d, size_t n, const long long *refs, int nrefs) {
          scatter_node_section(src, d, n, refs, nrefs);
        },
        [this](int src, long long key, const void *d, size_t n) {
          scatter_node_block(src, key, d, n);
        });
    // deliver()'s CALLBACKS (the envelope rebuild) are inside this window too, and
    // that is deliberate rather than sloppy: they are unpack work, but they run
    // interleaved with the completion of the Stage-D receives and cannot be timed
    // apart without a timer call per packet on the step path. The relay's own
    // Stage-D t_unpack (§19) is where that cost is separated; here it is part of
    // the span the phase spent inside the relay. Documented so the next reader does
    // not "fix" it into t_unpack and silently change what the column means.
    ph.t_wait += MPI_Wtime() - tw0;
  }

  // ---- self-delivery: mirror the sender's decision, no wire ----------------
  if (selfsend >= 0) {
    if (selfrecv < 0)
      die("scatter_leaves: self is a peer in one direction only -- the send/recv predicate is "
          "not the same expression on both sides");
    const RbdmkLeafEdge &SE = sc_send_[(size_t) selfrecv];
    RbdmkLeafEdge &RE = sc_recv_[(size_t) selfsend];
    RE.op = SE.op;
    RE.nblocks = SE.nblocks;
    if (SE.op == RBDMK_LEAF_NEW) {
      RE.ids.assign(SE.ids.begin(), SE.ids.end());
      RE.valid = true;
      ++RE.news;
    } else if (SE.op == RBDMK_LEAF_SAME) {
      if (!RE.valid) die("scatter_leaves: SAME on the self edge while it is still in DISCOVERY");
      ++RE.sames;
    } else {
      ++RE.empties;
    }
  }

  // ---- wait, decode, and check the mirror invariant ------------------------
  t0 = MPI_Wtime();
  if (!rreq_.empty()) MPI_Waitall((int) rreq_.size(), rreq_.data(), rstat_.data());
  // NODE MODE: the same-node bypass receives of THIS phase, drained inside the
  // phase window [D4 bypass ordering]. Their statuses live in the bypass's own
  // arrays so the decode below can read a byte count for them the same way.
  if (sc_node_ && !nd_drecv_.empty())
    MPI_Waitall((int) nd_drecv_.size(), nd_drecv_.data(), nd_drecv_stat_.data());
  ph.t_wait += MPI_Wtime() - t0;
  // D14: last_complete_ns so far -- overwritten below if the second Waitall
  // (this phase's own outbound sends) completes later, which it always does.
  if (stats_on_ && calib_) ph.last_complete_ns = rbdmk_calibrated_ns(MPI_Wtime(), *calib_);

  t0 = MPI_Wtime();
  // THE DECODE, LIFTED INTO A LAMBDA AND OTHERWISE UNTOUCHED. It is called from
  // three places now -- the direct wire slots, the node-mode bypass slots, and
  // the node-mode relay slots -- because the whole point of rebuilding the
  // envelope byte-for-byte is that ONE decoder serves every carrier. Every
  // guard inside it (the DISCOVERY violation, the NEW block-count bound, the
  // sender-length disagreement) therefore stays live in node mode, which is
  // what the RED matrix re-runs under `tree_scatter node` to prove [C18].
  // `on_wire` is FALSE for a relay-delivered slot [departure (b), receive side].
  // THE FIRST VERSION OF THIS GOT IT WRONG AND THE COST WAS AN ABORT, so it is
  // spelled out: the send loop above skips every physical counter for a
  // relay-carried edge (it `continue`s before ph.msgs/bytes/ctl/data/cdata_/
  // classify_send), and the receive side has to skip the SAME set for the same
  // slots or the two halves stop describing the same traffic. They did: with the
  // receive side counting relay slots physically, scatter msgs/msgs_recv came
  // out 4/12 on one rank, the world sums no longer matched, and
  // rbdmk_tree_report_node_matrix()'s [C22] send==recv conservation gate
  // MPI_Aborted the run under RBDMK_TREE_STATS_VERBOSE -- which tree_diag.sbatch
  // ships, so the first node-mode verbose campaign cell would have died at run
  // end. The LOGICAL half (the opcode stream, the layout state, the delivered
  // blocks) is counted for every slot regardless of carrier, exactly as the
  // per-edge empties/news/sames are on the send side.
  auto decode = [&](int j, int nbytes, bool on_wire) {
    RbdmkLeafEdge &E = sc_recv_[(size_t) j];
    const RbdmkLeafHdr *h = reinterpret_cast<const RbdmkLeafHdr *>(sc_rbuf_[(size_t) j].data());
    long long nid = 0;
    if (h->op == RBDMK_LEAF_EMPTY) {
      E.nblocks = 0;
      ++E.empties;
    } else if (h->op == RBDMK_LEAF_SAME) {
      if (!E.valid) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "scatter_leaves: DISCOVERY VIOLATION -- rank %d sent SAME on an edge with no "
                      "agreed layout in epoch %lld. The first envelope of an epoch must be NEW or "
                      "EMPTY.",
                      s_->send_peers()[(size_t) j].rank, sched_epoch_);
        die(msg);
      }
      E.nblocks = (int) E.ids.size();
      ++E.sames;
    } else if (h->op == RBDMK_LEAF_NEW) {
      if (h->n <= 0 || (long long) h->n > E.bound_leaves)
        die("scatter_leaves: NEW envelope declares a block count outside this edge's epoch bound");
      nid = h->n;
      E.nblocks = h->n;
      const long long *ids = reinterpret_cast<const long long *>(
          reinterpret_cast<const char *>(sc_rbuf_[(size_t) j].data()) +
          (long long) sizeof(RbdmkLeafHdr) + (long long) E.nblocks * blk_total_);
      E.ids.assign(ids, ids + E.nblocks);
      E.valid = true;
      ++E.news;
      ++layout_rebuilds;
    } else {
      die("scatter_leaves: unknown envelope opcode");
    }
    const long long want = env_wire_bytes(h->op, E.nblocks, nid);
    if ((long long) nbytes != want) {
      char msg[256];
      std::snprintf(msg, sizeof(msg),
                    "scatter_leaves: rank %d sent a %d-byte envelope but opcode 0x%X with %d "
                    "blocks requires %lld -- the two ends disagree about the cached layout",
                    s_->send_peers()[(size_t) j].rank, nbytes, h->op, E.nblocks, want);
      die(msg);
    }
    // ---- PHYSICAL: only what actually crossed the wire in THIS phase -----
    //
    // THE OPCODE COUNTERS (empties_recv/news_recv/sames_recv) ARE IN HERE, i.e.
    // physical, and that is a DELIBERATE DEPARTURE from the review's wording
    // ("keeping the logical empties/news/sames_recv"), for one reason: this
    // struct's own header promises that "the _recv twins are the same quantities
    // counted on arrival, so the conservation check (sum sent == sum received)
    // extends to EVERY ONE OF THEM". Their send-side twins skip relay edges, so
    // leaving these three logical would break that documented invariant and
    // plant exactly the mixed-units counter this fix exists to remove.
    //
    // The LOGICAL opcode stream is not lost -- it is kept where the send side
    // keeps it, PER EDGE: E.empties/E.news/E.sames, incremented in the opcode
    // dispatch above for every slot regardless of carrier (and, on the send
    // side, in the pack loop for every edge regardless of carrier). Anything
    // asking "what did the protocol decide on this edge" reads those; anything
    // asking "what crossed the wire in this phase" reads the phase columns.
    if (!on_wire) return;
    if (h->op == RBDMK_LEAF_EMPTY) ++ph.empties_recv;
    else if (h->op == RBDMK_LEAF_NEW) ++ph.news_recv;
    else ++ph.sames_recv;
    ++ph.msgs_recv;
    ph.bytes_recv += nbytes;
    ph.ctl_bytes_recv += want - (long long) E.nblocks * blk_total_;
    ph.data_bytes_recv += (long long) E.nblocks * blk_total_;
    for (int q = 0; q < C; ++q) cdata_r_[(size_t) q] += (long long) E.nblocks * blk_[q];
    ph.id_words_recv += nid;
    classify_recv(ph, nm_, s_->myrank(), s_->send_peers()[(size_t) j].rank, nbytes, stats_on_,
                  mat_);
    if (h->op == RBDMK_LEAF_EMPTY) ++ph.ctl_msgs_recv;
    else ++ph.data_msgs_recv;
  };
  for (int i = 0; i < nrq; ++i) {
    int nbytes = 0;
    MPI_Get_count(&rstat_[(size_t) i], MPI_BYTE, &nbytes);
    decode(rslot_[(size_t) i], nbytes, /*on_wire=*/true);
  }
  if (sc_node_) {
    for (size_t i = 0; i < nd_drecv_.size(); ++i) {
      int nbytes = 0;
      MPI_Get_count(&nd_drecv_stat_[i], MPI_BYTE, &nbytes);
      decode(nd_drecv_slot_[i], nbytes, /*on_wire=*/true);    // the same-node bypass IS the wire
    }
    // The relay slots. Every registered in-edge owes exactly one section per
    // phase (the leaf protocol's one-envelope-per-edge rule, carried through
    // D4's one-packet-per-edge rule), so a slot still at -1 here means a
    // delivered packet was missing a section this rank was owed -- the relay's
    // own section-count gate covers the deputy's side of that, and this covers
    // the consumer's.
    for (int j = 0; j < ns; ++j) {
      if (!sc_recv_relay_[(size_t) j]) continue;
      if (nd_nbytes_[(size_t) j] < 0)
        die("scatter node: no envelope was delivered for an off-node scatter source this phase -- "
            "every registered edge owes exactly one envelope per phase");
      decode(j, (int) nd_nbytes_[(size_t) j], /*on_wire=*/false);    // relay-carried
    }
  }

  // Section 6 CONSUMERS == PRODUCERS, the value half. The structural half is
  // free (the scatter has no index but the reduce's edge slots); this is the
  // assertion that the SETS agree too, on the producer side where the two lists
  // are derived independently -- red_send_[j] from my own atoms, sc_recv_[j]
  // from what the owner sent back. Gated because it is O(cached) per edge per
  // step and section 9 wants the fast path empty; the gates build with it on.
#ifdef RBDMK_TREE_MIRROR_GATE
  for (int j = 0; j < ns; ++j) {
    const RbdmkLeafEdge &P = red_send_[(size_t) j];
    const RbdmkLeafEdge &Cc = sc_recv_[(size_t) j];
    bool ok = (P.nblocks == Cc.nblocks);
    for (int m = 0; ok && m < Cc.nblocks; ++m)
      ok = (m < (int) P.ids.size() && P.ids[(size_t) m] == Cc.ids[(size_t) m]);
    if (!ok) {
      char msg[256];
      std::snprintf(msg, sizeof(msg),
                    "scatter_leaves: MIRROR BROKEN on the edge to rank %d -- I produced %d leaves "
                    "and was scattered %d back",
                    s_->send_peers()[(size_t) j].rank, P.nblocks, Cc.nblocks);
      die(msg);
    }
  }
#endif

  // ---- unpack into every channel's caller-supplied leaf field --------------
  long long total = 0;
  for (int j = 0; j < ns; ++j) {
    const RbdmkLeafEdge &E = sc_recv_[(size_t) j];
    const bool self = (j == selfsend);
    const int cnt = E.nblocks;
    const long long *ids = E.ids.data();
    const char *env =
        self ? nullptr : reinterpret_cast<const char *>(sc_rbuf_[(size_t) j].data());
    for (int m = 0; m < cnt; ++m) {
      const long long id = ids[m];
      if (id < 0 || id >= nleaf) die("scatter_leaves: received a leaf id outside the grid");
      int c[3];
      s_->leaf_coords(id, c);
      const int owner = G.node_owner_cart(lv, c[0], c[1], c[2]);
      const int want = self ? s_->mycart() : s_->send_peers()[(size_t) j].cart;
      if (owner != want || !s_->in_my_producer_region(c[0], c[1], c[2])) {
        char msg[320];
        std::snprintf(msg, sizeof(msg),
                      "scatter_leaves: rank %d scattered me leaf %lld (cell %d,%d,%d), which is "
                      "owned by cart %d (expected %d) or is outside my producer region -- the two "
                      "sides derived different schedules",
                      self ? s_->myrank() : s_->send_peers()[(size_t) j].rank, id, c[0], c[1], c[2],
                      owner, want);
        die(msg);
      }
      for (int q = 0; q < C; ++q) {
        const void *src = self ? cl_[(size_t) q]->leaf_scatter_src(c)
                               : (const void *) (env + payload_offset(q, cnt) +
                                                 (long long) m * blk_[q]);
        cl_[(size_t) q]->leaf_scatter_store(id, c, src);
      }
      ++total;
    }
  }
  ph.t_unpack = MPI_Wtime() - t0;

  t0 = MPI_Wtime();
  if (!req_.empty()) MPI_Waitall((int) req_.size(), req_.data(), MPI_STATUSES_IGNORE);
  if (sc_node_) {
    // ---- D4 step 6: CLOSE THE PHASE -------------------------------------
    // The bypass sends first (they are this phase's, on the phase's own tag),
    // then the relay's own drain, then [CF-2]: the relay can assert its own
    // requests are gone but has never seen the bypass traffic, so the caller
    // owes the matching assertion. Without it the bypass is the one part of
    // D4's deadlock argument resting on a convention rather than on a check.
#ifdef RBDMK_RED_NODE_NODRAIN
    // [Task 4 review, item 5] CF-2's fail-first: SKIP the bypass send drain.
    // D4's bypass ordering makes the same-node traffic part of the SAME phase,
    // and the relay cannot enforce that -- it never sees this traffic. So the
    // caller's own live-direct-request assert below is the only thing standing
    // between a leaked bypass request and the next phase's epoch-static receive
    // matching, and this is what proves the assert is not decorative.
    std::fprintf(stderr, "RBDMK RED-NODE-NODRAIN: skipping the %zu bypass send wait(s)\n",
                 nd_dsend_.size());
#else
    if (!nd_dsend_.empty())
      MPI_Waitall((int) nd_dsend_.size(), nd_dsend_.data(), MPI_STATUSES_IGNORE);
#endif
    relay_->finish();
    // Checked on the LIVE arrays, before they are recycled: the next phase's
    // begin() is what clears them, so a wait this function forgot to make is
    // still visible here as a non-null request rather than erased by a clear().
    if (live_direct_requests() != 0)
      die("scatter node: the same-node DIRECT BYPASS left live MPI request(s) at the end of the "
          "relay phase -- D4's bypass ordering makes the bypass part of the SAME phase, and its "
          "sends/receives must be drained by the same finish() window [CF-2]");
    if (relay_->live_requests() != 0)
      die("scatter node: the relay left live MPI request(s) after finish()");
  }
  ph.t_wait += MPI_Wtime() - t0;
  if (stats_on_ && calib_) ph.last_complete_ns = rbdmk_calibrated_ns(MPI_Wtime(), *calib_);

  // ---- statistics: measured counts, not estimates --------------------------
  ph.nodes = total;
  for (int k = 0; k < nr; ++k) {
    if (k != selfrecv) ph.max_fanout = std::max(ph.max_fanout, sc_send_[(size_t) k].nblocks);
    cached_leaves += (long long) sc_send_[(size_t) k].ids.size();
    active_leaves += sc_send_[(size_t) k].nblocks;
  }
  for (int j = 0; j < ns; ++j) {
    ph.max_fanin = std::max(ph.max_fanin, sc_recv_[(size_t) j].nblocks);
    cached_leaves += (long long) sc_recv_[(size_t) j].ids.size();
    active_leaves += sc_recv_[(size_t) j].nblocks;
  }
  {
    // `peers` is a WIRE quantity (see the NOTE print_reduced() emits: it
    // excludes self-delivery, which is a local copy). Node mode's relay edges
    // are not wire peers OF THIS PHASE either -- their traffic is on the
    // relay's own stages -- so they are excluded here for the same reason and
    // by the same rule, which keeps every column of this phase physical (see
    // the wire-accounting note at the send loop above).
    std::vector<char> seen((size_t) s_->ncart(), 0);
    for (int k = 0; k < nr; ++k)
      if (k != selfrecv && !(sc_node_ && sc_send_relay_[(size_t) k]) &&
          sc_send_[(size_t) k].nblocks > 0)
        seen[(size_t) s_->recv_peers()[(size_t) k].cart] = 1;
    for (int j = 0; j < ns; ++j)
      if (j != selfsend && !(sc_node_ && sc_recv_relay_[(size_t) j]) &&
          sc_recv_[(size_t) j].nblocks > 0)
        seen[(size_t) s_->send_peers()[(size_t) j].cart] = 1;
    int np = 0;
    for (char v : seen) np += v ? 1 : 0;
    ph.peers = np;
  }
  if (layout_rebuilds > rebuilds_before) {
    rebuild_count += layout_rebuilds - rebuilds_before;
    if (rebuilds_before == 0) ++rebuild_steps;
  }
#ifdef RBDMK_TREE_ALLOC_AUDIT
  if (layout_rebuilds == 0 && layout_capacity() != cap_before)
    die("scatter_leaves: FAST-PATH ALLOCATION -- an unchanged-membership step changed a layout or "
        "envelope buffer capacity");
#endif
  ph.t_local = slice_local(t_start, ph);
  // ---- THE TIMER PARTITION, ASSERTED [Task 4 review, item 10] --------------
  // The six timers are disjoint slices of the stage, which is what makes §17's
  // t_ms column addable; slice_local() returns the RESIDUAL and deliberately
  // does not clamp, so a double-charged sub-timer shows up as a negative
  // t_local. That is how commit efe78f1's bug (the relay span charged to both
  // t_pack and t_post) was found -- by reading a stats table, not by a gate. It
  // is a gate now, in BOTH modes: mirrors test_treedown.cpp's own residual
  // assert for the tree-interior phases, and costs one comparison per step.
  // Guarded by stats_on_ because with stats off t_post/t_test are not populated
  // at every site and the residual is not a meaningful partition.
  if (stats_on_ && ph.t_local < 0.0) {
    char msg[512];
    std::snprintf(msg, sizeof(msg),
                  "scatter_leaves: TIMER PARTITION BROKEN -- t_local residual is %.6f ms (< 0), so "
                  "some span was charged to two of the six disjoint timers "
                  "(local/pack/post/wait/test/unpack = %.6f/%.6f/%.6f/%.6f/%.6f/%.6f ms). The §17 "
                  "t_ms column is a sum of these and would be silently short.",
                  1e3 * ph.t_local, 1e3 * ph.t_local, 1e3 * ph.t_pack, 1e3 * ph.t_post,
                  1e3 * ph.t_wait, 1e3 * ph.t_test, 1e3 * ph.t_unpack);
    die(msg);
  }
  for (int q = 0; q < C; ++q) cl_[(size_t) q]->leaf_round_done(*this, q, false);
}

// D10/§19: the COLLECTIVE half of scatter()'s consumer-fan-out census (see
// ratio_pending_'s doc on why the Allreduce cannot live in scatter() itself).
// A no-op when nothing is pending, so every caller -- stats on or off, this
// epoch's first scatter() reached or not -- can call it unconditionally from
// a non-per-step point (RBDMK::tree_stats_report()) with no branch of its
// own to get right. NOT collective when it returns early: every rank must
// still agree on whether to enter the Allreduce, which holds here because
// ratio_pending_ is set by a run-wide-identical predicate (stats_on_ and
// nm_ are wired identically on every rank, and the epoch transition that
// resets ratio_reported_ is collective).
void RbdmkLeafTransport::report_scatter_fanout()
{
  if (!ratio_pending_) return;
  long long g[5] = {ratio_pairs_rank_, ratio_pairs_node_, ratio_hist1_, ratio_hist_msn_,
                    ratio_hist_mn_};
  long long gs[5] = {0, 0, 0, 0, 0};
  MPI_Allreduce(g, gs, 5, MPI_LONG_LONG, MPI_SUM, s_->comm());
  if (s_->myrank() == 0) {
    // The run's own stream, not bare stdout -- see the identical note in
    // report_lateral_fanout() [Task 4 review FIX 3].
    FILE *out = fp_ ? fp_ : stdout;
    std::fprintf(out,
                 "RBDMK TREE STATS section19 scatter fan-out (epoch %lld, measured on the "
                 "first stats step after rebuild): #(leaf,consumer rank)=%lld  "
                 "#(leaf,consumer node)=%lld  ratio=%.3f   consumer-sharing hist: 1 rank=%lld  "
                 ">1 rank same node=%lld  >1 node=%lld\n",
                 sched_epoch_, gs[0], gs[1], gs[1] > 0 ? (double) gs[0] / (double) gs[1] : 0.0,
                 gs[2], gs[3], gs[4]);
    std::fflush(out);
  }
  ratio_pending_ = false;
}

template <class T> void RbdmkTreeComm<T>::scatter_leaves(RbdmkLeafField<T> &incoming)
{
  if (fused_)
    die("scatter_leaves: this channel shares a FUSED leaf transport with another channel -- one "
        "packet carries both payloads, so the round cannot be driven from one channel. Call "
        "set_scatter_output() on every channel and then transport()->scatter().");
  if ((int) J_.size() != nlev_)
    die("scatter_leaves: the schedule was rebuilt after init() -- every peer-indexed buffer here "
        "is stale; re-init the channel after a set_excursion() that returned true");
  set_scatter_output(incoming);
  tr_->scatter();
}

template class RbdmkTreeComm<float>;
template class RbdmkTreeComm<double>;

}    // namespace LAMMPS_NS
