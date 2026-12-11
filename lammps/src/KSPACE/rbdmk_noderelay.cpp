#include "rbdmk_noderelay.h"

#include "rbdmk_nodemap.h"
#include "rbdmk_tree_comm.h"    // RbdmkTreePhase (stage stats) -- .cpp only, so the
                                // production consumer in that header can include
                                // rbdmk_noderelay.h without an include cycle.

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <map>
#ifdef RBDMK_RELAY_VALIDATE
#include <set>
#endif

// ---------------------------------------------------------------------------
// TEST-ONLY RED INJECTIONS (all compiled out of a normal build)
// ---------------------------------------------------------------------------
//   RBDMK_RED_NODE_DROP        one trunk send is suppressed -> the peer node's
//                              deputy never gets its (mandatory, epoch-static)
//                              trunk packet. The natural failure shape is a
//                              HANG, so this RED implies the watchdog below
//                              [C3]: the wait turns into an MPI_Testall poll
//                              with a wall deadline and then MPI_Abort.
//   RBDMK_RED_NODE_DISTRIBUTE  a deputy drops ONE section from one consumer's
//                              Stage-D packet while the packet header keeps the
//                              obligation count it computed during routing ->
//                              the consumer's section-count gate must fire.
//   RBDMK_RED_LOCALITY         the out-edge side derives a destination node
//                              with the forbidden `grank / ppn` shortcut
//                              instead of asking the NodeMap. Correct under an
//                              evenly-dividing BLOCK fake layout, WRONG under
//                              a strided one -> the two sides of the trunk
//                              graph disagree and D7's epoch signature /
//                              agreement check must fire.
// The watchdog is also enabled explicitly by the unit-test build
// (-DRBDMK_RELAY_WATCHDOG in run_tree_tests.sh's defs_for), so a protocol hang
// in ANY gate becomes a fast, named abort instead of a shell-level timeout.
#if defined(RBDMK_RED_NODE_DROP) || defined(RBDMK_RED_NODE_DISTRIBUTE) || \
    defined(RBDMK_RED_LOCALITY)
#ifndef RBDMK_RELAY_WATCHDOG
#define RBDMK_RELAY_WATCHDOG 1
#endif
#endif

namespace LAMMPS_NS {

// Stage stats, in the codebase's existing per-phase struct. Held behind a
// unique_ptr to an INCOMPLETE type in the header, which is what lets
// rbdmk_noderelay.h forward-declare RbdmkTreePhase instead of including
// rbdmk_tree_comm.h (see that header's note).
struct RbdmkRelayStats {
  RbdmkTreePhase g, t, d;
};

namespace {

// ---------------------------------------------------------------------------
// TAGS [D13/R2]. The relay adds NOTHING to the world tag space: Stage T runs
// on a dup of the universe communicator and Stages G/D on a dup of the node
// communicator, so both have their own PRIVATE tag context and cannot
// cross-match the direct path, the legacy halo, or each other.
//
// Within each context the tag is stage_base + phase_id, which is injective in
// phase_id by construction (the ranges below are disjoint and each is
// kRelayMaxPhases wide), so a slow phase cannot cross-match the next one --
// the D4 phase-identity requirement.
// ---------------------------------------------------------------------------
const int kRelayMaxPhases = 256;
// The largest phase id the plan can ask for is 2*L_max+1 (lateral =
// channel*L_max + level over two channels, plus the reserved fused-scatter
// id). L_max is bounded by the tree-comm tag chain's own depth bound
// (TAG_UP_MAX == 0x40 == 64 levels), so 2*64+1 = 129 is the real ceiling.
const int kRelayMaxTreeLevels = 64;
static_assert(kRelayMaxPhases >= 2 * kRelayMaxTreeLevels + 1,
              "relay phase-tag range is narrower than the maximum phase count (2*L_max+1)");
// node-comm context: G then D, disjoint.
const int TAG_G = 0x0100;
const int TAG_D = TAG_G + kRelayMaxPhases;
static_assert(TAG_G + kRelayMaxPhases <= TAG_D, "relay G tag range overlaps the D range");
static_assert(TAG_D + kRelayMaxPhases <= 32767,
              "relay node-comm tag space exceeds the guaranteed MPI_TAG_UB");
// trunk context: T only.
const int TAG_T = 0x0100;
static_assert(TAG_T + kRelayMaxPhases <= 32767,
              "relay trunk tag space exceeds the guaranteed MPI_TAG_UB");

const long long MAGIC_G = 0x52424447LL;    // "RBDG"
const long long MAGIC_T = 0x52424454LL;    // "RBDT"
const long long MAGIC_D = 0x52424444LL;    // "RBDD"

// Fixed header widths, named once so the writers, the readers and the capacity
// arithmetic cannot drift apart.
const size_t GRP_HDR = 5;    // dst_node, src_grank, nblocks, nsections, words
const size_t GPK_HDR = 5;    // magic, phase, src_grank, ngroups, words
const size_t TPK_HDR = 6;    // magic, phase, src_node, dst_node, ngroups, words
const size_t DPK_HDR = 7;    // magic, phase, deputy, consumer, nblocks, nsections, words
const size_t SEC_HDR = 4;    // src_grank, dst_grank, nbytes, nrefs
const size_t BLK_HDR = 2;    // key, nbytes                 (group form)
const size_t DBLK_HDR = 3;   // src_grank, key, nbytes       (D-packet form)

inline size_t words_of(long long nbytes)
{
  return (size_t) ((nbytes + 7) / 8);
}

[[noreturn]] void relay_abort(const char *fmt, ...)
{
  int wr = -1;
  MPI_Comm_rank(MPI_COMM_WORLD, &wr);
  char buf[1400];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  std::fprintf(stderr, "RBDMK RELAY %s [world rank %d]\n", buf, wr);
  std::fflush(stderr);
  MPI_Abort(MPI_COMM_WORLD, 1);
  std::abort();
}

// Bounds-checked writer over an epoch-allocated buffer. Every capacity in this
// file is derived from the caller's registered bounds, so an overflow here is
// a BOUND VIOLATION by the caller (or a capacity-formula bug), never something
// to paper over by reallocating: it would mean the peer's preposted receive is
// too small too, which the wire cannot express.
class Wtr {
 public:
  Wtr(long long *p, size_t cap, const char *what) : p_(p), cap_(cap), what_(what) {}
  void w(long long v)
  {
    need(1);
    p_[n_++] = v;
  }
  void wb(const void *d, size_t nbytes)
  {
    const size_t nw = words_of((long long) nbytes);
    need(nw);
    if (nw) {
      p_[n_ + nw - 1] = 0;    // zero the tail so padding bytes are deterministic
      std::memcpy(p_ + n_, d, nbytes);
    }
    n_ += nw;
  }
  void ww(const long long *d, size_t nw)
  {
    need(nw);
    if (nw) std::memcpy(p_ + n_, d, nw * sizeof(long long));
    n_ += nw;
  }
  size_t n() const { return n_; }
  long long *slot(size_t i) { return p_ + i; }

 private:
  void need(size_t k)
  {
    if (n_ + k > cap_)
      relay_abort("CAPACITY FATAL [%s]: packet needs > %zu words (the epoch bound); a staged "
                  "phase exceeded the registered max_bytes/max_sections/max_refs of its edges",
                  what_, cap_);
  }
  long long *p_;
  size_t cap_, n_ = 0;
  const char *what_;
};

// Reader with the same discipline: every overrun is a protocol violation and
// names itself.
class Rdr {
 public:
  Rdr(const long long *p, size_t n, const char *what) : p_(p), n_(n), what_(what) {}
  long long r()
  {
    need(1);
    return p_[i_++];
  }
  const long long *rw(size_t nw)
  {
    need(nw);
    const long long *q = p_ + i_;
    i_ += nw;
    return q;
  }
  bool exhausted() const { return i_ >= n_; }
  size_t left() const { return n_ - i_; }
  size_t pos() const { return i_; }

 private:
  void need(size_t k)
  {
    if (i_ + k > n_)
      relay_abort("PACKET TRUNCATED FATAL [%s]: read past the declared %zu words", what_, n_);
  }
  const long long *p_;
  size_t n_, i_ = 0;
  const char *what_;
};

// A 64-bit mixer for the D7 epoch signature. Deliberately NOT
// RbdmkNodeMap::splitmix64: that one is macro-perturbable so a RED can fork
// two lane evaluators, and the signature must not inherit that knob.
inline std::uint64_t sigmix(std::uint64_t h, std::uint64_t v)
{
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 29;
  return h;
}

}    // namespace

// ---------------------------------------------------------------------------
// construction / teardown
// ---------------------------------------------------------------------------
RbdmkNodeRelay::RbdmkNodeRelay() : pstats_(new RbdmkRelayStats())
{
  const char *e = std::getenv("RBDMK_RELAY_WATCHDOG_S");
  if (e && e[0] != '\0') {
    const double v = std::atof(e);
    if (v > 0.0) watchdog_s_ = v;
  }
}

RbdmkNodeRelay::~RbdmkNodeRelay()
{
  // A destructor cannot make a collective call, so it cannot drain: leaking a
  // request here would be silent. The drain contract is enforced where it can
  // be (begin(), set_epoch()); here we can only refuse to hide it.
  if (live_requests() != 0)
    std::fprintf(stderr,
                 "RBDMK RELAY WARNING: destroyed with %d live MPI request(s) -- the drain "
                 "contract (finish() before leaving a phase) was violated\n",
                 live_requests());
  free_comms();
}

void RbdmkNodeRelay::free_comms()
{
  if (trunk_comm_ != MPI_COMM_NULL) MPI_Comm_free(&trunk_comm_);
  if (node_comm_ != MPI_COMM_NULL) MPI_Comm_free(&node_comm_);
  trunk_comm_ = node_comm_ = MPI_COMM_NULL;
}

void RbdmkNodeRelay::reset_comms()
{
  free_comms();
}

// [CF-6] Dup ONLY when the RANK SPACE moved. Task 3 re-duped both communicators
// on every set_epoch(), i.e. on every mid-run schedule rebuild -- two collectives
// and two leaked-then-freed contexts per rebuild, for sources that never change
// in production (world and the once-built node map). The contexts themselves are
// what matter and they are still PRIVATE per relay object; caching them changes
// nothing about D13's isolation argument.
//
// THE CACHE TEST IS A CONGRUENCE COMPARISON OF LIVE HANDLES, NOT A REMEMBERED
// HANDLE VALUE [Task 6 review, BLOCKING -- this was a reproducible hang].
//
// The previous version stored the two SOURCE handles and compared handle values.
// That is not the test it looks like: MPI implementations RECYCLE handle values,
// so a universe that was freed and re-split (`tree_ranks owners` across a
// geometry change -- a second `run` after a `change_box`) can come back with the
// same handle value and a DIFFERENT GROUP. The relay then kept dups of the OLD
// rank space, silently, while a rank that had just joined built fresh ones.
//
// This form has nothing remembered to go stale. Both arguments of each compare
// are LIVE: our own dup (which we own, and which stays valid however the source
// is freed) against the handle the caller passed THIS epoch. And it keys on the
// only thing that actually matters -- MPI_CONGRUENT means "same group, same
// order, different context", which is exactly the property a dup has to have to
// be reusable.
//
// TWO PROPERTIES THAT MAKE IT SOUND WHERE THE HANDLE TEST WAS NOT:
//   * MPI_Comm_compare is LOCAL (no communication), so this adds no collective;
//   * the decision is UNIFORM across the universe, because congruence is a
//     property of the GROUP. If the group is unchanged every rank reuses; if it
//     changed every rank re-dups -- including, necessarily, the rank that has
//     just joined and has no dup at all. The handle test could and did split that
//     decision, which is what turned it into a hang rather than a wrong answer.
void RbdmkNodeRelay::acquire_comms()
{
  const MPI_Comm src_u = universe_, src_n = nm_->node_comm();
  if (trunk_comm_ != MPI_COMM_NULL && node_comm_ != MPI_COMM_NULL) {
    int cu = MPI_UNEQUAL, cn = MPI_UNEQUAL;
    MPI_Comm_compare(trunk_comm_, src_u, &cu);
    MPI_Comm_compare(node_comm_, src_n, &cn);
    // MPI_IDENT cannot occur (a dup is never the same object as its source) and is
    // accepted anyway rather than excluded: an implementation that returned it
    // would still be telling us the rank space is the one we duped.
    if ((cu == MPI_CONGRUENT || cu == MPI_IDENT) && (cn == MPI_CONGRUENT || cn == MPI_IDENT))
      return;
  }
  free_comms();
  // Stage G/D run on a DUP of the node communicator: a private context, so two
  // relays over the same NodeMap (scatter and lateral) can never cross-match,
  // whatever their phase ids [D13].
  MPI_Comm_dup(src_n, &node_comm_);
  // Stage T runs on a DUP of the universe [D13/R2] -- this is what keeps the
  // relay out of the world tag space entirely.
  MPI_Comm_dup(src_u, &trunk_comm_);
}

// ---- KeyIdx: the allocation-free, clear-free key -> slot table [CF-1] -----
void RbdmkNodeRelay::KeyIdx::init(size_t min_entries)
{
  size_t n = 8;
  while (n < 2 * (min_entries > 0 ? min_entries : 1)) n <<= 1;
  key.assign(n, 0);
  slot.assign(n, -1);
  gen_at.assign(n, 0u);
  mask = n - 1;
  gen = 1u;
}

void RbdmkNodeRelay::KeyIdx::newgen()
{
  // The one case the stamp trick must handle explicitly is the wraparound: at
  // gen == 0 a never-written slot (gen_at == 0) would read as occupied, so that
  // single generation in 2^32 pays one clear.
  if (++gen == 0u) {
    std::fill(gen_at.begin(), gen_at.end(), 0u);
    gen = 1u;
  }
}

int RbdmkNodeRelay::KeyIdx::find(long long k) const
{
  size_t h = (size_t) ((0x9e3779b97f4a7c15ULL * (unsigned long long) k) >> 17);
  for (size_t probe = 0; probe <= mask; ++probe) {
    const size_t s = (h + probe) & mask;
    if (gen_at[s] != gen) return -1;    // an empty slot ends the probe chain
    if (key[s] == k) return slot[s];
  }
  return -1;
}

void RbdmkNodeRelay::KeyIdx::note(long long k, int s_in)
{
  size_t h = (size_t) ((0x9e3779b97f4a7c15ULL * (unsigned long long) k) >> 17);
  for (size_t probe = 0; probe <= mask; ++probe) {
    const size_t s = (h + probe) & mask;
    if (gen_at[s] != gen) {
      gen_at[s] = gen;
      key[s] = k;
      slot[s] = s_in;
      return;
    }
  }
  // Unreachable: every table is sized at >= 2x the epoch bound on the distinct
  // keys that can enter it, and both callers refuse to exceed that bound. A
  // full table therefore means the bound arithmetic and this sizing disagree.
  relay_abort("INTERNAL FATAL: a relay key index is full (%zu slots) -- the epoch key bound and "
              "the index size disagree",
              mask + 1);
}

void RbdmkNodeRelay::Bundle::clear()
{
  sec.clear();
  blk.clear();
  keys.clear();
  refd.clear();
  nsections = nblocks = 0;
  idx.newgen();    // [CF-1] empties the dedup index without touching its storage
}

// Sized from the registered bounds, ONCE per epoch. Every capacity below is a
// bound the caller already agreed to (both endpoints registered it and D7 step
// 4 cross-checked it), so a phase that stays inside its bounds never grows any
// of these -- which is what makes the step path allocation-free.
void RbdmkNodeRelay::Bundle::reserve_epoch(long long cap_words, int max_blocks_in, int max_refs)
{
  sec.reserve((size_t) cap_words);
  blk.reserve((size_t) cap_words);
  keys.reserve((size_t) (max_blocks_in > 0 ? max_blocks_in : 1));
  refd.reserve((size_t) (max_refs > 0 ? max_refs : 1));
  idx.init((size_t) (max_blocks_in > 0 ? max_blocks_in : 1));
  max_blocks = max_blocks_in;
}


void RbdmkNodeRelay::die(const char *fmt, ...) const
{
  char buf[1200];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  relay_abort("%s (grank %d, node %d)", buf, my_grank_, my_node_);
}

int RbdmkNodeRelay::node_of_grank(int grank) const
{
  if (grank < 0 || grank >= (int) w2u_.size() || w2u_[(size_t) grank] < 0)
    die("UNKNOWN RANK FATAL: world grank %d is not a member of this relay's universe", grank);
  return nm_->node_of(w2u_[(size_t) grank]);
}

// The ONE site the RED-LOCALITY injection replaces: the OUT-edge side's
// destination-node classification. The in-edge side, the lane/deputy choice
// and the same-node rejection all keep asking the NodeMap, which is exactly
// what makes the two sides of the trunk graph disagree under the RED and the
// D7 signature check fire.
int RbdmkNodeRelay::out_node_of(int grank) const
{
#ifdef RBDMK_RED_LOCALITY
  const int ppn = (usize_ + nnodes_ - 1) / nnodes_;
  const int n = grank / (ppn > 0 ? ppn : 1);
  return n < nnodes_ ? n : nnodes_ - 1;
#else
  return node_of_grank(grank);
#endif
}

int RbdmkNodeRelay::node_local_rank(int urank) const
{
  for (size_t i = 0; i < nl2u_.size(); ++i)
    if (nl2u_[i] == urank) return (int) i;
  die("INTERNAL FATAL: universe rank %d is not a member of my node communicator", urank);
}

int RbdmkNodeRelay::live_requests() const
{
  int n = 0;
  const std::vector<MPI_Request> *all[6] = {&g_send_req_, &g_recv_req_, &t_send_req_,
                                            &t_recv_req_, &d_send_req_, &d_recv_req_};
  for (int k = 0; k < 6; ++k)
    for (MPI_Request r : *all[k])
      if (r != MPI_REQUEST_NULL) ++n;
  return n;
}

int RbdmkNodeRelay::n_d_send_mpi() const
{
  int n = 0;
  for (const DSend &d : d_send_)
    if (!d.local) ++n;
  return n;
}

RbdmkTreePhase &RbdmkNodeRelay::phase(RbdmkRelayStage s)
{
  switch (s) {
    case RbdmkRelayStage::G: return pstats_->g;
    case RbdmkRelayStage::T: return pstats_->t;
    default: return pstats_->d;
  }
}

const RbdmkTreePhase &RbdmkNodeRelay::phase(RbdmkRelayStage s) const
{
  switch (s) {
    case RbdmkRelayStage::G: return pstats_->g;
    case RbdmkRelayStage::T: return pstats_->t;
    default: return pstats_->d;
  }
}

void RbdmkNodeRelay::reset_phase_stats()
{
  pstats_->g.reset();
  pstats_->t.reset();
  pstats_->d.reset();
  apply_edge_counts();    // [CF-7] the epoch-static edge columns survive a reset
}

// [CF-7] Re-stamp the three stage phases' structural EDGE columns, which
// RbdmkTreePhase::reset() zeroes with everything else. Values derived once, in
// set_epoch(); see the block there for what each stage's edges mean.
void RbdmkNodeRelay::apply_edge_counts()
{
  RbdmkTreePhase *ph[3] = {&pstats_->g, &pstats_->t, &pstats_->d};
  for (int s = 0; s < 3; ++s) {
    ph[s]->edges_local = ecnt_[s][0];
    ph[s]->edges_remote = ecnt_[s][1];
    ph[s]->edges_intra = ecnt_[s][2];
    ph[s]->edges_inter = ecnt_[s][3];
  }
}

// D11 classification, applied to the relay's own stages so Sec.19's
// decomposition uses the same three buckets (local / intra / inter) as every
// other phase in the table. LOCAL here is a REAL population, unlike in the
// direct-path phases: a self-G or self-D handoff is a memcpy that moved real
// bytes without touching the wire.
void RbdmkNodeRelay::note_send(RbdmkRelayStage st, int peer_urank, long long bytes)
{
  if (!stats_on_) return;
  RbdmkTreePhase &ph = phase(st);
  ++ph.msgs;
  ph.bytes += bytes;
  ++ph.size_hist_send[bytes];
  if (peer_urank == my_urank_) {
    ++ph.msgs_local;
    ph.bytes_local += bytes;
  } else if (nm_->node_of(peer_urank) == my_node_) {
    ++ph.msgs_intra;
    ph.bytes_intra += bytes;
    const int a = nm_->socket_of(my_urank_), b = nm_->socket_of(peer_urank);
    if (a < 0 || b < 0) {
      ++ph.msgs_intra_socket_unknown;
      ph.bytes_intra_socket_unknown += bytes;
    } else if (a != b) {
      ++ph.msgs_intra_offsocket;
      ph.bytes_intra_offsocket += bytes;
    }
  } else {
    ++ph.msgs_inter;
    ph.bytes_inter += bytes;
  }
  ph.peers_send_seen.push_back({u2w_[(size_t) peer_urank], nm_->node_of(peer_urank)});
}

void RbdmkNodeRelay::note_recv(RbdmkRelayStage st, int peer_urank, long long bytes)
{
  if (!stats_on_) return;
  RbdmkTreePhase &ph = phase(st);
  ++ph.msgs_recv;
  ph.bytes_recv += bytes;
  ++ph.size_hist_recv[bytes];
  if (peer_urank == my_urank_) {
    ++ph.msgs_local_recv;
    ph.bytes_local_recv += bytes;
  } else if (nm_->node_of(peer_urank) == my_node_) {
    ++ph.msgs_intra_recv;
    ph.bytes_intra_recv += bytes;
    const int a = nm_->socket_of(my_urank_), b = nm_->socket_of(peer_urank);
    if (a < 0 || b < 0) {
      ++ph.msgs_intra_socket_unknown_recv;
      ph.bytes_intra_socket_unknown_recv += bytes;
    } else if (a != b) {
      ++ph.msgs_intra_offsocket_recv;
      ph.bytes_intra_offsocket_recv += bytes;
    }
  } else {
    ++ph.msgs_inter_recv;
    ph.bytes_inter_recv += bytes;
  }
  ph.peers_recv_seen.push_back({u2w_[(size_t) peer_urank], nm_->node_of(peer_urank)});
}

// Every blocking wait in the relay goes through here. In production it is one
// MPI_Waitall. Under -DRBDMK_RELAY_WATCHDOG (the unit-test build, and implied
// by every hang-shaped RED) it becomes an MPI_Testall poll with a wall
// deadline and then MPI_Abort [C3], so a RED whose natural failure shape is a
// HANG fails FAST and NAMED instead of being reported as a shell timeout.
void RbdmkNodeRelay::wait_all(std::vector<MPI_Request> &reqs, const char *what)
{
  if (reqs.empty()) return;
#ifdef RBDMK_RELAY_WATCHDOG
  const double deadline = MPI_Wtime() + watchdog_s_;
  while (true) {
    int flag = 0;
    MPI_Testall((int) reqs.size(), reqs.data(), &flag, MPI_STATUSES_IGNORE);
    if (flag) return;
    if (MPI_Wtime() > deadline) {
      int nleft = 0;
      for (MPI_Request r : reqs)
        if (r != MPI_REQUEST_NULL) ++nleft;
      relay_abort("WATCHDOG FATAL [%s]: %d of %zu request(s) still incomplete after %.1f s in "
                  "phase %d (grank %d node %d) -- an epoch-registered edge did not carry its "
                  "one packet for this phase",
                  what, nleft, reqs.size(), watchdog_s_, phase_, my_grank_, my_node_);
    }
  }
#else
  (void) what;    // named only by the watchdog's diagnosis
  MPI_Waitall((int) reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
#endif
}

// ---------------------------------------------------------------------------
// D7 -- EPOCH AGREEMENT AND SCHEDULE BUILD
// ---------------------------------------------------------------------------
void RbdmkNodeRelay::clear_epoch()
{
  out_nodes_.clear();
  out_node_index_.clear();
  out_edge_of_dst_.clear();
  g_send_.clear();
  g_recv_.clear();
  t_send_.clear();
  t_recv_.clear();
  d_send_.clear();
  d_recv_.clear();
  bundles_.clear();
  self_g_buf_.clear();
  self_g_words_ = 0;
  max_bundle_blocks_ = 0;
  tidx_.clear();
  per_t_.clear();
  cidx_.clear();
  dsec_.clear();
  dblk_.clear();
  dtaken_.clear();
  dtaken_stride_ = 0;
  dtaken_gen_ = 0;
  dhere_.clear();
  has_self_g_ = has_self_d_ = false;
  g_send_req_.clear();
  g_recv_req_.clear();
  t_send_req_.clear();
  t_recv_req_.clear();
  d_send_req_.clear();
  d_recv_req_.clear();
  epoch_valid_ = false;
  phase_ = -1;
  state_ = IDLE;
}

void RbdmkNodeRelay::set_epoch(const RbdmkNodeMap *nm, MPI_Comm universe, int K,
                               const std::vector<RbdmkRelayEdge> &out_edges,
                               const std::vector<RbdmkRelayEdge> &in_edges,
                               long long mem_cap_bytes)
{
  // ---- D7 step 1: drained before rebuild [C5] -----------------------------
  if (live_requests() != 0)
    die("EPOCH REBUILD FATAL: %d live MPI request(s) at set_epoch() -- the drain contract "
        "(finish() before leaving a phase) must hold before schedules are torn down",
        live_requests());
  if (state_ != IDLE)
    die("EPOCH REBUILD FATAL: a phase is still in flight (state=%d) at set_epoch()", (int) state_);

  clear_epoch();

  if (!nm) relay_abort("EPOCH FATAL: null RbdmkNodeMap");
  nm_ = nm;
  universe_ = universe;
  K_ = K > 0 ? K : 1;

  // The NodeMap must be the per-universe view (D8/R3): its accessors are
  // indexed in ITS communicator's rank space, so a map built over a different
  // communicator would silently return another rank's node.
  {
    int cmp = MPI_UNEQUAL;
    MPI_Comm_compare(nm_->comm(), universe_, &cmp);
    if (cmp != MPI_IDENT && cmp != MPI_CONGRUENT)
      die("EPOCH FATAL: the RbdmkNodeMap was built over a communicator that is neither identical "
          "nor congruent to the relay's universe (MPI_Comm_compare=%d) -- per D8/R3 the relay's "
          "universe and its node map must be the same rank space",
          cmp);
  }

  MPI_Comm_rank(universe_, &my_urank_);
  MPI_Comm_size(universe_, &usize_);
  my_node_ = nm_->my_node();
  nnodes_ = nm_->nnodes();

  // ---- R7 dual-id: world grank <-> universe rank --------------------------
  int wrank = 0, wsize = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &wrank);
  MPI_Comm_size(MPI_COMM_WORLD, &wsize);
  my_grank_ = wrank;
  u2w_.assign((size_t) usize_, 0);
  MPI_Allgather(&wrank, 1, MPI_INT, u2w_.data(), 1, MPI_INT, universe_);
  w2u_.assign((size_t) wsize, -1);
  for (int u = 0; u < usize_; ++u) w2u_[(size_t) u2w_[(size_t) u]] = u;

  acquire_comms();    // [CF-6] cached across epochs; dups only when needed
  int nsz = 0;
  MPI_Comm_size(node_comm_, &nsz);
  nl2u_.assign((size_t) nsz, 0);
  MPI_Allgather(&my_urank_, 1, MPI_INT, nl2u_.data(), 1, MPI_INT, node_comm_);

  // ---- D7 step 2: the caller's logical edges, with the same-node rejection -
  // [R5/D4 bypass rule] same-node traffic NEVER enters the relay: the caller
  // keeps it on the direct per-rank path. Rejected here, loudly, using the
  // NodeMap's TRUE node identity (never out_node_of()'s RED-injectable one),
  // so a RED that perturbs the destination-node classification is caught by
  // the D7 signature check below and not misreported as a bypass violation.
  std::vector<EdgeReg> mine_out, mine_in;
  std::vector<int> mine_out_node, mine_in_node;
  mine_out.reserve(out_edges.size());
  mine_in.reserve(in_edges.size());
  for (const RbdmkRelayEdge &e : out_edges) {
    const int nd = node_of_grank(e.grank);
    if (nd == my_node_)
      die("SAME-NODE EDGE FATAL: out-edge to grank %d is on MY node (%d) -- same-node traffic "
          "must stay on the direct path [R5], the relay carries inter-node traffic only",
          e.grank, my_node_);
    if (e.max_bytes < 0 || e.max_sections < 0 || e.max_refs < 0)
      die("EPOCH FATAL: negative bound on out-edge to grank %d", e.grank);
    mine_out.push_back({my_grank_, e.grank, e.max_bytes, e.max_sections, e.max_refs});
    mine_out_node.push_back(out_node_of(e.grank));
  }
  for (const RbdmkRelayEdge &e : in_edges) {
    const int nd = node_of_grank(e.grank);
    if (nd == my_node_)
      die("SAME-NODE EDGE FATAL: in-edge from grank %d is on MY node (%d) -- same-node traffic "
          "must stay on the direct path [R5]",
          e.grank, my_node_);
    mine_in.push_back({e.grank, my_grank_, e.max_bytes, e.max_sections, e.max_refs});
    mine_in_node.push_back(nd);
  }

  // ---- D7 step 3: exchange the registrations INSIDE the node --------------
  // The plan describes targeted sends to the source-side lanes and the
  // destination-side deputies. This is one Allgatherv over the node
  // communicator instead: the same information, epoch-time only (where
  // collectives are explicitly allowed), and every rank on the node ends up
  // with the identical table -- which is what makes the G-edge and D-edge
  // derivations agreement-free BY CONSTRUCTION (both endpoints of a G or D
  // edge read the SAME table), leaving the trunk as the only stage whose two
  // ends derive from different tables and therefore the only one that needs
  // the step-4 cross-check.
  const int W = 5;    // words per edge record
  std::vector<long long> mypack;
  mypack.push_back(my_grank_);
  mypack.push_back(my_urank_);
  mypack.push_back((long long) mine_out.size());
  mypack.push_back((long long) mine_in.size());
  for (size_t i = 0; i < mine_out.size(); ++i) {
    mypack.push_back(mine_out_node[i]);
    mypack.push_back(mine_out[i].dst_grank);
    mypack.push_back(mine_out[i].max_bytes);
    mypack.push_back(mine_out[i].max_sections);
    mypack.push_back(mine_out[i].max_refs);
  }
  for (size_t i = 0; i < mine_in.size(); ++i) {
    mypack.push_back(mine_in_node[i]);
    mypack.push_back(mine_in[i].src_grank);
    mypack.push_back(mine_in[i].max_bytes);
    mypack.push_back(mine_in[i].max_sections);
    mypack.push_back(mine_in[i].max_refs);
  }
#ifdef RBDMK_RED_RELAY_PACKSLIP
  // [Task 4 review, item 5] CF-4's fail-first: corrupt ONE word of my own packed
  // registration after packing it. The D7 step-3 Allgatherv is the only place in
  // the epoch build where a writer and a reader of the same bytes were never
  // cross-checked, and the round-trip comparison below is what closed that --
  // this is what proves the comparison is not decorative. It fires before the
  // step-4 trunk signature check, which would also have caught it eventually and
  // with a much less specific message.
  if (mypack.size() > 5) {
    std::fprintf(stderr, "RBDMK RELAY RED-PACKSLIP: corrupting one word of my packed epoch table\n");
    mypack[5] += 1;
  }
#endif
  std::vector<int> cnts((size_t) nsz, 0), disp((size_t) nsz, 0);
  int mycnt = (int) mypack.size();
  MPI_Allgather(&mycnt, 1, MPI_INT, cnts.data(), 1, MPI_INT, node_comm_);
  int tot = 0;
  for (int i = 0; i < nsz; ++i) {
    disp[(size_t) i] = tot;
    tot += cnts[(size_t) i];
  }
  std::vector<long long> allpack((size_t) tot, 0);
  MPI_Allgatherv(mypack.data(), mycnt, MPI_LONG_LONG, allpack.data(), cnts.data(), disp.data(),
                 MPI_LONG_LONG, node_comm_);

  // Unpacked, per rank of my node.
  struct NodeReg {
    int grank = -1, urank = -1;
    std::vector<EdgeReg> out, in;
    std::vector<int> out_node, in_node;
  };
  std::vector<NodeReg> reg((size_t) nsz);
  for (int i = 0; i < nsz; ++i) {
    const long long *p = allpack.data() + disp[(size_t) i];
    NodeReg &R = reg[(size_t) i];
    R.grank = (int) p[0];
    R.urank = (int) p[1];
    const long long no = p[2], ni = p[3];
    const long long *q = p + 4;
    for (long long k = 0; k < no; ++k, q += W) {
      R.out_node.push_back((int) q[0]);
      R.out.push_back({R.grank, (int) q[1], q[2], (int) q[3], (int) q[4]});
    }
    for (long long k = 0; k < ni; ++k, q += W) {
      R.in_node.push_back((int) q[0]);
      R.in.push_back({(int) q[1], R.grank, q[2], (int) q[3], (int) q[4]});
    }
  }

  // ---- [CF-4] the pack/unpack ROUND-TRIP agreement check -------------------
  // Every G-edge and D-edge derivation below reads `reg[]`, including for THIS
  // rank's own edges -- so the writer (mypack above) and the reader (the loop
  // above) are the only unchecked pair in the whole epoch build: a slip in
  // either would make my own registrations come back subtly different from what
  // I registered and the two ends of a LOCAL handoff would size differently
  // with nothing to notice. Task 3 shipped without this; it is one comparison
  // at epoch time and it closes the last "two texts that happen to agree
  // today" hole in the schedule build.
  {
    const int mine_nrank = node_local_rank(my_urank_);
    const NodeReg &R = reg[(size_t) mine_nrank];
    bool ok = (R.grank == my_grank_) && (R.urank == my_urank_) &&
        R.out.size() == mine_out.size() && R.in.size() == mine_in.size();
    for (size_t i = 0; ok && i < mine_out.size(); ++i)
      ok = R.out_node[i] == mine_out_node[i] && R.out[i].src_grank == mine_out[i].src_grank &&
          R.out[i].dst_grank == mine_out[i].dst_grank && R.out[i].max_bytes == mine_out[i].max_bytes &&
          R.out[i].max_sections == mine_out[i].max_sections &&
          R.out[i].max_refs == mine_out[i].max_refs;
    for (size_t i = 0; ok && i < mine_in.size(); ++i)
      ok = R.in_node[i] == mine_in_node[i] && R.in[i].src_grank == mine_in[i].src_grank &&
          R.in[i].dst_grank == mine_in[i].dst_grank && R.in[i].max_bytes == mine_in[i].max_bytes &&
          R.in[i].max_sections == mine_in[i].max_sections &&
          R.in[i].max_refs == mine_in[i].max_refs;
    if (!ok)
      die("EPOCH ROUND-TRIP FATAL: my own registrations did not survive the node-wide exchange "
          "(packed %zu out / %zu in, read back %zu / %zu) -- the pack and the unpack disagree, so "
          "every edge derived from the table below is suspect [CF-4]",
          mine_out.size(), mine_in.size(), R.out.size(), R.in.size());
  }

  // Per-edge serialized capacity, in words. Derived from the bounds ALONE, so
  // both endpoints of every logical edge compute the same number (which the
  // step-4 signature check makes an enforced fact rather than an assumption):
  //   section headers          SEC_HDR * max_sections
  //   reference words          max_refs
  //   block headers            DBLK_HDR * max_refs   (>= the group form)
  //   payload, counted twice   sections and blocks each bounded by max_bytes,
  //                            plus one padding word per item -- a saturating
  //                            bound, exactly as D7 step 4 asks. Dedup only
  //                            ever shrinks the real thing.
  auto edge_cap = [](const EdgeReg &e) -> long long {
    const long long S = e.max_sections, R = e.max_refs;
    return SEC_HDR * S + R + (long long) DBLK_HDR * R + 2 * (long long) words_of(e.max_bytes) + S +
        2 * R;
  };

  // ---- my own out-side: one bundle per destination node -------------------
  out_node_index_.assign((size_t) nnodes_, -1);
  {
    std::map<int, long long> per_node_cap;
    std::map<int, int> per_node_refs;    // the bundle's worst-case block count
    for (size_t i = 0; i < mine_out.size(); ++i) {
      per_node_cap[mine_out_node[i]] += edge_cap(mine_out[i]);
      per_node_refs[mine_out_node[i]] += mine_out[i].max_refs;
    }
    for (const auto &kv : per_node_cap) {
      OutNode on;
      on.dst_node = kv.first;
      on.lane_urank = nm_->lane_rank(my_node_, on.dst_node, K_);
      on.local = (on.lane_urank == my_urank_);
      on.cap_words = (long long) GRP_HDR + kv.second;
      out_node_index_[(size_t) on.dst_node] = (int) out_nodes_.size();
      out_nodes_.push_back(on);
    }
    bundles_.resize(out_nodes_.size());
    // [CF-1] every bundle vector reserved from the bounds, ONCE, here.
    max_bundle_blocks_ = 0;
    for (size_t i = 0; i < out_nodes_.size(); ++i) {
      const int nb = per_node_refs[out_nodes_[i].dst_node];
      bundles_[i].reserve_epoch(out_nodes_[i].cap_words, nb, nb);
      max_bundle_blocks_ = std::max(max_bundle_blocks_, nb);
    }
    for (size_t i = 0; i < mine_out.size(); ++i) {
      OutEdge oe;
      oe.dst_grank = mine_out[i].dst_grank;
      oe.out_idx = out_node_index_[(size_t) mine_out_node[i]];
      oe.max_bytes = mine_out[i].max_bytes;
      oe.max_sections = mine_out[i].max_sections;
      oe.max_refs = mine_out[i].max_refs;
      out_edge_of_dst_.push_back(oe);
    }
    std::sort(out_edge_of_dst_.begin(), out_edge_of_dst_.end(),
              [](const OutEdge &a, const OutEdge &b) { return a.dst_grank < b.dst_grank; });
    for (size_t i = 1; i < out_edge_of_dst_.size(); ++i)
      if (out_edge_of_dst_[i].dst_grank == out_edge_of_dst_[i - 1].dst_grank)
        die("DUPLICATE EDGE FATAL: grank %d was registered twice as an out-edge this epoch -- the "
            "per-edge bounds and the per-edge step accounting are both keyed on it",
            out_edge_of_dst_[i].dst_grank);
  }

  // ---- Stage G edges ------------------------------------------------------
  // Sends: one packet per (me -> lane rank), carrying the groups of every
  // destination node that routes to that lane.
  //
  // DEVIATION, DOCUMENTED (see the task report): D4 words Stage G as one
  // gather packet per DESTINATION NODE. Coalescing all destination nodes that
  // share a lane into ONE packet is a strict improvement on the very quantity
  // this task exists to reduce (intra-node message multiplicity: at K=1 the
  // literal reading sends one packet per destination node to the SAME lane
  // rank), and it keeps the one-packet-per-MPI-edge rule a statement about
  // RANK PAIRS, so demultiplexing never has to rely on MPI's non-overtaking
  // order between several same-tag messages. The destination node stays
  // explicit in every group header, so nothing is lost; with one destination
  // node per lane the two readings are byte-identical.
  {
    std::map<int, std::vector<int>> by_lane;    // lane urank -> out_nodes_ indices
    for (size_t i = 0; i < out_nodes_.size(); ++i)
      by_lane[out_nodes_[i].lane_urank].push_back((int) i);
    for (const auto &kv : by_lane) {
      long long cap = (long long) GPK_HDR;
      for (int idx : kv.second) cap += out_nodes_[(size_t) idx].cap_words;
      if (kv.first == my_urank_) {
        // SELF-G: a LOCAL edge -- a memcpy handoff, never an MPI message, and
        // therefore excluded from the posted-receive sets and from the
        // one-packet-per-edge rule [D4 edge classification].
        has_self_g_ = true;
        self_g_buf_.assign((size_t) cap, 0);
      } else {
        GSend gs;
        gs.lane_urank = kv.first;
        gs.lane_nrank = node_local_rank(kv.first);
        gs.out_idx = kv.second;
        gs.cap_words = cap;
        gs.buf.assign((size_t) cap, 0);
        g_send_.push_back(gs);
      }
    }
  }
  // Receives: I am a lane. One packet per source rank on my node that has at
  // least one destination node routing to me. Epoch-static, and read off the
  // SAME node-wide table the sender used, so the two sides cannot disagree.
  for (int i = 0; i < nsz; ++i) {
    const NodeReg &R = reg[(size_t) i];
    if (R.urank == my_urank_) continue;    // self-G is LOCAL, never an MPI edge
    long long cap = 0;
    std::map<int, long long> per_node;
    for (size_t k = 0; k < R.out.size(); ++k) {
      const int b = R.out_node[k];
      if (nm_->lane_rank(my_node_, b, K_) != my_urank_) continue;
      per_node[b] += edge_cap(R.out[k]);
    }
    if (per_node.empty()) continue;
    cap = (long long) GPK_HDR;
    for (const auto &kv : per_node) cap += (long long) GRP_HDR + kv.second;
    GRecv gr;
    gr.src_urank = R.urank;
    gr.src_nrank = i;
    gr.cap_words = cap;
    gr.buf.assign((size_t) cap, 0);
    g_recv_.push_back(gr);
  }

  // ---- Stage T edges, and the per-trunk logical edge lists ----------------
  // The trunk is the only stage whose two ends derive from DIFFERENT tables
  // (my node's out registrations vs. the peer node's in registrations), which
  // is why it is the one that gets the step-4 cross-check.
  std::map<int, std::vector<EdgeReg>> trunk_out;    // dst node -> logical edges
  std::map<int, std::vector<EdgeReg>> trunk_in;     // src node -> logical edges
  for (int i = 0; i < nsz; ++i) {
    const NodeReg &R = reg[(size_t) i];
    for (size_t k = 0; k < R.out.size(); ++k) {
      const int b = R.out_node[k];
      if (nm_->lane_rank(my_node_, b, K_) != my_urank_) continue;    // not my lane
      trunk_out[b].push_back(R.out[k]);
    }
    for (size_t k = 0; k < R.in.size(); ++k) {
      const int a = R.in_node[k];
      if (nm_->lane_rank(my_node_, a, K_) != my_urank_) continue;    // not my deputy role
      trunk_in[a].push_back(R.in[k]);
    }
  }
  // One group per SOURCE RANK, in both derivations: the sender groups its own
  // node's ranks, the receiver groups the peer node's ranks -- the same
  // arithmetic over the same edge set, which is what the step-4 signature
  // check turns from an assumption into a fact.
  auto trunk_cap = [&](const std::vector<EdgeReg> &edges) -> long long {
    std::map<int, long long> per_src;
    for (const EdgeReg &e : edges) per_src[e.src_grank] += edge_cap(e);
    long long cap = (long long) TPK_HDR;
    for (const auto &kv : per_src) cap += (long long) GRP_HDR + kv.second;
    return cap;
  };
  for (const auto &kv : trunk_out) {
    TSend ts;
    ts.dst_node = kv.first;
    ts.deputy_urank = nm_->lane_rank(ts.dst_node, my_node_, K_);
    ts.cap_words = trunk_cap(kv.second);
    ts.buf.assign((size_t) ts.cap_words, 0);
    t_send_.push_back(ts);
  }
  for (const auto &kv : trunk_in) {
    TRecv tr;
    tr.src_node = kv.first;
    tr.lane_urank = nm_->lane_rank(tr.src_node, my_node_, K_);
    tr.cap_words = trunk_cap(kv.second);
    tr.buf.assign((size_t) tr.cap_words, 0);
    t_recv_.push_back(tr);
  }

  // ---- Stage D edges [R4] -------------------------------------------------
  // ONE local packet per (deputy -> consumer) per phase, carrying that
  // consumer's sections from EVERY source node this deputy serves, plus each
  // referenced block once (a consumer-local directory; different consumers get
  // separate copies -- no shared-memory arena, per D4/D7).
  {
    std::map<int, long long> per_consumer;    // consumer urank -> cap
    for (const auto &kv : trunk_in)
      for (const EdgeReg &e : kv.second) {
        const int cu = w2u_[(size_t) e.dst_grank];
        per_consumer[cu] += edge_cap(e);
      }
    for (const auto &kv : per_consumer) {
      DSend ds;
      ds.consumer_urank = kv.first;
      ds.consumer_grank = u2w_[(size_t) kv.first];
      ds.local = (kv.first == my_urank_);
      ds.consumer_nrank = ds.local ? -1 : node_local_rank(kv.first);
      ds.cap_words = (long long) DPK_HDR + kv.second;
      ds.buf.assign((size_t) ds.cap_words, 0);
      d_send_.push_back(ds);
    }
    // My own consumer side: one receive per DISTINCT deputy (several source
    // nodes can share one), self-D excluded as a LOCAL edge.
    std::map<int, long long> per_deputy;
    for (size_t i = 0; i < mine_in.size(); ++i) {
      const int dep = nm_->lane_rank(my_node_, mine_in_node[i], K_);
      per_deputy[dep] += edge_cap(mine_in[i]);
    }
    for (const auto &kv : per_deputy) {
      if (kv.first == my_urank_) {
        has_self_d_ = true;
        continue;
      }
      DRecv dr;
      dr.deputy_urank = kv.first;
      dr.deputy_nrank = node_local_rank(kv.first);
      dr.cap_words = (long long) DPK_HDR + kv.second;
      dr.buf.assign((size_t) dr.cap_words, 0);
      d_recv_.push_back(dr);
    }
  }

  // ---- D7 step 4: the two-sided trunk cross-check ------------------------
  // Both sides of every trunk edge derived its existence and its bounds
  // INDEPENDENTLY (lane choice is a pure function, D6, and both endpoint ranks
  // of every logical edge register it). "Independently derived" is exactly the
  // class of claim this project has already been burned by, so it is CHECKED:
  // each rank folds a signature over the sorted logical-edge list of every
  // trunk edge it sends, and the same over every trunk edge it receives, and
  // the two world sums must agree. Every trunk edge contributes to exactly one
  // of each, so a mismatch means some pair disagreed about existence, about
  // membership, or about bounds -- all three of which would otherwise surface
  // as a truncated packet or a hang at step time.
  //
  // Epoch-time and O(1) memory, so it is ON by default (D7 says "a debug build
  // additionally cross-checks"; there is no hot-path cost to compile out here).
  // -DRBDMK_RELAY_NO_SIGCHECK removes it for a controlled experiment.
  //
  // IT IS A SUM, NOT A PAIRWISE COMPARISON, AND THAT IS A REAL LIMITATION
  // [CF-10]. Every trunk edge contributes its signature once to the send total
  // and once to the receive total, so ANY single disagreement changes one total
  // and not the other and is caught. What a sum cannot do is localize the
  // disagreeing pair -- the abort names the totals, not the nodes -- and, in
  // principle, two independent disagreements whose signature differences
  // cancelled modulo 2^64 would hide each other. Fixing either would mean
  // exchanging per-edge signatures (an Allgatherv over the universe at epoch
  // time), which is a real cost for a failure mode that requires a deliberately
  // constructed 64-bit collision; the honest statement is that this check proves
  // "the two sides agree" and not "here is which pair does not".

#ifndef RBDMK_RELAY_NO_SIGCHECK
  {
    auto trunk_sig = [](int a, int b, std::vector<EdgeReg> edges) -> std::uint64_t {
      std::sort(edges.begin(), edges.end(), [](const EdgeReg &x, const EdgeReg &y) {
        if (x.src_grank != y.src_grank) return x.src_grank < y.src_grank;
        if (x.dst_grank != y.dst_grank) return x.dst_grank < y.dst_grank;
        return x.max_bytes < y.max_bytes;
      });
      std::uint64_t h = sigmix(0x243f6a8885a308d3ULL, (std::uint64_t) (std::uint32_t) a);
      h = sigmix(h, (std::uint64_t) (std::uint32_t) b);
      for (const EdgeReg &e : edges) {
        h = sigmix(h, (std::uint64_t) (std::uint32_t) e.src_grank);
        h = sigmix(h, (std::uint64_t) (std::uint32_t) e.dst_grank);
        h = sigmix(h, (std::uint64_t) e.max_bytes);
        h = sigmix(h, (std::uint64_t) (std::uint32_t) e.max_sections);
        h = sigmix(h, (std::uint64_t) (std::uint32_t) e.max_refs);
      }
      return h;
    };
    unsigned long long mine[4] = {0, 0, 0, 0};
    for (const auto &kv : trunk_out) {
      mine[0] += trunk_sig(my_node_, kv.first, kv.second);
      mine[2] += 1;
    }
    for (const auto &kv : trunk_in) {
      mine[1] += trunk_sig(kv.first, my_node_, kv.second);
      mine[3] += 1;
    }
    unsigned long long tot4[4] = {0, 0, 0, 0};
    MPI_Allreduce(mine, tot4, 4, MPI_UNSIGNED_LONG_LONG, MPI_SUM, universe_);
    if (tot4[0] != tot4[1] || tot4[2] != tot4[3]) {
      if (my_urank_ == 0)
        std::fprintf(stderr,
                     "RBDMK RELAY EPOCH SIGNATURE FATAL: the send side and the receive side of "
                     "the trunk graph disagree (send sig %llu over %llu edges vs recv sig %llu "
                     "over %llu edges). The two ends of a trunk edge derive it independently from "
                     "node membership (D2), the lane function (D6) and the caller's registered "
                     "bounds -- so this means some pair disagreed about a destination node, a "
                     "lane/deputy, or an edge bound. [D7 step 4]\n",
                     tot4[0], tot4[2], tot4[1], tot4[3]);
      std::fflush(stderr);
      MPI_Barrier(universe_);    // epoch time, never adjacent to timed comm
      relay_abort("EPOCH SIGNATURE FATAL (see rank 0's diagnosis above)");
    }
  }
#endif

  g_send_req_.assign(g_send_.size(), MPI_REQUEST_NULL);
  g_recv_req_.assign(g_recv_.size(), MPI_REQUEST_NULL);
  t_send_req_.assign(t_send_.size(), MPI_REQUEST_NULL);
  t_recv_req_.assign(t_recv_.size(), MPI_REQUEST_NULL);
  d_send_req_.assign(d_send_.size(), MPI_REQUEST_NULL);
  d_recv_req_.assign(d_recv_.size(), MPI_REQUEST_NULL);

  // ---- [CF-10] every packet length is handed to MPI as an int -------------
  // Checked HERE, against the epoch capacity, rather than trusted at the
  // (int) cast in flush()/build_trunk()/build_distribute(): the capacities are
  // epoch-static, so this is the one place where "the count fits" is a fact
  // about the schedule instead of a hope about the step.
  {
    long long worst = (long long) self_g_buf_.size();
    for (const GSend &x : g_send_) worst = std::max(worst, x.cap_words);
    for (const GRecv &x : g_recv_) worst = std::max(worst, x.cap_words);
    for (const TSend &x : t_send_) worst = std::max(worst, x.cap_words);
    for (const TRecv &x : t_recv_) worst = std::max(worst, x.cap_words);
    for (const DSend &x : d_send_) worst = std::max(worst, x.cap_words);
    for (const DRecv &x : d_recv_) worst = std::max(worst, x.cap_words);
    if (worst > (long long) INT_MAX)
      die("EPOCH FATAL: a relay packet capacity is %lld words, past the MPI int count limit -- the "
          "registered bounds for one (rank, node) pair are too large for a single message",
          worst);
  }

  // ---- [CF-1] STEP SCRATCH, sized and reserved ONCE, here ----------------
  // Everything build_trunk() and build_distribute() need per phase. After this
  // point a steady-state phase performs no heap allocation at all -- the
  // property the relay allocation audit (test_treenode.cpp, Section J) asserts.
  tidx_.assign((size_t) nnodes_, -1);
  for (size_t i = 0; i < t_send_.size(); ++i) tidx_[(size_t) t_send_[i].dst_node] = (int) i;
  per_t_.assign(t_send_.size(), std::vector<GroupRef>());
  for (std::vector<GroupRef> &v : per_t_) v.reserve((size_t) nsz);
  cidx_.assign((size_t) usize_, -1);
  for (size_t i = 0; i < d_send_.size(); ++i) cidx_[(size_t) d_send_[i].consumer_urank] = (int) i;
  dsec_.assign(d_send_.size(), std::vector<SecRef>());
  dblk_.assign(d_send_.size(), std::vector<BlkRef>());
  {
    // Worst case per consumer: every logical in-edge this deputy serves for it.
    std::map<int, long long> sec_cap, ref_cap;
    int max_group_blocks = 1;
    for (const auto &kv : trunk_in) {
      std::map<int, long long> per_src_refs;
      for (const EdgeReg &e : kv.second) {
        const int cu = w2u_[(size_t) e.dst_grank];
        sec_cap[cu] += e.max_sections;
        ref_cap[cu] += e.max_refs;
        per_src_refs[e.src_grank] += e.max_refs;
      }
      for (const auto &kv2 : per_src_refs)
        max_group_blocks = std::max(max_group_blocks, (int) kv2.second);
    }
    for (size_t i = 0; i < d_send_.size(); ++i) {
      const int cu = d_send_[i].consumer_urank;
      dsec_[i].reserve((size_t) std::max(1LL, sec_cap[cu]));
      dblk_[i].reserve((size_t) std::max(1LL, ref_cap[cu]));
    }
    // The (consumer, block-in-group) taken-stamp: one row per Stage-D edge,
    // one column per block a single source rank's group can carry.
    dtaken_stride_ = max_group_blocks;
    dtaken_.assign(d_send_.size() * (size_t) dtaken_stride_, 0u);
    dtaken_gen_ = 0u;
    dhere_.clear();
    dhere_.reserve((size_t) dtaken_stride_);
    dhere_idx_.init((size_t) dtaken_stride_);
  }

  // ---- D7 step 5: memory cap on the aggregate ----------------------------
  // MOVED to the END of the epoch build (Task 3 ran it before the request
  // arrays): the [CF-1] step scratch and the per-bundle reservations above are
  // real, bound-derived resident memory -- the bundles' `sec`/`blk` alone are
  // 2x the per-node packet capacity -- and a cap that did not count them would
  // understate the relay's footprint by more than the packet buffers it does
  // count. The check is still epoch-time, still collective, and still decides
  // identically on every rank (it compares an Allreduced MAX).
  //
  // "BEFORE any buffer growth" (D7's words) was already only nominally true in
  // Task 3 -- every buf was .assign()ed as its edge was derived, well before
  // the check -- so nothing is lost by making the accounting complete instead.
  {
    long long mine = footprint(), mx = 0, sum = 0;
    MPI_Allreduce(&mine, &mx, 1, MPI_LONG_LONG, MPI_MAX, universe_);
    MPI_Allreduce(&mine, &sum, 1, MPI_LONG_LONG, MPI_SUM, universe_);
    if (mem_cap_bytes > 0 && mx > mem_cap_bytes) {
      if (my_urank_ == 0)
        std::fprintf(stderr,
                     "RBDMK RELAY MEMORY CAP FATAL: the relay's epoch buffers need %lld B on the "
                     "worst rank (%lld B summed over %d ranks), above the cap of %lld B. Lower "
                     "the registered bounds, raise the cap, or use fewer lanes.\n",
                     mx, sum, usize_, mem_cap_bytes);
      std::fflush(stderr);
      MPI_Barrier(universe_);
      relay_abort("MEMORY CAP FATAL (see rank 0's diagnosis above)");
    }
  }

  // ---- [CF-7] the D11 EDGE columns for the three stage phases -------------
  // Structural, epoch-static, and free -- exactly like the up/lat/down edge
  // counts the leaf transport copies in at schedule-build time. Without them
  // Task 4 cannot print the D11 edge column for the relay stages at all, and
  // check_locality_accounting()'s edges half would be vacuously 0 == 0.
  //   G: my sends -- one LOCAL edge if self-G, the rest intra-node by
  //      construction (Stage G never leaves the node).
  //   T: my trunk sends -- all inter-node by construction.
  //   D: my forwards as a deputy -- one LOCAL edge if self-D, the rest intra.
  // edges_local + edges_remote is the registered edge count; edges_intra +
  // edges_inter == edges_remote, which is the invariant the gate checks.
  //
  // Held in members and RE-APPLIED at every begin(), because RbdmkTreePhase::
  // reset() (which reset_phase_stats() and every per-step stats reset call)
  // zeroes them along with the per-step counters -- an epoch-static column has
  // to be re-stamped after each reset, exactly as the leaf transport re-stamps
  // up/lat/down's edge counts every step.
  ecnt_[0][0] = has_self_g_ ? 1 : 0;
  ecnt_[0][1] = (long long) g_send_.size();
  ecnt_[0][2] = ecnt_[0][1];
  ecnt_[0][3] = 0;
  ecnt_[1][0] = 0;
  ecnt_[1][1] = (long long) t_send_.size();
  ecnt_[1][2] = 0;
  ecnt_[1][3] = ecnt_[1][1];
  ecnt_[2][0] = has_self_d_ ? 1 : 0;
  ecnt_[2][1] = (long long) n_d_send_mpi();
  ecnt_[2][2] = ecnt_[2][1];
  ecnt_[2][3] = 0;
  apply_edge_counts();

  epoch_valid_ = true;
  state_ = IDLE;
}

long long RbdmkNodeRelay::footprint() const
{
  long long w = (long long) self_g_buf_.capacity();
  for (const GSend &x : g_send_) w += (long long) x.buf.capacity();
  for (const GRecv &x : g_recv_) w += (long long) x.buf.capacity();
  for (const TSend &x : t_send_) w += (long long) x.buf.capacity();
  for (const TRecv &x : t_recv_) w += (long long) x.buf.capacity();
  for (const DSend &x : d_send_) w += (long long) x.buf.capacity();
  for (const DRecv &x : d_recv_) w += (long long) x.buf.capacity();
  long long b = 8 * w;
  for (const Bundle &x : bundles_) {
    b += (long long) (x.sec.capacity() + x.blk.capacity() + x.refd.capacity() +
                      x.idx.key.capacity()) *
        8;
    b += (long long) x.keys.capacity() * (long long) sizeof(std::pair<long long, long long>);
    b += (long long) (x.idx.slot.capacity() + x.idx.gen_at.capacity()) * 4;
  }
  for (const std::vector<GroupRef> &v : per_t_)
    b += (long long) v.capacity() * (long long) sizeof(GroupRef);
  for (const std::vector<SecRef> &v : dsec_)
    b += (long long) v.capacity() * (long long) sizeof(SecRef);
  for (const std::vector<BlkRef> &v : dblk_)
    b += (long long) v.capacity() * (long long) sizeof(BlkRef);
  b += (long long) dhere_.capacity() * (long long) sizeof(BlkRef);
  b += (long long) dhere_idx_.key.capacity() * 8;
  b += (long long) (dhere_idx_.slot.capacity() + dhere_idx_.gen_at.capacity()) * 4;
  b += (long long) (tidx_.capacity() + cidx_.capacity()) * 4;
  b += (long long) dtaken_.capacity() * 4;
  return b;
}

// ---------------------------------------------------------------------------
// D4 STEP 1 -- begin(phase): the drain gate, then prepost EVERYTHING
// ---------------------------------------------------------------------------
void RbdmkNodeRelay::begin(int phase_id)
{
  if (!epoch_valid_) die("STEP FATAL: begin() before set_epoch()");
  // THE CONTRACT GATE [C5]. A live request here means the previous phase was
  // left without finish(), i.e. two phases' traffic would overlap on edges
  // whose receive counts are epoch-static. Fail loudly instead.
  if (live_requests() != 0)
    die("LIVE REQUESTS FATAL: begin(phase %d) with %d live MPI request(s) from phase %d -- "
        "finish() must drain every phase before the next one starts (D4 step 6 / drain "
        "contract [C5])",
        phase_id, live_requests(), phase_);
  if (state_ != IDLE) die("STEP FATAL: begin(phase %d) while state=%d", phase_id, (int) state_);
  if (phase_id < 0 || phase_id >= kRelayMaxPhases)
    die("PHASE ID FATAL: phase %d outside [0,%d) -- the per-stage tag ranges are that wide",
        phase_id, kRelayMaxPhases);
  phase_ = phase_id;
  state_ = STAGING;
  ++cnt_.phases;
  for (Bundle &b : bundles_) b.clear();
  // [CF-3] the per-edge step accounting resets with the bundles.
  for (OutEdge &e : out_edge_of_dst_) {
    e.bytes = 0;
    e.nsections = 0;
    e.nrefs = 0;
  }
  self_g_words_ = 0;
  // THE STAGE PHASES ACCUMULATE OVER THE RUN (Sec.19 wants run totals, and
  // nothing resets them per step the way the direct path's phases are reset) --
  // with ONE exception: the stats-only per-message PEER LISTS are the only
  // container here whose size grows with the STEP COUNT rather than with the
  // schedule, so they are emptied per phase (capacity kept). Everything else is
  // a scalar or a size->count map over the few distinct packet sizes a schedule
  // produces. Without this a long stats-on campaign run would carry one entry
  // per relay message per step for the whole run, for a list this task's
  // printer does not even read.
  if (stats_on_) {
    RbdmkTreePhase *ph3[3] = {&pstats_->g, &pstats_->t, &pstats_->d};
    for (int s = 0; s < 3; ++s) {
      ph3[s]->peers_send_seen.clear();
      ph3[s]->peers_recv_seen.clear();
    }
  }

  const double t0 = stats_on_ ? MPI_Wtime() : 0.0;
  // Prepost ALL epoch-registered MPI receives for this phase, at every stage
  // this rank participates in. LOCAL (self-G / self-D) edges are deliberately
  // absent: a memcpy handoff has no message, so no receive is posted and no
  // matching send is owed [D4 edge classification].
  //
  // This is the step the deadlock argument rests on: once every receive is
  // posted before anybody blocks, and every registered MPI edge carries
  // exactly one packet per phase (EMPTY included), no rank's completion can
  // depend on another rank's step-time decision -- the O2 argument, inherited
  // stage by stage.
  for (size_t i = 0; i < g_recv_.size(); ++i)
    MPI_Irecv(g_recv_[i].buf.data(), (int) g_recv_[i].cap_words, MPI_LONG_LONG,
              g_recv_[i].src_nrank, TAG_G + phase_, node_comm_, &g_recv_req_[i]);
  for (size_t i = 0; i < t_recv_.size(); ++i)
    MPI_Irecv(t_recv_[i].buf.data(), (int) t_recv_[i].cap_words, MPI_LONG_LONG,
              t_recv_[i].lane_urank, TAG_T + phase_, trunk_comm_, &t_recv_req_[i]);
  for (size_t i = 0; i < d_recv_.size(); ++i)
    MPI_Irecv(d_recv_[i].buf.data(), (int) d_recv_[i].cap_words, MPI_LONG_LONG,
              d_recv_[i].deputy_nrank, TAG_D + phase_, node_comm_, &d_recv_req_[i]);
  // The caller's DIRECT same-node receives belong to this same phase window
  // (D4's bypass ordering, [R5-fix]) but NOT to the relay: they travel on the
  // phase's existing direct-path tags on the universe communicator, which the
  // relay never touches. The caller posts them here and drains them in its own
  // finish() window -- documented in the header's drain contract.
  if (stats_on_) pstats_->g.t_post += MPI_Wtime() - t0;
  // first_post_ns / last_complete_ns (D14) stay 0 here: the relay holds no
  // RbdmkClockCalib, and a calibrated timestamp without its uncertainty is
  // exactly the claim D14 forbids. Task 4 wires a calib in if it wants the
  // cross-rank timeline columns for the relay stages too.
}

// ---------------------------------------------------------------------------
// staging
// ---------------------------------------------------------------------------
void RbdmkNodeRelay::stage(int dst_grank, const void *section, size_t n,
                           const long long *block_refs, int nrefs)
{
  if (state_ != STAGING) die("STEP FATAL: stage() outside begin()/flush() (state=%d)", (int) state_);
  // The out-edge must have been registered this epoch: an unregistered edge
  // has no lane, no trunk edge and no capacity anywhere downstream.
  const auto it = std::lower_bound(out_edge_of_dst_.begin(), out_edge_of_dst_.end(), dst_grank,
                                   [](const OutEdge &e, int g) { return e.dst_grank < g; });
  if (it == out_edge_of_dst_.end() || it->dst_grank != dst_grank)
    die("UNREGISTERED EDGE FATAL: stage() to grank %d, which was not registered as an out-edge "
        "this epoch",
        dst_grank);
  // [CF-3] PER-EDGE BOUND ENFORCEMENT, AT THE CULPRIT. Without it an
  // over-staging caller is caught by whichever packet's capacity runs out
  // first -- a CAPACITY FATAL naming a G/T/D buffer, several hops from the
  // edge that actually exceeded its registered bound. Section and reference
  // counts are exact here; the byte bound needs the referenced blocks' sizes
  // and is therefore checked in flush(), per edge, once they are all staged.
  OutEdge &oe = *it;
  if (oe.nsections + 1 > oe.max_sections)
    die("EDGE BOUND FATAL: stage() to grank %d is section %d, past the max_sections=%d registered "
        "for that edge this epoch",
        dst_grank, oe.nsections + 1, oe.max_sections);
  if (oe.nrefs + nrefs > oe.max_refs)
    die("EDGE BOUND FATAL: stage() to grank %d brings this phase's block references to %d, past "
        "the max_refs=%d registered for that edge this epoch",
        dst_grank, oe.nrefs + nrefs, oe.max_refs);
  ++oe.nsections;
  oe.nrefs += nrefs;
  oe.bytes += (long long) n;
  Bundle &b = bundles_[(size_t) oe.out_idx];
  const double t0 = stats_on_ ? MPI_Wtime() : 0.0;
  // Section frame [C1][R4]: {src_grank, dst_grank, nbytes, nrefs, refs[]}.
  b.sec.push_back(my_grank_);
  b.sec.push_back(dst_grank);
  b.sec.push_back((long long) n);
  b.sec.push_back(nrefs);
  for (int k = 0; k < nrefs; ++k) {
    b.sec.push_back(block_refs[k]);
    b.refd.push_back(block_refs[k]);
  }
  const size_t nw = words_of((long long) n);
  const size_t at = b.sec.size();
  b.sec.resize(at + nw, 0);
  if (n) std::memcpy(b.sec.data() + at, section, n);
  ++b.nsections;
  ++cnt_.staged_sections;
  if (stats_on_) pstats_->g.t_pack += MPI_Wtime() - t0;
}

void RbdmkNodeRelay::stage_block(int dst_node, long long block_key, const void *data, size_t n)
{
  if (state_ != STAGING)
    die("STEP FATAL: stage_block() outside begin()/flush() (state=%d)", (int) state_);
  if (dst_node < 0 || dst_node >= nnodes_ || out_node_index_[(size_t) dst_node] < 0)
    die("UNREGISTERED NODE FATAL: stage_block() for node %d, which has no registered out-edge "
        "this epoch",
        dst_node);
  Bundle &b = bundles_[(size_t) out_node_index_[(size_t) dst_node]];
  ++cnt_.staged_blocks;
  // [C4] DEDUP: one copy per (this rank -> destination node, phase), however
  // many of that node's consumers reference it. This is the whole point of the
  // relay's payload story -- coalescing messages without deduplicating payload
  // would leave the bytes untouched.
  //
  // [CF-1] An O(1) INDEX LOOKUP, not Task 3's linear scan over b.keys. The
  // population here is the blocks ONE rank sends to ONE node in one phase --
  // ~26 at the locked np=768 lateral geometry (where a linear scan wins
  // outright), but for the FUSED SCATTER it is the union of every
  // consumer-on-that-node's delivered leaves, which at production rank counts
  // is hundreds to thousands. The scan was O(blocks^2) per bundle per phase;
  // the index is epoch-allocated and generation-stamped, so it costs one
  // multiply and (typically) one probe, and nothing per phase.
  {
    const int slot = b.idx.find(block_key);
    if (slot >= 0) {
      if (b.keys[(size_t) slot].second != (long long) n)
        die("BLOCK LENGTH FATAL: key %lld re-staged for node %d with %zu bytes, first staged with "
            "%lld -- a repeated key must be the same block",
            block_key, dst_node, n, b.keys[(size_t) slot].second);
      ++cnt_.dedup_hits;
      return;
    }
  }
  if (b.nblocks >= b.max_blocks)
    die("NODE BLOCK BOUND FATAL: node %d has already been staged %d distinct blocks this phase, "
        "the sum of the max_refs its out-edges registered -- the dedup index and every downstream "
        "capacity are sized from that bound",
        dst_node, b.nblocks);
  const double t0 = stats_on_ ? MPI_Wtime() : 0.0;
  b.blk.push_back(block_key);
  b.blk.push_back((long long) n);
  const size_t nw = words_of((long long) n);
  const size_t at = b.blk.size();
  b.blk.resize(at + nw, 0);
  if (n) std::memcpy(b.blk.data() + at, data, n);
  b.idx.note(block_key, (int) b.keys.size());
  b.keys.push_back({block_key, (long long) n});
  ++b.nblocks;
  if (stats_on_) pstats_->g.t_pack += MPI_Wtime() - t0;
}

// ---------------------------------------------------------------------------
// D4 STEP 2 / 3 -- flush(): self-G handoff, G sends, then (lane ranks) the
// G completion -> trunk build -> T sends chain
// ---------------------------------------------------------------------------
void RbdmkNodeRelay::build_self_g()
{
  // The SELF-G LOCAL EDGE: my own groups for destination nodes whose lane is
  // me. Serialized into exactly the same G-packet shape a wire packet has, so
  // the trunk builder has ONE code path -- but it is a memcpy, not a message:
  // no MPI call, no request, and nothing counted in g_msgs.
  if (!has_self_g_) return;
  Wtr w(self_g_buf_.data(), self_g_buf_.size(), "self-G handoff");
  w.w(MAGIC_G);
  w.w(phase_);
  w.w(my_grank_);
  const size_t ng_slot = w.n();
  w.w(0);
  const size_t words_slot = w.n();
  w.w(0);
  long long ngroups = 0;
  for (size_t i = 0; i < out_nodes_.size(); ++i) {
    if (!out_nodes_[i].local) continue;
    const Bundle &b = bundles_[i];
    const size_t gstart = w.n();
    w.w(out_nodes_[i].dst_node);
    w.w(my_grank_);
    w.w(b.nblocks);
    w.w(b.nsections);
    const size_t gw_slot = w.n();
    w.w(0);
    w.ww(b.blk.data(), b.blk.size());
    w.ww(b.sec.data(), b.sec.size());
    *w.slot(gw_slot) = (long long) (w.n() - gstart);
    ++ngroups;
  }
  *w.slot(ng_slot) = ngroups;
  *w.slot(words_slot) = (long long) w.n();
  self_g_words_ = w.n();
  ++cnt_.g_local;
  cnt_.g_local_bytes += (long long) (8 * self_g_words_);
  note_send(RbdmkRelayStage::G, my_urank_, (long long) (8 * self_g_words_));
  note_recv(RbdmkRelayStage::G, my_urank_, (long long) (8 * self_g_words_));
}

void RbdmkNodeRelay::flush()
{
  if (state_ != STAGING) die("STEP FATAL: flush() outside a staging phase (state=%d)", (int) state_);

  // Source-side sanity, in ONE walk of each bundle's serialized sections:
  //   * every referenced key resolves to a staged block (DANGLING REF) -- now
  //     an O(1) index lookup per reference [CF-1] instead of Task 3's linear
  //     scan over every staged key, which was O(blocks^2) per bundle and is
  //     the fused scatter's largest bundle population, not the lateral's ~26;
  //   * every staged block is referenced by some section (UNREFERENCED BLOCK);
  //   * [CF-3] each OUT-EDGE's actual bytes -- its section payload plus the
  //     bytes of every block it references, counted once per referencing edge,
  //     which is exactly D7 step 4's definition of max_bytes -- are inside the
  //     bound that edge registered. This is the check that makes an
  //     over-staging caller fail naming its own edge.
  for (size_t i = 0; i < bundles_.size(); ++i) {
    Bundle &b = bundles_[i];
    if (b.keys.empty() && b.refd.empty()) continue;
    // Walk the section stream: {src, dst, nbytes, nrefs} refs[] payload.
    size_t at = 0;
    while (at < b.sec.size()) {
      const long long dst = b.sec[at + 1];
      const long long nbytes = b.sec[at + 2];
      const long long nrefs = b.sec[at + 3];
      long long refbytes = 0;
      for (long long k = 0; k < nrefs; ++k) {
        const long long key = b.sec[at + SEC_HDR + (size_t) k];
        const int slot = b.idx.find(key);
        if (slot < 0)
          die("DANGLING REF FATAL: a section for node %d references block key %lld, which was never "
              "stage_block()ed for that node",
              out_nodes_[i].dst_node, key);
        refbytes += b.keys[(size_t) slot].second;
      }
      const auto it = std::lower_bound(out_edge_of_dst_.begin(), out_edge_of_dst_.end(), (int) dst,
                                       [](const OutEdge &e, int g) { return e.dst_grank < g; });
      if (it != out_edge_of_dst_.end() && it->dst_grank == (int) dst) {
        const long long want = nbytes + refbytes;
        if (want > it->max_bytes)
          die("EDGE BOUND FATAL: the section staged for grank %d needs %lld B (payload %lld + %lld "
              "B of referenced blocks) but that edge registered max_bytes=%lld this epoch -- "
              "max_bytes is the section payload plus the bytes of every block it references, "
              "counted once per referencing edge [D7 step 4]",
              (int) dst, want, nbytes, refbytes, it->max_bytes);
      }
      at += SEC_HDR + (size_t) nrefs + words_of(nbytes);
    }
    std::sort(b.refd.begin(), b.refd.end());
    b.refd.erase(std::unique(b.refd.begin(), b.refd.end()), b.refd.end());
    for (const auto &kv : b.keys)
      if (!std::binary_search(b.refd.begin(), b.refd.end(), kv.first))
        die("UNREFERENCED BLOCK FATAL: block key %lld was staged for node %d but no section "
            "references it -- its bytes are outside every edge bound",
            kv.first, out_nodes_[i].dst_node);
  }

  // ---- D4 step 2: self-G by local handoff, then ALL G sends --------------
  build_self_g();
  double t0 = stats_on_ ? MPI_Wtime() : 0.0;
  for (size_t i = 0; i < g_send_.size(); ++i) {
    GSend &gs = g_send_[i];
    Wtr w(gs.buf.data(), (size_t) gs.cap_words, "G send");
    w.w(MAGIC_G);
    w.w(phase_);
    w.w(my_grank_);
    const size_t ng_slot = w.n();
    w.w(0);
    const size_t words_slot = w.n();
    w.w(0);
    long long ngroups = 0, nsec = 0, nblk = 0;
    for (int idx : gs.out_idx) {
      const Bundle &b = bundles_[(size_t) idx];
      const size_t gstart = w.n();
      w.w(out_nodes_[(size_t) idx].dst_node);
      w.w(my_grank_);
      w.w(b.nblocks);
      w.w(b.nsections);
      const size_t gw_slot = w.n();
      w.w(0);
      w.ww(b.blk.data(), b.blk.size());
      w.ww(b.sec.data(), b.sec.size());
      *w.slot(gw_slot) = (long long) (w.n() - gstart);
      ++ngroups;
      nsec += b.nsections;
      nblk += b.nblocks;
    }
    *w.slot(ng_slot) = ngroups;
    *w.slot(words_slot) = (long long) w.n();
    // ONE PACKET PER REGISTERED MPI EDGE PER PHASE -- EMPTY INCLUDED [R1].
    // A phase in which this source staged nothing for any of this lane's
    // destination nodes still sends its header: the lane's receive count is a
    // pure function of the EPOCH, so a skipped send is a receive that can
    // never complete. This is the concrete form of the O2 inheritance
    // (see D4's per-phase state machine, step 2).
    MPI_Isend(gs.buf.data(), (int) w.n(), MPI_LONG_LONG, gs.lane_nrank, TAG_G + phase_, node_comm_,
              &g_send_req_[i]);
    ++cnt_.g_msgs;
    cnt_.g_bytes += (long long) (8 * w.n());
    if (nsec == 0 && nblk == 0) ++cnt_.g_empty;
    note_send(RbdmkRelayStage::G, gs.lane_urank, (long long) (8 * w.n()));
  }
  if (stats_on_) pstats_->g.t_post += MPI_Wtime() - t0;

  // ---- D4 step 3: lane ranks complete G, build trunks, post ALL T sends --
  // Ordering is load-bearing: every G send above is POSTED before this rank
  // blocks on its own G receives, and G senders never block on T or D
  // progress, so two lane ranks can never wait on each other's gather
  // traffic (D4's own deadlock note).
  t0 = stats_on_ ? MPI_Wtime() : 0.0;
  wait_all(g_recv_req_, "G-recv");
  if (stats_on_) pstats_->g.t_wait += MPI_Wtime() - t0;
  for (const GRecv &gr : g_recv_) {
    ++cnt_.g_recv;
    const long long bytes = 8 * gr.buf[4];    // the packet's own declared length
    note_recv(RbdmkRelayStage::G, gr.src_urank, bytes);
  }
  build_trunk();
  state_ = FLUSHED;
}

void RbdmkNodeRelay::build_trunk()
{
  // [CF-10] A rank with NO trunk edges must also have gathered nothing: it is
  // not a lane for any destination node, so no source rank should have routed a
  // group to it. Task 3 returned early here, which would have silently dropped
  // any group that DID arrive -- the exact shape of failure D6's pure lane
  // function is supposed to make impossible, and therefore the one worth
  // asserting rather than assuming.
  if (t_send_.empty()) {
    long long groups = 0;
    if (has_self_g_ && self_g_words_) groups += self_g_buf_[3];
    for (const GRecv &gr : g_recv_) groups += gr.buf[3];
    if (groups != 0)
      die("ROUTING FATAL: I hold no trunk edge, yet %lld gathered group(s) were routed to me as a "
          "lane -- the lane function (D6) must have been evaluated inconsistently",
          groups);
    return;
  }
  const double t0 = stats_on_ ? MPI_Wtime() : 0.0;
  // Index every gathered group (self-G handoff first, then each received G
  // packet) by destination node, keeping the SOURCE RANK so the trunk packet
  // can be laid out in a deterministic, rank-ascending order. Determinism is
  // not cosmetic: it keeps the delivered byte stream a pure function of the
  // schedule, which is what the plan's bitwise transport-identity gate needs.
  //
  // [CF-1] tidx_ and per_t_ are EPOCH scratch (members): the routing table is a
  // pure function of the epoch, and the per-destination group lists only ever
  // clear() between phases, so this function allocates nothing.
  std::vector<int> &tidx = tidx_;
  std::vector<std::vector<GroupRef>> &per_t = per_t_;
  for (std::vector<GroupRef> &v : per_t) v.clear();

  auto scan = [&](const long long *pkt, size_t nwords) {
    Rdr r(pkt, nwords, "gathered G packet");
    if (r.r() != MAGIC_G) die("BAD PACKET FATAL: G packet magic mismatch");
    const long long ph = r.r();
    if (ph != phase_)
      die("PHASE FATAL: a G packet for phase %lld arrived in phase %d -- tags are per phase and "
          "per stage, so this cannot be a cross-match; it is a caller ordering bug",
          ph, phase_);
    const int src = (int) r.r();
    const long long ngroups = r.r();
    r.r();    // declared words (already known)
    for (long long g = 0; g < ngroups; ++g) {
      const size_t at = r.pos();
      const int dst_node = (int) r.r();
      r.r();    // group src_grank == src
      r.r();    // nblocks
      r.r();    // nsections
      const long long gw = r.r();
      if (gw < (long long) GRP_HDR) die("BAD PACKET FATAL: group length %lld", gw);
      r.rw((size_t) gw - GRP_HDR);
      if (dst_node < 0 || dst_node >= nnodes_ || tidx[(size_t) dst_node] < 0)
        die("ROUTING FATAL: gathered a group for destination node %d, for which I hold no trunk "
            "edge -- the lane function (D6) must have been evaluated inconsistently",
            dst_node);
      per_t[(size_t) tidx[(size_t) dst_node]].push_back({src, pkt + at, (size_t) gw});
    }
  };
  if (has_self_g_ && self_g_words_) scan(self_g_buf_.data(), self_g_words_);
  for (const GRecv &gr : g_recv_) scan(gr.buf.data(), (size_t) gr.buf[4]);

  for (size_t i = 0; i < t_send_.size(); ++i) {
    TSend &ts = t_send_[i];
    std::vector<GroupRef> &gs = per_t[i];
    std::sort(gs.begin(), gs.end(),
              [](const GroupRef &a, const GroupRef &b) { return a.src_grank < b.src_grank; });
    Wtr w(ts.buf.data(), (size_t) ts.cap_words, "T send");
    w.w(MAGIC_T);
    w.w(phase_);
    w.w(my_node_);
    w.w(ts.dst_node);
    w.w((long long) gs.size());
    const size_t words_slot = w.n();
    w.w(0);
    long long nsec = 0, nblk = 0;
    for (const GroupRef &g : gs) {
      nblk += g.p[2];
      nsec += g.p[3];
      w.ww(g.p, g.words);
    }
    *w.slot(words_slot) = (long long) w.n();
    cnt_.trunk_blocks += nblk;
    cnt_.trunk_sections += nsec;
    if (nsec == 0 && nblk == 0) ++cnt_.t_empty;
#ifdef RBDMK_RED_NODE_DROP
    // RED-NODE-DROP: suppress this rank's FIRST trunk send. The peer node's
    // deputy has an epoch-static receive posted for it, so the failure shape
    // is a HANG -- which the watchdog (implied by this RED) turns into a fast,
    // named abort. An ordinary completion under this flag is a TEST FAILURE.
    if (i == 0) {
      std::fprintf(stderr, "RBDMK RELAY RED-NODE-DROP: suppressing trunk send to node %d\n",
                   ts.dst_node);
      continue;
    }
#endif
    MPI_Isend(ts.buf.data(), (int) w.n(), MPI_LONG_LONG, ts.deputy_urank, TAG_T + phase_,
              trunk_comm_, &t_send_req_[i]);
    ++cnt_.t_msgs;
    cnt_.t_bytes += (long long) (8 * w.n());
    note_send(RbdmkRelayStage::T, ts.deputy_urank, (long long) (8 * w.n()));
  }
  if (stats_on_) pstats_->t.t_pack += MPI_Wtime() - t0;
}

// ---------------------------------------------------------------------------
// D4 STEP 4 / 5 -- deliver(): T completion -> Stage-D forwards -> callbacks
// ---------------------------------------------------------------------------
void RbdmkNodeRelay::build_distribute()
{
  const double t0 = stats_on_ ? MPI_Wtime() : 0.0;
  // Pass 1: route every section of every received trunk packet to its
  // consumer, and collect that consumer's referenced blocks ONCE (the
  // consumer-local directory of [R4]). Block identity is (source rank, key) --
  // the dedup domain D4 names -- so two source ranks that happen to use the
  // same key are never confused for each other.
  //
  // [CF-1] cidx_/dsec_/dblk_ are EPOCH scratch (members), cleared per phase,
  // and Task 3's std::set<std::pair<int,long long>> per consumer is replaced by
  // the dtaken_ stamp array: a source rank's group appears in exactly ONE trunk
  // packet (a rank belongs to one node), so "consumer di already took block b
  // of THIS group" is a flat (di, b) stamp bumped once per group -- the same
  // (source rank, key) dedup domain, with no allocation and no tree walk.
  std::vector<int> &cidx = cidx_;
  std::vector<std::vector<SecRef>> &dsec = dsec_;
  std::vector<std::vector<BlkRef>> &dblk = dblk_;
  for (std::vector<SecRef> &v : dsec) v.clear();
  for (std::vector<BlkRef> &v : dblk) v.clear();
  std::vector<BlkRef> &here = dhere_;

  for (const TRecv &tr : t_recv_) {
    Rdr r(tr.buf.data(), (size_t) tr.buf[5], "T packet");
    if (r.r() != MAGIC_T) die("BAD PACKET FATAL: T packet magic mismatch");
    const long long ph = r.r();
    if (ph != phase_) die("PHASE FATAL: a T packet for phase %lld arrived in phase %d", ph, phase_);
    const int src_node = (int) r.r();
    const int dst_node = (int) r.r();
    if (src_node != tr.src_node || dst_node != my_node_)
      die("MISROUTE FATAL: trunk packet says %d->%d, expected %d->%d", src_node, dst_node,
          tr.src_node, my_node_);
    const long long ngroups = r.r();
    r.r();
    for (long long g = 0; g < ngroups; ++g) {
      const int gnode = (int) r.r();
      const int gsrc = (int) r.r();
      const long long nblocks = r.r();
      const long long nsections = r.r();
      r.r();    // group words
      if (gnode != my_node_)
        die("MISROUTE FATAL: a trunk group addressed to node %d arrived on node %d", gnode,
            my_node_);
      // The group's own block directory, in wire order. One stamp generation
      // per group: every (consumer, block-index) pair below is fresh.
      here.clear();
      dhere_idx_.newgen();
      ++dtaken_gen_;
      if (dtaken_gen_ == 0u) {
        std::fill(dtaken_.begin(), dtaken_.end(), 0u);
        dtaken_gen_ = 1u;
      }
      if (nblocks > (long long) dtaken_stride_)
        die("GROUP BOUND FATAL: a trunk group from grank %d carries %lld blocks, past the %d the "
            "registered max_refs of its edges into this node allow",
            gsrc, nblocks, dtaken_stride_);
      for (long long b = 0; b < nblocks; ++b) {
        const long long key = r.r();
        const long long nbytes = r.r();
        const long long *pay = r.rw(words_of(nbytes));
        dhere_idx_.note(key, (int) here.size());
        here.push_back({gsrc, key, nbytes, pay});
      }
      for (long long s = 0; s < nsections; ++s) {
        const size_t at = r.pos();
        const long long ssrc = r.r();
        const long long sdst = r.r();
        const long long nbytes = r.r();
        const long long nrefs = r.r();
        const long long *refs = r.rw((size_t) nrefs);
        r.rw(words_of(nbytes));
        const size_t words = r.pos() - at;
        if (ssrc != gsrc) die("BAD PACKET FATAL: section src %lld != group src %d", ssrc, gsrc);
        const int cu = (sdst >= 0 && sdst < (long long) w2u_.size()) ? w2u_[(size_t) sdst] : -1;
        if (cu < 0 || cidx[(size_t) cu] < 0)
          die("MISROUTE FATAL: a section addressed to grank %lld arrived at node %d's deputy, "
              "which holds no Stage-D edge for it",
              sdst, my_node_);
        const int di = cidx[(size_t) cu];
        dsec[(size_t) di].push_back({gsrc, tr.buf.data() + at, words});
        for (long long k = 0; k < nrefs; ++k) {
          // [CF-1] O(1) against the group's own key index, not Task 3's linear
          // scan over its block directory. The scan was fine at the lateral's
          // ~26 blocks per group and is not fine for the fused scatter, whose
          // group carries the union of every consumer-on-this-node's leaves:
          // total work was (references x blocks), i.e. quadratic in the same
          // population stage_block()'s index was added for.
          const int found = dhere_idx_.find(refs[k]);
          if (found < 0)
            die("MISSING BLOCK FATAL: section from grank %d references block key %lld, which its "
                "trunk group does not carry",
                gsrc, refs[k]);
          unsigned &stamp = dtaken_[(size_t) di * (size_t) dtaken_stride_ + (size_t) found];
          if (stamp == dtaken_gen_) continue;    // this consumer already has it
          stamp = dtaken_gen_;
          dblk[(size_t) di].push_back(here[(size_t) found]);
        }
      }
    }
  }

  // Pass 2: one packet per (deputy -> consumer) per phase [R4], EMPTY
  // included for every registered MPI edge. nsections in the header is the
  // OBLIGATION counted in pass 1, which is what makes the consumer's
  // section-count gate able to see a dropped forward.
  for (size_t i = 0; i < d_send_.size(); ++i) {
    DSend &ds = d_send_[i];
    Wtr w(ds.buf.data(), (size_t) ds.cap_words, "D send");
    w.w(MAGIC_D);
    w.w(phase_);
    w.w(my_grank_);
    w.w(ds.consumer_grank);
    w.w((long long) dblk[i].size());
    w.w((long long) dsec[i].size());
    const size_t words_slot = w.n();
    w.w(0);
    for (const BlkRef &br : dblk[i]) {
      w.w(br.src_grank);
      w.w(br.key);
      w.w(br.nbytes);
      w.ww(br.payload, words_of(br.nbytes));
    }
    for (size_t s = 0; s < dsec[i].size(); ++s) {
#ifdef RBDMK_RED_NODE_DISTRIBUTE
      // RED-NODE-DISTRIBUTE: drop ONE section from the body while the header
      // keeps the obligation count computed in pass 1. The consumer's
      // section-count gate must fire.
      if (i == 0 && s == 0) {
        std::fprintf(stderr,
                     "RBDMK RELAY RED-NODE-DISTRIBUTE: dropping one Stage-D section for grank "
                     "%d\n",
                     ds.consumer_grank);
        continue;
      }
#endif
      w.ww(dsec[i][s].p, dsec[i][s].words);
    }
    *w.slot(words_slot) = (long long) w.n();
    cnt_.d_blocks += (long long) dblk[i].size();
    cnt_.d_sections += (long long) dsec[i].size();
    if (ds.local) {
      // SELF-D: the deputy IS the consumer. A memcpy handoff -- the packet is
      // already in the buffer deliver() will parse; no MPI, no request.
      ++cnt_.d_local;
      cnt_.d_local_bytes += (long long) (8 * w.n());
      // d_empty counts MPI edges only (see the header): the one-packet rule is
      // a statement about MPI edges, and a LOCAL handoff owes nothing.

      note_send(RbdmkRelayStage::D, my_urank_, (long long) (8 * w.n()));
    } else {
      if (dsec[i].empty() && dblk[i].empty()) ++cnt_.d_empty;
      MPI_Isend(ds.buf.data(), (int) w.n(), MPI_LONG_LONG, ds.consumer_nrank, TAG_D + phase_,
                node_comm_, &d_send_req_[i]);
      ++cnt_.d_msgs;
      cnt_.d_bytes += (long long) (8 * w.n());
      note_send(RbdmkRelayStage::D, ds.consumer_urank, (long long) (8 * w.n()));
    }
  }
  if (stats_on_) pstats_->d.t_pack += MPI_Wtime() - t0;
}

void RbdmkNodeRelay::parse_d_packet(const long long *p, size_t nwords, const SectionFn &sfn,
                                    const BlockFn &bfn)
{
  Rdr r(p, nwords, "D packet");
  if (r.r() != MAGIC_D) die("BAD PACKET FATAL: D packet magic mismatch");
  const long long ph = r.r();
  if (ph != phase_) die("PHASE FATAL: a D packet for phase %lld arrived in phase %d", ph, phase_);
  const int deputy = (int) r.r();
  const long long consumer = r.r();
  if (consumer != my_grank_)
    die("MISROUTE FATAL: a Stage-D packet from deputy %d is addressed to grank %lld, not to me",
        deputy, consumer);
  const long long nblocks = r.r();
  const long long nsections = r.r();
  r.r();    // declared words
  // [CF-1] THE CONSUMER-SIDE REF-PRESENCE CHECK IS A DEBUG GATE NOW. Task 3
  // built a std::set<(src,key)> over every delivered block, on every consumer,
  // on every phase -- an allocation and a tree walk per block on the step path,
  // for a property the DEPUTY already enforced when it built the packet (see
  // build_distribute()'s MISSING BLOCK FATAL: a section whose reference its own
  // trunk group does not carry never gets forwarded at all). It is kept, behind
  // -DRBDMK_RELAY_VALIDATE (on in the unit-gate build), because "the deputy
  // checked it" is an argument about code and this is the check that makes it a
  // fact. The SECTION-COUNT gate below is NOT gated -- that one catches a
  // dropped forward, which the deputy by definition cannot catch.
#ifdef RBDMK_RELAY_VALIDATE
  std::set<std::pair<int, long long>> have;
#endif
  for (long long b = 0; b < nblocks; ++b) {
    const int src = (int) r.r();
    const long long key = r.r();
    const long long nbytes = r.r();
    const long long *pay = r.rw(words_of(nbytes));
#ifdef RBDMK_RELAY_VALIDATE
    have.insert({src, key});
#endif
    ++cnt_.delivered_blocks;
    if (bfn) bfn(src, key, pay, (size_t) nbytes);
  }
  for (long long s = 0; s < nsections; ++s) {
    // THE SECTION-COUNT GATE. The header's count is the deputy's obligation,
    // computed while routing; the body is what it actually wrote. A deputy
    // that dropped a forward is caught HERE rather than by whichever consumer
    // later noticed a missing block -- which is why the count is on the wire.
    if (r.exhausted() || r.left() < SEC_HDR)
      die("SECTION COUNT FATAL: Stage-D packet from deputy %d announced %lld sections but the "
          "body ran out after %lld -- a Stage-D forward was dropped",
          deputy, nsections, s);
    const int src = (int) r.r();
    const long long dst = r.r();
    const long long nbytes = r.r();
    const long long nrefs = r.r();
    const long long *refs = r.rw((size_t) nrefs);
    const long long *pay = r.rw(words_of(nbytes));
    if (dst != my_grank_)
      die("MISROUTE FATAL: a section addressed to grank %lld was delivered to me (%d)", dst,
          my_grank_);
#ifdef RBDMK_RELAY_VALIDATE
    for (long long k = 0; k < nrefs; ++k)
      if (!have.count({src, refs[k]}))
        die("MISSING BLOCK FATAL: delivered section from grank %d references block key %lld, "
            "which its Stage-D packet does not carry",
            src, refs[k]);
#endif
    ++cnt_.delivered_sections;
    if (sfn) sfn(src, pay, (size_t) nbytes, refs, (int) nrefs);
  }
}

void RbdmkNodeRelay::deliver(const SectionFn &section_cb, const BlockFn &block_cb)
{
  if (state_ != FLUSHED)
    die("STEP FATAL: deliver() must follow flush() in the same phase (state=%d)", (int) state_);
  // ---- D4 step 4: deputies complete T, then post ALL D forwards ----------
  double t0 = stats_on_ ? MPI_Wtime() : 0.0;
  wait_all(t_recv_req_, "T-recv");
  if (stats_on_) pstats_->t.t_wait += MPI_Wtime() - t0;
  for (const TRecv &tr : t_recv_) {
    ++cnt_.t_recv;
    note_recv(RbdmkRelayStage::T, tr.lane_urank, 8 * tr.buf[5]);
  }
  build_distribute();

  // ---- D4 step 5: consumers complete D receives and invoke callbacks -----
  t0 = stats_on_ ? MPI_Wtime() : 0.0;
  wait_all(d_recv_req_, "D-recv");
  if (stats_on_) pstats_->d.t_wait += MPI_Wtime() - t0;
  t0 = stats_on_ ? MPI_Wtime() : 0.0;
  // Self-D first (a memcpy handoff has already "arrived"), then the wire
  // packets in registered order -- a deterministic delivery order.
  for (const DSend &ds : d_send_)
    if (ds.local) {
      note_recv(RbdmkRelayStage::D, my_urank_, 8 * ds.buf[6]);
      parse_d_packet(ds.buf.data(), (size_t) ds.buf[6], section_cb, block_cb);
    }
  for (const DRecv &dr : d_recv_) {
    ++cnt_.d_recv;
    note_recv(RbdmkRelayStage::D, dr.deputy_urank, 8 * dr.buf[6]);
    parse_d_packet(dr.buf.data(), (size_t) dr.buf[6], section_cb, block_cb);
  }
  if (stats_on_) pstats_->d.t_unpack += MPI_Wtime() - t0;
  state_ = DELIVERED;
}

// ---------------------------------------------------------------------------
// D4 STEP 6 -- finish(): drain every stage, assert zero live requests
// ---------------------------------------------------------------------------
void RbdmkNodeRelay::finish()
{
  if (state_ == IDLE) die("STEP FATAL: finish() without a phase in flight");
  const double t0 = stats_on_ ? MPI_Wtime() : 0.0;
  // Receives first: a caller that skipped deliver() (a contract violation the
  // header names, but one this drain must still not deadlock on if the peers
  // did their sends) would otherwise leave them posted.
  wait_all(g_recv_req_, "finish G-recv");
  wait_all(t_recv_req_, "finish T-recv");
  wait_all(d_recv_req_, "finish D-recv");
  wait_all(g_send_req_, "finish G-send");
  wait_all(t_send_req_, "finish T-send");
  wait_all(d_send_req_, "finish D-send");
  if (stats_on_) pstats_->d.t_wait += MPI_Wtime() - t0;
  if (live_requests() != 0)
    die("DRAIN FATAL: finish() left %d live MPI request(s) -- the drain contract requires every "
        "stage's requests to be complete before the phase ends [C5]",
        live_requests());
  state_ = IDLE;
}

}    // namespace LAMMPS_NS
