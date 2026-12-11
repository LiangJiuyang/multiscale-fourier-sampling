#ifndef LMP_RBDMK_NODERELAY_H
#define LMP_RBDMK_NODERELAY_H

// RbdmkNodeRelay -- the three-stage node-aggregation transport for the tree
// backend (docs/superpowers/plans/2026-08-10-tree-comm-opt.md, D4/D6/D7/D13).
//
// WHAT IT IS. A reusable, physics-free, LAMMPS-free MPI transport that takes
// the SAME logical content the direct per-rank path carries (per logical edge
// producer rank -> consumer rank: one metadata "section" plus the payload
// blocks that section references) and moves it as
//
//   Stage G (gather, intra-node)     source rank -> its node's lane rank
//   Stage T (trunk, inter-node)      lane rank   -> peer node's deputy rank
//   Stage D (distribute, intra-node) deputy rank -> consumer rank
//
// so that off-node traffic scales with #(source rank -> destination NODE)
// trunk packets carrying per-node-DEDUPLICATED payload, instead of with raw
// rank-pair message multiplicity (plan Sec.5). It is a TRANSPORT: it never
// looks inside a section, never touches a block's bytes, and delivers exactly
// the bytes it was given -- which is what makes the plan's bitwise
// numerical-identity gate achievable for its consumers.
//
// SAME-NODE TRAFFIC NEVER ENTERS THE RELAY [R5/D4 bypass rule]. An edge whose
// two endpoints share a node is REJECTED at registration (a diagnosable
// abort, not a silent reroute): the caller keeps it on the existing direct
// per-rank path. The relay carries inter-node traffic only, so the phase's
// direct same-node sends/receives remain the CALLER's to post and to drain --
// see the drain contract below.
//
// ---------------------------------------------------------------------------
// EPOCH VS STEP [C1][C2][C5]
// ---------------------------------------------------------------------------
// set_epoch() is collective over the universe communicator and does all the
// agreement, all the sizing and all the allocation ONCE per epoch (per
// schedule rebuild). After it returns, every receive this rank will ever post
// is known, sized and matched by construction; a step-time call can add a
// message to a registered edge but can never create or remove an edge. That
// epoch-static two-sided receive graph is the whole basis of the
// deadlock-freedom argument (D4 step 1, D7 step 4) and of the
// one-packet-per-edge-per-phase rule below.
//
// A "phase" is one begin()/flush()/deliver()/finish() cycle carrying one
// logically independent exchange -- the fused two-channel scatter is ONE
// phase; lateral is one phase per (channel, level). phase_id maps injectively
// to the tag used at each stage, so a slow phase can never cross-match the
// next one (D4 phase identity), and the relay's own communicators are
// duplicates (D13/R2), so relay traffic can never cross-match the universe's
// direct-path traffic either.
//
// THE FIXED PER-PHASE ORDER (D4 steps 1-6; each step is commented at its
// implementation site in rbdmk_noderelay.cpp with the same numbering, so a
// reviewer can diff code against design):
//   1. begin(phase_id)   assert zero live requests; prepost ALL epoch-
//                        registered MPI receives for this phase at every
//                        stage this rank participates in (G, T, D).
//   2. flush() part 1    satisfy self-G by local handoff; post all G sends.
//   3. flush() part 2    lane ranks: complete G receives, build trunk
//                        payloads, post all T sends.
//   4. deliver() part 1  deputies: complete T receives, post all Stage-D
//                        forwards (self-D by local handoff).
//   5. deliver() part 2  consumers: complete D receives, invoke callbacks.
//   6. finish()          complete every remaining request of all three
//                        stages; assert zero live requests.
// No completion at any step depends on a decision another rank makes at step
// time, because (a) every receive is preposted in step 1, and (b) every
// registered MPI edge at every stage carries EXACTLY ONE packet per phase --
// EMPTY if the phase staged nothing for it. That is the property the O2
// deadlock-freedom argument is inherited from, and it is why an empty packet
// is mandatory rather than an optimization to skip.
//
// LOCAL VS MPI EDGES [D4 edge classification]. A relay edge whose two
// endpoints are the SAME rank (self-G: the source rank IS its own lane for
// that destination node; self-D: the deputy IS the consumer) is a LOCAL edge:
// a memcpy handoff, NEVER an MPI message. LOCAL edges are excluded from both
// the posted-receive sets and the one-packet-per-edge rule -- no receive is
// ever posted for one, so no matching send is owed. (This is the resolution
// of the rev3 self-G ambiguity, quoted verbatim from D4.)
//
// DRAIN CONTRACT [C5]. Every participant calls begin/flush/deliver/finish in
// that order, every phase, and finish() before leaving the phase. begin()
// asserts zero live requests, so a caller that forgot finish() fails loudly
// at its next phase instead of silently overlapping two phases' traffic.
// set_epoch() asserts the same before tearing down schedules. deliver() is
// MANDATORY even for a rank with nothing to deliver: it is where a deputy
// posts its Stage-D forwards, and skipping it strands every consumer on that
// node.
//
// ---------------------------------------------------------------------------
// WHAT THE CALLER OWES, AND WHAT IT GETS
// ---------------------------------------------------------------------------
// At epoch time the caller registers, from the schedule, its logical
// out-edges and in-edges with byte/section/ref BOUNDS (both endpoints of
// every logical edge already know it -- a property of the shipped leaf
// schedule and of build_lateral()'s need/give symmetry, D7 step 2). The two
// endpoints MUST register identical bounds for the same logical edge: every
// buffer capacity in the pipeline is computed from those bounds on both sides
// independently, and the epoch signature cross-check (D7's debug
// cross-check, on by default here because it is epoch-time, not hot-path)
// is what turns "must" into "is".
//
// At step time the caller stages, per logical out-edge, one metadata SECTION
// plus the channel-qualified BLOCK keys that section references, and stages
// each block ONCE per destination node (stage_block dedups repeated keys).
// On the consumer side deliver() hands back, per delivered packet, first
// every block (with its (source rank, key) identity) and then every section
// with its reference list -- so the consumer can resolve refs against
// pointers into the relay's own receive storage, which stays valid until the
// next begin()/set_epoch(). That immutability window is what D5's stable
// lateral receive arena needs.
//
// ---------------------------------------------------------------------------
// WIRE FORMAT (all packets are self-describing; every field is a long long,
// every payload is padded to 8 bytes, so nothing is ever misaligned)
// ---------------------------------------------------------------------------
//   group   (one source rank's contribution to one destination node)
//           [dst_node, src_grank, nblocks, nsections, words]
//           nblocks  x [key, nbytes] + payload
//           nsections x [src_grank, dst_grank, nbytes, nrefs] + refs[] + payload
//   G packet  [MAGIC_G, phase, src_grank, ngroups, words] + groups
//   T packet  [MAGIC_T, phase, src_node, dst_node, ngroups, words] + groups
//   D packet  [MAGIC_D, phase, deputy_grank, consumer_grank, nblocks,
//              nsections, words]
//             nblocks  x [src_grank, key, nbytes] + payload
//             nsections x [src_grank, dst_grank, nbytes, nrefs] + refs[] + payload
// The SECTION frame is the plan's own {src_grank, dst_grank, nbytes, nrefs,
// refs[]} [C1][R4]. Blocks in a D packet carry src_grank explicitly because a
// consumer-local directory merges blocks from several source ranks, and block
// identity is (source rank, key) -- the dedup domain D4 names
// ("once per source rank -> destination node").
#include <mpi.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace LAMMPS_NS {

class RbdmkNodeMap;
// Stage stats live in RbdmkTreePhase objects so Task 4 can print them with the
// EXISTING printers. Forward-declared, never included: rbdmk_tree_comm.h is
// where the production consumer of this class lives, and including it here
// would create the include cycle that consumer would then have to break.
struct RbdmkTreePhase;
struct RbdmkRelayStats;

// One logical edge's registration. `grank` is the OTHER endpoint's WORLD
// global rank -- identity, per the D8/R7 dual-id rule: node mapping,
// diagnostics and section framing all key on the world grank, and only the
// MPI call argument is ever a communicator-local rank.
//
// THE BOUNDS ARE PER LOGICAL EDGE, PER PHASE, and they must be identical on
// both endpoints (see the header note above):
//   max_bytes     section payload + the bytes of every block that section
//                 references. Deduplication only ever makes the actual
//                 traffic smaller, so counting a shared block once per
//                 referencing edge is a saturating (safe) bound -- exactly
//                 D7 step 4's "saturating aggregate byte bounds".
//   max_sections  sections this edge may stage in one phase (1 for the
//                 envelope protocol; a bound, not a promise).
//   max_refs      TOTAL block references over those sections.
// The defaults describe the common case: one section, no blocks.
struct RbdmkRelayEdge {
  int grank = -1;
  long long max_bytes = 0;
  int max_sections = 1;
  int max_refs = 0;
};

enum class RbdmkRelayStage { G = 0, T = 1, D = 2 };

// ALWAYS-ON relay accounting (not gated by set_stats): every field is a
// scalar increment at a per-message site, which is negligible next to the
// serialization that surrounds it, and the unit gates assert on these
// directly -- a counter that only exists under a stats flag could not be
// used to prove "this LOCAL edge sent no MPI message" in a default build.
// The RbdmkTreePhase objects reached through phase() carry the timer and
// locality decomposition instead, and those ARE stats-gated.
struct RbdmkRelayCounters {
  // MPI messages / bytes actually put on the wire, per stage.
  long long g_msgs = 0, g_bytes = 0, t_msgs = 0, t_bytes = 0, d_msgs = 0, d_bytes = 0;
  // LOCAL (memcpy handoff) edges, per stage. NEVER counted in the *_msgs
  // above -- that is the property the LOCAL-edge gate checks.
  long long g_local = 0, g_local_bytes = 0, d_local = 0, d_local_bytes = 0;
  // Packets that carried no group/section/block at all, on MPI EDGES ONLY --
  // the one-packet-per-edge rule is a statement about MPI edges, and a LOCAL
  // (self-G / self-D) handoff owes nothing, so it is never counted here. These
  // are the mandatory EMPTY packets of D4 step 2/3/4, counted so a test can
  // prove they were actually sent rather than optimized away.
  long long g_empty = 0, t_empty = 0, d_empty = 0;
  long long g_recv = 0, t_recv = 0, d_recv = 0;    // MPI packets received per stage
  // Content accounting. trunk_blocks/trunk_sections count block and section
  // INSTANCES serialized into trunk packets: the dedup gate asserts that a
  // block staged for three consumers on one node contributes 1 to
  // trunk_blocks and 3 to trunk_sections. d_blocks counts block instances in
  // Stage-D packets, where D4 deliberately gives each consumer its own copy.
  long long trunk_blocks = 0, trunk_sections = 0, d_blocks = 0, d_sections = 0;
  long long staged_sections = 0, staged_blocks = 0, dedup_hits = 0;
  long long delivered_sections = 0, delivered_blocks = 0;
  long long phases = 0;
  void reset() { *this = RbdmkRelayCounters(); }
};

class RbdmkNodeRelay {
 public:
  RbdmkNodeRelay();
  ~RbdmkNodeRelay();
  // Owns two duplicated communicators and a pile of pinned receive buffers;
  // copying it would either double-free or silently alias.
  RbdmkNodeRelay(const RbdmkNodeRelay &) = delete;
  RbdmkNodeRelay &operator=(const RbdmkNodeRelay &) = delete;

  // Delivered content, in the order deliver() hands it back: every block of a
  // packet first, then every section of that packet. `data` points into the
  // relay's own receive storage and stays valid until the next begin() or
  // set_epoch() (the D5 immutability window).
  using BlockFn = std::function<void(int src_grank, long long key, const void *data, size_t nbytes)>;
  using SectionFn = std::function<void(int src_grank, const void *data, size_t nbytes,
                                       const long long *refs, int nrefs)>;

  // COLLECTIVE over `universe`. Builds the whole epoch-static schedule per D7:
  //   1. asserts drained (no live requests, no phase in flight)
  //   2. takes the caller's logical out/in edges with bounds
  //   3. exchanges them node-wide (intra-node, epoch-time only)
  //   4. derives the G / T / D edge sets and their capacities, each side
  //      independently, and cross-checks the two sides of every trunk edge
  //   5. memory-cap check on the aggregate BEFORE any buffer growth
  // `nm` must have been built over a communicator congruent with `universe`
  // (D8/R3: the relay's universe is the communicator of the phase it carries,
  // and the NodeMap is the per-universe view of node membership). `K` is
  // tree_lanes; K_eff clamping is the NodeMap's (D6). `mem_cap_bytes <= 0`
  // means "no cap" -- the aggregate is still reduced and reported.
  void set_epoch(const RbdmkNodeMap *nm, MPI_Comm universe, int K,
                 const std::vector<RbdmkRelayEdge> &out_edges,
                 const std::vector<RbdmkRelayEdge> &in_edges, long long mem_cap_bytes = 0);

  bool epoch_valid() const { return epoch_valid_; }

  // ---- step API (D4 steps 1-6) --------------------------------------------
  void begin(int phase_id);
  // One metadata section for the logical edge (me -> dst_grank), with the
  // channel-qualified keys of the blocks it references. `dst_grank` must have
  // been registered as an out-edge this epoch.
  void stage(int dst_grank, const void *section, size_t n, const long long *block_refs, int nrefs);
  // One payload block for destination NODE `dst_node`, stored ONCE per
  // (this rank -> dst_node, phase) however many sections reference it [C4].
  // A repeated key must repeat its length too; the bytes are assumed
  // identical (the caller's own block, staged twice) and the second copy is
  // dropped.
  void stage_block(int dst_node, long long block_key, const void *data, size_t n);
  void flush();
  void deliver(const SectionFn &section_cb, const BlockFn &block_cb);
  void finish();

  // ---- accounting / introspection ------------------------------------------
  // Non-null MPI requests currently held by this relay. The drain contract's
  // gate (begin() and set_epoch() both assert this is 0) and the leakage test
  // read it directly.
  int live_requests() const;
  const RbdmkRelayCounters &counters() const { return cnt_; }
  void reset_counters() { cnt_.reset(); }
  // Stage stats in the codebase's existing per-phase struct, so Task 4 can
  // hand them to the existing printers for Sec.19's pack/forward/deliver
  // decomposition. Populated only when set_stats(true).
  void set_stats(bool on) { stats_on_ = on; }
  bool stats() const { return stats_on_; }
  RbdmkTreePhase &phase(RbdmkRelayStage s);
  const RbdmkTreePhase &phase(RbdmkRelayStage s) const;
  void reset_phase_stats();

  // Identity helpers (world granks in, per the R7 dual-id rule).
  int my_grank() const { return my_grank_; }
  int my_node() const { return my_node_; }
  int nnodes() const { return nnodes_; }
  int lanes() const { return K_; }
  int node_of_grank(int grank) const;
  // Registered edge counts, per stage and per class -- what the
  // zero-traffic-edge and LOCAL-edge gates enumerate.
  int n_g_send_mpi() const { return (int) g_send_.size(); }
  int n_g_recv_mpi() const { return (int) g_recv_.size(); }
  int n_t_send() const { return (int) t_send_.size(); }
  int n_t_recv() const { return (int) t_recv_.size(); }
  int n_d_send_mpi() const;
  int n_d_recv_mpi() const { return (int) d_recv_.size(); }
  bool has_self_g() const { return has_self_g_; }
  bool has_self_d() const { return has_self_d_; }
  // Largest number of blocks any single (this rank -> destination node) bundle
  // may hold this epoch -- the population stage_block()'s dedup index is sized
  // for, and the number Sec.19 needs to read the Stage-G pack cost.
  int max_bundle_blocks() const { return max_bundle_blocks_; }
  // Total bytes of every epoch buffer this relay holds (the quantity the D7
  // step-5 memory cap is compared against). Diagnostic; no communication.
  long long footprint() const;
  // [CF-6] Drop the cached communicator dups. The next set_epoch() re-dups.
  // Must be called (collectively, drained) before the caller frees a
  // communicator this relay was given as a universe or node map.
  void reset_comms();

 private:
  // ---- epoch-static edge records ------------------------------------------
  // Every record keeps the peer's WORLD grank for identity and its
  // UNIVERSE/NODE-communicator rank for the MPI call argument [R7].
  struct EdgeReg {
    int src_grank = -1, dst_grank = -1;
    long long max_bytes = 0;
    int max_sections = 0, max_refs = 0;
  };
  // My own contribution to one destination node: which lane carries it and
  // where its staged bytes accumulate.
  struct OutNode {
    int dst_node = -1;
    int lane_urank = -1;    // universe rank of MY node's lane for dst_node
    bool local = false;     // lane_urank == me: self-G, a memcpy handoff
    long long cap_words = 0;
  };
  struct GSend {    // me -> lane rank on my node (MPI edge)
    int lane_urank = -1, lane_nrank = -1;
    std::vector<int> out_idx;    // indices into out_nodes_ routed to this lane
    long long cap_words = 0;
    std::vector<long long> buf;
  };
  struct GRecv {    // lane rank <- source rank on my node (MPI edge)
    int src_urank = -1, src_nrank = -1;
    long long cap_words = 0;
    std::vector<long long> buf;
  };
  struct TSend {    // my node's lane -> dst node's deputy (trunk, MPI edge)
    int dst_node = -1, deputy_urank = -1;
    long long cap_words = 0;
    std::vector<long long> buf;
  };
  struct TRecv {    // my node's deputy <- src node's lane (trunk, MPI edge)
    int src_node = -1, lane_urank = -1;
    long long cap_words = 0;
    std::vector<long long> buf;
  };
  struct DSend {    // deputy -> consumer on my node
    int consumer_urank = -1, consumer_nrank = -1, consumer_grank = -1;
    bool local = false;    // consumer == me: self-D, a memcpy handoff
    long long cap_words = 0;
    std::vector<long long> buf;
  };
  struct DRecv {    // consumer <- deputy on my node (MPI edge)
    int deputy_urank = -1, deputy_nrank = -1;
    long long cap_words = 0;
    std::vector<long long> buf;
  };
  // My own staged content for one destination node, before serialization.
  //
  // EVERY VECTOR HERE IS RESERVED AT EPOCH TIME from the registered bounds and
  // only ever `clear()`ed between phases, so a steady-state phase performs ZERO
  // heap allocations [CF-1]. `idx` is the key -> keys[] index lookup
  // stage_block()'s [C4] dedup uses: an open-address table stamped with `gen`,
  // so "empty the table" is an increment and never a memset, and the dedup is
  // O(1) instead of the linear scan over `keys` Task 3 shipped (which is
  // O(blocks^2) per (source rank -> destination node) bundle -- fine at the
  // locked lateral geometry's ~26 blocks, NOT fine for the fused scatter, where
  // one bundle carries the union of every consumer-on-that-node's leaves).
  // A key -> slot lookup that never allocates and never clears: an
  // open-address table whose entries carry the GENERATION they were written in,
  // so "empty the table" is `++gen`. Sized once, at epoch time, from the bound
  // on how many distinct keys can ever be in it. Used in two places that both
  // used to be linear scans [CF-1]: stage_block()'s [C4] per-(rank,node) dedup,
  // and the deputy's resolution of a section's references against its own
  // group's block directory.
  struct KeyIdx {
    std::vector<long long> key;
    std::vector<int> slot;
    std::vector<unsigned> gen_at;
    size_t mask = 0;
    unsigned gen = 0;
    void init(size_t min_entries);
    void newgen();
    int find(long long k) const;
    void note(long long k, int s);
  };
  struct Bundle {
    std::vector<long long> sec;    // serialized sections (see the wire format)
    std::vector<long long> blk;    // serialized blocks
    int nsections = 0, nblocks = 0;
    std::vector<std::pair<long long, long long>> keys;    // (key, nbytes) in blk order
    std::vector<long long> refd;                          // keys referenced by sections
    KeyIdx idx;            // key -> index into keys
    int max_blocks = 0;    // sum of this destination node's edges' max_refs
    void clear();
    void reserve_epoch(long long cap_words, int max_blocks_in, int max_refs);
  };
  // Per-out-edge step accounting, so an over-staging caller fails AT THE
  // CULPRIT edge instead of at whichever packet's capacity ran out first
  // [CF-3]. Epoch-static bounds; the three counters are reset per phase.
  struct OutEdge {
    int dst_grank = -1;
    int out_idx = -1;    // index into out_nodes_ / bundles_
    long long max_bytes = 0;
    int max_sections = 0, max_refs = 0;
    long long bytes = 0;    // this phase: section payload + referenced block bytes
    int nsections = 0, nrefs = 0;
  };

  [[noreturn]] void die(const char *fmt, ...) const;
  int out_node_of(int grank) const;    // node_of_grank(), except under RED-LOCALITY
  int node_local_rank(int urank) const;
  // [CF-6] (re)acquire trunk_comm_/node_comm_, reusing the cached dups when the
  // source handles are unchanged. COLLECTIVE only when it actually dups.
  void acquire_comms();
  void free_comms();
  void clear_epoch();
  void wait_all(std::vector<MPI_Request> &reqs, const char *what);
  void build_self_g();
  void build_trunk();
  void build_distribute();
  void parse_d_packet(const long long *p, size_t nwords, const SectionFn &sfn, const BlockFn &bfn);
  void note_send(RbdmkRelayStage st, int peer_urank, long long bytes);
  void note_recv(RbdmkRelayStage st, int peer_urank, long long bytes);
  void apply_edge_counts();    // [CF-7]

  const RbdmkNodeMap *nm_ = nullptr;
  MPI_Comm universe_ = MPI_COMM_NULL;      // borrowed
  MPI_Comm trunk_comm_ = MPI_COMM_NULL;    // dup of universe_ [D13/R2] -- owned
  MPI_Comm node_comm_ = MPI_COMM_NULL;     // dup of nm_->node_comm() -- owned
  // [CF-6] The two dups are CACHED across epochs: MPI_Comm_dup is collective and
  // a schedule rebuild (set_excursion) can happen mid-run. NOTHING IS REMEMBERED
  // TO KEY THE CACHE ON -- see acquire_comms() for why the two source HANDLES
  // used to be stored here and no longer are [Task 6 review, BLOCKING].
  int K_ = 1;
  int my_urank_ = 0, my_grank_ = 0, my_node_ = 0, nnodes_ = 1, usize_ = 1;
  std::vector<int> u2w_;    // universe rank -> world grank
  std::vector<int> w2u_;    // world grank -> universe rank, -1 if outside
  std::vector<int> nl2u_;   // node-comm rank -> universe rank

  std::vector<OutNode> out_nodes_;
  std::vector<int> out_node_index_;    // dst_node -> index in out_nodes_, -1
  std::vector<OutEdge> out_edge_of_dst_;    // sorted by dst_grank; see OutEdge
  std::vector<GSend> g_send_;
  std::vector<GRecv> g_recv_;
  std::vector<TSend> t_send_;
  std::vector<TRecv> t_recv_;
  std::vector<DSend> d_send_;
  std::vector<DRecv> d_recv_;
  bool has_self_g_ = false, has_self_d_ = false;
  std::vector<long long> self_g_buf_;    // the self-G memcpy handoff (a G packet)
  size_t self_g_words_ = 0;
  int max_bundle_blocks_ = 0;    // worst-case blocks in one bundle, this epoch

  std::vector<Bundle> bundles_;    // parallel to out_nodes_
  std::vector<MPI_Request> g_send_req_, g_recv_req_, t_send_req_, t_recv_req_, d_send_req_,
      d_recv_req_;

  // ---- EPOCH-ALLOCATED STEP SCRATCH [CF-1] --------------------------------
  // build_trunk() and build_distribute() used to allocate their routing tables
  // and per-destination reference vectors on every phase. They are members now,
  // sized and reserved once in set_epoch() and only `clear()`ed per phase, so
  // the relay's step path allocates nothing in steady state -- the same
  // property the leaf fast path has (and audits, RBDMK_TREE_ALLOC_AUDIT).
  struct GroupRef {
    int src_grank;
    const long long *p;
    size_t words;
  };
  struct SecRef {
    int src_grank;
    const long long *p;
    size_t words;
  };
  struct BlkRef {
    int src_grank;
    long long key, nbytes;
    const long long *payload;
  };
  std::vector<int> tidx_;                          // dst_node -> t_send_ index, -1
  std::vector<std::vector<GroupRef>> per_t_;       // parallel to t_send_
  std::vector<int> cidx_;                          // consumer urank -> d_send_ index, -1
  std::vector<std::vector<SecRef>> dsec_;          // parallel to d_send_
  std::vector<std::vector<BlkRef>> dblk_;          // parallel to d_send_
  // (consumer, block-in-group) taken-stamp replacing Task 3's
  // std::set<std::pair<int,long long>> dseen: a block's identity at Stage D is
  // (source rank, key) [G4], and a source rank's group appears in exactly ONE
  // trunk packet, so "already taken by this consumer, from this group" is a flat
  // (d_send_ index, block index within the group) stamp -- no allocation, no
  // clearing (the generation is bumped per group).
  std::vector<unsigned> dtaken_;
  int dtaken_stride_ = 0;
  unsigned dtaken_gen_ = 0;
  std::vector<BlkRef> dhere_;    // the group being parsed: its block directory
  KeyIdx dhere_idx_;             // ...and its key -> position lookup

  bool epoch_valid_ = false;
  bool stats_on_ = false;
  int phase_ = -1;
  enum State { IDLE, STAGING, FLUSHED, DELIVERED } state_ = IDLE;
  double watchdog_s_ = 20.0;
  // [CF-7] {edges_local, edges_remote, edges_intra, edges_inter} per stage
  // (G,T,D), derived at epoch time and re-stamped after every phase reset.
  long long ecnt_[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  RbdmkRelayCounters cnt_;
  std::unique_ptr<RbdmkRelayStats> pstats_;
};

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_NODERELAY_H
