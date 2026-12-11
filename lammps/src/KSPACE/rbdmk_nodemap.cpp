#include "rbdmk_nodemap.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <sched.h>
#endif

namespace LAMMPS_NS {

namespace {
[[noreturn]] void nodemap_abort(MPI_Comm comm, int rank, const char *msg)
{
  if (rank == 0) {
    std::fprintf(stderr, "RBDMK NODEMAP FATAL: %s\n", msg);
    std::fflush(stderr);
  }
  MPI_Abort(comm == MPI_COMM_NULL ? MPI_COMM_WORLD : comm, 1);
  std::abort();    // MPI_Abort is not declared noreturn everywhere
}
}    // namespace

RbdmkNodeMap::~RbdmkNodeMap()
{
  if (node_comm_ != MPI_COMM_NULL) MPI_Comm_free(&node_comm_);
}

// The three-constant splitmix64 finalizer, byte for byte the D6 formula:
//   z ^= z>>30; z *= C1; z ^= z>>27; z *= C2; z ^= z>>31;
// C1/C2 are macro-overridable so a RED build can perturb ONE of two
// independently-written evaluators (this one and the test's own copy) and
// prove the pairwise lane-agreement gate actually fires on a real
// disagreement rather than passing vacuously. Production (no macro defined)
// uses the canonical constants.
#ifndef RBDMK_SPLITMIX64_C1
#define RBDMK_SPLITMIX64_C1 0xbf58476d1ce4e5b9ULL
#endif
#ifndef RBDMK_SPLITMIX64_C2
#define RBDMK_SPLITMIX64_C2 0x94d049bb133111ebULL
#endif
std::uint64_t RbdmkNodeMap::splitmix64(std::uint64_t z)
{
  z ^= z >> 30;
  z *= (std::uint64_t) RBDMK_SPLITMIX64_C1;
  z ^= z >> 27;
  z *= (std::uint64_t) RBDMK_SPLITMIX64_C2;
  z ^= z >> 31;
  return z;
}

// CAVEAT, DOCUMENTED RATHER THAN DISCOVERED LATER: this is read ONCE, at
// RbdmkNodeMap::init() (epoch time), via sched_getcpu() -- the CPU this
// thread happens to be running on AT THAT INSTANT. For a rank that is NOT
// CPU-bound (no --bind-to core / cpuset pinning), the OS scheduler is free
// to migrate it to a different core -- possibly on a different socket --
// at any later time, and this class has no way to notice. The reported
// socket_of() is therefore "which socket this rank was on when the map was
// built", not a guarantee about every later step. Every local gate and
// campaign cell in this project runs with `--bind-to core` (a standing
// measurement rule), which is what makes the one-time read sound in
// practice; an unbound production run is a real, if narrow, gap.
int RbdmkNodeMap::local_socket_id()
{
#if defined(__linux__)
  const int cpu = sched_getcpu();
  if (cpu < 0) return -1;
  char path[160];
  std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id",
                cpu);
  std::FILE *fp = std::fopen(path, "r");
  if (!fp) return -1;
  int pkg = -1;
  const int got = std::fscanf(fp, "%d", &pkg);
  std::fclose(fp);
  if (got != 1) return -1;
  return pkg;
#else
  return -1;
#endif
}

int RbdmkNodeMap::lane_rank_of(const std::vector<int> &ranks_of_node, int peer_node, int K)
{
  // AN EMPTY NODE HAS NO LANE, and saying so is not defensive noise: a
  // per-universe VIEW (init_subset) inherits the parent's node NUMBERING, so a
  // node all of whose ranks are outside the universe is present with an empty
  // rank list. No caller should ask (the relay only ever asks about nodes that
  // appear as edge endpoints, which have at least one universe rank by
  // construction), and a -1 makes a caller that does fail by name downstream
  // instead of reading ranks_of_node[0] off an empty vector.
  if (ranks_of_node.empty()) return -1;
  const int nsz = (int) ranks_of_node.size();
  const int Keff = std::max(1, std::min(K, nsz));
  const std::uint64_t h = splitmix64((std::uint64_t) (std::uint32_t) peer_node);
  const int idx = (int) (h % (std::uint64_t) Keff);
  return ranks_of_node[(size_t) idx];    // ranks_of_node must be sorted ascending
}

void RbdmkNodeMap::init_subset(MPI_Comm sub, const RbdmkNodeMap &parent,
                              const std::vector<int> &sub2parent)
{
  if (node_comm_ != MPI_COMM_NULL) {
    MPI_Comm_free(&node_comm_);
    node_comm_ = MPI_COMM_NULL;
  }
  comm_ = sub;
  subset_ = true;
  MPI_Comm_rank(comm_, &myrank_);
  int nranks = 0;
  MPI_Comm_size(comm_, &nranks);
  if ((int) sub2parent.size() != nranks)
    nodemap_abort(comm_, myrank_,
                  "init_subset: the sub->parent rank table's size is not this communicator's size "
                  "-- it must name the parent rank of EVERY rank in the subset, identically on "
                  "every rank");
  for (int r = 0; r < nranks; ++r)
    if (sub2parent[(size_t) r] < 0 || sub2parent[(size_t) r] >= parent.nranks())
      nodemap_abort(comm_, myrank_,
                    "init_subset: the sub->parent rank table names a rank outside the parent map");

  // Inherit the parent's classification wholesale -- see the header for why the
  // partition and its NUMBERING are both inherited rather than re-derived.
  fake_ = parent.fake_;
  layout_ = parent.layout_;
  node_of_.assign((size_t) nranks, 0);
  socket_of_.assign((size_t) nranks, -1);
  for (int r = 0; r < nranks; ++r) {
    node_of_[(size_t) r] = parent.node_of(sub2parent[(size_t) r]);
    socket_of_[(size_t) r] = parent.socket_of(sub2parent[(size_t) r]);
  }
  my_node_ = node_of_[(size_t) myrank_];

  // node_comm_ = the parent's node INTERSECT this universe, by construction: the
  // split colour is the PARENT node id and the key is the sub rank, so each
  // resulting communicator is exactly "the universe ranks that share my node",
  // ascending. This is the ONE collective here.
  MPI_Comm_split(comm_, my_node_, myrank_, &node_comm_);

  // [C3], same check and same reason as init(): every rank derived node_of_
  // locally from a table the caller promises is identical everywhere. "Promises"
  // is not "does", and the failure would be a silently different lane choice on
  // two ends of one trunk.
  {
    std::vector<int> mn(node_of_), mx(node_of_);
    MPI_Allreduce(node_of_.data(), mn.data(), nranks, MPI_INT, MPI_MIN, comm_);
    MPI_Allreduce(node_of_.data(), mx.data(), nranks, MPI_INT, MPI_MAX, comm_);
    for (int r = 0; r < nranks; ++r)
      if (mn[(size_t) r] != mx[(size_t) r]) {
        char msg[320];
        std::snprintf(msg, sizeof(msg),
                      "init_subset: node_of_[%d] disagrees across ranks (min=%d max=%d) -- the "
                      "caller's sub->parent rank table is not identical on every rank, so lanes "
                      "and deputies would be chosen differently at the two ends of a trunk",
                      r, mn[(size_t) r], mx[(size_t) r]);
        nodemap_abort(comm_, myrank_, msg);
      }
  }

  // The numbering is the PARENT's, so the node array spans the parent's node
  // count and the nodes with no universe rank are present and EMPTY.
  ranks_of_.assign((size_t) parent.nnodes(), {});
  for (int r = 0; r < nranks; ++r) ranks_of_[(size_t) node_of_[(size_t) r]].push_back(r);

  // Same routing and the same gate as init()'s banner [C1]. This one only fires
  // under `tree_lateral node` + `tree_ranks owners`, i.e. never in the shipped
  // configuration, but it had the identical defect and there is no reason for two
  // banners in one class to disagree about where output goes.
  if (myrank_ == 0 && (fake_ || rpt_verbose_)) {
    int live = 0;
    for (const std::vector<int> &v : ranks_of_)
      if (!v.empty()) ++live;
    std::FILE *o = rpt_ ? rpt_ : stderr;
    std::fprintf(o,
                 "RBDMK NODEMAP: per-universe VIEW (D8/R3) over %d of %d parent ranks, %d of %d "
                 "node%s populated%s\n",
                 nranks, parent.nranks(), live, (int) ranks_of_.size(),
                 ranks_of_.size() == 1 ? "" : "s", fake_ ? " (FAKE partition, inherited)" : "");
    std::fflush(o);
  }
}

void RbdmkNodeMap::init(MPI_Comm comm)
{
  if (node_comm_ != MPI_COMM_NULL) {
    MPI_Comm_free(&node_comm_);
    node_comm_ = MPI_COMM_NULL;
  }
  comm_ = comm;
  subset_ = false;
  MPI_Comm_rank(comm_, &myrank_);
  int nranks = 0;
  MPI_Comm_size(comm_, &nranks);

  // ---- D3: read the fake-node knobs and agree them collectively [C9] -------
  // This is the D1 pattern (pack ints, MPI_Allreduce MIN and MAX, abort on any
  // mismatch), NOT the RBDMK_TREE_STATS single-bit LOR pattern -- a fake node
  // count and a layout choice are multi-valued, and a rank that silently saw a
  // different value would build an incompatible map with no local symptom.
  int fake_n = 0;
  {
    const char *e = std::getenv("RBDMK_TREE_FAKE_NODES");
    if (e && e[0] != '\0') fake_n = std::atoi(e);
    if (fake_n < 0) fake_n = 0;
  }
  int layout_code = 0;    // 0 = block, 1 = strided
  {
    const char *e = std::getenv("RBDMK_TREE_FAKE_LAYOUT");
    if (e && std::strcmp(e, "strided") == 0) layout_code = 1;
  }
  int force = 0;
  {
    const char *e = std::getenv("RBDMK_TREE_FAKE_NODES_FORCE");
    force = (e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0) ? 1 : 0;
  }
  {
    int mine[3] = {fake_n, layout_code, force};
    int mn[3] = {0, 0, 0}, mx[3] = {0, 0, 0};
    MPI_Allreduce(mine, mn, 3, MPI_INT, MPI_MIN, comm_);
    MPI_Allreduce(mine, mx, 3, MPI_INT, MPI_MAX, comm_);
    if (mn[0] != mx[0] || mn[1] != mx[1] || mn[2] != mx[2]) {
      char msg[320];
      std::snprintf(msg, sizeof(msg),
                    "RBDMK_TREE_FAKE_NODES/_LAYOUT/_FORCE disagree across ranks (min/max "
                    "fake_nodes=%d/%d layout=%d/%d force=%d/%d) -- these test-only knobs must be "
                    "set identically in every rank's environment (the D1 pattern), exactly like "
                    "RBDMK_TREE_MODES.",
                    mn[0], mx[0], mn[1], mx[1], mn[2], mx[2]);
      nodemap_abort(comm_, myrank_, msg);
    }
    fake_n = mx[0];
    layout_code = mx[1];
    force = mx[2];
  }

  // ---- the PHYSICAL split always happens: it is either the node map itself
  // (fake_n == 0) or the input to the refuse-on-multinode check (fake_n > 0)
  MPI_Comm phys_comm = MPI_COMM_NULL;
  MPI_Comm_split_type(comm_, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &phys_comm);
  int phys_rank = 0;
  MPI_Comm_rank(phys_comm, &phys_rank);
  const int is_phys_leader = (phys_rank == 0) ? 1 : 0;
  int phys_nodes = 0;
  MPI_Allreduce(&is_phys_leader, &phys_nodes, 1, MPI_INT, MPI_SUM, comm_);

  fake_ = fake_n > 0;
  if (fake_) {
    // D3 [C6]: fake mode REFUSES on genuinely multi-node hardware unless the
    // caller opted into a controlled experiment. A strided fake layout on
    // real multi-node hardware could put non-co-resident ranks in one fake
    // node, silently violating the physical-node premise everything else
    // here relies on.
    if (phys_nodes > 1 && !force) {
      MPI_Comm_free(&phys_comm);
      char msg[320];
      std::snprintf(msg, sizeof(msg),
                    "RBDMK_TREE_FAKE_NODES=%d requested on a run spanning %d PHYSICAL nodes -- "
                    "fake mode is test-only and refuses to run on real multi-node hardware "
                    "(it would risk a strided layout spanning physical nodes). Set "
                    "RBDMK_TREE_FAKE_NODES_FORCE=1 only for a deliberate, controlled experiment.",
                    fake_n, phys_nodes);
      nodemap_abort(comm_, myrank_, msg);
    }
    layout_ = (layout_code == 1) ? "strided" : "block";
    if (fake_n > nranks) fake_n = nranks;    // a fake node with 0 ranks is meaningless
    if (layout_code == 1) {
      my_node_ = myrank_ % fake_n;
    } else {
      // Contiguous, ragged-safe block partition: the first (nranks % fake_n)
      // nodes get one extra rank. Deterministic and needs no communication --
      // every rank computes every OTHER rank's node the same way, which is
      // exactly the D6 "global knowledge" premise the lane test relies on.
      const int base = nranks / fake_n, rem = nranks % fake_n;
      const int boundary = rem * (base + 1);    // ranks below this are in a (base+1) node
      if (myrank_ < boundary) my_node_ = myrank_ / (base + 1);
      else my_node_ = rem + (myrank_ - boundary) / base;
    }
    MPI_Comm_free(&phys_comm);
    MPI_Comm_split(comm_, my_node_, myrank_, &node_comm_);

    node_of_.assign((size_t) nranks, 0);
    MPI_Allgather(&my_node_, 1, MPI_INT, node_of_.data(), 1, MPI_INT, comm_);
  } else {
    layout_.clear();
    node_comm_ = phys_comm;
    // Canonical global node index = rank of this node's ordinal among the
    // SORTED UNIQUE leader keys, where a "leader key" is the node's lowest
    // global rank (MPI_COMM_TYPE_SHARED gives every node its own
    // independently-zero-based sub-communicator, so there is no shared
    // numbering across nodes until one is manufactured). Every rank computes
    // this from the SAME Allgathered array, so the indices agree everywhere
    // with nothing further exchanged.
    int leader_grank = myrank_;
    MPI_Bcast(&leader_grank, 1, MPI_INT, 0, node_comm_);
    std::vector<int> leaderkeys((size_t) nranks, 0);
    MPI_Allgather(&leader_grank, 1, MPI_INT, leaderkeys.data(), 1, MPI_INT, comm_);
    std::vector<int> uniq(leaderkeys);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    node_of_.assign((size_t) nranks, 0);
    for (int r = 0; r < nranks; ++r) {
      const int idx = (int) (std::lower_bound(uniq.begin(), uniq.end(), leaderkeys[(size_t) r]) -
                             uniq.begin());
      node_of_[(size_t) r] = idx;
    }
    my_node_ = node_of_[(size_t) myrank_];
  }

  // ---- [C3] cross-rank agreement check on node_of_ itself -----------------
  // Every rank derives its own copy of node_of_[] independently -- physical
  // mode from the SAME Allgathered leader-key array (so it SHOULD agree with
  // nothing further exchanged, per this file's own header-doc), fake mode
  // from a pure per-rank formula (same story). "Should" is not "does": the
  // one thing that has already caused a real, silent divergence elsewhere in
  // this codebase is exactly this class of bug (two ranks' independently-
  // derived values disagreeing), so it is checked here instead of assumed --
  // the same two-Allreduce MIN+MAX pattern the env-knob agreement check above
  // uses, applied to the array every OTHER accessor in this class relies on
  // being identical everywhere. Cheap (one epoch-time collective pair over
  // an nranks-sized int array) and fatal on any mismatch, named per rank.
  {
    std::vector<int> mn(node_of_), mx(node_of_);
    MPI_Allreduce(node_of_.data(), mn.data(), nranks, MPI_INT, MPI_MIN, comm_);
    MPI_Allreduce(node_of_.data(), mx.data(), nranks, MPI_INT, MPI_MAX, comm_);
    int first_bad = -1;
    for (int r = 0; r < nranks; ++r)
      if (mn[(size_t) r] != mx[(size_t) r]) { first_bad = r; break; }
    if (first_bad >= 0) {
      char msg[320];
      std::snprintf(msg, sizeof(msg),
                    "node_of_[%d] disagrees across ranks (min=%d max=%d) -- two ranks derived "
                    "different node membership for the SAME rank from what should have been "
                    "identical global knowledge; every RbdmkNodeMap accessor is unsound until "
                    "this is fixed",
                    first_bad, mn[(size_t) first_bad], mx[(size_t) first_bad]);
      nodemap_abort(comm_, myrank_, msg);
    }
  }

  const int nnodes = *std::max_element(node_of_.begin(), node_of_.end()) + 1;
  ranks_of_.assign((size_t) nnodes, {});
  for (int r = 0; r < nranks; ++r) ranks_of_[(size_t) node_of_[(size_t) r]].push_back(r);
  // Every ranks_of_[.] is already ascending: the loop above visits r in
  // increasing order, so appends land in order regardless of how ranks are
  // interleaved across nodes.

  // ---- socket identity, Allgathered so socket_of(rank) works for any rank --
  const int mysock = local_socket_id();
  socket_of_.assign((size_t) nranks, -1);
  MPI_Allgather(&mysock, 1, MPI_INT, socket_of_.data(), 1, MPI_INT, comm_);

  // ---- [C9/D3] loud banner, once, rank 0 -----------------------------------
  // D3 asks for this explicitly: fake mode is a test-only override of real
  // node identity, and a run that silently picked it up (a leftover env var
  // from a previous shell session, a copy-pasted sbatch script) would then
  // report locality numbers against virtual nodes with no on-screen sign
  // that anything unusual was in effect. Printed once, here, at the one
  // point that already knows the fake/physical choice, every node's size,
  // and the layout -- not re-derived anywhere else.
  //
  // ROUTED AND GATED SINCE 2026-08-13 [C1]. It went to bare `stdout`
  // unconditionally, which is (a) against this branch's own explicit rule for
  // the third time and (b) measurably useless -- `RBDMK NODEMAP` appears zero
  // times in every archived campaign log, because common.sh's RUN() discards
  // both stdout and stderr and keeps only the -log file. FAKE mode stays
  // unconditional because that is what D3 actually asks for; PHYSICAL mode,
  // which is the default `exchange tree` path, now needs the caller's verbose
  // flag. See set_report() in the header for the whole argument.
  if (myrank_ == 0 && (fake_ || rpt_verbose_)) {
    std::FILE *o = rpt_ ? rpt_ : stderr;
    std::fprintf(o, "RBDMK NODEMAP: %s mode, %d node%s, sizes",
                 fake_ ? "FAKE (test-only)" : "physical", nnodes, nnodes == 1 ? "" : "s");
    for (int nd = 0; nd < nnodes && nd < 32; ++nd)
      std::fprintf(o, " %d", (int) ranks_of_[(size_t) nd].size());
    if (nnodes > 32) std::fprintf(o, " ... (%d more)", nnodes - 32);
    if (fake_) std::fprintf(o, ", layout=%s", layout_.c_str());
    std::fprintf(o, "\n");
    std::fflush(o);
  }
}

}    // namespace LAMMPS_NS
