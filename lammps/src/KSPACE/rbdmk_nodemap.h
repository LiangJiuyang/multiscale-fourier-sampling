#ifndef LMP_RBDMK_NODEMAP_H
#define LMP_RBDMK_NODEMAP_H

// RbdmkNodeMap -- physical-node identity for the tree communication
// optimization (docs/superpowers/plans/2026-08-10-tree-comm-opt.md, D2/D3/D6).
//
// WHAT IT IS. A rank's node, that node's rank list, its size, its
// deterministic leader, a symmetric lane-assignment function for the future
// node-relay layer, and this rank's socket id. Everything is derived ONCE,
// collectively, at construction (init()); after that every accessor is a pure
// local lookup -- no communication, no per-step cost. This is exactly the
// "no new per-step collectives" constraint applied to node identity: it is
// epoch-time state, built alongside the tree schedule and reused for the
// life of an epoch.
//
// LAMMPS-FREE, like the rest of src/KSPACE's rbdmk_* files, so it is
// unit-testable with plain mpicxx (see test/rbdmk/test_treenode.cpp) without
// linking any LAMMPS source.
//
// ---------------------------------------------------------------------------
// PHYSICAL VS FAKE CONSTRUCTION [D2/D3]
// ---------------------------------------------------------------------------
// Physical mode splits `comm` with MPI_Comm_split_type(MPI_COMM_TYPE_SHARED):
// the resulting sub-communicator is exactly "the ranks that share memory with
// me", which is the real definition of a node on every MPI implementation
// this backend targets.
//
// Fake mode (RBDMK_TREE_FAKE_NODES=n, test-only) overrides this with
// MPI_Comm_split(comm, color = fake_node_id(rank), key = rank) so that a
// single physical box can be partitioned into n virtual "nodes" for local
// development and CI. THE TWO SPLIT MECHANISMS ARE NEVER MIXED [C6]: a
// strided fake layout on real multi-node hardware could put ranks that are
// NOT on the same physical node into one fake node, which is exactly the
// class of bug this class exists to make impossible to represent by
// construction. Consequently fake mode REFUSES to run (a collective,
// diagnosable abort, not a silent wrong answer) when the PHYSICAL node
// count is > 1, unless RBDMK_TREE_FAKE_NODES_FORCE=1 is also set (controlled
// experiments only -- e.g. deliberately checking that a fake-node code path
// does not silently span a real node boundary).
//
// Both env vars are read on every rank and then EQUALITY-checked
// collectively (pack the resolved ints, MPI_Allreduce MIN and MAX, abort on
// any component mismatch) -- the D1 pattern (multi-valued knobs need MIN/MAX
// agreement, not the single-bit RBDMK_TREE_STATS LOR pattern) [C9].
//
// ---------------------------------------------------------------------------
// LANE ASSIGNMENT [D6]
// ---------------------------------------------------------------------------
// For traffic node A -> node B with K requested lanes, K_eff(node) =
// min(K, node_size(node)); the K_eff(A) lowest global ranks of A are its
// lanes, in ascending order, and the sending lane for destination B is
// lanes_A[splitmix64(B) % K_eff(A)]. Both endpoints of a node pair derive
// this from GLOBAL knowledge (every rank's node membership and every node's
// size are known everywhere after init()), so lane_rank(node, peer, K) is a
// pure function that gives the SAME answer no matter which rank asks --
// there is nothing to negotiate and nothing that can disagree, which is what
// the exhaustive pairwise-agreement unit test (nnodes <= 16, ragged sizes,
// K in {1,2,4,8}) checks.
//
// ---------------------------------------------------------------------------
// SOCKET IDENTITY
// ---------------------------------------------------------------------------
// sched_getcpu() + /sys/devices/system/cpu/cpu<N>/topology/physical_package_id
// at construction time, Allgathered alongside the rank->node map so
// socket_of(rank) works for ANY rank, not just self -- needed for the
// off-socket-intra-node message classification (D11). Never fatal: a
// platform where either call fails reports socket id -1 for that rank (noted,
// not crashed).
#include <mpi.h>

#include <cstdint>
#include <cstdio>    // std::FILE -- the banner sink set by set_report() [C1]
#include <string>
#include <vector>

namespace LAMMPS_NS {

class RbdmkNodeMap {
 public:
  RbdmkNodeMap() = default;
  ~RbdmkNodeMap();
  // Owns an MPI communicator (node_comm_); copying it would either double-free
  // or silently alias, so this class is non-copyable. It is cheap to
  // construct fresh (one call to init()) wherever a copy would otherwise have
  // been wanted, which is what every call site here does.
  RbdmkNodeMap(const RbdmkNodeMap &) = delete;
  RbdmkNodeMap &operator=(const RbdmkNodeMap &) = delete;

  // COLLECTIVE. Builds the node map over `comm` (kept as `comm_`; every
  // accessor below is indexed in comm-local rank space, [0, size(comm)) ).
  // Reads RBDMK_TREE_FAKE_NODES / RBDMK_TREE_FAKE_LAYOUT /_FORCE (D3), then
  // either splits physically (MPI_COMM_TYPE_SHARED) or by fake color
  // (plain MPI_Comm_split). Aborts (collectively, with a message on rank 0)
  // if fake mode is requested on a genuinely multi-node run without _FORCE.
  void init(MPI_Comm comm);

  // WHERE THIS CLASS'S BANNERS GO. Set BEFORE init()/init_subset(); rank 0 only.
  //
  // C1, 2026-08-13. Both banners used to go to bare `stdout`, unconditionally,
  // and the physical-mode one is on the DEFAULT `exchange tree` path -- so every
  // default tree run, including every run a user gets from `exchange auto`,
  // wrote a line to stdout that nothing in this project reads. This branch had
  // already made "ANY new diagnostic print goes through the run's stream, never
  // stdout" an explicit rule after hitting the same defect twice (Task 2's D14
  // calibration banner, commit 85ae751 for the §19 censuses), and this was the
  // third occurrence.
  //
  // THE MEASURED CONSEQUENCE IS WHY THE ROUTING MATTERS MORE THAN THE RULE.
  // `RBDMK NODEMAP` appears ZERO times in every archived campaign log, because
  // test/rbdmk/slurm/common.sh's RUN() ends in `-screen none >/dev/null 2>&1` --
  // which discards stdout AND stderr and keeps only LAMMPS' own -log file. The
  // banner's stated justification is that a run which silently picked up fake
  // mode "would report locality numbers against virtual nodes with no on-screen
  // sign"; across the entire production campaign there was no sign anywhere. The
  // D3 loud-banner requirement was satisfied on paper and vacuous in practice.
  //
  // So: `fp` is the run's stream (the caller passes `logfile ? logfile : screen`,
  // which is the ONE stream a campaign cell keeps), and `verbose` decides whether
  // the PHYSICAL-mode banner prints at all. FAKE mode always prints -- a test-only
  // override of real node identity must never be silent, which is D3's actual
  // requirement -- and if no sink was ever set it falls back to stderr rather than
  // to nothing.
  void set_report(std::FILE *fp, bool verbose)
  {
    rpt_ = fp;
    rpt_verbose_ = verbose;
  }

  // =========================================================================
  // D8/R3 -- THE PER-UNIVERSE VIEW (`tree_ranks owners`)
  // =========================================================================
  // COLLECTIVE over `sub`, and CALLED ONLY BY THE RANKS IN IT. Builds the view
  // of `parent` restricted to a SUB-COMMUNICATOR of parent's communicator:
  //
  //   node membership   = parent's, INTERSECTED with sub. Not re-derived -- the
  //                       partition is the PARENT's, so a rank's node means the
  //                       same physical thing in both maps and the two maps'
  //                       node ids are directly comparable in one log. That is
  //                       why the node NUMBERING is inherited too, holes and all
  //                       (a node with no sub rank keeps its id and gets an
  //                       EMPTY rank list -- D8's "nodes with zero universe
  //                       ranks simply have no lateral relay role").
  //   ranks_of/lanes    = sub ranks only, so lane_rank()/leader() can never
  //                       select a rank that is outside the universe and would
  //                       therefore never call the relay at all (that is a
  //                       deadlock, and it is the reason this class needs a view
  //                       rather than the relay needing a translation).
  //   K_eff             = min(K, node_size) over the SUB counts, which falls out
  //                       of ranks_of_ being sub-only.
  //
  // `sub2parent[r]` is the PARENT-communicator rank of sub rank r, on every rank,
  // identically. The caller has it deterministically (RbdmkTreeSchedule's D8
  // membership table is derived from geometry alone), so the whole map is a LOCAL
  // computation and the only collective here is the one MPI_Comm_split that
  // produces node_comm_ for the intersected nodes -- plus the same [C3] MIN/MAX
  // agreement check init() runs, which is what keeps "the caller's table is
  // identical everywhere" a CHECKED fact rather than an assumption.
  //
  // Fake-node mode is inherited, not re-rolled: a fake partition re-derived over
  // `sub` would put different ranks together than the world map did, and every
  // locality number printed against the two maps in one run would then describe
  // two different node layouts.
  void init_subset(MPI_Comm sub, const RbdmkNodeMap &parent, const std::vector<int> &sub2parent);
  // True when this map is a per-universe view (init_subset), not a root map.
  bool subset() const { return subset_; }

  MPI_Comm comm() const { return comm_; }
  int myrank() const { return myrank_; }
  int nranks() const { return (int) node_of_.size(); }

  bool fake() const { return fake_; }
  const std::string &layout() const { return layout_; }
  // The node's own sub-communicator: MPI_COMM_TYPE_SHARED in physical mode,
  // a plain MPI_Comm_split(color=fake_node_id) in fake mode (D3, never the
  // other way around). Owned by this object; freed in the destructor and on
  // re-init(). Not used by anything in this task -- Task 3's node relay is
  // the first consumer -- but D2 names it as part of what this class
  // produces, so it is built and exposed now rather than retrofitted later.
  MPI_Comm node_comm() const { return node_comm_; }

  int my_node() const { return my_node_; }
  int node_of(int rank) const { return node_of_[(size_t) rank]; }
  int nnodes() const { return (int) ranks_of_.size(); }
  const std::vector<int> &ranks_of(int node) const { return ranks_of_[(size_t) node]; }
  int node_size(int node) const { return (int) ranks_of_[(size_t) node].size(); }
  // Lowest global rank on that node -- deterministic, needs no election.
  // -1 for a node with NO rank in this map's communicator, which is reachable
  // only in a per-universe view (init_subset): the numbering is inherited from
  // the parent, so a node all of whose ranks are outside the universe keeps its
  // id and has an empty list. Returning -1 rather than dereferencing an empty
  // vector is the whole difference between a named "there is no leader" and
  // undefined behaviour.
  int leader(int node) const
  {
    return ranks_of_[(size_t) node].empty() ? -1 : ranks_of_[(size_t) node].front();
  }

  // D6: the sending lane rank on `node` for traffic destined to `peer_node`,
  // using K_eff(node) = min(K, node_size(node)) lanes (the K_eff lowest
  // global ranks of `node`, ascending). Symmetric usage: called with
  // (my_node(), B, K) for MY sending lane to B, and with (B, my_node(), K)
  // to independently derive B's receiving deputy for traffic from me -- both
  // are the SAME function, called with the two nodes swapped, which is what
  // makes the two ends' choices agree with nothing exchanged.
  int lane_rank(int node, int peer_node, int K) const
  {
    return lane_rank_of(ranks_of_[(size_t) node], peer_node, K);
  }

  // The same computation, PURE and static: given a node's (sorted ascending)
  // rank list directly, with no RbdmkNodeMap instance and no MPI at all.
  // `lane_rank()` is a one-line wrapper over this. Exposed so the D6
  // exhaustive pairwise-agreement unit test can drive many synthetic ragged
  // topologies (nnodes <= 16, K in {1,2,4,8}) as a pure computation, and so
  // it has something to cross-check against an independently-written second
  // implementation (test/rbdmk/test_treenode.cpp) without needing a second
  // RbdmkNodeMap.
  static int lane_rank_of(const std::vector<int> &ranks_of_node, int peer_node, int K);

  // Socket id of `rank` (any rank, not just self): sched_getcpu() +
  // /sys/.../topology/physical_package_id, gathered at init(). -1 if either
  // lookup failed on that rank's platform.
  int socket_of(int rank) const { return socket_of_[(size_t) rank]; }
  int socket_of_self() const { return socket_of_[(size_t) myrank_]; }

  // The splitmix64 finalizer (D6), exposed so the unit test's independent
  // reference implementation and the production one are provably the same
  // three-constant formula and not two texts that happen to agree today.
  // The multiplier constants are macro-overridable so
  // -DRBDMK_RED_NODEMAP_HASH can perturb ONE of two independently-written
  // evaluators in the test and prove the pairwise-agreement gate is not
  // vacuous -- see test/rbdmk/test_treenode.cpp.
  static std::uint64_t splitmix64(std::uint64_t z);

 private:
  static int local_socket_id();    // sched_getcpu() + sysfs; -1 on failure

  MPI_Comm comm_ = MPI_COMM_NULL;
  MPI_Comm node_comm_ = MPI_COMM_NULL;
  int myrank_ = 0;
  bool fake_ = false;
  std::string layout_;    // "block" or "strided"; empty when !fake_
  std::FILE *rpt_ = nullptr;    // banner sink; see set_report() [C1]
  bool rpt_verbose_ = false;

  int my_node_ = 0;
  bool subset_ = false;                      // built by init_subset (D8/R3)
  std::vector<int> node_of_;                 // [rank] -> node, size() == nranks()
  std::vector<std::vector<int>> ranks_of_;    // [node] -> sorted ascending rank list
  std::vector<int> socket_of_;                // [rank] -> physical_package_id, or -1
};

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_NODEMAP_H
