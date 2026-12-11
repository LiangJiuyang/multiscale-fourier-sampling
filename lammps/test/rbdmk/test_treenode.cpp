// Gate for RbdmkNodeMap (docs/superpowers/plans/2026-08-10-tree-comm-opt.md,
// Task 1, D2/D3/D6) plus the D11 locality-accounting integration gate, plus
// (Task 2) the D14/[C22] node-pair matrix accounting gate (Section E) and
// the D14 clock-calibration hang regression (Section F), both below Section
// D. Task 3 appends "part 2" below: RbdmkNodeRelay (Sections H-K plus the
// --liverequest and --redlocality invocations, all documented at their own
// section headers).
//
// ---------------------------------------------------------------------------
// SECTION A -- RbdmkNodeMap direct construction (D2/D3), real MPI
// ---------------------------------------------------------------------------
// Every case here calls RbdmkNodeMap::init(MPI_COMM_WORLD) for real, under a
// chosen RBDMK_TREE_FAKE_NODES/_LAYOUT combination (D3: fake mode is always
// legal here because this box is physically single-node -- see test_no_fake's
// NOTE, which would flag it if that stopped being true). Covers:
//   no-fake        physical mode (nnodes()==1 on this box).
//   ranks==nodes   FAKE_NODES=nprocs: every node has exactly one rank.
//   single-node    FAKE_NODES=1: one node holds every rank (the "96/node"
//                  shape at whatever nprocs this run happens to use).
//   ragged/block, ragged/strided
//                  FAKE_NODES chosen so nprocs does NOT divide evenly,
//                  producing genuinely different node sizes, and asserting
//                  lane_rank() stays a member of a node even when that
//                  node's size is < K (node_size < K, per the brief).
//   socket         socket_of_self() agrees with socket_of(myrank()) and is
//                  never < -1 (a platform where sched_getcpu()/sysfs fails
//                  reports -1, never crashes).
//   lane-consistency  the INSTANCE method lane_rank() agrees with the
//                  STATIC lane_rank_of() it wraps, and every returned lane
//                  is a real member of the source node.
//
// ---------------------------------------------------------------------------
// SECTION B -- D6 exhaustive pairwise lane-agreement [C7], pure computation
// ---------------------------------------------------------------------------
// nnodes <= 16, ragged node sizes (including a node smaller than every K),
// K in {1,2,4,8}: RbdmkNodeMap::lane_rank_of() (production) is compared
// against ref_lane_rank() (an INDEPENDENTLY WRITTEN duplicate of the same
// splitmix64 formula, in this file) for every ordered node pair. Needs no
// MPI state beyond running once -- it is testing the FORMULA, not a running
// RbdmkNodeMap.
//
// FAIL-FIRST (the brief's explicit ask): built with
// -DRBDMK_RED_NODEMAP_HASH, ref_lane_rank()'s own copy of the splitmix64
// constants is perturbed by one hex digit -- production is untouched. This
// simulates "rank B's independently-computed lane disagrees with rank A's"
// (in reality both read the same header and constant, but the whole point
// of an exhaustive agreement gate is to prove it is not vacuous: if the
// formula ever legitimately forked -- a version-skewed binary, a future
// second implementation -- this gate must be ABLE to catch it, and this
// build proves that it can).
//
// ---------------------------------------------------------------------------
// SECTION C -- D11 ACCOUNTING GATE integration [-DRBDMK_RED_LOCALITY_SUM]
// ---------------------------------------------------------------------------
// A small real reduce_leaves/upward/lateral/downward/scatter_leaves round,
// driven with SYNTHETIC leaf payloads (no physics, no RbdmkNear -- exactly
// test_treeleaf.cpp's link footprint: geometry + comm layer only), a FAKE
// node map (so intra-node AND inter-node traffic both occur even on this
// single-workstation test box), and stats turned on. Every phase's
// msgs_local+msgs_intra+msgs_inter == msgs (and bytes, and both recv twins)
// is checked via RbdmkTreePhase::check_locality_accounting(), which is also
// exactly what RbdmkTreeStats::print_reduced() checks in production.
// Built with -DRBDMK_RED_LOCALITY_SUM, the ONE site classify_send() names in
// its own doc comment stops classifying (an omission -- the real-world
// failure shape this gate exists to catch), and check_locality_accounting()
// must MPI_Abort with the "LOCALITY ACCOUNTING FATAL" signature.
//
// ---------------------------------------------------------------------------
// SECTION D -- §19 lateral census keying regression [F1] and the edges
// accounting gate [F2] [-DRBDMK_RED_LOCALITY_SUM_EDGES]
// ---------------------------------------------------------------------------
// F1: node_id() is a PER-LEVEL row-major index, so the same numeric id
// recurs at every level, and the §19 lateral fan-out denominator
// (#(srcbox,dst node)) must be summed per (level,id), never level-blind, or
// two DIFFERENT (level,id) boxes that share an id and a destination node
// get silently merged into one entry -- undercounting the denominator and
// INFLATING the printed ratio (review found this shipped: 1.010 vs. correct
// 1.000 at np=6). test_lateral_census_keying() proves the fix two ways: (a)
// a synthetic edge set with a DELIBERATE cross-level (id, node) collision,
// fed to the shared rbdmk_fanout_census() and to
// rbdmk_fanout_census_buggy_levelblind() (the buggy reference, reproduced on
// purpose), asserting the two disagree at this config -- i.e. the fix is not
// a no-op; and (b) report_lateral_fanout()'s ACTUAL stdout (captured via a
// temp-file redirect) on a real schedule, cross-checked against an
// independently-computed reference walk of that same schedule.
//
// F2: RbdmkTreePhase::check_locality_accounting() now also asserts
// edges_intra + edges_inter == edges_remote (up/down/lat; 0 for
// inject/scatter). -DRBDMK_RED_LOCALITY_SUM_EDGES is the SIBLING RED to
// -DRBDMK_RED_LOCALITY_SUM: the upward recv site's edges classification
// alone stops (msgs/bytes stay correct), so it is THIS assertion, not the
// pre-existing msgs one, that must fire. test_locality_accounting() (above)
// already exercises the passing case at every build; the RED is exercised
// by building this whole binary with -DRBDMK_RED_LOCALITY_SUM_EDGES (see
// run_tree_tests.sh).
//
// ---------------------------------------------------------------------------
// --envmismatch: the D1-pattern collective abort [C9]
// ---------------------------------------------------------------------------
// One rank sets RBDMK_TREE_FAKE_NODES to a DIFFERENT value than every other
// rank before calling init(); the collective MIN/MAX equality check must
// MPI_Abort with a distinctive signature. Run as its own invocation (like
// test_treereduce.cpp's --memcap/--liar), because the expected outcome is
// the whole job aborting, not a clean exit.

#include "rbdmk_nodemap.h"
#include "rbdmk_noderelay.h"
#include "rbdmk_tree_comm.h"
#include "rbdmk_treegeom.h"
#include "tree_test_util.h"

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

using namespace LAMMPS_NS;
using namespace tree_test;

namespace {

// ---------------------------------------------------------------------------
// env helpers
// ---------------------------------------------------------------------------
void set_fake_nodes(int n, const char *layout)
{
  if (n <= 0) {
    unsetenv("RBDMK_TREE_FAKE_NODES");
  } else {
    setenv("RBDMK_TREE_FAKE_NODES", std::to_string(n).c_str(), 1);
  }
  if (layout) setenv("RBDMK_TREE_FAKE_LAYOUT", layout, 1);
  else unsetenv("RBDMK_TREE_FAKE_LAYOUT");
  unsetenv("RBDMK_TREE_FAKE_NODES_FORCE");
}

// ---------------------------------------------------------------------------
// Section A helpers
// ---------------------------------------------------------------------------

// Every rank appears in exactly one ranks_of() list, ascending, consistent
// with node_of()/node_size()/leader().
void check_partition(const RbdmkNodeMap &nm, const char *what)
{
  std::vector<int> seen((size_t) nm.nranks(), 0);
  for (int nd = 0; nd < nm.nnodes(); ++nd) {
    const std::vector<int> &r = nm.ranks_of(nd);
    if (r.empty()) { fail("%s: node %d has zero ranks", what, nd); continue; }
    for (size_t i = 0; i < r.size(); ++i) {
      if (r[i] < 0 || r[i] >= nm.nranks())
        fail("%s: node %d rank[%zu]=%d out of [0,%d)", what, nd, i, r[i], nm.nranks());
      else
        ++seen[(size_t) r[i]];
      if (i > 0 && r[i] <= r[i - 1])
        fail("%s: node %d ranks_of() not strictly ascending at index %zu (%d then %d)", what, nd,
             i, r[i - 1], r[i]);
      if (nm.node_of(r[i]) != nd)
        fail("%s: node_of(%d)=%d but rank %d is listed under node %d", what, r[i],
             nm.node_of(r[i]), r[i], nd);
    }
    if (nm.leader(nd) != r.front())
      fail("%s: leader(%d)=%d != min rank %d", what, nd, nm.leader(nd), r.front());
    if (nm.node_size(nd) != (int) r.size())
      fail("%s: node_size(%d)=%d != ranks_of().size()=%zu", what, nd, nm.node_size(nd), r.size());
  }
  for (int r = 0; r < nm.nranks(); ++r)
    if (seen[(size_t) r] != 1)
      fail("%s: rank %d appears in ranks_of() %d times (must be exactly 1)", what, r,
           seen[(size_t) r]);
}

void test_no_fake()
{
  set_fake_nodes(0, nullptr);
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  if (nm.fake()) fail("no-fake: fake() is true with RBDMK_TREE_FAKE_NODES unset");
  if (nm.myrank() != me) fail("no-fake: myrank()=%d != %d", nm.myrank(), me);
  if (nm.nranks() != nprocs) fail("no-fake: nranks()=%d != %d", nm.nranks(), nprocs);
  check_partition(nm, "no-fake");
  // A fact about THIS box (a single dev workstation), not a general property
  // of physical mode -- flagged rather than asserted, because a future run
  // of this same binary on genuine multi-node hardware should NOT fail here.
  if (nm.nnodes() != 1 && me == 0)
    std::printf(
        "    [no-fake] NOTE: physical nnodes()=%d (this box is not single-node; the local "
        "gate's assumption -- verified elsewhere -- does not hold here, which is fine)\n",
        nm.nnodes());
}

void test_fake_ranks_eq_nodes()
{
  set_fake_nodes(nprocs, "block");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  if (!nm.fake()) fail("ranks==nodes: fake() is false");
  if (nm.nnodes() != nprocs) fail("ranks==nodes: nnodes()=%d != nprocs=%d", nm.nnodes(), nprocs);
  check_partition(nm, "ranks==nodes");
  for (int nd = 0; nd < nm.nnodes(); ++nd)
    if (nm.node_size(nd) != 1)
      fail("ranks==nodes: node %d has size %d, expected 1", nd, nm.node_size(nd));
}

void test_fake_single_node()
{
  set_fake_nodes(1, "block");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  if (nm.nnodes() != 1) fail("single-node: nnodes()=%d != 1", nm.nnodes());
  if (nm.node_size(0) != nprocs)
    fail("single-node: node_size(0)=%d != nprocs=%d", nm.node_size(0), nprocs);
  check_partition(nm, "single-node");
}

// Picks a fake-node count that does NOT evenly divide nprocs (so sizes are
// genuinely ragged) and exercises both layouts plus node_size < K.
void test_fake_ragged(const char *layout)
{
  if (nprocs < 3) {
    if (me == 0)
      std::printf("    [ragged/%s] skipped: needs nprocs>=3, have %d\n", layout, nprocs);
    return;
  }
  int chosen = -1;
  for (int cand = 2; cand < nprocs; ++cand)
    if (nprocs % cand != 0) { chosen = cand; break; }
  if (chosen < 0) {
    if (me == 0)
      std::printf("    [ragged/%s] skipped: nprocs=%d has no ragged fake-node count < nprocs\n",
                  layout, nprocs);
    return;
  }
  set_fake_nodes(chosen, layout);
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  char what[64];
  std::snprintf(what, sizeof(what), "ragged/%s(n=%d)", layout, chosen);
  if (nm.nnodes() != chosen) fail("%s: nnodes()=%d != %d", what, nm.nnodes(), chosen);
  check_partition(nm, what);
  int sz0 = nm.node_size(0);
  bool saw_diff = false;
  for (int nd = 1; nd < nm.nnodes(); ++nd)
    if (nm.node_size(nd) != sz0) saw_diff = true;
  if (!saw_diff)
    fail("%s: no size variation across %d nodes over nprocs=%d -- test picked a non-ragged n",
         what, nm.nnodes(), nprocs);
  // node_size < K: for every node smaller than K=8, lane_rank() must still
  // return one of ITS OWN ranks (K_eff clamps, never indexes past the node).
  for (int nd = 0; nd < nm.nnodes(); ++nd) {
    if (nm.node_size(nd) >= 8) continue;
    for (int K : {1, 2, 4, 8}) {
      const int peer = (nd + 1) % nm.nnodes();
      const int lane = nm.lane_rank(nd, peer, K);
      const std::vector<int> &r = nm.ranks_of(nd);
      if (std::find(r.begin(), r.end(), lane) == r.end())
        fail("%s: lane_rank(%d,%d,K=%d)=%d is not a member of node %d (size %d < K)", what, nd,
             peer, K, lane, nd, nm.node_size(nd));
    }
  }
}

void test_socket()
{
  set_fake_nodes(0, nullptr);
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  const int s = nm.socket_of_self();
  if (nm.socket_of(nm.myrank()) != s)
    fail("socket: socket_of(myrank())=%d != socket_of_self()=%d", nm.socket_of(nm.myrank()), s);
  if (s < -1) fail("socket: socket_of_self()=%d < -1", s);
}

void test_lane_rank_consistency()
{
  const int n = std::max(2, nprocs / 2);
  set_fake_nodes(n, "strided");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  for (int nd = 0; nd < nm.nnodes(); ++nd)
    for (int pd = 0; pd < nm.nnodes(); ++pd)
      for (int K : {1, 2, 4, 8}) {
        const int inst = nm.lane_rank(nd, pd, K);
        const int stat = RbdmkNodeMap::lane_rank_of(nm.ranks_of(nd), pd, K);
        if (inst != stat)
          fail("lane-consistency: lane_rank(%d,%d,%d)=%d != lane_rank_of(...)=%d", nd, pd, K,
               inst, stat);
        const std::vector<int> &r = nm.ranks_of(nd);
        if (std::find(r.begin(), r.end(), inst) == r.end())
          fail("lane-consistency: lane_rank(%d,%d,%d)=%d not a member of node %d", nd, pd, K,
               inst, nd);
      }
}

// ---------------------------------------------------------------------------
// Section B: D6 exhaustive pairwise lane-agreement (pure computation) [C7]
// ---------------------------------------------------------------------------
#ifdef RBDMK_RED_NODEMAP_HASH
// RED: one hex digit different from D6's own constant. Production
// (rbdmk_nodemap.cpp) is NEVER touched by this macro -- only this
// INDEPENDENT reference copy is, which is the point: it simulates a second,
// disagreeing implementation without actually forking the production one.
constexpr std::uint64_t kRefC1 = 0xbf58476d1ce4e5b8ULL;
#else
constexpr std::uint64_t kRefC1 = 0xbf58476d1ce4e5b9ULL;
#endif
constexpr std::uint64_t kRefC2 = 0x94d049bb133111ebULL;

std::uint64_t ref_splitmix64(std::uint64_t z)
{
  z ^= z >> 30;
  z *= kRefC1;
  z ^= z >> 27;
  z *= kRefC2;
  z ^= z >> 31;
  return z;
}

int ref_lane_rank(const std::vector<int> &ranks_of_node, int peer_node, int K)
{
  const int nsz = (int) ranks_of_node.size();
  const int Keff = std::max(1, std::min(K, nsz));
  const std::uint64_t h = ref_splitmix64((std::uint64_t) (std::uint32_t) peer_node);
  return ranks_of_node[(size_t) (h % (std::uint64_t) Keff)];
}

void test_lane_agreement_exhaustive()
{
  struct Case { const char *name; std::vector<int> sizes; };
  const Case cases[] = {
      {"single4", {4}},
      {"uniform4", {3, 3, 3, 3}},
      {"ragged3", {1, 2, 3}},
      {"ragged16", {1, 1, 2, 3, 1, 4, 2, 1, 3, 2, 1, 5, 1, 2, 1, 2}},
      {"all-size1", {1, 1, 1, 1, 1, 1}},
  };
  const int Ks[] = {1, 2, 4, 8};
  long long checked = 0, mismatches = 0;
  for (const Case &c : cases) {
    if ((int) c.sizes.size() > 16) { fail("lane-agreement[%s]: >16 nodes", c.name); continue; }
    std::vector<std::vector<int>> ranks_of(c.sizes.size());
    int next = 0;
    for (size_t nd = 0; nd < c.sizes.size(); ++nd)
      for (int i = 0; i < c.sizes[nd]; ++i) ranks_of[nd].push_back(next++);
    for (int K : Ks) {
      for (size_t a = 0; a < ranks_of.size(); ++a) {
        for (size_t b = 0; b < ranks_of.size(); ++b) {
          if (a == b) continue;
          const int prod = RbdmkNodeMap::lane_rank_of(ranks_of[a], (int) b, K);
          const int ref = ref_lane_rank(ranks_of[a], (int) b, K);
          ++checked;
          if (prod != ref) {
            ++mismatches;
            fail("lane-agreement[%s] node %zu->%zu K=%d: production lane=%d independent "
                 "reference lane=%d -- DISAGREEMENT",
                 c.name, a, b, K, prod, ref);
          }
        }
      }
    }
  }
#ifdef RBDMK_RED_NODEMAP_HASH
  // NOT "every triple": K_eff = min(K, node_size) clamps the hash's modulus,
  // and h % 1 == 0 regardless of which constant produced h, so every triple
  // with K_eff == 1 (K==1, or a node of size 1 under any K) agrees no matter
  // how the reference's constant is perturbed. Only the K_eff>=2 triples can
  // disagree, and only when the two constants' outputs land in different
  // residues mod K_eff -- empirically ~20% of the 1152 triples these five
  // configs produce (measured, not a proof), which is still an overwhelming,
  // unmissable signal that the two evaluators disagree -- just not literally
  // "every triple", and this build must not claim that it is.
  if (me == 0)
    std::printf("    lane-agreement: %lld/%lld triples disagreed under the perturbed hash "
               "(K_eff==1 triples -- K=1, or any node of size 1 -- trivially agree regardless)\n",
               mismatches, checked);
#endif
  if (me == 0)
    std::printf("    lane-agreement: %lld ordered (node,node,K) triples checked%s\n", checked,
#ifdef RBDMK_RED_NODEMAP_HASH
               " [RED build]"
#else
               ""
#endif
    );
}

// ---------------------------------------------------------------------------
// Section C: D11 ACCOUNTING GATE integration [-DRBDMK_RED_LOCALITY_SUM]
// ---------------------------------------------------------------------------
// A minimal synthetic pipeline round: no physics, no atoms -- membership is
// driven directly (like test_treeleaf.cpp), just enough geometry+schedule to
// exercise reduce_leaves/upward/lateral/downward/scatter_leaves for real,
// with a FAKE node map guaranteeing both intra- and inter-node peers.
void test_locality_accounting()
{
  if (nprocs < 2) {
    if (me == 0) std::printf("    [locality] skipped: needs nprocs>=2, have %d\n", nprocs);
    return;
  }
  // A fake node with ~half the ranks each: guarantees SOME peers are
  // intra-node and some are inter-node for every phase that has any peers
  // at all, on a single-workstation test box that would otherwise be 100%
  // intra-node under physical mode.
  set_fake_nodes(std::max(2, nprocs / 2), "block");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);

  const int nroot[3] = {3, 3, 3};
  const int nlev = 2, p = 2;
  const std::vector<int> gf = factorizations(nprocs);
  if (gf.size() < 3) { fail("locality: factorizations(%d) returned nothing", nprocs); return; }
  const int pg[3] = {gf[0], gf[1], gf[2]};
  RbdmkTreeGeom G;
  G.init(nroot, nlev, pg);

  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
  const int mycart = me;

  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);
  // A nonzero excursion so producer regions genuinely overlap neighbouring
  // ranks -- with margin 0 every rank's producer region is exactly its own
  // owned box and reduce_leaves/scatter_leaves would have no wire traffic at
  // all to classify.
  double e[3];
  excursion_for_cells(G, 1.5, e);
  sched.set_excursion(e);

  RbdmkTreeComm<double> tc;
  tc.set_nodemap(&nm);
  tc.set_stats(true);
  tc.init(&sched, p, 1LL << 30);

  const int lv = G.near_leaf_level();
  RbdmkLeafField<double> partials;
  partials.init(nlev, p);
  partials.begin_step();
  // Touch every leaf in this rank's producer region with a deterministic
  // value -- the physics is irrelevant here, only the routing is under test.
  for (int i = 0; i < G.ncell(lv, 0); ++i)
    for (int j = 0; j < G.ncell(lv, 1); ++j)
      for (int k = 0; k < G.ncell(lv, 2); ++k) {
        if (!sched.in_my_producer_region(i, j, k)) continue;
        const long long id = G.node_id(lv, i, j, k);
        std::complex<double> *base = partials.block(id, 0);
        for (int l = 0; l < nlev; ++l)
          for (int s = 0; s < p; ++s) base[(long long) l * p + s] = std::complex<double>(1.0, 0.0);
      }

  tc.reduce_leaves(partials);
  tc.upward();
  std::vector<std::complex<float>> tw(27 * (size_t) p, std::complex<float>(1.0f, 0.0f));
  for (int l = 0; l < nlev; ++l) tc.lateral(l, tw.data());
  // Build-time-static census (D10/§19), called the way production does --
  // AFTER at least one lateral() (harmless either way; it reads the
  // schedule, not any per-step state) and from outside lateral() itself.
  tc.report_lateral_fanout("test channel (double)");
  tc.downward();
  RbdmkLeafField<double> incoming;
  incoming.init(nlev, p);
  tc.scatter_leaves(incoming);
  // The collective half of the §19 scatter fan-out census (see
  // RbdmkLeafTransport::report_scatter_fanout()'s doc) -- exercised here so
  // this test also covers the call site production uses from
  // RBDMK::tree_stats_report(), never from inside scatter() itself.
  tc.transport()->report_scatter_fanout();

  // The invariant every phase must satisfy. This channel is UNFUSED (its own
  // private RbdmkLeafTransport, single client), so RbdmkTreeComm<T>::
  // leaf_round_done()'s per-channel byte attribution is a no-op here (this
  // channel's own data IS the whole wire total) and the full msgs+bytes
  // check is valid on these copies directly -- unlike in production, where
  // inject/scatter are fused (tail+head sharing one RbdmkLeafTransport) and
  // print_reduced() therefore checks only the msgs half of these two copies,
  // routing the bytes half to RBDMK::tree_stats_report() against the shared
  // transport's own un-attributed phase instead (see that gate's own doc
  // comment, and test_fused_locality_and_matrix_accounting() below, which
  // exercises exactly that fused configuration). Under -DRBDMK_RED_LOCALITY_
  // SUM the leaf-reduce send site stops classifying and this MUST MPI_Abort
  // with the "LOCALITY ACCOUNTING FATAL" signature before reaching the
  // printf below.
  tc.stats().inject.check_locality_accounting("inject");
  for (size_t l = 0; l < tc.stats().up.size(); ++l)
    tc.stats().up[l].check_locality_accounting("up");
  for (size_t l = 0; l < tc.stats().lat.size(); ++l)
    tc.stats().lat[l].check_locality_accounting("lat");
  for (size_t l = 0; l < tc.stats().down.size(); ++l)
    tc.stats().down[l].check_locality_accounting("down");
  tc.stats().scatter.check_locality_accounting("scatter");

  // A positive control: this run must actually EXERCISE both buckets on at
  // least one phase somewhere in the world, or the accounting gate above is
  // checking an all-zero invariant and would pass just as easily with the
  // classifier entirely disconnected. Reduced across ranks so it does not
  // depend on which rank happens to see which peers.
  long long local_intra = tc.stats().inject.msgs_intra + tc.stats().scatter.msgs_intra;
  long long local_inter = tc.stats().inject.msgs_inter + tc.stats().scatter.msgs_inter;
  for (const RbdmkTreePhase &ph : tc.stats().lat) {
    local_intra += ph.msgs_intra;
    local_inter += ph.msgs_inter;
  }
  long long g_intra = 0, g_inter = 0;
  MPI_Allreduce(&local_intra, &g_intra, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&local_inter, &g_inter, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0 && (g_intra == 0 || g_inter == 0))
    fail("locality: this run produced intra=%lld inter=%lld msgs world-wide -- need BOTH nonzero "
         "for the accounting gate to be a real test, not a vacuous 0==0",
         g_intra, g_inter);
  if (me == 0)
    std::printf("    locality: world intra=%lld inter=%lld msgs (both must be > 0)\n", g_intra,
               g_inter);
}

// ---------------------------------------------------------------------------
// Section E -- D14/[C22] node-pair matrix accounting gate
// [-DRBDMK_RED_MATRIX_SUM]
// ---------------------------------------------------------------------------
// A synthetic pipeline round like test_locality_accounting()'s (deliberately
// its own independent fixture, not shared, so a future change to one cannot
// silently invalidate the other), but with FAKE_NODES=nprocs -- every rank
// its own node -- so EVERY peer edge is inter-node and the matrix has real
// content to check. Wires a default (all-zero, uncalibrated) RbdmkClockCalib
// -- the [C22] conservation check does not depend on calibration having
// run -- and an RbdmkNodePairMatrix, runs one round of every phase, then
// calls rbdmk_tree_report_node_matrix() with `fp = nullptr` (nothing prints
// in this test; only the [C22] accounting check runs). Under
// -DRBDMK_RED_MATRIX_SUM classify_recv()'s recv-side matrix accumulation is
// disabled EVERYWHERE while the send-side matrix and every msgs/bytes
// counter stay correct, so this MUST abort with the "NODE MATRIX ACCOUNTING
// FATAL" signature.
void test_matrix_accounting()
{
  if (nprocs < 2) {
    if (me == 0) std::printf("    [matrix] skipped: needs nprocs>=2, have %d\n", nprocs);
    return;
  }
  set_fake_nodes(nprocs, "block");    // every rank its own node: all peer traffic is inter-node
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);

  const int nroot[3] = {3, 3, 3};
  const int nlev = 2, p = 2;
  const std::vector<int> gf = factorizations(nprocs);
  if (gf.size() < 3) { fail("matrix: factorizations(%d) returned nothing", nprocs); return; }
  const int pg[3] = {gf[0], gf[1], gf[2]};
  RbdmkTreeGeom G;
  G.init(nroot, nlev, pg);

  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
  const int mycart = me;

  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);
  double e[3];
  excursion_for_cells(G, 1.5, e);
  sched.set_excursion(e);

  RbdmkNodePairMatrix mat;
  mat.init(nm.nnodes(), nm.my_node());
  RbdmkClockCalib calib;    // default: offset=uncertainty=0, done=false -- the
                           // [C22] gate does not need a real calibration.

  RbdmkTreeComm<double> tc;
  tc.set_nodemap(&nm);
  tc.set_stats(true);
  tc.set_clock_calib(&calib);
  tc.set_matrix(&mat);
  tc.init(&sched, p, 1LL << 30);

  const int lv = G.near_leaf_level();
  RbdmkLeafField<double> partials;
  partials.init(nlev, p);
  partials.begin_step();
  for (int i = 0; i < G.ncell(lv, 0); ++i)
    for (int j = 0; j < G.ncell(lv, 1); ++j)
      for (int k = 0; k < G.ncell(lv, 2); ++k) {
        if (!sched.in_my_producer_region(i, j, k)) continue;
        const long long id = G.node_id(lv, i, j, k);
        std::complex<double> *base = partials.block(id, 0);
        for (int l = 0; l < nlev; ++l)
          for (int s = 0; s < p; ++s) base[(long long) l * p + s] = std::complex<double>(1.0, 0.0);
      }

  tc.reduce_leaves(partials);
  tc.upward();
  std::vector<std::complex<float>> tw(27 * (size_t) p, std::complex<float>(1.0f, 0.0f));
  for (int l = 0; l < nlev; ++l) tc.lateral(l, tw.data());
  tc.downward();
  RbdmkLeafField<double> incoming;
  incoming.init(nlev, p);
  tc.scatter_leaves(incoming);

  // Positive control: this run must actually produce SOME inter-node send
  // traffic somewhere, or the [C22] gate below checks an all-zero matrix and
  // would pass just as easily with the accumulation entirely disconnected.
  long long local_send = 0;
  for (long long v : mat.send_bytes) local_send += v;
  long long g_send = 0;
  MPI_Allreduce(&local_send, &g_send, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0 && g_send == 0)
    fail("matrix: this run produced ZERO inter-node send bytes world-wide -- the [C22] gate would "
         "be checking an all-zero matrix, not a real test");

  // The gate itself. MUST MPI_Abort here, with the NODE MATRIX signature,
  // under -DRBDMK_RED_MATRIX_SUM.
  rbdmk_tree_report_node_matrix(nullptr, MPI_COMM_WORLD, mat, "test matrix");
  if (me == 0)
    std::printf("    matrix: [C22] send/recv conservation held (world send bytes=%lld)\n", g_send);
}

// ---------------------------------------------------------------------------
// Section G -- the FUSED-channel regression for the RELOCATED D11 gate
// [-DRBDMK_RED_LOCALITY_SUM] and the [C22] matrix gate [-DRBDMK_RED_MATRIX_SUM]
// ---------------------------------------------------------------------------
// Task 2 review found that deleting the two check_locality_accounting() calls
// RBDMK::tree_stats_report() makes (the RELOCATED D11 gate -- moved there
// because RbdmkTreeComm<T>::leaf_round_done()'s per-channel byte attribution
// on a FUSED leaf transport invalidates the check on the attributed copies;
// see that function's doc comment and print_reduced()'s own note just above
// its now msgs-only inject/scatter checks) leaves every OTHER gate green:
// test_locality_accounting() (Section C) and test_matrix_accounting()
// (Section E) both build an UNFUSED, single-channel RbdmkTreeComm, and a
// single channel's own data IS the whole wire total, so leaf_round_done()'s
// attribution rewrite is a no-op there -- neither test would have caught the
// bug the relocation exists to fix. This section closes that gap: a genuine
// FUSED tail(float)+head(double) pair on ONE shared RbdmkLeafTransport (the
// production layout: registration order tail-then-head, matching
// RBDMK::init_tree_channels(), and test_treeleaf.cpp's own MODE_FUSED), one
// real round with nonzero data on BOTH channels, three things proven:
//
//  (1) THE BUG IS REAL HERE. check_locality_accounting()'s own bytes
//      invariant (local+intra+inter == bytes) is inlined here rather than
//      called -- calling it would MPI_Abort the test on the very mismatch
//      this step exists to DEMONSTRATE -- and found VIOLATED on the
//      per-channel attributed inject/scatter copies somewhere in the world.
//      I.e. this fused config genuinely reproduces the failure shape the
//      relocation fixed, unlike Section C/E's unfused fixtures.
//  (2) THE FIX IS CORRECT. The RELOCATED call -- check_locality_accounting()
//      on the shared transport's OWN phase(true)/phase(false), EXACTLY
//      rbdmk.cpp's call site -- passes (does not abort) on this same round.
//  (3) THE RED FIRES THROUGH THE FIX'S OWN CALL SITE. Under
//      -DRBDMK_RED_LOCALITY_SUM, it is (2)'s call that must abort, with the
//      "LOCALITY ACCOUNTING FATAL" signature -- proving the fused path is
//      not somehow shielded from the RED by the attribution rewrite.
//
// [C22] gets the same fused treatment in the same round: rbdmk_tree_report_
// node_matrix() runs against the shared transport's matrix accumulation,
// so the matrix gate is proven against real FUSED traffic too (not just
// Section E's unfused traffic), and under -DRBDMK_RED_MATRIX_SUM aborts with
// the "NODE MATRIX ACCOUNTING FATAL" signature from this fused path.
void test_fused_locality_and_matrix_accounting()
{
  if (nprocs < 2) {
    if (me == 0) std::printf("    [fused-locality] skipped: needs nprocs>=2, have %d\n", nprocs);
    return;
  }
  // Mixed intra/inter, like Section C -- also gives [C22] real inter-node
  // traffic to check, like Section E.
  set_fake_nodes(std::max(2, nprocs / 2), "block");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);

  const int nroot[3] = {3, 3, 3};
  const int nlev = 2, p = 2, p2 = 3;    // deliberately different widths (as
                                        // test_treeleaf.cpp's own harness
                                        // does): a fused layout that happened
                                        // to size both channels identically
                                        // could hide a region mix-up.
  const std::vector<int> gf = factorizations(nprocs);
  if (gf.size() < 3) { fail("fused-locality: factorizations(%d) returned nothing", nprocs); return; }
  const int pg[3] = {gf[0], gf[1], gf[2]};
  RbdmkTreeGeom G;
  G.init(nroot, nlev, pg);

  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
  const int mycart = me;

  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, mycart);
  double e[3];
  excursion_for_cells(G, 1.5, e);
  sched.set_excursion(e);

  RbdmkNodePairMatrix mat;
  mat.init(nm.nnodes(), nm.my_node());
  RbdmkClockCalib calib;    // default, uncalibrated -- [C22] does not need it.

  RbdmkLeafTransport trans;
  RbdmkTreeComm<float> tail;     // registered FIRST: production's wire order
  RbdmkTreeComm<double> head;    // registered SECOND

  // Production (RBDMK::init_tree_channels()) wires these on the SHARED
  // TRANSPORT directly, in ADDITION to each channel -- classification
  // actually happens at the transport layer, so this quartet is what makes
  // trans.phase()'s locality fields real rather than all-zero.
  trans.set_nodemap(&nm);
  trans.set_stats(true);
  trans.set_clock_calib(&calib);
  trans.set_matrix(&mat);

  tail.set_nodemap(&nm);
  tail.set_stats(true);
  tail.set_clock_calib(&calib);
  tail.set_matrix(&mat);
  tail.set_channel_label("test tail channel (float)");
  head.set_nodemap(&nm);
  head.set_stats(true);
  head.set_clock_calib(&calib);
  head.set_matrix(&mat);
  head.set_channel_label("test head channel (double)");

  tail.init(&sched, p, 0, &trans);
  head.init(&sched, p2, 0, &trans);
  trans.init(&sched, 0);

  const int lv = G.near_leaf_level();
  RbdmkLeafField<float> partials_tail;
  RbdmkLeafField<double> partials_head;
  partials_tail.init(nlev, p);
  partials_head.init(nlev, p2);
  partials_tail.begin_step();
  partials_head.begin_step();
  // The ONE-LAYOUT premise: both channels bin the SAME leaf set. Touch every
  // leaf in this rank's producer region with a deterministic nonzero value on
  // BOTH channels, so BOTH have real, nonzero own-data bytes to attribute --
  // if either channel's own data were zero here the attribution rewrite
  // would be a no-op for it and (1) below would not reproduce.
  for (int i = 0; i < G.ncell(lv, 0); ++i)
    for (int j = 0; j < G.ncell(lv, 1); ++j)
      for (int k = 0; k < G.ncell(lv, 2); ++k) {
        if (!sched.in_my_producer_region(i, j, k)) continue;
        const long long id = G.node_id(lv, i, j, k);
        std::complex<float> *bt = partials_tail.block(id, 0);
        for (int l = 0; l < nlev; ++l)
          for (int s = 0; s < p; ++s) bt[(long long) l * p + s] = std::complex<float>(1.0f, 0.0f);
        std::complex<double> *bh = partials_head.block(id, 0);
        for (int l = 0; l < nlev; ++l)
          for (int s = 0; s < p2; ++s) bh[(long long) l * p2 + s] = std::complex<double>(2.0, 0.0);
      }

  tail.set_reduce_input(partials_tail);
  head.set_reduce_input(partials_head);
  trans.reduce();

  // The tree interior (upward/lateral/downward) is not under test here --
  // Section C/E's own fixtures already cover it, and it is unaffected by
  // fusion (per-channel by construction; see print_reduced()'s doc comment).
  // Bypass it exactly as test_treeleaf.cpp's own MODE_FUSED cases do:
  // populate each channel's J(lv) straight from its own mirror list.
  {
    const int wsc_t = 2 * nlev * p, wsc_h = 2 * nlev * p2;    // re/im interleaved,
                                                              // as J's raw T* storage is
                                                              // (matching test_treeleaf.cpp).
    RbdmkNodeFieldT<float> &JLt = tail.J(lv);
    for (int k = 0; k < tail.n_recv_peers(); ++k) {
      const long long *ids = tail.mirror_ids(k);
      for (int m = 0; m < tail.mirror_count(k); ++m) {
        int c[3];
        G.node_coords(lv, ids[m], c);
        float *d = JLt.at(c[0], c[1], c[2]);
        for (int j = 0; j < wsc_t; ++j) d[j] = 3.0f;
      }
    }
    RbdmkNodeFieldT<double> &JLh = head.J(lv);
    for (int k = 0; k < head.n_recv_peers(); ++k) {
      const long long *ids = head.mirror_ids(k);
      for (int m = 0; m < head.mirror_count(k); ++m) {
        int c[3];
        G.node_coords(lv, ids[m], c);
        double *d = JLh.at(c[0], c[1], c[2]);
        for (int j = 0; j < wsc_h; ++j) d[j] = 4.0;
      }
    }
  }

  RbdmkLeafField<float> incoming_tail;
  RbdmkLeafField<double> incoming_head;
  incoming_tail.init(nlev, p);
  incoming_head.init(nlev, p2);
  tail.set_scatter_output(incoming_tail);
  head.set_scatter_output(incoming_head);
  trans.scatter();

  // ---- (1) the bug is real here: attributed copies violate bytes -------
  auto bytes_ok = [](const RbdmkTreePhase &ph) {
    return ph.bytes_local + ph.bytes_intra + ph.bytes_inter == ph.bytes;
  };
  int local_mismatch = 0;
  if (!bytes_ok(tail.stats().inject) || !bytes_ok(head.stats().inject) ||
      !bytes_ok(tail.stats().scatter) || !bytes_ok(head.stats().scatter))
    local_mismatch = 1;
  int global_mismatch = 0;
  MPI_Allreduce(&local_mismatch, &global_mismatch, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (me == 0 && !global_mismatch)
    fail("fused-locality: expected the PER-CHANNEL attributed inject/scatter bytes to violate "
         "local+intra+inter==bytes SOMEWHERE in this fused round -- that IS the bug the relocated "
         "check exists to route around -- but no rank saw a mismatch; this config no longer "
         "reproduces it and the test's premise needs revisiting");

  // ---- positive control for [C22]: real inter-node send traffic --------
  long long local_send = 0;
  for (long long v : mat.send_bytes) local_send += v;
  long long g_send = 0;
  MPI_Allreduce(&local_send, &g_send, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0 && g_send == 0)
    fail("fused-locality: this fused round produced ZERO inter-node send bytes world-wide -- the "
         "[C22] gate below would be checking an all-zero matrix");

  // ---- (2)/(3): the RELOCATED call site, verbatim -- rbdmk.cpp's own ----
  // tree_stats_report() calls exactly this, on exactly this object (the
  // shared transport's own phase, never a per-channel copy). MUST pass here;
  // MUST MPI_Abort with "LOCALITY ACCOUNTING FATAL" under
  // -DRBDMK_RED_LOCALITY_SUM.
  trans.phase(true).check_locality_accounting("fused inject");
  trans.phase(false).check_locality_accounting("fused scatter");

  // The [C22] matrix gate, same fused round. MUST pass here; MUST
  // MPI_Abort with "NODE MATRIX ACCOUNTING FATAL" under
  // -DRBDMK_RED_MATRIX_SUM.
  rbdmk_tree_report_node_matrix(nullptr, MPI_COMM_WORLD, mat, "fused test matrix");

  if (me == 0)
    std::printf("    fused-locality: attribution bug reproduced (world mismatch=%d), relocated "
               "D11 gate + [C22] both held on the fused path (world send bytes=%lld)\n",
               global_mismatch, g_send);
}

// ---------------------------------------------------------------------------
// Section F -- D14 clock calibration: the hang regression [FATAL BUG note,
// rbdmk_tree_calibrate_clock()'s own header doc]
// ---------------------------------------------------------------------------
// A real, unmodified call to rbdmk_tree_calibrate_clock() over the whole
// MPI_COMM_WORLD this binary is running on. The EARLIER version of that
// function put MPI_Barrier inside rank 0's per-peer loop, so every rank
// but 0 called it far fewer times than rank 0 did -- a genuine deadlock
// that no unit-level gate caught (test_locality_accounting()/
// test_matrix_accounting() above never call this function at all; they
// wire a default-constructed RbdmkClockCalib directly) and that surfaced
// only inside a real multi-rank RBDMK_TREE_STATS=1 LAMMPS invocation. This
// test's ENTIRE value is that a reintroduced barrier-count mismatch makes
// it HANG, and run_tree_tests.sh's GATE_TIMEOUT (the shell-level watchdog
// every np invocation in this binary already runs under) converts that
// hang into a FAILED/TIMED-OUT gate rather than a silent gap -- the
// fail-first proof this plan requires for a hang-shaped failure mode,
// supplied by the harness that was already there rather than a bespoke
// second one.
void test_clock_calibration()
{
  RbdmkClockCalib calib;
  rbdmk_tree_calibrate_clock(MPI_COMM_WORLD, calib);
  if (!calib.done) fail("clock-calibration: done is false after a real calibration call");
  if (me == 0) {
    if (calib.offset != 0.0 || calib.uncertainty != 0.0)
      fail("clock-calibration: rank 0 (the reference) has offset=%.9g uncertainty=%.9g, "
           "expected exactly 0/0",
           calib.offset, calib.uncertainty);
  } else if (calib.uncertainty < 0.0) {
    fail("clock-calibration: rank %d has a negative uncertainty (%.9g)", me, calib.uncertainty);
  }
  if (me == 0)
    std::printf("    clock-calibration: np=%d completed without hanging (rank 0 offset=0 "
               "exactly)\n",
               nprocs);
}

// ---------------------------------------------------------------------------
// Section D helpers: capture one rank's stdout to a temp file and hand back
// its contents. Used ONLY to check report_lateral_fanout()'s ACTUAL printed
// numbers against an independent recomputation -- every rank must still
// CALL the function (its Allreduce is collective), but only rank 0 writes
// anything, so only rank 0 redirects.
// ---------------------------------------------------------------------------
std::string capture_rank0_stdout(const std::function<void()> &fn)
{
  if (me != 0) {
    fn();
    return std::string();
  }
  char tmpl[] = "/tmp/rbdmk_latcensus_XXXXXX";
  const int fd = mkstemp(tmpl);
  std::string result;
  if (fd < 0) {
    fn();    // can't capture -- still call fn() so the collective inside still runs
    return result;
  }
  std::fflush(stdout);
  const int saved = dup(1);
  dup2(fd, 1);
  fn();
  std::fflush(stdout);
  dup2(saved, 1);
  close(saved);
  close(fd);
  FILE *rf = std::fopen(tmpl, "r");
  if (rf) {
    char buf[8192];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, rf);
    buf[n] = '\0';
    result.assign(buf, n);
    std::fclose(rf);
  }
  std::remove(tmpl);
  return result;
}

// Pulls the integer following `key` (e.g. "dst rank)=") out of `text`.
// Returns -1 if not found -- the caller treats that as a hard failure, not
// a silent skip.
long long parse_after(const std::string &text, const char *key)
{
  const size_t pos = text.find(key);
  if (pos == std::string::npos) return -1;
  return std::strtoll(text.c_str() + pos + std::strlen(key), nullptr, 10);
}

void test_lateral_census_keying()
{
  // ---- (a) synthetic edges with a DELIBERATE cross-level collision -------
  // Two levels, id 5 recurring at both (node_id() is per-level, so this is
  // exactly what production sees): at level 0, box 5 goes to node 7; at
  // level 1, a DIFFERENT box that also happens to be numbered 5 ALSO goes
  // to node 7. A level-blind aggregator sees (node=7, id=5) once; the
  // correct one sees (level=0,id=5)->{7} and (level=1,id=5)->{7} as TWO
  // separate entries, each contributing 1 to the denominator.
  {
    const std::vector<std::tuple<int, long long, int>> edges = {
        {0, 5, 7}, {0, 5, 9}, {1, 5, 7}, {1, 9, 3},
    };
    const RbdmkFanoutCensus c = rbdmk_fanout_census(edges);
    const long long buggy = rbdmk_fanout_census_buggy_levelblind(edges);
    // Correct: (0,5)->{7,9} distinct=2, (1,5)->{7} distinct=1, (1,9)->{3}
    // distinct=1 => distinct_pairs = 4, pairs = 4 (no collapse at all here
    // since node sets differ per level even at the colliding id).
    if (c.pairs != 4) fail("lat-census-keying: pairs=%lld, expected 4", c.pairs);
    if (c.distinct_pairs != 4)
      fail("lat-census-keying: distinct_pairs=%lld, expected 4 (no collapse: (level,id) keying "
           "keeps (0,5) and (1,5) apart even though both id=5 map partly to node 7)",
           c.distinct_pairs);
    // Buggy (level-blind): id=5 merges (0,5)->{7,9} and (1,5)->{7} into ONE
    // entry {7,9}, distinct=2; id=9 stays {3}, distinct=1. Total = 3 < 4.
    if (buggy != 3)
      fail("lat-census-keying: buggy_levelblind=%lld, expected 3 (this config must actually "
           "exercise the collision, or the comparison below is vacuous)",
           buggy);
    if (buggy >= c.distinct_pairs)
      fail("lat-census-keying: buggy(%lld) >= correct(%lld) -- the synthetic config does not "
           "demonstrate the fix changes behaviour",
           buggy, c.distinct_pairs);
    if (me == 0)
      std::printf("    lat-census-keying(a): correct distinct_pairs=%lld, buggy level-blind "
                 "would print %lld (collision demonstrated)\n",
                 c.distinct_pairs, buggy);
  }

  // ---- (b) report_lateral_fanout()'s real output vs. an independent walk -
  if (nprocs < 3) {
    if (me == 0) std::printf("    [lat-census-keying(b)] skipped: needs nprocs>=3, have %d\n", nprocs);
    return;
  }
  set_fake_nodes(2, "block");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  const int nroot[3] = {3, 3, 3};
  const int nlev = 2, p = 2;    // nlev>=2 so ids collide across levels, per F1
  const std::vector<int> gf = factorizations(nprocs);
  if (gf.size() < 3) { fail("lat-census-keying(b): factorizations(%d) empty", nprocs); return; }
  const int pg[3] = {gf[0], gf[1], gf[2]};
  RbdmkTreeGeom G;
  G.init(nroot, nlev, pg);
  std::vector<int> rank_map((size_t) nprocs);
  for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
  RbdmkTreeSchedule sched;
  sched.init(MPI_COMM_WORLD, &G, rank_map, me);
  const double e0[3] = {0.0, 0.0, 0.0};
  sched.set_excursion(e0);

  RbdmkTreeComm<double> tc;
  tc.set_nodemap(&nm);
  tc.set_stats(true);
  tc.init(&sched, p, 1LL << 30);

  // Independent reference: walk the schedule directly, exactly as
  // report_lateral_fanout() does internally, but written separately here.
  long long ref_pairs_rank = 0;
  std::map<std::pair<int, long long>, std::set<int>> ref_src_nodes;
  for (int l = 0; l < nlev; ++l) {
    const RbdmkTreeSchedule::LatLevel &L = sched.lat_level(l);
    for (const RbdmkTreeSchedule::LatPeer &pr : L.sends) {
      const int dnode = nm.node_of(pr.rank);
      for (long long id : pr.ids) {
        ++ref_pairs_rank;
        ref_src_nodes[{l, id}].insert(dnode);
      }
    }
  }
  long long ref_pairs_node = 0;
  for (const auto &kv : ref_src_nodes) ref_pairs_node += (long long) kv.second.size();
  long long g_rank = 0, g_node = 0;
  MPI_Allreduce(&ref_pairs_rank, &g_rank, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(&ref_pairs_node, &g_node, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

  const std::string captured =
      capture_rank0_stdout([&]() { tc.report_lateral_fanout("lat-census-keying-test"); });
  if (me == 0) {
    const long long printed_rank = parse_after(captured, "dst rank)=");
    const long long printed_node = parse_after(captured, "dst node)=");
    if (printed_rank < 0 || printed_node < 0)
      fail("lat-census-keying(b): could not parse report_lateral_fanout()'s SEND line from "
           "captured stdout (%zu bytes captured)",
           captured.size());
    else if (printed_rank != g_rank)
      fail("lat-census-keying(b): printed SEND numerator %lld != independently-walked %lld",
           printed_rank, g_rank);
    else if (printed_node != g_node)
      fail("lat-census-keying(b): printed SEND denominator %lld != independently-walked "
           "(level,id)-keyed %lld -- this is F1: the denominator must be summed per (level,id)",
           printed_node, g_node);
    else
      std::printf("    lat-census-keying(b): report_lateral_fanout() printed #(srcbox,dst "
                 "rank)=%lld #(srcbox,dst node)=%lld, matching the independent walk\n",
                 printed_rank, printed_node);
  }
}

// ---------------------------------------------------------------------------
// SECTION H -- RbdmkNodeRelay (Task 3, D4/D6/D7/D13): the synthetic edge model
// ---------------------------------------------------------------------------
// The relay is a TRANSPORT, so its gate needs no physics and no schedule: it
// needs a logical edge set both endpoints derive identically, content that is
// a pure function of (src, dst, phase), and block payloads distinct enough
// that a directory mispairing cannot cancel out.
//
// THE EDGE SET IS A PURE PREDICATE over (a, b) evaluated against the SAME
// RbdmkNodeMap on every rank, which is how "both endpoints of every logical
// edge register it" (D7 step 2) is guaranteed here -- exactly the property the
// production schedules have and that the relay's two-sided epoch build relies
// on. Three patterns are driven: dense (every inter-node ordered pair), a
// sparse residue pattern, and an even-sources-only pattern, so the derived
// G/T/D edge sets are ragged in different ways.
//
// PHASE PATTERNS. Three phases per epoch:
//   ph 0  every registered edge stages content.
//   ph 1  NOTHING is staged anywhere. Every registered MPI edge at EVERY stage
//         must still carry exactly ONE packet -- EMPTY. That rule is not an
//         optimization to skip: the receive graph is a pure function of the
//         EPOCH (D7 step 4), so a skipped send is a receive that can never
//         complete, and it is only because every edge always sends that the
//         O2 deadlock-freedom argument is inherited stage by stage [R1].
//         This phase is what proves the empty packets are really emitted.
//   ph 2  half the registered edges stage and half stay idle -- the mixed case
//         where the one-packet rule is doing real work.
//
// LOCAL EDGES. A self-G edge (the source rank IS its own lane for that
// destination node) and a self-D edge (the deputy IS the consumer) are memcpy
// handoffs, never MPI messages [D4 edge classification]. The counter gate
// below asserts BOTH halves of that: the MPI message count equals the number
// of registered MPI edges (so the local edge added nothing to the wire) AND
// the local handoff count is exactly 1 per phase (so the bytes really moved).
// The FAKE_NODES=nprocs cases are the extreme: every rank is its own node,
// hence its own lane and its own deputy, so every G and D edge is LOCAL.
namespace relaymodel {

int pattern = 0;

bool inter_node(const RbdmkNodeMap &nm, int a, int b)
{
  return a != b && nm.node_of(a) != nm.node_of(b);
}

// Both endpoints evaluate THIS function, so the edge set needs no negotiation.
bool has_edge(const RbdmkNodeMap &nm, int a, int b)
{
  if (!inter_node(nm, a, b)) return false;
  switch (pattern) {
    case 1: return ((a + b) % 3) == 0;
    case 2: return (a % 2) == 0;
    default: return true;
  }
}

int nrefs_of(int a, int b) { return 1 + ((a + b) % 2); }
// Keyed by the SOURCE RANK and the reference index only -- never by the
// destination rank -- so two consumers on one node reference the SAME key and
// the [C4] dedup domain (once per source rank -> destination node) is actually
// exercised by the ordinary cases, not only by the dedicated dedup test.
long long block_key(int a, int r) { return 1000LL * (a + 1) + r; }
size_t block_bytes(long long k) { return 16 + (size_t) (k % 3) * 8; }
// DISTINCT SENTINEL per key AND per offset: a directory that paired the wrong
// block with the wrong reference cannot produce these bytes by accident (the
// re-review's explicit ask -- a constant fill would let a mispairing cancel).
unsigned char block_byte(long long k, size_t i)
{
  return (unsigned char) (0x5A ^ (int) ((k * 29 + (long long) i * 7) & 0xff));
}
size_t sec_bytes(int a, int b, int ph)
{
  return 8 + (size_t) (((a * 7 + b * 13 + ph) % 5)) * 8;
}
unsigned char sec_byte(int a, int b, int ph, size_t i)
{
  return (unsigned char) (0xA0 ^ (int) ((a * 31 + b * 17 + ph * 5 + (int) i) & 0xff));
}
// The registered BOUND: the max over every phase this fixture drives, plus the
// bytes of every block the edge references. Both endpoints compute it from the
// same pure functions -- which is what the D7 signature cross-check enforces.
long long edge_bound(int a, int b)
{
  size_t m = 0;
  for (int ph = 0; ph < 8; ++ph) m = std::max(m, sec_bytes(a, b, ph));
  long long tot = (long long) m;
  for (int r = 0; r < nrefs_of(a, b); ++r) tot += (long long) block_bytes(block_key(a, r));
  return tot;
}
bool stages(int a, int b, int ph)
{
  if (ph == 1) return false;                    // the ZERO-TRAFFIC phase
  if (ph == 2) return ((a + b + ph) % 2) == 0;    // partially staged
  return true;
}

void build_edges(const RbdmkNodeMap &nm, std::vector<RbdmkRelayEdge> &out,
                 std::vector<RbdmkRelayEdge> &in)
{
  out.clear();
  in.clear();
  for (int b = 0; b < nprocs; ++b) {
    if (has_edge(nm, me, b)) {
      RbdmkRelayEdge e;
      e.grank = b;
      e.max_bytes = edge_bound(me, b);
      e.max_sections = 1;
      e.max_refs = nrefs_of(me, b);
      out.push_back(e);
    }
    if (has_edge(nm, b, me)) {
      RbdmkRelayEdge e;
      e.grank = b;
      e.max_bytes = edge_bound(b, me);
      e.max_sections = 1;
      e.max_refs = nrefs_of(b, me);
      in.push_back(e);
    }
  }
}

}    // namespace relaymodel

// Drives ONE phase and checks everything that can be checked about it: the
// delivered content, the one-packet-per-MPI-edge rule at all three stages, the
// LOCAL-edge rule, and the drain.
void relay_run_phase(const RbdmkNodeMap &nm, RbdmkNodeRelay &R, int ph, const char *what,
                     bool slow_lane, long long *world_t_msgs = nullptr)
{
  using namespace relaymodel;
  R.reset_counters();
  R.begin(ph);

  // (b) SLOW LANE WITHIN A PHASE: one set of lane ranks is delayed after
  // begin() (its receives are posted) but before its G sends. Everybody else
  // proceeds. The phase must still complete correctly -- which is the point:
  // no completion anywhere depends on when another rank gets around to its
  // step-time work, only on the epoch-static receive graph [R1].
  if (slow_lane && R.n_t_send() > 0 && nm.my_node() == 0) usleep(150000);

  for (int b = 0; b < nprocs; ++b) {
    if (!has_edge(nm, me, b) || !stages(me, b, ph)) continue;
    const int nd = nm.node_of(b);
    std::vector<long long> refs;
    for (int r = 0; r < nrefs_of(me, b); ++r) {
      const long long k = block_key(me, r);
      std::vector<unsigned char> blk(block_bytes(k));
      for (size_t i = 0; i < blk.size(); ++i) blk[i] = block_byte(k, i);
      // Repeated for every consumer on that node that references it: the relay
      // must store it ONCE [C4].
      R.stage_block(nd, k, blk.data(), blk.size());
      refs.push_back(k);
    }
    std::vector<unsigned char> sec(sec_bytes(me, b, ph));
    for (size_t i = 0; i < sec.size(); ++i) sec[i] = sec_byte(me, b, ph, i);
    R.stage(b, sec.data(), sec.size(), refs.data(), (int) refs.size());
  }
  R.flush();

  std::map<int, std::vector<unsigned char>> got_sec;              // src -> section bytes
  std::map<int, std::vector<long long>> got_refs;                 // src -> refs
  std::map<std::pair<int, long long>, std::vector<unsigned char>> got_blk;
  int dup_sections = 0;
  R.deliver(
      [&](int src, const void *d, size_t n, const long long *refs, int nrefs) {
        if (got_sec.count(src)) ++dup_sections;
        const unsigned char *u = (const unsigned char *) d;
        got_sec[src].assign(u, u + n);
        got_refs[src].assign(refs, refs + nrefs);
      },
      [&](int src, long long k, const void *d, size_t n) {
        const unsigned char *u = (const unsigned char *) d;
        got_blk[{src, k}].assign(u, u + n);
      });
  R.finish();

  if (R.live_requests() != 0)
    fail("%s ph%d: %d live request(s) after finish()", what, ph, R.live_requests());

  // ---- delivered content ---------------------------------------------------
  int expected = 0;
  for (int a = 0; a < nprocs; ++a) {
    if (!has_edge(nm, a, me) || !stages(a, me, ph)) continue;
    ++expected;
    if (!got_sec.count(a)) {
      fail("%s ph%d: no section delivered from grank %d", what, ph, a);
      continue;
    }
    const std::vector<unsigned char> &s = got_sec[a];
    if (s.size() != sec_bytes(a, me, ph)) {
      fail("%s ph%d: section from %d has %zu bytes, expected %zu", what, ph, a, s.size(),
           sec_bytes(a, me, ph));
      continue;
    }
    for (size_t i = 0; i < s.size(); ++i)
      if (s[i] != sec_byte(a, me, ph, i)) {
        fail("%s ph%d: section from %d byte %zu = 0x%02x, expected 0x%02x", what, ph, a, i,
             s[i], sec_byte(a, me, ph, i));
        break;
      }
    const int nr = nrefs_of(a, me);
    if ((int) got_refs[a].size() != nr) {
      fail("%s ph%d: section from %d carries %zu refs, expected %d", what, ph, a,
           got_refs[a].size(), nr);
      continue;
    }
    for (int r = 0; r < nr; ++r) {
      const long long k = block_key(a, r);
      if (got_refs[a][(size_t) r] != k) {
        fail("%s ph%d: section from %d ref %d = %lld, expected %lld", what, ph, a, r,
             got_refs[a][(size_t) r], k);
        continue;
      }
      const auto it = got_blk.find({a, k});
      if (it == got_blk.end()) {
        fail("%s ph%d: block (%d,%lld) referenced but never delivered", what, ph, a, k);
        continue;
      }
      if (it->second.size() != block_bytes(k)) {
        fail("%s ph%d: block (%d,%lld) has %zu bytes, expected %zu", what, ph, a, k,
             it->second.size(), block_bytes(k));
        continue;
      }
      for (size_t i = 0; i < it->second.size(); ++i)
        if (it->second[i] != block_byte(k, i)) {
          fail("%s ph%d: block (%d,%lld) byte %zu = 0x%02x, expected 0x%02x (SENTINEL mismatch -- "
               "a directory mispairing cannot cancel with these patterns)",
               what, ph, a, k, i, it->second[i], block_byte(k, i));
          break;
        }
    }
  }
  if (dup_sections) fail("%s ph%d: %d duplicate section(s) delivered", what, ph, dup_sections);
  if ((int) got_sec.size() != expected)
    fail("%s ph%d: %zu sections delivered, expected exactly %d", what, ph, got_sec.size(),
         expected);
  const RbdmkRelayCounters &c = R.counters();
  if (c.delivered_sections != expected)
    fail("%s ph%d: relay counted %lld delivered sections, expected %d", what, ph,
         c.delivered_sections, expected);

  // ---- ONE PACKET PER REGISTERED MPI EDGE PER PHASE, EMPTY INCLUDED [R1] ---
  // The O2-inheritance citation, in force at all three stages: the receive
  // counts are a pure function of the EPOCH, so an edge that stages nothing
  // still owes its packet.
  if (c.g_msgs != R.n_g_send_mpi())
    fail("%s ph%d: %lld Stage-G packets sent for %d registered MPI G edges -- the rule is exactly "
         "one per edge per phase, EMPTY included [R1]",
         what, ph, c.g_msgs, R.n_g_send_mpi());
  if (c.t_msgs != R.n_t_send())
    fail("%s ph%d: %lld trunk packets sent for %d registered trunk edges [R1]", what, ph, c.t_msgs,
         R.n_t_send());
  if (c.d_msgs != R.n_d_send_mpi())
    fail("%s ph%d: %lld Stage-D packets sent for %d registered MPI D edges [R1]", what, ph,
         c.d_msgs, R.n_d_send_mpi());
  if (c.g_recv != R.n_g_recv_mpi())
    fail("%s ph%d: %lld Stage-G packets received for %d registered receives", what, ph, c.g_recv,
         R.n_g_recv_mpi());
  if (c.t_recv != R.n_t_recv())
    fail("%s ph%d: %lld trunk packets received for %d registered receives", what, ph, c.t_recv,
         R.n_t_recv());
  if (c.d_recv != R.n_d_recv_mpi())
    fail("%s ph%d: %lld Stage-D packets received for %d registered receives", what, ph, c.d_recv,
         R.n_d_recv_mpi());
  // ---- LOCAL edges: no MPI message, but the bytes still moved -------------
  if (c.g_local != (R.has_self_g() ? 1 : 0))
    fail("%s ph%d: g_local=%lld with has_self_g=%d -- a self-G edge is exactly one memcpy handoff "
         "per phase and never an MPI message [D4]",
         what, ph, c.g_local, (int) R.has_self_g());
  if (c.d_local != (R.has_self_d() ? 1 : 0))
    fail("%s ph%d: d_local=%lld with has_self_d=%d [D4]", what, ph, c.d_local,
         (int) R.has_self_d());
  if (R.has_self_g() && c.g_local_bytes <= 0)
    fail("%s ph%d: the self-G handoff moved %lld bytes -- a LOCAL edge carries no message but it "
         "must still carry the content",
         what, ph, c.g_local_bytes);
  if (ph == 1) {
    // The zero-traffic phase: every packet at every stage must be EMPTY.
    if (c.g_empty != c.g_msgs || c.t_empty != c.t_msgs || c.d_empty != c.d_msgs)
      fail("%s ph1: empty/total mismatch G %lld/%lld T %lld/%lld D %lld/%lld -- with nothing "
           "staged every registered edge must carry an EMPTY packet",
           what, c.g_empty, c.g_msgs, c.t_empty, c.t_msgs, c.d_empty, c.d_msgs);
    if (c.delivered_sections != 0 || c.delivered_blocks != 0)
      fail("%s ph1: delivered %lld sections / %lld blocks in the zero-traffic phase", what,
           c.delivered_sections, c.delivered_blocks);
  }
  if (world_t_msgs) *world_t_msgs += c.t_msgs;
}

void test_relay_patterns()
{
  using namespace relaymodel;
  long long world_t = 0, world_selfg = 0, world_selfd = 0, world_gmpi = 0, world_dmpi = 0;
  const int fakes[3] = {2, std::max(2, nprocs), 3};
  for (const char *layout : {"block", "strided"}) {
    for (int fi = 0; fi < 3; ++fi) {
      const int nf = std::min(fakes[fi], nprocs);
      if (nf < 1) continue;
      for (int pat = 0; pat < 3; ++pat) {
        // [CF-10] K=4 IS IN THE SWEEP. Task 3 ran K in {1,2} only, which leaves
        // the D6 lane function exercised in production shape at exactly the two
        // values where K_eff clamps hardest -- and the campaign's own lane sweep
        // is at K in {1,2,4}. K=4 on a node of 3 also exercises the clamp
        // K_eff = min(K, node_size) from above rather than at equality.
        for (int K : {1, 2, 4}) {
          if (fi == 2 && (pat != 0 || K == 1)) continue;    // the ragged case: two combinations
          pattern = pat;
          set_fake_nodes(nf, layout);
          RbdmkNodeMap nm;
          nm.init(MPI_COMM_WORLD);
          std::vector<RbdmkRelayEdge> out, in;
          build_edges(nm, out, in);
          RbdmkNodeRelay R;
          R.set_stats(true);
          R.set_epoch(&nm, MPI_COMM_WORLD, K, out, in);
          char what[96];
          std::snprintf(what, sizeof(what), "relay[%s,nf=%d,pat=%d,K=%d]", layout, nf, pat, K);
          for (int ph = 0; ph < 3; ++ph) relay_run_phase(nm, R, ph, what, false, &world_t);
          world_selfg += R.has_self_g() ? 1 : 0;
          world_selfd += R.has_self_d() ? 1 : 0;
          world_gmpi += R.n_g_send_mpi();
          world_dmpi += R.n_d_send_mpi();
          // The D11 accounting invariant, on the relay's OWN stage phases: the
          // three locality buckets must partition the traffic here exactly as
          // they do in every direct-path phase, which is what makes Sec.19's
          // decomposition printable from these objects (Task 4).
          R.phase(RbdmkRelayStage::G).check_locality_accounting("relay stage G");
          R.phase(RbdmkRelayStage::T).check_locality_accounting("relay stage T");
          R.phase(RbdmkRelayStage::D).check_locality_accounting("relay stage D");
        }
      }
    }
  }
  // POSITIVE CONTROLS. Every gate above is an equality that an all-zero run
  // satisfies too, so the run must be shown to have actually exercised each
  // population somewhere in the world.
  long long g[5] = {0, 0, 0, 0, 0};
  const long long mine[5] = {world_t, world_selfg, world_selfd, world_gmpi, world_dmpi};
  MPI_Allreduce(mine, g, 5, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (nprocs >= 2) {
    if (g[0] == 0)
      fail("relay: ZERO trunk packets world-wide over every case -- the relay gates above are "
           "checking an idle transport");
    if (g[1] == 0 || g[2] == 0)
      fail("relay: no self-G (%lld) or no self-D (%lld) edge anywhere -- the LOCAL-edge rule is "
           "then untested",
           g[1], g[2]);
    if (g[3] == 0 || g[4] == 0)
      fail("relay: no MPI G edge (%lld) or MPI D edge (%lld) anywhere -- the intra-node stages "
           "were never exercised on the wire",
           g[3], g[4]);
  }
  if (me == 0)
    std::printf("    relay-patterns: trunk packets=%lld, self-G edges=%lld, self-D edges=%lld, "
                "MPI G edges=%lld, MPI D edges=%lld (all summed world-wide over every case)\n",
                g[0], g[1], g[2], g[3], g[4]);
}

// ---------------------------------------------------------------------------
// SECTION I -- the slow-lane phase-isolation test [R1](b)
// ---------------------------------------------------------------------------
// Same fixture, but the lane ranks of node 0 sleep 150 ms inside the phase.
// Nothing may depend on that: the phase must complete and deliver exactly the
// same content. (Cross-PHASE overlap is impossible by the drain contract, and
// --liverequest is what enforces that contract; a sequential two-phase
// "overlap" test would be vacuous and is deliberately not claimed.)
void test_relay_slow_lane()
{
  using namespace relaymodel;
  if (nprocs < 3) {
    if (me == 0) std::printf("    [relay-slowlane] skipped: needs nprocs>=3, have %d\n", nprocs);
    return;
  }
  pattern = 0;
  set_fake_nodes(2, "block");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  std::vector<RbdmkRelayEdge> out, in;
  build_edges(nm, out, in);
  RbdmkNodeRelay R;
  R.set_epoch(&nm, MPI_COMM_WORLD, 2, out, in);
  relay_run_phase(nm, R, 0, "relay-slowlane", true);
  if (me == 0)
    std::printf("    relay-slowlane: a 150 ms lane delay inside the phase changed nothing\n");
}

// ---------------------------------------------------------------------------
// SECTION J -- [C4] dedup: one block, three consumers, ONE trunk crossing
// ---------------------------------------------------------------------------
// A hand-built edge set, not the pattern model, because the claim is exact:
// rank 0 (on node 0) sends one section to each of THREE consumer ranks on
// node 1, all three sections referencing the SAME block key. With K=1 rank 0
// is its own node's only lane, so rank 0's own counters hold the trunk
// accounting and the assertion is direct:
//   trunk_blocks   == 1   (the block crossed the trunk ONCE)
//   trunk_sections == 3   (all three consumers' metadata crossed)
// and on node 1's deputy, d_blocks == 3 -- D4 gives each consumer its OWN
// copy of the block inside the node (no shared-memory arena, per D7's
// shared-memory deferral), which is a different claim from the trunk one and
// is checked separately. All three consumers then read the block and must see
// the identical SENTINEL bytes.
void test_relay_dedup()
{
  if (nprocs < 6) {
    if (me == 0) std::printf("    [relay-dedup] skipped: needs nprocs>=6, have %d\n", nprocs);
    return;
  }
  set_fake_nodes(2, "block");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  if (nm.nnodes() != 2 || nm.node_size(1) < 3) {
    if (me == 0) std::printf("    [relay-dedup] skipped: node 1 has %d ranks, need >=3\n",
                             nm.nnodes() == 2 ? nm.node_size(1) : -1);
    return;
  }
  const int src = nm.ranks_of(0).front();
  const std::vector<int> &n1 = nm.ranks_of(1);
  const int cons[3] = {n1[0], n1[1], n1[2]};
  const long long KEY = 424242;
  const size_t BN = 40;
  std::vector<unsigned char> blk(BN);
  for (size_t i = 0; i < BN; ++i) blk[i] = relaymodel::block_byte(KEY, i);

  std::vector<RbdmkRelayEdge> out, in;
  for (int c = 0; c < 3; ++c) {
    RbdmkRelayEdge e;
    e.grank = cons[c];
    e.max_bytes = 8 + (long long) BN;
    e.max_sections = 1;
    e.max_refs = 1;
    if (me == src) out.push_back(e);
    if (me == cons[c]) {
      e.grank = src;
      in.push_back(e);
    }
  }
  RbdmkNodeRelay R;
  R.set_epoch(&nm, MPI_COMM_WORLD, 1, out, in);
  R.begin(0);
  if (me == src) {
    R.stage_block(1, KEY, blk.data(), BN);
    for (int c = 0; c < 3; ++c) {
      long long refs[1] = {KEY};
      unsigned char sec[8];
      for (int i = 0; i < 8; ++i) sec[i] = (unsigned char) (0x30 + c * 16 + i);
      // The SAME key staged again for the same destination node: the relay
      // must keep one copy [C4].
      R.stage_block(1, KEY, blk.data(), BN);
      R.stage(cons[c], sec, sizeof(sec), refs, 1);
    }
  }
  R.flush();
  int nblk_seen = 0, nsec_seen = 0, bad = 0;
  R.deliver(
      [&](int, const void *, size_t n, const long long *refs, int nrefs) {
        ++nsec_seen;
        if (n != 8 || nrefs != 1 || refs[0] != KEY) ++bad;
      },
      [&](int, long long k, const void *d, size_t n) {
        ++nblk_seen;
        if (k != KEY || n != BN) {
          ++bad;
          return;
        }
        const unsigned char *u = (const unsigned char *) d;
        for (size_t i = 0; i < n; ++i)
          if (u[i] != relaymodel::block_byte(KEY, i)) {
            ++bad;
            break;
          }
      });
  R.finish();
  const RbdmkRelayCounters &c = R.counters();
  if (me == src) {
    if (c.dedup_hits != 3)
      fail("relay-dedup: %lld dedup hits, expected 3 (the key was staged 4x for one node)",
           c.dedup_hits);
    if (c.trunk_blocks != 1)
      fail("relay-dedup: the block crossed the trunk %lld times, expected EXACTLY 1 [C4]",
           c.trunk_blocks);
    if (c.trunk_sections != 3)
      fail("relay-dedup: %lld sections crossed the trunk, expected 3", c.trunk_sections);
  }
  const int deputy = nm.lane_rank(1, 0, 1);
  if (me == deputy && c.d_blocks != 3)
    fail("relay-dedup: the deputy handed out %lld block copies, expected 3 (one per consumer -- "
         "D4 gives each consumer its own copy inside the node)",
         c.d_blocks);
  bool is_cons = false;
  for (int i = 0; i < 3; ++i)
    if (me == cons[i]) is_cons = true;
  if (is_cons) {
    if (nsec_seen != 1 || nblk_seen != 1)
      fail("relay-dedup: consumer saw %d sections / %d blocks, expected 1 / 1", nsec_seen,
           nblk_seen);
    if (bad) fail("relay-dedup: %d content mismatch(es) in the delivered block/section", bad);
  }
  if (me == 0)
    std::printf("    relay-dedup: 3 consumers on one node, 1 trunk block crossing, 3 trunk "
                "sections, 3 in-node copies, identical SENTINEL bytes\n");
}

// ---------------------------------------------------------------------------
// SECTION K -- drain then IMMEDIATE epoch rebuild [C5]
// ---------------------------------------------------------------------------
// finish() -> set_epoch() (a genuinely different edge pattern, so the rebuilt
// schedule is not the old one) -> a new phase. No request may leak across the
// rebuild: set_epoch()'s own gate asserts zero live requests, and this test
// reads the debug counter directly on both sides of it.
void test_relay_drain_rebuild()
{
  using namespace relaymodel;
  if (nprocs < 2) {
    if (me == 0) std::printf("    [relay-drain] skipped: needs nprocs>=2, have %d\n", nprocs);
    return;
  }
  set_fake_nodes(2, "strided");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  RbdmkNodeRelay R;
  std::vector<RbdmkRelayEdge> out, in;
  for (int pat : {0, 1}) {
    pattern = pat;
    build_edges(nm, out, in);
    R.set_epoch(&nm, MPI_COMM_WORLD, 1, out, in);
    if (R.live_requests() != 0)
      fail("relay-drain: %d live request(s) right after set_epoch()", R.live_requests());
    char what[64];
    std::snprintf(what, sizeof(what), "relay-drain[pat=%d]", pat);
    relay_run_phase(nm, R, 0, what, false);
    if (R.live_requests() != 0)
      fail("relay-drain: %d live request(s) after finish() -- a leaked request would make the "
           "next set_epoch() tear down buffers an MPI request still points into",
           R.live_requests());
  }
  if (me == 0)
    std::printf("    relay-drain: finish() -> set_epoch() rebuild -> new phase, zero leaked "
                "requests\n");
}

// ---------------------------------------------------------------------------
// SECTION L -- [CF-1] THE RELAY STEP PATH ALLOCATES NOTHING IN STEADY STATE
// ---------------------------------------------------------------------------
// The leaf fast path has this property and AUDITS it
// (-DRBDMK_TREE_ALLOC_AUDIT: an unchanged-membership step must leave
// layout_capacity() bit-identical). Task 3's relay did not: build_trunk(),
// build_distribute() and parse_d_packet() each allocated their routing tables
// and per-destination vectors on EVERY phase, which is exactly the per-step
// allocation Sec.9 exists to remove -- and the relay is about to carry
// production scatter traffic every step of every run.
//
// THE AUDIT FOLLOWS THE LEAF PATH'S PATTERN: run one phase to warm every
// epoch-reserved container, record the relay's total buffer footprint, run more
// phases, and require the number to be UNCHANGED. footprint() sums CAPACITY
// (not size) over every vector the relay owns, so a single push_back past a
// reservation, anywhere in the pipeline, moves it.
//
// It is a stronger check than "no malloc was called": a container that grew and
// shrank back would still show a changed capacity, and a container that reused
// spare capacity is genuinely not allocating. And it is checked on EVERY rank
// (the reduction is a MAX of the deltas), because the deputy ranks and the lane
// ranks run different code paths from the leaf ranks.
void test_relay_no_step_alloc()
{
  using namespace relaymodel;
  if (nprocs < 2) {
    if (me == 0) std::printf("    [relay-alloc] skipped: needs nprocs>=2, have %d\n", nprocs);
    return;
  }
  long long worst = 0;
  for (const char *layout : {"block", "strided"}) {
    for (int nf : {2, 3}) {
      const int use = std::min(nf, nprocs);
      if (use < 2) continue;
      for (int K : {1, 2}) {
        pattern = 0;
        set_fake_nodes(use, layout);
        RbdmkNodeMap nm;
        nm.init(MPI_COMM_WORLD);
        std::vector<RbdmkRelayEdge> out, in;
        build_edges(nm, out, in);
        RbdmkNodeRelay R;
        R.set_stats(true);    // stats on: the peer lists and size maps are the
                              // containers most likely to grow per phase
        R.set_epoch(&nm, MPI_COMM_WORLD, K, out, in);
        char what[96];
        std::snprintf(what, sizeof(what), "relay-alloc[%s,nf=%d,K=%d]", layout, use, K);
        // Phase 0 warms every reservation that only a real payload touches.
        relay_run_phase(nm, R, 0, what, false);
        const long long fp0 = R.footprint();
        // Then the whole phase pattern, twice: all-staged, nothing-staged and
        // half-staged, which between them exercise every branch that could
        // push_back.
        for (int rep = 0; rep < 2; ++rep)
          for (int ph = 0; ph < 3; ++ph) relay_run_phase(nm, R, ph, what, false);
        const long long fp1 = R.footprint();
        if (fp1 != fp0) {
          worst = std::max(worst, fp1 - fp0);
          fail("relay-alloc: %s grew the relay's buffer footprint from %lld B to %lld B over six "
               "steady-state phases -- the step path must allocate nothing after the epoch",
               what, fp0, fp1);
        }
      }
    }
  }
  long long g = 0;
  MPI_Allreduce(&worst, &g, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
  if (me == 0)
    std::printf("    relay-alloc: steady-state phases allocate nothing (worst per-rank footprint "
                "growth over every case: %lld B)\n",
                g);
}

// ---------------------------------------------------------------------------
// SECTION N -- `tree_scatter node` DELIVERS THE SAME BYTES [D4, Task 4]
// ---------------------------------------------------------------------------
// THE claim of the mode, at the level where it is a claim about DELIVERED
// PAYLOAD rather than about forces. run_g4.sh's `nodeid` case compares final
// forces bitwise through the whole production pipeline, which is the end-to-end
// statement; this is the same statement one layer down, on
// `RbdmkLeafField::in_*` itself -- the two channels' incoming leaf fields, every
// active id, every complex slot, compared byte for byte between the two
// carriers. If the two ever disagree, this says so in terms of the leaf that
// moved rather than of a force RMS.
//
// It is worth having BOTH: a force comparison can only fail after the
// difference has propagated through the evaluator, and a difference in a leaf
// nothing evaluates (an unreferenced block, a stale slot) would not surface
// there at all.
//
// THE FIXTURE is Section G's -- one shared RbdmkLeafTransport with a
// tail(float) + head(double) pair registered in production order -- because a
// SINGLE-channel fixture would leave the fused block's in-block channel offsets
// (the thing node mode packs and the consumer unpacks) trivially at zero, and
// that arithmetic is precisely what the mode adds.
//
// TWO ROUNDS PER CARRIER, with DIFFERENT membership between them, so the run
// covers both the first-envelope-of-an-epoch case (every edge NEW) and the
// changed-layout case (a mix of NEW, SAME and EMPTY); and the node carrier is
// enabled MID-EPOCH, after the direct rounds, which additionally exercises the
// switch itself (production only ever enables it at an epoch boundary, but a
// mode change that corrupted the per-edge state would be caught here).
namespace scnode {

// One channel's delivered field, flattened: (id, every slot) in ascending id
// order. Ascending, not slot order, because the two carriers may activate the
// ids in a different ORDER (the direct path unpacks per source edge; the node
// path unpacks per delivered relay packet) and the ORDER of activation is not
// part of the claim -- the CONTENT is.
template <class T>
void snapshot(const RbdmkLeafField<T> &f, std::vector<long long> &ids, std::vector<T> &vals)
{
  ids = f.occupied();
  std::sort(ids.begin(), ids.end());
  vals.clear();
  const long long w = f.width();
  for (long long id : ids) {
    const std::complex<T> *b = f.find(id, 0);
    if (!b) continue;
    const T *raw = reinterpret_cast<const T *>(b);
    for (long long i = 0; i < 2 * w; ++i) vals.push_back(raw[i]);
  }
}

// Bitwise, on the raw scalar bytes -- not an epsilon comparison. A transport
// change that re-associated one addition would fail this, which is the point:
// the plan's numerical-identity rule for transport changes is BITWISE.
template <class T>
bool same(const std::vector<long long> &ia, const std::vector<T> &va,
          const std::vector<long long> &ib, const std::vector<T> &vb)
{
  if (ia != ib || va.size() != vb.size()) return false;
  return va.empty() || std::memcmp(va.data(), vb.data(), va.size() * sizeof(T)) == 0;
}

}    // namespace scnode

void test_scatter_node_identity()
{
  if (nprocs < 2) {
    if (me == 0) std::printf("    [scatter-node-id] skipped: needs nprocs>=2, have %d\n", nprocs);
    return;
  }
  long long world_relay_blocks = 0, world_relay_msgs = 0, cells = 0;
  for (const char *layout : {"block", "strided"}) {
    for (int nf : {2, 3, 4}) {
      const int use = std::min(nf, nprocs);
      if (use < 2) continue;
      for (int K : {1, 2}) {
        set_fake_nodes(use, layout);
        RbdmkNodeMap nm;
        nm.init(MPI_COMM_WORLD);

        const int nroot[3] = {3, 3, 3};
        const int nlev = 2, p = 2, p2 = 3;    // different widths, as Section G
        const std::vector<int> gf = factorizations(nprocs);
        if (gf.size() < 3) { fail("scatter-node-id: factorizations(%d) empty", nprocs); return; }
        const int pg[3] = {gf[0], gf[1], gf[2]};
        RbdmkTreeGeom G;
        G.init(nroot, nlev, pg);
        std::vector<int> rank_map((size_t) nprocs);
        for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
        RbdmkTreeSchedule sched;
        sched.init(MPI_COMM_WORLD, &G, rank_map, me);
        double e[3];
        excursion_for_cells(G, 1.5, e);
        sched.set_excursion(e);

        RbdmkLeafTransport trans;
        RbdmkTreeComm<float> tail;
        RbdmkTreeComm<double> head;
        trans.set_nodemap(&nm);
        trans.set_stats(true);
        tail.set_nodemap(&nm);
        tail.set_stats(true);
        head.set_nodemap(&nm);
        head.set_stats(true);
        tail.init(&sched, p, 0, &trans);
        head.init(&sched, p2, 0, &trans);
        trans.init(&sched, 0);

        const int lv = G.near_leaf_level();
        RbdmkLeafField<float> pt, it_;
        RbdmkLeafField<double> ph_, ih;
        pt.init(nlev, p);
        it_.init(nlev, p);
        ph_.init(nlev, p2);
        ih.init(nlev, p2);

        // ONE ROUND: inject a membership-dependent partial set, reduce, fill
        // each channel's J from its own mirror (the tree interior is not under
        // test and is bypassed exactly as Section G and test_treeleaf.cpp do),
        // scatter, snapshot the delivered fields.
        auto round = [&](int variant, std::vector<long long> &idt, std::vector<float> &vt,
                         std::vector<long long> &idh, std::vector<double> &vh) {
          pt.begin_step();
          ph_.begin_step();
          for (int i = 0; i < G.ncell(lv, 0); ++i)
            for (int j = 0; j < G.ncell(lv, 1); ++j)
              for (int k = 0; k < G.ncell(lv, 2); ++k) {
                if (!sched.in_my_producer_region(i, j, k)) continue;
                const long long id = G.node_id(lv, i, j, k);
                // VARIANT 1 DROPS A THIRD OF THE LEAVES, so the second round's
                // membership differs from the first and the edges go through
                // NEW -> NEW/SAME/EMPTY transitions rather than staying put.
                if (variant == 1 && (id % 3) == 0) continue;
                std::complex<float> *bt = pt.block(id, 0);
                for (int l = 0; l < nlev; ++l)
                  for (int sm = 0; sm < p; ++sm)
                    bt[(long long) l * p + sm] =
                        std::complex<float>(1.0f + (float) (id % 7), (float) variant);
                std::complex<double> *bh = ph_.block(id, 0);
                for (int l = 0; l < nlev; ++l)
                  for (int sm = 0; sm < p2; ++sm)
                    bh[(long long) l * p2 + sm] =
                        std::complex<double>(2.0 + (double) (id % 5), (double) variant);
              }
          tail.set_reduce_input(pt);
          head.set_reduce_input(ph_);
          trans.reduce();
          // J from the mirror, with a value that depends on the LEAF -- a
          // constant fill would let a mispaired block cancel out.
          {
            const int wt = 2 * nlev * p, wh = 2 * nlev * p2;
            RbdmkNodeFieldT<float> &JLt = tail.J(lv);
            for (int k = 0; k < tail.n_recv_peers(); ++k) {
              const long long *ids = tail.mirror_ids(k);
              for (int m = 0; m < tail.mirror_count(k); ++m) {
                int c[3];
                G.node_coords(lv, ids[m], c);
                float *d = JLt.at(c[0], c[1], c[2]);
                for (int q = 0; q < wt; ++q)
                  d[q] = 3.0f + (float) (ids[m] * 13 + q) + (float) variant;
              }
            }
            RbdmkNodeFieldT<double> &JLh = head.J(lv);
            for (int k = 0; k < head.n_recv_peers(); ++k) {
              const long long *ids = head.mirror_ids(k);
              for (int m = 0; m < head.mirror_count(k); ++m) {
                int c[3];
                G.node_coords(lv, ids[m], c);
                double *d = JLh.at(c[0], c[1], c[2]);
                for (int q = 0; q < wh; ++q)
                  d[q] = 4.0 + (double) (ids[m] * 17 + q) + (double) variant;
              }
            }
          }
          tail.set_scatter_output(it_);
          head.set_scatter_output(ih);
          trans.scatter();
          scnode::snapshot(it_, idt, vt);
          scnode::snapshot(ih, idh, vh);
        };

        // ---- carrier 1: DIRECT (the reference) ----
        std::vector<long long> id0a, id0b, id1a, id1b;
        std::vector<float> v0a, v1a;
        std::vector<double> v0b, v1b;
        round(0, id0a, v0a, id0b, v0b);
        round(1, id1a, v1a, id1b, v1b);

        // ---- carrier 2: NODE, enabled mid-epoch ----
        trans.init_scatter_relay(true, &nm, K, 0);
        std::vector<long long> jd0a, jd0b, jd1a, jd1b;
        std::vector<float> w0a, w1a;
        std::vector<double> w0b, w1b;
        round(0, jd0a, w0a, jd0b, w0b);
        round(1, jd1a, w1a, jd1b, w1b);

        char what[112];
        std::snprintf(what, sizeof(what), "[%s,nf=%d,K=%d]", layout, use, K);
        if (!scnode::same(id0a, v0a, jd0a, w0a) || !scnode::same(id1a, v1a, jd1a, w1a))
          fail("scatter-node-id %s: the TAIL channel's delivered leaf field differs between "
               "tree_scatter direct and node (%zu vs %zu active ids, %zu vs %zu slots). This is a "
               "TRANSPORT change: the delivered blocks must be BITWISE identical.",
               what, id1a.size(), jd1a.size(), v1a.size(), w1a.size());
        if (!scnode::same(id0b, v0b, jd0b, w0b) || !scnode::same(id1b, v1b, jd1b, w1b))
          fail("scatter-node-id %s: the HEAD channel's delivered leaf field differs between "
               "tree_scatter direct and node (%zu vs %zu active ids, %zu vs %zu slots)",
               what, id1b.size(), jd1b.size(), v1b.size(), w1b.size());
        // [CF-2] the bypass drain, asserted from outside: after a completed
        // node-mode round the transport must hold no live same-node request.
        if (trans.live_direct_requests() != 0)
          fail("scatter-node-id %s: %d live same-node bypass request(s) after the round", what,
               trans.live_direct_requests());
        if (trans.scatter_relay()) {
          world_relay_blocks += trans.scatter_relay()->counters().trunk_blocks;
          world_relay_msgs += trans.scatter_relay()->counters().t_msgs;
        }
        ++cells;
        // Switching back must also work, and must leave the direct carrier
        // delivering the same bytes as before -- the mode is not one-way.
        trans.init_scatter_relay(false, nullptr, 1, 0);
        std::vector<long long> kd1a, kd1b;
        std::vector<float> x1a;
        std::vector<double> x1b;
        round(1, kd1a, x1a, kd1b, x1b);
        if (!scnode::same(id1a, v1a, kd1a, x1a) || !scnode::same(id1b, v1b, kd1b, x1b))
          fail("scatter-node-id %s: switching BACK to tree_scatter direct did not restore the "
               "delivered bytes -- the mode switch left per-edge state behind",
               what);
      }
    }
  }
  // POSITIVE CONTROL: the gate above is an equality that two idle carriers
  // satisfy too. Somewhere in the world, over these cells, the relay must have
  // actually carried payload -- otherwise this whole section compared the direct
  // path against itself.
  long long g[2] = {0, 0};
  const long long mine[2] = {world_relay_blocks, world_relay_msgs};
  MPI_Allreduce(mine, g, 2, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (g[0] == 0 || g[1] == 0)
    fail("scatter-node-id: the relay carried %lld trunk blocks in %lld trunk packets world-wide "
         "over every cell -- with no payload on the relay this section compared the direct path "
         "with itself",
         g[0], g[1]);
  if (me == 0)
    std::printf("    scatter-node-id: %lld cells, delivered tail+head leaf fields BITWISE "
                "identical direct vs node (relay carried %lld trunk blocks in %lld trunk "
                "packets, world-wide)\n",
                cells, g[0], g[1]);
}

// ---------------------------------------------------------------------------
// SECTION M -- [CF-5] the relay's D7 step-5 MEMORY CAP has a gate
// ---------------------------------------------------------------------------
// set_epoch()'s cap check shipped in Task 3 with no test at all: every gate
// passed mem_cap_bytes = 0 ("no cap"), so the abort path had never been
// executed. It is the same class of hole as an untested error message, with the
// difference that this one is COLLECTIVE (it compares an Allreduced MAX and then
// MPI_Aborts), so a bug in it is a hang rather than a wrong number.
//
// Driven as its own invocation (--relaymemcap) because it kills the job BY
// DESIGN, exactly like the leaf transport's own --memcap cell.
void run_relay_memcap()
{
  using namespace relaymodel;
  pattern = 0;
  set_fake_nodes(std::min(2, nprocs), "block");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  std::vector<RbdmkRelayEdge> out, in;
  build_edges(nm, out, in);
  RbdmkNodeRelay R;
  // 1 kB: far below what any registered edge set needs, so every rank's
  // aggregate is over the cap and the decision is unanimous. (The check
  // compares an Allreduced MAX, so a cap that only SOME ranks exceeded would
  // also abort -- collectively, which is the property that matters.)
  if (me == 0)
    std::printf("    relay-memcap: set_epoch() with mem_cap_bytes=1024 MUST abort with "
                "MEMORY CAP FATAL\n");
  std::fflush(stdout);
  R.set_epoch(&nm, MPI_COMM_WORLD, 1, out, in, 1024);
  // Unreachable when the gate works.
  fail("relay-memcap: set_epoch() RETURNED with a 1 kB cap -- the D7 step-5 memory cap did not "
       "fire, and the relay would have allocated its epoch buffers regardless of the cap the "
       "caller asked for");
}

// ---------------------------------------------------------------------------
// --liverequest: the DRAIN CONTRACT's own fail-first proof [C5][R1](a)
// ---------------------------------------------------------------------------
// A phase is driven and finish() is SKIPPED -- i.e. the waits this relay owes
// are never made -- and then begin() is called again. The live-request gate
// must MPI_Abort. This is simultaneously (a) the phase-isolation contract
// enforcement test the plan asks for and (b) the "RED that skips one wait ->
// the counter gate fires" the drain bullet asks for: the two are the same
// injection seen from two sides, so it is done once rather than faked twice.
// Its expected outcome is the whole job aborting, hence its own invocation.
void run_liverequest()
{
  using namespace relaymodel;
  pattern = 0;
  set_fake_nodes(2, "block");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  std::vector<RbdmkRelayEdge> out, in;
  build_edges(nm, out, in);
  RbdmkNodeRelay R;
  R.set_epoch(&nm, MPI_COMM_WORLD, 1, out, in);
  R.begin(0);
  for (int b = 0; b < nprocs; ++b) {
    if (!has_edge(nm, me, b)) continue;
    const int nd = nm.node_of(b);
    std::vector<long long> refs;
    for (int r = 0; r < nrefs_of(me, b); ++r) {
      const long long k = block_key(me, r);
      std::vector<unsigned char> blk(block_bytes(k));
      for (size_t i = 0; i < blk.size(); ++i) blk[i] = block_byte(k, i);
      R.stage_block(nd, k, blk.data(), blk.size());
      refs.push_back(k);
    }
    std::vector<unsigned char> sec(sec_bytes(me, b, 0));
    for (size_t i = 0; i < sec.size(); ++i) sec[i] = sec_byte(me, b, 0, i);
    R.stage(b, sec.data(), sec.size(), refs.data(), (int) refs.size());
  }
  R.flush();
  R.deliver(nullptr, nullptr);
  // NO finish() -- every send request of this phase is still live here.
  if (me == 0)
    std::printf("    --liverequest: skipping finish(); the next begin() must abort (live=%d)\n",
                R.live_requests());
  std::fflush(stdout);
  R.begin(1);    // must not return
  if (me == 0)
    std::printf("FAIL: begin() returned with live requests -- the drain gate did not fire\n");
}

// ---------------------------------------------------------------------------
// --redlocality: RED-LOCALITY's attribution invocation
// ---------------------------------------------------------------------------
// The RED (-DRBDMK_RED_LOCALITY) replaces the relay's OUT-edge destination-node
// classification with the forbidden `grank / ppn` shortcut. Under a BLOCK fake
// layout that divides nprocs evenly that shortcut happens to AGREE with the
// NodeMap, so the RED would be silent there; a STRIDED layout is where it is
// genuinely wrong. This invocation runs exactly one strided epoch build, so a
// fired RED can only have come from D7 step 4's signature/agreement check on
// that build, and nothing else in this binary can be credited with it.
void run_redlocality()
{
  using namespace relaymodel;
  pattern = 0;
  set_fake_nodes(nprocs >= 3 ? 3 : 2, "strided");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);
  std::vector<RbdmkRelayEdge> out, in;
  build_edges(nm, out, in);
  RbdmkNodeRelay R;
  // Under the RED this must MPI_Abort inside set_epoch(): the two sides of the
  // trunk graph disagree, and the check is epoch-time, BEFORE any step.
  R.set_epoch(&nm, MPI_COMM_WORLD, 1, out, in);
  if (me == 0)
    std::printf("    --redlocality: set_epoch() returned; strided node_of vs grank/ppn agree in "
                "this configuration (no RED build, or a vacuous one)\n");
}

// ===========================================================================
// Section H -- D8: `tree_ranks owners`, the reduced tree communicator
// ===========================================================================
// THREE CLAIMS, and the middle one IS the correctness of the whole mode.
//
//   H1  THE PREDICATE. RbdmkTreeGeom::owns_any_tree_work(cart) is cross-checked
//       against an INDEPENDENTLY WRITTEN second computation: walk every node of
//       every level, ask node_owner_cart who owns it, and mark that cart. The
//       two must agree for every cart of every geometry. (owned_box and
//       node_owner_cart are the two sides of one ownership rule -- the geometry
//       gate already proves they agree per NODE; this proves the "any node at
//       all" reduction of them agrees too, which is what the split is built
//       from.)
//
//   H2  THE STRUCTURAL CLAIM THE WHOLE MODE RESTS ON: every peer named by any
//       tree stage's schedule (upward, lateral, downward, both directions) OWNS
//       TREE WORK, hence is in tree_comm_, hence the world->tree translation is
//       TOTAL. If that were ever false a stage would send to a rank outside its
//       communicator -- the mode would be a deadlock, not a slow path. Checked
//       here over EVERY factorization of the world size on three geometries,
//       including deliberately over-decomposed ones (P > n per axis, where most
//       ranks own nothing at all), which is far more geometries than any LAMMPS
//       deck reaches.
//
//   H3  THE PER-UNIVERSE NodeMap VIEW (D8/R3): membership equals the parent's
//       for every universe rank, the node NUMBERING is inherited (so a node id
//       means the same thing in both maps), every lane/deputy/leader is a
//       UNIVERSE rank -- the property that makes electing a lane which never
//       calls the relay unrepresentable -- K_eff comes from the universe counts,
//       and a node with no universe rank has an empty list and no leader rather
//       than undefined behaviour.
//
// ...plus H4, an END-TO-END BITWISE arm: the lateral and downward stages run on
// the SAME inputs in world mode and in owners mode, in one process, and their
// delivered J fields are compared byte for byte. Upward is not driven here (it
// consumes the leaf reduction's output, which is test_treeup/test_treepipe's
// fixture); its p2p is the identical one-line translation and it is covered
// end-to-end by run_g4.sh's `treecommid` case at the LAMMPS level.
namespace treecomm {

// The independent reference for H1: who owns ANYTHING, derived from
// node_owner_cart rather than from owned_box.
std::vector<char> owners_by_node_walk(const RbdmkTreeGeom &G)
{
  std::vector<char> own((size_t) G.nranks(), 0);
  for (int l = 0; l < G.nlev(); ++l)
    for (int i = 0; i < G.ncell(l, 0); ++i)
      for (int j = 0; j < G.ncell(l, 1); ++j)
        for (int k = 0; k < G.ncell(l, 2); ++k) own[(size_t) G.node_owner_cart(l, i, j, k)] = 1;
  return own;
}

// Deterministic, geometry-derived Q content for H4: no atoms, no randomness, and
// the SAME value on every rank for a given (level, node, slot), so both arms see
// identical inputs by construction rather than by copying a buffer between them.
float qval(int l, int i, int j, int k, int m)
{
  const long long h = ((long long) l * 131 + i) * 137 + j;
  return (float) (((h * 139 + k) * 149 + m) % 1000) * 0.001f;
}

void fill_Q(RbdmkTreeComm<float> &tc, int nlev, int p)
{
  for (int l = 0; l < nlev; ++l) {
    RbdmkNodeFieldT<float> &q = tc.Q(l);
    for (int i = q.box.a[0].lo; i < q.box.a[0].hi; ++i)
      for (int j = q.box.a[1].lo; j < q.box.a[1].hi; ++j)
        for (int k = q.box.a[2].lo; k < q.box.a[2].hi; ++k) {
          float *b = q.at(i, j, k);
          for (int m = 0; m < 2 * p; ++m) b[m] = qval(l, i, j, k, m);
        }
  }
}

void snapshot_J(const RbdmkTreeComm<float> &tc, int nlev, std::vector<float> &out)
{
  out.clear();
  for (int l = 0; l < nlev; ++l) {
    const RbdmkNodeFieldT<float> &j = tc.J(l);
    out.insert(out.end(), j.c.begin(), j.c.end());
  }
}

}    // namespace treecomm

// H1 + H2, over many geometries. No MPI beyond the split itself.
void test_treecomm_predicate_and_peers()
{
  using namespace treecomm;
  const std::vector<int> gf = factorizations(nprocs);
  if (gf.size() < 3) { fail("treecomm: factorizations(%d) empty", nprocs); return; }
  // Three geometries: one comfortably coarser than any rank grid here, one that
  // divides evenly at small rank counts, and one DELIBERATELY tiny so that P > n
  // on at least one axis for every factorization -- the over-decomposed regime
  // this whole mode exists for.
  struct Geo {
    int nroot[3];
    int nlev;
    const char *name;
  };
  const Geo geos[3] = {{{5, 5, 5}, 2, "5^3 x L2"},
                       {{4, 4, 4}, 1, "4^3 x L1"},
                       {{2, 1, 1}, 1, "2x1x1 x L1 (over-decomposed)"}};
  int cells = 0, overdec = 0;
  for (const Geo &gg : geos) {
    for (size_t f = 0; f + 2 < gf.size(); f += 3) {
      const int pg[3] = {gf[f], gf[f + 1], gf[f + 2]};
      RbdmkTreeGeom G;
      G.init(gg.nroot, gg.nlev, pg);
      // ---- H1: two independent readings of "owns anything" -----------------
      const std::vector<char> ref = owners_by_node_walk(G);
      int nown = 0;
      for (int c = 0; c < G.nranks(); ++c) {
        const bool mine = G.owns_any_tree_work(c);
        if (mine != (ref[(size_t) c] != 0))
          fail("treecomm H1 [%s %dx%dx%d]: owns_any_tree_work(cart %d) = %d but the node walk says "
               "%d -- owned_box and node_owner_cart disagree about who owns anything",
               gg.name, pg[0], pg[1], pg[2], c, mine ? 1 : 0, ref[(size_t) c] ? 1 : 0);
        if (mine) ++nown;
      }
      if (nown == 0)
        fail("treecomm H1 [%s %dx%dx%d]: NOBODY owns tree work -- every node has an owner, so this "
             "cannot happen", gg.name, pg[0], pg[1], pg[2]);
      if (nown < G.nranks()) ++overdec;

      // ---- H2: the split, the translation, and every stage peer ------------
      std::vector<int> rank_map((size_t) nprocs);
      for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
      RbdmkTreeSchedule sched;
      sched.init(MPI_COMM_WORLD, &G, rank_map, me);
      double e[3];
      excursion_for_cells(G, 0.5, e);
      sched.set_excursion(e);
      // World mode first: stage_rank MUST be the identity and stage_comm the
      // world communicator, or `tree_ranks world` is not the shipping path.
      if (sched.tree_ranks_owners()) fail("treecomm H2: owners is live before it was asked for");
      for (int r = 0; r < nprocs; ++r)
        if (sched.stage_rank(r) != r)
          fail("treecomm H2: in WORLD mode stage_rank(%d) = %d, not the identity", r,
               sched.stage_rank(r));
      {
        int cmp = MPI_UNEQUAL;
        MPI_Comm_compare(sched.stage_comm(), MPI_COMM_WORLD, &cmp);
        if (cmp != MPI_IDENT) fail("treecomm H2: in WORLD mode stage_comm is not world");
      }
      sched.set_tree_ranks_owners(true);
      if (sched.tree_size() != nown)
        fail("treecomm H2 [%s %dx%dx%d]: tree_comm_ has %d ranks, the predicate says %d", gg.name,
             pg[0], pg[1], pg[2], sched.tree_size(), nown);
      if (sched.owns_tree_work() != G.owns_any_tree_work(me))
        fail("treecomm H2: owns_tree_work() disagrees with the predicate for my own cart");
      if (sched.skip_tree_stages() == sched.owns_tree_work())
        fail("treecomm H2: skip_tree_stages() and owns_tree_work() are not complements under "
             "owners");
      // The claim: EVERY stage peer, both directions, every level, is a member.
      // stage_rank() aborts by name on a non-member, so reaching the end of this
      // loop is already the proof -- but membership is ALSO asserted directly, so
      // a future stage_rank() that returned -1 instead of aborting could not pass
      // here silently.
      if (sched.owns_tree_work()) {
        auto want_member = [&](int wrank, const char *what, int lev) {
          const int t = sched.stage_rank(wrank);
          if (t < 0 || t >= sched.tree_size())
            fail("treecomm H2 [%s %dx%dx%d]: %s peer (level %d) world rank %d translates to tree "
                 "rank %d of %d -- a stage peer outside the reduced communicator is a deadlock",
                 gg.name, pg[0], pg[1], pg[2], what, lev, wrank, t, sched.tree_size());
          if (!G.owns_any_tree_work(wrank))
            fail("treecomm H2 [%s %dx%dx%d]: %s peer (level %d) world rank %d owns NO tree work",
                 gg.name, pg[0], pg[1], pg[2], what, lev, wrank);
        };
        for (int l = 0; l < sched.n_up_levels(); ++l) {
          for (const RbdmkTreeSchedule::UpBlock &b : sched.up_level(l).sends)
            want_member(b.rank, "upward send", l);
          for (const RbdmkTreeSchedule::UpBlock &b : sched.up_level(l).recvs)
            want_member(b.rank, "upward recv", l);
        }
        for (int l = 0; l < sched.n_lat_levels(); ++l) {
          for (const RbdmkTreeSchedule::LatPeer &q : sched.lat_level(l).sends)
            want_member(q.rank, "lateral send", l);
          for (const RbdmkTreeSchedule::LatPeer &q : sched.lat_level(l).recvs)
            want_member(q.rank, "lateral recv", l);
        }
        for (int l = 0; l < sched.n_down_levels(); ++l) {
          for (const RbdmkTreeSchedule::DownBlock &b : sched.down_level(l).sends)
            want_member(b.rank, "downward send", l);
          for (const RbdmkTreeSchedule::DownBlock &b : sched.down_level(l).recvs)
            want_member(b.rank, "downward recv", l);
        }
        // ...and the member list is ASCENDING in world rank, which is exactly what
        // makes the locally-derived table a translation for MPI's own numbering.
        const std::vector<int> &t2w = sched.tree_members();
        for (size_t i = 1; i < t2w.size(); ++i)
          if (t2w[i] <= t2w[i - 1]) fail("treecomm H2: tree_members() is not ascending");
      } else {
        if (sched.tree_comm() != MPI_COMM_NULL)
          fail("treecomm H2: a non-owner holds a non-null tree_comm_");
      }
      // ...and turning it off restores the identity translation exactly.
      sched.set_tree_ranks_owners(false);
      if (sched.tree_ranks_owners() || sched.stage_rank(nprocs - 1) != nprocs - 1)
        fail("treecomm H2: turning owners off did not restore the world identity");
      ++cells;
    }
  }
  if (me == 0)
    std::printf("    treecomm H1/H2: %d (geometry x rank grid) cells, %d of them genuinely "
                "OVER-DECOMPOSED (some rank owns nothing) -- predicate agrees with the node walk, "
                "every stage peer at every level is a tree_comm_ member\n",
                cells, overdec);
  if (overdec == 0 && nprocs > 1)
    fail("treecomm H1/H2: no cell was over-decomposed, so the regime this mode exists for was "
         "never exercised");
}

// H3: the per-universe NodeMap view.
void test_treecomm_universe_nodemap()
{
  if (nprocs < 2) {
    if (me == 0) std::printf("    [treecomm H3] skipped: needs nprocs>=2\n");
    return;
  }
  int cells = 0;
  for (const char *layout : {"block", "strided"}) {
    for (int nf : {2, 3}) {
      const int use = std::min(nf, nprocs);
      if (use < 2) continue;
      set_fake_nodes(use, layout);
      RbdmkNodeMap parent;
      parent.init(MPI_COMM_WORLD);
      // The over-decomposed geometry on purpose, so the universe is a STRICT
      // subset whenever nprocs > 2.
      const int nroot[3] = {2, 1, 1};
      const std::vector<int> gf = factorizations(nprocs);
      const int pg[3] = {gf[0], gf[1], gf[2]};
      RbdmkTreeGeom G;
      G.init(nroot, 1, pg);
      std::vector<int> rank_map((size_t) nprocs);
      for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
      RbdmkTreeSchedule sched;
      sched.init(MPI_COMM_WORLD, &G, rank_map, me);
      double e[3];
      excursion_for_cells(G, 0.5, e);
      sched.set_excursion(e);
      sched.set_tree_ranks_owners(true);
      if (!sched.owns_tree_work()) {
        // Not a member: init_subset is COLLECTIVE OVER THE SUBSET, so a
        // non-member must NOT call it -- the same rule that lets such a rank skip
        // the stage bodies, and not calling it here is part of what this asserts.
        sched.set_tree_ranks_owners(false);
        MPI_Barrier(MPI_COMM_WORLD);
        ++cells;
        continue;
      }
      RbdmkNodeMap view;
      view.init_subset(sched.tree_comm(), parent, sched.tree_members());
      if (!view.subset()) fail("treecomm H3: init_subset did not mark the map as a view");
      if (view.nranks() != sched.tree_size())
        fail("treecomm H3: the view has %d ranks, the universe has %d", view.nranks(),
             sched.tree_size());
      if (view.fake() != parent.fake() || view.layout() != parent.layout())
        fail("treecomm H3: the view did not inherit the parent's fake/layout identity");
      // Membership equals the parent's, rank by rank.
      for (int u = 0; u < view.nranks(); ++u)
        if (view.node_of(u) != parent.node_of(sched.tree_members()[(size_t) u]))
          fail("treecomm H3: view.node_of(%d) = %d but the parent says %d for world rank %d", u,
               view.node_of(u), parent.node_of(sched.tree_members()[(size_t) u]),
               sched.tree_members()[(size_t) u]);
      if (view.nnodes() != parent.nnodes())
        fail("treecomm H3: the view RENUMBERED the nodes (%d vs the parent's %d) -- a node id must "
             "mean the same thing in both maps",
             view.nnodes(), parent.nnodes());
      // Lanes, deputies and leaders come from the UNIVERSE only. This is the
      // property that makes the deadlock unrepresentable: a lane outside the
      // universe never calls the relay at all.
      int populated = 0;
      for (int nd = 0; nd < view.nnodes(); ++nd) {
        const std::vector<int> &r = view.ranks_of(nd);
        if (r.empty()) {
          if (view.leader(nd) != -1)
            fail("treecomm H3: node %d has no universe rank but leader() is %d", nd,
                 view.leader(nd));
          continue;
        }
        ++populated;
        if (view.leader(nd) != r.front()) fail("treecomm H3: leader(%d) is not the lowest", nd);
        for (int K : {1, 2, 4}) {
          for (int peer = 0; peer < view.nnodes(); ++peer) {
            const int lane = view.lane_rank(nd, peer, K);
            if (std::find(r.begin(), r.end(), lane) == r.end())
              fail("treecomm H3: lane_rank(node %d, peer %d, K=%d) = %d is not a UNIVERSE rank of "
                   "that node -- it would never call the relay",
                   nd, peer, K, lane);
          }
          // K_eff comes from the universe's own count, so a node with fewer
          // universe ranks than K uses fewer lanes and never more.
          std::set<int> lanes;
          for (int peer = 0; peer < 64; ++peer) lanes.insert(view.lane_rank(nd, peer, K));
          if ((int) lanes.size() > (int) r.size() || (int) lanes.size() > K)
            fail("treecomm H3: node %d used %d distinct lanes at K=%d with %d universe ranks", nd,
                 (int) lanes.size(), K, (int) r.size());
        }
      }
      // The node communicator IS the intersection: its size is my node's
      // universe-rank count, not its world-rank count.
      int nsz = 0;
      MPI_Comm_size(view.node_comm(), &nsz);
      if (nsz != view.node_size(view.my_node()))
        fail("treecomm H3: node_comm has %d ranks but my node holds %d universe ranks", nsz,
             view.node_size(view.my_node()));
      if (populated > parent.nnodes()) fail("treecomm H3: more populated nodes than the parent has");
      sched.set_tree_ranks_owners(false);
      MPI_Barrier(MPI_COMM_WORLD);
      ++cells;
    }
  }
  set_fake_nodes(0, nullptr);
  if (me == 0)
    std::printf("    treecomm H3: %d per-universe NodeMap cells -- membership inherited, every "
                "lane/deputy/leader is a universe rank, node_comm is the intersection\n",
                cells);
}

// H4: lateral + downward, world vs owners, BITWISE, in one process.
void test_treecomm_stage_identity()
{
  using namespace treecomm;
  const std::vector<int> gf = factorizations(nprocs);
  if (gf.size() < 3) { fail("treecomm H4: factorizations(%d) empty", nprocs); return; }
  const int p = 2;
  int cells = 0, nonempty = 0;
  // Two geometries, so the arm covers both "everybody is a member" (where the two
  // arms run the same code at the same communicator size) and "most ranks are
  // not" (where one arm runs empty schedules and the other returns early).
  struct Geo {
    int nroot[3];
    int nlev;
    const char *name;
  };
  const Geo geos[2] = {{{5, 5, 5}, 2, "5^3 x L2"}, {{2, 2, 1}, 1, "2x2x1 x L1 (over-decomposed)"}};
  for (const Geo &gg : geos) {
    for (size_t f = 0; f + 2 < gf.size(); f += 3) {
      const int pg[3] = {gf[f], gf[f + 1], gf[f + 2]};
      RbdmkTreeGeom G;
      G.init(gg.nroot, gg.nlev, pg);
      std::vector<int> rank_map((size_t) nprocs);
      for (int c = 0; c < nprocs; ++c) rank_map[(size_t) c] = c;
      RbdmkTreeSchedule sched;
      sched.init(MPI_COMM_WORLD, &G, rank_map, me);
      double e[3];
      excursion_for_cells(G, 0.5, e);
      sched.set_excursion(e);
      RbdmkLeafTransport trans;
      RbdmkTreeComm<float> tc;
      tc.init(&sched, p, 0, &trans);
      trans.init(&sched, 0);
      // An arbitrary but FIXED twist table: the O2I arithmetic is not under test,
      // its DELIVERY is, and a constant table on every rank keeps the two arms'
      // inputs identical.
      std::vector<std::complex<float>> tw((size_t) 27 * p);
      for (size_t i = 0; i < tw.size(); ++i)
        tw[i] = std::complex<float>(1.0f - 0.001f * (float) (i % 7), 0.002f * (float) (i % 5));
      std::vector<float> jw, jo;
      auto arm = [&](std::vector<float> &out) {
        fill_Q(tc, gg.nlev, p);
        for (int l = 0; l < gg.nlev; ++l) tc.lateral(l, tw.data());
        tc.downward();
        snapshot_J(tc, gg.nlev, out);
      };
      arm(jw);
      sched.set_tree_ranks_owners(true);
      arm(jo);
      long long lm = 0;
      for (int l = 0; l < gg.nlev; ++l) lm += tc.stats().lat[(size_t) l].msgs;
      sched.set_tree_ranks_owners(false);
      if (jw.size() != jo.size() ||
          (!jw.empty() && std::memcmp(jw.data(), jo.data(), jw.size() * sizeof(float)) != 0))
        fail("treecomm H4 [%s %dx%dx%d]: the delivered J fields DIFFER between tree_ranks world "
             "and owners -- this is a TRANSPORT change and must be bitwise identical",
             gg.name, pg[0], pg[1], pg[2]);
      if (lm > 0) ++nonempty;
      ++cells;
    }
  }
  // NON-VACUITY, world-wide: at least one cell must have put a lateral message on
  // the wire IN THE OWNERS ARM, or "identical" compares two runs that never
  // communicated at all.
  int tot = 0;
  MPI_Allreduce(&nonempty, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (nprocs > 1 && tot == 0)
    fail("treecomm H4: no cell sent a single lateral message world-wide in the OWNERS arm -- the "
         "identity claim is vacuous");
  if (me == 0)
    std::printf("    treecomm H4: %d cells, lateral+downward J BITWISE identical world vs owners "
                "(%d rank-cells carried real lateral traffic on tree_comm_)\n",
                cells, tot);
}

// ---------------------------------------------------------------------------
// --envmismatch: the D1-pattern collective abort [C9]
// ---------------------------------------------------------------------------
void run_envmismatch()
{
  // Rank 0 sees a DIFFERENT fake-node count than everyone else. The MIN/MAX
  // equality check inside RbdmkNodeMap::init() must catch this and abort
  // collectively rather than let the ranks build two different maps.
  set_fake_nodes(me == 0 ? 1 : 2, "block");
  RbdmkNodeMap nm;
  nm.init(MPI_COMM_WORLD);    // must not return
  if (me == 0) std::printf("FAIL: init() returned despite a rank-0-only env mismatch\n");
}

}    // namespace

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  if (argc > 1 && std::strcmp(argv[1], "--envmismatch") == 0) {
    run_envmismatch();
    MPI_Finalize();
    return 0;
  }

  // Both of these are expected to ABORT the job (a live-request gate and a D7
  // signature gate), so like --envmismatch they get their own invocation
  // rather than a slot in the pass/fail sequence below.
  if (argc > 1 && std::strcmp(argv[1], "--liverequest") == 0) {
    if (me == 0) std::printf("=== test_treenode --liverequest (np=%d) ===\n", nprocs);
    run_liverequest();
    MPI_Finalize();
    return 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "--relaymemcap") == 0) {
    if (me == 0) std::printf("=== test_treenode --relaymemcap (np=%d) ===\n", nprocs);
    run_relay_memcap();
    int tot = 0;
    MPI_Allreduce(&failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0)
      std::printf("\n%s (np=%d, %d failure%s)\n", tot ? "FAILED" : "PASSED", nprocs, tot,
                  tot == 1 ? "" : "s");
    MPI_Finalize();
    return tot ? 1 : 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "--redlocality") == 0) {
    if (me == 0) std::printf("=== test_treenode --redlocality (np=%d) ===\n", nprocs);
    run_redlocality();
    int tot = 0;
    MPI_Allreduce(&failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0)
      std::printf("\n%s (np=%d, %d failure%s)\n", tot ? "FAILED" : "PASSED", nprocs, tot,
                  tot == 1 ? "" : "s");
    MPI_Finalize();
    return tot ? 1 : 0;
  }

  // --fusedredonly: run ONLY test_fused_locality_and_matrix_accounting(), so
  // a -DRBDMK_RED_LOCALITY_SUM (or -DRBDMK_RED_MATRIX_SUM) build's abort can
  // be attributed to THIS test's call site specifically. In the normal,
  // full sequence below, Section C's test_locality_accounting() runs FIRST
  // and its own check_locality_accounting() call aborts before execution
  // ever reaches the fused test -- proving the RED fires somewhere, but not
  // that it fires through the RELOCATED (fused) call site the review asked
  // for. This invocation removes that ambiguity: any FATAL from it names
  // "fused inject"/"fused scatter" (this test's own labels, chosen to be
  // grep-distinguishable from Section C's plain "inject"/"scatter"), not
  // Section C's or E's.
  if (argc > 1 && std::strcmp(argv[1], "--fusedredonly") == 0) {
    if (me == 0) std::printf("=== test_treenode --fusedredonly (np=%d) ===\n", nprocs);
    test_fused_locality_and_matrix_accounting();
    int tot = 0;
    MPI_Allreduce(&failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0)
      std::printf("\n%s (np=%d, %d failure%s)\n", tot ? "FAILED" : "PASSED", nprocs, tot,
                  tot == 1 ? "" : "s");
    MPI_Finalize();
    return tot ? 1 : 0;
  }

  if (me == 0) {
    std::printf("=== test_treenode (np=%d) ===\n", nprocs);
#ifdef RBDMK_RED_NODEMAP_HASH
    std::printf("    build: RBDMK_RED_NODEMAP_HASH (independent reference lane formula "
                "perturbed; the exhaustive gate MUST fail)\n");
#endif
    std::fflush(stdout);
  }

  test_no_fake();
  test_fake_ranks_eq_nodes();
  test_fake_single_node();
  test_fake_ragged("block");
  test_fake_ragged("strided");
  test_socket();
  test_lane_rank_consistency();
  test_lane_agreement_exhaustive();
  test_locality_accounting();
  test_matrix_accounting();
  test_fused_locality_and_matrix_accounting();
  test_clock_calibration();
  test_lateral_census_keying();
  test_relay_patterns();
  test_relay_slow_lane();
  test_relay_dedup();
  test_relay_drain_rebuild();
  test_relay_no_step_alloc();
  test_scatter_node_identity();
  // ---- Section H: D8, the reduced tree communicator [Task 6] --------------
  test_treecomm_predicate_and_peers();
  test_treecomm_universe_nodemap();
  test_treecomm_stage_identity();

  int tot = 0;
  MPI_Allreduce(&failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0)
    std::printf("\n%s (np=%d, %d failure%s)\n", tot ? "FAILED" : "PASSED", nprocs, tot,
                tot == 1 ? "" : "s");
  MPI_Finalize();
  return tot ? 1 : 0;
}
