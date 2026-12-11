// bench_leafiface.cpp -- Task 1 of the leaf-interface optimization
// (.superpowers/sdd/2026-08-09-leaf-interface-opt), the §17 MICROBENCHMARK from
// docs/superpowers/plans/tree_revise.md lines 812-870.
//
// PURPOSE. Isolate the cost of the leaf interface -- injection-side topology
// update (RbdmkLeafField fill + occupied set), RbdmkTreeComm<T>::reduce_leaves,
// RbdmkTreeComm<T>::scatter_leaves -- from everything else in the tree backend
// (no RbdmkNear physics, no RbdmkTree, no upward/lateral/downward passes). This
// is the BEFORE instrument: Tasks 2-5 rerun this SAME binary, unchanged, against
// their revised reduce_leaves/scatter_leaves to produce the AFTER numbers, so
// nothing here may special-case the current implementation.
//
// SYNTHETIC GEOMETRY, AND WHY. §17 wants three independent sweeps -- active
// leaves/rank, producers/leaf, payload width -- each individually controllable
// at a FIXED rank count. Driving that from real atoms (as test_treereduce.cpp
// does) would need a different particle placement, and generally a different
// margin, for every (K,C) pair, with the achieved values only known after the
// fact. Instead this file builds the touched leaf sets DIRECTLY:
//
//   - The near tree is flattened to ONE level (nlev=1) with nroot=[1,1,np*K]
//     and a 1-D process grid pg=[1,1,np]. That makes rank r's owned leaf range
//     EXACTLY the contiguous block [r*K, (r+1)*K) -- K divides the grid by
//     construction, so there is no fractional-overlap remainder to reason
//     about. width_ = nlev*p = p; nlev=1 does not lose anything RbdmkTreeComm
//     cares about, because pack/post/wait/unpack cost depends on width_ as a
//     single scalar, never on how it factors into nlev*p.
//
//   - Producers/leaf is controlled by GROUPING ranks into consecutive blocks of
//     C. Every rank in group g = [g*C, g*C+C) injects into the SAME K leaf ids
//     -- the block owned by the group's LEADER, rank g*C. The leader is itself
//     a group member, so a leaf in that block gets exactly C producers (C-1
//     remote + the leader's own local one); C=1 degenerates to pure self-
//     delivery, zero remote messages, the correct "no communication" baseline.
//     Every rank still injects K ids (its own touched-leaves count is uniform
//     and equal to K, matching the "active leaves/rank" sweep value exactly),
//     but only LEADER ranks ever appear as owners in the stats -- non-leader
//     ranks own a K-leaf block nobody injects into, which the sparse
//     RbdmkLeafField/RbdmkTreeComm machinery simply never activates. Summed
//     across all ranks, the aggregate producer-count histogram
//     (RbdmkTreeStats::prod_hist) shows exactly C for every leaf that exists,
//     which the benchmark PRINTS as a measured check rather than assuming it.
//
//   - a coverage of C*K leaf cells is enough for the farthest follower (C-1 slabs
//     from its leader) to reach the whole leader block, with slack; it does
//     NOT grow with the rank count, so schedule size (peer count) is O(C),
//     not O(np) -- the point of building small groups instead of an all-to-all
//     coverage (e.g. the whole axis, which would make EVERY rank a peer of
//     EVERY other rank and swamp the count-handshake with peers unrelated to
//     the C being measured).
//
// TIMING, WHAT THE CLASS ALREADY GIVES US. RbdmkTreeComm<T> already times
// pack/wait/unpack per phase in RbdmkTreePhase (t_pack, t_wait, t_unpack,
// t_local) -- see rbdmk_tree_comm.h's RbdmkTreePhase comment. All four are
// DISJOINT slices whose sum is the stage; in particular `*_local_ms` in the CSV
// below is the stage's residual (local compute), NOT the whole stage. It read as
// the whole stage before 2026-08-10, which is why parse_leafiface.py's
// attribution has always been built from pack/wait/unpack/fill against
// cycle_total_ms and never from the local columns. This benchmark
// reads those directly rather than re-instrumenting; it adds only what the
// class does NOT already measure: the leaf-field FILL (the injection-side
// "topology update" -- partials.begin_step() + the block() loop), the
// schedule's set_excursion() build/rebuild cost, and the whole inject->reduce->
// scatter cycle's wall time.
//
// MPI POST VS MPI WAIT -- NOT SEPARATED, DOCUMENTED RATHER THAN FAKED. §17 asks
// for "MPI post" and "MPI wait" as separate numbers. In the CURRENT
// implementation (rbdmk_tree_comm.cpp, both reduce_leaves and scatter_leaves)
// the Isend/Irecv posting loop and the following MPI_Waitall are timed as ONE
// span charged to t_wait (see e.g. reduce_leaves lines ~1317-1340 and
// ~1367-1405). Splitting them would mean inserting a new MPI_Wtime() call
// inside production's timed block -- i.e. editing the code under test, which
// this task is explicitly not allowed to do (it must drive the CURRENT,
// UNCHANGED implementation so Tasks 2-5 have a stable baseline). t_wait is
// therefore reported as the combined post+wait number, called out as such in
// every column header and in the parser.
//
// ALLOCATIONS -- RSS, NOT A MALLOC HOOK. The brief explicitly permits reporting
// steady-state RSS instead of building a counting allocator, "if a malloc hook
// fights". It does: every buffer this benchmark touches (RbdmkLeafField's
// flat array, RbdmkTreeComm's per-peer send/recv vectors) is grow-only within
// an epoch and reused across calls (see RbdmkLeafField::begin_step's comment),
// so a malloc-count hook would mostly report the WARM-UP cycle's allocations
// and near-zero afterwards -- exactly what an RSS delta across the *entire*
// timed block already shows, with far less code and no risk of missing an
// operator-new call the hook did not intercept. This file reads
// /proc/self/status's VmRSS before and after each config's timed loop and
// reports both the absolute values and the delta; a near-zero delta after the
// first cycle is the expected, and reported, outcome.
//
// VERIFICATION (--verify). Because the producer/consumer sets are constructed
// in closed form (group membership is a pure function of (rank, K, C)), every
// rank can compute its OWN expected answer with no communication at all:
//   - a LEADER rank (rank % C == 0) expects owned leaf (leader*K+k)'s reduced
//     value to be sum_{j=0}^{C-1} syn_value(key=(leader+j), k, s) -- the sum of
//     every group member's injected value for that leaf, because reduce_leaves
//     ACCUMULATES contributions from every producer of a leaf it owns.
//   - EVERY rank (leader or follower) that touched leaf id this step expects
//     scatter_leaves to hand back J(id)[s] = g(id,s), an INDEPENDENT synthetic
//     function of the id alone (not of who produced it), because J is filled
//     here as scatter's direct input (this benchmark stands in for
//     upward/lateral/downward, which it deliberately does not run).
// No MPI_Gather of any kind is needed for either check; each rank verifies
// itself and an MPI_Allreduce(MAX) over a local pass/fail flag reports the
// global verdict. This is the TDD adaptation for an instrument: the test is
// "does the instrument's own protocol replay agree with the closed form it
// was built from", run in the tree-tests build (run_tree_tests.sh leafbench
// -verify) so a benchmark that quietly stopped measuring what it claims to
// measure cannot pass silently.
//
// Usage:
//   mpirun -n NP ./bench_leafiface [--verify]
//                                  [--leaves 1,2,4,8,32,128,512]
//                                  [--producers 1,2,4,8]
//                                  [--reps 5] [--min-ms 50] [--csv PATH]
//
// Widths are fixed to the §17 list (tail p=20,40; head n=3,4,5) and are not a
// CLI option: the point of the sweep is exactly these five widths.

#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree_comm.h"
#include "rbdmk_treegeom.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

using namespace LAMMPS_NS;

namespace {

int me = 0, nprocs = 1;
int g_failures = 0;

void fail(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void fail(const char *fmt, ...)
{
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  std::printf("    FAIL [rank %d] %s\n", me, buf);
  std::fflush(stdout);
  ++g_failures;
}

// A normalized excursion that covers `cells` leaf cells on every axis -- the
// same helper tree_test_util.h gives the gates, inlined here for the same
// reason syn_value is: this file deliberately shares no header with them.
inline void excursion_for_cells(const RbdmkTreeGeom &G, double cells, double e[3])
{
  const int lv = G.near_leaf_level();
  for (int d = 0; d < 3; ++d) e[d] = cells / (double) G.ncell(lv, d);
}

// ---- closed-form synthetic payload -----------------------------------------
// Ported verbatim from test/rbdmk/tree_test_util.h's syn_value (same file's
// header explains why: noinline pins one compiled body so every call site
// agrees bit-for-bit, and the two-modulus (key%1013, key%4093) construction is
// injective over the key ranges this file actually forms -- ranks up to a few
// hundred and leaf offsets up to 512). `l` (the multichannel level argument in
// the original) is fixed at 0 here: this benchmark's tree has exactly one near
// level, so there is only ever block 0.
__attribute__((noinline)) inline std::complex<double> syn_value(long long key, int s)
{
  const double k = (double) (((key % 1013) + 1013) % 1013);
  const double k2 = (double) (((key % 4093) + 4093) % 4093);
  const double a = 0.0061 * k + 0.00047 * k2 + 0.017 * s;
  const double r = 0.5 + 0.25 * std::sin(0.0037 * k + 0.53 * s);
  return std::complex<double>(r * std::cos(a), r * std::sin(a));
}

// A second, independent closed form for the SCATTER payload (J), keyed by leaf
// id alone -- deliberately unrelated to syn_value's producer-keyed injection
// values, so a bug that accidentally scattered the injected sum back (instead
// of the owner's J) would fail (--verify) rather than agreeing by coincidence.
inline std::complex<double> scatter_value(long long leaf_id, int s)
{
  return syn_value(leaf_id * 7 + 3, s);
}

double max_over_ranks(double v)
{
  double r = v;
  MPI_Allreduce(&v, &r, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return r;
}
long long sum_over_ranks(long long v)
{
  long long r = v;
  MPI_Allreduce(&v, &r, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  return r;
}

long long read_vmrss_kb()
{
  FILE *fp = std::fopen("/proc/self/status", "r");
  if (!fp) return -1;
  char line[256];
  long long kb = -1;
  while (std::fgets(line, sizeof(line), fp)) {
    if (std::strncmp(line, "VmRSS:", 6) == 0) {
      std::sscanf(line + 6, "%lld", &kb);
      break;
    }
  }
  std::fclose(fp);
  return kb;
}

double median_of(std::vector<double> v)
{
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// ---- width sweep ------------------------------------------------------------
// tail widths carry T=float (production's sampled-tail wire type); head widths
// carry T=double (production's deterministic-head wire type). p for the head
// widths is not hardcoded: it is READ from RbdmkNear::head_size(n) at startup,
// which depends only on the PSWF cutoff epsilon (RbdmkKernels::init's `rc` and
// `depth` arguments do not affect half_'s mode count -- see RbdmkNear::init /
// RbdmkKernels::init: c comes from eps via prolc180 alone), so eps=1e-6 (the
// project's standard tolerance, matching test_treereduce.cpp's setup_ctx) fully
// determines the achieved |H(n)|.
struct WidthSpec {
  const char *name;
  bool is_head;
  int n_or_p;    // head order n, or tail p directly
  int p = 0;      // resolved mode count; filled by resolve_widths()
};

std::vector<WidthSpec> resolve_widths()
{
  std::vector<WidthSpec> w = {
      {"tail_p20", false, 20, 0},
      {"tail_p40", false, 40, 0},
      {"head_n3", true, 3, 0},
      {"head_n4", true, 4, 0},
      {"head_n5", true, 5, 0},
  };
  RbdmkKernels K;
  K.init(1e-6, 1.0, 1);    // rc/depth are irrelevant to head_size (see above)
  RbdmkNear N;
  N.init(K);
  for (WidthSpec &s : w) s.p = s.is_head ? N.head_size(s.n_or_p) : s.n_or_p;
  if (me == 0) {
    std::printf("# resolved widths (eps=1e-6): ");
    for (const WidthSpec &s : w) std::printf("%s=%d ", s.name, s.p);
    std::printf(
        "\n#   (tree_revise.md sec17 cites head n=3,4,5 -> |H|=63/365/1098 for its own eps/config;\n"
        "#    this line is the MEASURED value for THIS binary's eps=1e-6, via head_size(), not "
        "an assumption)\n");
  }
  return w;
}

// ---- leaf-set construction: geometry + schedule + touched ids --------------
// See the file header for the group/leader scheme. Built once per (K,C); the
// SAME schedule is then reused across every width in the sweep, matching
// production's split between RbdmkTreeSchedule (scalar/p-independent) and
// RbdmkTreeComm<T> (per-channel).
struct LeafSetup {
  RbdmkTreeGeom G;
  RbdmkTreeSchedule sched;
  int K = 0, C = 0, leader = 0;
  double margin_cells = 0.0;         // the coverage width, in LEAF CELLS
  std::vector<long long> touched;    // this rank's K injected leaf ids
  double build_ms = 0.0;             // first set_excursion() call, MAX over ranks
};

void build_leaf_setup(int K, int C, LeafSetup &S)
{
  S.K = K;
  S.C = C;
  const int nroot[3] = {1, 1, nprocs * K};
  const int pg[3] = {1, 1, nprocs};
  S.G.init(nroot, 1, pg);    // nlev=1: one flat near level, leaf level 0

  std::vector<int> rank_map((size_t) nprocs);
  for (int r = 0; r < nprocs; ++r) rank_map[(size_t) r] = r;
  S.sched.init(MPI_COMM_WORLD, &S.G, rank_map, /*mycart=*/me);

  S.leader = (me / C) * C;
  // The coverage width the group scheme needs, expressed as an EXCURSION: C*K
  // leaf cells, i.e. (C*K)/ncell of the box. Deterministic (the MAX is a no-op),
  // which is what set_excursion requires of its input.
  S.margin_cells = max_over_ranks((double) (C * K));
  double e[3];
  excursion_for_cells(S.G, S.margin_cells, e);

  const double t0 = MPI_Wtime();
  const bool built = S.sched.set_excursion(e);
  S.build_ms = 1e3 * max_over_ranks(MPI_Wtime() - t0);
  if (!built) fail("K=%d C=%d: first set_excursion(%.0f cells) did not build", K, C, S.margin_cells);

  S.touched.assign((size_t) K, 0);
  for (int k = 0; k < K; ++k)
    S.touched[(size_t) k] = S.G.node_id(0, 0, 0, S.leader * K + k);
}

// Forced-rebuild timing, on a THROWAWAY schedule sharing S.G so it never
// touches the schedule `run_config` below actually communicates with. Each
// call uses a STRICTLY increasing excursion, wide enough that the coverage
// really does escape each time, so hysteresis cannot swallow it into a no-op
// (set_excursion only rebuilds when the needed coverage escapes the built one).
std::vector<double> measure_rebuild_ms(const LeafSetup &S, int reps)
{
  std::vector<int> rank_map((size_t) nprocs);
  for (int r = 0; r < nprocs; ++r) rank_map[(size_t) r] = r;
  RbdmkTreeSchedule scratch;
  scratch.init(MPI_COMM_WORLD, &S.G, rank_map, me);
  std::vector<double> out;
  double cells = 1.0;
  for (int r = 0; r < reps; ++r) {
    double e[3];
    excursion_for_cells(S.G, cells, e);
    const double t0 = MPI_Wtime();
    const bool built = scratch.set_excursion(e);
    const double dt = 1e3 * max_over_ranks(MPI_Wtime() - t0);
    if (!built)
      fail("measure_rebuild_ms: set_excursion(%.0f cells) did not rebuild (hysteresis bug?)",
           cells);
    out.push_back(dt);
    cells += 2.0;    // strictly increasing by whole cells -> the coverage really escapes
  }
  return out;
}

// ---- CSV -------------------------------------------------------------------
struct Row {
  const char *mode = "cycle";    // "cycle" (main sweep) or "rebuild"
  int K = 0, C = 0, p = 0, repeat = 0, cycles = 0;
  const char *width = "";
  bool is_head = false;
  double topo_fill_ms = 0, inj_pack_ms = 0, inj_wait_ms = 0, inj_unpack_ms = 0, inj_local_ms = 0;
  long long inj_msgs = 0, inj_bytes = 0;
  int inj_peers = 0;
  double scat_pack_ms = 0, scat_wait_ms = 0, scat_unpack_ms = 0, scat_local_ms = 0;
  long long scat_msgs = 0, scat_bytes = 0;
  int scat_peers = 0;
  double cycle_total_ms = 0;
  long long touched_leaves = 0, owned_leaves = 0;
  double meas_producers_avg = 0;
  int meas_producers_max = 0;
  double sched_build_ms = 0, sched_rebuild_ms = 0;
  long long rss_before_kb = 0, rss_after_kb = 0;
};

void csv_header(FILE *fp)
{
  std::fprintf(fp,
      "mode,np,K,C,p,width,channel,repeat,cycles,"
      "topo_fill_ms,inj_pack_ms,inj_wait_postplus_ms,inj_unpack_ms,inj_local_ms,inj_msgs,inj_bytes,inj_peers,"
      "scat_pack_ms,scat_wait_postplus_ms,scat_unpack_ms,scat_local_ms,scat_msgs,scat_bytes,scat_peers,"
      "cycle_total_ms,touched_leaves,owned_leaves,meas_producers_avg,meas_producers_max,"
      "sched_build_ms,sched_rebuild_ms,rss_before_kb,rss_after_kb\n");
}

void csv_row(FILE *fp, const Row &r)
{
  std::fprintf(fp,
      "%s,%d,%d,%d,%d,%s,%s,%d,%d,"
      "%.6f,%.6f,%.6f,%.6f,%.6f,%lld,%lld,%d,"
      "%.6f,%.6f,%.6f,%.6f,%lld,%lld,%d,"
      "%.6f,%lld,%lld,%.4f,%d,"
      "%.6f,%.6f,%lld,%lld\n",
      r.mode, nprocs, r.K, r.C, r.p, r.width, r.is_head ? "head(fp64)" : "tail(fp32)", r.repeat,
      r.cycles, r.topo_fill_ms, r.inj_pack_ms, r.inj_wait_ms, r.inj_unpack_ms, r.inj_local_ms,
      r.inj_msgs, r.inj_bytes, r.inj_peers, r.scat_pack_ms, r.scat_wait_ms, r.scat_unpack_ms,
      r.scat_local_ms, r.scat_msgs, r.scat_bytes, r.scat_peers, r.cycle_total_ms, r.touched_leaves,
      r.owned_leaves, r.meas_producers_avg, r.meas_producers_max, r.sched_build_ms,
      r.sched_rebuild_ms, r.rss_before_kb, r.rss_after_kb);
}

// Aggregate RbdmkTreeStats::prod_hist across ranks into (avg, max) producers
// per leaf, over leaves that exist at all (c>=1) -- the measured check for
// "did the group scheme actually achieve C producers/leaf", per §17's
// "document per-case achieved values by measuring, not assuming".
void measured_producers(const RbdmkTreeStats &st, double &avg, int &mx)
{
  long long hist[RbdmkTreeStats::PROD_BINS];
  MPI_Allreduce(st.prod_hist, hist, RbdmkTreeStats::PROD_BINS, MPI_LONG_LONG, MPI_SUM,
               MPI_COMM_WORLD);
  long long num = 0, den = 0;
  mx = 0;
  for (int c = 1; c < RbdmkTreeStats::PROD_BINS; ++c) {
    if (hist[c] <= 0) continue;
    num += (long long) c * hist[c];
    den += hist[c];
    mx = c;
  }
  avg = den > 0 ? (double) num / (double) den : 0.0;
}

// ---- the timed cycle: fill -> reduce_leaves -> (synthetic J) -> scatter ----
// Runs `cycles` iterations back to back (a "repeat" block), summing each
// phase's local time, then returns per-cycle averages MAXed over ranks. J is
// filled ONCE by the caller before any cycles run (owned ids never change in
// this synthetic construction -- there is no upward/lateral/downward here to
// refill it, by design, see the file header).
template <class T>
void run_cycles(const RbdmkTreeSchedule &sched, RbdmkTreeComm<T> &tc, const LeafSetup &S, int p,
                int cycles, Row &out)
{
  const int lv = sched.geom()->near_leaf_level();
  RbdmkLeafField<T> partials, incoming;
  partials.init(1, p);
  incoming.init(1, p);

  double sum_fill = 0, sum_ipack = 0, sum_iwait = 0, sum_iunpack = 0, sum_ilocal = 0;
  double sum_spack = 0, sum_swait = 0, sum_sunpack = 0, sum_slocal = 0;
  long long last_imsgs = 0, last_ibytes = 0, last_smsgs = 0, last_sbytes = 0;
  int last_ipeers = 0, last_speers = 0;
  const double t_cycle0 = MPI_Wtime();

  for (int c = 0; c < cycles; ++c) {
    const double tf0 = MPI_Wtime();
    partials.begin_step();
    for (size_t k = 0; k < S.touched.size(); ++k) {
      std::complex<T> *b = partials.block(S.touched[k], 0);
      const long long key = (long long) me;    // producer identity: this rank
      for (int s = 0; s < p; ++s) {
        const std::complex<double> v = syn_value(key, s);
        b[s] = std::complex<T>((T) v.real(), (T) v.imag());
      }
    }
    sum_fill += MPI_Wtime() - tf0;

    tc.reduce_leaves(partials);
    const RbdmkTreePhase &ip = tc.stats().inject;
    sum_ipack += ip.t_pack;
    sum_iwait += ip.t_wait;
    sum_iunpack += ip.t_unpack;
    sum_ilocal += ip.t_local;
    last_imsgs = ip.msgs;
    last_ibytes = ip.bytes;
    last_ipeers = ip.peers;

    tc.scatter_leaves(incoming);
    const RbdmkTreePhase &sp = tc.stats().scatter;
    sum_spack += sp.t_pack;
    sum_swait += sp.t_wait;
    sum_sunpack += sp.t_unpack;
    sum_slocal += sp.t_local;
    last_smsgs = sp.msgs;
    last_sbytes = sp.bytes;
    last_speers = sp.peers;
  }
  const double t_cycle_total = (MPI_Wtime() - t_cycle0) / cycles;
  (void) lv;

  const double inv = 1.0 / (double) cycles;
  out.topo_fill_ms = 1e3 * max_over_ranks(sum_fill * inv);
  out.inj_pack_ms = 1e3 * max_over_ranks(sum_ipack * inv);
  out.inj_wait_ms = 1e3 * max_over_ranks(sum_iwait * inv);
  out.inj_unpack_ms = 1e3 * max_over_ranks(sum_iunpack * inv);
  out.inj_local_ms = 1e3 * max_over_ranks(sum_ilocal * inv);
  out.scat_pack_ms = 1e3 * max_over_ranks(sum_spack * inv);
  out.scat_wait_ms = 1e3 * max_over_ranks(sum_swait * inv);
  out.scat_unpack_ms = 1e3 * max_over_ranks(sum_sunpack * inv);
  out.scat_local_ms = 1e3 * max_over_ranks(sum_slocal * inv);
  out.cycle_total_ms = 1e3 * max_over_ranks(t_cycle_total);
  out.inj_msgs = sum_over_ranks(last_imsgs);
  out.inj_bytes = sum_over_ranks(last_ibytes);
  out.inj_peers = (int) max_over_ranks((double) last_ipeers);
  out.scat_msgs = sum_over_ranks(last_smsgs);
  out.scat_bytes = sum_over_ranks(last_sbytes);
  out.scat_peers = (int) max_over_ranks((double) last_speers);
  out.touched_leaves = sum_over_ranks((long long) S.touched.size());
  out.owned_leaves = sum_over_ranks((long long) tc.owned_leaves().occupied().size());
  measured_producers(tc.stats(), out.meas_producers_avg, out.meas_producers_max);
}

// ---- calibration: how many cycles reach ~min_ms? ---------------------------
template <class T>
int calibrate_cycles(const RbdmkTreeSchedule &sched, RbdmkTreeComm<T> &tc, const LeafSetup &S, int p,
                     double min_ms)
{
  Row scratch;
  run_cycles(sched, tc, S, p, 1, scratch);    // warm-up + single-cycle timing
  const double per_cycle = std::max(1e-6, scratch.cycle_total_ms);
  long long m = (long long) std::ceil(min_ms / per_cycle);
  if (m < 1) m = 1;
  if (m > 20000) m = 20000;
  return (int) m;
}

// ---- main sweep for one (K,C,width) ----------------------------------------
template <class T>
void run_config(const LeafSetup &S, const WidthSpec &w, int reps, double min_ms,
                const std::vector<double> &rebuild_ms, FILE *csv)
{
  RbdmkTreeComm<T> tc;
  tc.init(&S.sched, w.p, 0 /* no memory cap */);

  // J(lv) is scatter_leaves' one and only input; fill it ONCE, synthetically,
  // standing in for the upward/lateral/downward passes this benchmark does not
  // run (see file header). It must be filled before the first scatter_leaves.
  const int lv = S.G.near_leaf_level();
  RbdmkNodeFieldT<T> &J = tc.J(lv);
  for (int i = J.box.a[0].lo; i < J.box.a[0].hi; ++i)
    for (int j = J.box.a[1].lo; j < J.box.a[1].hi; ++j)
      for (int k = J.box.a[2].lo; k < J.box.a[2].hi; ++k) {
        const long long id = S.G.node_id(lv, i, j, k);
        T *dst = J.at(i, j, k);
        for (int s = 0; s < w.p; ++s) {
          const std::complex<double> v = scatter_value(id, s);
          dst[2 * s] = (T) v.real();
          dst[2 * s + 1] = (T) v.imag();
        }
      }

  const int cycles = calibrate_cycles(S.sched, tc, S, w.p, min_ms);
  const long long rss_before = read_vmrss_kb();

  for (int rep = 0; rep < reps; ++rep) {
    Row r;
    r.K = S.K;
    r.C = S.C;
    r.p = w.p;
    r.width = w.name;
    r.is_head = w.is_head;
    r.repeat = rep;
    r.cycles = cycles;
    r.sched_build_ms = S.build_ms;
    r.sched_rebuild_ms = median_of(rebuild_ms);
    run_cycles(S.sched, tc, S, w.p, cycles, r);
    r.rss_before_kb = rss_before;
    r.rss_after_kb = read_vmrss_kb();
    if (me == 0) csv_row(csv, r);
  }
}

// ============================================================================
// O3: the FUSED-vs-SEPARATE A/B (--fusedab)
// ============================================================================
//
// The main sweep above times ONE channel at a time, which is the right shape
// for attributing alpha/beta but cannot see fusion at all: fusion is about what
// happens when TWO channels share a topology. This mode runs the production
// pair -- an FP32 tail and an FP64 head over the SAME leaf set -- two ways:
//
//   separate  each channel on its own transport: two reduce rounds and two
//             scatter rounds per cycle, i.e. the Task 3 protocol run twice.
//   fused     both channels on one transport: one reduce round and one scatter
//             round, each envelope carrying both payloads.
//
// SAME PAYLOAD, SAME LEAF SET, SAME NUMBER OF BYTES OF COEFFICIENT -- only the
// message count differs, which is what makes the difference attributable. Both
// halves run inside ONE invocation with the order ALTERNATING between reps, for
// the reason run_leafab.sh gives at length: a fixed order charges the second
// condition with the first one's teardown.
struct FuseRow {
  const char *cond;
  int rep, cycles;
  double pack_ms, wait_ms, unpack_ms, total_ms;
  long long msgs, bytes;
};

// One cycle set. `fuse` selects which of the two constructions is timed.
void fuse_cycles(const LeafSetup &S, RbdmkTreeComm<float> &tt, RbdmkTreeComm<RbdmkHeadScalar> &th,
                 RbdmkLeafTransport *shared, int pt, int ph, int cycles, FuseRow &out)
{
  RbdmkLeafField<float> part_t, in_t;
  RbdmkLeafField<RbdmkHeadScalar> part_h, in_h;
  part_t.init(1, pt);
  in_t.init(1, pt);
  part_h.init(1, ph);
  in_h.init(1, ph);
  double sp = 0, sw = 0, su = 0;
  long long msgs = 0, bytes = 0;
  const double t0 = MPI_Wtime();
  for (int c = 0; c < cycles; ++c) {
    part_t.begin_step();
    part_h.begin_step();
    for (size_t k = 0; k < S.touched.size(); ++k) {
      std::complex<float> *bt = part_t.block(S.touched[k], 0);
      for (int s = 0; s < pt; ++s) {
        const std::complex<double> v = syn_value((long long) me, s);
        bt[s] = std::complex<float>((float) v.real(), (float) v.imag());
      }
      std::complex<double> *bh = part_h.block(S.touched[k], 0);
      for (int s = 0; s < ph; ++s) bh[s] = syn_value((long long) me, s);
    }
    if (shared) {
      tt.set_reduce_input(part_t);
      th.set_reduce_input(part_h);
      shared->reduce();
      tt.set_scatter_output(in_t);
      th.set_scatter_output(in_h);
      shared->scatter();
    } else {
      tt.reduce_leaves(part_t);
      tt.scatter_leaves(in_t);
      th.reduce_leaves(part_h);
      th.scatter_leaves(in_h);
    }
    // Counters are read off the TRANSPORTS, so the separate condition's two
    // rounds are both counted and the fused condition's one round is counted
    // once -- no attribution rule in the middle.
    const RbdmkLeafTransport *A = tt.transport();
    sp += A->phase(true).t_pack + A->phase(false).t_pack;
    sw += A->phase(true).t_wait + A->phase(false).t_wait;
    su += A->phase(true).t_unpack + A->phase(false).t_unpack;
    msgs = A->phase(true).msgs + A->phase(false).msgs;
    bytes = A->phase(true).bytes + A->phase(false).bytes;
    if (!shared) {
      const RbdmkLeafTransport *B = th.transport();
      sp += B->phase(true).t_pack + B->phase(false).t_pack;
      sw += B->phase(true).t_wait + B->phase(false).t_wait;
      su += B->phase(true).t_unpack + B->phase(false).t_unpack;
      msgs += B->phase(true).msgs + B->phase(false).msgs;
      bytes += B->phase(true).bytes + B->phase(false).bytes;
    }
  }
  const double inv = 1.0 / (double) cycles;
  out.cycles = cycles;
  out.pack_ms = 1e3 * max_over_ranks(sp * inv);
  out.wait_ms = 1e3 * max_over_ranks(sw * inv);
  out.unpack_ms = 1e3 * max_over_ranks(su * inv);
  out.total_ms = 1e3 * max_over_ranks((MPI_Wtime() - t0) * inv);
  out.msgs = sum_over_ranks(msgs);
  out.bytes = sum_over_ranks(bytes);
}

template <class T> void fill_synth_J(const LeafSetup &S, RbdmkTreeComm<T> &tc, int p)
{
  const int lv = S.G.near_leaf_level();
  RbdmkNodeFieldT<T> &J = tc.J(lv);
  for (int i = J.box.a[0].lo; i < J.box.a[0].hi; ++i)
    for (int j = J.box.a[1].lo; j < J.box.a[1].hi; ++j)
      for (int k = J.box.a[2].lo; k < J.box.a[2].hi; ++k) {
        const long long id = S.G.node_id(lv, i, j, k);
        T *dst = J.at(i, j, k);
        for (int s = 0; s < p; ++s) {
          const std::complex<double> v = scatter_value(id, s);
          dst[2 * s] = (T) v.real();
          dst[2 * s + 1] = (T) v.imag();
        }
      }
}

void run_fusedab(const std::vector<int> &Ks, const std::vector<int> &Cs,
                 const std::vector<WidthSpec> &widths, int reps, double min_ms, FILE *csv)
{
  int pt = 20, ph = 365;
  for (const WidthSpec &w : widths) {
    if (!w.is_head && w.n_or_p == 20) pt = w.p;
    if (w.is_head && w.n_or_p == 4) ph = w.p;
  }
  if (me == 0) {
    std::printf("=== bench_leafiface --fusedab (np=%d): tail p=%d (fp32) + head n=4 p=%d (fp64) "
                "===\n",
                nprocs, pt, ph);
    std::printf("# %-6s %-6s %-9s %10s %10s %10s %10s %12s %12s\n", "K", "C", "cond", "pack_ms",
                "wait_ms", "unpack_ms", "total_ms", "msgs", "bytes");
  }
  for (int K : Ks)
    for (int C : Cs) {
      if (nprocs % C != 0) continue;
      LeafSetup S;
      build_leaf_setup(K, C, S);

      // Two constructions, built once and reused across every rep so that the
      // A/B is not measuring allocation.
      RbdmkTreeComm<float> sep_t;
      RbdmkTreeComm<RbdmkHeadScalar> sep_h;
      sep_t.init(&S.sched, pt, 0);
      sep_h.init(&S.sched, ph, 0);
      fill_synth_J<float>(S, sep_t, pt);
      fill_synth_J<double>(S, sep_h, ph);

      RbdmkLeafTransport tr;
      RbdmkTreeComm<float> fus_t;
      RbdmkTreeComm<RbdmkHeadScalar> fus_h;
      tr.reset();
      fus_t.init(&S.sched, pt, 0, &tr);
      fus_h.init(&S.sched, ph, 0, &tr);
      tr.init(&S.sched, 0);
      fill_synth_J<float>(S, fus_t, pt);
      fill_synth_J<double>(S, fus_h, ph);

      FuseRow warm;
      fuse_cycles(S, sep_t, sep_h, nullptr, pt, ph, 1, warm);
      long long cyc = (long long) std::ceil(min_ms / std::max(1e-6, warm.total_ms));
      if (cyc < 1) cyc = 1;
      if (cyc > 20000) cyc = 20000;

      double bs[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
      long long bm[2] = {0, 0}, bb[2] = {0, 0};
      std::vector<double> tot[2];
      for (int rep = 0; rep < reps; ++rep)
        for (int which = 0; which < 2; ++which) {
          // ALTERNATE the order with the rep, exactly as run_leafab.sh does.
          const bool fused = ((rep % 2) == 0) ? (which == 1) : (which == 0);
          FuseRow r;
          if (fused) fuse_cycles(S, fus_t, fus_h, &tr, pt, ph, (int) cyc, r);
          else fuse_cycles(S, sep_t, sep_h, nullptr, pt, ph, (int) cyc, r);
          const int idx = fused ? 1 : 0;
          bs[idx][0] += r.pack_ms;
          bs[idx][1] += r.wait_ms;
          bs[idx][2] += r.unpack_ms;
          bs[idx][3] += r.total_ms;
          bm[idx] = r.msgs;
          bb[idx] = r.bytes;
          tot[idx].push_back(r.total_ms);
          if (csv && me == 0)
            std::fprintf(csv, "fusedab,%d,%d,%d,%d,%s,pair,%d,%lld,%.6f,%.6f,%.6f,%.6f,%lld,%lld\n",
                         nprocs, K, C, pt + ph, fused ? "fused" : "separate", rep, cyc, r.pack_ms,
                         r.wait_ms, r.unpack_ms, r.total_ms, r.msgs, r.bytes);
        }
      if (me == 0) {
        const double inv = 1.0 / (double) reps;
        for (int idx = 0; idx < 2; ++idx)
          std::printf("  %-6d %-6d %-9s %10.4f %10.4f %10.4f %10.4f %12lld %12lld\n", K, C,
                      idx ? "fused" : "separate", bs[idx][0] * inv, bs[idx][1] * inv,
                      bs[idx][2] * inv, bs[idx][3] * inv, bm[idx], bb[idx]);
        if (bs[1][3] > 0.0)
          std::printf("  %-6s %-6s %-9s total fused/separate = %.4f   msgs %.4f   bytes %.4f\n", "",
                      "", "ratio", bs[1][3] / std::max(1e-12, bs[0][3]),
                      (double) bm[1] / std::max(1.0, (double) bm[0]),
                      (double) bb[1] / std::max(1.0, (double) bb[0]));
        std::fflush(stdout);
      }
    }
}

// ---- verification (--verify) -----------------------------------------------
// One config exercises each sweep axis (K held fixed while sweeping C or
// width, and vice versa); see the file header for the closed-form check.
template <class T> bool verify_case(int K, int C, const WidthSpec &w)
{
  LeafSetup S;
  build_leaf_setup(K, C, S);
  RbdmkTreeComm<T> tc;
  tc.init(&S.sched, w.p, 0);

  RbdmkLeafField<T> partials;
  partials.init(1, w.p);
  partials.begin_step();
  for (size_t k = 0; k < S.touched.size(); ++k) {
    std::complex<T> *b = partials.block(S.touched[k], 0);
    for (int s = 0; s < w.p; ++s) {
      const std::complex<double> v = syn_value((long long) me, s);
      b[s] = std::complex<T>((T) v.real(), (T) v.imag());
    }
  }
  tc.reduce_leaves(partials);

  bool ok = true;
  const bool am_leader = (me % C) == 0;
  if (am_leader) {
    if ((long long) tc.owned_leaves().occupied().size() != K) {
      fail("verify K=%d C=%d %s: leader rank owns %zu leaves, expected %d", K, C, w.name,
           tc.owned_leaves().occupied().size(), K);
      ok = false;
    }
    for (int k = 0; k < K && ok; ++k) {
      const long long id = S.G.node_id(0, 0, 0, S.leader * K + k);
      const std::complex<T> *b = tc.owned_leaves().find(id, 0);
      if (!b) {
        fail("verify K=%d C=%d %s: owned leaf %lld missing from the reduced field", K, C, w.name,
             id);
        ok = false;
        break;
      }
      for (int s = 0; s < w.p && ok; ++s) {
        std::complex<double> ref(0.0, 0.0);
        for (int j = 0; j < C; ++j) ref += syn_value((long long) (S.leader + j), s);
        const double err =
            std::abs(std::complex<double>((double) b[s].real(), (double) b[s].imag()) - ref);
        const double tol = std::is_same<T, float>::value ? 1e-4 : 1e-10;
        if (err > tol * std::max(1.0, std::abs(ref))) {
          fail("verify K=%d C=%d %s: leaf %lld mode %d deviates %.3e (tol %.1e)", K, C, w.name, id,
               s, err, tol);
          ok = false;
        }
      }
    }
  }

  // Scatter side: J filled independently of the injected values (see
  // run_config), so a correct scatter hands back scatter_value(id,*) to EVERY
  // rank that touched id -- leader and followers alike.
  const int lv = S.G.near_leaf_level();
  RbdmkNodeFieldT<T> &J = tc.J(lv);
  for (int i = J.box.a[0].lo; i < J.box.a[0].hi; ++i)
    for (int jc = J.box.a[1].lo; jc < J.box.a[1].hi; ++jc)
      for (int kc = J.box.a[2].lo; kc < J.box.a[2].hi; ++kc) {
        const long long id = S.G.node_id(lv, i, jc, kc);
        T *dst = J.at(i, jc, kc);
        for (int s = 0; s < w.p; ++s) {
          const std::complex<double> v = scatter_value(id, s);
          dst[2 * s] = (T) v.real();
          dst[2 * s + 1] = (T) v.imag();
        }
      }
  RbdmkLeafField<T> incoming;
  incoming.init(1, w.p);
  tc.scatter_leaves(incoming);
  if ((long long) incoming.occupied().size() != (long long) S.touched.size()) {
    fail("verify K=%d C=%d %s: scatter returned %zu leaves, expected %zu (touched)", K, C, w.name,
         incoming.occupied().size(), S.touched.size());
    ok = false;
  }
  for (size_t k = 0; k < S.touched.size() && ok; ++k) {
    const long long id = S.touched[k];
    const std::complex<T> *b = incoming.find(id, 0);
    if (!b) {
      fail("verify K=%d C=%d %s: scatter did not return touched leaf %lld", K, C, w.name, id);
      ok = false;
      break;
    }
    for (int s = 0; s < w.p && ok; ++s) {
      const std::complex<double> ref = scatter_value(id, s);
      const double err =
          std::abs(std::complex<double>((double) b[s].real(), (double) b[s].imag()) - ref);
      const double tol = std::is_same<T, float>::value ? 1e-4 : 1e-10;
      if (err > tol * std::max(1.0, std::abs(ref))) {
        fail("verify K=%d C=%d %s: scattered leaf %lld mode %d deviates %.3e (tol %.1e)", K, C,
             w.name, id, s, err, tol);
        ok = false;
      }
    }
  }

  int mine = ok ? 1 : 0, allok = 0;
  MPI_Allreduce(&mine, &allok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return allok == 1;
}

void run_verify(const std::vector<int> &Ks, const std::vector<int> &Cs,
               const std::vector<WidthSpec> &widths)
{
  bool all_ok = true;
  auto go = [&](int K, int C, const WidthSpec &w) {
    bool ok = w.is_head ? verify_case<double>(K, C, w) : verify_case<float>(K, C, w);
    if (me == 0)
      std::printf("  verify K=%-4d C=%-2d %-10s p=%-4d : %s\n", K, C, w.name, w.p,
                  ok ? "PASS" : "FAIL");
    all_ok = all_ok && ok;
  };
  // K axis: sweep every K at a fixed representative C/width.
  for (int K : Ks) go(K, Cs.size() > 1 ? Cs[1] : Cs[0], widths[0]);
  // C axis: sweep every C at a fixed representative K/width.
  for (int C : Cs) go(Ks.size() > 3 ? Ks[3] : Ks[0], C, widths[0]);
  // width axis: sweep every width at a fixed representative K/C.
  for (const WidthSpec &w : widths) go(Ks.size() > 3 ? Ks[3] : Ks[0], Cs.size() > 1 ? Cs[1] : Cs[0], w);

  int tot = 0;
  MPI_Allreduce(&g_failures, &tot, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0)
    std::printf("\n%s (np=%d, %d failure%s, all_ok=%s)\n", (tot || !all_ok) ? "FAILED" : "PASSED",
               nprocs, tot, tot == 1 ? "" : "s", all_ok ? "true" : "false");
}

std::vector<int> parse_int_list(const std::string &s)
{
  std::vector<int> v;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    if (comma == std::string::npos) comma = s.size();
    v.push_back(std::atoi(s.substr(pos, comma - pos).c_str()));
    pos = comma + 1;
  }
  return v;
}

}    // namespace

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  bool verify = false;
  bool fusedab = false;
  std::vector<int> Ks = {1, 2, 4, 8, 32, 128, 512};
  std::vector<int> Cs = {1, 2, 4, 8};
  int reps = 5;
  double min_ms = 50.0;
  std::string csv_path;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--verify") verify = true;
    else if (a == "--fusedab") fusedab = true;
    else if (a == "--leaves") Ks = parse_int_list(next());
    else if (a == "--producers") Cs = parse_int_list(next());
    else if (a == "--reps") reps = std::atoi(next().c_str());
    else if (a == "--min-ms") min_ms = std::atof(next().c_str());
    else if (a == "--csv") csv_path = next();
    else if (me == 0) std::printf("unknown option: %s (ignored)\n", a.c_str());
  }

  // Validate divisibility up front: build_leaf_setup requires C | nprocs so
  // groups tile evenly, matching every C in the caller's list against THIS np.
  for (int C : Cs)
    if (nprocs % C != 0) {
      if (me == 0)
        std::printf("FATAL: --producers %d does not divide np=%d; the group scheme needs an exact "
                    "tiling. Skipping it.\n",
                    C, nprocs);
    }
  std::vector<int> Cs_ok;
  for (int C : Cs) if (nprocs % C == 0) Cs_ok.push_back(C);
  Cs = Cs_ok;

  const std::vector<WidthSpec> widths = resolve_widths();

  if (verify) {
    if (me == 0) std::printf("=== bench_leafiface --verify (np=%d) ===\n", nprocs);
    run_verify(Ks, Cs, widths);
    MPI_Finalize();
    return g_failures ? 1 : 0;
  }

  if (fusedab) {
    FILE *fc = nullptr;
    if (!csv_path.empty() && me == 0) {
      fc = std::fopen(csv_path.c_str(), "w");
      if (fc)
        std::fprintf(fc, "mode,np,K,C,p_total,cond,channel,repeat,cycles,pack_ms,wait_ms,"
                         "unpack_ms,total_ms,msgs,bytes\n");
    }
    run_fusedab(Ks, Cs, widths, reps, min_ms, fc);
    if (fc) std::fclose(fc);
    MPI_Finalize();
    return 0;
  }

  FILE *csv = stdout;
  if (!csv_path.empty() && me == 0) {
    csv = std::fopen(csv_path.c_str(), "w");
    if (!csv) {
      std::perror("fopen(csv)");
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
  if (me == 0) csv_header(csv);

  for (int K : Ks) {
    for (int C : Cs) {
      LeafSetup S;
      build_leaf_setup(K, C, S);
      const std::vector<double> rebuild_ms = measure_rebuild_ms(S, reps);
      if (me == 0)
        std::printf("# K=%-4d C=%-2d coverage=%-6.0f cells sched_build_ms=%.4f "
                    "sched_rebuild_ms(median)=%.4f\n",
                    K, C, S.margin_cells, S.build_ms, median_of(rebuild_ms));
      for (const WidthSpec &w : widths) {
        if (w.is_head) run_config<double>(S, w, reps, min_ms, rebuild_ms, csv);
        else run_config<float>(S, w, reps, min_ms, rebuild_ms, csv);
      }
    }
  }

  if (csv != stdout && me == 0) std::fclose(csv);
  MPI_Finalize();
  return 0;
}
