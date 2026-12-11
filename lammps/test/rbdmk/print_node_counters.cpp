// Task 6b driver -- deterministic SCHEDULE STATISTICS for the static node-owner MPI backend, NOT
// a performance instrument. Prints owned/touch/ghost counts, P1/P2/P3 message and byte counts,
// partner count, self-copy volume, seam-scaled volume, active owner blocks per axis and inactive
// processor-grid coordinates, for one (geometry, process grid, np) configuration per invocation.
//
// Everything printed here is a property of RbdmkNodeSchedule/RbdmkOwnerAxis (built, never
// executed against MPI messages beyond RbdmkNodeComm::init() itself) or of RbdmkNodeComm's fixed
// buffer sizes after init() -- no run() call happens, no timer is started, and nothing here is a
// timing or bandwidth claim. See docs/superpowers/reports/2026-08-06-pdmk-nodeowner-step12.md
// section on structural counters for how these numbers are used.
//
// Usage: mpirun -n <pgx*pgy*pgz> ./print_node_counters <nroot0> <nroot1> <nroot2> <level>
//                                                        <pgx> <pgy> <pgz> [unif|skew] [nmode]
// pgx*pgy*pgz MUST equal the MPI world size -- this program does not enumerate grids itself, it
// evaluates exactly one, mirroring how test_nodecomm.cpp's run_config builds one configuration.
// Geometry construction (cuts, RbdmkOwnerAxis, RbdmkNodeSchedule, twist table, RbdmkNodeComm::init)
// deliberately reuses test_nodecomm.cpp's own helpers verbatim (make_cuts, coord_of_rank,
// make_kappa) rather than factoring them into a shared header, matching this directory's existing
// convention of self-contained test/driver files.

#include "rbdmk_nodecomm.h"
#include "rbdmk_nodeown.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace LAMMPS_NS;

namespace {

const double TWOPI = 6.283185307179586476925287;

enum CutStyle { CUT_UNIFORM = 0, CUT_SKEWED = 1 };

std::vector<double> make_cuts(int nproc, double L, CutStyle style) {
  std::vector<double> cut((size_t) nproc + 1);
  for (int i = 0; i <= nproc; ++i) {
    const double f = (double) i / (double) nproc;
    cut[(size_t) i] = (style == CUT_SKEWED) ? L * (f + 0.2 * f * (1.0 - f)) : L * f;
  }
  return cut;
}

void coord_of_rank(int r, const int pg[3], int c[3]) {
  c[0] = r / (pg[1] * pg[2]);
  c[1] = (r / pg[2]) % pg[1];
  c[2] = r % pg[2];
}

// DELIBERATELY LACKS test_nodecomm.cpp/test_nodep2.cpp's g_mode_seed offset (their k = 3*m+d +
// 3*nmode*g_mode_seed): this driver never reads RBDMK_MODE_SEED and always runs the seed-0
// sequence. That is not a drift to fix -- the mode-seed batches exist to widen the phase/weight
// CONTENT a correctness gate checks against a reference, and this driver checks nothing against a
// reference at all; it only prints deterministic schedule/message/byte counts, none of which
// depend on kappa's numeric value (see the class comment at the top of this file). A shifted
// sequence would produce byte-identical counter output to the unshifted one, so there is nothing
// here for a seed to widen.
void make_kappa(int nmode, const double L[3], std::vector<double>& kappa) {
  const double PHI = 0.6180339887498949;
  kappa.assign((size_t) 3 * nmode, 0.0);
  for (int m = 0; m < nmode; ++m)
    for (int d = 0; d < 3; ++d) {
      const int k = 3 * m + d;
      double f = k * PHI;
      f -= std::floor(f);
      kappa[3 * m + d] = TWOPI * (1.15 + 0.7 * f) / L[d];
    }
}

}    // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int me = 0, np = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &np);

  if (argc < 8) {
    if (me == 0)
      std::fprintf(stderr,
                   "usage: %s nroot0 nroot1 nroot2 level pgx pgy pgz [unif|skew] [nmode]\n",
                   argv[0]);
    MPI_Finalize();
    return 2;
  }
  const int nroot[3] = {std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3])};
  const int level = std::atoi(argv[4]);
  const int pg[3] = {std::atoi(argv[5]), std::atoi(argv[6]), std::atoi(argv[7])};
  const CutStyle style = (argc >= 9 && std::string(argv[8]) == "skew") ? CUT_SKEWED : CUT_UNIFORM;
  const int nmode = (argc >= 10) ? std::atoi(argv[9]) : 6;
#ifdef RBDMK_WIRE_FP64
  const char* wire = "fp64";
#else
  const char* wire = "fp32";
#endif

  if (pg[0] * pg[1] * pg[2] != np) {
    if (me == 0)
      std::fprintf(stderr, "print_node_counters: pg=%dx%dx%d has product %d != world size %d\n",
                   pg[0], pg[1], pg[2], pg[0] * pg[1] * pg[2], np);
    MPI_Finalize();
    return 2;
  }

  RbdmkNodeGrid g;
  g.init(nroot, 1.0, level);
  const int n[3] = {g.n[0], g.n[1], g.n[2]};
  const double L[3] = {n[0] * g.h, n[1] * g.h, n[2] * g.h};
  const double max_exc = 0.9 * g.h;    // same representative value test_nodecomm.cpp uses

  std::vector<int> rmap((size_t) pg[0] * pg[1] * pg[2]);
  for (int i = 0; i < pg[0]; ++i)
    for (int j = 0; j < pg[1]; ++j)
      for (int k = 0; k < pg[2]; ++k)
        rmap[(size_t) (i * pg[1] + j) * pg[2] + k] = (i * pg[1] + j) * pg[2] + k;
  int myloc[3];
  coord_of_rank(me, pg, myloc);

  std::vector<double> cut[3];
  RbdmkOwnerAxis ax[3];
  RbdmkNodeSchedule sched;
  std::vector<double> kappa;
  std::vector<std::complex<double>> tw((size_t) 6 * nmode);
  RbdmkNodeComm C;

  int threw = 0;
  std::string threw_what;
  try {
    for (int d = 0; d < 3; ++d) {
      cut[d] = make_cuts(pg[d], L[d], style);
      rbdmk_build_owner_axis(ax[d], pg[d], cut[d].data(), n[d], L[d]);
      rbdmk_build_touch(ax[d], max_exc, L[d]);
    }
    sched.build(g, ax, pg, myloc, rmap.data());
    make_kappa(nmode, L, kappa);
    rbdmk_twist_axis_fp64(kappa.data(), nmode, L, tw.data());
    C.init(g, sched, nmode, tw.data(), MPI_COMM_WORLD);
  } catch (const std::exception& e) {
    threw = 1;
    threw_what = e.what();
  }
  int any_threw = 0;
  MPI_Allreduce(&threw, &any_threw, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (any_threw) {
    if (me == 0)
      std::fprintf(stderr, "print_node_counters: THREW on %d rank(s): %s\n", any_threw,
                   threw_what.empty() ? "(not on rank 0)" : threw_what.c_str());
    MPI_Finalize();
    return 1;
  }

  const size_t w2 = (size_t) 2 * nmode;
  const size_t wire_bytes = sizeof(RbdmkWire);

  // ---- P1/P3: route-based, from RbdmkNodeSchedule::routes (public) directly ------------------
  int self_route = -1;
  for (size_t r = 0; r < sched.routes.size(); ++r)
    if (sched.routes[r].peer == me) self_route = (int) r;

  long p1_msgs = 0, p3_msgs = 0;
  long p1_sent_vec = 0, p1_recv_vec = 0;    // vectors, not bytes -- bytes = vec * w2 * wire_bytes
  std::set<int> partners;
  for (size_t r = 0; r < sched.routes.size(); ++r) {
    if ((int) r == self_route) continue;
    const RbdmkNodeRoute& R = sched.routes[r];
    partners.insert(R.peer);
    p1_sent_vec += (long) R.up_touch.size();
    p1_recv_vec += (long) R.down_owned.size();
    p1_msgs += 2;    // one send, one recv
    p3_msgs += 2;    // exact reverse: one send (down_owned), one recv (up_touch)
  }
  // P3 moves the SAME two vector counts as P1, in the opposite direction (send<->recv swapped).
  const long p3_sent_vec = p1_recv_vec, p3_recv_vec = p1_sent_vec;
  const long self_copy_vec_p1p3 =
      (self_route >= 0) ? (long) sched.routes[(size_t) self_route].up_touch.size() : 0;

  // ---- P2: ring-based, from RbdmkOwnerAxis-derived schedule fields + RbdmkNodeComm::face_cells --
  long p2_msgs = 0, p2_sent_vec = 0, p2_recv_vec = 0, p2_selfcopy_vec = 0, seam_scaled_vec = 0;
  for (int d = 0; d < 3; ++d) {
    const long nf = C.face_cells(d);
    if (sched.seam_lo[d]) seam_scaled_vec += nf;
    if (sched.seam_hi[d]) seam_scaled_vec += nf;
    if (sched.ax_self[d]) {
      p2_selfcopy_vec += 2 * nf;    // low ghost <- high interior, high ghost <- low interior
      continue;
    }
    p2_msgs += 4;    // 2 sends (low face, high face) + 2 recvs
    p2_sent_vec += 2 * nf;
    p2_recv_vec += 2 * nf;
    // std::set naturally dedupes: at exactly 2 active owner blocks on this axis, the -d and +d
    // ring neighbours are the SAME rank (both "the other one"), so this axis contributes only one
    // partner, not two -- intentional, not an oversight. See RbdmkNodeSchedule::ax_nbr's doc for
    // why that is still correct P2 traffic (four messages with one partner, not two).
    partners.insert(sched.ax_nbr[d][0]);
    partners.insert(sched.ax_nbr[d][1]);
  }
  const long self_copy_vec_total = self_copy_vec_p1p3 * 2 /* P1 + P3, same vectors each */
                                    + p2_selfcopy_vec;

  const long p1_bytes = (p1_sent_vec + p1_recv_vec) * (long) w2 * (long) wire_bytes;
  const long p3_bytes = (p3_sent_vec + p3_recv_vec) * (long) w2 * (long) wire_bytes;
  const long p2_bytes = (p2_sent_vec + p2_recv_vec) * (long) w2 * (long) wire_bytes;
  const long seam_scaled_bytes = seam_scaled_vec * (long) w2 * (long) wire_bytes;
  const long self_copy_bytes = self_copy_vec_total * (long) w2 * (long) wire_bytes;

  std::printf(
      "CTR np=%d rank=%d pg=%dx%dx%d nroot=%d,%d,%d L%d %s nmode=%d wire=%s | owned=%zu touch=%zu "
      "ghost=%d | P1 msgs=%ld bytes=%ld | P2 msgs=%ld bytes=%ld | P3 msgs=%ld bytes=%ld | "
      "selfcopy_vec=%ld selfcopy_bytes=%ld seamscaled_vec=%ld seamscaled_bytes=%ld partners=%zu\n",
      np, me, pg[0], pg[1], pg[2], nroot[0], nroot[1], nroot[2], level,
      style == CUT_SKEWED ? "skew" : "unif", nmode, wire, sched.owned.size(), sched.touch.size(),
      C.nghost(), p1_msgs, p1_bytes, p2_msgs, p2_bytes, p3_msgs, p3_bytes, self_copy_vec_total,
      self_copy_bytes, seam_scaled_vec, seam_scaled_bytes, partners.size());

  if (me == 0) {
    std::printf("CTR-AXIS np=%d pg=%dx%dx%d nroot=%d,%d,%d L%d %s |", np, pg[0], pg[1], pg[2],
                nroot[0], nroot[1], nroot[2], level, style == CUT_SKEWED ? "skew" : "unif");
    for (int d = 0; d < 3; ++d) {
      const int nblock = ax[d].nblock();
      const int inactive = ax[d].nproc - nblock;
      std::printf(" axis%d(nproc=%d,active_blocks=%d,inactive_coords=%d,inactive_list=[", d,
                  ax[d].nproc, nblock, inactive);
      bool first = true;
      for (int r = 0; r < ax[d].nproc; ++r)
        if (ax[d].pos_of_rank(r) < 0) {
          std::printf("%s%d", first ? "" : ",", r);
          first = false;
        }
      std::printf("])");
    }
    std::printf("\n");
  }

  // ---- Rank-0 aggregate over the whole world: sums (traffic totals) and a max (worst partner
  // count) -- still purely structural, derived by MPI_Reduce over the deterministic per-rank
  // numbers above, not by timing anything.
  long sums_in[9] = {p1_bytes, p2_bytes, p3_bytes,        self_copy_bytes, seam_scaled_bytes,
                     p1_msgs,  p2_msgs,  p3_msgs,        (long) sched.owned.size()};
  long sums_out[9] = {0};
  MPI_Reduce(sums_in, sums_out, 9, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  long max_partners_in = (long) partners.size(), max_partners_out = 0;
  MPI_Reduce(&max_partners_in, &max_partners_out, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
  if (me == 0) {
    const long total_nodes = (long) n[0] * n[1] * n[2];
    std::printf(
        "CTR-TOTAL np=%d pg=%dx%dx%d nroot=%d,%d,%d L%d %s wire=%s | grid_nodes=%ld "
        "sum_owned=%ld(match=%s) | P1_bytes=%ld P2_bytes=%ld P3_bytes=%ld selfcopy_bytes=%ld "
        "seamscaled_bytes=%ld | P1_msgs=%ld P2_msgs=%ld P3_msgs=%ld | max_partners=%ld\n",
        np, pg[0], pg[1], pg[2], nroot[0], nroot[1], nroot[2], level,
        style == CUT_SKEWED ? "skew" : "unif", wire, total_nodes, sums_out[8],
        sums_out[8] == total_nodes ? "yes" : "NO", sums_out[0], sums_out[1], sums_out[2],
        sums_out[3], sums_out[4], sums_out[5], sums_out[6], sums_out[7], max_partners_out);
  }

  MPI_Finalize();
  return 0;
}
