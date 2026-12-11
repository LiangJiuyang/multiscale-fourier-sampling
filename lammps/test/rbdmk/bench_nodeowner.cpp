// Prototype + measurement of a STATIC NODE-OWNER exchange for the uniform RBDMK hierarchy,
// against the two backends already in the tree.
//
// THE QUESTION. The current production exchange (RbdmkHaloExchange) is phrased in SUBDOMAIN
// geometry: a rank ships slabs of its own region to ranks up to k = ceil(2*(h_l+excursion)/ext)
// hops away, because a contributing rank's subdomain can be that far from a box its targets
// read. At coarse levels h_l is large and ext is small, so k grows with rank count and the
// window eventually spans the whole axis -- the exchange degenerates into an axis-wise
// all-to-all. Separately, every rank redundantly recomputes the 27-point O2I aggregate for
// every box it targets, so the same box is aggregated by every rank that overlaps it.
//
// The node-owner scheme removes both by construction:
//   - every node has ONE owner rank (largest geometric overlap), so its O2I runs exactly once;
//   - the owner<->owner stencil is +-1 in NODE space, which is always ONE hop in OWNER space
//     regardless of h_l versus subdomain width, so the hop count never grows.
// It pays for that with two extra communication stages (partials up to owners, incoming back
// down to particle ranks) and with a load balance that is only as good as the node-to-rank
// assignment -- which at a coarse level with more ranks than nodes is very bad indeed.
//
// This benchmark measures which side wins, per level, and does NOT assume it.
//
// WHY IT DRIVES THE REAL BACKENDS. The halo and whole-grid numbers here come from
// RbdmkHaloExchange / RbdmkAllreduceExchange themselves, not from a model of them. A
// hand-written stand-in for the incumbent is how a prototype talks itself into a win; the
// incumbent's own packing, count handshake and staging are all in the measured time.
//
// CORRECTNESS FIRST. All three schemes are gated against a serial reference before any timing
// is reported (-check, on by default), with two RED controls (-red p1 / -red p2) that must make
// the node-owner scheme fail. A communication benchmark whose communication could be deleted
// without changing the answer measures nothing, and this project has shipped exactly that
// mistake before.
//
// SCOPE, as specified: uniform density, fixed orthorhombic geometry, static ownership. No
// adaptive trees, no dynamic load balancing, no inhomogeneous systems. Atoms are not simulated
// at all -- the partial that rank r contributes to node A is f(A) * (overlap volume of r with
// A)/(volume of A), which is what uniform density means and which makes the serial reference
// exactly f(A). The phase twist is set to the identity (see `tw` below) so that all three
// schemes compute the same plain periodic sum; the twist is local arithmetic of identical cost
// in all three and its omission does not favour any of them.
//
// Usage:
//   mpirun -n NP ./bench_nodeowner [-nroot 4] [-nlev 3] [-w 40[,730,...]] [-steps 20]
//                                  [-grid px,py,pz] [-nocheck] [-red p1|p2|p3|halo]
//                                  [-cap MB] [-csv] [-p2 axis|direct]
//
// Both P2 patterns are measured by default and appear as separate rows, `nodeowner` (3-pass
// axis aggregation) and `no-direct` (the 26-partner stencil).

#include "rbdmk_comm.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <string>
#include <unordered_map>
#include <vector>

using namespace LAMMPS_NS;

namespace {

int me = 0, nprocs = 1;
int failures = 0;

/* ======================================================================================
   Configuration
   ====================================================================================== */

struct Cfg {
  int nroot = 4;              // interior nodes per axis at level 0
  int nlev = 3;               // levels lmin..nlev-1, interior dims nroot<<l
  int lmin = 0;               // first level to measure. Levels differ by ~an order of magnitude
                              // in cost, so one step count cannot serve them all: at level 0 a
                              // 20-step run is dominated by jitter (the run-to-run spread is
                              // larger than the difference between schemes), while at level 2 a
                              // 400-step run takes minutes. The sweep runs each level on its own.
  std::vector<int> widths;    // coefficient widths (complex modes per node)
  int steps = 20;
  int pg[3] = {0, 0, 0};      // 0,0,0 = auto-factor
  bool check = true;
  bool csv = false;
  int red = 0;                // 0 none, 1 skip P1, 2 skip P2, 3 skip P3, 4 skip halo exchange
  double capMB = 128.0;       // per-rank buffer cap above which a scheme is reported infeasible
  const char* label = "";
  int curW = 0;               // width currently being measured, for the CSV row
  int p2mode = 0;             // 0 both, 1 axis only, 2 direct only
};

/* ======================================================================================
   Deterministic synthetic coefficients

   f(A,m) is the COMPLETE coefficient node A would have in a serial run. Every rank can
   evaluate it, which is what makes the serial reference free.
   ====================================================================================== */

inline uint64_t splitmix(uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
inline double fval(long node, int j) {
  return (double) (splitmix((uint64_t) node * 0x100000001b3ULL + (uint64_t) j) >> 11) *
             (2.0 / 9007199254740992.0) -
         1.0;
}

/* ======================================================================================
   Geometry: uniform brick decomposition + per-axis node ownership

   Both the node grid and the process grid are axis-aligned products, and the overlap VOLUME
   of a node with a subdomain is the product of its three per-axis overlaps. Maximising a
   product of independent non-negative factors is maximising each factor, so the
   largest-overlap owner is the product of the per-axis largest-overlap owners. That is why
   ownership is computed one axis at a time here and never as a 3D search: it is not an
   approximation, it is the same answer for a lot less work, and it makes ties resolvable by
   "smallest rank index on each axis" -- deterministic and identical on every rank without
   communicating.
   ====================================================================================== */

struct Axis {
  int np = 1;                            // ranks along this axis
  std::vector<double> cut;               // np+1 cut coordinates
  std::vector<int> owner;                // per node index -> rank coordinate on this axis
  std::vector<std::vector<int>> over;    // per node index -> rank coords with nonzero overlap
  std::vector<std::vector<double>> frac; // matching overlap fractions

  // OWNER BLOCK STRUCTURE, which the 3-pass P2 depends on.
  //
  // owner[] is non-decreasing in the node index: the node interval slides monotonically right,
  // so the rank whose slab it overlaps most cannot move left. Each rank therefore owns a
  // CONTIGUOUS interval of nodes on this axis, and (ownership being a product over axes) each
  // rank's owned node set is a Cartesian box. The owner blocks tile the node grid as a regular
  // m0 x m1 x m2 block grid, which is exactly the structure a textbook 3-pass ghost fill needs.
  //
  // build_axis() CHECKS the monotonicity rather than trusting the argument, because everything
  // below silently produces wrong ghosts if it fails.
  std::vector<int> active;    // ascending rank coords owning >= 1 node; size m
  std::vector<int> pos;       // per node index -> position in `active`
  std::vector<int> blo, bhi;  // per position -> owned node interval, inclusive
  int m() const { return (int) active.size(); }
  int pos_of_rank(int r) const {    // -1 if this rank coord owns nothing on this axis
    for (size_t i = 0; i < active.size(); ++i)
      if (active[i] == r) return (int) i;
    return -1;
  }
};

void build_axis(Axis& A, int npd, double boxL, int N) {
  A.np = npd;
  A.cut.resize(npd + 1);
  for (int i = 0; i <= npd; ++i) A.cut[i] = boxL * (double) i / (double) npd;
  const double h = boxL / (double) N;
  const double eps = 1e-12 * boxL;
  A.owner.assign(N, 0);
  A.over.assign(N, {});
  A.frac.assign(N, {});
  for (int i = 0; i < N; ++i) {
    const double a = i * h, b = (i + 1) * h;
    double best = -1.0;
    int bestr = 0;
    for (int r = 0; r < npd; ++r) {
      const double ov = std::min(b, A.cut[r + 1]) - std::max(a, A.cut[r]);
      if (ov > eps) {
        A.over[i].push_back(r);
        A.frac[i].push_back(ov / h);
      }
      if (ov > best + eps) {    // strict improvement only -> ties keep the SMALLER r
        best = ov;
        bestr = r;
      }
    }
    A.owner[i] = bestr;
  }

  for (int i = 1; i < N; ++i)
    if (A.owner[i] < A.owner[i - 1]) {
      std::fprintf(stderr,
                   "build_axis: owner[] not monotone at node %d (%d after %d). Owned node sets "
                   "are then not contiguous and the 3-pass P2 would fill ghosts wrongly.\n",
                   i, A.owner[i], A.owner[i - 1]);
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  A.active.clear();
  A.pos.assign(N, 0);
  A.blo.clear();
  A.bhi.clear();
  for (int i = 0; i < N; ++i) {
    if (A.active.empty() || A.owner[i] != A.active.back()) {
      A.active.push_back(A.owner[i]);
      A.blo.push_back(i);
      A.bhi.push_back(i);
    } else {
      A.bhi.back() = i;
    }
    A.pos[i] = (int) A.active.size() - 1;
  }
}

// LAMMPS-style balanced factorisation: minimise the surface area of a subdomain.
void factor_grid(int n, int pg[3]) {
  double best = 1e300;
  for (int i = 1; i <= n; ++i) {
    if (n % i) continue;
    const int rest = n / i;
    for (int j = 1; j <= rest; ++j) {
      if (rest % j) continue;
      const int k = rest / j;
      const double s = 1.0 / i * (1.0 / j + 1.0 / k) + 1.0 / (double) j / (double) k;
      if (s < best - 1e-12) {
        best = s;
        pg[0] = i;
        pg[1] = j;
        pg[2] = k;
      }
    }
  }
}

/* ======================================================================================
   Sparse box field over the E-grid, for the halo / whole-grid backends.

   Sparse and not dense because a dense E-grid field at the widths under test is enormous:
   the fine hierarchy's level 2 is 40^3 = 64000 E-boxes, which at 2198 modes is 1.1 GB per
   rank. The production evaluator's compact-slot storage is sparse for the same reason, so
   this also matches what the exchange actually sees.
   ====================================================================================== */

struct SparseField : RbdmkBoxField {
  int p;
  long nbox;
  std::vector<int> slot;    // nbox, -1 if absent
  std::vector<RbdmkWire> v;
  std::vector<long> list;

  SparseField(long nbox_, int p_) : p(p_), nbox(nbox_) { slot.assign((size_t) nbox, -1); }
  void clear() {
    for (long b : list) slot[(size_t) b] = -1;
    list.clear();
    v.clear();
  }
  int nmode() const override { return p; }
  const std::vector<long>& occupied() const override { return list; }
  bool has(long b) const override { return slot[(size_t) b] >= 0; }
  void read(long b, double* out) const override {
    const RbdmkWire* s = &v[(size_t) slot[(size_t) b] * (2 * p)];
    for (int j = 0; j < 2 * p; ++j) out[j] = (double) s[j];
  }
  void add(long b, const double* in) override {
    RbdmkWire* s = ensure(b);
    for (int j = 0; j < 2 * p; ++j) s[j] += (RbdmkWire) in[j];
  }
  void read_wire(long b, RbdmkWire* out) const override {
    const RbdmkWire* s = &v[(size_t) slot[(size_t) b] * (2 * p)];
    std::memcpy(out, s, (size_t) (2 * p) * sizeof(RbdmkWire));
  }
  void add_wire(long b, const RbdmkWire* in) override {
    RbdmkWire* s = ensure(b);
    for (int j = 0; j < 2 * p; ++j) s[j] += in[j];
  }
  void reserve_extra(long n) override { v.reserve(v.size() + (size_t) n * (2 * p)); }
  RbdmkWire* ensure(long b) {
    if (slot[(size_t) b] < 0) {
      slot[(size_t) b] = (int) list.size();
      list.push_back(b);
      v.resize(v.size() + (size_t) (2 * p), (RbdmkWire) 0);
    }
    return &v[(size_t) slot[(size_t) b] * (2 * p)];
  }
};

/* ======================================================================================
   Per-level, per-scheme measurement record
   ====================================================================================== */

struct Stat {
  double owned = 0;      // nodes whose O2I this rank performs
  double v_p1 = 0;       // partial outgoing vectors sent to node owners
  double v_p2 = 0;       // neighbouring outgoing vectors exchanged between owners
  double v_p3 = 0;       // incoming vectors sent to particle ranks
  double bytes_s = 0;    // bytes sent
  double bytes_r = 0;    // bytes received
  double msgs = 0;
  double partners = 0;
  double t_comm = 0;
  double t_comp = 0;
  bool feasible = true;
};

struct Agg {
  double mx = 0, sum = 0, mn = 0;
};
Agg reduce3(double v) {
  Agg a;
  MPI_Allreduce(&v, &a.mx, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(&v, &a.mn, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&v, &a.sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return a;
}

/* ======================================================================================
   The node-owner scheme
   ====================================================================================== */

struct NodeOwner {
  // ---- static schedule, built once per level ----
  int N[3] = {0, 0, 0};
  long nnode = 0;
  int p = 0;

  std::vector<long> owned;                  // ascending
  std::unordered_map<long, int> ownslot;
  std::vector<long> targets;                // nodes this rank's particles occupy, ascending
  std::unordered_map<long, int> tgtslot;
  std::vector<double> myfrac;               // per target: this rank's overlap fraction

  // Each phase: parallel arrays of partner rank and the node/slot list for that partner.
  // Both sides derive the SAME ascending order from the same global geometry, so nothing
  // identifying a node ever goes on the wire -- that is the whole point of a static schedule,
  // and it is where the byte saving against the halo (which ships an int id per box) comes
  // from.
  std::vector<int> p1_dst, p1_src, p2_dst, p2_src, p3_dst, p3_src;
  std::vector<std::vector<int>> p1_sidx;    // target-slot of each node sent
  std::vector<std::vector<int>> p1_ridx;    // owned-slot of each node received
  std::vector<std::vector<int>> p2_sidx;    // owned-slot
  std::vector<std::vector<int>> p2_ridx;    // ghost-slot
  std::vector<std::vector<int>> p3_sidx;    // owned-slot
  std::vector<std::vector<int>> p3_ridx;    // target-slot

  // ---- the owned box, and an index map for the shell around it ----------------------------
  //
  // Coefficients stay in the ORIGINAL compact arrays: Qown over the owned nodes, Qghost over
  // the one-node shell. What is new is `rmap`, which gives the storage slot of every cell of
  // the extended box, so the axis exchange can address faces geometrically without the
  // coefficients themselves having to be laid out that way.
  //
  // A dense (bn+2)^3 region holding the coefficients directly was tried first, because it makes
  // the exchange and the O2I both trivial to write. It cost 1.50x on the O2I -- 178.2 -> 267.6
  // ms at fine level 2, 8 ranks, width 2198, stable to +-0.5 ms over 5 repeats on an idle node.
  // The 27-point working set is 9*bn2 vectors, and at 17584 B per vector widening bn2 from 16
  // to 18 pushes it from 2.53 to 2.85 MB, which is the wrong side of this machine's L2. Keeping
  // the interior compact keeps it on the right side. The mechanism is inferred; the 1.50x is
  // measured, and it is why the layout is what it is.
  int blo[3] = {0, 0, 0}, bhi[3] = {0, 0, 0};    // owned node interval per axis, inclusive
  int bn[3] = {0, 0, 0};                         // bhi - blo + 1
  int rn[3] = {0, 0, 0};                         // bn + 2, extended box dims
  std::vector<int> rmap;    // rn0*rn1*rn2: >=0 owned slot, <0 -(ghost slot + 1)

  long roff(int u0, int u1, int u2) const { return ((long) u0 * rn[1] + u1) * rn[2] + u2; }

  std::vector<long> ghost;    // shell nodes, ascending
  std::unordered_map<long, int> ghostslot;

  // O2I gather: for each owned node, its 27 sources pre-resolved. Recomputing rmap lookups
  // inside the step would put an indirection in front of the only loop that does real work.
  std::vector<int> stencil;   // owned.size()*27, >=0 own slot, <0 -(ghost slot+1)

  // ---- P2 mode B: 3-pass axis aggregation -------------------------------------------------
  // Pass d exchanges the two faces normal to axis d over a cross-section that is already
  // EXTENDED on axes < d and still interior on axes > d. A diagonal ghost therefore arrives by
  // being forwarded, in two or three hops, exactly as in the production halo -- and the total
  // volume is identical to the direct pattern (both deliver precisely the shell, 6n^2+12n+8
  // vectors for an n^3 block), so this trades 26 partners for 6 at no cost in bytes.
  int ax_nbr[3][2] = {{-1, -1}, {-1, -1}, {-1, -1}};    // rank of the -1 / +1 owner neighbour
  bool ax_self[3] = {false, false, false};              // m == 1: the wrap is local
  std::vector<RbdmkWire> ax_s[3][2], ax_r[3][2];

  // ---- per-step buffers ----
  std::vector<RbdmkWire> Qown, Qghost, Iown, Itgt, Qpart;
  std::vector<std::vector<RbdmkWire>> sbuf, rbuf;

  Stat st;

  long idx(int i, int j, int k) const { return ((long) i * N[1] + j) * N[2] + k; }
  void coord(long n, int c[3]) const {
    c[2] = (int) (n % N[2]);
    c[1] = (int) ((n / N[2]) % N[1]);
    c[0] = (int) (n / ((long) N[1] * N[2]));
  }

  void build(const Axis ax[3], const int pg[3], const int loc[3], const int Nd[3], int p_,
             bool axis_p2);
  void step(int red);
  void p2_direct();
  void p2_axis();
  bool use_axis_p2 = true;
};

// rank id from grid coords, matching test_halo.cpp's rank_map convention.
inline int rank_of(const int pg[3], int i, int j, int k) { return (i * pg[1] + j) * pg[2] + k; }

static void exchange_phase(const std::vector<int>& dst, const std::vector<std::vector<int>>& sidx,
                           const std::vector<RbdmkWire>& src, const std::vector<int>& srcr,
                           const std::vector<std::vector<int>>& ridx,
                           std::vector<RbdmkWire>& dstbuf, int p, bool accumulate, int tag,
                           std::vector<std::vector<RbdmkWire>>& sbuf,
                           std::vector<std::vector<RbdmkWire>>& rbuf);

void NodeOwner::build(const Axis ax[3], const int pg[3], const int loc[3], const int Nd[3],
                      int p_, bool axis_p2) {
  p = p_;
  use_axis_p2 = axis_p2;
  for (int d = 0; d < 3; ++d) N[d] = Nd[d];
  nnode = (long) N[0] * N[1] * N[2];

  auto owner_of = [&](int c0, int c1, int c2) {
    return rank_of(pg, ax[0].owner[c0], ax[1].owner[c1], ax[2].owner[c2]);
  };

  // ---- owned nodes ------------------------------------------------------------------
  owned.clear();
  ownslot.clear();
  for (int i = 0; i < N[0]; ++i) {
    if (ax[0].owner[i] != loc[0]) continue;
    for (int j = 0; j < N[1]; ++j) {
      if (ax[1].owner[j] != loc[1]) continue;
      for (int k = 0; k < N[2]; ++k) {
        if (ax[2].owner[k] != loc[2]) continue;
        ownslot[idx(i, j, k)] = (int) owned.size();
        owned.push_back(idx(i, j, k));
      }
    }
  }

  // ---- the owned box, and the region around it ---------------------------------------
  // owned[] was filled i-then-j-then-k over contiguous per-axis intervals, so owned slot w
  // equals ((i-blo0)*bn1 + (j-blo1))*bn2 + (k-blo2) -- row major over the box. Everything
  // below relies on that.
  int mypos[3];
  for (int d = 0; d < 3; ++d) {
    mypos[d] = ax[d].pos_of_rank(loc[d]);
    if (mypos[d] < 0) {    // owns nothing on this axis, therefore no nodes at all
      blo[d] = bhi[d] = 0;
      bn[d] = rn[d] = 0;
    } else {
      blo[d] = ax[d].blo[mypos[d]];
      bhi[d] = ax[d].bhi[mypos[d]];
      bn[d] = bhi[d] - blo[d] + 1;
      rn[d] = bn[d] + 2;
    }
  }
  const bool have = !owned.empty();
  if (have && (long) bn[0] * bn[1] * bn[2] != (long) owned.size()) {
    std::fprintf(stderr, "[%d] owned set is not the Cartesian box %dx%dx%d (%zu nodes)\n", me,
                 bn[0], bn[1], bn[2], owned.size());
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  const size_t W2 = (size_t) (2 * p_);
  // Extended-box coordinate u_d covers node (blo[d] - 1 + u_d) mod N[d], u_d in [0, rn[d]).
  auto unode = [&](int d, int u) { return (blo[d] - 1 + u + N[d]) % N[d]; };

  // ---- target nodes: those this rank's subdomain overlaps ----------------------------
  // Built from the per-axis overlap lists, so the set and the fractions come from one place.
  std::vector<int> ov[3];
  std::vector<double> fr[3];
  for (int d = 0; d < 3; ++d)
    for (int i = 0; i < N[d]; ++i)
      for (size_t s = 0; s < ax[d].over[i].size(); ++s)
        if (ax[d].over[i][s] == loc[d]) {
          ov[d].push_back(i);
          fr[d].push_back(ax[d].frac[i][s]);
        }
  targets.clear();
  tgtslot.clear();
  myfrac.clear();
  for (size_t a = 0; a < ov[0].size(); ++a)
    for (size_t b = 0; b < ov[1].size(); ++b)
      for (size_t c = 0; c < ov[2].size(); ++c) {
        const long n = idx(ov[0][a], ov[1][b], ov[2][c]);
        tgtslot[n] = (int) targets.size();
        targets.push_back(n);
        myfrac.push_back(fr[0][a] * fr[1][b] * fr[2][c]);
      }
  // targets is built in ascending node order because ov[d] is ascending and idx() is
  // row-major with axis 0 outermost -- the ordering the schedules rely on.

  // ---- P1: my partials for nodes I do not own, up to their owners --------------------
  std::unordered_map<int, std::vector<int>> s1;
  for (size_t t = 0; t < targets.size(); ++t) {
    int c[3];
    coord(targets[t], c);
    const int o = owner_of(c[0], c[1], c[2]);
    if (o != me) s1[o].push_back((int) t);
  }
  // ...and the mirror: for each node I own, every OTHER rank overlapping it sends me one.
  std::unordered_map<int, std::vector<int>> r1;
  for (size_t w = 0; w < owned.size(); ++w) {
    int c[3];
    coord(owned[w], c);
    for (int a : ax[0].over[c[0]])
      for (int b : ax[1].over[c[1]])
        for (int cc : ax[2].over[c[2]]) {
          const int r = rank_of(pg, a, b, cc);
          if (r != me) r1[r].push_back((int) w);
        }
  }

  // ---- P2 mode A: owner-to-owner, the direct +-1 node stencil ------------------------
  std::unordered_map<int, std::vector<int>> s2, r2raw;
  if (have) {
    std::vector<std::pair<long, int>> need;    // (node, owner) I must receive
    for (size_t w = 0; w < owned.size(); ++w) {
      int c[3];
      coord(owned[w], c);
      int seen_dst[27];
      int nseen = 0;
      for (int dx = -1; dx <= 1; ++dx)
        for (int dy = -1; dy <= 1; ++dy)
          for (int dz = -1; dz <= 1; ++dz) {
            const int i = (c[0] + dx + N[0]) % N[0];
            const int j = (c[1] + dy + N[1]) % N[1];
            const int k = (c[2] + dz + N[2]) % N[2];
            const int o = owner_of(i, j, k);
            if (o == me) continue;
            // I must SEND my node to o (o's stencil reaches it, by symmetry of the offset set)
            bool dup = false;
            for (int q = 0; q < nseen; ++q)
              if (seen_dst[q] == o) { dup = true; break; }
            if (!dup) seen_dst[nseen++] = o;
            // ...and RECEIVE o's node, which my own stencil reaches
            need.push_back({idx(i, j, k), o});
          }
      for (int q = 0; q < nseen; ++q) s2[seen_dst[q]].push_back((int) w);
    }
    std::sort(need.begin(), need.end());
    need.erase(std::unique(need.begin(), need.end()), need.end());
    // `need` is sorted by node index, so each per-source list is in ascending node order --
    // matching the sender, which walks its ascending `owned`.
    ghost.clear();
    ghostslot.clear();
    for (auto& e : need) {
      ghostslot[e.first] = (int) ghost.size();
      ghost.push_back(e.first);
      r2raw[e.second].push_back((int) ghost.size() - 1);
    }
  }

  // ---- rmap: extended-box cell -> storage slot ---------------------------------------
  // Every cell resolves to owned storage or shell storage, so the axis exchange can pack a
  // face by geometry and the self-wrap case needs no work at all: when my block spans an axis,
  // the cell at u = 0 and the interior cell holding that same node resolve to the SAME owned
  // slot, so there is nothing to copy.
  rmap.assign(have ? (size_t) rn[0] * rn[1] * rn[2] : 0, 0);
  for (int u0 = 0; u0 < rn[0]; ++u0)
    for (int u1 = 0; u1 < rn[1]; ++u1)
      for (int u2 = 0; u2 < rn[2]; ++u2) {
        const long n = idx(unode(0, u0), unode(1, u1), unode(2, u2));
        auto it = ownslot.find(n);
        if (it != ownslot.end())
          rmap[(size_t) roff(u0, u1, u2)] = it->second;
        else
          rmap[(size_t) roff(u0, u1, u2)] = -(ghostslot.at(n) + 1);
      }

  // ---- O2I stencil, resolved once ----------------------------------------------------
  stencil.assign(owned.size() * 27, 0);
  for (int i = 0; i < bn[0]; ++i)
    for (int j = 0; j < bn[1]; ++j)
      for (int k = 0; k < bn[2]; ++k) {
        const size_t w = ((size_t) i * bn[1] + j) * bn[2] + k;
        int q = 0;
        for (int dx = -1; dx <= 1; ++dx)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dz = -1; dz <= 1; ++dz, ++q)
              stencil[w * 27 + q] = rmap[(size_t) roff(i + 1 + dx, j + 1 + dy, k + 1 + dz)];
      }

  // ---- P2 mode B: 3-pass axis aggregation over the owner block grid ------------------
  for (int d = 0; d < 3; ++d) {
    ax_nbr[d][0] = ax_nbr[d][1] = -1;
    ax_self[d] = false;
    if (!have) continue;
    const int m = ax[d].m();
    if (m == 1) {
      ax_self[d] = true;    // my block spans the axis: the wrap is a local copy
      continue;
    }
    int q[3] = {mypos[0], mypos[1], mypos[2]};
    for (int dir = 0; dir < 2; ++dir) {
      q[d] = (mypos[d] + (dir == 0 ? -1 : 1) + m) % m;
      ax_nbr[d][dir] = rank_of(pg, ax[0].active[q[0]], ax[1].active[q[1]], ax[2].active[q[2]]);
    }
    q[d] = mypos[d];
  }

  // ---- P3: incoming vectors back down to every rank overlapping the node -------------
  std::unordered_map<int, std::vector<int>> s3, r3;
  for (size_t w = 0; w < owned.size(); ++w) {
    int c[3];
    coord(owned[w], c);
    for (int a : ax[0].over[c[0]])
      for (int b : ax[1].over[c[1]])
        for (int cc : ax[2].over[c[2]]) {
          const int r = rank_of(pg, a, b, cc);
          if (r != me) s3[r].push_back((int) w);
        }
  }
  for (size_t t = 0; t < targets.size(); ++t) {
    int c[3];
    coord(targets[t], c);
    const int o = owner_of(c[0], c[1], c[2]);
    if (o != me) r3[o].push_back((int) t);
  }

  auto flatten = [](std::unordered_map<int, std::vector<int>>& m, std::vector<int>& ranks,
                    std::vector<std::vector<int>>& lists) {
    ranks.clear();
    lists.clear();
    std::vector<int> keys;
    for (auto& kv : m) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    for (int k : keys) {
      ranks.push_back(k);
      lists.push_back(std::move(m[k]));
    }
  };
  flatten(s1, p1_dst, p1_sidx);
  flatten(r1, p1_src, p1_ridx);
  flatten(s2, p2_dst, p2_sidx);
  flatten(r2raw, p2_src, p2_ridx);
  flatten(s3, p3_dst, p3_sidx);
  flatten(r3, p3_src, p3_ridx);

  // ---- buffers ----------------------------------------------------------------------
  Qown.assign(owned.size() * W2, 0);
  Qghost.assign(ghost.size() * W2, 0);
  Iown.assign(owned.size() * W2, 0);
  Itgt.assign(targets.size() * W2, 0);
  Qpart.assign(targets.size() * W2, 0);
  // Axis-pass face buffers. Pass d moves a cross-section that is EXTENDED on axes < d and
  // interior on axes > d, which is what forwards a diagonal ghost in two or three hops.
  for (int d = 0; d < 3; ++d) {
    size_t face = 1;
    for (int e = 0; e < 3; ++e)
      if (e != d) face *= (size_t) (e < d ? rn[e] : bn[e]);
    for (int dir = 0; dir < 2; ++dir) {
      ax_s[d][dir].assign(have && !ax_self[d] ? face * W2 : 0, 0);
      ax_r[d][dir].assign(have && !ax_self[d] ? face * W2 : 0, 0);
    }
  }

  // ---- static counts ----------------------------------------------------------------
  st = Stat();
  st.owned = (double) owned.size();
  for (auto& v : p1_sidx) st.v_p1 += (double) v.size();
  for (auto& v : p3_sidx) st.v_p3 += (double) v.size();
  double vr2 = 0;
  if (use_axis_p2) {
    for (int d = 0; d < 3; ++d)
      if (have && !ax_self[d]) {
        const size_t face = ax_s[d][0].size() / W2;
        st.v_p2 += 2.0 * (double) face;
        vr2 += 2.0 * (double) face;
      }
  } else {
    for (auto& v : p2_sidx) st.v_p2 += (double) v.size();
    for (auto& v : p2_ridx) vr2 += (double) v.size();
  }
  const double vb = (double) W2 * sizeof(RbdmkWire);
  st.bytes_s = (st.v_p1 + st.v_p2 + st.v_p3) * vb;
  double vr = vr2;
  for (auto& v : p1_ridx) vr += (double) v.size();
  for (auto& v : p3_ridx) vr += (double) v.size();
  st.bytes_r = vr * vb;

  std::vector<int> all;
  all.insert(all.end(), p1_dst.begin(), p1_dst.end());
  all.insert(all.end(), p3_dst.begin(), p3_dst.end());
  int m2 = 0;
  if (use_axis_p2) {
    for (int d = 0; d < 3; ++d)
      if (have && !ax_self[d])
        for (int dir = 0; dir < 2; ++dir) {
          ++m2;
          all.push_back(ax_nbr[d][dir]);
        }
  } else {
    m2 = (int) p2_dst.size();
    all.insert(all.end(), p2_dst.begin(), p2_dst.end());
  }
  st.msgs = (double) (p1_dst.size() + m2 + p3_dst.size());
  std::sort(all.begin(), all.end());
  all.erase(std::unique(all.begin(), all.end()), all.end());
  st.partners = (double) all.size();
}

/* --------------------------------------------------------------------------------------
   P2 mode A: direct 26-partner stencil.
   ----------------------------------------------------------------------------------- */
void NodeOwner::p2_direct() {
  exchange_phase(p2_dst, p2_sidx, Qown, p2_src, p2_ridx, Qghost, p, false, 0x72, sbuf, rbuf);
}

/* --------------------------------------------------------------------------------------
   P2 mode B: 3-pass axis aggregation over the owner block grid.

   Pass d sends the two faces normal to d and receives the two ghost layers, over a
   cross-section already extended on axes < d. Sender and receiver are neighbours along d
   ONLY, so they share owner coordinates on the other two axes and therefore the same block
   extents there: the slabs line up element for element and no index goes on the wire.

   Sizes are static, so unlike the production halo there is no count handshake -- which is
   half of that exchange's messages at coarse levels.
   ----------------------------------------------------------------------------------- */
void NodeOwner::p2_axis() {
  if (owned.empty()) return;
  const size_t W2 = (size_t) (2 * p);

  for (int d = 0; d < 3; ++d) {
    // Cross-section: extended on axes already done, interior on axes not yet done.
    int lo[3], hi[3];
    for (int e = 0; e < 3; ++e) {
      if (e == d) continue;
      lo[e] = e < d ? 0 : 1;
      hi[e] = e < d ? rn[e] - 1 : bn[e];
    }
    // Layer index helper: walk the cross-section in a fixed row-major order on both sides,
    // resolving each cell through rmap to wherever its coefficients actually live.
    auto walk = [&](int ud, RbdmkWire* buf, bool pack) {
      size_t q = 0;
      int u[3];
      u[d] = ud;
      const int e0 = d == 0 ? 1 : 0, e1 = d == 2 ? 1 : 2;
      for (u[e0] = lo[e0]; u[e0] <= hi[e0]; ++u[e0])
        for (u[e1] = lo[e1]; u[e1] <= hi[e1]; ++u[e1], ++q) {
          const int s = rmap[(size_t) roff(u[0], u[1], u[2])];
          RbdmkWire* r = s >= 0 ? &Qown[(size_t) s * W2] : &Qghost[(size_t) (-s - 1) * W2];
          if (pack)
            std::memcpy(buf + q * W2, r, W2 * sizeof(RbdmkWire));
          else
            std::memcpy(r, buf + q * W2, W2 * sizeof(RbdmkWire));
        }
    };

    // My block spans this axis: its two ghost layers ARE its own opposite interior layers, and
    // rmap already resolves both to the same owned slots. Nothing to send, nothing to copy.
    if (ax_self[d]) continue;

    MPI_Request req[4];
    int nreq = 0;
    // Recv the low ghost from the -d neighbour (it sends its HIGH face, tag 1) and the high
    // ghost from the +d neighbour (its LOW face, tag 0).
    MPI_Irecv(ax_r[d][0].data(), (int) ax_r[d][0].size(), RBDMK_MPI_WIRE, ax_nbr[d][0],
              0x7200 + d * 4 + 1, MPI_COMM_WORLD, &req[nreq++]);
    MPI_Irecv(ax_r[d][1].data(), (int) ax_r[d][1].size(), RBDMK_MPI_WIRE, ax_nbr[d][1],
              0x7200 + d * 4 + 0, MPI_COMM_WORLD, &req[nreq++]);
    walk(1, ax_s[d][0].data(), true);          // my low face -> -d neighbour
    walk(bn[d], ax_s[d][1].data(), true);      // my high face -> +d neighbour
    MPI_Isend(ax_s[d][0].data(), (int) ax_s[d][0].size(), RBDMK_MPI_WIRE, ax_nbr[d][0],
              0x7200 + d * 4 + 0, MPI_COMM_WORLD, &req[nreq++]);
    MPI_Isend(ax_s[d][1].data(), (int) ax_s[d][1].size(), RBDMK_MPI_WIRE, ax_nbr[d][1],
              0x7200 + d * 4 + 1, MPI_COMM_WORLD, &req[nreq++]);
    MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
    walk(0, ax_r[d][0].data(), false);
    walk(rn[d] - 1, ax_r[d][1].data(), false);
  }
}

// One phase of the schedule: pack, exchange, unpack. Payload only -- no ids, no counts, both
// sides already agree on what is in the message and in what order.
static void exchange_phase(const std::vector<int>& dst, const std::vector<std::vector<int>>& sidx,
                           const std::vector<RbdmkWire>& src, const std::vector<int>& srcr,
                           const std::vector<std::vector<int>>& ridx,
                           std::vector<RbdmkWire>& dstbuf, int p, bool accumulate, int tag,
                           std::vector<std::vector<RbdmkWire>>& sbuf,
                           std::vector<std::vector<RbdmkWire>>& rbuf) {
  const size_t W2 = (size_t) (2 * p);
  sbuf.resize(dst.size());
  rbuf.resize(srcr.size());
  std::vector<MPI_Request> req;
  req.reserve(dst.size() + srcr.size());
  for (size_t i = 0; i < srcr.size(); ++i) {
    rbuf[i].resize(ridx[i].size() * W2);
    MPI_Request r;
    MPI_Irecv(rbuf[i].data(), (int) rbuf[i].size(), RBDMK_MPI_WIRE, srcr[i], tag, MPI_COMM_WORLD,
              &r);
    req.push_back(r);
  }
  for (size_t i = 0; i < dst.size(); ++i) {
    sbuf[i].resize(sidx[i].size() * W2);
    for (size_t j = 0; j < sidx[i].size(); ++j)
      std::memcpy(&sbuf[i][j * W2], &src[(size_t) sidx[i][j] * W2], W2 * sizeof(RbdmkWire));
    MPI_Request r;
    MPI_Isend(sbuf[i].data(), (int) sbuf[i].size(), RBDMK_MPI_WIRE, dst[i], tag, MPI_COMM_WORLD,
              &r);
    req.push_back(r);
  }
  if (!req.empty()) MPI_Waitall((int) req.size(), req.data(), MPI_STATUSES_IGNORE);
  for (size_t i = 0; i < srcr.size(); ++i)
    for (size_t j = 0; j < ridx[i].size(); ++j) {
      RbdmkWire* d = &dstbuf[(size_t) ridx[i][j] * W2];
      const RbdmkWire* s = &rbuf[i][j * W2];
      if (accumulate)
        for (size_t q = 0; q < W2; ++q) d[q] += s[q];
      else
        std::memcpy(d, s, W2 * sizeof(RbdmkWire));
    }
}

void NodeOwner::step(int red) {
  const size_t W2 = (size_t) (2 * p);
  double t0;

  // --- partial outgoing generation (this is the particle-to-node accumulation) ---------
  t0 = MPI_Wtime();
  std::fill(Qown.begin(), Qown.end(), (RbdmkWire) 0);
  for (size_t t = 0; t < targets.size(); ++t) {
    RbdmkWire* d = &Qpart[t * W2];
    const double fr = myfrac[t];
    for (size_t j = 0; j < W2; ++j) d[j] = (RbdmkWire) (fval(targets[t], (int) j) * fr);
  }
  for (size_t t = 0; t < targets.size(); ++t) {
    auto it = ownslot.find(targets[t]);
    if (it == ownslot.end()) continue;
    RbdmkWire* d = &Qown[(size_t) it->second * W2];
    const RbdmkWire* s = &Qpart[t * W2];
    for (size_t j = 0; j < W2; ++j) d[j] += s[j];
  }
  st.t_comp += MPI_Wtime() - t0;

  // --- P1: partials to node owners -----------------------------------------------------
  MPI_Barrier(MPI_COMM_WORLD);
  t0 = MPI_Wtime();
  if (red != 1)
    exchange_phase(p1_dst, p1_sidx, Qpart, p1_src, p1_ridx, Qown, p, true, 0x71, sbuf, rbuf);
  st.t_comm += MPI_Wtime() - t0;

  // --- P2: complete outgoing between neighbouring node owners --------------------------
  MPI_Barrier(MPI_COMM_WORLD);
  t0 = MPI_Wtime();
  if (red != 2) {
    if (use_axis_p2)
      p2_axis();
    else
      p2_direct();
  }
  st.t_comm += MPI_Wtime() - t0;

  // --- O2I: exactly once per node, by its owner ----------------------------------------
  t0 = MPI_Wtime();
  for (size_t w = 0; w < owned.size(); ++w) {
    RbdmkWire* d = &Iown[w * W2];
    std::fill(d, d + W2, (RbdmkWire) 0);
    for (int q = 0; q < 27; ++q) {
      const int s = stencil[w * 27 + q];
      const RbdmkWire* src =
          s >= 0 ? &Qown[(size_t) s * W2] : &Qghost[(size_t) (-s - 1) * W2];
      for (size_t j = 0; j < W2; ++j) d[j] += src[j];
    }
  }
  st.t_comp += MPI_Wtime() - t0;

  // --- P3: incoming delivery to particle ranks -----------------------------------------
  MPI_Barrier(MPI_COMM_WORLD);
  t0 = MPI_Wtime();
  if (red != 3)
    exchange_phase(p3_dst, p3_sidx, Iown, p3_src, p3_ridx, Itgt, p, false, 0x73, sbuf, rbuf);
  st.t_comm += MPI_Wtime() - t0;
  // Locally owned targets need no message.
  t0 = MPI_Wtime();
  for (size_t t = 0; t < targets.size(); ++t) {
    auto it = ownslot.find(targets[t]);
    if (it == ownslot.end()) continue;
    std::memcpy(&Itgt[t * W2], &Iown[(size_t) it->second * W2], W2 * sizeof(RbdmkWire));
  }
  st.t_comp += MPI_Wtime() - t0;
}

/* ======================================================================================
   Serial reference: I(A) = sum over the 27 periodic neighbours of f
   ====================================================================================== */

double check_against_reference(const char* scheme, const std::vector<long>& tg,
                               const std::vector<RbdmkWire>& I, int p, const int N[3],
                               int nshow) {
  const size_t W2 = (size_t) (2 * p);
  double worst = 0.0;
  int shown = 0;
  std::vector<double> ref(W2);
  for (size_t t = 0; t < tg.size(); ++t) {
    const long n = tg[t];
    const int cz = (int) (n % N[2]);
    const int cy = (int) ((n / N[2]) % N[1]);
    const int cx = (int) (n / ((long) N[1] * N[2]));
    std::fill(ref.begin(), ref.end(), 0.0);
    for (int dx = -1; dx <= 1; ++dx)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dz = -1; dz <= 1; ++dz) {
          const long m = ((long) ((cx + dx + N[0]) % N[0]) * N[1] + (cy + dy + N[1]) % N[1]) *
                             N[2] +
                         (cz + dz + N[2]) % N[2];
          for (size_t j = 0; j < W2; ++j) ref[j] += fval(m, (int) j);
        }
    for (size_t j = 0; j < W2; ++j) {
      const double e = std::fabs((double) I[t * W2 + j] - ref[j]);
      if (e > worst) worst = e;
      if (e > 1e-3 && shown < nshow) {
        std::printf("[%d] %s node %ld mode %zu: got %.9g want %.9g\n", me, scheme, n, j,
                    (double) I[t * W2 + j], ref[j]);
        ++shown;
      }
    }
  }
  double g = 0;
  MPI_Allreduce(&worst, &g, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return g;
}

/* ======================================================================================
   Halo / whole-grid path, driven through the PRODUCTION backends
   ====================================================================================== */

struct BoxPath {
  RbdmkTree T;
  RbdmkNear NR;
  RbdmkHaloExchange halo;
  RbdmkAllreduceExchange allred;
  std::vector<std::complex<float>> tw;    // identity twist, see file header

  // Per level: this rank's interior E-box range, and its targets.
  int tlo[3][8], thi[3][8];
};

// Runs one step of the E-grid path with the given backend and returns the O2I result at this
// rank's target boxes, in ascending INTERIOR node order so it can go straight into the same
// reference check as the node-owner scheme.
void box_step(BoxPath& B, int l, int p, RbdmkBoxExchange& xchg, const double sublo[3],
              const double subhi[3], const Axis ax[3], const int loc[3], SparseField& f,
              std::vector<long>& tg, std::vector<RbdmkWire>& Iout, Stat& st, bool do_exchange) {
  const size_t W2 = (size_t) (2 * p);
  const int off = 1 << l;                      // interior boxes start here on the E-grid
  const int Nl[3] = {B.T.nroot[0] << l, B.T.nroot[1] << l, B.T.nroot[2] << l};
  const int Ed[3] = {B.T.level_dims(l, 0), B.T.level_dims(l, 1), B.T.level_dims(l, 2)};
  auto eid = [&](int i, int j, int k) { return ((long) i * Ed[1] + j) * Ed[2] + k; };

  double t0 = MPI_Wtime();
  f.clear();

  // Interior boxes this rank overlaps, with its overlap fraction: the same partials the
  // node-owner scheme generates, so the two schemes are summing identical numbers.
  std::vector<int> ov[3];
  std::vector<double> fr[3];
  for (int d = 0; d < 3; ++d)
    for (int i = 0; i < Nl[d]; ++i)
      for (size_t s = 0; s < ax[d].over[i].size(); ++s)
        if (ax[d].over[i][s] == loc[d]) {
          ov[d].push_back(i);
          fr[d].push_back(ax[d].frac[i][s]);
        }
  std::vector<double> tmp(W2);
  tg.clear();
  for (size_t a = 0; a < ov[0].size(); ++a)
    for (size_t b = 0; b < ov[1].size(); ++b)
      for (size_t c = 0; c < ov[2].size(); ++c) {
        const long nn =
            ((long) ov[0][a] * Nl[1] + ov[1][b]) * Nl[2] + ov[2][c];
        tg.push_back(nn);
        const double q = fr[0][a] * fr[1][b] * fr[2][c];
        for (size_t j = 0; j < W2; ++j) tmp[j] = fval(nn, (int) j) * q;
        f.add(eid(ov[0][a] + off, ov[1][b] + off, ov[2][c] + off), tmp.data());
      }
  st.t_comp += MPI_Wtime() - t0;

  MPI_Barrier(MPI_COMM_WORLD);
  t0 = MPI_Wtime();
  if (do_exchange) xchg.sum_partials(l, f);
  st.t_comm += MPI_Wtime() - t0;

  // Pad fill + O2I: both local, both replicated across every rank overlapping a box.
  t0 = MPI_Wtime();
  int rlo[3], rhi[3];
  for (int d = 0; d < 3; ++d) {
    rlo[d] = off + ov[d].front() - 1;
    rhi[d] = off + ov[d].back() + 1;
    if (rlo[d] < 0) rlo[d] = 0;
    if (rhi[d] > Ed[d] - 1) rhi[d] = Ed[d] - 1;
  }
  B.NR.pad_by_twist_field(B.T, l, p, B.tw, f, rlo, rhi);

  Iout.assign(tg.size() * W2, 0);
  std::vector<RbdmkWire> acc(W2);
  size_t t = 0;
  for (size_t a = 0; a < ov[0].size(); ++a)
    for (size_t b = 0; b < ov[1].size(); ++b)
      for (size_t c = 0; c < ov[2].size(); ++c, ++t) {
        std::fill(acc.begin(), acc.end(), (RbdmkWire) 0);
        for (int dx = -1; dx <= 1; ++dx)
          for (int dy = -1; dy <= 1; ++dy)
            for (int dz = -1; dz <= 1; ++dz) {
              const long e = eid(ov[0][a] + off + dx, ov[1][b] + off + dy, ov[2][c] + off + dz);
              if (!f.has(e)) continue;
              const RbdmkWire* s = &f.v[(size_t) f.slot[(size_t) e] * W2];
              for (size_t j = 0; j < W2; ++j) acc[j] += s[j];
            }
        std::memcpy(&Iout[t * W2], acc.data(), W2 * sizeof(RbdmkWire));
      }
  st.t_comp += MPI_Wtime() - t0;
  st.owned = (double) tg.size();    // boxes whose O2I THIS rank performed
}

/* ======================================================================================
   Ping-pong calibration of the alpha/beta model
   ====================================================================================== */

void calibrate(double& alpha, double& beta) {
  const int reps = 200;
  std::vector<char> buf(1 << 20);
  alpha = beta = 0;
  if (nprocs >= 2) {
    double t_small = 0, t_big = 0;
    for (int pass = 0; pass < 2; ++pass) {
      const int n = pass ? (1 << 20) : 8;
      MPI_Barrier(MPI_COMM_WORLD);
      const double t0 = MPI_Wtime();
      if (me == 0)
        for (int i = 0; i < reps; ++i) {
          MPI_Send(buf.data(), n, MPI_CHAR, 1, 9, MPI_COMM_WORLD);
          MPI_Recv(buf.data(), n, MPI_CHAR, 1, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
      else if (me == 1)
        for (int i = 0; i < reps; ++i) {
          MPI_Recv(buf.data(), n, MPI_CHAR, 0, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
          MPI_Send(buf.data(), n, MPI_CHAR, 0, 9, MPI_COMM_WORLD);
        }
      const double dt = (MPI_Wtime() - t0) / (2.0 * reps);
      (pass ? t_big : t_small) = dt;
      MPI_Barrier(MPI_COMM_WORLD);
    }
    alpha = t_small;
    beta = (1 << 20) / std::max(t_big - t_small, 1e-12);
  }
  MPI_Bcast(&alpha, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Bcast(&beta, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
}

/* ======================================================================================
   Driver
   ====================================================================================== */

void emit(const Cfg& cfg, int l, const char* scheme, const Stat& s, double alpha, double beta,
          int steps) {
  const Agg own = reduce3(s.owned);
  const Agg bys = reduce3(s.bytes_s);
  const Agg byr = reduce3(s.bytes_r);
  const Agg msg = reduce3(s.msgs);
  const Agg par = reduce3(s.partners);
  const Agg v1 = reduce3(s.v_p1), v2 = reduce3(s.v_p2), v3 = reduce3(s.v_p3);
  const Agg tc = reduce3(s.t_comm / steps);
  const Agg tk = reduce3(s.t_comp / steps);
  // The model is evaluated on the MAX rank, since that is what sets the step time.
  const double t_est = msg.mx * alpha + bys.mx / beta;
  double tstep = 0, tsum = (s.t_comm + s.t_comp) / steps;
  MPI_Allreduce(&tsum, &tstep, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (me) return;
  if (cfg.csv)
    std::printf("CSV,%s,%d,%d,%d,%d,%d,%s,%.0f,%.0f,%.1f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,%.0f,"
                "%.0f,%.6e,%.6e,%.6e,%.6e\n",
                cfg.label, cfg.nroot, cfg.curW, nprocs, l, steps, scheme,
                own.mx, own.mn, own.sum / nprocs, v1.mx, v2.mx, v3.mx, bys.mx, bys.sum / nprocs,
                byr.mx, msg.mx, par.mx, tc.mx, tk.mx, tstep, t_est);
  else
    std::printf(
        "  %-10s L%d | own %5.0f/%5.0f/%7.1f | vec %6.0f %6.0f %6.0f | MB s%7.2f/%7.2f r%7.2f | "
        "msg %4.0f prt %3.0f | comm %8.3f ms | comp %8.3f ms | step %8.3f ms | est %8.3f ms\n",
        scheme, l, own.mx, own.mn, own.sum / nprocs, v1.mx, v2.mx, v3.mx, bys.mx / 1048576.0,
        bys.sum / nprocs / 1048576.0, byr.mx / 1048576.0, msg.mx, par.mx, tc.mx * 1e3,
        tk.mx * 1e3, tstep * 1e3, t_est * 1e3);
}

}    // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  Cfg cfg;
  cfg.widths = {40};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return argv[++i]; };
    if (a == "-nroot") cfg.nroot = atoi(next());
    else if (a == "-nlev") cfg.nlev = atoi(next());
    else if (a == "-lmin") cfg.lmin = atoi(next());
    else if (a == "-steps") cfg.steps = atoi(next());
    else if (a == "-nocheck") cfg.check = false;
    else if (a == "-csv") cfg.csv = true;
    else if (a == "-cap") cfg.capMB = atof(next());
    else if (a == "-label") cfg.label = next();
    else if (a == "-p2") {
      const std::string m = next();
      cfg.p2mode = m == "axis" ? 1 : m == "direct" ? 2 : 0;
    } else if (a == "-red") {
      const std::string r = next();
      cfg.red = r == "p1" ? 1 : r == "p2" ? 2 : r == "p3" ? 3 : r == "halo" ? 4 : 0;
    } else if (a == "-grid") {
      sscanf(next(), "%d,%d,%d", &cfg.pg[0], &cfg.pg[1], &cfg.pg[2]);
    } else if (a == "-w") {
      cfg.widths.clear();
      char* s = strdup(next());
      for (char* t = strtok(s, ","); t; t = strtok(nullptr, ",")) cfg.widths.push_back(atoi(t));
      free(s);
    }
  }
  if (cfg.pg[0] * cfg.pg[1] * cfg.pg[2] != nprocs) factor_grid(nprocs, cfg.pg);

  int loc[3];
  loc[2] = me % cfg.pg[2];
  loc[1] = (me / cfg.pg[2]) % cfg.pg[1];
  loc[0] = me / (cfg.pg[2] * cfg.pg[1]);

  double alpha, beta;
  calibrate(alpha, beta);

  // Geometry. rc = 1 so the box is nroot units; only ratios matter here.
  const double rc = 1.0, boxL = cfg.nroot * rc;
  BoxPath B;
  for (int d = 0; d < 3; ++d) {
    B.T.box[d] = boxL;
    B.T.nroot[d] = cfg.nroot;
  }
  B.T.rc = rc;
  B.T.L = cfg.nlev - 1;
  B.T.hL = rc * std::pow(0.5, B.T.L);
  for (int d = 0; d < 3; ++d) B.T.leaf_dims[d] = cfg.nroot << B.T.L;

  double sublo[3], subhi[3], ext_min[3];
  for (int d = 0; d < 3; ++d) {
    sublo[d] = boxL * loc[d] / (double) cfg.pg[d];
    subhi[d] = boxL * (loc[d] + 1) / (double) cfg.pg[d];
    ext_min[d] = boxL / cfg.pg[d];
  }
  std::vector<int> rank_map((size_t) cfg.pg[0] * cfg.pg[1] * cfg.pg[2]);
  for (int i = 0; i < cfg.pg[0]; ++i)
    for (int j = 0; j < cfg.pg[1]; ++j)
      for (int k = 0; k < cfg.pg[2]; ++k)
        rank_map[((size_t) i * cfg.pg[1] + j) * cfg.pg[2] + k] = rank_of(cfg.pg, i, j, k);

  // excursion = 0: this is the static, fully-settled configuration the prompt specifies. It is
  // also the setting most favourable to the INCUMBENT (its hop count grows with excursion and
  // the node-owner scheme's does not), so any win reported below is not bought by the geometry.
  B.halo.init(MPI_COMM_WORLD, &B.T, cfg.pg, loc, rank_map.data(), sublo, subhi, ext_min, 0.0);
  B.allred.init(MPI_COMM_WORLD, &B.T);

  if (me == 0 && !cfg.csv) {
    std::printf("\n=== node-owner prototype: nroot=%d levels=%d np=%d grid=%dx%dx%d ===\n",
                cfg.nroot, cfg.nlev, nprocs, cfg.pg[0], cfg.pg[1], cfg.pg[2]);
    std::printf("    wire=%zu B  alpha=%.3f us  beta=%.2f GB/s  steps=%d%s\n",
                sizeof(RbdmkWire), alpha * 1e6, beta / 1e9, cfg.steps,
                cfg.red ? "  [RED CONTROL ACTIVE]" : "");
    std::printf("    interior nodes/level:");
    for (int l = 0; l < cfg.nlev; ++l) std::printf(" %d^3", cfg.nroot << l);
    std::printf("   hops/level (halo, axis0):");
    for (int l = 0; l < cfg.nlev; ++l) std::printf(" %d", B.halo.hops_for_level(l, 0));
    std::printf("\n");
  }

  for (int W : cfg.widths) {
    cfg.curW = W;
    if (me == 0 && !cfg.csv)
      std::printf("\n--- coefficient width %d (%zu B/vector) ---\n", W,
                  (size_t) 2 * W * sizeof(RbdmkWire));
    B.tw.assign((size_t) 27 * W, std::complex<float>(1.0f, 0.0f));

    for (int l = cfg.lmin; l < cfg.nlev; ++l) {
      const int Nl[3] = {cfg.nroot << l, cfg.nroot << l, cfg.nroot << l};
      Axis ax[3];
      for (int d = 0; d < 3; ++d) build_axis(ax[d], cfg.pg[d], boxL, Nl[d]);

      const long nboxE = (long) B.T.level_dims(l, 0) * B.T.level_dims(l, 1) *
                         B.T.level_dims(l, 2);

      // ---- node-owner, both P2 patterns ------------------------------------------------
      // Same schedules, same region storage, same O2I -- only the P2 communication pattern
      // differs, so the two rows are a controlled comparison of that one thing.
      for (int mode = 0; mode < 2; ++mode) {
        const bool axis = mode == 0;
        const char* nm = axis ? "nodeowner" : "no-direct";
        if (cfg.p2mode == 1 && !axis) continue;
        if (cfg.p2mode == 2 && axis) continue;
        NodeOwner NO;
        NO.build(ax, cfg.pg, loc, Nl, W, axis);
        for (int s = 0; s < cfg.steps; ++s) NO.step(cfg.red);
        if (cfg.check) {
          const double err = check_against_reference(nm, NO.targets, NO.Itgt, W, Nl, 3);
          if (me == 0) {
            const bool bad = err > 2e-3;
            if (cfg.red >= 1 && cfg.red <= 3) {
              std::printf("  RED(p%d) L%d %s max err %.3e -- %s\n", cfg.red, l, nm, err,
                          bad ? "FAILS as required" : "*** RED DID NOT FIRE ***");
              if (!bad) ++failures;
            } else if (bad) {
              std::printf("  *** %s L%d FAILED, max err %.3e\n", nm, l, err);
              ++failures;
            }
          }
        }
        emit(cfg, l, nm, NO.st, alpha, beta, cfg.steps);
      }

      // ---- halo (production backend) --------------------------------------------------
      {
        SparseField f(nboxE, W);
        Stat st;
        std::vector<long> tg;
        std::vector<RbdmkWire> Iout;
        for (int s = 0; s < cfg.steps; ++s) {
          box_step(B, l, W, B.halo, sublo, subhi, ax, loc, f, tg, Iout, st, cfg.red != 4);
          st.bytes_s += B.halo.last_bytes();
          st.bytes_r += B.halo.last_bytes_recv();
          st.msgs += B.halo.last_msgs();
          st.partners = B.halo.last_partners();
        }
        st.bytes_s /= cfg.steps;
        st.bytes_r /= cfg.steps;
        st.msgs /= cfg.steps;
        if (cfg.check) {
          const double err = check_against_reference("halo", tg, Iout, W, Nl, 3);
          if (me == 0) {
            const bool bad = err > 2e-3;
            if (cfg.red == 4) {
              std::printf("  RED(halo) L%d max err %.3e -- %s\n", l, err,
                          bad ? "FAILS as required" : "*** RED DID NOT FIRE ***");
              if (!bad) ++failures;
            } else if (bad) {
              std::printf("  *** halo L%d FAILED, max err %.3e\n", l, err);
              ++failures;
            }
          }
        }
        emit(cfg, l, "halo", st, alpha, beta, cfg.steps);
      }

      // ---- whole-grid allreduce -------------------------------------------------------
      {
        const double bufMB = (double) nboxE * 2 * W * sizeof(RbdmkWire) / 1048576.0;
        if (bufMB > cfg.capMB) {
          if (me == 0) {
            if (cfg.csv)
              std::printf("CSV,%s,%d,%d,%d,%d,%d,allreduce-INFEASIBLE,%.0f,0,0,0,0,0,0,0,0,0,0,"
                          "0,0,0,0\n",
                          cfg.label, cfg.nroot, cfg.curW, nprocs, l, cfg.steps, bufMB);
            else
              std::printf("  %-10s L%d | INFEASIBLE: %.0f MB/rank dense buffer (cap %.0f)\n",
                          "allreduce", l, bufMB, cfg.capMB);
          }
        } else {
          SparseField f(nboxE, W);
          Stat st;
          std::vector<long> tg;
          std::vector<RbdmkWire> Iout;
          for (int s = 0; s < cfg.steps; ++s) {
            box_step(B, l, W, B.allred, sublo, subhi, ax, loc, f, tg, Iout, st, true);
            st.bytes_s += B.allred.last_bytes();
            st.bytes_r += B.allred.last_bytes_recv();
            st.msgs += B.allred.last_msgs();
            st.partners = B.allred.last_partners();
          }
          st.bytes_s /= cfg.steps;
          st.bytes_r /= cfg.steps;
          st.msgs /= cfg.steps;
          if (cfg.check) {
            const double err = check_against_reference("allreduce", tg, Iout, W, Nl, 3);
            if (me == 0 && err > 2e-3) {
              std::printf("  *** allreduce L%d FAILED, max err %.3e\n", l, err);
              ++failures;
            }
          }
          emit(cfg, l, "allreduce", st, alpha, beta, cfg.steps);
        }
      }
    }
  }

  int gf = 0;
  MPI_Allreduce(&failures, &gf, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0) std::printf("\n%s (%d failures)\n", gf ? "FAILURES" : "all checks passed", gf);
  MPI_Finalize();
  return gf ? 1 : 0;
}
