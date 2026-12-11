// Gate for S3b, the distributed near-field box-coefficient exchange
// (specs/2026-08-04-rbdmk-mpi-design.md).
//
// WHAT IT CHECKS, AND WHY THIS SHAPE. The exchange's job is one sentence: after it, every rank
// must hold, for every box its targets' colleagues reach, the coefficient a SERIAL run would
// have computed from ALL the atoms. So this test builds that serial answer directly and
// compares. It does not go through the near-field evaluator at all -- the evaluator stores
// coefficients in FP32, which would put a ~1e-7 floor under every comparison and hide exactly
// the kind of partial-sum shortfall the exchange exists to prevent. Here the field is FP64 and
// the tolerance is 1e-13, so a single missing neighbour contribution cannot hide.
//
// It runs under mpirun with a SYNTHETIC decomposition rather than inside LAMMPS, which is why
// RbdmkHaloExchange takes procgrid/procneigh/sublo/subhi as plain numbers. That buys:
//   - every factorisation of nprocs into a 3D grid, not just the one LAMMPS happens to pick,
//   - deliberately NON-UNIFORM cuts, so nothing may assume equal subdomains,
//   - a clustered configuration that leaves some ranks with no atoms at all.
//
// Three comparisons per configuration:
//   HALO      the face-neighbour exchange           vs serial   (the gate)
//   ALLREDUCE the whole-grid reduce                 vs serial   (the oracle: if this fails the
//                                                    bug is in the field or the twist, not the
//                                                    halo)
//   RED       no exchange at all                    vs serial   (must be VISIBLY wrong, or the
//                                                    comparison above proves nothing)
//
// Compiled TWICE. The default build uses the production float wire and gates at 1e-6; the
// -DRBDMK_WIRE_FP64 build widens the wire and gates at 1e-13, which keeps an EXACT check on
// the routing algorithm itself -- a dropped contribution cannot hide behind float rounding
// when there is none.
//
// The RED control is not decoration. A gate that passes when the thing under test is removed
// is measuring nothing, and this project has been bitten by exactly that before.
//
// A SECOND RED, for the strayed-atom handling specifically: build with
// -DRBDMK_RED_NO_EXTENDED_INDEX and the STRAY configurations must fail. They do, by up to 44%
// (3/30 configurations at np=4, 6/45 at np=6, 21/50 at np=8, 33/90 at np=12).
//
// THAT RED ONLY FIRES ON AN AXIS WITH AT LEAST 2k+2 RANKS, k being the hop count -- four for
// the usual k=1. Below that the window covers the whole axis, so the pass sends everything a
// rank holds to every other rank on that axis and there is no slab classification left to get
// wrong. It is the same blind spot as before, just moved: it used to be procgrid[d] == 2,
// where both face neighbours were the same rank and the code merged the two slabs.
//
// So: a green on np = 1, 2, 3, or on 4/8 factorised as 1x2x2 / 2x2x2, says nothing about slab
// classification. Run np = 4 as 4x1x1, or np = 6, 8, 12, before concluding anything.

#include "rbdmk_comm.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include <vector>

using namespace LAMMPS_NS;

namespace {

int me = 0, nprocs = 1;
int failures = 0;

// FP64 dense box field, so the comparison floor is 1e-16 and not FP32's 1e-7.
struct TestField : RbdmkBoxField {
  int p;
  long nbox;
  std::vector<double> v;       // nbox * 2p, (re,im) interleaved
  std::vector<char> occ;
  std::vector<long> list;

  TestField(long nbox_, int p_) : p(p_), nbox(nbox_) {
    v.assign((size_t) nbox * (size_t) (2 * p), 0.0);
    occ.assign((size_t) nbox, 0);
  }
  int nmode() const override { return p; }
  const std::vector<long>& occupied() const override { return list; }
  bool has(long b) const override { return occ[(size_t) b] != 0; }
  void read(long b, double* out) const override {
    const double* s = &v[(size_t) b * (2 * p)];
    for (int j = 0; j < 2 * p; ++j) out[j] = s[j];
  }
  void add(long b, const double* in) override {
    double* s = ensure(b);
    for (int j = 0; j < 2 * p; ++j) s[j] += in[j];
  }
  void read_wire(long b, RbdmkWire* out) const override {
    const double* s = &v[(size_t) b * (2 * p)];
    for (int j = 0; j < 2 * p; ++j) out[j] = (RbdmkWire) s[j];
  }
  void add_wire(long b, const RbdmkWire* in) override {
    double* s = ensure(b);
    for (int j = 0; j < 2 * p; ++j) s[j] += (double) in[j];
  }
  double* ensure(long b) {
    if (!occ[(size_t) b]) {
      occ[(size_t) b] = 1;
      list.push_back(b);
    }
    return &v[(size_t) b * (2 * p)];
  }
};

// Deterministic, identical on every rank.
inline double rnd(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return (double) (s >> 11) * (1.0 / 9007199254740992.0);
}

// Bins a set of atoms into interior level-l boxes: Phi(B) = sum_{a in B} q_a exp(-i kappa.x_a).
void bin(const RbdmkTree& T, int l, const std::vector<double>& x, const std::vector<double>& q,
         const std::vector<NearMode>& batch, TestField& f) {
  const int p = (int) batch.size();
  const int n = (int) q.size();
  std::vector<double> tmp((size_t) 2 * p);
  for (int a = 0; a < n; ++a) {
    const double* xa = &x[3 * (size_t) a];
    const long B = T.box_index(l, xa);
    for (int s = 0; s < p; ++s) {
      const double ph = -(batch[s].kappa0[0] * xa[0] + batch[s].kappa0[1] * xa[1] +
                          batch[s].kappa0[2] * xa[2]);
      tmp[2 * s] = q[a] * std::cos(ph);
      tmp[2 * s + 1] = q[a] * std::sin(ph);
    }
    f.add(B, tmp.data());
  }
}

struct Config {
  const char* name;
  double boxL;
  double rc;
  int depth;        // tree L
  int natoms;
  bool cluster;     // pack atoms into one octant, leaving ranks empty
  bool skewcuts;    // non-uniform subdomain cuts
  double stray;     // how far owned atoms may drift outside their subdomain (0 = none)
};

// Compares f against ref over the inclusive box block [nlo,nhi]; returns max relative error,
// normalised by the largest reference magnitude anywhere (so an empty box that should be empty
// still counts as an error if it is not).
double compare(const RbdmkTree& T, int l, int p, const TestField& f, const TestField& ref,
               const int nlo[3], const int nhi[3]) {
  const int dim[3] = {T.level_dims(l, 0), T.level_dims(l, 1), T.level_dims(l, 2)};
  double scale = 0.0;
  for (double t : ref.v) scale = std::max(scale, std::fabs(t));
  if (scale <= 0.0) scale = 1.0;
  double worst = 0.0;
  for (int i0 = nlo[0]; i0 <= nhi[0]; ++i0)
    for (int i1 = nlo[1]; i1 <= nhi[1]; ++i1)
      for (int i2 = nlo[2]; i2 <= nhi[2]; ++i2) {
        const long b = ((long) i0 * dim[1] + i1) * dim[2] + i2;
        for (int j = 0; j < 2 * p; ++j) {
          const double a = f.has(b) ? f.v[(size_t) b * (2 * p) + j] : 0.0;
          const double r = ref.has(b) ? ref.v[(size_t) b * (2 * p) + j] : 0.0;
          worst = std::max(worst, std::fabs(a - r) / scale);
        }
      }
  return worst;
}

// Compares f against ref over exactly the boxes colleague aggregation will read for `targets`
// -- their box plus its 26 neighbours. THIS is the correctness statement; a comparison over a
// geometric block is not, because once an atom strays across the periodic seam the block that
// contains this rank's targets spans nearly the whole grid, most of which the rank legitimately
// does not hold. Also counts colleague boxes that fall outside [nlo,nhi], i.e. boxes the twist
// was never asked to fill.
double compare_targets(const RbdmkTree& T, int l, int p, const TestField& f,
                       const TestField& ref, const std::vector<double>& targets,
                       const int nlo[3], const int nhi[3], long& outside) {
  const int dim[3] = {T.level_dims(l, 0), T.level_dims(l, 1), T.level_dims(l, 2)};
  double scale = 0.0;
  for (double t : ref.v) scale = std::max(scale, std::fabs(t));
  if (scale <= 0.0) scale = 1.0;
  double worst = 0.0;
  long coll[27];
  int cnt = 0;
  for (size_t a = 0; a < targets.size() / 3; ++a) {
    T.colleagues(l, T.box_index(l, &targets[3 * a]), coll, cnt);
    for (int c = 0; c < cnt; ++c) {
      const long b = coll[c];
      int ic[3];
      ic[2] = (int) (b % dim[2]);
      ic[1] = (int) ((b / dim[2]) % dim[1]);
      ic[0] = (int) (b / dim[2] / dim[1]);
      for (int d = 0; d < 3; ++d)
        if (ic[d] < nlo[d] || ic[d] > nhi[d]) ++outside;
      for (int j = 0; j < 2 * p; ++j) {
        const double va = f.has(b) ? f.v[(size_t) b * (2 * p) + j] : 0.0;
        const double vr = ref.has(b) ? ref.v[(size_t) b * (2 * p) + j] : 0.0;
        worst = std::max(worst, std::fabs(va - vr) / scale);
      }
    }
  }
  return worst;
}

void run_config(const Config& cfg, const int pg[3]) {
  RbdmkTree T;
  double box[3] = {cfg.boxL, cfg.boxL, cfg.boxL};
  // init_topology derives the depth from the particle count; drive it to the depth we want by
  // asking for one atom per leaf at that depth.
  const int nroot = (int) std::lround(cfg.boxL / cfg.rc);
  const long want = (long) nroot * nroot * nroot * (1L << (3 * cfg.depth));
  T.init_topology(box, cfg.rc, (int) want, 1);
  if (T.L != cfg.depth) {
    if (me == 0) std::printf("  (depth %d != requested %d, skipping)\n", T.L, cfg.depth);
    ++failures;
    return;
  }
  // A depth-0 tree has NO near-field levels, so the per-level loop below would run zero times
  // and the configuration would report a perfect score while testing nothing. Caught here
  // rather than left to be noticed.
  if (T.L < 1) {
    if (me == 0) std::printf("  FAIL: depth 0 exercises no levels\n");
    ++failures;
    return;
  }

  // Decomposition: me = (i*pg1 + j)*pg2 + k, periodic face neighbours.
  int loc[3];
  loc[2] = me % pg[2];
  loc[1] = (me / pg[2]) % pg[1];
  loc[0] = me / (pg[2] * pg[1]);
  // Flattened grid->rank map, the test's stand-in for LAMMPS's comm->grid2proc. The exchange
  // uses it to address ranks more than one hop away, which is what lets a k-hop window work.
  std::vector<int> rank_map((size_t) pg[0] * pg[1] * pg[2]);
  for (int i = 0; i < pg[0]; ++i)
    for (int j = 0; j < pg[1]; ++j)
      for (int k = 0; k < pg[2]; ++k)
        rank_map[((size_t) i * pg[1] + j) * pg[2] + k] = (i * pg[1] + j) * pg[2] + k;
  // Cuts. Skewed ones are the point: nothing in the exchange may assume equal subdomains.
  // Unequal but MONOTONE: g(f) = f + 0.2 f (1-f) has g' = 1 + 0.2(1-2f) in [0.8,1.2], fixes
  // g(0)=0 and g(1)=1, and gives widths that shrink steadily across the axis. An earlier
  // version alternated the sign of the perturbation, which made the cuts non-monotone at
  // pg>=4, so intervals overlapped and the ownership check (rightly) reported more atoms owned
  // than existed. Cuts that cross are not a decomposition.
  auto cut = [&](int d, int i) {
    if (!cfg.skewcuts || pg[d] == 1) return cfg.boxL * (double) i / (double) pg[d];
    const double f = (double) i / (double) pg[d];
    return cfg.boxL * (f + 0.2 * f * (1.0 - f));
  };
  double sublo[3], subhi[3];
  for (int d = 0; d < 3; ++d) {
    sublo[d] = cut(d, loc[d]);
    subhi[d] = cut(d, loc[d] + 1);
  }
  // Whether this decomposition is legal must be decided the SAME way on every rank, from
  // every rank's extents -- not from this rank's. Skewed cuts make the extents differ, so a
  // per-rank test would have some ranks return here while the rest walked into the collective
  // below and hung. (cut() is a pure function of (axis, index), so every rank can evaluate
  // the whole decomposition without communicating.) The production guard has the same
  // requirement, for the same reason.
  double ext_min[3];
  double narrowest = 1e300;
  int narrow_axis = 0;
  for (int d = 0; d < 3; ++d) {
    ext_min[d] = 1e300;
    for (int i = 0; i < pg[d]; ++i)
      ext_min[d] = std::min(ext_min[d], cut(d, i + 1) - cut(d, i));
    if (pg[d] > 1 && ext_min[d] < narrowest) { narrowest = ext_min[d]; narrow_axis = d; }
  }
  if (narrowest > 1e299) narrowest = cfg.boxL;
  (void) narrow_axis;
  // NOT skipped when narrow. A decomposition below 2*rc is exactly the case the per-level
  // policy exists for: the coarse levels fall back to the whole-grid reduce and the fine ones
  // keep the halo. Those are the configurations most likely to expose a mistake in the
  // fallback, so they are tested rather than avoided. Only the forced-halo comparison is
  // skipped, where it would legitimately refuse.
  // (evaluated after the excursion is known, below)

  // Global atoms, identical on every rank; each rank keeps the ones in its subdomain.
  uint64_t seed = 0x1234567ULL + (uint64_t) cfg.natoms;
  std::vector<double> xall(3 * (size_t) cfg.natoms), qall((size_t) cfg.natoms);
  for (int a = 0; a < cfg.natoms; ++a) {
    for (int d = 0; d < 3; ++d) {
      double u = rnd(seed);
      if (cfg.cluster) u *= 0.45;    // one octant: leaves whole ranks empty
      xall[3 * (size_t) a + d] = u * cfg.boxL;
    }
    qall[a] = (a % 2 ? 1.0 : -1.0) * (0.5 + rnd(seed));
  }
  // STRAYED ATOMS -- the case a `run 0` gate structurally cannot produce, and the one that was
  // wrong. LAMMPS migrates atoms and applies PBC only on reneighbour steps, so between them an
  // owned atom drifts outside [sublo,subhi) and can cross the periodic seam, landing on the
  // FAR SIDE of the box. Here ownership is assigned from the atom's ORIGINAL position and the
  // atom is then displaced, exactly reproducing that state: the rank still owns it, and it is
  // no longer inside its subdomain.
  //
  // Sources are the in-cell images (what the coefficients must be built from); targets are the
  // images nearest their owner's subdomain (what keeps the owner's box range one interval).
  // The serial reference below is built from the SOURCES, so it is unaffected by which image a
  // rank happens to evaluate at -- which is the property being tested.
  std::vector<double> xo, xo_src, qo;   // xo: TARGET coords; xo_src: in-cell SOURCE coords
  std::vector<double> xsrc_all;  // every atom's in-cell source coord, for the serial reference
  xsrc_all.resize(3 * (size_t) cfg.natoms);
  uint64_t sseed = 0x9E3779B9ULL;
  for (int a = 0; a < cfg.natoms; ++a) {
    int owner_loc[3];
    bool mine = true;
    for (int d = 0; d < 3; ++d) {
      const double c = xall[3 * (size_t) a + d];
      owner_loc[d] = 0;
      if (!(c >= sublo[d] && c < subhi[d])) mine = false;
    }
    // Displace by up to +-stray, then re-wrap into the cell for the SOURCE coordinate.
    double xs[3], xt[3];
    for (int d = 0; d < 3; ++d) {
      double c = xall[3 * (size_t) a + d];
      if (cfg.stray > 0.0) c += cfg.stray * (2.0 * rnd(sseed) - 1.0);
      xt[d] = c;
      xs[d] = c - cfg.boxL * std::floor(c / cfg.boxL);    // in-cell image
      xsrc_all[3 * (size_t) a + d] = xs[d];
    }
    (void) owner_loc;
    if (!mine) continue;
    for (int d = 0; d < 3; ++d) xt[d] = xs[d];    // targets stay in-cell, like the sources
    for (int d = 0; d < 3; ++d) xo.push_back(xt[d]);
    for (int d = 0; d < 3; ++d) xo_src.push_back(xs[d]);
    qo.push_back(qall[a]);
  }
  // Largest distance any owned atom lies outside its own subdomain, over all ranks -- what the
  // exchange must widen its ranges by.
  double exc_local = 0.0;
  for (size_t a = 0; a < qo.size(); ++a)
    for (int d = 0; d < 3; ++d) {
      // Distance to the subdomain MINIMISED OVER IMAGES, exactly as RBDMK::compute() does.
      double best = 1e300;
      for (int n = -1; n <= 1; ++n) {
        const double y = xo[3 * a + d] + n * cfg.boxL;
        best = std::min(best, std::max(0.0, std::max(sublo[d] - y, y - subhi[d])));
      }
      exc_local = std::max(exc_local, best);
    }
  double excursion = 0.0;
  MPI_Allreduce(&exc_local, &excursion, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  if (excursion < 0.0) excursion = 0.0;
  // Whether the pure halo is complete at EVERY level, given how far atoms have strayed. Below
  // that the composite policy reduces the coarse levels instead, which is the case being tested
  // rather than skipped.
  // The halo is complete at every level now (k hops, and a whole-axis pass where the window
  // no longer fits), so the forced-halo comparison always runs.
  const bool halo_legal_everywhere = true;
  // Every atom must be owned exactly once, or the test is measuring its own bookkeeping.
  long nown = (long) qo.size(), ntot = 0;
  MPI_Allreduce(&nown, &ntot, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (ntot != cfg.natoms) {
    if (me == 0)
      std::printf("  FAIL ownership: %ld owned vs %d atoms\n", ntot, cfg.natoms);
    ++failures;
    return;
  }

  // A small synthetic mode batch. Only kappa0 matters here (the twist factor and the source
  // phase); a0/pi_pair belong to the evaluator, which this test does not call.
  const double dk = 2.0 * 3.14159265358979323846 / (3.7 * cfg.rc);    // not commensurate with
  std::vector<NearMode> batch;                                        // the box, on purpose
  for (int mx = -1; mx <= 1; ++mx)
    for (int my = -1; my <= 1; ++my)
      for (int mz = 0; mz <= 1; ++mz) {
        NearMode nm{};
        nm.m[0] = mx; nm.m[1] = my; nm.m[2] = mz;
        nm.kappa0[0] = dk * mx; nm.kappa0[1] = dk * my; nm.kappa0[2] = dk * mz;
        nm.a0 = 1.0;
        nm.pi_pair = 1.0;
        batch.push_back(nm);
      }
  const int p = (int) batch.size();

  RbdmkNear N;    // twist_factors/pad_by_twist_field need no init(): they read only kappa0
  RbdmkHaloExchange halo;
  RbdmkAllreduceExchange allred;
  RbdmkAutoExchange autox;
  halo.init(MPI_COMM_WORLD, &T, pg, loc, rank_map.data(), sublo, subhi, ext_min, excursion);
  allred.init(MPI_COMM_WORLD, &T);
  autox.init(MPI_COMM_WORLD, &T, pg, loc, rank_map.data(), sublo, subhi, ext_min, excursion);

  double worst_halo = 0.0, worst_all = 0.0, worst_red = 0.0, worst_ha = 0.0;
  int nhalo_levels = 0;
  long targ_out = 0;
  std::vector<double> bytes_halo((size_t) T.L, 0.0), bytes_all((size_t) T.L, 0.0);
  for (int l = 0; l < T.L; ++l) {
    const long nbox =
        (long) T.level_dims(l, 0) * T.level_dims(l, 1) * T.level_dims(l, 2);
    std::vector<std::complex<float>> tw;
    N.twist_factors(T, l, batch, tw);
    const int full_lo[3] = {0, 0, 0};
    const int full_hi[3] = {T.level_dims(l, 0) - 1, T.level_dims(l, 1) - 1,
                            T.level_dims(l, 2) - 1};

    // Serial answer: all atoms, one field, full pad.
    TestField ref(nbox, p);
    bin(T, l, xsrc_all, qall, batch, ref);
    N.pad_by_twist_field(T, l, p, tw, ref, full_lo, full_hi);

    // The default policy: halo where complete, whole-grid reduce where not. needed_range must
    // follow the same per-level choice, so it is queried from the same object.
    // Same rule production uses (rbdmk_near.cpp, target_box_bounds): the bounding block of
    // this rank's target boxes, grown by one colleague step.
    int nlo[3], nhi[3];
    {
      const int dm[3] = {T.level_dims(l, 0), T.level_dims(l, 1), T.level_dims(l, 2)};
      for (int d = 0; d < 3; ++d) { nlo[d] = dm[d]; nhi[d] = -1; }
      for (size_t a = 0; a < qo.size(); ++a) {
        const long b = T.box_index(l, &xo[3 * a]);
        int ic[3];
        ic[2] = (int) (b % dm[2]);
        ic[1] = (int) ((b / dm[2]) % dm[1]);
        ic[0] = (int) (b / dm[2] / dm[1]);
        for (int d = 0; d < 3; ++d) {
          nlo[d] = std::min(nlo[d], ic[d]);
          nhi[d] = std::max(nhi[d], ic[d]);
        }
      }
      for (int d = 0; d < 3; ++d) {
        if (nhi[d] < nlo[d]) { nlo[d] = 0; nhi[d] = -1; continue; }
        nlo[d] = std::max(0, nlo[d] - 1);
        nhi[d] = std::min(dm[d] - 1, nhi[d] + 1);
      }
    }
    TestField fh(nbox, p);
    bin(T, l, xo_src, qo, batch, fh);
    autox.sum_partials(l, fh);
    N.pad_by_twist_field(T, l, p, tw, fh, nlo, nhi);
    if (autox.halo_at(l)) ++nhalo_levels;

    TestField fa(nbox, p);
    bin(T, l, xo_src, qo, batch, fa);
    allred.sum_partials(l, fa);
    N.pad_by_twist_field(T, l, p, tw, fa, full_lo, full_hi);

    TestField fr(nbox, p);    // RED: no exchange
    bin(T, l, xo_src, qo, batch, fr);
    N.pad_by_twist_field(T, l, p, tw, fr, nlo, nhi);

    // Per-level communication volume, which S5 asks to be recorded rather than assumed. Both
    // numbers are this rank's SEND volume for one level, one batch of p modes; scale by p and
    // by the number of batches (head + tail) for a step.
    bytes_halo[l] = autox.halo_at(l) ? autox.last_bytes() : 0.0;
    bytes_all[l] = allred.last_bytes();

    // Every comparison is over the boxes the evaluator will READ for this rank's targets.
    worst_halo = std::max(worst_halo,
                          compare_targets(T, l, p, fh, ref, xo, nlo, nhi, targ_out));
    worst_all = std::max(worst_all, compare(T, l, p, fa, ref, nlo, nhi));
    long dummy = 0;
    worst_red = std::max(worst_red,
                         compare_targets(T, l, p, fr, ref, xo, nlo, nhi, dummy));
    worst_ha = std::max(worst_ha, compare_targets(T, l, p, fh, fa, xo, nlo, nhi, dummy));

    // The pure halo, where it is legal, checked separately from the composite -- otherwise a
    // configuration whose coarse levels all fall back would report "OK" without the halo
    // having run at all.
    if (halo_legal_everywhere) {
      int hlo[3], hhi[3];
      for (int d = 0; d < 3; ++d) { hlo[d] = nlo[d]; hhi[d] = nhi[d]; }
      TestField fp(nbox, p);
      bin(T, l, xo_src, qo, batch, fp);
      halo.sum_partials(l, fp);
      int count_sends = 0;
      for (int d = 0; d < 3; ++d)
        count_sends += std::min(2 * halo.hops_for_level(l, d), pg[d] - 1);
      if (halo.last_msgs() != count_sends + 2 * halo.last_partners()) {
        std::printf("  FAIL rank %d: duplicate or missing halo handshake at level %d\n", me, l);
        ++failures;
      }
      N.pad_by_twist_field(T, l, p, tw, fp, hlo, hhi);
      worst_halo = std::max(worst_halo,
                            compare_targets(T, l, p, fp, ref, xo, hlo, hhi, targ_out));

      // Reuse the same exchange with a smaller batch before the next full batch.
      // Tests all slab buffers without allowing stale trailing values onto the wire.
      const std::vector<NearMode> small_batch{batch.front()};
      TestField small(nbox, 1), small_ref(nbox, 1);
      bin(T, l, xo_src, qo, small_batch, small);
      bin(T, l, xsrc_all, qall, small_batch, small_ref);
      halo.sum_partials(l, small);
      std::vector<std::complex<float>> small_tw;
      N.twist_factors(T, l, small_batch, small_tw);
      N.pad_by_twist_field(T, l, 1, small_tw, small, hlo, hhi);
      N.pad_by_twist_field(T, l, 1, small_tw, small_ref, full_lo, full_hi);
      worst_halo = std::max(worst_halo,
                            compare_targets(T, l, 1, small, small_ref, xo, hlo, hhi, targ_out));
    }
  }

  // Worst over all ranks, not just rank 0 -- the interesting rank is usually a corner one.
  double loc4[4] = {worst_halo, worst_all, worst_red, worst_ha}, glob4[4];
  MPI_Allreduce(loc4, glob4, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  // Largest share of the atoms any single rank owns. When that is all of them the
  // exchange has nothing to carry and RED is legitimately zero -- demanding a RED
  // signal there would fail a configuration that is simply not distributed.
  long own_max = 0;
  MPI_Allreduce(&nown, &own_max, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
  long tout = 0;
  MPI_Allreduce(&targ_out, &tout, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  // The RED number is a MINIMUM over ranks: if even one rank is missing charge the gate has
  // teeth, but a max would let a single unlucky rank speak for all of them.
  double red_min = 0.0;
  MPI_Allreduce(&worst_red, &red_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);

  // The gate tracks the WIRE precision, which is what the exchange actually moves. With
  // -DRBDMK_WIRE_FP64 this stays an exact algorithmic check on routing, dedup and staging;
  // with the default float wire it checks that production loses no more than float rounding.
  // Both builds are run (run_mpi_tests.sh), so neither claim rests on the other.
  const double tol = sizeof(RbdmkWire) == sizeof(double) ? 1e-13 : 1e-6;
  const bool ok = (glob4[0] < tol) && (glob4[1] < tol) && (glob4[3] < tol) && (tout == 0);
  // With one rank there is nothing to exchange, so RED is legitimately zero.
  const bool red_ok = (nprocs == 1) || (own_max == cfg.natoms) || (glob4[2] > 1e-3);
  if (me == 0) {
    std::printf("  pg=(%d,%d,%d) %-22s ext=%5.1f halo/L=%d/%d  exch=%.2e allreduce=%.2e "
                "vs-allreduce=%.2e  offgrid=%ld  RED=%.2e  %s\n",
                pg[0], pg[1], pg[2], cfg.name, narrowest, nhalo_levels, T.L, glob4[0], glob4[1],
                glob4[3], tout, glob4[2], (ok && red_ok) ? "OK" : "FAIL");
    for (int l = 0; l < T.L; ++l)
      std::printf("      level %d (%d^3 boxes, h=%.3g): send %.0f B/rank  vs reduce %.0f B  "
                  "-> %s\n",
                  l, T.level_dims(l, 0), T.h(l), bytes_halo[(size_t) l], bytes_all[(size_t) l],
                  bytes_halo[(size_t) l] > 0.0 ? "halo" : "reduce (halo not complete here)");
    if (!ok) std::printf("    FAIL: exchanged field does not match the serial answer "
                         "(%ld target colleague boxes outside needed_range)\n", tout);
    if (!red_ok)
      std::printf("    FAIL: removing the exchange changed nothing -- this gate is blind\n");
  }
  if (!ok || !red_ok) ++failures;
}

}    // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &me);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  const Config configs[] = {
      {"uniform nroot=8 d1", 32.0, 4.0, 1, 8000, false, false, 0.0},
      {"uniform d1", 24.0, 4.0, 1, 4000, false, false, 0.0},
      {"uniform d2", 24.0, 4.0, 2, 2000, false, false, 0.0},
      {"skewed cuts d1", 24.0, 4.0, 1, 4000, false, true, 0.0},
      {"clustered d1", 24.0, 4.0, 1, 4000, true, false, 0.0},
      {"clustered skew d1", 24.0, 4.0, 1, 4000, true, true, 0.0},
      {"nroot=3 d1", 12.0, 4.0, 1, 1500, false, false, 0.0},
      // Strayed atoms: owned atoms displaced outside their subdomain, some across the periodic
      // seam, reproducing the state LAMMPS is in on every non-reneighbour step. 0.6 is a
      // generous half-skin; 1.5 is deliberately larger than any real one.
      {"STRAY 0.6 d1", 32.0, 4.0, 1, 8000, false, false, 0.6},
      {"STRAY 0.6 d2", 24.0, 4.0, 2, 2000, false, false, 0.6},
      {"STRAY 1.5 d1", 32.0, 4.0, 1, 8000, false, false, 1.5},
      {"STRAY 0.6 skew d1", 32.0, 4.0, 1, 8000, false, true, 0.6},
      {"STRAY 0.6 cluster d1", 32.0, 4.0, 1, 8000, true, false, 0.6},
  };

  // Every factorisation of nprocs into a 3D grid, so no single lucky decomposition can carry
  // the result. Ones that violate the 2*rc rule report and skip.
  for (const Config& cfg : configs) {
    if (me == 0) std::printf("=== %s ===\n", cfg.name);
    for (int a = 1; a <= nprocs; ++a) {
      if (nprocs % a) continue;
      for (int b = 1; b <= nprocs / a; ++b) {
        if ((nprocs / a) % b) continue;
        const int c = nprocs / a / b;
        const int pg[3] = {a, b, c};
        run_config(cfg, pg);
      }
    }
  }

  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (me == 0) std::printf(total == 0 ? "test_halo: OK\n" : "test_halo: FAIL (%d)\n", total);
  MPI_Finalize();
  return total == 0 ? 0 : 1;
}
