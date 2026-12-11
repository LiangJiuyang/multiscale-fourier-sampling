#ifndef RBDMK_TREE_TEST_UTIL_H
#define RBDMK_TREE_TEST_UTIL_H

// Harness shared by the MPI gates of the tree-based near-field backend
// (specs/2026-08-07-tree-nearfield-mpi): test_treereduce.cpp (T1) and
// test_treeup.cpp (T2). TEST-ONLY -- nothing here is linked into production.
//
// It was extracted from test_treereduce.cpp when Task 3's gate needed the same
// atom generator and the same margin computation. The extraction is deliberate:
// two copies of gen_atoms would let the two gates drift into testing different
// stray populations, and the stray population is the whole reason the margin and
// the wrap set exist.
//
// THE COORDINATE FRAME [F3/D4]. Production builds its wrapped coordinates at
// rbdmk.cpp:586 by wrapping the RAW LAMMPS coordinate modulo the box length,
// WITHOUT subtracting boxlo, so xw_ as it stands is correct only for a box whose
// origin is 0 (fixing that construction site is Task 6's business). What binds
// these gates is the contract the injectors and the schedule share: every leaf
// index is derived from the NORMALIZED coordinate
//
//     u = wrap(x - boxlo)/prd   in [0,1)
//
// and from nothing else. gen_atoms therefore generates PHYSICAL coordinates in
// (and deliberately outside) [boxlo, boxlo+prd) and stores
// xw = wrap(x - boxlo) in [0,prd), so a configuration with boxlo != 0 exercises
// the subtraction with its real rounding.

#include "rbdmk_treegeom.h"

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace tree_test {

// Set by each gate's main(). Inline variables so a header-only harness has one
// definition across the whole (single-TU) test program.
inline int me = 0;
inline int nprocs = 1;
inline int failures = 0;

inline void fail(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
inline void fail(const char *fmt, ...)
{
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  std::printf("    FAIL [rank %d] %s\n", me, buf);
  std::fflush(stdout);
  ++failures;
}

inline double rnd(uint64_t &s)
{
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return (double) (s >> 11) * (1.0 / 9007199254740992.0);
}

// Wrap into [0,prd). The nextafter guards the one case fmod cannot: a tiny
// negative input whose +prd rounds back up to exactly prd.
inline double wrap_to(double t, double prd)
{
  t = std::fmod(t, prd);
  if (t < 0.0) t += prd;
  if (t >= prd) t = std::nextafter(prd, 0.0);
  if (t < 0.0) t = 0.0;
  return t;
}

template <class T> MPI_Datatype mpi_t();
template <> inline MPI_Datatype mpi_t<float>() { return MPI_FLOAT; }
template <> inline MPI_Datatype mpi_t<double>() { return MPI_DOUBLE; }

// ---- the STRUCTURAL source -------------------------------------------------
// A closed form, deterministic in (a caller-chosen key, level, mode). It shares
// nothing with the physics, so a routing bug cannot hide behind an FP32 floor:
// an FP64 channel carrying these values must reproduce a serial sum of them to
// roughly 1e-15. test_treereduce keys it by global atom tag; test_treeup keys it
// by atom tag for the reduce+upward path and by NODE ID for the single-producer
// demo-equivalence path.
//
// TWO PROPERTIES ARE LOAD-BEARING HERE, AND THEY PULL AGAINST EACH OTHER.
//
// (1) REPRODUCIBLE ACROSS CALL SITES. An early version used 0.7*(key%1013) and
//     0.11*key, i.e. sin/cos arguments up to ~3e5 where one ulp of the argument
//     is ~6e-11 and the sine amplifies it directly. Two call sites of this
//     function then disagreed at the 1e-13 level -- not from randomness, but
//     because GCC contracts `0.7*k + 0.31*l` into an FMA in one inlining context
//     and not in another. That noise floor sat right at the tolerance the FP64
//     gates assert. Fixed twice over: __attribute__((noinline)) means ONE
//     compiled body, so every call site is bit-identical (which is what lets
//     test_treeup assert BITWISE equality of two independently-filled copies),
//     and all arguments are kept below ~9 so even an inlined variant would agree
//     to ~1e-16.
//
// (2) INJECTIVE OVER THE KEYS THE GATES ACTUALLY USE. Reducing the key modulo a
//     single number makes the form DEGENERATE: with only `key % 1013` in it, keys
//     1013 apart were bit-identical, so with 8000 leaves keyed 7*id+13 each value
//     recurred ~8 times and a leaf-index PERMUTATION WITHIN A RESIDUE CLASS was
//     invisible to a bitwise comparison. The second term fixes that: 1013 and
//     4093 are coprime, so the pair (key%1013, key%4093) only repeats every
//     1013*4093 = 4146209 keys, which is more than any key these gates form
//     (leaf-index keys reach ~5.6e4; atom-tag keys rank*100003+i reach ~2.6e6 at
//     np=27). test_treeup asserts the injectivity it relies on directly, over the
//     exact key set it uses, rather than trusting this paragraph.
//
// Coefficients are chosen so that a in [0, 8.5): the second term spans only 1.93
// rad over its whole period, so no two distinct (key%1013, key%4093) pairs can
// differ by a multiple of 2*pi in `a` while agreeing in `r`.
__attribute__((noinline)) inline std::complex<double> syn_value(long long key, int l, int s)
{
  const double k = (double) (((key % 1013) + 1013) % 1013);
  const double k2 = (double) (((key % 4093) + 4093) % 4093);
  const double a = 0.0061 * k + 0.00047 * k2 + 0.31 * l + 0.017 * s;
  const double r = 0.5 + 0.25 * std::sin(0.0037 * k + 0.53 * s - 0.9 * l);
  return std::complex<double>(r * std::cos(a), r * std::sin(a));
}

// ---- geometry helpers, written from the interface contract ------------------
// u = xw[d]/prd[d] fed to cell_of is the one and only way an ATOM's leaf may be
// derived. Deriving it from rank geometry is what -DRBDMK_RED_SUBLO_BIN injects
// in test_treereduce.
inline long long leaf_of(const LAMMPS_NS::RbdmkTreeGeom &G, const double *x, const double *prd)
{
  const int lv = G.near_leaf_level();
  return G.node_id(lv, G.cell_of(lv, 0, x[0] / prd[0]), G.cell_of(lv, 1, x[1] / prd[1]),
                   G.cell_of(lv, 2, x[2] / prd[2]));
}

// Every ordered factorization pg[0]*pg[1]*pg[2] == np, flattened. A prime world
// size therefore exercises the single-split-axis case while 27 reaches 3x3x3
// (aligned on all axes) and 1x1x27 (P > n on an axis, where most ranks own no
// node at all and the schedules must still stay symmetric).
inline std::vector<int> factorizations(int np)
{
  std::vector<int> g;
  for (int a = 1; a <= np; ++a) {
    if (np % a) continue;
    const int rest = np / a;
    for (int b = 1; b <= rest; ++b) {
      if (rest % b) continue;
      g.push_back(a);
      g.push_back(b);
      g.push_back(rest / b);
    }
  }
  return g;
}

// ---- configurations --------------------------------------------------------

struct Config {
  const char *name;
  double boxL, rc;
  int depth;
  double boxlo;
  int nrand;
  bool permute_ranks;    // exercise a non-identity cart -> MPI rank map
  bool cluster;          // keep only atoms in the [0,1/2)^3 octant, so most nodes
                         // -- and some whole ranks -- hold nothing at all
};

// ---- atom generation -------------------------------------------------------
// Every class below is OWNED by this rank in the LAMMPS sense (it was inside the
// subdomain at the last reneighbour) even when its coordinate no longer is --
// which is the documented reality of this codebase, see
// memory/lammps-owned-atoms-leave-subdomain.md.
//
//   - random interior
//   - PLANTED: one atom per (cell, overlapping slab) pair of my touch box, at
//     the midpoint of the cell-slab overlap. This is what makes the split
//     multiplicity DETERMINISTIC instead of a lottery (test_treereduce T1c).
//   - strays: 1.5 leaf widths outside the subdomain, one axis at a time and all
//     three at once, low and high -- including across the periodic seam for the
//     ranks at the ends, which is what forces the margin and the wrap set.
//   - faces: exactly on the low subdomain face, an ulp below the high face, and
//     exactly on an interior leaf-cell face inside the slab (where a cell
//     boundary and a slab boundary are the same rational when the splits share
//     a factor).
struct Atoms {
  std::vector<double> xw;        // wrapped into [0,prd)
  std::vector<double> q;
  std::vector<long long> tag;    // global, position-independent
  std::vector<int> cls;          // 1 = planted, 0 = everything else
  int n = 0;
  bool planted = false;
};

inline const long long kPlantCap = 400;

inline void gen_atoms(const LAMMPS_NS::RbdmkTreeGeom &G, const Config &cfg, int mycart, int myrank,
                      Atoms &A)
{
  const int lv = G.near_leaf_level();
  const double prd = cfg.boxL;
  int pc[3];
  G.rank_coords(mycart, pc);
  const int P[3] = {G.procs(0), G.procs(1), G.procs(2)};
  const int nc[3] = {G.ncell(lv, 0), G.ncell(lv, 1), G.ncell(lv, 2)};

  uint64_t seed = 0x51ED0000ULL + 977ULL * (uint64_t) (myrank + 1) +
      13ULL * (uint64_t) cfg.depth + 101ULL * (uint64_t) (int) cfg.boxL;

  std::vector<double> u;    // raw normalized coordinates; MAY leave [0,1)
  std::vector<int> cls;
  int cls_now = 0;
  auto push = [&](double u0, double u1, double u2) {
    u.push_back(u0);
    u.push_back(u1);
    u.push_back(u2);
    cls.push_back(cls_now);
  };
  auto insub = [&](int d) { return ((double) pc[d] + 0.02 + 0.96 * rnd(seed)) / (double) P[d]; };

  for (int i = 0; i < cfg.nrand; ++i) push(insub(0), insub(1), insub(2));

  const LAMMPS_NS::RbdmkTreeBox tb = G.touch_box(lv, mycart);
  A.planted = tb.count() > 0 && tb.count() <= kPlantCap;
  cls_now = 1;
  if (A.planted) {
    for (int i = tb.a[0].lo; i < tb.a[0].hi; ++i)
      for (int j = tb.a[1].lo; j < tb.a[1].hi; ++j)
        for (int k = tb.a[2].lo; k < tb.a[2].hi; ++k) {
          const int cell[3] = {i, j, k};
          double mid[3];
          bool ok = true;
          for (int d = 0; d < 3; ++d) {
            if (LAMMPS_NS::rbdmk_axis_overlap(cell[d], nc[d], pc[d], P[d]) <= 0) {
              ok = false;
              break;
            }
            const double lo = std::max((double) cell[d] / nc[d], (double) pc[d] / P[d]);
            const double hi = std::min((double) (cell[d] + 1) / nc[d], (double) (pc[d] + 1) / P[d]);
            mid[d] = 0.5 * (lo + hi);
          }
          if (ok) push(mid[0], mid[1], mid[2]);
        }
  }

  cls_now = 0;
  for (int d = 0; d < 3; ++d) {
    const double s = 1.5 / (double) nc[d];
    double lo3[3] = {insub(0), insub(1), insub(2)};
    lo3[d] = (double) pc[d] / P[d] - s;
    push(lo3[0], lo3[1], lo3[2]);
    double hi3[3] = {insub(0), insub(1), insub(2)};
    hi3[d] = (double) (pc[d] + 1) / P[d] + s;
    push(hi3[0], hi3[1], hi3[2]);
  }
  {
    double c3[3], d3[3];
    for (int d = 0; d < 3; ++d) {
      const double s = 1.5 / (double) nc[d];
      c3[d] = (double) (pc[d] + 1) / P[d] + s;
      d3[d] = (double) pc[d] / P[d] - s;
    }
    push(c3[0], c3[1], c3[2]);    // the corner stray, all three axes at once
    push(d3[0], d3[1], d3[2]);
  }
  {
    double f[3];
    for (int d = 0; d < 3; ++d) f[d] = (double) pc[d] / P[d];
    push(f[0], f[1], f[2]);
    for (int d = 0; d < 3; ++d) f[d] = std::nextafter((double) (pc[d] + 1) / P[d], 0.0);
    push(f[0], f[1], f[2]);
    for (int d = 0; d < 3; ++d) {
      const long long clo = ((long long) pc[d] * nc[d] + P[d] - 1) / P[d];    // ceil
      const int cb = (int) std::min<long long>(clo, nc[d] - 1);
      f[d] = (double) cb / (double) nc[d];
    }
    push(f[0], f[1], f[2]);
  }

  // EMPTY-NODE configurations: keep only the atoms in the first octant. Ranks
  // whose subdomain misses that octant end up with NO atoms at all, which is the
  // case where a zero-count message and an all-zero parent partial have to be
  // routed exactly like any other.
  if (cfg.cluster) {
    std::vector<double> u2;
    std::vector<int> c2;
    for (size_t i = 0; i + 2 < u.size(); i += 3) {
      if (u[i] < 0.0 || u[i] >= 0.5 || u[i + 1] < 0.0 || u[i + 1] >= 0.5 || u[i + 2] < 0.0 ||
          u[i + 2] >= 0.5)
        continue;
      u2.push_back(u[i]);
      u2.push_back(u[i + 1]);
      u2.push_back(u[i + 2]);
      c2.push_back(cls[i / 3]);
    }
    u.swap(u2);
    cls.swap(c2);
    A.planted = false;
  }

  A.n = (int) (u.size() / 3);
  A.xw.assign(u.size(), 0.0);
  A.q.assign((size_t) A.n, 0.0);
  A.tag.assign((size_t) A.n, 0);
  A.cls = cls;
  for (int i = 0; i < A.n; ++i) {
    for (int d = 0; d < 3; ++d) {
      // PHYSICAL coordinate first (with boxlo), then the harness's anchoring
      // subtraction -- the frame contract in this file's header.
      const double xphys = cfg.boxlo + u[3 * (size_t) i + d] * prd;
      A.xw[3 * (size_t) i + d] = wrap_to(xphys - cfg.boxlo, prd);
    }
    A.q[(size_t) i] = ((i + myrank) % 2 ? 1.0 : -1.0) * (0.5 + 0.5 * rnd(seed));
    A.tag[(size_t) i] = (long long) myrank * 100003LL + i;
  }
}

// The excursion, the production way [O1]: the max distance an OWNED atom lies
// outside its own slab, minimized over periodic images, PER AXIS, NORMALIZED to
// the box, Allreduced. This is RBDMK::compute()'s tree measurement loop, in the
// same frame (u = xw/prd, the injectors' own value) against the same rational
// slab faces p/P the coverage is derived from. Because the result is Allreduced,
// every rank derives every rank's producer region identically and the schedules
// stay symmetric with no negotiation.
inline void compute_excursion(const LAMMPS_NS::RbdmkTreeGeom &G, const Atoms &A, const double *prd,
                              int mycart, MPI_Comm comm, double e[3])
{
  int pc[3];
  G.rank_coords(mycart, pc);
  double mine[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < A.n; ++i)
    for (int d = 0; d < 3; ++d) {
      const double uu = A.xw[3 * (size_t) i + d] / prd[d];
      const double lo = (double) pc[d] / G.procs(d), hi = (double) (pc[d] + 1) / G.procs(d);
      double best = 1e300;
      for (int k = -1; k <= 1; ++k) {
        const double v = uu + k;
        const double dd = std::max(0.0, std::max(lo - v, v - hi));
        best = std::min(best, dd);
      }
      mine[d] = std::max(mine[d], best);
    }
  MPI_Allreduce(mine, e, 3, MPI_DOUBLE, MPI_MAX, comm);
}

// The same, as a scalar in LEAF CELLS on the coarsest axis -- for the gates that
// only want "how far out, roughly" for a message or a march bound.
inline double excursion_cells(const LAMMPS_NS::RbdmkTreeGeom &G, const double e[3])
{
  const int lv = G.near_leaf_level();
  double c = 0.0;
  for (int d = 0; d < 3; ++d) c = std::max(c, e[d] * (double) G.ncell(lv, d));
  return c;
}

// A normalized excursion that covers `cells` leaf cells on EVERY axis -- the
// inverse of the above, for gates and benchmarks that want to dial a coverage
// width rather than a physical distance.
inline void excursion_for_cells(const LAMMPS_NS::RbdmkTreeGeom &G, double cells, double e[3])
{
  const int lv = G.near_leaf_level();
  for (int d = 0; d < 3; ++d) e[d] = cells / (double) G.ncell(lv, d);
}

}    // namespace tree_test
#endif
