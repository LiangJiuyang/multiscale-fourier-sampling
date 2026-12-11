// Geometry and node ownership for the all-level outgoing upward-pass demo.
// See docs/superpowers/plans/upwardpass_demo.md sections 2 and 4.
//
// As of specs/2026-08-07-tree-nearfield-mpi Task 0, all tree indexing,
// ownership and box arithmetic is delegated to the shared, LAMMPS-free
// LAMMPS_NS::RbdmkTreeGeom (src/KSPACE/rbdmk_treegeom.h) -- this file is now
// a thin physical-units adapter over it: Range/Box3 are aliases of that
// class's RbdmkTreeRange/RbdmkTreeBox (identical layout and member names, so
// every other demo file that builds/reads a Box3 needs no changes), and
// Geometry itself only keeps the box length L_[3] (for cell_width/
// cell_center/subdomain, which are physical-units reporting, never used for
// indexing) and the base grid n0_[3] (for base(), since RbdmkTreeGeom does
// not expose nroot). See rbdmk_treegeom.h for the two structural facts
// (ownership factorizes; every set we need is a box) that make the owner
// rule and the box arithmetic correct, and for cell_of's normalized-[0,1)
// rationale -- they are not repeated here to avoid the two copies drifting.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "rbdmk_treegeom.h"

namespace upward {

// Thin forwarder so existing demo code (test_upward_geom.cpp) that calls
// upward::axis_overlap keeps working unchanged; the actual arithmetic lives
// in LAMMPS_NS::rbdmk_axis_overlap now.
inline long long axis_overlap(long long i, long long n, long long p, long long P) {
  return LAMMPS_NS::rbdmk_axis_overlap(i, n, p, P);
}

// Aliases, not copies: RbdmkTreeRange/RbdmkTreeBox already have exactly this
// shape (a[3] of {lo,hi} with extent/empty/contains/count), so every demo
// file that builds or reads a Range/Box3 (NodeField, upward_comm, downward_*)
// keeps compiling against the shared implementation with no changes.
using Range = LAMMPS_NS::RbdmkTreeRange;
using Box3 = LAMMPS_NS::RbdmkTreeBox;

class Geometry {
 public:
  // box   : L[3], domain is [0,Lx) x [0,Ly) x [0,Lz)
  // base  : n0[3], level-0 grid (an octree forest root grid, not a single root)
  // maxlev: leaf level, so levels run 0..maxlev and n_l[d] = n0[d] * 2^l
  // procs : P[3] Cartesian rank grid
  Geometry(const double L[3], const int base[3], int maxlev, const int procs[3]);

  double boxlen(int d) const { return L_[d]; }
  int maxlev() const { return geom_.maxlev(); }
  int nlevels() const { return geom_.nlev(); }
  int base(int d) const { return n0_[d]; }
  int procs(int d) const { return geom_.procs(d); }
  int nranks() const { return geom_.nranks(); }

  // ---- tree indexing -----------------------------------------------------
  int ncell(int lev, int d) const { return geom_.ncell(lev, d); }
  long long nnodes(int lev) const { return geom_.nnodes(lev); }
  double cell_width(int lev, int d) const { return L_[d] / ncell(lev, d); }
  // Physical centre, used only in phase factors. Indexing never goes through
  // physical coordinates -- see the normalized helpers below.
  double cell_center(int lev, int d, int i) const { return L_[d] * (i + 0.5) / ncell(lev, d); }
  // Cell boundary in normalized [0,1) units.
  double cell_bound_u(int lev, int d, int i) const { return (double) i / ncell(lev, d); }
  long long node_id(int lev, int i, int j, int k) const { return geom_.node_id(lev, i, j, k); }
  // Parent/child. A child at level lev+1 with index i has parent i>>1; the low
  // bit of i is its octant coordinate on that axis.
  static int parent_index(int i) { return LAMMPS_NS::RbdmkTreeGeom::parent_index(i); }
  static int child_index(int i, int bit) { return LAMMPS_NS::RbdmkTreeGeom::child_index(i, bit); }

  // ---- rank grid ---------------------------------------------------------
  int rank_id(int px, int py, int pz) const { return geom_.rank_id(px, py, pz); }
  void rank_coords(int r, int c[3]) const { geom_.rank_coords(r, c); }
  // Subdomain of rank r in normalized [0,1) units: [lo,hi) per axis, a uniform
  // split of the box. The split is geometric, not leaf-aligned, so a
  // non-divisible P deliberately cuts leaves (plan section 2).
  void subdomain_u(int r, double lo[3], double hi[3]) const;
  double slab_lo_u(int d, int p) const { return (double) p / procs(d); }
  double slab_hi_u(int d, int p) const { return (double) (p + 1) / procs(d); }
  // Physical subdomain, for reporting only.
  void subdomain(int r, double lo[3], double hi[3]) const;

  // ---- ownership ---------------------------------------------------------
  // Owner slab index on one axis for cell i at level lev (fact (1) in
  // rbdmk_treegeom.h's header comment).
  int axis_owner(int lev, int d, int i) const { return geom_.axis_owner(lev, d, i); }
  int node_owner(int lev, int i, int j, int k) const { return geom_.node_owner_cart(lev, i, j, k); }
  // Reference implementation: brute-force argmax of the 3D overlap volume over
  // all ranks, lowest rank id on ties. Only used by the M0 test to prove the
  // factorized rule agrees; O(P) per node, never called on a hot path.
  int node_owner_bruteforce(int lev, int i, int j, int k) const {
    return geom_.node_owner_bruteforce(lev, i, j, k);
  }

  // ---- the boxes ---------------------------------------------------------
  // Nodes at `lev` owned by rank r.
  Box3 owned_box(int lev, int r) const { return geom_.owned_box(lev, r); }
  // Nodes at `lev` whose cell overlaps rank r's subdomain. Superset of the
  // nodes that can hold r's particles, and the basis of the static schedules.
  Box3 touch_box(int lev, int r) const { return geom_.touch_box(lev, r); }
  // Ranks whose subdomain overlaps node (lev,i,j,k), as a box in rank space.
  Box3 producer_box(int lev, int i, int j, int k) const { return geom_.producer_box(lev, i, j, k); }

  // ---- particle mapping --------------------------------------------------
  // Cell holding normalized coordinate u on axis d; u must be wrapped into
  // [0,1). Particles are carried in normalized units precisely so that this
  // map is exactly consistent with touch_box / producer_box -- see
  // rbdmk_treegeom.h's RbdmkTreeGeom::cell_of for why.
  int cell_of(int lev, int d, double u) const { return geom_.cell_of(lev, d, u); }
  int leaf_of(int d, double u) const { return cell_of(maxlev(), d, u); }

 private:
  double L_[3];
  int n0_[3];
  LAMMPS_NS::RbdmkTreeGeom geom_;
};

}  // namespace upward
