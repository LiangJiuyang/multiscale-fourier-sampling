#ifndef LMP_RBDMK_TREE_H
#define LMP_RBDMK_TREE_H

#include <vector>

namespace LAMMPS_NS {

// One periodic image of an atom that survived the I_E halo test (see
// RbdmkTree::build_images). shift[3] are the integer box-multiples applied
// per axis (each in {-1,0,1}); y[3] = x[atom] + shift[d]*box[d] is the
// resulting position. shift={0,0,0} is the atom's own (unshifted) position.
struct Image {
  int atom;
  int shift[3];
  double y[3];
};

// Static uniform-depth periodic tree topology for the rbdmk kspace style.
// LAMMPS-independent: pure geometry, no PSWF/no LAMMPS dependency. 3D,
// cubic/orthorhombic box only. Commensurability is REQUIRED: box[d] must be
// an integer multiple n_root[d]>=3 of rc (checked to a relative 1e-9
// tolerance); init_topology() throws std::runtime_error otherwise.
//
// Root cubes tile the box on an n_root[0] x n_root[1] x n_root[2] grid, each
// of width rc. A single uniform refinement depth L (same for every root
// cube) subdivides each root cube into 2^L leaves per axis, so the full
// domain has leaf_dims[d] = nroot[d]*2^L leaves per axis, each of width
// hL = rc * 2^-L. Leaf ids are periodic-wrapped, row-major (z fastest is NOT
// assumed here; see leaf_index for the exact convention: index =
// (cx*leaf_dims[1]+cy)*leaf_dims[2]+cz).
struct RbdmkTree {
  double box[3] = {0, 0, 0};
  double rc = 0;
  int nroot[3] = {0, 0, 0};
  int L = 0;
  double hL = 0;
  int leaf_dims[3] = {0, 0, 0};

  // Sets box, rc, nroot, L, hL, leaf_dims. Throws std::runtime_error if any
  // box[d]/rc is not (within a relative 1e-9 tolerance) an integer, or if the
  // resulting nroot[d] < 3 for any axis. npart and n_per_leaf feed the depth
  // formula L = max(0, ceil((1/3)*log2(npart/(nroot_prod*n_per_leaf)))).
  void init_topology(const double box_[3], double rc, int npart, int n_per_leaf);

  // Total number of leaves = leaf_dims[0]*leaf_dims[1]*leaf_dims[2].
  long nleaf() const;

  // Periodic-wraps x into [0,box) per axis, floors to the leaf grid, and
  // returns the row-major leaf id (index = (cx*leaf_dims[1]+cy)*leaf_dims[2]+cz).
  long leaf_index(const double x[3]) const;

  // Inverse of the row-major convention used by leaf_index: decodes a leaf
  // id into integer leaf coordinates out[0..2] (each in [0,leaf_dims[d])).
  void leaf_coord(long leaf, int out[3]) const;

  // Width of a level-l box on the E-grid: h(l) = rc * 2^-l. Level l=0 boxes
  // are exactly root cubes (width rc); each increment of l halves the box
  // width on every axis (same scalar width on all 3 axes, since root cubes
  // are cubes of side rc). Not to be confused with RbdmkKernels::h, which
  // indexes the *kernel* dyadic hierarchy of scales, not the tree box grid.
  double h(int l) const;

  // Number of level-l boxes along axis d on the E-grid: (nroot[d]+2)*2^l.
  // The "+2" is the one-root-cube halo on each face of the inner nroot[d]
  // root-cube block, so the level-l E-grid covers E = [-rc,box[d]+rc) with
  // (nroot[d]+2) column of level-0 (root-cube-sized) boxes, each subdivided
  // 2^l ways at level l — consistent with h(l) above (box width * #boxes ==
  // extended-domain width on every axis, independent of l).
  int level_dims(int l, int d) const;

  // Box id at level l for a coordinate y assumed to lie in E (the caller
  // passes an accepted image coordinate from build_images, or any point
  // already known to satisfy y[d] in [-rc,box[d]+rc) on every axis — this
  // is NOT re-checked or periodic-wrapped here). Per axis, floors
  // (y[d]+rc)/h(l) to a box coordinate in [0,level_dims(l,d)) (clamped at
  // the edges to absorb floating-point roundoff at the exact E boundary,
  // mirroring leaf_index's existing clamp pattern), then encodes row-major
  // x-outermost/z-innermost: id = (ix*level_dims(l,1)+iy)*level_dims(l,2)+iz
  // — the SAME convention leaf_index/leaf_coord use, just over the E-grid's
  // (nroot[d]+2)*2^l boxes per axis instead of leaf_dims.
  long box_index(int l, const double y[3]) const;

  // ---- MPI support (specs/2026-08-04-rbdmk-mpi-design.md, S3b) --------------
  //
  // Inclusive level-l box index range along axis d covering the spatial interval
  // [lo, hi]. Uses the SAME floor((y+rc)/h_l) convention and the same clamping as
  // box_index, so a range computed here and an index computed there cannot disagree
  // about which box a coordinate belongs to -- that consistency is the whole point of
  // putting this next to box_index rather than deriving it in the caller.
  void box_range(int l, int d, double lo, double hi, int& ib_lo, int& ib_hi) const;

  // Smallest subdomain extent (per axis) for which an axis-by-axis halo exchange with
  // only the 6 FACE neighbours is sufficient at every level.
  //
  // A rank must end up with complete coefficients for every box within one colleague
  // step (h_l) of any box its own atoms occupy. Contributions to those boxes come from
  // atoms up to h_l beyond its subdomain, and the boxes themselves may straddle the
  // boundary by up to h_l more. The coarsest level has h_0 = rc, so contributions reach
  // at most 2*rc outside the subdomain; if every subdomain is at least that wide, all
  // contributors are face-adjacent and the standard 3-pass exchange (which propagates
  // diagonals through successive axes) is complete. Narrower subdomains would need
  // partials from ranks two or more hops away, which that pattern never delivers --
  // silently, as a force short of its neighbours' charge.
  double min_subdomain_extent_for_face_exchange() const { return 2.0 * rc; }

  // Decodes box id b at level l into up to 27 "colleague" neighbor box ids
  // (the box itself plus its face/edge/corner neighbors, offsets in
  // {-1,0,1}^3), written to out[0..count-1]. Any neighbor whose per-axis
  // coordinate would fall outside [0,level_dims(l,d)) is simply skipped (NOT
  // wrapped) — periodicity is already realized by the one-root-cube image
  // halo baked into the E-grid itself, so colleague lookups here are a pure
  // bounds-clipped 3x3x3 stencil. Interior boxes get the full 27; boxes on a
  // face/edge/corner of the level-l E-grid get fewer (18/12/8 respectively,
  // for a halo >= 1 box wide on every side, which holds for l>=0 since the
  // halo is nroot[d]+2 >= 5 boxes wide at level 0 and only grows with l).
  void colleagues(int l, long b, long out[27], int& count) const;

  // Enumerates the image halo I_E: for each of the n atoms (coords
  // x[3*j..3*j+2]) and each integer shift in {-1,0,1}^3, forms
  // y[d] = x[3*j+d] + shift[d]*box[d] and appends {atom=j, shift, y} to out
  // iff y lies in the extended domain E = [-rc, box[d]+rc) on every axis d.
  // E is the inner root-cube block grown by one root cube (rc) on every
  // face; requires init_topology() to have been called (uses box and rc).
  // Clears out before populating it (fresh enumeration each call). The
  // atom's own unshifted position (shift={0,0,0}) is always inside E when x
  // is periodic-wrapped into [0,box), so it is always included.
  void build_images(const double* x, int n, std::vector<Image>& out) const;
};

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_TREE_H
