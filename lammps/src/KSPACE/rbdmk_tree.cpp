#include "rbdmk_tree.h"
#include <cmath>
#include <stdexcept>

namespace LAMMPS_NS {

void RbdmkTree::init_topology(const double box_[3], double rc_, int npart, int n_per_leaf) {
  for (int d = 0; d < 3; ++d) box[d] = box_[d];
  rc = rc_;

  long nroot_prod = 1;
  for (int d = 0; d < 3; ++d) {
    double n = std::round(box[d] / rc);
    if (std::fabs(n * rc - box[d]) > 1e-9 * box[d])
      throw std::runtime_error("RbdmkTree::init_topology: box[d] is not commensurate with rc "
                                "(box[d]/rc must be an integer)");
    int ni = (int) n;
    if (ni < 3)
      throw std::runtime_error("RbdmkTree::init_topology: nroot[d] must be >= 3");
    nroot[d] = ni;
    nroot_prod *= ni;
  }

  // L = max(0, ceil((1/3)*log2(N/(N_root*n_per_leaf)))); guard ratio<=1 (incl.
  // npart<=0) directly to avoid log2(<=0) producing -inf feeding ceil().
  double ratio = (double) npart / ((double) nroot_prod * (double) n_per_leaf);
  if (ratio <= 1.0) {
    L = 0;
  } else {
    L = (int) std::ceil((1.0 / 3.0) * std::log2(ratio));
    if (L < 0) L = 0;
  }

  long per_root = 1L << L;    // 2^L leaves per axis, per root cube
  for (int d = 0; d < 3; ++d) leaf_dims[d] = nroot[d] * (int) per_root;
  hL = rc * std::pow(2.0, -L);
}

long RbdmkTree::nleaf() const {
  return (long) leaf_dims[0] * (long) leaf_dims[1] * (long) leaf_dims[2];
}

long RbdmkTree::leaf_index(const double x[3]) const {
  int c[3];
  for (int d = 0; d < 3; ++d) {
    // Periodic wrap into [0,box[d]) via floor-division (correct for
    // negative x, unlike fmod which can return a negative remainder).
    double xw = x[d] - box[d] * std::floor(x[d] / box[d]);
    double leaf_width = box[d] / (double) leaf_dims[d];
    long ci = (long) std::floor(xw / leaf_width);
    if (ci < 0) ci = 0;
    if (ci >= leaf_dims[d]) ci = leaf_dims[d] - 1;    // guard fp edge cases
    c[d] = (int) ci;
  }
  return ((long) c[0] * leaf_dims[1] + c[1]) * leaf_dims[2] + c[2];
}

void RbdmkTree::leaf_coord(long leaf, int out[3]) const {
  out[2] = (int) (leaf % leaf_dims[2]);
  leaf /= leaf_dims[2];
  out[1] = (int) (leaf % leaf_dims[1]);
  leaf /= leaf_dims[1];
  out[0] = (int) leaf;
}

double RbdmkTree::h(int l) const {
  return rc / (double) (1L << l);
}

int RbdmkTree::level_dims(int l, int d) const {
  return (nroot[d] + 2) * (int) (1L << l);
}

void RbdmkTree::box_range(int l, int d, double lo, double hi, int& ib_lo, int& ib_hi) const {
  const double hl = h(l);
  const int dim = level_dims(l, d);
  long a = (long) std::floor((lo + rc) / hl);
  long b = (long) std::floor((hi + rc) / hl);
  if (a < 0) a = 0;                    // same clamps as box_index, for the same reason
  if (b < 0) b = 0;
  if (a >= dim) a = dim - 1;
  if (b >= dim) b = dim - 1;
  ib_lo = (int) a;
  ib_hi = (int) b;
}

long RbdmkTree::box_index(int l, const double y[3]) const {
  double hl = h(l);
  int ib[3];
  for (int d = 0; d < 3; ++d) {
    int dim = level_dims(l, d);
    long ibd = (long) std::floor((y[d] + rc) / hl);
    if (ibd < 0) ibd = 0;              // clamp fp roundoff at the E boundary
    if (ibd >= dim) ibd = dim - 1;     // (mirrors leaf_index's clamp pattern)
    ib[d] = (int) ibd;
  }
  return ((long) ib[0] * level_dims(l, 1) + ib[1]) * level_dims(l, 2) + ib[2];
}

void RbdmkTree::colleagues(int l, long b, long out[27], int& count) const {
  int dims[3] = {level_dims(l, 0), level_dims(l, 1), level_dims(l, 2)};
  int ic[3];
  ic[2] = (int) (b % dims[2]);
  b /= dims[2];
  ic[1] = (int) (b % dims[1]);
  b /= dims[1];
  ic[0] = (int) b;

  count = 0;
  for (int ox = -1; ox <= 1; ++ox) {
    int nx = ic[0] + ox;
    if (nx < 0 || nx >= dims[0]) continue;    // clip, no periodic wrap
    for (int oy = -1; oy <= 1; ++oy) {
      int ny = ic[1] + oy;
      if (ny < 0 || ny >= dims[1]) continue;
      for (int oz = -1; oz <= 1; ++oz) {
        int nz = ic[2] + oz;
        if (nz < 0 || nz >= dims[2]) continue;
        out[count++] = ((long) nx * dims[1] + ny) * dims[2] + nz;
      }
    }
  }
}

void RbdmkTree::build_images(const double* x, int n, std::vector<Image>& out) const {
  // The membership test y[d] = x[d] + s*box[d] in E = [-rc, box+rc) is SEPARABLE
  // across axes, so the surviving shifts can be found per axis (3 tests each, 9
  // per atom) and only the surviving combinations enumerated -- instead of
  // forming all 27 shift triples and rejecting most of them (81 tests per atom).
  // With x wrapped into [0,box) and rc < box, s=0 always survives and s=+1/-1 are
  // mutually exclusive, so the triple loop runs (1+2rc/box)^3 times: 3.375 on
  // average at nz=4, against 27 before. The per-axis scan keeps the general
  // (unwrapped) case correct, and testing s in ascending -1,0,+1 order emits
  // images in exactly the original order, so downstream summation is unchanged
  // bit-for-bit.
  out.clear();
  int sh[3][3];
  double yy[3][3];
  for (int j = 0; j < n; ++j) {
    int ns[3];
    for (int d = 0; d < 3; ++d) {
      ns[d] = 0;
      const double xd = x[3 * j + d];
      for (int s = -1; s <= 1; ++s) {
        const double y = xd + s * box[d];
        if (y >= -rc && y < box[d] + rc) {
          sh[d][ns[d]] = s;
          yy[d][ns[d]] = y;
          ++ns[d];
        }
      }
    }
    for (int a = 0; a < ns[0]; ++a)
      for (int b = 0; b < ns[1]; ++b)
        for (int c = 0; c < ns[2]; ++c) {
          Image im;
          im.atom = j;
          im.shift[0] = sh[0][a];
          im.shift[1] = sh[1][b];
          im.shift[2] = sh[2][c];
          im.y[0] = yy[0][a];
          im.y[1] = yy[1][b];
          im.y[2] = yy[2][c];
          out.push_back(im);
        }
  }
}

}    // namespace LAMMPS_NS
