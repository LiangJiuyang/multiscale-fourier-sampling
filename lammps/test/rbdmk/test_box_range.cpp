#include "check.h"
#include "rbdmk_tree.h"
#include <cstdio>
#include <vector>
using namespace LAMMPS_NS;
int main() {
  const double rc = 4.0, box[3] = {16, 16, 16};
  RbdmkTree T; T.init_topology(box, rc, 3000, 2);
  std::printf("  L=%d rc=%g dims0=%d guard=%g\n", T.L, rc, T.level_dims(0,0),
              T.min_subdomain_extent_for_face_exchange());
  // box_range must agree with box_index at every sample point, at every level.
  for (int l = 0; l < T.L; ++l) {
    const int dim = T.level_dims(l, 0);
    for (int k = 0; k <= 400; ++k) {
      const double y = -rc + (box[0] + 2*rc) * (k / 400.0) * 0.999;
      int a, b; T.box_range(l, 0, y, y, a, b);
      const double p3[3] = {y, y, y};
      const long bi = T.box_index(l, p3);
      const int ax = (int) (bi / ((long) T.level_dims(l,1) * T.level_dims(l,2)));
      CHECK_TRUE(a == b);
      CHECK_TRUE(a == ax);          // range of a point == that point's box
      CHECK_TRUE(a >= 0 && a < dim);
    }
    // a full-cell interval must cover every interior box and nothing outside the grid
    int a, b; T.box_range(l, 0, 0.0, box[0] * 0.999, a, b);
    const int npad = 1 << l, ninner = 4 * npad;
    std::printf("  level %d: interior range [%d,%d], expected [%d,%d]\n", l, a, b, npad, npad+ninner-1);
    CHECK_TRUE(a == npad);
    CHECK_TRUE(b == npad + ninner - 1);
  }
  std::printf("test_box_range: OK\n");
  return 0;
}
