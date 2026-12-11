#include "check.h"
#include "rbdmk_halo_plan.h"

#include <climits>
#include <cstdlib>
#include <vector>

using namespace LAMMPS_NS;

int main() {
  std::vector<RbdmkHaloStep> steps;
  for (int nranks = 1; nranks <= 65; ++nranks) {
    for (int nhops = 0; nhops <= 2 * nranks; ++nhops) {
      // Independent oracle: enumerate the requested positive/negative offsets,
      // collecting which slabs each peer needs. Self transfers contribute nothing.
      std::vector<int> expected(nranks, 0), seen(nranks, 0);
      for (int hop = 1; hop <= nhops; ++hop) {
        expected[hop % nranks] |= 1;
        expected[(nranks - hop % nranks) % nranks] |= 2;
      }
      expected[0] = 0;
      rbdmk_halo_plan(nranks, nhops, steps);
      int previous = 0;
      for (const auto& step : steps) {
        const int peer = (step.offset + nranks) % nranks;
        CHECK_TRUE(peer > 0 && peer < nranks);
        CHECK_TRUE(seen[peer] == 0);
        CHECK_TRUE(step.slab == expected[peer]);
        CHECK_TRUE(std::abs(step.offset) >= previous);
        previous = std::abs(step.offset);
        seen[peer] = step.slab;
      }
      CHECK_TRUE(seen == expected);
    }
    // Large reach must stay bounded by the axis size, without looping to nhops
    // or overflowing 2*nhops. Reuses the same plan storage as the earlier cases.
    rbdmk_halo_plan(nranks, INT_MAX, steps);
    CHECK_TRUE(steps.size() == (size_t) (nranks - 1));
    for (const auto& step : steps) CHECK_TRUE(step.slab == 3);
  }
  REPORT();
}
