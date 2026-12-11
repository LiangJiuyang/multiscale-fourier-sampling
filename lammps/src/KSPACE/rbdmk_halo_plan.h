#ifndef LMP_RBDMK_HALO_PLAN_H
#define LMP_RBDMK_HALO_PLAN_H

#include <algorithm>
#include <vector>

namespace LAMMPS_NS {

// One cyclic shift in an axis pass. Send to +offset and receive from -offset.
// Slab indices match the high, low and union packing buffers in RbdmkHaloExchange.
struct RbdmkHaloStep {
  int offset;
  int slab;
};

// Keep the shortest signed offset to each distinct, non-self peer. The reverse
// offset reaches the same peer when nhops >= nranks - hop; that peer needs the
// union of both slabs. On an even axis the opposite peer uses +nranks/2 only.
// All ranks build the same shift sequence, including with a permuted rank map.
// This is O(min(nhops, nranks)), with no fixed limit on the required hop count.
inline void rbdmk_halo_plan(int nranks, int nhops, std::vector<RbdmkHaloStep>& steps) {
  steps.clear();
  if (nranks <= 1 || nhops <= 0) return;
  const int last = std::min(nhops, nranks / 2);
  for (int hop = 1; hop <= last; ++hop) {
    const bool both = nhops >= nranks - hop;
    steps.push_back({hop, both ? 3 : 1});
    if (hop != nranks - hop) steps.push_back({-hop, both ? 3 : 2});
  }
}

}    // namespace LAMMPS_NS
#endif    // LMP_RBDMK_HALO_PLAN_H
