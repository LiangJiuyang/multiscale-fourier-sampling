// Serial reference for the downward demo, plan section 9. Test-only.
//
// Deliberately independent of every MPI schedule: it evaluates the definitions
// literally over full-grid NodeFields with no ownership, no boxes and no
// packing. It shares only the operator definitions (Modes, O2ITable,
// ImagePhase, DownTranslate) with the distributed path, because sharing those
// is the point -- if the reference used different operators it would be
// checking a different problem.
#pragma once

#include <vector>

#include "downward_core.h"
#include "upward_field.h"
#include "upward_geom.h"

namespace upward {

struct SerialTree {
  std::vector<NodeField> Q;   // outgoing, per level, all nodes
  std::vector<NodeField> I;   // same-level lateral incoming
  std::vector<NodeField> J;   // accumulated incoming, coarse-to-fine
};

// Full-grid box covering every node at a level.
Box3 whole_level(const Geometry &g, int lev);

// Q_B(m) = sum_i q_i exp(-i k_m.(x_i - c_B)), evaluated straight from the
// definition over every rank's particles.
void serial_build_Q(const Geometry &g, const Modes &md,
                    const std::vector<Particles> &parts, SerialTree &st);

// I_l(A,m) = sum_offset W(l,offset,m) * P(shift,m) * Q_l(B(offset),m),
// with B the wrapped neighbour and shift its periodic image. Every
// (target, offset) pair is applied separately -- offsets that wrap onto the
// same stored node are NOT merged.
void serial_o2i(const Geometry &g, const Modes &md, const O2ITable &w,
                const ImagePhase &ph, SerialTree &st);

// J_0 = I_0; J_{l+1}(C) = I_{l+1}(C) + D(A->C) J_l(A).
void serial_downward(const Geometry &g, const Modes &md,
                     const DownTranslate &dt, SerialTree &st);

// One evaluation at the leaf, from the accumulated J_L.
double serial_eval_tree(const Geometry &g, const Modes &md,
                        const SerialTree &st, const double u[3]);

// Every level evaluated separately at the particle from I_l, then summed.
double serial_eval_direct(const Geometry &g, const Modes &md,
                          const SerialTree &st, const double u[3]);

// Convenience: regenerate every rank's particles for an `nranks` decomposition.
std::vector<Particles> all_particles(const Geometry &g, int nranks,
                                     long long per_rank, unsigned seed);

}  // namespace upward
