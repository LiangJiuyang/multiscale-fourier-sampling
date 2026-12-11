// nearrms_ref.cpp -- the provenance of run_gridtest.sh's NEARRMS_L80 (Gate A's near-only
// force normalisation). Committed in Task 5 of hybrid DMK Phase 1; it is the Task 4 scratch
// program verbatim apart from argument checking and this header.
//
// WHAT IT MEASURES: the rms over atoms of |F_near,i|, the k-space force of the near levels
// ALONE (no far field, no residual pair), in kcal/mol/A:
//     F_near = qqrd2e * sum_{l < L} eval_level_fast(l, full mode set, pi = 1/|set|)
// i.e. the deterministic full-set evaluation every near-field gate is read against
// (eval_level_fast in FP64 over the whole half set; 1/|set| makes the importance weight 1).
// It is the denominator of kdump_compare.py --fnorm: f_max = max_i|dF_i| / NEARRMS and
// f_rms = rms|dF| / NEARRMS, which is test_grid.cpp's (stricter) convention.
//
// BUILD + RUN (same compile line as run_tests.sh; gcc is fine -- this is a number, not a
// timing):
//   cd test/rbdmk
//   g++ -std=c++17 -O2 -DRBDMK_HAVE_FFTW3F -I../../src/KSPACE -I../../src nearrms_ref.cpp \
//       ../../src/KSPACE/{math_pswf,rbdmk_kernels,rbdmk_tree,rbdmk_far,rbdmk_near,rbdmk_nodeown,rbdmk_grid}.cpp \
//       -lfftw3f -lfftw3 -o /tmp/nearrms_ref.bin
//   /tmp/nearrms_ref.bin /mnt/ceph/users/xgao1/rbdmk/configs/L80/spce_L80.cfg1.data 4 200
//       -> N=51345 L=1 near-only |F| rms = 6.120845e-01   (= NEARRMS_L80, Gate A)
//   /tmp/nearrms_ref.bin /mnt/ceph/users/xgao1/rbdmk/configs/L40/spce_L40.cfg1.data 4 25
//       -> N=6417 L=1 near-only |F| rms = 1.923030e+00
// Arguments: <data file> <nroot per axis> <n_per_leaf>; r_c = box/nroot (20 A at L=80, 10 A
// at L=40), eps fixed at 1e-3 (in.gridtest's default). Re-run it whenever Gate A's
// configuration, eps, or the near mode set changes: the constant is tied to all three.
#include "data_file_util.h"
#include "rbdmk_kernels.h"
#include "rbdmk_near.h"
#include "rbdmk_tree.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
using namespace LAMMPS_NS;
int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s <data file> <nroot per axis> <n_per_leaf>\n", argv[0]);
    return 2;
  }
  datafile::Config cfg;
  if (!datafile::parse_data_file(argv[1], cfg)) return 1;
  const int nz = atoi(argv[2]), npl = atoi(argv[3]);
  if (nz <= 0 || npl <= 0) {
    std::fprintf(stderr, "usage: %s <data file> <nroot per axis> <n_per_leaf>  (both > 0; got %s %s)\n",
                 argv[0], argv[2], argv[3]);
    return 2;
  }
  RbdmkTree T;
  T.init_topology(cfg.box, cfg.box[0] / nz, cfg.N, npl);
  RbdmkKernels kern;
  kern.init(1e-3, T.rc, T.L);
  RbdmkNear near;
  near.init(kern);
  std::vector<NearMode> full = near.half();
  for (auto& m : full) m.pi_pair = 1.0 / full.size();
  std::vector<Image> I_E;
  T.build_images(cfg.x.data(), cfg.N, I_E);
  std::vector<double> p(cfg.N, 0), f(3 * cfg.N, 0);
  for (int l = 0; l < T.L; ++l)
    near.eval_level_fast(l, T, I_E, cfg.x.data(), cfg.q.data(), cfg.N, full, p.data(), f.data());
  double s = 0;
  for (double v : f) s += v * v;
  const double qqrd2e = 332.06371;    // LAMMPS `units real`
  std::printf("N=%d L=%d near-only |F| rms = %.6e kcal/mol/A (sum over %d levels)\n", cfg.N, T.L,
              qqrd2e * std::sqrt(s / cfg.N), T.L);
  return 0;
}
