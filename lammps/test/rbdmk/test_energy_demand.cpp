// Integration regression: link against an MPI-enabled liblammps.a.
// Arguments: halo|tree, dense|empty, dump-prefix|-, gated|baseline.
// The diagnostic is deliberately enabled on ONLY the last rank.
#include "atom.h"
#include "force.h"
#include "input.h"
#include "kspace.h"
#include "lammps.h"

#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {
bool watching = false;
int scalar_sums = 0;
}

extern "C" int MPI_Allreduce(const void *send, void *recv, int count,
                             MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
  if (watching && count == 1 && type == MPI_DOUBLE && op == MPI_SUM) ++scalar_sums;
  return PMPI_Allreduce(send, recv, count, type, op, comm);
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (argc != 5) MPI_Abort(MPI_COMM_WORLD, 2);
  const bool empty = std::strcmp(argv[2], "empty") == 0;
  const bool dump = std::strcmp(argv[3], "-") != 0;
  const bool gated = std::strcmp(argv[4], "gated") == 0;
  unsetenv("RBDMK_TREE_STATS");
  unsetenv("RBDMK_TREE_STATS_VERBOSE");
  unsetenv("RBDMK_KDUMP");
  if (dump && rank == size - 1) setenv("RBDMK_KDUMP", argv[3], 1);
  int failures = 0;
  auto check = [&](bool ok, const char *what) {
    if (!ok) {
      ++failures;
      std::fprintf(stderr, "rank %d: %s\n", rank, what);
    }
  };
  {
    using namespace LAMMPS_NS;
    char a0[] = "energy-demand", a1[] = "-log", a2[] = "none";
    char a3[] = "-screen", a4[] = "none";
    char *args[] = {a0, a1, a2, a3, a4};
    LAMMPS lmp(5, args, MPI_COMM_WORLD);
    auto command = [&](const std::string &s) { lmp.input->one(s.c_str()); };
    command("units real");
    command("atom_style charge");
    command("boundary p p p");
    if (empty) command("processors " + std::to_string(size) + " 1 1");
    command("lattice custom 4.0 a1 1 0 0 a2 0 1 0 a3 0 0 1 basis 0 0 0 basis 0.5 0.5 0.5");
    command("region cell block 0 32 0 32 0 32 units box");
    command("create_box 2 cell");
    if (empty) {
      command("region filled block 0 3.9 0 32 0 32 units box");
      command("create_atoms 1 region filled basis 1 1 basis 2 2");
    } else command("create_atoms 1 box basis 1 1 basis 2 2");
    command("mass * 1");
    command("set type 1 charge 1");
    command("set type 2 charge -1");
    command("pair_style coul/rbdmk 4");
    command("pair_coeff * *");
    command(std::string("kspace_style rbdmk 1e-4 8 ") + (empty ? "1" : "2") +
            " 16 16 head 1 exchange " + argv[1]);
    command("neighbor 0.5 bin");
    command("thermo_style custom step pe");
    // Repeated run initialization must preserve collective dump agreement.
    for (int epoch = 0; epoch < 2; ++epoch) {
      command("run 0 post no");
      auto *ks = lmp.force->kspace;
      auto *atom = lmp.atom;
      int empty_local = atom->nlocal == 0, empty_total = 0;
      MPI_Allreduce(&empty_local, &empty_total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
      if (empty && size > 1) check(empty_total > 0, "fixture has no empty rank");
      auto compute = [&](int ef, int vf) {
        for (int i = 0; i < atom->nlocal; ++i)
          std::fill(atom->f[i], atom->f[i] + 3, 0.0);
        scalar_sums = 0;
        watching = true;
        ks->compute(ef, vf);
        watching = false;
        const bool needed = !gated || (ef & ENERGY_GLOBAL) || vf || dump;
        check(scalar_sums == ((size > 1 && needed) ? 1 : 0), "wrong scalar energy reduction count");
      };
      compute(ENERGY_GLOBAL | ENERGY_ATOM, VIRIAL_PAIR);
      const double reference = ks->energy;
      check(std::isfinite(reference) && reference != 0.0, "invalid reference energy");
      std::vector<double> forces(3 * atom->nlocal);
      for (int i = 0; i < atom->nlocal; ++i)
        std::copy(atom->f[i], atom->f[i] + 3, forces.begin() + 3 * i);
      unsigned long long hash = 14695981039346656037ULL, global_hash = 0;
      for (double force : forces) {
        unsigned long long bits;
        static_assert(sizeof(bits) == sizeof(force), "64-bit double required");
        std::memcpy(&bits, &force, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
      }
      MPI_Allreduce(&hash, &global_hash, 1, MPI_UNSIGNED_LONG_LONG, MPI_BXOR, MPI_COMM_WORLD);
      const int ef[] = {ENERGY_NONE, ENERGY_GLOBAL, ENERGY_ATOM, ENERGY_NONE,
                        ENERGY_NONE, ENERGY_GLOBAL | ENERGY_ATOM, ENERGY_NONE};
      const int vf[] = {0, 0, 0, VIRIAL_PAIR, VIRIAL_FDOTR, VIRIAL_PAIR, 0};
      double virial_relerr = 0.0;
      for (int test = 0; test < 7; ++test) {
        compute(ef[test], vf[test]);
        for (int i = 0; i < atom->nlocal; ++i)
          for (int d = 0; d < 3; ++d)
            check(atom->f[i][d] == forces[3 * i + d], "force changed with tally flags");
        if (ef[test] & ENERGY_GLOBAL) check(ks->energy == reference, "global energy changed");
        if (vf[test]) {
          for (int d = 0; d < 3; ++d) {
            // The stored energy and the virial expression can round differently.
            const double relerr = std::abs(ks->virial[d] - reference / 3.0) /
                std::max(1.0, std::abs(reference / 3.0));
            virial_relerr = std::max(virial_relerr, relerr);
            check(relerr <= 4 * std::numeric_limits<double>::epsilon(),
                  "virial diagonal disagrees with energy/3");
          }
          for (int d = 3; d < 6; ++d) check(ks->virial[d] == 0.0, "virial off-diagonal changed");
        }
        if (ef[test] & ENERGY_ATOM) {
          double local = 0, global = 0;
          for (int i = 0; i < atom->nlocal; ++i) local += ks->eatom[i];
          MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
          check(std::abs(global - reference) <= 1e-11 * std::max(1.0, std::abs(reference)),
                "per-atom energy sum disagrees");
        }
        if (dump && rank == size - 1) {
          const std::string name = std::string(argv[3]) + ".r" + std::to_string(rank) + ".s0";
          FILE *f = std::fopen(name.c_str(), "r");
          char line[512] = {};
          check(f && std::fgets(line, sizeof(line), f), "missing diagnostic file");
          const char *energy = std::strstr(line, "energy=");
          check(energy && std::strtod(energy + 7, nullptr) == reference,
                "force-only diagnostic lacks global energy");
          if (f) std::fclose(f);
        }
      }
      double global_relerr = 0.0;
      MPI_Allreduce(&virial_relerr, &global_relerr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      if (rank == 0) std::printf("epoch=%d energy=%.17e force_hash=%016llx virial_relerr=%.3e\n",
                                 epoch, reference, global_hash, global_relerr);
    }
  }
  int total = 0;
  MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  if (rank == 0) std::printf("energy demand: ranks=%d backend=%s fixture=%s dump=%d failures=%d\n",
                             size, argv[1], argv[2], dump, total);
  MPI_Finalize();
  return total ? 1 : 0;
}
