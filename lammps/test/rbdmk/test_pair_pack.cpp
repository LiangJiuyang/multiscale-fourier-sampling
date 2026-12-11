#include "rbdmk_pair_simd.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace LAMMPS_NS;

// Independent atom/type tables select the scalar oracle directly.  Poisoned
// unused entries, minimally sized type rows, negative encoded neighbors, and
// both sides of the seven-type LUT limit check the metadata selection itself.
namespace {
constexpr int natoms = 12;
constexpr int nlocal = 7;
constexpr unsigned neighbor_mask = 0x3fffffffU;
constexpr int special_bits = 30;
const int neighbors[8] = {1, 4, 1, 8, 3, 10, 4, 11};
const double special_coul[4] = {1.0, 0.0, 0.5, 1.5};
const double special_lj[4] = {1.0, 0.0, 0.25, 0.75};
const double cutoff = 10.0;
const double qq = -281.459;
int failures = 0;
int cases = 0;
int close_failures = 0, exception_failures = 0, bitwise_failures = 0, mask_failures = 0;
int exceptions_by_count[9]{};
double max_error = 0.0;
struct Context {
  int ntypes = 0, scenario = 0, count = 0, nf = 0, ne = 0, energy = 0, lane = -1;
} context;

void print_context(const char *category)
{
  std::fprintf(stderr, "%s [types=%d scenario=%d count=%d nf=%d ne=%d energy=%d lane=%d]: ",
               category, context.ntypes, context.scenario, context.count, context.nf,
               context.ne, context.energy, context.lane);
}

unsigned long long bits(double value)
{
  uint64_t result;
  std::memcpy(&result, &value, sizeof(result));
  return static_cast<unsigned long long>(result);
}

void close(double got, double want, const char *what, double tolerance = 5e-13)
{
  const double error = std::fabs(got - want) / std::max(1.0, std::fabs(want));
  max_error = std::max(max_error, error);
  if (!std::isfinite(got) || !std::isfinite(want) || error > tolerance) {
    if (close_failures < 8) {
      print_context("CLOSE");
      std::fprintf(stderr, "%s: %.17g versus %.17g (scaled error %.3g)\n",
                   what, got, want, error);
    }
    ++close_failures;
    ++failures;
  }
}

struct Data {
  std::array<int, natoms> type;
  std::array<double, natoms> charge;
  // Reordered, individually addressed rows ensure packing has no contiguous
  // x[j][0] assumption.  This is also the production coordinate interface.
  std::array<std::array<double, 3>, natoms> storage;
  std::array<const double *, natoms> x;
  std::vector<double> cutsq, cut_ljsq, lj1, lj2, lj3, lj4, offset;

  Data(int ntypes, int scenario) : cutsq(ntypes + 1), cut_ljsq(ntypes + 1),
      lj1(ntypes + 1), lj2(ntypes + 1), lj3(ntypes + 1), lj4(ntypes + 1),
      offset(ntypes + 1)
  {
    const double poison = std::numeric_limits<double>::quiet_NaN();
    cutsq[0] = cut_ljsq[0] = lj1[0] = lj2[0] = lj3[0] = lj4[0] = offset[0] = poison;
    // Tail entry zero is masked out before gathering type or charge.  Reading
    // it would produce an invalid type address or poison the arithmetic.
    type[0] = std::numeric_limits<int>::min();
    charge[0] = poison;
    for (int t = 1; t <= ntypes; ++t) {
      const double lj_cut = t % 3 == 0 ? 13.0 : t % 3 == 1 ? 5.0 : 10.0;
      cut_ljsq[t] = lj_cut * lj_cut;
      cutsq[t] = std::max(cutoff * cutoff, cut_ljsq[t]);
      if (scenario == 4 && t % 2) cutsq[t] = 16.0;
      const double eps = (t % 3 == 0 || scenario == 3) ? 0.0 : 0.07 + 0.01 * t;
      const double sigma6 = std::pow(0.9 + 0.01 * t, 6.0);
      lj1[t] = 48.0 * eps * sigma6 * sigma6;
      lj2[t] = 24.0 * eps * sigma6;
      lj3[t] = 4.0 * eps * sigma6 * sigma6;
      lj4[t] = 4.0 * eps * sigma6;
      offset[t] = scenario == 3 ? 0.0 : 0.0003 * t;
    }
    for (int j = 0; j < natoms; ++j) {
      const int physical = (5 * j + 3) % natoms;
      x[j] = storage[physical].data();
      double radius = j == 0 ? 0.0 : 1.25 + 0.91 * j + 0.41 * scenario;
      if (scenario == 1 && j) {
        radius = j % 3 == 0 ? 10.0 : j % 3 == 1 ? std::nextafter(10.0, 0.0) :
                                                              std::nextafter(10.0, 20.0);
      }
      if (scenario == 2 && j) radius = 100.0 + j;
      storage[physical] = {{-radius, scenario == 1 || j == 0 ? 0.0 : 0.09 * j,
                           scenario == 1 || j == 0 ? 0.0 : -0.04 * j}};
      if (j) {
        type[j] = 1 + ((3 * j + scenario) % ntypes);
        charge[j] = scenario == 3 || j % 4 == 0 ? 0.0 : (j % 2 ? 0.4238 : -0.8476);
      }
    }
  }
};

// Ordinary Horner is intentionally independent of the kernel's split-Horner
// implementation.  The force/energy formulas are the scalar Pair equations.
double polynomial(const double *coeff, int n, double value)
{
  double result = coeff[n - 1];
  for (int k = n - 2; k >= 0; --k) result = result * value + coeff[k];
  return result;
}

struct PairValue {
  bool active = false, coul = false;
  double fpair = 0.0, forcecoul = 0.0, ecoul = 0.0, evdwl = 0.0;
  std::array<double, 3> delta;
};

PairValue scalar_pair(const Data &data, int entry, const double *fc, int nf,
                      const double *ec, int ne, bool energy)
{
  PairValue value{};
  const unsigned bits = static_cast<unsigned>(entry);
  const int j = bits & neighbor_mask;
  const int special = bits >> special_bits;
  const int type = data.type[j];
  double rsq = 0.0;
  for (int d = 0; d < 3; ++d) {
    value.delta[d] = data.x[0][d] - data.x[j][d];
    rsq += value.delta[d] * value.delta[d];
  }
  if (!(rsq < data.cutsq[type])) return value;
  value.active = true;
  const double r2inv = 1.0 / rsq;
  double forcecoul = 0.0, forcelj = 0.0;
  if (rsq < cutoff * cutoff) {
    value.coul = true;
    const double r = std::sqrt(rsq);
    const double argument = 2.0 * r / cutoff - 1.0;
    const double prefactor = qq * data.charge[j] / r;
    forcecoul = prefactor * polynomial(fc, nf, argument);
    if (special_coul[special] < 1.0) forcecoul -= (1.0 - special_coul[special]) * prefactor;
    if (energy) {
      value.ecoul = prefactor * polynomial(ec, ne, argument);
      if (special_coul[special] < 1.0) value.ecoul -= (1.0 - special_coul[special]) * prefactor;
      value.forcecoul = forcecoul;
    }
  }
  if (rsq < data.cut_ljsq[type]) {
    const double r6inv = r2inv * r2inv * r2inv;
    forcelj = r6inv * (data.lj1[type] * r6inv - data.lj2[type]) * special_lj[special];
    if (energy)
      value.evdwl = (r6inv * (data.lj3[type] * r6inv - data.lj4[type]) - data.offset[type]) *
          special_lj[special];
  }
  value.fpair = (forcecoul + forcelj) * r2inv;
  return value;
}

struct Tally {
  double force[natoms][3]{};
  double energy = 0.0, virial[6]{}, correction = 0.0;
  double atom_energy[natoms]{}, atom_virial[natoms][6]{};
};

// Reference totals use each pair's ownership weight directly.  The SIMD side
// below uses neighbor-order writes and i-force registers as the Pair caller.
Tally scalar_tally(const Data &data, const std::vector<int> &entries, int count,
                   const double *fc, int nf, const double *ec, int ne,
                   bool energy, bool newton, int ev_mode)
{
  Tally result;
  for (int k = 0; k < count; ++k) {
    const int j = static_cast<unsigned>(entries[k]) & neighbor_mask;
    const PairValue value = scalar_pair(data, entries[k], fc, nf, ec, ne, energy);
    if (!value.active) continue;
    const bool own_j = newton || j < nlocal;
    const double weight = own_j ? 1.0 : 0.5;
    for (int d = 0; d < 3; ++d) {
      result.force[0][d] += value.delta[d] * value.fpair;
      if (own_j) result.force[j][d] -= value.delta[d] * value.fpair;
    }
    const bool eflag = ev_mode == 1 || ev_mode == 3;
    const bool scaled = ev_mode >= 2;
    if (eflag) {
      const double pair_energy = value.ecoul + value.evdwl;
      result.energy += weight * pair_energy;
      result.atom_energy[0] += 0.5 * pair_energy;
      if (own_j) result.atom_energy[j] += 0.5 * pair_energy;
    }
    if (scaled && value.coul) result.correction += weight * (value.ecoul - value.forcecoul) / 3.0;
    if (ev_mode) {
      const double *d = value.delta.data();
      const double v[6] = {d[0]*d[0]*value.fpair, d[1]*d[1]*value.fpair, d[2]*d[2]*value.fpair,
                            d[0]*d[1]*value.fpair, d[0]*d[2]*value.fpair, d[1]*d[2]*value.fpair};
      for (int m = 0; m < 6; ++m) {
        result.virial[m] += weight * v[m];
        result.atom_virial[0][m] += 0.5 * v[m];
        if (own_j) result.atom_virial[j][m] += 0.5 * v[m];
      }
    }
  }
  return result;
}

void compare_tally(const Tally &got, const Tally &want)
{
  close(got.energy, want.energy, "global energy");
  close(got.correction, want.correction, "scaled virial correction");
  for (int m = 0; m < 6; ++m) close(got.virial[m], want.virial[m], "global virial");
  for (int j = 0; j < natoms; ++j) {
    close(got.atom_energy[j], want.atom_energy[j], "atom energy");
    for (int d = 0; d < 3; ++d) close(got.force[j][d], want.force[j][d], "ordered Newton scatter");
    for (int m = 0; m < 6; ++m) close(got.atom_virial[j][m], want.atom_virial[j][m], "atom virial");
  }
}

#ifdef RBDMK_PAIR_HAVE_AVX512
template <bool ENERGY>
RBDMK_PAIR_TGT_AVX512 void check_case(const Data &data, int ntypes, int scenario, int count,
                                    const double *fc, int nf, const double *ec, int ne)
{
  ++cases;
  context = {ntypes, scenario, count, nf, ne, ENERGY, -1};
  // Only count entries are present.  The count=0 pointer still addresses a
  // poison index; masked loads/gathers must suppress it completely.
  std::vector<int> entries(std::max(1, count), static_cast<int>(neighbor_mask));
  RbdmkPairInput8 original{};
  for (int k = 0; k < count; ++k) {
    const int j = neighbors[k], t = data.type[j], special = (k + scenario) % 4;
    entries[k] = static_cast<int>(static_cast<unsigned>(j) |
                                 (static_cast<unsigned>(special) << special_bits));
    original.dx[k] = data.x[0][0] - data.x[j][0];
    original.dy[k] = data.x[0][1] - data.x[j][1];
    original.dz[k] = data.x[0][2] - data.x[j][2];
    original.cutsq[k] = data.cutsq[t];
    original.cut_ljsq[k] = data.cut_ljsq[t];
    original.qj[k] = data.charge[j];
    original.special_coul[k] = special_coul[special];
    original.special_lj[k] = special_lj[special];
    original.lj1[k] = data.lj1[t]; original.lj2[k] = data.lj2[t];
    if (ENERGY) {
      original.lj3[k] = data.lj3[t]; original.lj4[k] = data.lj4[t];
      original.offset[k] = data.offset[t];
    }
  }
  const __mmask8 present = static_cast<__mmask8>((1u << count) - 1u);
  const __m256i encoded = _mm256_maskz_loadu_epi32(present, entries.data());
  const __m256i indices = _mm256_and_si256(encoded, _mm256_set1_epi32(neighbor_mask));
  RbdmkPairVectorInput8 vector;
  vector.dx = _mm512_load_pd(original.dx);
  vector.dy = _mm512_load_pd(original.dy);
  vector.dz = _mm512_load_pd(original.dz);
  const RbdmkPairRows8 rows = rbdmk_pair_rows8<ENERGY>(ntypes, data.cutsq.data(), data.cut_ljsq.data(),
      data.lj1.data(), data.lj2.data(), data.lj3.data(), data.lj4.data(), data.offset.data());
  std::feclearexcept(FE_ALL_EXCEPT);
  rbdmk_pair_metadata8<ENERGY, special_bits>(encoded, indices, present, data.type.data(),
      data.charge.data(), rows, _mm512_maskz_loadu_pd(0x0f, special_coul),
      _mm512_maskz_loadu_pd(0x0f, special_lj), vector);
  const int metadata_exceptions = std::fetestexcept(FE_INVALID | FE_DIVBYZERO);
  RbdmkPairInput8 selected{};
  _mm512_store_pd(selected.cutsq, vector.cutsq);
  _mm512_store_pd(selected.cut_ljsq, vector.cut_ljsq);
  _mm512_store_pd(selected.qj, vector.qj);
  _mm512_store_pd(selected.special_coul, vector.special_coul);
  _mm512_store_pd(selected.special_lj, vector.special_lj);
  _mm512_store_pd(selected.lj1, vector.lj1);
  _mm512_store_pd(selected.lj2, vector.lj2);
  if (ENERGY) {
    _mm512_store_pd(selected.lj3, vector.lj3);
    _mm512_store_pd(selected.lj4, vector.lj4);
    _mm512_store_pd(selected.offset, vector.offset);
  }
  for (int k = 0; k < 8; ++k) {
    context.lane = k;
    close(selected.qj[k], original.qj[k], "selected charge", 0.0);
    close(selected.cutsq[k], original.cutsq[k], "selected combined cutoff", 0.0);
    close(selected.cut_ljsq[k], original.cut_ljsq[k], "selected LJ cutoff", 0.0);
    close(selected.lj1[k], original.lj1[k], "selected LJ force12", 0.0);
    close(selected.lj2[k], original.lj2[k], "selected LJ force6", 0.0);
    close(selected.special_coul[k], k < count ? original.special_coul[k] : special_coul[0],
          "selected Coulomb special factor", 0.0);
    close(selected.special_lj[k], k < count ? original.special_lj[k] : special_lj[0],
          "selected LJ special factor", 0.0);
    if (ENERGY) {
      close(selected.lj3[k], original.lj3[k], "selected LJ energy12", 0.0);
      close(selected.lj4[k], original.lj4[k], "selected LJ energy6", 0.0);
      close(selected.offset[k], original.offset[k], "selected LJ offset", 0.0);
    }
  }
  const int validation_exceptions = std::fetestexcept(FE_INVALID | FE_DIVBYZERO);
  // Keep the union of all exceptions covered by the original assertion, while
  // clearing sticky flags here identifies the arithmetic stage independently.
  std::feclearexcept(FE_ALL_EXCEPT);
  RbdmkPairOutput8 got{}, old{};
  if (nf == 9 && ne == 10)
    rbdmk_pair_compute_vec8<ENERGY, 9, 10>(vector, count, cutoff*cutoff, 1.0/cutoff,
                                        qq, fc, nf, ec, ne, got);
  else
    rbdmk_pair_compute_vec8<ENERGY>(vector, count, cutoff*cutoff, 1.0/cutoff,
                                  qq, fc, nf, ec, ne, got);
  const int compute_exceptions = std::fetestexcept(FE_INVALID | FE_DIVBYZERO);
  if (metadata_exceptions | validation_exceptions | compute_exceptions) {
    context.lane = -1;
    if (exception_failures < 8) {
      print_context("EXCEPTION");
      std::fprintf(stderr, "metadata=0x%x validation=0x%x compute=0x%x invalid=0x%x divzero=0x%x active=0x%x coul=0x%x\n",
                   metadata_exceptions, validation_exceptions, compute_exceptions,
                   FE_INVALID, FE_DIVBYZERO, got.active, got.coul_active);
    }
    ++exception_failures;
    ++exceptions_by_count[count];
    ++failures;
  }
  rbdmk_pair_compute8<ENERGY>(original, count, cutoff*cutoff, 1.0/cutoff,
                            qq, fc, nf, ec, ne, old);
  unsigned active = 0, coul = 0;
  for (int k = 0; k < 8; ++k) {
    context.lane = k;
    PairValue expected{};
    if (k < count) expected = scalar_pair(data, entries[k], fc, nf, ec, ne, ENERGY);
    if (expected.active) active |= 1u << k;
    if (expected.coul) coul |= 1u << k;
    close(got.fpair[k], expected.fpair, "independent scalar force");
    close(got.forcecoul[k], expected.forcecoul, "independent Coulomb force");
    close(got.ecoul[k], expected.ecoul, "independent Coulomb energy");
    close(got.evdwl[k], expected.evdwl, "independent LJ energy");
    // Shared arithmetic must be bitwise identical for correctly selected
    // metadata, including zero/special factors and the masked tail lanes.
    if (got.fpair[k] != old.fpair[k] || got.ecoul[k] != old.ecoul[k] ||
        got.forcecoul[k] != old.forcecoul[k] || got.evdwl[k] != old.evdwl[k]) {
      if (bitwise_failures < 8) {
        print_context("BITWISE");
        std::fprintf(stderr, "fpair=%a/%a [%016llx/%016llx] ecoul=%a/%a [%016llx/%016llx] forcecoul=%a/%a [%016llx/%016llx] evdwl=%a/%a [%016llx/%016llx]\n",
                     got.fpair[k], old.fpair[k], bits(got.fpair[k]), bits(old.fpair[k]),
                     got.ecoul[k], old.ecoul[k], bits(got.ecoul[k]), bits(old.ecoul[k]),
                     got.forcecoul[k], old.forcecoul[k], bits(got.forcecoul[k]), bits(old.forcecoul[k]),
                     got.evdwl[k], old.evdwl[k], bits(got.evdwl[k]), bits(old.evdwl[k]));
      }
      ++bitwise_failures;
      ++failures;
    }
  }
  if (got.active != active || got.coul_active != coul ||
      got.active != old.active || got.coul_active != old.coul_active) {
    context.lane = -1;
    if (mask_failures < 8) {
      print_context("MASK");
      std::fprintf(stderr, "active got/old/reference=0x%x/0x%x/0x%x coul=0x%x/0x%x/0x%x\n",
                   got.active, old.active, active, got.coul_active, old.coul_active, coul);
    }
    ++mask_failures;
    ++failures;
  }

  for (int newton = 0; newton <= 1; ++newton)
    for (int mode = 0; mode <= 3; ++mode) {
      if (!ENERGY && mode) continue;
      Tally result;
      double i_force[3]{};
      for (int k = 0; k < count; ++k) {
        if (!(got.active & (1u << k))) continue;
        const int j = static_cast<unsigned>(entries[k]) & neighbor_mask;
        const bool own_j = newton || j < nlocal;
        const double delta[3] = {original.dx[k], original.dy[k], original.dz[k]};
        for (int d = 0; d < 3; ++d) {
          const double force = delta[d] * got.fpair[k];
          i_force[d] += force;
          if (own_j) result.force[j][d] -= force;
        }
        const bool eflag = mode == 1 || mode == 3;
        if (eflag) {
          const double half = 0.5 * (got.ecoul[k] + got.evdwl[k]);
          result.atom_energy[0] += half;
          result.energy += half;
          if (own_j) { result.atom_energy[j] += half; result.energy += half; }
        }
        if (mode >= 2 && (got.coul_active & (1u << k))) {
          const double half = (got.ecoul[k] - got.forcecoul[k]) / 6.0;
          result.correction += half;
          if (own_j) result.correction += half;
        }
        if (mode) {
          const double v[6] = {delta[0]*delta[0]*got.fpair[k], delta[1]*delta[1]*got.fpair[k],
                              delta[2]*delta[2]*got.fpair[k], delta[0]*delta[1]*got.fpair[k],
                              delta[0]*delta[2]*got.fpair[k], delta[1]*delta[2]*got.fpair[k]};
          for (int m = 0; m < 6; ++m) {
            result.atom_virial[0][m] += 0.5*v[m]; result.virial[m] += 0.5*v[m];
            if (own_j) { result.atom_virial[j][m] += 0.5*v[m]; result.virial[m] += 0.5*v[m]; }
          }
        }
      }
      for (int d = 0; d < 3; ++d) result.force[0][d] += i_force[d];
      compare_tally(result, scalar_tally(data, entries, count, fc, nf, ec, ne, ENERGY, newton, mode));
      if (newton)
        for (int d = 0; d < 3; ++d) {
          double momentum = 0.0;
          for (int j = 0; j < natoms; ++j) momentum += result.force[j][d];
          close(momentum, 0.0, "Newton momentum", 1e-10);
        }
    }
}
#endif
} // namespace

int main()
{
  if (!rbdmk_pair_avx512_supported()) {
    std::puts("SKIP: AVX-512 unavailable");
    return 77;
  }
#ifdef RBDMK_PAIR_HAVE_AVX512
  double fc[16], ec[16];
  for (int k = 0; k < 16; ++k) {
    fc[k] = (k % 2 ? -1.0 : 1.0) / (k + 1.0);
    ec[k] = (k % 2 ? 1.0 : -1.0) / (k + 2.0);
  }
  const int types[] = {1, 2, 7, 8, 13};
  const int lengths[] = {1, 4, 9, 13};
  for (int ntypes : types)
    for (int scenario = 0; scenario < 6; ++scenario) {
      const Data data(ntypes, scenario);
      for (int count = 0; count <= 8; ++count)
        for (int nf : lengths) {
          check_case<false>(data, ntypes, scenario, count, fc, nf, ec, nf + 1);
          check_case<true>(data, ntypes, scenario, count, fc, nf, ec, nf + 1);
        }
    }
  std::printf("%s pair metadata packing: %d cases, %d failures, max scaled error %.3g\n",
              failures ? "FAIL" : "PASS", cases, failures, max_error);
  std::printf("Failure classes: close=%d exception=%d bitwise=%d mask=%d\n",
              close_failures, exception_failures, bitwise_failures, mask_failures);
  std::printf("Exception cases by neighbor count:");
  for (int count = 0; count <= 8; ++count) std::printf(" %d:%d", count, exceptions_by_count[count]);
  std::printf("\n");
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
#else
  return 77;
#endif
}
