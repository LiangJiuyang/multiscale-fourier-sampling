#!/usr/bin/env python3
"""Compare two RBDMK_KDUMP k-space dumps per atom (hybrid DMK Phase 1, Gate A).

  kdump_compare.py REF TEST [--fmax B] [--frms B] [--fnorm R]

Dump format (rbdmk.cpp compute(), RBDMK_KDUMP=<prefix> -> <prefix>.r<rank>.s<step>):
  # rbdmk kspace dump: natoms=<n> head=<fp32|fp64-oracle> [grid=<fp32|fp64-oracle>] energy=<qscale*U>
  (grid= only under `near exact`: the near channel is then the grid, and this names its precision)
  <tag> <fx> <fy> <fz>          (qscale * k-space force, kcal/mol/A, %.17e)

Metrics are test_grid.cpp's compare() (the Spike-B / Task 2 metrics), on the per-atom force
VECTOR difference dF_i = F_test,i - F_ref,i, matched by atom tag:
  f_rms = sqrt( sum_i |dF_i|^2 / sum_i |F_ref,i|^2 )
  f_max = max_i |dF_i| / sqrt( sum_i |F_ref,i|^2 / N )
plus the absolute max/rms |dF| and the energy difference. By default the denominator is the
reference's TOTAL k-space force rms (far + near), the only magnitude the dump holds. test_grid's
bounds are relative to the NEAR-level force alone, which is smaller (L=80 cfg1: 0.612 vs 1.154
kcal/mol/A), so --fnorm R replaces the denominator by a given near-only rms R and the gate uses
that, the stricter reading. Both normalisations are always printed.

WHY THE FAR FIELD DOES NOT DILUTE THE NUMERATOR. in.gridtest fixes the timestep and the far batch
is seeded by the timestep (rbdmk_seed(step, ...)), so both arms draw the SAME far batch, accumulate
the SAME far forces first, and differ only in the near-field channel: dF is far-independent up to
double rounding. run_gridtest.sh asserts this by repeating the comparison at pF 1 and pF 200 and
requiring the two dF fields to agree (kdump_compare.py --ddiff).

  kdump_compare.py --ddiff REF1 TEST1 REF2 TEST2   max_i |dF1_i - dF2_i| (absolute), and its ratio to max|dF1|;
                                                  a second line DDIFF_RMS gives rms_i |dF1_i - dF2_i| (absolute)
"""
import math
import sys


def read(fn):
    e = None
    f = {}
    with open(fn) as fh:
        for line in fh:
            if line.startswith('#'):
                for tok in line.split():
                    if tok.startswith('energy='):
                        e = float(tok[7:])
                continue
            t = line.split()
            if len(t) == 4:
                f[int(t[0])] = (float(t[1]), float(t[2]), float(t[3]))
    if e is None or not f:
        sys.exit(f'kdump_compare: {fn}: not an RBDMK_KDUMP file')
    return e, f


def dfield(fr, ft):
    if fr.keys() != ft.keys():
        sys.exit('kdump_compare: the two dumps hold different atom tags')
    return {k: tuple(ft[k][a] - fr[k][a] for a in range(3)) for k in fr}


def main(a):
    if a and a[0] == '--ddiff':
        _, r1 = read(a[1]); _, t1 = read(a[2]); _, r2 = read(a[3]); _, t2 = read(a[4])
        d1, d2 = dfield(r1, t1), dfield(r2, t2)
        m = max(math.sqrt(sum((d1[k][i] - d2[k][i]) ** 2 for i in range(3))) for k in d1)
        m1 = max(math.sqrt(sum(v * v for v in d1[k])) for k in d1)
        print(f'DDIFF max|dF(arm1)-dF(arm2)| = {m:.3e} (abs)  max|dF(arm1)| = {m1:.3e}  ratio {m / m1:.3e}')
        r = math.sqrt(sum(sum((d1[k][i] - d2[k][i]) ** 2 for i in range(3)) for k in d1) / len(d1))
        print(f'DDIFF_RMS rms|dF(arm1)-dF(arm2)| {r:.6e} abs')
        return 0
    fmax_b = frms_b = fnorm = None
    files = []
    i = 0
    while i < len(a):
        if a[i] == '--fmax': fmax_b = float(a[i + 1]); i += 2
        elif a[i] == '--frms': frms_b = float(a[i + 1]); i += 2
        elif a[i] == '--fnorm': fnorm = float(a[i + 1]); i += 2
        else: files.append(a[i]); i += 1
    er, fr = read(files[0])
    et, ft = read(files[1])
    d = dfield(fr, ft)
    n = len(fr)
    dd = [sum(v * v for v in d[k]) for k in fr]
    rr = [sum(v * v for v in fr[k]) for k in fr]
    sd, sr = sum(dd), sum(rr)
    tot = math.sqrt(sr / n)
    print(f'N={n}  |F_ref| rms {tot:.6e}  |dF| rms {math.sqrt(sd / n):.3e} max {math.sqrt(max(dd)):.3e} (kcal/mol/A)')
    print(f'ENERGY ref {er:.12e} test {et:.12e} dE={et - er:.3e} rel {abs(et - er) / abs(er):.3e}')
    for name, den in (('total-kspace', tot), ('near-only', fnorm)):
        if den is None: continue
        print(f'FORCE[{name} rms {den:.6e}] f_rms={math.sqrt(sd / n) / den:.3e} '
              f'f_max={math.sqrt(max(dd)) / den:.3e}')
    den = fnorm if fnorm is not None else tot    # the gate uses --fnorm when given
    f_rms = math.sqrt(sd / n) / den
    f_max = math.sqrt(max(dd)) / den
    ok = True
    if fmax_b is not None and not f_max <= fmax_b: ok = False
    if frms_b is not None and not f_rms <= frms_b: ok = False
    if fmax_b is not None or frms_b is not None:
        print(f'{"PASS" if ok else "FAIL"} (bounds f_max <= {fmax_b}, f_rms <= {frms_b}, '
              f'{"near-only" if fnorm is not None else "total-kspace"} normalisation)')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
