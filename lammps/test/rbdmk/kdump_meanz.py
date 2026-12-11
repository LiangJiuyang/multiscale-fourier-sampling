#!/usr/bin/env python3
"""Gate B (hybrid DMK Phase 1): the SAMPLED near estimator is unbiased against the EXACT grid level.

  kdump_meanz.py SAMPLED_PREFIX EXACT_PREFIX NREP [SAMPLED_LOG EXACT_LOG]

Reads RBDMK_KDUMP dumps <prefix>.r0.s<k>, k = 1..NREP (in.gridtest's `run 0` loop resets the
timestep to the rep index, so rep k is step k), from two runs of the SAME frozen configuration:
a sampled arm (e.g. head 6 pN 120 near sampled) and a `near exact` arm.

PAIRED, NOT AGAINST ONE EXACT DUMP. Both arms draw the far batch from the timestep, so at every
step k they carry the SAME far field. The paired difference d_k = F_sampled,k - F_exact,k therefore
holds only the near-field sampling error (plus the deterministic FP32 channel difference, ~1e-5
relative), and the far-field draw-to-draw noise -- which a single exact dump would leave in the
comparison, inflating or biasing z -- cancels exactly. Per atom and component:
  z = mean_k(d_k) / (sd_k(d_k) / sqrt(NREP))
PASS iff the fraction of |z| > 3 is <= 0.5 % and the mean z over all components is within +-0.05.
The k-space energy is z-tested the same way (from the dump headers) and printed, not gated.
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
        sys.exit(f'kdump_meanz: {fn}: not an RBDMK_KDUMP file')
    return e, f


def main(a):
    sp, ep, nrep = a[0], a[1], int(a[2])
    if nrep < 2:
        sys.exit('kdump_meanz: need NREP >= 2')
    tags = None
    s1 = s2 = None
    de = []
    for k in range(1, nrep + 1):
        es, fs = read(f'{sp}.r0.s{k}')
        ee, fe = read(f'{ep}.r0.s{k}')
        if tags is None:
            tags = sorted(fs)
            n = len(tags)
            s1 = [0.0] * (3 * n)
            s2 = [0.0] * (3 * n)
        if sorted(fs) != tags or sorted(fe) != tags:
            sys.exit(f'kdump_meanz: rep {k}: atom tags differ')
        for j, t in enumerate(tags):
            a_, b_ = fs[t], fe[t]
            for c in range(3):
                d = a_[c] - b_[c]
                s1[3 * j + c] += d
                s2[3 * j + c] += d * d
        de.append(es - ee)
    zs = []
    nzero = 0
    for i in range(len(s1)):
        m = s1[i] / nrep
        var = (s2[i] - nrep * m * m) / (nrep - 1)
        if var <= 0.0:
            nzero += 1
            continue
        zs.append(m / math.sqrt(var / nrep))
    nz = len(zs)
    frac = sum(1 for z in zs if abs(z) > 3.0) / nz
    zbar = sum(zs) / nz
    zrms = math.sqrt(sum(z * z for z in zs) / nz)
    me = sum(de) / nrep
    se = math.sqrt(sum((x - me) ** 2 for x in de) / (nrep - 1) / nrep)
    ze = me / se if se > 0 else float('nan')
    print(f'GATEB N={len(tags)} components={nz} (zero-variance skipped {nzero}) nrep={nrep}')
    print(f'GATEB force z: frac(|z|>3) = {100 * frac:.3f} %  (normal: 0.270 %)  mean z = {zbar:+.4f}  rms z = {zrms:.4f}')
    print(f'GATEB energy: mean(E_s - E_x) = {me:+.6e} kcal/mol, s.e. {se:.3e}, z = {ze:+.3f}')
    ok = frac <= 0.005 and abs(zbar) <= 0.05
    print(f'GATEB {"PASS" if ok else "FAIL"} (frac(|z|>3) <= 0.5 %, |mean z| <= 0.05)')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
