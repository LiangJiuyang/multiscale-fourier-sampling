#!/usr/bin/env python3
"""§17 attribution summary for bench_leafiface.cpp's CSV output.

Fits t = a*msgs + b*bytes + c (simple least squares, numpy) per comm phase
across the whole sweep, so the four candidates tree_revise.md sec17 names --
alpha*messages, packing, schedule rebuild, network bandwidth -- are read off as
regression coefficients rather than guessed from a whole-step number. Memory
allocation is reported from the RSS columns directly (bench_leafiface.cpp's
header explains why a malloc-count hook was not built).

THE GLOBAL FIT (across every K,C,width row at once) IS COLLINEAR, AND THE
COLLINEARITY IS A PROPERTY OF C, NOT OF K. bench_leafiface.cpp's group/leader
construction makes message count a function of C ALONE: inj_msgs/scat_msgs are
EXACTLY CONSTANT across every K and every width within a fixed C (verified
directly in the archived CSVs -- e.g. np=32: C=1->128, C=2->224, C=4->368,
C=8->632 msgs, with zero spread over 175 rows per C). K only ever moves bytes
(payload size), never messages. So the global fit's (msgs, bytes) design
matrix is collinear whenever the sweep pools rows across DIFFERENT C values
(both columns move together, one point per C), not because K secretly
correlates with message count -- it never does. `per_c_slice_fits()` below
exploits that: HELD AT ONE C, msgs is a constant, so a regression of wait time
on bytes ALONE (no msgs term -- there is nothing for it to explain within the
slice) has its message-driven cost folded entirely into the intercept. Reading
that intercept off across the (small, C-indexed, msgs-orthogonal) set of C
slices then gives a clean two-point-type estimate of alpha (ms/message) via
Delta(intercept)/Delta(msgs), decoupled from the bytes slope by construction
rather than by hoping a single global regression manages to separate them.

Usage:
    python3 parse_leafiface.py leafiface_np32.csv [leafiface_np96.csv ...]

Each file is reported separately (the coefficients are per-np, since alpha and
the bandwidth term can both depend on how many ranks share the node/network),
then a combined table is printed if more than one file is given.
"""
import csv
import sys
from typing import Dict, List

import numpy as np


CYCLE_FLOAT_COLS = [
    "topo_fill_ms", "inj_pack_ms", "inj_wait_postplus_ms", "inj_unpack_ms",
    "inj_local_ms", "scat_pack_ms", "scat_wait_postplus_ms", "scat_unpack_ms",
    "scat_local_ms", "cycle_total_ms", "meas_producers_avg",
    "sched_build_ms", "sched_rebuild_ms",
]
CYCLE_INT_COLS = [
    "np", "K", "C", "p", "repeat", "cycles", "inj_msgs", "inj_bytes",
    "inj_peers", "scat_msgs", "scat_bytes", "scat_peers", "touched_leaves",
    "owned_leaves", "meas_producers_max", "rss_before_kb", "rss_after_kb",
]


def load_rows(path: str) -> List[Dict]:
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("mode") != "cycle":
                continue
            for c in CYCLE_INT_COLS:
                row[c] = int(row[c])
            for c in CYCLE_FLOAT_COLS:
                row[c] = float(row[c])
            rows.append(row)
    return rows


def median_group(rows: List[Dict], keys, value_col: str) -> Dict:
    """median(value_col) per distinct key tuple, collapsing the repeat axis."""
    buckets: Dict[tuple, List[float]] = {}
    for r in rows:
        k = tuple(r[c] for c in keys)
        buckets.setdefault(k, []).append(r[value_col])
    return {k: float(np.median(v)) for k, v in buckets.items()}


def lstsq_fit(rows: List[Dict], y_col: str, msgs_cols, bytes_cols):
    """t (ms) ~ a*msgs + b*(bytes/1e6) + c. Returns (a, b, c, r2, resid_rms)."""
    y = np.array([r[y_col] for r in rows], dtype=float)
    msgs = np.array([sum(r[c] for c in msgs_cols) for r in rows], dtype=float)
    mbytes = np.array([sum(r[c] for c in bytes_cols) for r in rows], dtype=float) / 1e6
    A = np.column_stack([msgs, mbytes, np.ones_like(y)])
    coef, resid_sumsq, rank, _sv = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    resid = y - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) or 1.0
    r2 = 1.0 - ss_res / ss_tot
    rms = float(np.sqrt(np.mean(resid ** 2)))
    return coef[0], coef[1], coef[2], r2, rms, (rank < A.shape[1])


def _lstsq_1d(x: np.ndarray, y: np.ndarray):
    """y ~ slope*x + intercept. Returns (slope, intercept, r2, rms)."""
    A = np.column_stack([x, np.ones_like(x)])
    coef, _resid, _rank, _sv = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    resid = y - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) or 1.0
    r2 = 1.0 - ss_res / ss_tot
    rms = float(np.sqrt(np.mean(resid ** 2)))
    return float(coef[0]), float(coef[1]), r2, rms


def per_c_slice_fits(rows: List[Dict], y_col: str, msgs_col: str, bytes_col: str):
    """The clean-identification fit the msgs-constant-per-C design enables.

    Stage 1 (per C): msgs is a CONSTANT within the slice (asserted, not
    assumed -- see module docstring), so y ~ b*bytes + c0 isolates the
    bandwidth slope b with the message-driven cost folded into c0 alone.
    Stage 2 (across the C values): c0(C) ~ alpha*msgs(C) + c1 turns the
    per-slice intercepts into a single alpha (ms/message) estimate, decoupled
    from bytes by construction (bytes was already regressed out in stage 1).

    Returns (per_c: {C: dict(msgs, beta_bw, intercept, r2, rms, n)},
             alpha, c1, alpha_r2) -- alpha_r2 is None if fewer than 2 distinct
    C values are present (nothing to fit stage 2 against).
    """
    by_c: Dict[int, List[Dict]] = {}
    for r in rows:
        by_c.setdefault(r["C"], []).append(r)

    per_c = {}
    for c_val, crows in sorted(by_c.items()):
        msgs_vals = {r[msgs_col] for r in crows}
        if len(msgs_vals) != 1:
            # The clean identification requires this; if it ever breaks (a
            # future sweep config, a schedule change under test), fall back
            # to reporting the spread rather than silently averaging over it.
            msgs_repr = float(np.median(list(msgs_vals)))
            msgs_note = f"NOT CONSTANT within C={c_val}: {sorted(msgs_vals)}"
        else:
            msgs_repr = float(next(iter(msgs_vals)))
            msgs_note = ""
        bytes_arr = np.array([r[bytes_col] for r in crows], dtype=float) / 1e6
        y_arr = np.array([r[y_col] for r in crows], dtype=float)
        beta, c0, r2, rms = _lstsq_1d(bytes_arr, y_arr)
        per_c[c_val] = dict(msgs=msgs_repr, beta_bw=beta, intercept=c0, r2=r2, rms=rms,
                            n=len(crows), note=msgs_note)

    alpha = c1 = alpha_r2 = None
    c_vals = sorted(per_c.keys())
    if len(c_vals) >= 2:
        msgs_arr = np.array([per_c[c]["msgs"] for c in c_vals], dtype=float)
        icpt_arr = np.array([per_c[c]["intercept"] for c in c_vals], dtype=float)
        alpha, c1, alpha_r2, _rms = _lstsq_1d(msgs_arr, icpt_arr)
    return per_c, alpha, c1, alpha_r2


def print_per_c_slice_fits(rows: List[Dict], label: str, y_col: str, msgs_col: str,
                           bytes_col: str) -> None:
    per_c, alpha, c1, alpha_r2 = per_c_slice_fits(rows, y_col, msgs_col, bytes_col)
    print(f"\nper-C slice fit for {label} ({y_col} ~ beta_bw*(({bytes_col})/1e6) + intercept, "
          f"msgs held constant within each C):")
    print(f"{'C':>4} {'msgs':>6} {'n':>4} {'beta_bw(ms/MB)':>15} {'intercept(ms)':>14} "
          f"{'R^2':>7} {'rms_ms':>9}  note")
    for c_val in sorted(per_c.keys()):
        d = per_c[c_val]
        print(f"{c_val:4d} {d['msgs']:6.0f} {d['n']:4d} {d['beta_bw']:15.5f} "
              f"{d['intercept']:14.5f} {d['r2']:7.3f} {d['rms']:9.5f}  {d['note']}")
    if alpha is not None:
        print(f"  stage 2 (intercept vs msgs across the {len(per_c)} C slices): "
              f"alpha = {alpha:.6f} ms/msg, fixed cost c1 = {c1:.5f} ms, R^2 = {alpha_r2:.3f}")
    else:
        print("  stage 2 skipped: fewer than 2 distinct C values in this file")


def report_file(path: str) -> Dict:
    rows = load_rows(path)
    if not rows:
        print(f"{path}: no 'cycle' rows found (verify mode output? empty run?)")
        return {}
    np_val = rows[0]["np"]
    print(f"\n=== {path}  (np={np_val}, {len(rows)} cycle rows) ===")

    # ---- per-phase alpha*messages + bandwidth*bytes fits -------------------
    fits = {}
    specs = [
        ("inj_wait", "inj_wait_postplus_ms", ["inj_msgs"], ["inj_bytes"]),
        ("scat_wait", "scat_wait_postplus_ms", ["scat_msgs"], ["scat_bytes"]),
        ("inj_pack", "inj_pack_ms", ["inj_msgs"], ["inj_bytes"]),
        ("inj_unpack", "inj_unpack_ms", ["inj_msgs"], ["inj_bytes"]),
        ("scat_pack", "scat_pack_ms", ["scat_msgs"], ["scat_bytes"]),
        ("scat_unpack", "scat_unpack_ms", ["scat_msgs"], ["scat_bytes"]),
        ("cycle_total", "cycle_total_ms", ["inj_msgs", "scat_msgs"],
         ["inj_bytes", "scat_bytes"]),
    ]
    print(f"{'phase':<12} {'a=ms/msg':>12} {'b=ms/MB':>12} {'c=ms':>10} "
          f"{'R^2':>7} {'rms_ms':>9}  note")
    for name, ycol, mcols, bcols in specs:
        a, b, c, r2, rms, rank_deficient = lstsq_fit(rows, ycol, mcols, bcols)
        note = "RANK-DEFICIENT DESIGN (collinear columns)" if rank_deficient else ""
        print(f"{name:<12} {a:12.5f} {b:12.5f} {c:10.5f} {r2:7.3f} {rms:9.5f}  {note}")
        fits[name] = dict(a=a, b=b, c=c, r2=r2, rms=rms)

    # ---- clean identification: per-C slice fits (msgs constant within C) ---
    # This is the fit the sweep design actually supports cleanly -- see the
    # module docstring for why the table above cannot separate alpha*msgs from
    # bandwidth*bytes reliably (both move together once rows are pooled across
    # C), while this can (msgs is a constant within a slice, by construction
    # and verified below).
    alpha_estimates = {}
    for label, ycol, mcol, bcol in [
        ("inject", "inj_wait_postplus_ms", "inj_msgs", "inj_bytes"),
        ("scatter", "scat_wait_postplus_ms", "scat_msgs", "scat_bytes"),
    ]:
        print_per_c_slice_fits(rows, label, ycol, mcol, bcol)
        per_c, alpha, c1, alpha_r2 = per_c_slice_fits(rows, ycol, mcol, bcol)
        alpha_estimates[label] = dict(alpha=alpha, c1=c1, r2=alpha_r2, per_c=per_c)

    # ---- schedule rebuild vs K,C --------------------------------------------
    rebuild = median_group(rows, ["K", "C"], "sched_rebuild_ms")
    build = median_group(rows, ["K", "C"], "sched_build_ms")
    print("\nschedule rebuild/build cost (median ms), by (K,C):")
    print(f"{'K':>6} {'C':>4} {'build_ms':>10} {'rebuild_ms':>11}")
    for (k, c) in sorted(rebuild.keys()):
        print(f"{k:6d} {c:4d} {build[(k, c)]:10.5f} {rebuild[(k, c)]:11.5f}")

    # ---- memory: RSS delta (the allocation proxy) ---------------------------
    deltas = [r["rss_after_kb"] - r["rss_before_kb"] for r in rows]
    print(f"\nRSS delta across the timed loop (KB): median {np.median(deltas):.1f}, "
          f"p90 {np.percentile(deltas, 90):.1f}, max {np.max(deltas):.1f} "
          f"(near-zero is expected: buffers are grow-once, see file header)")

    # ---- attribution headline: which phase dominates the measured cycle ----
    frac_cols = {
        "pack": ["inj_pack_ms", "scat_pack_ms"],
        "wait(post+wait)": ["inj_wait_postplus_ms", "scat_wait_postplus_ms"],
        "unpack": ["inj_unpack_ms", "scat_unpack_ms"],
        "fill(topology)": ["topo_fill_ms"],
    }
    fracs = {}
    for name, cols in frac_cols.items():
        vals = [sum(r[c] for c in cols) / max(r["cycle_total_ms"], 1e-12) for r in rows]
        fracs[name] = float(np.median(vals))
    total_frac = sum(fracs.values())
    print("\nmedian share of cycle_total_ms, by phase (each is median(phase/total) taken "
          "independently per row, so they need not sum to 1 -- Jensen's inequality plus "
          "per-row noise; the informative number is which one is largest, not the total):")
    for name, v in sorted(fracs.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<18} {v:6.1%}")
    dominant = max(fracs, key=fracs.get)
    print(f"  (sum of independently-medianed shares: {total_frac:.1%})")
    print(f"-> largest median share: {dominant} ({fracs[dominant]:.1%})")

    # bandwidth vs latency regime check: among rows with C>=4 (several real
    # messages), does wait time track bytes/msg more than msgs alone?
    hi = [r for r in rows if r["C"] >= 4 and r["inj_msgs"] > 0]
    if hi:
        bpm = [r["inj_bytes"] / r["inj_msgs"] for r in hi]
        wpm = [r["inj_wait_postplus_ms"] / r["inj_msgs"] for r in hi]
        corr = float(np.corrcoef(bpm, wpm)[0, 1]) if len(hi) > 1 else float("nan")
        print(f"\namong C>=4 rows: corr(bytes/msg, inj_wait_ms/msg) = {corr:.3f} "
              "(closer to 1 => bandwidth-limited; closer to 0 => latency/alpha-limited)")

    return dict(fits=fits, fracs=fracs, dominant=dominant, np=np_val,
               alpha_estimates=alpha_estimates)


def main(argv: List[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    summaries = [report_file(p) for p in argv[1:]]
    summaries = [s for s in summaries if s]
    if len(summaries) > 1:
        print("\n=== cross-np summary ===")
        print(f"{'np':>6} {'dominant phase':<18} {'share':>7} "
              f"{'alpha_inj(ms/msg)':>18} {'alpha_scat(ms/msg)':>19}")
        for s in summaries:
            ai = s["alpha_estimates"]["inject"]["alpha"]
            asc = s["alpha_estimates"]["scatter"]["alpha"]
            ai_s = f"{ai:.5f}" if ai is not None else "n/a"
            asc_s = f"{asc:.5f}" if asc is not None else "n/a"
            print(f"{s['np']:6d} {s['dominant']:<18} {s['fracs'][s['dominant']]:7.1%} "
                  f"{ai_s:>18} {asc_s:>19}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
