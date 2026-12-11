#!/usr/bin/env python3
"""Analyze the explicit bounded PPPM campaign; no directory traversal."""
import csv
import json
import math
from pathlib import Path
import re
import statistics as stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "test/rbdmk/build-pppm-comparison"
manifest = json.loads((OUT / "manifest.json").read_text())


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_snapshot(method, sample):
    path = OUT / f"forces.{method}.s{sample}.dump"
    lines = path.read_text().splitlines()
    assert lines[0] == "ITEM: TIMESTEP" and int(lines[1]) == sample, path
    assert lines[2] == "ITEM: NUMBER OF ATOMS" and int(lines[3]) == 8192, path
    assert lines[8] == "ITEM: ATOMS id type x y z fx fy fz", path
    assert len(lines) == 8192 + 9, path
    atoms = []
    forces = []
    for expected_id, line in enumerate(lines[9:], 1):
        fields = line.split()
        assert len(fields) == 8 and int(fields[0]) == expected_id, path
        values = [float(x) for x in fields[2:]]
        assert all(math.isfinite(x) for x in values), path
        atoms.append((expected_id, int(fields[1]), *values[:3]))
        forces.extend(values[3:])
    return atoms, forces


reference_atoms, reference = load_snapshot("ref9", 0)
reference_square = math.fsum(x * x for x in reference)
assert reference_square > 0
reference_rms = math.sqrt(reference_square / len(reference_atoms))


def error(forces):
    square = math.fsum((x - y) ** 2 for x, y in zip(forces, reference))
    return math.sqrt(square / len(reference_atoms)), math.sqrt(square / reference_square)


accuracy = []
accuracy_summary = {}
rbdmk_samples = {}
for method in ("ref7", "pppm_cut4", "pppm_cut8", "rbdmk_halo", "rbdmk_tree"):
    samples = []
    method_rows = []
    for sample in range(8 if method.startswith("rbdmk_") else 1):
        atoms, forces = load_snapshot(method, sample)
        assert atoms == reference_atoms, (method, sample, "configuration differs")
        absolute, relative = error(forces)
        row = dict(method=method, sample=sample, rms_vector_error=absolute,
                   relative_l2_error=relative)
        method_rows.append(row)
        accuracy.append(row)
        samples.append(forces)
    mean_force = [math.fsum(values) / len(samples) for values in zip(*samples)]
    mean_absolute, mean_relative = error(mean_force)
    accuracy_summary[method] = {
        "samples": len(samples),
        "median_relative_error": stats.median(r["relative_l2_error"] for r in method_rows),
        "min_relative_error": min(r["relative_l2_error"] for r in method_rows),
        "max_relative_error": max(r["relative_l2_error"] for r in method_rows),
        "mean_force_relative_error": mean_relative,
        "mean_force_absolute_error": mean_absolute,
    }
    if method.startswith("rbdmk_"):
        rbdmk_samples[method] = samples
write_csv("force_errors.csv", accuracy)
backend_difference = max(
    math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(halo, tree)) / reference_square)
    for halo, tree in zip(rbdmk_samples["rbdmk_halo"], rbdmk_samples["rbdmk_tree"]))

timings = []
for ranks in manifest["timing_ranks"]:
    for repeat in range(1, manifest["repeats"] + 1):
        for method in manifest["timing_methods"]:
            path = OUT / f"time.{method}.n{ranks}.r{repeat}.log"
            text = path.read_text()
            assert "ERROR:" not in text and "Total wall time:" in text, path
            loops = re.findall(r"Loop time of ([\d.eE+-]+) on (\d+) procs for (\d+) steps with (\d+) atoms", text)
            seconds, used_ranks, steps, atoms = loops[-1]
            assert (int(used_ranks), int(steps), int(atoms)) == (ranks, 400, 8192), path
            seconds = float(seconds)
            row = dict(method=method, ranks=ranks, repeat=repeat, loop_ms=seconds * 1000 / 400,
                       steps_per_second=400 / seconds)
            for section in ("Pair", "Kspace", "Comm", "Neigh"):
                line, = [line for line in text.splitlines() if line.startswith(section + " ") and "|" in line]
                row[section.lower() + "_ms"] = float(line.split("|")[2]) * 1000 / 400
            grids = re.findall(r"^\s+grid = (\d+) (\d+) (\d+)$", text, re.M)
            orders = re.findall(r"^\s+stencil order = (\d+)$", text, re.M)
            row["grid"] = "x".join(grids[-1]) if grids else ""
            row["order"] = int(orders[-1]) if orders else ""
            assert row["neigh_ms"] == 0, (path, "unexpected neighbor rebuild")
            timings.append(row)
write_csv("timings.csv", timings)

timing_summary = []
speedups = []
for ranks in manifest["timing_ranks"]:
    for method in manifest["timing_methods"]:
        group = [row for row in timings if row["ranks"] == ranks and row["method"] == method]
        timing_summary.append(dict(method=method, ranks=ranks,
            loop_median_ms=stats.median(r["loop_ms"] for r in group),
            loop_min_ms=min(r["loop_ms"] for r in group),
            loop_max_ms=max(r["loop_ms"] for r in group),
            pair_median_ms=stats.median(r["pair_ms"] for r in group),
            kspace_median_ms=stats.median(r["kspace_ms"] for r in group),
            steps_per_second=stats.median(r["steps_per_second"] for r in group),
            grid=group[0]["grid"], order=group[0]["order"]))
    for baseline in ("pppm_cut4", "pppm_cut8"):
        for method in ("rbdmk_halo", "rbdmk_tree"):
            ratios = []
            for repeat in range(1, 6):
                pair = {r["method"]: r["loop_ms"] for r in timings
                        if r["ranks"] == ranks and r["repeat"] == repeat}
                ratios.append(pair[baseline] / pair[method])
            speedups.append(dict(ranks=ranks, baseline=baseline, method=method,
                                 median=stats.median(ratios), minimum=min(ratios), maximum=max(ratios)))
write_csv("timing_summary.csv", timing_summary)
result = dict(reference_rms_force=reference_rms, accuracy=accuracy_summary,
              max_halo_tree_force_difference_relative_to_reference=backend_difference,
              timings=timing_summary, paired_speedups=speedups)
(OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
