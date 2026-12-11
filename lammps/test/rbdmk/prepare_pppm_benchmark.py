#!/usr/bin/env python3
"""Prepare project-local inputs only; does not launch LAMMPS or allocate cores."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "test/rbdmk/build-pppm-comparison"
if ROOT not in OUT.resolve().parents:
    raise SystemExit("Benchmark output must remain inside this project")
OUT.mkdir(exist_ok=True)
(OUT / "tmp").mkdir(exist_ok=True)

SYSTEM = """# Neutral 8192-charge frozen configuration with reproducible displacement.
units real
atom_style charge
boundary p p p
newton on
lattice custom 2.0 a1 1 0 0 a2 0 1 0 a3 0 0 1 &
        basis 0 0 0 basis 0.5 0.5 0.5
region cell block 0 32 0 32 0 32 units box
create_box 2 cell
create_atoms 1 box basis 1 1 basis 2 2
mass * 1.0
set type 1 charge 1.0
set type 2 charge -1.0
displace_atoms all random 0.1 0.1 0.1 539821 units box
"""
COMMON = """neighbor 0.5 bin
neigh_modify every 1 delay 0 check yes
thermo 50
thermo_style custom step atoms pe ecoul elong
thermo_modify format float %.17g
timestep 0.1
"""
TIMING = """velocity all set 0 0 0
fix integrate all nve
fix frozen all setforce 0 0 0
run 20 post no
timer full
run 400
"""
methods = {
    "rbdmk_halo": "pair_style coul/rbdmk 4\npair_coeff * *\n"
                  "kspace_style rbdmk 1e-4 8 16 40 40 head 4 exchange halo\n",
    "rbdmk_tree": "pair_style coul/rbdmk 4\npair_coeff * *\n"
                  "kspace_style rbdmk 1e-4 8 16 40 40 head 4 exchange tree\n",
    "pppm_cut4": "pair_style coul/long 4\npair_coeff * *\nkspace_style pppm 1e-4\n",
    "pppm_cut8": "pair_style coul/long 8\npair_coeff * *\nkspace_style pppm 1e-4\n",
}
for name, solver in methods.items():
    (OUT / f"in.time.{name}").write_text(SYSTEM + solver + COMMON + TIMING)

accuracy_methods = dict(methods)
for name, tolerance in (("ref7", "1e-7"), ("ref9", "1e-9")):
    accuracy_methods[name] = ("pair_style coul/long 8\npair_coeff * *\n"
                              "pair_modify table 0\n"
                              f"kspace_style pppm {tolerance}\nkspace_modify order 7\n")
for name, solver in accuracy_methods.items():
    content = SYSTEM + solver + COMMON
    samples = 8 if name.startswith("rbdmk_") else 1
    for sample in range(samples):
        filename = OUT / f"forces.{name}.s{sample}.dump"
        content += (f"reset_timestep {sample}\nrun 0 post no\n"
                    f'write_dump all custom "{filename}" id type x y z fx fy fz '
                    'modify sort id format float %.17g\n')
    (OUT / f"in.accuracy.{name}").write_text(content)

manifest = {
    "system": "8192 neutral charges; box 32^3; fixed displacements in [-0.1,0.1] per axis",
    "executable": str(ROOT / "test/rbdmk/build-lammps-perf/candidate/lmp"),
    "fft_backend": "KISS (existing production build)",
    "timing_methods": list(methods),
    "accuracy_methods": list(accuracy_methods),
    "timing_ranks": [4, 32], "accuracy_ranks": 32,
    "repeats": 5, "warmup_steps": 20, "timed_steps": 400,
    "max_cores": 32, "wall_limit_seconds": 1200,
    "warning": "RBDMK eps and PPPM tolerance do not imply matched force accuracy",
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"Prepared ten input files and manifest under {OUT}")
