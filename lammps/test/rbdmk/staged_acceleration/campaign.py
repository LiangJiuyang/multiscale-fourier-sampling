#!/usr/bin/env python3
"""Finite, independently controlled acceleration comparison in an approved job."""
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

import common as c


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def compare(reference, candidate, tolerance):
    a = np.loadtxt(reference['sample_path'], skiprows=9, ndmin=2)
    b = np.loadtxt(candidate['sample_path'], skiprows=9, ndmin=2)
    assert a.shape == b.shape and a.shape[1] == 7
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert np.array_equal(a[:, :4], b[:, :4]), 'IDs or fixed coordinates differ'
    delta = b[:, 4:7] - a[:, 4:7]
    scale = max(float(np.linalg.norm(a[:, 4:7])), 1.0)
    force = float(np.linalg.norm(delta) / scale)
    # Global scalar checks complement the distributed selected-particle comparison.
    norm = abs(candidate['norm2'] - reference['norm2']) / max(abs(reference['norm2']), 1.)
    energy = abs(candidate['energy'] - reference['energy']) / max(abs(reference['energy']), 1.)
    projection = max(abs(candidate[key] - reference[key]) for key in ('px', 'py', 'pz'))
    projection /= max(math.sqrt(reference['norm2']), 1.)
    pressure = None
    if 'pair_pressure' in reference or 'pair_pressure' in candidate:
        assert 'pair_pressure' in reference and 'pair_pressure' in candidate
        keys = ('scalar', 'xx', 'yy', 'zz', 'xy', 'xz', 'yz')
        p0 = np.asarray([reference['pair_pressure'][key] for key in keys])
        p1 = np.asarray([candidate['pair_pressure'][key] for key in keys])
        assert np.isfinite(p0).all() and np.isfinite(p1).all()
        pressure = float(np.linalg.norm(p1 - p0) / max(float(np.linalg.norm(p0)), 1.))
        assert pressure <= max(2 * tolerance, 1e-12)
    assert force <= tolerance and norm <= max(2 * tolerance, 1e-13)
    assert energy <= max(2 * tolerance, 1e-13)
    assert projection <= max(100 * tolerance, 1e-11)
    if tolerance == 0:
        assert np.array_equal(a, b), 'Cache-only force comparison must be bitwise equal'
    return dict(reference_tag=reference['tag'], candidate_tag=candidate['tag'],
                tolerance=tolerance, relative_force_error=force,
                max_absolute_force_difference=float(np.max(np.abs(delta), initial=0.)),
                energy_relative_error=energy, norm_relative_error=norm,
                projection_relative_error=projection, pair_pressure_relative_error=pressure,
                input_coordinates_equal=True,
                reference_sample_sha256=c.sha(Path(reference['sample_path'])),
                candidate_sample_sha256=c.sha(Path(candidate['sample_path'])))


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Run in an approved Slurm allocation.'
    build = json.loads((c.B / 'build-complete.json').read_text())
    assert build['all_pass']
    c.initialize()
    old = c.P / 'test/rbdmk/build-grid-mpi/lammps-setupfix/lmp'
    assert c.sha(old) == '9560ac6a8ed3fc02cb6a4cd088a570375b7c153d42ceea72e4205ea5e3c2677a'
    configs = json.loads((c.P / 'test/rbdmk/build-grid-mpi-external/configs.json').read_text())
    for item in configs.values():
        assert c.sha(Path(item['path'])) == item['sha256']
    runs = c.B / 'runs'
    runs.mkdir(exist_ok=False)
    hosts = subprocess.check_output(['scontrol', 'show', 'hostnames',
                                    os.environ['SLURM_JOB_NODELIST']], text=True).split()
    assert len(hosts) == 4
    protocol_files = [c.Q / name for name in ('common.py', 'campaign.py', 'campaign.sbatch',
                                             'audit.py', 'PLAN.md', 'in.verify', 'in.moving')]
    protocol_files += [c.P / 'test/rbdmk/head4_trial' / name for name in
                      ('campaign.py', 'in.timing', 'in.accuracy', 'mpi_probe.py')]
    protocol = {str(path.relative_to(c.P)): c.sha(path) for path in protocol_files}
    manifest = dict(job=os.environ['SLURM_JOB_ID'], hosts=hosts, arms=c.CONTROLS,
                    binary=str(c.BINARY), binary_sha256=c.sha(c.BINARY),
                    old_binary=str(old), old_binary_sha256=c.sha(old), protocol=protocol,
                    configs=configs, common=dict(eps='1e-3', pf=200, pn=120, head=6,
                    npl=200, root='box_A/4', coul_cutoff_A=10, lj_cutoff_A=10),
                    repetitions=6, formal_windows=216, minimum_formal_s=10,
                    pilot_target_s=15, build=build)
    save(c.B / 'manifest.json', manifest)

    for nodes in (1, 2, 4):
        folder = runs / f'placement.n{nodes}'
        folder.mkdir()
        args = c.base.step(nodes, hosts, folder) + ['python3', '-B',
                 c.P / 'test/rbdmk/head4_trial/mpi_probe.py']
        c.base.execute(args, folder, 120)
        placed = [json.loads(line[len('MPI_PROBE '):]) for line in
                  (folder / 'launcher.log').read_text().splitlines()
                  if line.startswith('MPI_PROBE ')]
        assert len(placed) == 96 * nodes
        assert {r['host'] for r in placed} == set(hosts[:nodes])
        for host in hosts[:nodes]:
            local = [r for r in placed if r['host'] == host]
            assert len(local) == 96 and all(r['ranks'] == 96 * nodes for r in local)
            used = set()
            for rank in local:
                affinity = set(rank['affinity'])
                assert affinity and not used.intersection(affinity)
                used.update(affinity)
        save(folder / 'result.json', placed)

    checks = []
    for box in (80, 160):
        for nodes in (1, 2, 4):
            reference = c.verify(f'verify.L{box}.n{nodes}.old', hosts, box,
                                 'baseline', nodes, binary=old)
            results = {}
            for arm in c.ARMS[:-1]:
                results[arm] = c.verify(f'verify.L{box}.n{nodes}.{arm}', hosts,
                                       box, arm, nodes)
            checks.append(compare(reference, results['baseline'], 1e-12))
            checks.append(compare(results['baseline'], results['cache'], 0.))
            checks.append(compare(results['cache'], results['pair'], 1e-12))
            checks.append(compare(results['pair'], results['overlap'], 1e-6))
            # Nonblocking reductions may legally choose a different FP32 sum order.
            checks.append(compare(results['overlap'], results['merged'], 1e-6))
            save(c.B / 'correctness.json', dict(all_pass=False, comparisons=checks))
    # Pair paths that are absent from the force-only formal windows.
    special = {}
    for arm in ('baseline', 'merged'):
        special[arm] = c.verify(f'verify.L80.n1.{arm}.newtonoff.pressure', hosts,
                               80, arm, 1, newton='off', pressure=True)
    checks.append(compare(special['baseline'], special['merged'], 1e-6))
    moving = [c.verify(f'moving.L80.n4.{arm}', hosts, 80, arm, 4, moving=True)
              for arm in ('baseline', 'merged')]
    assert all(item.get('moving_steps') == 200 for item in moving)
    save(c.B / 'correctness.json', dict(all_pass=True, comparisons=checks, moving=moving,
                                      interpretation='Moving trajectories are smoke tests, not identical-force gates.'))

    accuracy = {}
    for box in (80, 160):
        accuracy[str(box)] = {}
        for arm in c.ARMS[:-1]:
            folder, log = c.launch(f'accuracy.L{box}.{arm}', hosts, box, arm, accuracy=True)
            accuracy[str(box)][arm] = c.accuracy_result(folder, log, box)
        reference = accuracy[str(box)]['baseline']
        for arm in c.ARMS[1:-1]:
            candidate = accuracy[str(box)][arm]
            for key in ('variance_blocks', 'mse_relative_blocks'):
                assert np.allclose(candidate[key], reference[key], rtol=1e-4, atol=1e-14), (box, arm, key)
        save(c.B / 'accuracy.json', accuracy)

    rows, windows = [], {}
    for box in (80, 160):
        for nodes in (1, 2, 4):
            pilots = [c.launch(f'pilot.L{box}.n{nodes}.{arm}', hosts, box, arm,
                               nodes, steps=200) for arm in c.ARMS]
            fastest = min(row['ms_per_step'] for row in pilots)
            count = max(400, 200 * math.ceil(15 * 1000 / fastest / 200))
            windows[f'L{box}.n{nodes}'] = dict(steps=count, target_s=15, minimum_formal_s=10,
                                              fastest_pilot_ms=fastest)
            save(c.B / 'windows.json', windows)
            for repeat in range(6):
                # A balanced cyclic order spreads early/late placement over all arms.
                order = c.ARMS[repeat:] + c.ARMS[:repeat]
                for arm in order:
                    row = c.launch(f'timing.L{box}.n{nodes}.r{repeat}.{arm}', hosts,
                                   box, arm, nodes, steps=count)
                    assert row['loop_s'] >= 10, 'Formal window too short; do not claim timing.'
                    row['round'] = repeat
                    rows.append(row)
                    save(c.B / 'timing.json', rows)
            windows[f'L{box}.n{nodes}']['required_minimum_s'] = 10
            windows[f'L{box}.n{nodes}']['minimum_formal_s'] = min(
                row['loop_s'] for row in rows if row['box_A'] == box and row['nodes'] == nodes)
            save(c.B / 'windows.json', windows)
    assert len(rows) == 216
    for box in (80, 160):
        for nodes in (1, 2, 4):
            for arm in c.ARMS[:-1]:
                c.launch(f'profile.L{box}.n{nodes}.{arm}', hosts, box, arm,
                         nodes, steps=500, profile=True)
    assert c.sha(c.BINARY) == manifest['binary_sha256']
    assert all(c.sha(c.P / rel) == digest for rel, digest in protocol.items())
    save(c.B / 'complete.json', dict(all_pass=True, job=os.environ['SLURM_JOB_ID'],
         formal_windows=len(rows), timing_rows=len(rows), pilot_windows=36, accuracy_cases=10,
         force_comparisons=len(checks), profiles=30, binary_sha256=manifest['binary_sha256']))
    print('STAGED_CAMPAIGN_ALL_PASS', flush=True)


if __name__ == '__main__':
    main()
