#!/usr/bin/env python3
"""Finite single-node candidate comparison, after the approved numerical gates."""
import importlib.util
import json
import math
import os
import subprocess

import numpy as np

import common as c


def save(path, value):
    c.save(path, value)


def comparator():
    path = c.P / 'test/rbdmk/staged_acceleration/campaign.py'
    spec = importlib.util.spec_from_file_location('single_node_force_comparator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compare


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Use an approved Slurm allocation.'
    prepared = json.loads((c.B / 'prepared.json').read_text())
    assert prepared['resources_approved']
    build = json.loads((c.B / 'build-complete.json').read_text())
    assert prepared['source'] == build['source'] == json.loads((c.B / 'source.json').read_text()), 'Prepared/built source differs.'
    assert all(c.sha(c.Q / name) == digest for name, digest in prepared['protocol'].items()), 'Prepared timing protocol changed.'
    assert build['all_pass'] and c.sha(c.BINARY) == build['binary_sha256']
    assert c.sha(c.ARCHIVE) == c.ARCHIVE_SHA
    h = c.initialize()
    configs = h.base.CONFIG
    assert all(c.sha(item['path']) == item['sha256'] for item in configs.values())
    hosts = subprocess.check_output(['scontrol', 'show', 'hostnames',
                                    os.environ['SLURM_JOB_NODELIST']], text=True).split()
    assert len(hosts) == 1
    runs = c.B / 'runs'
    runs.mkdir(exist_ok=False)
    protocol_files = [c.Q / name for name in ('build.py', 'build.sbatch', 'common.py', 'campaign.py', 'campaign.sbatch',
                                             'audit.py', 'PLAN.md', 'prepare.py')]
    protocol_files += [c.P / 'test/rbdmk/staged_acceleration' / name for name in
                      ('common.py', 'campaign.py', 'build.py', 'in.verify', 'in.moving')]
    protocol_files += [c.P / 'test/rbdmk/head4_trial' / name for name in
                      ('campaign.py', 'in.timing', 'in.accuracy', 'mpi_probe.py')]
    protocol = {str(path.relative_to(c.P)): c.sha(path) for path in protocol_files}
    orders = [c.ARMS[i % len(c.ARMS):] + c.ARMS[:i % len(c.ARMS)] for i in range(6)]
    orders[-1] = tuple(reversed(c.ARMS))
    manifest = dict(job=os.environ['SLURM_JOB_ID'], hosts=hosts, arms=c.ARMS,
                    controls=c.EXTRA, extra_names=c.EXTRA_NAMES,
                    base_controls=dict(RBDMK_REUSE_CACHES='1', RBDMK_PAIR_SIMD='1',
                                       RBDMK_TREE_OVERLAP='0', RBDMK_TREE_REDUCE_MERGE='0'),
                    binary=str(c.BINARY), binary_sha256=c.sha(c.BINARY),
                    archive=str(c.ARCHIVE), archive_sha256=c.ARCHIVE_SHA,
                    configs=configs, protocol=protocol, orders=orders, build=build,
                    formal_windows=60, repetitions=6, minimum_loop_s=10, target_loop_s=15,
                    common=dict(eps='1e-3', head=6, pf=200, pn=120, npl=200,
                                root='box_A/4', lj_cutoff_A=10, coul_cutoff_A=10))
    save(c.B / 'manifest.json', manifest)
    placement = runs / 'placement.n1'
    placement.mkdir()
    h.base.execute(h.base.step(1, hosts, placement) + ['python3', '-B',
                   c.P / 'test/rbdmk/head4_trial/mpi_probe.py'], placement, 120)
    ranks = [json.loads(line[10:]) for line in (placement / 'launcher.log').read_text().splitlines()
             if line.startswith('MPI_PROBE ')]
    assert len(ranks) == 96 and {r['rank'] for r in ranks} == set(range(96))
    assert all(r['host'] == hosts[0] and r['ranks'] == 96 for r in ranks)
    used = set()
    for rank in ranks:
        affinity = set(rank['affinity'])
        assert affinity and not affinity.intersection(used)
        used.update(affinity)
    save(placement / 'result.json', ranks)
    compare = comparator()
    checks = []
    for box in (80, 160):
        records = {arm: c.verify(f'verify.L{box}.{arm}', hosts, box, arm) for arm in c.ARMS}
        for reference, candidate in (('archive', 'current'), ('current', 'pair_pack'),
                                     ('current', 'head_runs'), ('current', 'both')):
            checks.append(compare(records[reference], records[candidate], 1e-12))
        save(c.B / 'correctness.json', dict(all_pass=False, comparisons=checks))
    special = {arm: c.verify(f'verify.L80.{arm}.newtonoff.pressure', hosts, 80, arm,
                            newton='off', pressure=True) for arm in ('current', 'both')}
    checks.append(compare(special['current'], special['both'], 1e-12))
    moving = [c.verify(f'moving.L80.{arm}', hosts, 80, arm, moving=True)
              for arm in ('current', 'both')]
    assert all(row['moving_steps'] == 200 for row in moving)
    save(c.B / 'correctness.json', dict(all_pass=True, comparisons=checks, moving=moving))
    accuracy = {}
    for box in (80, 160):
        accuracy[str(box)] = {arm: c.launch(f'accuracy.L{box}.{arm}', hosts, box, arm,
                                          accuracy=True) for arm in c.ARMS[1:]}
        reference = accuracy[str(box)]['current']
        for arm in c.ARMS[2:]:
            for key in ('variance_blocks', 'mse_relative_blocks'):
                assert np.allclose(accuracy[str(box)][arm][key], reference[key],
                                   rtol=1e-4, atol=1e-14), (box, arm, key)
        save(c.B / 'accuracy.json', accuracy)
    rows, windows = [], {}
    for box in (80, 160):
        pilots = [c.launch(f'pilot.L{box}.{arm}', hosts, box, arm) for arm in c.ARMS]
        fastest = min(row['ms_per_step'] for row in pilots)
        steps = max(400, 200 * math.ceil(15000 / fastest / 200))
        windows[str(box)] = dict(steps=steps, target_s=15, minimum_loop_s=10,
                                 fastest_pilot_ms=fastest)
        save(c.B / 'windows.json', windows)
        for repeat, order in enumerate(orders):
            for arm in order:
                row = c.launch(f'timing.L{box}.r{repeat}.{arm}', hosts, box, arm, steps=steps)
                assert row['loop_s'] >= 10, 'A formal window is too short.'
                row['round'] = repeat
                rows.append(row)
                save(c.B / 'timing.json', rows)
        windows[str(box)]['minimum_loop_s'] = min(row['loop_s'] for row in rows if row['box_A'] == box)
        save(c.B / 'windows.json', windows)
    assert len(rows) == 60
    for box in (80, 160):
        for arm in c.ARMS[1:]:
            c.launch(f'profile.L{box}.{arm}', hosts, box, arm, steps=500, profile=True)
    assert c.sha(c.BINARY) == manifest['binary_sha256'] and c.sha(c.ARCHIVE) == c.ARCHIVE_SHA
    assert all(c.sha(c.P / rel) == digest for rel, digest in protocol.items())
    assert all(c.sha(c.Q / name) == digest for name, digest in prepared['protocol'].items()), 'Prepared protocol changed during campaign.'
    save(c.B / 'complete.json', dict(all_pass=True, job=os.environ['SLURM_JOB_ID'],
         formal_windows=len(rows), pilots=10, profiles=8, accuracy_cases=8,
         force_comparisons=len(checks), moving=len(moving), binary_sha256=manifest['binary_sha256']))
    print('SINGLE_NODE_CAMPAIGN_ALL_PASS', flush=True)


if __name__ == '__main__':
    main()
