#!/usr/bin/env python3
"""Finite two/four-node validation with measured binaries; never builds code."""
import importlib.util
import json
import math
import os
import subprocess

import numpy as np

import common as c

NEW_PROTOCOL = ('PLAN.md', 'common.py', 'campaign.py', 'campaign.sbatch', 'audit.py', 'prepare.py')
REQUIRED_DEPENDENCIES = (
    'test/rbdmk/staged_acceleration/common.py',
    'test/rbdmk/staged_acceleration/campaign.py',
    'test/rbdmk/staged_acceleration/in.verify',
    'test/rbdmk/staged_acceleration/in.moving',
    'test/rbdmk/head4_trial/campaign.py',
    'test/rbdmk/head4_trial/in.timing',
    'test/rbdmk/head4_trial/in.accuracy',
    'test/rbdmk/head4_trial/mpi_probe.py',
    'test/rbdmk/build-grid-mpi-external/configs.json',
    'test/rbdmk/build-grid-mpi-external/accuracy.json',
    'test/rbdmk/head4_performance_2026-10-09.json',
    'test/rbdmk/icpx_flags.sh',
    'cmake/Modules/RBDMKProduction.cmake',
)
REQUIRED_EVIDENCE = (
    'test/rbdmk/build-single-node-hotspots/source.json',
    'test/rbdmk/build-single-node-hotspots/prepared.json',
    'test/rbdmk/build-single-node-hotspots/build-complete.json',
    'test/rbdmk/build-single-node-hotspots/audit-complete.json',
    'test/rbdmk/build-single-node-hotspots/integration.json',
    'test/rbdmk/build-single-node-hotspots/manifest.json',
    'test/rbdmk/build-staged-acceleration/build-complete.json',
    'test/rbdmk/build-staged-acceleration/audit-complete.json',
    'test/rbdmk/build-staged-acceleration/manifest.json',
)


def check_map(values, label):
    c.require(isinstance(values, dict) and values, label + ' hashes absent')
    for rel, expected in values.items():
        c.require(not c.Path(rel).is_absolute() and '..' not in c.Path(rel).parts,
                  'Invalid relative ' + label + ' path: ' + rel)
        c.require(c.sha(rel) == expected, label + ' changed: ' + rel)


def preflight():
    prepared = c.read(c.B / 'prepared.json')
    c.require(prepared['all_pass'] is True and prepared['resources_approved'] is True,
              'Preparation and explicit resource approval are required')
    expected_binaries = {
        'candidate': {'path': str(c.BINARY), 'sha256': c.BINARY_SHA},
        'archive': {'path': str(c.ARCHIVE), 'sha256': c.ARCHIVE_SHA}}
    c.require(set(prepared['binaries']) == set(expected_binaries), 'Prepared executables differ')
    for name, expected in expected_binaries.items():
        recorded = prepared['binaries'][name]
        c.require(recorded['path'] == expected['path'] and recorded['sha256'] == expected['sha256'],
                  'Prepared executable bindings differ: ' + name)
        if 'bytes' in recorded:
            c.require(recorded['bytes'] == c.path(recorded['path']).stat().st_size,
                      'Prepared executable size differs: ' + name)
    expected_protocol = {str((c.Q / name).relative_to(c.P)) for name in NEW_PROTOCOL}
    c.require(set(prepared['protocol']) == expected_protocol, 'Prepared protocol inventory differs')
    c.require(set(REQUIRED_DEPENDENCIES) <= set(prepared['dependencies']),
              'Prepared transitive dependencies incomplete')
    c.require(set(REQUIRED_EVIDENCE) <= set(prepared['evidence']), 'Prepared evidence incomplete')
    for name in ('protocol', 'dependencies', 'evidence'):
        check_map(prepared[name], name)
    inventory = c.read(c.CANDIDATE / 'source.json')
    c.require(len(inventory) == 51 and prepared['source'] == inventory and
              prepared['source_inventory_sha256'] == c.sha(c.CANDIDATE / 'source.json'),
              'Frozen candidate source binding differs')
    built = c.read(c.CANDIDATE / 'build-complete.json')
    previous = c.read(c.CANDIDATE / 'prepared.json')
    c.require(built['all_pass'] is True and previous['all_pass'] is True and
              built['source'] == previous['source'] == inventory and
              built['binary'] == str(c.BINARY) and built['binary_sha256'] == c.BINARY_SHA,
              'Candidate build/source binding differs')
    archived = c.read(c.ARCHIVE.parent.parent / 'build-complete.json')
    c.require(archived['all_pass'] is True and archived['binary_sha256'] == c.ARCHIVE_SHA,
              'Archive build binding differs')
    for folder, count in ((c.CANDIDATE, 60), (c.ARCHIVE.parent.parent, 216)):
        audited = c.read(folder / 'audit-complete.json')
        prior_manifest = c.read(folder / 'manifest.json')
        prior_complete = c.read(folder / 'complete.json')
        c.require(audited['all_pass'] is True and audited['formal_windows'] == count,
                  'Prior campaign audit incomplete')
        c.require(prior_complete['all_pass'] is True and prior_complete['formal_windows'] == count and
                  str(audited['job']) == str(prior_manifest['job']) == str(prior_complete['job']),
                  'Prior campaign/audit manifest binding differs')
        if folder == c.CANDIDATE:
            c.require(audited['manifest_sha256'] == c.sha(folder / 'manifest.json') and
                      audited['prepared_sha256'] == c.sha(folder / 'prepared.json') and
                      audited['source_inventory_sha256'] == prepared['source_inventory_sha256'] and
                      audited['complete_sha256'] == c.sha(folder / 'complete.json') and
                      prior_manifest['build'] == built and
                      prior_manifest['binary_sha256'] == c.BINARY_SHA and
                      prior_manifest['archive_sha256'] == c.ARCHIVE_SHA,
                      'Prior candidate audited binding differs')
        else:
            c.require(prior_manifest['binary_sha256'] == c.ARCHIVE_SHA and
                      prior_manifest['build'] == archived,
                      'Prior archive manifest/build binding differs')
            for name, expected in audited['evidence'].items():
                c.require(c.Path(name).name == name and c.sha(folder / name) == expected,
                          'Prior archived evidence changed: ' + name)
        check_map(audited['outputs'], 'prior audited output')
    integrated = c.read(c.CANDIDATE / 'integration.json')
    c.require(integrated['all_pass'] is True and integrated['source_only'] is True and
              integrated['candidate_binary_sha256'] == c.BINARY_SHA and
              all(inventory[rel] == expected for rel, expected in integrated['source'].items()),
              'Source integration binding differs')
    for rel, expected in inventory.items():
        c.require(not c.Path(rel).is_absolute() and '..' not in c.Path(rel).parts,
                  'Invalid frozen source path: ' + rel)
        c.require(c.sha(c.CANDIDATE / 'source' / rel) == expected, 'Frozen source changed: ' + rel)
    configs = c.read(c.P / 'test/rbdmk/build-grid-mpi-external/configs.json')
    c.require(prepared['configs'] == configs and set(configs) == {'80', '160'},
              'Configuration metadata differs')
    for box in ('80', '160'):
        item = configs[box]
        c.require(c.sha(item['path']) == item['sha256'], 'Original configuration changed: ' + box)
    c.require(c.sha(c.BINARY) == c.BINARY_SHA and c.sha(c.ARCHIVE) == c.ARCHIVE_SHA,
              'Measured executable changed')
    return prepared, built, configs


def comparator():
    spec = importlib.util.spec_from_file_location(
        'multi_node_force_comparator', c.P / 'test/rbdmk/staged_acceleration/campaign.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compare


def placement(helper, hosts, nodes, runs):
    folder = runs / f'placement.n{nodes}'
    folder.mkdir(exist_ok=False)
    args = helper.base.step(nodes, hosts, folder) + ['python3', '-B',
             c.P / 'test/rbdmk/head4_trial/mpi_probe.py']
    helper.base.execute(args, folder, 120)
    rows = [json.loads(line[len('MPI_PROBE '):]) for line in
            (folder / 'launcher.log').read_text().splitlines() if line.startswith('MPI_PROBE ')]
    c.require(len(rows) == 96 * nodes and {row['rank'] for row in rows} == set(range(96 * nodes)),
              'MPI rank placement differs')
    c.require({row['host'] for row in rows} == set(hosts[:nodes]) and
              all(row['ranks'] == 96 * nodes for row in rows), 'MPI hosts/rank count differs')
    for host in hosts[:nodes]:
        local = [row for row in rows if row['host'] == host]
        c.require(len(local) == 96, 'Expected 96 ranks per host')
        used = set()
        for row in local:
            affinity = set(row['affinity'])
            c.require(affinity and not used.intersection(affinity), 'Overlapping MPI CPU affinity')
            used.update(affinity)
    c.save(folder / 'result.json', rows)


def main():
    c.require(__debug__, 'Python assertions must remain enabled for the reused numerical gates')
    c.require(os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_JOB_NODELIST'),
              'Use an explicitly approved Slurm allocation')
    prepared, built, configs = preflight()
    helper = c.initialize()
    c.require(helper.base.CONFIG == configs, 'Launcher configuration differs from prepared metadata')
    hosts = subprocess.check_output(['scontrol', 'show', 'hostnames',
                                    os.environ['SLURM_JOB_NODELIST']], text=True).split()
    c.require(len(hosts) == len(set(hosts)) == 4, 'Expected four distinct allocated hosts')
    runs = c.path(c.B / 'runs')
    runs.mkdir(exist_ok=False)
    protocol = {**prepared['protocol'], **prepared['dependencies']}
    c.require(len(protocol) == len(prepared['protocol']) + len(prepared['dependencies']),
              'Protocol/dependency keys overlap')
    manifest = dict(job=os.environ['SLURM_JOB_ID'], hosts=hosts, arms=c.ARMS, controls=c.CONTROLS,
        control_names=c.CONTROL_NAMES, control_bits=c.CONTROL_BITS,
        binary=str(c.BINARY), binary_sha256=c.BINARY_SHA,
        archive=str(c.ARCHIVE), archive_sha256=c.ARCHIVE_SHA, configs=configs,
        protocol=protocol, new_protocol=prepared['protocol'], dependencies=prepared['dependencies'],
        evidence=prepared['evidence'], orders=c.ORDERS, shapes=c.SHAPES, candidate_build=built,
        prepared_sha256=c.sha(c.B / 'prepared.json'),
        source_inventory_sha256=prepared['source_inventory_sha256'],
        formal_windows=144, pilot_windows=24, profile_windows=20, accuracy_cases=8,
        force_cases=26, basic_force_cases=24, pressure_cases=2, force_comparisons=29, moving_cases=2,
        repetitions=6, minimum_loop_s=10, target_loop_s=15, warmup_steps=200,
        common=dict(eps='1e-3', head=6, pf=200, pn=120, npl=200, root='box_A/4',
                    lj_cutoff_A=10, coul_cutoff_A=10),
        interpretation='Archive is the preceding optimized binary at 1111, not the initial scalar baseline.')
    c.save(c.B / 'manifest.json', manifest)
    for nodes in (2, 4):
        placement(helper, hosts, nodes, runs)
    compare = comparator()
    checks, force_cases = [], 0
    for box, nodes in c.SHAPES:
        results = {arm: c.verify(f'verify.L{box}.n{nodes}.{arm}', hosts, box, arm, nodes)
                   for arm in c.ARMS}
        force_cases += len(results)
        for arm in c.ARMS:
            if arm != 'current':
                tolerance = 1e-12 if arm == 'both' else 1e-6
                checks.append(compare(results['current'], results[arm], tolerance))
        checks.append(compare(results['archive'], results['current_merged'], 1e-12))
        checks.append(compare(results['current_merged'], results['both_merged'], 1e-12))
        c.save(c.B / 'correctness.json', dict(all_pass=False, comparisons=checks, force_cases=force_cases))
    pressure = {arm: c.verify(f'verify.L80.n4.{arm}.newtonoff.pressure', hosts, 80, arm, 4,
                              newton='off', pressure=True) for arm in ('current', 'both_merged')}
    checks.append(compare(pressure['current'], pressure['both_merged'], 1e-6))
    force_cases += len(pressure)
    moving = [c.verify(f'moving.L80.n4.{arm}', hosts, 80, arm, 4, moving=True)
              for arm in ('current', 'both_merged')]
    c.require(all(row['moving_steps'] == 200 for row in moving), 'Moving smoke incomplete')
    c.save(c.B / 'correctness.json', dict(all_pass=True, comparisons=checks, force_cases=force_cases,
        pressure_cases=2, moving=moving,
        interpretation='Moving final forces are smoke checks, not identical-coordinate comparisons.'))
    accuracy = {}
    for box, nodes in c.SHAPES:
        key = f'L{box}.n{nodes}'
        accuracy[key] = {arm: c.launch(f'accuracy.{key}.{arm}', hosts, box, arm, nodes, accuracy=True)
                         for arm in ('current', 'both_merged')}
        reference, candidate = accuracy[key]['current'], accuracy[key]['both_merged']
        for name in ('variance_blocks', 'mse_relative_blocks'):
            c.require(np.allclose(candidate[name], reference[name], rtol=1e-4, atol=1e-14),
                      'Paired accuracy blocks differ: ' + str((key, name)))
        c.save(c.B / 'accuracy.json', accuracy)
    rows, windows = [], {}
    for box, nodes in c.SHAPES:
        key = f'L{box}.n{nodes}'
        pilots = [c.launch(f'pilot.{key}.{arm}', hosts, box, arm, nodes, steps=200) for arm in c.ARMS]
        fastest = min(row['ms_per_step'] for row in pilots)
        steps = max(400, 200 * math.ceil(15000 / fastest / 200))
        c.require(steps <= 50000, 'Calibration exceeded the finite 50000-step bound')
        windows[key] = dict(steps=steps, target_s=15, required_minimum_s=10, warmup=200,
                            fastest_pilot_ms=fastest, pilot_steps=200)
        c.save(c.B / 'windows.json', windows)
        for repeat, order in enumerate(c.ORDERS):
            for position, arm in enumerate(order):
                row = c.launch(f'timing.{key}.r{repeat}.{arm}', hosts, box, arm, nodes, steps=steps)
                c.require(row['loop_s'] >= 10, 'Formal timing window is shorter than 10 seconds')
                row.update(round=repeat, position=position)
                rows.append(row)
                c.save(c.B / 'timing.json', rows)
        windows[key]['minimum_loop_s'] = min(row['loop_s'] for row in rows
                                             if row['box_A'] == box and row['nodes'] == nodes)
        c.save(c.B / 'windows.json', windows)
    c.require(len(rows) == 144 and len(checks) == 29 and force_cases == 26, 'Campaign counts differ')
    for box, nodes in c.SHAPES:
        for arm in c.ARMS[1:]:
            c.launch(f'profile.L{box}.n{nodes}.{arm}', hosts, box, arm, nodes, steps=500, profile=True)
    c.require(c.sha(c.B / 'prepared.json') == manifest['prepared_sha256'], 'Approved preparation changed')
    preflight()
    c.save(c.B / 'complete.json', dict(all_pass=True, job=os.environ['SLURM_JOB_ID'],
        formal_windows=len(rows), timing_rows=len(rows), pilot_windows=24, profile_windows=20,
        accuracy_cases=8, force_cases=force_cases, force_comparisons=len(checks),
        pressure_cases=2, moving_cases=len(moving), binary_sha256=c.BINARY_SHA,
        archive_sha256=c.ARCHIVE_SHA, prepared_sha256=manifest['prepared_sha256'],
        source_inventory_sha256=prepared['source_inventory_sha256']))
    print('MULTI_NODE_HOTSPOTS_CAMPAIGN_ALL_PASS', flush=True)


if __name__ == '__main__':
    main()
