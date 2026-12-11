#!/usr/bin/env python3
"""Independently audit staged acceleration from bounded raw project records.

Run only after the approved campaign completes.  This deliberately does not
import the campaign parser or trust its timing/accuracy summary calculations.
"""
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
B = P / 'test/rbdmk/build-staged-acceleration'
PREFIX = P / 'test/rbdmk/staged_acceleration_2026-10-10'
OLD_REPORT = P / 'test/rbdmk/head4_performance_2026-10-09.json'
ARMS = ('baseline', 'cache', 'pair', 'overlap', 'merged', 'pppm4')
RBDMK_ARMS = ARMS[:-1]
SWITCHES = ('RBDMK_REUSE_CACHES', 'RBDMK_PAIR_SIMD', 'RBDMK_TREE_OVERLAP',
            'RBDMK_TREE_REDUCE_MERGE')
FLAGS = dict(zip(ARMS, ('0000', '1000', '1100', '1110', '1111', '0000')))
COMPARISONS = (('baseline', 'cache'), ('cache', 'pair'), ('pair', 'overlap'),
               ('overlap', 'merged'), ('baseline', 'merged'), ('merged', 'pppm4'))
SECTIONS = ('Pair', 'Kspace', 'Comm', 'Modify', 'Neigh', 'Other')


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def project_path(value):
    """Lexical restriction; do not resolve project symlinks into home paths."""
    path = Path(value)
    if not path.is_absolute():
        path = P / path
    require('..' not in path.parts and path.parts[:len(P.parts)] == P.parts,
            f'Path outside project: {path}')
    return path


def read(path):
    return json.loads(project_path(path).read_text())


def write(path, data):
    project_path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def digest(path):
    checksum = hashlib.sha256()
    with project_path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def finite(values, what, nonnegative=False):
    array = np.asarray(values, dtype=float)
    require(np.isfinite(array).all(), f'{what}: nonfinite values')
    if nonnegative:
        require((array >= 0).all(), f'{what}: negative values')
    return array


def relative_equal(actual, expected, what, tolerance=1e-12):
    require(np.isfinite(actual) and np.isfinite(expected), f'{what}: nonfinite value')
    require(abs(actual - expected) <= tolerance * max(abs(expected), 1e-300),
            f'{what}: {actual} versus {expected}')


def interval(numerator, denominator, arithmetic=False):
    a = finite(numerator, 'ratio numerator', True)
    b = finite(denominator, 'ratio denominator', True)
    require(a.shape == b.shape and a.ndim == 1 and len(a) > 1, 'unpaired ratio samples')
    require((a > 0).all() and (b > 0).all(), 'nonpositive ratio samples')
    rng = np.random.default_rng(20261010)
    indices = rng.integers(0, len(a), size=(20000, len(a)))
    if arithmetic:
        center = a.mean() / b.mean()
        bootstrap = a[indices].mean(axis=1) / b[indices].mean(axis=1)
    else:
        center = np.exp(np.log(a / b).mean())
        bootstrap = np.exp(np.log(a[indices] / b[indices]).mean(axis=1))
    return {'ratio': float(center), 'ci95': np.quantile(bootstrap, [.025, .975]).tolist()}


def unique_marker(log, name):
    matches = re.findall(r'^\s*' + re.escape(name) + r'\s+(.+)$', log, re.M)
    require(len(matches) == 1, f'Expected one {name} marker')
    fields = dict(re.findall(r'([A-Za-z_][A-Za-z_0-9]*)=(\S+)', matches[0]))
    return fields


def load_case(tag, box, arm, nodes, phase):
    folder = B / 'runs' / tag
    invocation = read(folder / 'invocation.json')
    variables = invocation['variables']
    require(invocation['stage'] == arm, f'{tag}: stage mismatch')
    expected_flags = dict(zip(SWITCHES, FLAGS[arm]))
    require({k: str(invocation['environment'][k]) for k in SWITCHES} == expected_flags,
            f'{tag}: runtime switch mismatch')
    require(invocation['environment']['RBDMK_NEAR_VEC'] == '2' and
            invocation['environment']['OMP_NUM_THREADS'] == '1', f'{tag}: kernel/thread control changed')
    require(invocation['binary_sha256'] == manifest['binary_sha256'], f'{tag}: binary mismatch')
    require(variables['cfg'] == configs[str(box)]['path'], f'{tag}: configuration path mismatch')
    for name, expected in (('L', box), ('rcut', 10), ('pf', 200), ('pn', 120),
                           ('npl', 200), ('head', 6)):
        require(float(variables[name]) == expected, f'{tag}: {name} mismatch')
    input_sha = digest(folder / 'input.lammps')
    require(input_sha == invocation['input_sha256'], f'{tag}: input hash mismatch')
    candidates = [checksum for name, checksum in manifest['protocol'].items()
                  if Path(name).name == f'in.{phase}']
    require(len(candidates) == 1 and input_sha == candidates[0], f'{tag}: unfrozen input template')
    args = invocation['args']
    for arg in (f'--nodes={nodes}', f'--ntasks={96 * nodes}', '--ntasks-per-node=96',
                '--cpu-bind=cores', '--exact', '--nodelist=' + ','.join(manifest['hosts'][:nodes])):
        require(arg in args, f'{tag}: missing launch argument {arg}')
    require(str(manifest['binary']) in args, f'{tag}: wrong executable')
    log = (folder / 'log.lammps').read_text()
    require(not re.search(r'^\s*ERROR|\b(?:nan|inf)\b', log, re.M | re.I), f'{tag}: runtime error')
    if arm != 'pppm4':
        require(float(variables['acc']) == .001, f'{tag}: RBDMK epsilon changed')
        modes = re.findall(r'^\s*RBDMK head: n=(\d+) \|H\|=(\d+)', log, re.M)
        require(modes and set(modes) == {('6', '1095')}, f'{tag}: head modes changed')
        require('tail p=120' in log and 'TREE backend' in log, f'{tag}: sampled tree not selected')
        commands = re.findall(r'^kspace_style rbdmk ([0-9.eE+-]+) ([0-9.eE+-]+) (\d+) (\d+) (\d+) '
                              r'head (\d+) exchange tree$', log, re.M)
        require(commands and all(tuple(map(float, row)) == (.001, box / 4, 200, 200, 120, 6)
                             for row in commands), f'{tag}: unexpected RBDMK command')
        stage = re.findall(r'^\s*RBDMK stage controls: reuse=(\d+) overlap=(\d+) merge=(\d+)$',
                           log, re.M)
        require(stage and set(stage) == {(FLAGS[arm][0], FLAGS[arm][2], FLAGS[arm][3])},
                f'{tag}: effective stage controls differ')
        pair = re.findall(r'^\s*RBDMK Pair kernel: (\S+)$', log, re.M)
        expected_pair = 'avx512-x8' if FLAGS[arm][1] == '1' else 'scalar'
        require(pair and set(pair) == {expected_pair}, f'{tag}: effective Pair fallback or mismatch')
        require(re.search(r'^pair_style lj/cut/coul/rbdmk 10 10$', log, re.M),
                f'{tag}: fused pair style changed')
    elif phase == 'timing':
        mesh = 75 if box == 80 else 150
        require(int(variables['mesh']) == mesh and float(variables['g']) == .34,
                f'{tag}: validated PPPM mesh/splitting changed')
        require(float(variables['acc']) == .0001, f'{tag}: PPPM target changed')
        grids = re.findall(r'^\s*grid = (\d+) (\d+) (\d+)$', log, re.M)
        require(grids and all(tuple(map(int, row)) == (mesh,) * 3 for row in grids),
                f'{tag}: actual PPPM mesh mismatch')
        require(re.search(r'^kspace_modify diff ik order 5$', log, re.M), f'{tag}: PPPM differentiation changed')
    return folder, invocation, log


def timing(tag, box, arm, nodes, profile=False):
    folder, invocation, log = load_case(tag, box, arm, nodes, 'timing')
    v = invocation['variables']
    require(v['method'] == ('pppm' if arm == 'pppm4' else 'sampled'), f'{tag}: method mismatch')
    require(int(v['warmup']) == 200 and int(v['offset']) == 9000000, f'{tag}: warmup/offset changed')
    loops = re.findall(r'^Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms$',
                       log, re.M)
    require(len(loops) == 2, f'{tag}: expected warmup and formal loops')
    for loop, steps in zip(loops, (200, int(v['steps']))):
        require(int(loop[1]) == 96 * nodes and int(loop[2]) == steps and
                int(loop[3]) == configs[str(box)]['atoms'], f'{tag}: loop geometry mismatch')
    require(re.search(r'^timestep 1e-6$', log, re.M), f'{tag}: timestep changed')
    require(re.search(r'^WATER_DONE\b', log, re.M), f'{tag}: incomplete timing run')
    require('kspace/variance' not in log and 'store/state' not in log,
            f'{tag}: timing contains accuracy instrumentation')
    require(('RBDMK_TREE_STATS is set' in log) == profile,
            f'{tag}: unexpected tree instrumentation')
    require(invocation['environment']['RBDMK_TREE_STATS'] == ('1' if profile else '0'),
            f'{tag}: recorded profiling environment differs')
    seconds = float(loops[-1][0])
    require(np.isfinite(seconds) and seconds > 0 and int(v['steps']) > 0, f'{tag}: bad duration')
    components = {}
    for name in SECTIONS[:-1]:
        entries = re.findall(r'^' + name + r'\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*(\S+)',
                             log, re.M)
        require(len(entries) == 2, f'{tag}: {name} timing rows')
        minimum, average, maximum = finite(entries[-1], f'{tag}: {name}', True)
        require(minimum <= average + 1e-4 and average <= maximum + 1e-4,
                f'{tag}: {name} min/avg/max order')
        components[name] = float(1000 * average / int(v['steps']))
    other = re.findall(r'^Other\s*\|\s*\|\s*(\S+)\s*\|', log, re.M)
    require(len(other) == 2, f'{tag}: Other timing rows')
    components['Other'] = float(1000 * finite([other[-1]], f'{tag}: Other', True)[0] / int(v['steps']))
    return {'tag': tag, 'box_A': box, 'nodes': nodes, 'arm': arm,
            'steps': int(v['steps']), 'loop_s': seconds,
            'ms_per_step': 1000 * seconds / int(v['steps']), 'components_ms': components,
            'log_sha256': digest(folder / 'log.lammps'),
            'invocation_sha256': digest(folder / 'invocation.json')}


def profile(box, arm, nodes):
    tag = f'profile.L{box}.n{nodes}.{arm}'
    summary = timing(tag, box, arm, nodes, profile=True)
    require(summary['steps'] == 500, f'{tag}: profile length changed')
    log = (B / 'runs' / tag / 'log.lammps').read_text()
    sections = re.split(r'^RBDMK tree phase timers\s+\((\d+) steps, (\d+) ranks;', log, flags=re.M)
    require(len(sections) == 7, f'{tag}: expected warmup and formal phase tables')
    require(int(sections[4]) == 500 and int(sections[5]) == 96 * nodes,
            f'{tag}: formal phase table geometry')
    phase_tables = re.split(r'^RBDMK tree comm metrics\b', sections[6], maxsplit=1, flags=re.M)
    require(len(phase_tables) == 2, f'{tag}: missing phase/communication table boundary')
    timer_body = phase_tables[0]
    phases = ('leaf inject', 'reduce_leaves', 'upward', 'twist tables', 'lateral',
              'lat post', 'lat pack', 'lat wait', 'lat O2I', 'downward', 'scatter',
              'particle eval', 'far field', 'TREE TOTAL')
    parsed = {}
    number = r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
    for phase in phases:
        matches = re.findall(r'^\s*' + re.escape(phase) + r'\s+' + number + r'\s+' + number + r'\s+' + number,
                             timer_body, re.M)
        require(len(matches) == 1, f'{tag}: {phase} diagnostic row')
        maximum, mean, imbalance = finite(matches[0], f'{tag}: {phase}', True)
        require(maximum + 1e-4 >= mean, f'{tag}: maximum below rank mean')
        parsed[phase] = {'max_ms_per_step': float(maximum), 'mean_ms_per_step': float(mean),
                         'max_over_mean_rounded': float(imbalance)}
    summary['phases'] = parsed
    summary['interpretation'] = ('Rank maxima need not belong to the same rank; overlapping '
                                 'far/tree timers and individual maxima must not be summed as wall time.')
    return summary


def accuracy(box, arm, saved):
    tag = f'accuracy.L{box}.{arm}'
    folder, _, log = load_case(tag, box, arm, 1, 'accuracy')
    require(re.search(r'^timestep 0$', log, re.M) and 'fix shk' not in log,
            f'{tag}: accuracy coordinates may move or use SHAKE')
    require(re.search(r'^(?:HEAD|STAGE)_ACCURACY_DONE\b', log, re.M), f'{tag}: incomplete accuracy run')
    require(re.search(r'^pair_style lj/cut/coul/long 10 14$', log, re.M) and
            re.search(r'^pair_modify mix geometric table 0$', log, re.M) and
            re.search(r'^kspace_modify diff ik order 7$', log, re.M), f'{tag}: reference settings changed')
    reference = re.findall(r'^(?:HEAD|STAGE)_REFERENCE norm=(\S+) convergence=(\S+)$', log, re.M)
    displaced = re.findall(r'^(?:HEAD|STAGE)_DISPLACEMENT maximum_squared=(\S+)$', log, re.M)
    require(len(reference) == 1 and len(displaced) == 1, f'{tag}: reference/displacement markers')
    norm, convergence = finite(reference[0], f'{tag}: reference', True)
    displacement = float(displaced[0])
    require(norm > 0 and convergence <= 1e-6 and displacement == 0,
            f'{tag}: unconverged reference or changed coordinates')
    old_norm = old_report['force'][str(box)]['head6']['reference_norm']
    relative_equal(norm, old_norm, f'{tag}: archived electrostatic norm', 1e-6)
    values = {}
    for key, filename in (('variance', 'variance-blocks.dat'), ('mse', 'mse-blocks.dat')):
        raw = np.loadtxt(folder / filename, ndmin=2)
        require(raw.ndim == 2 and raw.shape[1] == 2 and raw.shape[0] <= 10,
                f'{tag}: unexpected scalar block size')
        raw = finite(raw, f'{tag}: {filename}', True)
        raw = raw[raw[:, 0] > 9000000]
        require(raw.shape == (8, 2), f'{tag}: incomplete 256-draw blocks')
        require(np.array_equal(raw[:, 0], 9000000 + np.arange(1, 9) * 32),
                f'{tag}: nonmatching block timesteps')
        values[key] = raw[:, 1]
    variance, mse_relative = values['variance'], values['mse'] / norm
    reconstructed = {'reference_norm': float(norm), 'reference_convergence': float(convergence),
                     'frozen_maximum_squared_displacement': displacement,
                     'variance_absolute': float(variance.mean()), 'variance_blocks': variance.tolist(),
                     'mse_relative_blocks': mse_relative.tolist(),
                     'rms_single_draw_relative': float(np.sqrt(mse_relative.mean())),
                     'blocks': 8, 'block_size': 32, 'log_sha256': digest(folder / 'log.lammps'),
                     'variance_file_sha256': digest(folder / 'variance-blocks.dat'),
                     'mse_file_sha256': digest(folder / 'mse-blocks.dat')}
    for key in ('reference_norm', 'reference_convergence', 'frozen_maximum_squared_displacement',
                'variance_absolute', 'rms_single_draw_relative'):
        if reconstructed[key] == 0:
            require(float(saved[key]) == 0, f'{tag}: saved {key} differs')
        else:
            relative_equal(float(saved[key]), reconstructed[key], f'{tag}: saved {key}')
    for key in ('variance_blocks', 'mse_relative_blocks'):
        require(np.allclose(saved[key], reconstructed[key], rtol=1e-12, atol=0),
                f'{tag}: saved {key} differs')
    require(saved['blocks'] == 8 and saved['block_size'] == 32, f'{tag}: saved sample count')
    return reconstructed


def selected_dump(path):
    """One bounded sample snapshot; never scan a trajectory or full dump."""
    path = project_path(path)
    require(path.stat().st_size <= 2 * 1024 * 1024, f'{path}: oversized selected dump')
    lines = path.read_text().splitlines()
    require(lines[:1] == ['ITEM: TIMESTEP'] and lines[2:3] == ['ITEM: NUMBER OF ATOMS'],
            f'{path}: unexpected dump header')
    count = int(lines[3])
    require(0 < count <= 1024, f'{path}: selected atom count outside bounds')
    require(lines[8] == 'ITEM: ATOMS id x y z fx fy fz' and len(lines) == 9 + count,
            f'{path}: expected one seven-column snapshot')
    rows = finite([list(map(float, line.split())) for line in lines[9:]], f'{path}: sample forces')
    require(rows.shape == (count, 7), f'{path}: dump dimensions')
    rows = rows[np.argsort(rows[:, 0])]
    require(np.unique(rows[:, 0]).size == count and (rows[:, 0] > 0).all() and
            np.equal(rows[:, 0], np.floor(rows[:, 0])).all(), f'{path}: duplicate/invalid atom IDs')
    return int(lines[1]), rows


def verify_record(tag):
    folder = B / 'runs' / tag
    saved = read(folder / 'result.json')
    invocation = read(folder / 'invocation.json')
    arm = invocation['stage']
    require(arm in RBDMK_ARMS, f'{tag}: unknown verify stage')
    require({k: str(invocation['environment'][k]) for k in SWITCHES} == dict(zip(SWITCHES, FLAGS[arm])),
            f'{tag}: verification environment differs')
    old = tag.endswith('.old')
    expected_binary = manifest['old_binary'] if old else manifest['binary']
    expected_sha = manifest['old_binary_sha256'] if old else manifest['binary_sha256']
    require(invocation['binary'] == expected_binary and invocation['binary_sha256'] == expected_sha and
            saved['binary_sha256'] == expected_sha, f'{tag}: verification binary differs')
    input_name = 'in.moving' if invocation['moving'] else 'in.verify'
    expected_inputs = [checksum for name, checksum in manifest['protocol'].items()
                       if Path(name).name == input_name]
    require(len(expected_inputs) == 1 and digest(folder / 'input.lammps') ==
            invocation['input_sha256'] == expected_inputs[0], f'{tag}: verification input differs')
    variables = invocation['variables']
    box = int(variables['L'])
    nodes = int(saved['nodes'])
    require(box in (80, 160) and nodes in (1, 2, 4) and
            variables['cfg'] == configs[str(box)]['path'], f'{tag}: verification configuration differs')
    for arg in (f'--nodes={nodes}', f'--ntasks={96 * nodes}', '--ntasks-per-node=96',
                '--cpu-bind=cores', '--exact', '--nodelist=' + ','.join(manifest['hosts'][:nodes]),
                expected_binary):
        require(arg in invocation['args'], f'{tag}: missing verification launch argument {arg}')
    log = (folder / 'log.lammps').read_text()
    require(not re.search(r'^\s*ERROR|\b(?:nan|inf)\b', log, re.M | re.I), f'{tag}: verify error')
    marker = unique_marker(log, 'VERIFY_DONE')
    fields = {name: float(marker[name]) for name in ('energy', 'norm2', 'px', 'py', 'pz')}
    finite(list(fields.values()), f'{tag}: whole-force scalars')
    require(fields['norm2'] > 0, f'{tag}: zero whole-force norm')
    sums = unique_marker(log, 'VERIFY_SUM')
    fields.update({name: float(sums[name]) for name in ('sx', 'sy', 'sz')})
    finite(list(fields.values()), f'{tag}: force sums')
    for name, value in fields.items():
        require(abs(float(saved[name]) - value) <= 1e-12 * max(1.0, abs(value)),
                f'{tag}: saved verification scalar {name} differs')
    step, sample = selected_dump(folder / 'sample.dump')
    require(digest(folder / 'sample.dump') == saved['sample_sha256'] and
            digest(folder / 'log.lammps') == saved['log_sha256'], f'{tag}: verification evidence hashes')
    pressure = None
    if invocation['pressure']:
        raw_pressure = unique_marker(log, 'VERIFY_PRESSURE')
        pressure = {name: float(raw_pressure[name]) for name in ('scalar', 'xx', 'yy', 'zz', 'xy', 'xz', 'yz')}
        finite(list(pressure.values()), f'{tag}: pressure tensor')
        require(saved['pair_pressure'] == pressure, f'{tag}: saved pressure differs from raw marker')
    if invocation['moving']:
        moving = unique_marker(log, 'MOVING_DONE')
        require(int(moving['steps']) == saved['moving_steps'] == 200 and
                int(moving['finalstep']) == saved['finalstep'] == int(variables['offset']) + 200 and
                step == saved['finalstep'] and np.isfinite(float(moving['temp'])),
                f'{tag}: moving test incomplete')
    if not old:
        stage = re.findall(r'^\s*RBDMK stage controls: reuse=(\d+) overlap=(\d+) merge=(\d+)$', log, re.M)
        require(stage and set(stage) == {(FLAGS[arm][0], FLAGS[arm][2], FLAGS[arm][3])},
                f'{tag}: verify effective controls differ')
        pair = re.findall(r'^\s*RBDMK Pair kernel: (\S+)$', log, re.M)
        require(pair and set(pair) == {'avx512-x8' if FLAGS[arm][1] == '1' else 'scalar'},
                f'{tag}: verify effective Pair differs')
    return {'fields': fields, 'sample': sample, 'step': step, 'pair_pressure': pressure,
            'log_sha256': digest(folder / 'log.lammps'),
            'result_sha256': digest(folder / 'result.json'),
            'sample_sha256': digest(folder / 'sample.dump')}


def correctness_audit(saved):
    require(saved['all_pass'] is True and saved['comparisons'] and saved.get('moving'),
            'Missing completed force/energy and moving-coordinate gates')
    records, summaries = {}, []
    for comparison in saved['comparisons']:
        names = comparison['reference_tag'], comparison['candidate_tag']
        for tag in names:
            if tag not in records:
                records[tag] = verify_record(tag)
        reference, candidate = (records[name] for name in names)
        a, b = reference['sample'], candidate['sample']
        require(a.shape == b.shape and np.array_equal(a[:, :4], b[:, :4]) and
                reference['step'] == candidate['step'], f'{names}: sample coordinates/IDs differ')
        tolerance = float(comparison['tolerance'])
        require(0 <= tolerance <= 1e-6 and comparison['input_coordinates_equal'] is True,
                f'{names}: loose tolerance or nonmatching input coordinates')
        sample_norm = float(np.linalg.norm(a[:, 4:]))
        require(sample_norm > 0, f'{names}: zero selected force norm')
        sample_error = float(np.linalg.norm(b[:, 4:] - a[:, 4:]) / sample_norm)
        require(sample_error <= tolerance, f'{names}: selected force error exceeds tolerance')
        if tolerance == 0:
            require(np.array_equal(a[:, 4:], b[:, 4:]), f'{names}: cache changed selected forces')
        af, bf = reference['fields'], candidate['fields']
        norm_error = abs(bf['norm2'] - af['norm2']) / max(1.0, abs(af['norm2']))
        energy_error = abs(bf['energy'] - af['energy']) / max(1.0, abs(af['energy']))
        projection_error = max(abs(bf[name] - af[name]) for name in ('px', 'py', 'pz')) / max(np.sqrt(af['norm2']), 1.0)
        require(norm_error <= max(2 * tolerance, 1e-13), f'{names}: whole-force norm changed')
        require(energy_error <= max(2 * tolerance, 1e-13), f'{names}: energy changed')
        require(projection_error <= max(100 * tolerance, 1e-11), f'{names}: force projection changed')
        pressure_error = None
        if reference['pair_pressure'] is not None or candidate['pair_pressure'] is not None:
            require(reference['pair_pressure'] is not None and candidate['pair_pressure'] is not None,
                    f'{names}: missing paired pressure record')
            p0 = np.asarray(list(reference['pair_pressure'].values()))
            p1 = np.asarray(list(candidate['pair_pressure'].values()))
            pressure_error = float(np.linalg.norm(p1 - p0) / max(float(np.linalg.norm(p0)), 1.0))
            require(pressure_error <= max(2 * tolerance, 1e-12), f'{names}: pressure tensor changed')
            if pressure_error:
                relative_equal(float(comparison['pair_pressure_relative_error']), pressure_error,
                               f'{names}: saved pressure error')
            else:
                require(comparison['pair_pressure_relative_error'] == 0, f'{names}: saved zero pressure error')
        for name in ('relative_force_error', 'max_absolute_force_difference', 'energy_relative_error',
                     'norm_relative_error', 'projection_relative_error'):
            finite([comparison[name]], f'{names}: reported {name}', True)
        require(float(comparison['relative_force_error']) <= tolerance, f'{names}: driver force gate failed')
        summaries.append({**comparison, 'independent_sample_relative_force_error': sample_error,
                          'independent_norm2_relative_error': norm_error,
                          'independent_energy_relative_error': energy_error,
                          'independent_projection_relative_error': float(projection_error),
                          'independent_pair_pressure_relative_error': pressure_error})
    for moving in saved['moving']:
        tag = moving['tag']
        if tag not in records:
            records[tag] = verify_record(tag)
        if 'all_pass' in moving:
            require(moving['all_pass'] is True, f'{tag}: moving-coordinate gate failed')
    evidence = {tag: {k: v for k, v in record.items() if k != 'sample'}
                for tag, record in records.items()}
    expected_checks = set()
    for box in (80, 160):
        for nodes in (1, 2, 4):
            prefix = f'verify.L{box}.n{nodes}.'
            for a, b in (('old', 'baseline'), ('baseline', 'cache'), ('cache', 'pair'),
                         ('pair', 'overlap'), ('overlap', 'merged')):
                expected_checks.add((prefix + a, prefix + b))
    expected_checks.add(('verify.L80.n1.baseline.newtonoff.pressure', 'verify.L80.n1.merged.newtonoff.pressure'))
    require({(c['reference_tag'], c['candidate_tag']) for c in summaries} == expected_checks,
            'Missing/extra staged force comparisons')
    require({row['tag'] for row in saved['moving']} == {'moving.L80.n4.baseline', 'moving.L80.n4.merged'},
            'Missing baseline/final moving smoke cases')
    return {'all_pass': True, 'comparisons': summaries, 'moving': saved['moving'], 'raw_records': evidence}


def placement():
    summaries = {}
    for nodes in (1, 2, 4):
        path = B / 'runs' / f'placement.n{nodes}' / 'launcher.log'
        ranks = [json.loads(line[10:]) for line in path.read_text().splitlines()
                 if line.startswith('MPI_PROBE ')]
        require(len(ranks) == 96 * nodes and sorted(r['rank'] for r in ranks) == list(range(96 * nodes)),
                f'{nodes} nodes: rank count/identity')
        require(all(r['ranks'] == 96 * nodes for r in ranks) and
                {r['host'] for r in ranks} == set(manifest['hosts'][:nodes]), f'{nodes} nodes: placement')
        for host in manifest['hosts'][:nodes]:
            local = [r for r in ranks if r['host'] == host]
            require(len(local) == 96, f'{host}: ranks per node')
            used = set()
            for rank in local:
                cpus = set(rank['affinity'])
                require(cpus and not cpus & used, f'{host}: overlapping or empty affinity')
                used.update(cpus)
        summaries[str(nodes)] = {'ranks': 96 * nodes, 'hosts': manifest['hosts'][:nodes],
                                 'launcher_sha256': digest(path)}
    return summaries


def ratio_text(value):
    return f'{value["ratio"]:.3f} [{value["ci95"][0]:.3f}, {value["ci95"][1]:.3f}]'


def report(result):
    lines = ['# SPC/E staged RBDMK acceleration', '', '## Scope and parameters', '',
             f'Campaign job **{result["job"]}**: {result["formal_windows"]} formal windows, '
             f'{result["pilot_windows"]} pilots, six paired repetitions per box/node shape.',
             'Original cfg1 SPC/E water: L80 (51,345 atoms) and L160 (410,763 atoms); '
             'one, two and four Genoa nodes, 96 MPI ranks per node.', '',
             'All RBDMK stages use head=6, pF=200, pN=120, eps=1e-3, npl=200, '
             'exchange tree, roots 20/40 A, and Coulomb/LJ cutoffs 10 A. '
             'The stages change implementation while keeping this sampling budget.', '',
             '| Stage | Caches | Pair AVX-512 | Far overlap | Internal tree channel merge |',
             '|---|---:|---:|---:|---:|']
    for arm in RBDMK_ARMS:
        lines.append('| ' + arm + ' | ' + ' | '.join(FLAGS[arm]) + ' |')
    lines += ['', 'PPPM uses the previously force-validated ik/order-5 meshes 75^3/150^3, '
              'gewald=0.34 and table bits 12. Its measured relative electrostatic errors were '
              '8.494e-5/8.482e-5; the RBDMK force error is larger, so this PPPM ratio compares '
              'throughput across different force accuracies.', '',
              'The same optimized binary provides every RBDMK stage through runtime controls. '
              'The baseline disables the new changes; the raw correctness campaign additionally '
              'checks against the archived pre-change binary.', '',
              '## Whole-step timings', '',
              'Median ms/step. Each window excludes 200 warmup steps, has the same formal '
              'step count as its paired shape, and lasts at least 10 seconds. '
              'Timing uses zero initial velocities and a near-frozen 1e-6 fs timestep.', '',
              '| Box | Nodes / ranks | Baseline | Cache | Pair | Overlap | Merged | PPPM |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, group in result['timing'].items():
        box, nodes = key[1:].split('.n')
        medians = group['median_ms']
        lines.append(f'| L{box} | {nodes} / {96*int(nodes)} | ' +
                     ' | '.join(f'{medians[arm]:.4f}' for arm in ARMS) + ' |')
    lines += ['', '## Incremental and total effects', '',
              'Ratios are geometric means of six paired time ratios, with 95% paired '
              'bootstrap intervals. For the first five columns, >1 means the later stage '
              'is faster. Final/PPPM is a time ratio: >1 means RBDMK takes longer. '
              'An interval containing 1 does not resolve a speed difference in this allocation.', '',
              '| Box | Nodes | Cache gain | Pair gain | Overlap gain | Merge gain | Total gain | Final / PPPM |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, group in result['timing'].items():
        box, nodes = key[1:].split('.n')
        lines.append(f'| L{box} | {nodes} | ' + ' | '.join(
            ratio_text(group['paired_ratios'][f'{a}_over_{b}']) for a, b in COMPARISONS) + ' |')
    lines += ['', '## Pair and Kspace sections', '',
              'Median average-rank section times in ms/step. These values inherit the '
              'LAMMPS timing-table rounding. Kspace includes its internal MPI work.', '',
              '| Box | Nodes | Stage | Pair | Kspace |', '|---|---:|---|---:|---:|']
    for key, group in result['timing'].items():
        box, nodes = key[1:].split('.n')
        for arm in ARMS:
            parts = group['median_components_ms'][arm]
            lines.append(f'| L{box} | {nodes} | {arm} | {parts["Pair"]:.4f} | {parts["Kspace"]:.4f} |')
    lines += ['', '## Tree phase diagnostics at four nodes', '',
              'Separate 500-step diagnostic windows, excluded from the formal speed ratios. '
              'Values below are maximum rank averages in ms/step. Waiting includes rank arrival '
              'skew; it is not purely network transmission. Different phase maxima can belong '
              'to different ranks, and overlapping far/tree intervals must not be summed as wall time.', '',
              '| Box | Stage | Inject | Evaluate | Reduce leaves | Upward | Downward | Lateral wait | Far |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in result['profiles']:
        if row['nodes'] != 4:
            continue
        phases = row['phases']
        lines.append(f'| L{row["box_A"]} | {row["arm"]} | ' + ' | '.join(
            f'{phases[name]["max_ms_per_step"]:.4f}' for name in
            ('leaf inject', 'particle eval', 'reduce_leaves', 'upward', 'downward', 'lat wait', 'far field')) + ' |')
    lines += ['', '## Force error and variance', '',
              'Accuracy uses 256 ordinary draws and eight independent 32-draw variance '
              'blocks at 96 ranks, fixed coordinates and no SHAKE projection. '
              'Reference: PPPM 1e-11/order 7, table disabled, Coulomb cutoff 14 A; '
              'convergence against 1e-10 is <=1e-6, and its electrostatic norm matches '
              'the archived reference. Same-seed stage MSE/variance changes are <=1e-4 relative.', '',
              '| Box | Stage | Relative force RMS | Variance per Cartesian component | Variance / baseline, 95% CI |',
              '|---|---|---:|---:|---:|']
    for box, arms in result['force'].items():
        for arm in RBDMK_ARMS:
            force = arms[arm]
            ratio = force['variance_over_baseline']
            lines.append(f'| L{box} | {arm} | {100*force["rms_single_draw_relative"]:.4f}% | '
                         f'{force["variance_absolute"]:.8f} | {ratio_text(ratio)} |')
    lines += ['', 'Variance units: (kcal/mol/A)^2. RMS is sqrt(mean squared force '
              'error / reference electrostatic squared norm). Runtime force/energy '
              'verification also passes the scalar cache control, SIMD double-precision '
              'roundoff control, and overlap/merge FP32 controls. The audit independently '
              'checks selected atom IDs, coordinates and forces plus whole-force norms '
              'and potential energy against their raw verification markers.', '',
              '## Evidence and limits', '',
              f'- Binary SHA-256: `{manifest["binary_sha256"]}`.',
              f'- Minimum formal window: {result["minimum_formal_loop_s"]:.3f} seconds.',
              '- Protocol, input, binary and original configuration hashes verified.',
              '- Rank placement and CPU affinity verified independently for all three shapes.',
              '- Numerical gates include moving coordinates, Newton-off and pressure cases.',
              '- Thirty separate tree profiles checked against their raw phase tables.',
              '- Six repetitions share one allocation; confidence intervals describe '
              'within-allocation variation and do not measure cross-day or configuration variation.',
              '- This is frozen cfg1 throughput and does not establish long-time MD stability.', '',
              '- [Protocol](staged_acceleration/PLAN.md)',
              '- [Independent audit](staged_acceleration/audit.py)',
              '- [Audited result JSON](staged_acceleration_2026-10-10.json)',
              '- [216 formal windows](staged_acceleration_2026-10-10.csv)',
              '- [Manifest](build-staged-acceleration/manifest.json)',
              '- [Correctness gates](build-staged-acceleration/correctness.json)',
              '- [Audit completion](build-staged-acceleration/audit-complete.json)']
    accounting_path = B / 'slurm-accounting.json'
    if accounting_path.exists():
        accounting = read(accounting_path)
        require(str(accounting['job']) == str(result['job']) and accounting['state'] == 'COMPLETED' and
                accounting['exit_code'] == '0:0', 'Scheduler accounting incomplete/failed')
        lines += ['', f'Scheduler completion: {accounting["elapsed"]} elapsed, exit code '
                  f'{accounting["exit_code"]}. [Accounting](build-staged-acceleration/slurm-accounting.json).']
    else:
        lines += ['', 'Scheduler accounting is recorded after the allocation exits; '
                  'the audit completion record verifies the campaign outputs above.']
    PREFIX.with_suffix('.md').write_text('\n'.join(lines) + '\n')


def main():
    global manifest, configs, old_report
    manifest = read(B / 'manifest.json')
    configs = manifest['configs']
    old_report = read(OLD_REPORT)
    require(list(manifest['arms']) == list(ARMS), 'Manifest stage order differs')
    for arm in ARMS:
        require({k: str(manifest['arms'][arm][k]) for k in SWITCHES} == dict(zip(SWITCHES, FLAGS[arm])),
                f'{arm}: manifest switches differ')
    require(digest(manifest['binary']) == manifest['binary_sha256'], 'Executable hash differs')
    require(digest(manifest['old_binary']) == manifest['old_binary_sha256'] ==
            '9560ac6a8ed3fc02cb6a4cd088a570375b7c153d42ceea72e4205ea5e3c2677a',
            'Archived executable hash differs')
    require(manifest['build']['all_pass'] is True, 'Build/numerical/codegen gates incomplete')
    for name, checksum in manifest['protocol'].items():
        require(not Path(name).is_absolute(), 'Protocol key must be project relative')
        require(digest(name) == checksum, f'Protocol changed: {name}')
    for box in ('80', '160'):
        require(configs[box]['atoms'] == (51345 if box == '80' else 410763), 'Wrong original configuration size')
        require(digest(configs[box]['path']) == configs[box]['sha256'], f'L{box}: configuration changed')
    complete = read(B / 'complete.json')
    require(complete['all_pass'] is True and complete['timing_rows'] == 216 and
            complete['formal_windows'] == 216 and complete['pilot_windows'] == 36 and
            complete['accuracy_cases'] == 10 and complete['profiles'] == 30 and
            str(complete['job']) == str(manifest['job']), 'Campaign incomplete')
    correctness = correctness_audit(read(B / 'correctness.json'))
    placement_result = placement()
    saved_force = read(B / 'accuracy.json')
    forces = {}
    for box in (80, 160):
        cases = {arm: accuracy(box, arm, saved_force[str(box)][arm]) for arm in RBDMK_ARMS}
        baseline = cases['baseline']
        for arm, case in cases.items():
            for field in ('variance_blocks', 'mse_relative_blocks'):
                require(np.allclose(case[field], baseline[field], rtol=1e-4, atol=0),
                        f'L{box}.{arm}: force-noise budget changed')
            case['variance_over_baseline'] = interval(case['variance_blocks'], baseline['variance_blocks'],
                                                     arithmetic=True)
        forces[str(box)] = cases
    windows = read(B / 'windows.json')
    driver_records = read(B / 'timing.json')
    require(isinstance(driver_records, list) and len(driver_records) == 216, 'Driver timing count')
    driver_rows = {row['tag']: row for row in driver_records}
    require(len(driver_rows) == 216, 'Duplicate driver timing tags')
    rows, pilots, groups = [], [], {}
    for box in (80, 160):
        for nodes in (1, 2, 4):
            key = f'L{box}.n{nodes}'
            window = windows[key]
            stage_rows = {arm: [] for arm in ARMS}
            for arm in ARMS:
                pilots.append(timing(f'pilot.{key}.{arm}', box, arm, nodes))
            for repeat in range(6):
                for arm in ARMS:
                    row = timing(f'timing.{key}.r{repeat}.{arm}', box, arm, nodes)
                    row['round'] = repeat
                    require(row['steps'] == int(window['steps']) and row['loop_s'] >= 10,
                            f'{row["tag"]}: short or nonmatching formal window')
                    saved = driver_rows[row['tag']]
                    require(saved['log_sha256'] == row['log_sha256'], f'{row["tag"]}: driver log hash')
                    relative_equal(float(saved['ms_per_step']), row['ms_per_step'], f'{row["tag"]}: driver time')
                    stage_rows[arm].append(row)
                    rows.append(row)
            values = {arm: [row['ms_per_step'] for row in runs] for arm, runs in stage_rows.items()}
            minimum = min(row['loop_s'] for runs in stage_rows.values() for row in runs)
            relative_equal(float(window['minimum_formal_s']), minimum, f'{key}: minimum formal duration')
            groups[key] = {'steps': int(window['steps']), 'minimum_formal_s': minimum,
                           'median_ms': {arm: float(np.median(times)) for arm, times in values.items()},
                           'paired_ratios': {f'{a}_over_{b}': interval(values[a], values[b])
                                             for a, b in COMPARISONS},
                           'median_components_ms': {
                               arm: {name: float(np.median([row['components_ms'][name] for row in runs]))
                                     for name in SECTIONS} for arm, runs in stage_rows.items()}}
    require(len(rows) == 216 and len(pilots) == 36, 'Formal/pilot window count mismatch')
    profiles = [profile(box, arm, nodes) for box in (80, 160) for nodes in (1, 2, 4) for arm in RBDMK_ARMS]
    result = {'all_pass': True, 'job': manifest['job'], 'formal_windows': 216, 'pilot_windows': 36,
              'accuracy_cases': 10, 'stages': list(ARMS), 'binary_sha256': manifest['binary_sha256'],
              'protocol_sha256': manifest['protocol'], 'minimum_formal_loop_s': min(r['loop_s'] for r in rows),
              'placement': placement_result, 'correctness': correctness, 'force': forces,
              'timing': groups, 'rows': rows, 'pilots': pilots, 'profiles': profiles,
              'limitations': ['One cfg1 configuration per size and one allocation.',
                              'Near-frozen throughput; long-time MD not established.',
                              'Force variance/accuracy measured at 96 ranks.',
                              'PPPM comparison uses different actual force accuracy.']}
    write(PREFIX.with_suffix('.json'), result)
    report(result)
    keys = ('tag', 'box_A', 'nodes', 'round', 'arm', 'steps', 'loop_s', 'ms_per_step', 'log_sha256',
            'invocation_sha256') + tuple(f'{name}_ms' for name in SECTIONS)
    with PREFIX.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row[key] for key in keys if key in row},
                             **{f'{name}_ms': row['components_ms'][name] for name in SECTIONS}})
    completion = {'all_pass': True, 'job': manifest['job'], 'formal_windows': 216, 'pilot_windows': 36,
                  'accuracy_cases': 10, 'profiles': 30, 'correctness_comparisons': len(correctness['comparisons']),
                  'outputs': {str(path.relative_to(P)): digest(path) for path in
                              (PREFIX.with_suffix('.json'), PREFIX.with_suffix('.md'), PREFIX.with_suffix('.csv'))},
                  'evidence': {name: digest(B / name) for name in
                               ('manifest.json', 'complete.json', 'correctness.json', 'accuracy.json', 'windows.json')},
                  'archived_force_report_sha256': digest(OLD_REPORT)}
    write(B / 'audit-complete.json', completion)
    print(json.dumps({'all_pass': True, 'job': manifest['job'], 'formal_windows': 216,
                      'pilot_windows': 36, 'timing': groups}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
