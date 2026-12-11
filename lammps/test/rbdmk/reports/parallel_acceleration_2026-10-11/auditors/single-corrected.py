#!/usr/bin/env python3
"""Audit the finite single-node campaign from raw, bounded project outputs.

This does not import the campaign parser or load reference NPZ/trajectories.
Execute after the separately approved campaign produces complete.json.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
B = P / 'test/rbdmk/build-single-node-hotspots'
PREFIX = P / 'test/rbdmk/single_node_hotspots_2026-10-10'
ARCHIVE = P / 'test/rbdmk/build-staged-acceleration/binary/lmp'
ARCHIVE_SHA = '68942088464b118816abfa8b74470c4e417f7e55cf00320e96ccc587851b8323'
ARMS = ('archive', 'current', 'pair_pack', 'head_runs', 'both')
CANDIDATES = ARMS[1:]
SWITCHES = ('RBDMK_REUSE_CACHES', 'RBDMK_PAIR_SIMD', 'RBDMK_TREE_OVERLAP',
            'RBDMK_TREE_REDUCE_MERGE')
BASE_FLAGS = dict(zip(SWITCHES, '1100'))
EXTRA_NAMES = ('RBDMK_PAIR_PACK', 'RBDMK_HEAD_RUN_EVAL')
EXTRA = dict(zip(ARMS, ('00', '00', '10', '01', '11')))
COMPARISONS = (('archive', 'current'), ('current', 'pair_pack'), ('current', 'head_runs'),
               ('current', 'both'), ('archive', 'both'))
SECTIONS = ('Pair', 'Kspace', 'Comm', 'Modify', 'Neigh', 'Other')
PRESSURE = ('scalar', 'xx', 'yy', 'zz', 'xy', 'xz', 'yz')


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def project_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = P / path
    require('..' not in path.parts and path.parts[:len(P.parts)] == P.parts,
            f'Path outside project: {path}')
    return path


def read(path):
    return json.loads(project_path(path).read_text())


def write(path, value):
    project_path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with project_path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def finite(values, message, nonnegative=False):
    array = np.asarray(values, dtype=float)
    require(np.isfinite(array).all(), message + ': nonfinite values')
    if nonnegative:
        require((array >= 0).all(), message + ': negative values')
    return array


def equal(actual, expected, message, tolerance=1e-12):
    finite([actual, expected], message)
    require(abs(actual - expected) <= tolerance * max(abs(expected), 1.0),
            f'{message}: {actual} versus {expected}')


def interval(numerator, denominator, arithmetic=False):
    a, b = finite(numerator, 'ratio numerator'), finite(denominator, 'ratio denominator')
    require(a.shape == b.shape and a.ndim == 1 and len(a) > 1 and
            (a > 0).all() and (b > 0).all(), 'Nonpositive or unpaired ratios')
    rng = np.random.default_rng(20261010)
    indices = rng.integers(0, len(a), size=(20000, len(a)))
    if arithmetic:
        center = a.mean() / b.mean()
        boot = a[indices].mean(axis=1) / b[indices].mean(axis=1)
    else:
        center = np.exp(np.log(a / b).mean())
        boot = np.exp(np.log(a[indices] / b[indices]).mean(axis=1))
    return dict(ratio=float(center), ci95=np.quantile(boot, [.025, .975]).tolist())


def marker(log, name):
    rows = re.findall(r'^\s*' + re.escape(name) + r'\s+(.+)$', log, re.M)
    require(len(rows) == 1, f'Expected one {name} marker')
    return dict(re.findall(r'([A-Za-z_][A-Za-z_0-9]*)=(\S+)', rows[0]))


def expected_binary(arm):
    if arm == 'archive':
        return str(ARCHIVE), ARCHIVE_SHA
    return manifest['binary'], manifest['binary_sha256']


def load_case(tag, box, arm, phase):
    folder = B / 'runs' / tag
    invocation = read(folder / 'invocation.json')
    require(arm in ARMS and invocation['stage'] == invocation['arm'] == 'pair' and
            invocation['candidate_arm'] == arm, f'{tag}: candidate identity changed')
    extras = dict(zip(EXTRA_NAMES, EXTRA[arm]))
    require(invocation['candidate_controls'] == extras, f'{tag}: candidate control record')
    env = invocation['environment']
    require({name: str(env[name]) for name in SWITCHES} == BASE_FLAGS and
            {name: str(env[name]) for name in EXTRA_NAMES} == extras,
            f'{tag}: recorded controls differ')
    require(env['RBDMK_NEAR_VEC'] == '2' and env['OMP_NUM_THREADS'] == '1',
            f'{tag}: near vector/thread mode changed')
    binary, checksum = expected_binary(arm)
    require(invocation['binary'] == binary and invocation['binary_sha256'] == checksum,
            f'{tag}: executable differs')
    for token in ('--nodes=1', '--ntasks=96', '--ntasks-per-node=96', '--cpu-bind=cores',
                  '--exact', '--nodelist=' + manifest['hosts'][0], binary):
        require(token in invocation['args'], f'{tag}: missing launcher argument {token}')
    args = invocation['args']
    require(args.count('-in') == 1 and args.index('-in') + 1 < len(args),
            f'{tag}: missing/duplicate input argument')
    require(project_path(args[args.index('-in') + 1]) ==
            folder / 'input.lammps', f'{tag}: wrong input path')
    template = [sha for rel, sha in manifest['protocol'].items()
                if Path(rel).name == 'in.' + phase]
    checksum = digest(folder / 'input.lammps')
    require(len(template) == 1 and checksum == template[0] == invocation['input_sha256'],
            f'{tag}: input template changed')
    variables = invocation['variables']
    require(variables['cfg'] == configs[str(box)]['path'] and float(variables['L']) == box,
            f'{tag}: original configuration differs')
    log = (folder / 'log.lammps').read_text()
    require(not re.search(r'^\s*ERROR|\b(?:nan|inf)\b', log, re.M | re.I),
            f'{tag}: runtime error/nonfinite value')
    require(re.search(r'^pair_style lj/cut/coul/rbdmk 10 10$', log, re.M),
            f'{tag}: fused pair or cutoff changed')
    commands = re.findall(r'^kspace_style rbdmk ([0-9.eE+-]+) ([0-9.eE+-]+) (\d+) (\d+) (\d+) '
                          r'head (\d+) exchange tree$', log, re.M)
    require(commands and all(tuple(map(float, row)) == (.001, box / 4, 200, 200, 120, 6)
                             for row in commands),
            f'{tag}: RBDMK parameters changed')
    heads = re.findall(r'^\s*RBDMK head: n=(\d+) \|H\|=(\d+)', log, re.M)
    require(heads and set(heads) == {('6', '1095')} and 'tail p=120' in log and
            'TREE backend' in log, f'{tag}: deterministic head/tree changed')
    agreed = re.findall(r'^\s*RBDMK stage controls: reuse=(\d+) overlap=(\d+) merge=(\d+)$', log, re.M)
    require(agreed and set(agreed) == {('1', '0', '0')}, f'{tag}: effective base controls differ')
    pair = re.findall(r'^\s*RBDMK Pair kernel: (\S+)$', log, re.M)
    wanted = 'avx512-x8-pack' if EXTRA[arm][0] == '1' else 'avx512-x8'
    require(pair and set(pair) == {wanted}, f'{tag}: Pair packing fallback/mismatch')
    if arm != 'archive':
        head = re.findall(r'^\s*RBDMK head controls: run_eval=(\d+)$', log, re.M)
        require(head and set(head) == {EXTRA[arm][1]}, f'{tag}: effective head run control differs')
    return folder, invocation, log


def timing(tag, box, arm, profile=False):
    folder, invocation, log = load_case(tag, box, arm, 'timing')
    v = invocation['variables']
    for name, value in (('rcut', 10), ('pf', 200), ('pn', 120), ('npl', 200), ('head', 6),
                        ('warmup', 200), ('offset', 9000000)):
        require(float(v[name]) == value, f'{tag}: {name} differs')
    require(v['method'] == 'sampled' and float(v['acc']) == .001, f'{tag}: method differs')
    loops = re.findall(r'^Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms$', log, re.M)
    require(len(loops) == 2, f'{tag}: expected separate warmup/formal loops')
    for loop, steps in zip(loops, (200, int(v['steps']))):
        require(tuple(map(int, loop[1:])) == (96, steps, configs[str(box)]['atoms']),
                f'{tag}: loop rank/step/atom count differs')
    require(re.search(r'^timestep 1e-6$', log, re.M) and
            re.search(r'^fix shk all shake 1e-6 100 0 b 1 a 1$', log, re.M) and
            re.search(r'^velocity all set 0 0 0$', log, re.M) and
            re.search(r'^run \d+ pre no$', log, re.M), f'{tag}: near-frozen timing protocol changed')
    require(re.search(r'^WATER_DONE method=sampled kind=timing$', log, re.M), f'{tag}: incomplete timing')
    require('kspace/variance' not in log and 'store/state' not in log,
            f'{tag}: accuracy instrumentation in timing')
    require(('RBDMK_TREE_STATS is set' in log) == profile and
            invocation['environment']['RBDMK_TREE_STATS'] == ('1' if profile else '0'),
            f'{tag}: timing instrumentation differs')
    seconds = float(loops[1][0])
    require(np.isfinite(seconds) and seconds > 0 and int(v['steps']) > 0, f'{tag}: invalid duration')
    parts = {}
    for name in SECTIONS[:-1]:
        rows = re.findall(r'^' + name + r'\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*(\S+)', log, re.M)
        require(len(rows) == 2, f'{tag}: {name} section count')
        minimum, average, maximum = finite(rows[-1], f'{tag}: {name}', True)
        require(minimum <= average + 1e-4 and average <= maximum + 1e-4,
                f'{tag}: timing section order')
        parts[name] = float(1000 * average / int(v['steps']))
    other = re.findall(r'^Other\s*\|\s*\|\s*(\S+)\s*\|', log, re.M)
    require(len(other) == 2, f'{tag}: Other section count')
    parts['Other'] = float(1000 * finite([other[-1]], f'{tag}: Other', True)[0] / int(v['steps']))
    saved = read(folder / 'result.json')
    require(saved['candidate_arm'] == arm and saved['candidate_controls'] == dict(zip(EXTRA_NAMES, EXTRA[arm])),
            f'{tag}: saved timing arm differs')
    require(saved['log_sha256'] == digest(folder / 'log.lammps'), f'{tag}: timing log hash differs')
    equal(float(saved['ms_per_step']), 1000 * seconds / int(v['steps']), f'{tag}: saved timing')
    return dict(tag=tag, box_A=box, nodes=1, arm=arm, steps=int(v['steps']), loop_s=seconds,
                ms_per_step=1000 * seconds / int(v['steps']), components_ms=parts,
                log_sha256=digest(folder / 'log.lammps'), invocation_sha256=digest(folder / 'invocation.json'))


def profile(box, arm):
    tag = f'profile.L{box}.{arm}'
    result = timing(tag, box, arm, profile=True)
    require(result['steps'] == 500, f'{tag}: profile step count')
    log = (B / 'runs' / tag / 'log.lammps').read_text()
    tables = re.split(r'^RBDMK tree phase timers\s+\((\d+) steps, (\d+) ranks;', log, flags=re.M)
    require(len(tables) == 7 and int(tables[4]) == 500 and int(tables[5]) == 96,
            f'{tag}: formal profile table differs')
    phase_tables = re.split(r'^RBDMK tree comm metrics\b', tables[6], maxsplit=1, flags=re.M)
    require(len(phase_tables) == 2, f'{tag}: missing phase/communication table boundary')
    timer_body = phase_tables[0]
    phases = ('leaf inject', 'reduce_leaves', 'upward', 'twist tables', 'lateral', 'lat post',
              'lat pack', 'lat wait', 'lat O2I', 'downward', 'scatter', 'particle eval',
              'far field', 'TREE TOTAL')
    number = r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
    parsed = {}
    for name in phases:
        rows = re.findall(r'^\s*' + re.escape(name) + r'\s+' + number + r'\s+' + number + r'\s+' + number,
                          timer_body, re.M)
        require(len(rows) == 1, f'{tag}: missing {name} phase')
        maximum, mean, imbalance = finite(rows[0], f'{tag}: {name}', True)
        require(maximum + 1e-4 >= mean, f'{tag}: phase max below mean')
        parsed[name] = dict(max_ms_per_step=float(maximum), mean_ms_per_step=float(mean),
                            max_over_mean_rounded=float(imbalance))
    result['phases'] = parsed
    result['interpretation'] = ('Maximum rank averages can come from different ranks; do not sum '
                                'phase maxima as wall time. Wait includes arrival skew. Overlap and '
                                'merge are off in this campaign, so far attribution is consistent.')
    return result


def accuracy(box, arm, saved):
    tag = f'accuracy.L{box}.{arm}'
    folder, invocation, log = load_case(tag, box, arm, 'accuracy')
    require(arm != 'archive' and re.search(r'^timestep 0$', log, re.M) and 'fix shk' not in log,
            f'{tag}: unfrozen coordinates or archive accuracy case')
    require(re.search(r'^(?:HEAD|STAGE)_ACCURACY_DONE\b', log, re.M), f'{tag}: incomplete accuracy')
    require(re.search(r'^pair_style lj/cut/coul/long 10 14$', log, re.M) and
            re.search(r'^pair_modify mix geometric table 0$', log, re.M) and
            re.search(r'^kspace_modify diff ik order 7$', log, re.M) and
            re.search(r'^kspace_style pppm 1e-10$', log, re.M) and
            re.search(r'^kspace_style pppm 1e-11$', log, re.M), f'{tag}: reference settings changed')
    ref = marker(log, 'HEAD_REFERENCE')
    norm, convergence = finite([ref['norm'], ref['convergence']], f'{tag}: reference', True)
    displacement = float(marker(log, 'HEAD_DISPLACEMENT')['maximum_squared'])
    require(norm > 0 and convergence <= 1e-6 and displacement == 0, f'{tag}: reference/coordinate gate')
    old_norm = old_report['force'][str(box)]['head6']['reference_norm']
    require(abs(norm / old_norm - 1) <= 1e-6, f'{tag}: archived electrostatic norm differs')
    arrays = {}
    for name, file in (('variance', 'variance-blocks.dat'), ('mse', 'mse-blocks.dat')):
        path = folder / file
        require(path.stat().st_size <= 16384, f'{tag}: oversized scalar file')
        rows = finite(np.loadtxt(path, ndmin=2), f'{tag}: {file}', True)
        require(rows.ndim == 2 and rows.shape[1] == 2 and len(rows) <= 10, f'{tag}: scalar block shape')
        rows = rows[rows[:, 0] > 9000000]
        require(rows.shape == (8, 2) and np.array_equal(rows[:, 0], 9000000 + 32 * np.arange(1, 9)),
                f'{tag}: incomplete/nonmatching 256-draw scalar blocks')
        arrays[name] = rows[:, 1]
    variance, mse = arrays['variance'], arrays['mse'] / norm
    result = dict(reference_norm=float(norm), reference_convergence=float(convergence),
                  reference_norm_relative_delta=float(norm / old_norm - 1),
                  frozen_maximum_squared_displacement=displacement,
                  variance_absolute=float(variance.mean()), variance_blocks=variance.tolist(),
                  variance_relative=float(3 * configs[str(box)]['atoms'] * variance.mean() / norm),
                  mse_relative_blocks=mse.tolist(), rms_single_draw_relative=float(np.sqrt(mse.mean())),
                  blocks=8, block_size=32, variance_samples=256, force_error_samples=256,
                  log_sha256=digest(folder / 'log.lammps'),
                  variance_file_sha256=digest(folder / 'variance-blocks.dat'),
                  mse_file_sha256=digest(folder / 'mse-blocks.dat'))
    require(saved['candidate_arm'] == arm and saved['binary_sha256'] == manifest['binary_sha256'],
            f'{tag}: saved accuracy identity differs')
    for name in ('reference_norm', 'reference_convergence', 'reference_norm_relative_delta',
                 'frozen_maximum_squared_displacement', 'variance_absolute', 'variance_relative',
                 'rms_single_draw_relative'):
        equal(float(saved[name]), result[name], f'{tag}: saved {name}')
    for name in ('variance_blocks', 'mse_relative_blocks'):
        require(np.allclose(saved[name], result[name], rtol=1e-12, atol=0), f'{tag}: saved {name} differs')
    require(saved['blocks'] == 8 and saved['block_size'] == 32 and saved['variance_samples'] ==
            saved['force_error_samples'] == 256, f'{tag}: sample count differs')
    return result


def selected_dump(path):
    path = project_path(path)
    require(path.stat().st_size <= 2 * 1024 * 1024, f'{path}: oversized selected dump')
    lines = path.read_text().splitlines()
    require(lines[:1] == ['ITEM: TIMESTEP'] and lines[2:3] == ['ITEM: NUMBER OF ATOMS'],
            f'{path}: dump header differs')
    count = int(lines[3])
    require(0 < count <= 1024 and len(lines) == 9 + count and
            lines[8] == 'ITEM: ATOMS id x y z fx fy fz', f'{path}: expected one selected snapshot')
    rows = finite([list(map(float, row.split())) for row in lines[9:]], f'{path}: sample')
    require(rows.shape == (count, 7), f'{path}: sample columns')
    rows = rows[np.argsort(rows[:, 0])]
    require(np.unique(rows[:, 0]).size == count and (rows[:, 0] > 0).all() and
            np.equal(rows[:, 0], np.floor(rows[:, 0])).all(), f'{path}: sample IDs invalid')
    return int(lines[1]), rows


def verify_record(tag):
    folder = B / 'runs' / tag
    saved = read(folder / 'result.json')
    arm = saved['candidate_arm']
    box = int(saved['box_A'])
    invocation = read(folder / 'invocation.json')
    moving = bool(invocation['moving'])
    folder, invocation, log = load_case(tag, box, arm, 'moving' if moving else 'verify')
    v = invocation['variables']
    require(v['method'] == 'sampled' and int(v['offset']) == 9000000 and
            int(v['stride']) == int(np.ceil(configs[str(box)]['atoms'] / 1024)), f'{tag}: sample controls differ')
    want_pressure = tag.endswith('.newtonoff.pressure')
    require(invocation['pressure'] == want_pressure and int(v['pressure']) == int(want_pressure) and
            v['newton'] == ('off' if want_pressure else 'on'), f'{tag}: Newton/pressure controls differ')
    fields = {name: float(value) for name, value in marker(log, 'VERIFY_DONE').items()}
    fields.update({name: float(value) for name, value in marker(log, 'VERIFY_SUM').items()})
    require(set(fields) == {'energy', 'norm2', 'px', 'py', 'pz', 'sx', 'sy', 'sz'} and
            fields['norm2'] > 0, f'{tag}: whole-force marker differs')
    finite(list(fields.values()), f'{tag}: whole-force scalars')
    for name, value in fields.items():
        equal(float(saved[name]), value, f'{tag}: saved scalar {name}')
    step, sample = selected_dump(folder / 'sample.dump')
    require(np.equal(sample[:, 0] % int(v['stride']), 0).all(), f'{tag}: selected IDs differ')
    require(saved['binary_sha256'] == expected_binary(arm)[1] and saved['nodes'] == 1 and
            saved['ranks'] == 96 and saved['sample_sha256'] == digest(folder / 'sample.dump') and
            saved['log_sha256'] == digest(folder / 'log.lammps'), f'{tag}: verification identity/hash differs')
    pressure = None
    if want_pressure:
        raw = marker(log, 'VERIFY_PRESSURE')
        require(set(raw) == set(PRESSURE), f'{tag}: pressure marker differs')
        pressure = {name: float(raw[name]) for name in PRESSURE}
        finite(list(pressure.values()), f'{tag}: pressure')
        require(saved['pair_pressure'] == pressure and re.search(r'^newton off$', log, re.M),
                f'{tag}: pressure evidence differs')
    if moving:
        raw = marker(log, 'MOVING_DONE')
        require(int(raw['steps']) == saved['moving_steps'] == int(v['steps']) == 200 and
                int(raw['finalstep']) == saved['finalstep'] == step == 9000200 and
                np.isfinite(float(raw['temp'])) and float(raw['temp']) > 0,
                f'{tag}: moving smoke case incomplete')
        equal(float(saved['final_temperature']), float(raw['temp']), f'{tag}: moving temperature differs')
        require(re.search(r'^timestep 0.5$', log, re.M) and
                re.search(r'^velocity all create 298 743987 mom yes rot yes dist gaussian$', log, re.M) and
                re.search(r'^fix shk all shake 1e-6 100 0 b 1 a 1$', log, re.M), f'{tag}: moving protocol differs')
        loops = re.findall(r'^Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms$', log, re.M)
        require(len(loops) == 1 and tuple(map(int, loops[0][1:])) == (96, 200, configs[str(box)]['atoms']),
                f'{tag}: moving loop differs')
    else:
        require(step == 9000000 and re.search(r'^timestep 0$', log, re.M) and 'fix shk' not in log,
                f'{tag}: fixed-force coordinates may move')
        loops = re.findall(r'^Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms$', log, re.M)
        require(len(loops) == 1 and tuple(map(int, loops[0][1:])) == (96, 0, configs[str(box)]['atoms']),
                f'{tag}: fixed-force loop differs')
    return dict(fields=fields, sample=sample, step=step, pair_pressure=pressure,
                log_sha256=digest(folder / 'log.lammps'), result_sha256=digest(folder / 'result.json'),
                invocation_sha256=digest(folder / 'invocation.json'), sample_sha256=digest(folder / 'sample.dump'))


def correctness(saved):
    require(saved['all_pass'] is True and len(saved['comparisons']) == 9 and len(saved['moving']) == 2,
            'Missing correctness records')
    records, result = {}, []
    expected = {(f'verify.L{box}.{a}', f'verify.L{box}.{b}') for box in (80, 160)
                for a, b in COMPARISONS[:4]}
    expected.add(('verify.L80.current.newtonoff.pressure', 'verify.L80.both.newtonoff.pressure'))
    require({(row['reference_tag'], row['candidate_tag']) for row in saved['comparisons']} == expected,
            'Missing/extra force comparison')
    for row in saved['comparisons']:
        tags = row['reference_tag'], row['candidate_tag']
        for tag in tags:
            if tag not in records:
                records[tag] = verify_record(tag)
        a, b = (records[tag] for tag in tags)
        aa, bb = a['sample'], b['sample']
        require(aa.shape == bb.shape and np.array_equal(aa[:, :4], bb[:, :4]) and
                a['step'] == b['step'], f'{tags}: input coordinates/IDs differ')
        tolerance = float(row['tolerance'])
        require(tolerance == 1e-12 and row['input_coordinates_equal'] is True, f'{tags}: force tolerance changed')
        delta = bb[:, 4:] - aa[:, 4:]
        force = float(np.linalg.norm(delta) / max(float(np.linalg.norm(aa[:, 4:])), 1.0))
        af, bf = a['fields'], b['fields']
        norm = abs(bf['norm2'] - af['norm2']) / max(abs(af['norm2']), 1.0)
        energy = abs(bf['energy'] - af['energy']) / max(abs(af['energy']), 1.0)
        proj = max(abs(bf[key] - af[key]) for key in ('px', 'py', 'pz')) / max(np.sqrt(af['norm2']), 1.0)
        maximum = float(np.max(np.abs(delta), initial=0))
        require(force <= tolerance and norm <= 2 * tolerance and energy <= 2 * tolerance and
                proj <= 100 * tolerance, f'{tags}: force/energy/projection differs')
        pressure = None
        if a['pair_pressure'] is not None or b['pair_pressure'] is not None:
            require(a['pair_pressure'] is not None and b['pair_pressure'] is not None, f'{tags}: missing pressure')
            p0, p1 = ([record['pair_pressure'][name] for name in PRESSURE] for record in (a, b))
            pressure = float(np.linalg.norm(np.asarray(p1) - p0) / max(np.linalg.norm(p0), 1.0))
            require(pressure <= 2 * tolerance, f'{tags}: pressure tensor differs')
            equal(float(row['pair_pressure_relative_error']), pressure, f'{tags}: saved pressure error')
        else:
            require(row['pair_pressure_relative_error'] is None, f'{tags}: unexpected pressure error')
        for name, value in (('relative_force_error', force), ('norm_relative_error', norm),
                            ('energy_relative_error', energy), ('projection_relative_error', proj),
                            ('max_absolute_force_difference', maximum)):
            equal(float(row[name]), value, f'{tags}: saved {name}', 1e-15)
        require(row['reference_sample_sha256'] == a['sample_sha256'] and
                row['candidate_sample_sha256'] == b['sample_sha256'], f'{tags}: comparison sample hashes')
        result.append(dict(row, independent_force_relative_error=force, independent_norm_relative_error=norm,
                           independent_energy_relative_error=energy, independent_projection_relative_error=float(proj),
                           independent_pressure_relative_error=pressure))
    require({row['tag'] for row in saved['moving']} == {'moving.L80.current', 'moving.L80.both'},
            'Missing/extra moving smoke case')
    for row in saved['moving']:
        records[row['tag']] = verify_record(row['tag'])
    raw = {tag: {name: value for name, value in record.items() if name != 'sample'}
           for tag, record in records.items()}
    return dict(all_pass=True, comparisons=result, moving=saved['moving'], raw_records=raw)


def placement():
    folder = B / 'runs/placement.n1'
    rows = [json.loads(line[10:]) for line in (folder / 'launcher.log').read_text().splitlines()
            if line.startswith('MPI_PROBE ')]
    require(len(rows) == 96 and sorted(row['rank'] for row in rows) == list(range(96)) and
            all(row['ranks'] == 96 and row['host'] == manifest['hosts'][0] for row in rows),
            'Placement rank/node geometry differs')
    used = set()
    for row in rows:
        affinity = set(row['affinity'])
        require(affinity and not used & affinity, 'Overlapping/empty CPU affinity')
        used.update(affinity)
    require(read(folder / 'result.json') == rows, 'Saved placement differs')
    return dict(ranks=96, host=manifest['hosts'][0], affinity_union=sorted(used),
                launcher_sha256=digest(folder / 'launcher.log'))


def preparation_audit(prepared):
    names = {'PLAN.md', 'build.py', 'build.sbatch', 'common.py', 'campaign.py',
             'campaign.sbatch', 'audit.py', 'prepare.py'}
    require(prepared['all_pass'] is True and prepared['resources_approved'] is True and
            prepared['source_files'] == len(prepared['source']) == 51 and
            prepared['intended_formal_windows'] == 60, 'Preparation approval/counts differ')
    require(prepared['source'] == read(B / 'source.json'), 'Prepared source inventory changed')
    require(set(prepared['protocol']) == names, 'Prepared protocol coverage differs')
    frozen_protocol = {}
    for name, checksum in prepared['protocol'].items():
        rel = 'test/rbdmk/single_node_hotspots/' + name
        require(digest(rel) == checksum and manifest['protocol'].get(rel) == checksum,
                f'Prepared protocol no longer matches campaign/files: {name}')
        frozen_protocol[rel] = checksum
    source_bytes = 0
    for rel in prepared['source']:
        require(not Path(rel).is_absolute() and '..' not in Path(rel).parts,
                f'Invalid prepared source path: {rel}')
        source_bytes += project_path(B / 'source' / rel).stat().st_size
    require(prepared['source_bytes'] == source_bytes, 'Prepared source byte count changed')
    return dict(all_pass=True, source_files=51, source_bytes=source_bytes,
                protocol_sha256=frozen_protocol,
                prepared_sha256=digest(B / 'prepared.json'),
                source_inventory_sha256=digest(B / 'source.json'))


def build_audit(prepared):
    build = read(B / 'build-complete.json')
    require(build == manifest['build'] and build['all_pass'] is True and
            build['binary_sha256'] == manifest['binary_sha256'], 'Build marker changed/incomplete')
    require(build['source'] == prepared['source'] == read(B / 'source.json'),
            'Build source no longer matches prepared source inventory')
    for rel, checksum in build['source'].items():
        require(not Path(rel).is_absolute() and '..' not in Path(rel).parts and
                digest(B / 'source' / rel) == checksum, f'Frozen source changed: {rel}')
    wanted = {'test_near_reuse', 'test_pair_simd', 'test_step_cache', 'test_treeinject',
              'test_treepipe', 'test_treeleaf', 'test_pair_pack', 'test_head_run_eval'}
    require(set(build['gates']) == wanted, 'Standalone gate coverage differs')
    for name, gate in build['gates'].items():
        require(digest(B / 'gates' / name) == gate['binary_sha256'], f'{name}: gate executable changed')
        for row in (gate['build'], *gate['tests']):
            require(row['returncode'] == 0 and digest(B / row['log']) == row['log_sha256'],
                    f'{name}: incomplete/changed gate log')
        ranks = [int(next(token.split('=', 1)[1] for token in row['command']
                          if token.startswith('--ntasks='))) for row in gate['tests']]
        require(ranks == ([1, 2, 4] if name in ('test_treepipe', 'test_treeleaf') else [1]),
                f'{name}: gate rank coverage differs')
    require(all(build['pair_codegen'].values()) and len(build['negative']) == 2 and
            {row['merge'] for row in build['negative']} == {0, 1}, 'Codegen/negative coverage missing')
    for row in build['negative']:
        require(row['returncode'] != 0 and row['failure_ranks'] == [0, 1, 2, 3] and
                digest(B / row['log']) == row['log_sha256'], 'Digest failure guard evidence changed')
    for row in [*build['compiled'], build['link'], build['codegen'], build['red_compile'], build['red_link']]:
        require(row['returncode'] == 0 and digest(B / row['log']) == row['log_sha256'], 'Build evidence changed')
    return dict(all_pass=True, source_files=len(build['source']), gates=sorted(wanted),
                build_job=build['job'], marker_sha256=digest(B / 'build-complete.json'))


def ratio_text(value):
    lo, hi = value['ci95']
    return f'{value["ratio"]:.4f} [{lo:.4f}, {hi:.4f}]'


def report(result):
    lines = ['# Single-node Pair packing and head run evaluation', '',
             'Original L80/L160 cfg1 SPC/E water; one Genoa node, 96 MPI ranks, one thread/rank. '
             'All arms use head=6, pF=200, pN=120, eps=1e-3, npl=200, root=L/4, '
             '10 A LJ/Coulomb cutoffs, sampled Tree, preceding cache reuse and Pair SIMD enabled. '
             'Far overlap and reduction merge are disabled.', '',
             'The archive is the preceding unchanged stage binary. Current is the new candidate '
             'binary with both new switches off. Pair packing changes metadata gathers; head run '
             'evaluation reuses Wx*Wy products across contiguous modes. Both enables both changes.', '',
             f'Campaign {result["job"]}: 60 formal windows, six paired rounds per box/arm, '
             '10 pilots, eight separate profiles, eight accuracy cases, nine force comparisons '
             'and two moving-coordinate smoke tests. Each formal window excludes a separate '
             f'200-step warmup and runs at least {result["minimum_formal_loop_s"]:.3f} seconds.', '',
             '## Median whole-step time', '', '| Box | Archive | Current | Pair packing | Head runs | Both |',
             '|---|---:|---:|---:|---:|---:|']
    for box, group in result['timing'].items():
        lines.append(f'| L{box} | ' + ' | '.join(f'{group["median_ms"][arm]:.4f}' for arm in ARMS) + ' |')
    lines += ['', 'Times are ms/step, measured from the formal Loop time.', '', '## Paired speed ratios', '',
              'Ratios are geometric means of six paired time ratios with 95% bootstrap intervals. '
              '>1 means the denominator is faster. Archive/current measures reference timing drift '
              'from the new binary/refactor. An interval containing 1 does not resolve a difference '
              'within this allocation.', '',
              '| Box | Archive/current drift | Current/packing | Current/head runs | Current/both | Archive/both |',
              '|---|---:|---:|---:|---:|---:|']
    for box, group in result['timing'].items():
        lines.append(f'| L{box} | ' + ' | '.join(ratio_text(group['paired_ratios'][f'{a}_over_{b}'])
                                               for a, b in COMPARISONS) + ' |')
    lines += ['', '## Pair and Kspace time', '',
              'Median average-rank section times, ms/step. Values inherit the LAMMPS timing-table '
              'rounding. Kspace includes its internal MPI work.', '',
              '| Box | Arm | Pair | Kspace |', '|---|---|---:|---:|']
    for box, group in result['timing'].items():
        for arm in ARMS:
            parts = group['median_components_ms'][arm]
            lines.append(f'| L{box} | {arm} | {parts["Pair"]:.4f} | {parts["Kspace"]:.4f} |')
    lines += ['', '## Separate Tree profiles', '',
              'Maximum rank averages, ms/step, from separate 500-step diagnostics. Phase maxima '
              'can belong to different ranks and must not be summed as wall time. Wait includes '
              'arrival skew. Overlap and merge are off here, so the far-timer attribution is '
              'consistent across these arms. These profiles do not contribute to formal speed ratios.', '',
              '| Box | Arm | Inject | Evaluate | Reduce leaves | Lateral wait | Far |',
              '|---|---|---:|---:|---:|---:|---:|']
    for row in result['profiles']:
        lines.append(f'| L{row["box_A"]} | {row["arm"]} | ' + ' | '.join(
            f'{row["phases"][name]["max_ms_per_step"]:.4f}' for name in
            ('leaf inject', 'particle eval', 'reduce_leaves', 'lat wait', 'far field')) + ' |')
    lines += ['', '## Force error and variance', '',
              'Four candidate arms per box are remeasured; archive is checked by same-coordinate '
              'force comparison and has no new variance run. Each accuracy case uses 256 ordinary '
              'MSE force draws and eight independent 32-draw variance blocks at fixed coordinates, '
              '96 ranks, without SHAKE projection. Reference PPPM uses 1e-11/order 7, table disabled, '
              '14 A Coulomb cutoff; convergence against 1e-10 is <=1e-6. Same-seed MSE/variance '
              'block changes must be <=1e-4 relative.', '',
              '| Box | Arm | Relative force RMS | Variance/component | Variance/current, 95% CI |',
              '|---|---|---:|---:|---:|']
    for box, arms in result['force'].items():
        for arm in CANDIDATES:
            values = arms[arm]
            lines.append(f'| L{box} | {arm} | {100*values["rms_single_draw_relative"]:.4f}% | '
                         f'{values["variance_absolute"]:.8f} | {ratio_text(values["variance_over_current"])} |')
    comparisons = result['correctness']['comparisons']
    lines += ['', 'Variance units: (kcal/mol/A)^2. Force RMS is sqrt(MSE/reference electrostatic '
              'squared norm). Fixed-coordinate selected forces are checked to 1e-12 relative, '
              'along with whole-force norms, energy and projections. Newton-off pair pressure '
              'is checked separately. Moving cases validate finite 200-step SHAKE trajectories '
              'and do not compare final trajectories as identical-coordinate force gates.', '',
              f'Maximum selected-force relative difference across nine comparisons: '
              f'{max(row["independent_force_relative_error"] for row in comparisons):.6g}.', '',
              '## Evidence and limits', '',
              f'- Candidate SHA-256: `{manifest["binary_sha256"]}`.',
              f'- Archive SHA-256: `{ARCHIVE_SHA}`.',
              '- Protocol, original configuration, frozen source, executable and raw-output hashes checked.',
              '- All 96 ranks and disjoint CPU affinity checked from the placement probe.',
              '- One cfg1 configuration per size and one allocation; intervals describe within-allocation variation.',
              '- Near-frozen throughput does not establish long-time MD stability.',
              '- No new PPPM arm; this follow-up isolates the two computation changes.', '',
              '- [Protocol](single_node_hotspots/PLAN.md)',
              '- [Audit](single_node_hotspots/audit.py)',
              '- [Result JSON](single_node_hotspots_2026-10-10.json)',
              '- [60 formal windows](single_node_hotspots_2026-10-10.csv)',
              '- [Manifest](build-single-node-hotspots/manifest.json)',
              '- [Audit completion](build-single-node-hotspots/audit-complete.json)']
    if result['scheduler_accounting'] is not None:
        accounting = result['scheduler_accounting']
        lines += ['', f'Scheduler completion: {accounting["elapsed"]}, exit {accounting["exit_code"]}.']
    else:
        lines += ['', 'Campaign outputs pass the audit; scheduler accounting is pending allocation exit.']
    PREFIX.with_suffix('.md').write_text('\n'.join(lines) + '\n')


def main():
    global manifest, configs, old_report
    manifest = read(B / 'manifest.json')
    configs = manifest['configs']
    old_report = read(P / 'test/rbdmk/head4_performance_2026-10-09.json')
    require(manifest['arms'] == list(ARMS) and len(manifest['hosts']) == 1 and
            manifest['controls'] == EXTRA and manifest['extra_names'] == list(EXTRA_NAMES) and
            manifest['base_controls'] == BASE_FLAGS, 'Manifest geometry/controls differ')
    require(manifest['formal_windows'] == 60 and manifest['repetitions'] == 6 and
            manifest['minimum_loop_s'] == 10 and manifest['target_loop_s'] == 15, 'Manifest timing protocol differs')
    require(manifest['binary'] == str(B / 'binary/lmp') and manifest['common'] ==
            dict(eps='1e-3', head=6, pf=200, pn=120, npl=200, root='box_A/4',
                 lj_cutoff_A=10, coul_cutoff_A=10), 'Manifest executable/algorithm differs')
    require(manifest['archive'] == str(ARCHIVE) and manifest['archive_sha256'] == ARCHIVE_SHA and
            digest(ARCHIVE) == ARCHIVE_SHA and digest(manifest['binary']) == manifest['binary_sha256'],
            'Executable hash differs')
    required_protocol = {'test/rbdmk/single_node_hotspots/' + name for name in
        ('common.py', 'campaign.py', 'campaign.sbatch', 'build.py', 'build.sbatch', 'audit.py', 'PLAN.md', 'prepare.py')}
    required_protocol.update('test/rbdmk/staged_acceleration/' + name for name in
                             ('common.py', 'campaign.py', 'build.py', 'in.verify', 'in.moving'))
    required_protocol.update('test/rbdmk/head4_trial/' + name for name in
                             ('campaign.py', 'in.timing', 'in.accuracy', 'mpi_probe.py'))
    require(required_protocol <= set(manifest['protocol']), 'Incomplete frozen protocol coverage')
    for rel, checksum in manifest['protocol'].items():
        require(not Path(rel).is_absolute() and digest(rel) == checksum, f'Protocol changed: {rel}')
    for box in ('80', '160'):
        require(configs[box]['atoms'] == (51345 if box == '80' else 410763) and
                digest(configs[box]['path']) == configs[box]['sha256'], f'L{box}: original configuration changed')
    prepared = read(B / 'prepared.json')
    preparation = preparation_audit(prepared)
    build = build_audit(prepared)
    complete = read(B / 'complete.json')
    require(complete['all_pass'] is True and str(complete['job']) == str(manifest['job']) and
            complete['binary_sha256'] == manifest['binary_sha256'] and
            all(complete[key] == count for key, count in (('formal_windows', 60), ('pilots', 10),
                ('profiles', 8), ('accuracy_cases', 8), ('force_comparisons', 9), ('moving', 2))),
            'Campaign completion/counts differ')
    checks = correctness(read(B / 'correctness.json'))
    placed = placement()
    saved_force = read(B / 'accuracy.json')
    require(set(saved_force) == {'80', '160'} and all(set(saved_force[box]) == set(CANDIDATES)
                                                   for box in saved_force), 'Accuracy coverage differs')
    forces = {}
    for box in (80, 160):
        arms = {arm: accuracy(box, arm, saved_force[str(box)][arm]) for arm in CANDIDATES}
        for arm, values in arms.items():
            for field in ('variance_blocks', 'mse_relative_blocks'):
                require(np.allclose(values[field], arms['current'][field], rtol=1e-4, atol=1e-14),
                        f'L{box}.{arm}: force-noise/error budget changed')
            values['variance_over_current'] = interval(values['variance_blocks'],
                                                        arms['current']['variance_blocks'], arithmetic=True)
        forces[str(box)] = arms
    driver = read(B / 'timing.json')
    require(isinstance(driver, list) and len(driver) == 60, 'Formal driver row count differs')
    driver_rows = {row['tag']: row for row in driver}
    require(len(driver_rows) == 60, 'Duplicate driver timing tags')
    windows = read(B / 'windows.json')
    require(set(windows) == {'80', '160'}, 'Shape-specific windows differ')
    expected_orders = [ARMS[i % 5:] + ARMS[:i % 5] for i in range(6)]
    expected_orders[-1] = tuple(reversed(ARMS))
    require(manifest['orders'] == [list(order) for order in expected_orders], 'Paired round orders differ')
    expected_sequence = [f'timing.L{box}.r{repeat}.{arm}' for box in (80, 160)
                         for repeat, order in enumerate(expected_orders) for arm in order]
    require([row['tag'] for row in driver] == expected_sequence, 'Actual timing round order differs')
    rows, pilots, groups = [], [], {}
    expected_tags = set()
    for box in (80, 160):
        window = windows[str(box)]
        require(window['target_s'] == 15 and int(window['steps']) >= 400 and int(window['steps']) % 200 == 0,
                f'L{box}: formal step count protocol differs')
        values = {arm: [] for arm in ARMS}
        for arm in ARMS:
            pilot = timing(f'pilot.L{box}.{arm}', box, arm)
            require(pilot['steps'] == 200, f'L{box}.{arm}: pilot length differs')
            pilots.append(pilot)
        fastest = min(row['ms_per_step'] for row in pilots if row['box_A'] == box)
        expected_steps = max(400, 200 * math.ceil(15000 / fastest / 200))
        require(int(window['steps']) == expected_steps, f'L{box}: formal length not calibrated from pilots')
        equal(float(window['fastest_pilot_ms']), fastest, f'L{box}: pilot calibration differs')
        for repeat, order in enumerate(expected_orders):
            for arm in order:
                tag = f'timing.L{box}.r{repeat}.{arm}'
                expected_tags.add(tag)
                row = timing(tag, box, arm)
                row['round'] = repeat
                require(row['steps'] == int(window['steps']) and row['loop_s'] >= 10,
                        f'{tag}: short or mismatched formal window')
                saved = driver_rows[tag]
                require(saved['candidate_arm'] == arm and saved['round'] == repeat and
                        saved['log_sha256'] == row['log_sha256'], f'{tag}: driver record differs')
                equal(float(saved['ms_per_step']), row['ms_per_step'], f'{tag}: driver timing differs')
                values[arm].append(row)
                rows.append(row)
        minimum = min(row['loop_s'] for samples in values.values() for row in samples)
        equal(float(window['minimum_loop_s']), minimum, f'L{box}: minimum formal duration differs')
        times = {arm: [row['ms_per_step'] for row in samples] for arm, samples in values.items()}
        groups[str(box)] = dict(steps=int(window['steps']), minimum_formal_s=minimum,
            median_ms={arm: float(np.median(samples)) for arm, samples in times.items()},
            paired_ratios={f'{a}_over_{b}': interval(times[a], times[b]) for a, b in COMPARISONS},
            median_components_ms={arm: {name: float(np.median([row['components_ms'][name] for row in samples]))
                                       for name in SECTIONS} for arm, samples in values.items()})
    require(set(driver_rows) == expected_tags and len(rows) == 60 and len(pilots) == 10,
            'Formal/pilot coverage differs')
    profiles = [profile(box, arm) for box in (80, 160) for arm in CANDIDATES]
    accounting = None
    if (B / 'slurm-accounting.json').is_file():
        accounting = read(B / 'slurm-accounting.json')
        require(str(accounting['job']) == str(manifest['job']) and accounting['state'] == 'COMPLETED' and
                accounting['exit_code'] == '0:0', 'Scheduler accounting incomplete/failed')
    result = dict(all_pass=True, job=manifest['job'], formal_windows=60, pilot_windows=10,
                  profile_windows=8, accuracy_cases=8, stages=list(ARMS),
                  binary_sha256=manifest['binary_sha256'], archive_sha256=ARCHIVE_SHA,
                  protocol_sha256=manifest['protocol'], minimum_formal_loop_s=min(row['loop_s'] for row in rows),
                  preparation=preparation, build=build, placement=placed, correctness=checks, force=forces,
                  timing=groups, rows=rows, pilots=pilots, profiles=profiles,
                  scheduler_accounting=accounting,
                  limitations=['One cfg1 configuration per size; one node and one allocation.',
                               'Near-frozen throughput; long-time MD stability untested.',
                               'Four candidate variance cases per box; no new archive variance or PPPM case.'])
    write(PREFIX.with_suffix('.json'), result)
    report(result)
    keys = ('tag', 'box_A', 'nodes', 'round', 'arm', 'steps', 'loop_s', 'ms_per_step',
            'log_sha256', 'invocation_sha256') + tuple(name + '_ms' for name in SECTIONS)
    with PREFIX.with_suffix('.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row[key] for key in keys if key in row},
                             **{name + '_ms': row['components_ms'][name] for name in SECTIONS}})
    write(B / 'audit-complete.json', dict(all_pass=True, job=manifest['job'], formal_windows=60,
        pilot_windows=10, profile_windows=8, accuracy_cases=8, force_comparisons=9, moving_cases=2,
        prepared_sha256=digest(B / 'prepared.json'), source_inventory_sha256=digest(B / 'source.json'),
        manifest_sha256=digest(B / 'manifest.json'), complete_sha256=digest(B / 'complete.json'),
        outputs={str(PREFIX.with_suffix(ext).relative_to(P)): digest(PREFIX.with_suffix(ext))
                 for ext in ('.md', '.json', '.csv')}))
    print('SINGLE_NODE_HOTSPOTS_AUDIT_ALL_PASS', flush=True)


if __name__ == '__main__':
    main()
