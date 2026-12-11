#!/usr/bin/env python3
"""Audit the approved finite multi-node follow-up from bounded raw outputs.

This never imports the campaign parser, launches a process, or loads force NPZ
files/full trajectories. Run only after the approved campaign is complete.
"""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

import numpy as np

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
Q = P / 'test/rbdmk/multi_node_hotspots'
B = P / 'test/rbdmk/build-multi-node-hotspots'
C = P / 'test/rbdmk/build-single-node-hotspots'
A = P / 'test/rbdmk/build-staged-acceleration'
PREFIX = P / 'test/rbdmk/multi_node_hotspots_2026-10-10'
HELPER = 'test/rbdmk/single_node_hotspots_audit_corrected.py'
CANDIDATE_SHA = 'ba197b83df068438c5a8d976125f24a2b3ad2a7157254da9e728a1df726d7011'
ARCHIVE_SHA = '68942088464b118816abfa8b74470c4e417f7e55cf00320e96ccc587851b8323'
ARMS = ('archive', 'current', 'both', 'both_overlap', 'both_merged', 'current_merged')
CANDIDATES = ARMS[1:]
NAMES = ('RBDMK_REUSE_CACHES', 'RBDMK_PAIR_SIMD', 'RBDMK_TREE_OVERLAP',
         'RBDMK_TREE_REDUCE_MERGE', 'RBDMK_PAIR_PACK', 'RBDMK_HEAD_RUN_EVAL')
BITS = dict(zip(ARMS, ('111100', '110000', '110011', '111011', '111111', '111100')))
CONTROLS = {arm: dict(zip(NAMES, bits)) for arm, bits in BITS.items()}
SHAPES = ((80, 2), (80, 4), (160, 2), (160, 4))
ORDERS = tuple(tuple(ARMS[(index + repeat) % 6] for index in (0, 1, 5, 2, 4, 3))
               for repeat in range(6))
CONTRASTS = (('current', 'both'), ('current_merged', 'both_merged'),
             ('both', 'both_overlap'), ('both_overlap', 'both_merged'),
             ('archive', 'current_merged'), ('archive', 'both_merged'))
SECTIONS = ('Pair', 'Kspace', 'Comm', 'Modify', 'Neigh', 'Other')
PRESSURE = ('scalar', 'xx', 'yy', 'zz', 'xy', 'xz', 'yz')
PHASES = ('leaf inject', 'reduce_leaves', 'upward', 'twist tables', 'lateral',
          'lat post', 'lat pack', 'lat wait', 'lat O2I', 'downward', 'scatter',
          'particle eval', 'far field', 'TREE TOTAL')
COUNTS = dict(formal_windows=144, pilot_windows=24, profile_windows=20,
              accuracy_cases=8, force_cases=26, force_comparisons=29,
              pressure_cases=2, moving_cases=2)
PROTOCOL_NAMES = ('PLAN.md', 'common.py', 'campaign.py', 'campaign.sbatch', 'audit.py', 'prepare.py')
DEPENDENCIES = (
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
    'test/rbdmk/icpx_flags.sh', 'cmake/Modules/RBDMKProduction.cmake', HELPER,
)
EVIDENCE = tuple(str((folder / name).relative_to(P)) for folder, names in (
    (C, ('source.json', 'prepared.json', 'build-complete.json', 'audit-complete.json',
         'integration.json', 'manifest.json')),
    (A, ('build-complete.json', 'audit-complete.json', 'manifest.json')))
    for name in names)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def project_path(value):
    """Reject outside paths and descendant symlinks without resolving them."""
    path = Path(value)
    if not path.is_absolute():
        path = P / path
    require('..' not in path.parts and path.parts[:len(P.parts)] == P.parts,
            f'Outside-project path: {path}')
    current = P
    for part in path.parts[len(P.parts):]:
        current = current / part
        require(not current.is_symlink(), f'Symlink refused: {current}')
    return path


def text(path, maximum=8 * 1024 * 1024):
    path = project_path(path)
    require(path.stat().st_size <= maximum, f'Oversized bounded record: {path}')
    return path.read_text()


def read(path):
    return json.loads(text(path))


def write(path, value):
    project_path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def digest(path):
    checksum = hashlib.sha256()
    with project_path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1048576), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def check_map(values, label, folder=P):
    require(isinstance(values, dict) and values, f'{label}: empty hash inventory')
    for rel, checksum in values.items():
        require(not Path(rel).is_absolute() and '..' not in Path(rel).parts and
                re.fullmatch('[0-9a-f]{64}', checksum), f'{label}: invalid hash/path {rel}')
        require(digest(folder / rel) == checksum, f'{label}: changed file {rel}')


def import_pure_helpers(prepared):
    """Only import pure audit helpers after verifying their frozen source hash."""
    global finite, equal, interval, marker, selected_dump
    require(HELPER in prepared['dependencies'] and
            digest(HELPER) == prepared['dependencies'][HELPER], 'Pure audit helper is not frozen')
    spec = importlib.util.spec_from_file_location('multinode_pure_audit_helpers', project_path(HELPER))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.project_path = project_path
    finite, equal, interval = module.finite, module.equal, module.interval
    marker, selected_dump = module.marker, module.selected_dump


def expected_binary(arm):
    require(arm in ARMS, f'Unknown arm: {arm}')
    return (str(A / 'binary/lmp'), ARCHIVE_SHA) if arm == 'archive' else (str(C / 'binary/lmp'), CANDIDATE_SHA)


def provenance(prepared):
    require(prepared['all_pass'] is True and prepared['resources_approved'] is True,
            'Explicit resource approval/preparation is missing')
    wanted_protocol = {str((Q / name).relative_to(P)) for name in PROTOCOL_NAMES}
    require(set(prepared['protocol']) == wanted_protocol and
            set(DEPENDENCIES) <= set(prepared['dependencies']) and
            set(EVIDENCE) <= set(prepared['evidence']), 'Frozen protocol/dependency/evidence coverage differs')
    for name in ('protocol', 'dependencies', 'evidence'):
        check_map(prepared[name], name)
    require(not set(prepared['protocol']) & set(prepared['dependencies']), 'Overlapping protocol keys')
    require(manifest['protocol'] == {**prepared['protocol'], **prepared['dependencies']} and
            manifest['new_protocol'] == prepared['protocol'] and
            manifest['dependencies'] == prepared['dependencies'] and
            manifest['evidence'] == prepared['evidence'], 'Manifest frozen bindings differ')
    require(manifest['prepared_sha256'] == digest(B / 'prepared.json') and
            manifest['source_inventory_sha256'] == prepared['source_inventory_sha256'] == digest(C / 'source.json'),
            'Preparation/source inventory hashes differ')
    require(set(prepared['binaries']) == {'candidate', 'archive'}, 'Prepared binary inventory differs')
    for key, path, checksum in (('candidate', C / 'binary/lmp', CANDIDATE_SHA),
                                ('archive', A / 'binary/lmp', ARCHIVE_SHA)):
        record = prepared['binaries'][key]
        require(record['path'] == str(path) and record['sha256'] == checksum and
                record['bytes'] == project_path(path).stat().st_size and digest(path) == checksum,
                f'{key}: binary binding/hash changed')
    source = read(C / 'source.json')
    built, previous = read(C / 'build-complete.json'), read(C / 'prepared.json')
    require(len(source) == prepared['source_files'] == 51 and
            source == prepared['source'] == previous['source'] == built['source'] and
            built == manifest['candidate_build'] and built['all_pass'] is True and previous['all_pass'] is True and
            built['binary'] == str(C / 'binary/lmp') and built['binary_sha256'] == CANDIDATE_SHA,
            'Candidate build/source binding differs')
    # build.archive_sha256 identifies liblammps.a, not the archived executable.
    check_map(source, 'frozen candidate source', C / 'source')
    source_bytes = sum(project_path(C / 'source' / rel).stat().st_size for rel in source)
    require(source_bytes == prepared['source_bytes'] == previous['source_bytes'], 'Source byte count changed')
    wanted_gates = {'test_near_reuse', 'test_pair_simd', 'test_step_cache', 'test_treeinject',
                    'test_treepipe', 'test_treeleaf', 'test_pair_pack', 'test_head_run_eval'}
    require(set(built['gates']) == wanted_gates and all(built['pair_codegen'].values()),
            'Candidate standalone gate/codegen coverage differs')
    for gate in built['gates'].values():
        require(gate['build']['returncode'] == 0 and gate['tests'] and
                all(row['returncode'] == 0 for row in gate['tests']), 'Candidate gate was unsuccessful')
    archive_build = read(A / 'build-complete.json')
    require(archive_build['all_pass'] is True and archive_build['binary_sha256'] == ARCHIVE_SHA,
            'Archived executable build binding differs')
    prior_manifests = {str(folder): read(folder / 'manifest.json') for folder in (C, A)}
    require(prior_manifests[str(C)]['binary_sha256'] == CANDIDATE_SHA and
            prior_manifests[str(C)]['archive_sha256'] == ARCHIVE_SHA and
            prior_manifests[str(A)]['binary_sha256'] == ARCHIVE_SHA, 'Prior binary manifests differ')
    for folder, count in ((C, 60), (A, 216)):
        audited = read(folder / 'audit-complete.json')
        require(audited['all_pass'] is True and audited['formal_windows'] == count,
                f'{folder.name}: prior audit incomplete')
        expected_manifest = (audited['manifest_sha256'] if folder == C else audited['evidence']['manifest.json'])
        require(expected_manifest == digest(folder / 'manifest.json'), 'Prior audited manifest changed')
        check_map(audited['outputs'], 'prior audited output')
    candidate_audit = read(C / 'audit-complete.json')
    require(candidate_audit['prepared_sha256'] == digest(C / 'prepared.json') and
            candidate_audit['source_inventory_sha256'] == digest(C / 'source.json'),
            'Candidate audit source/preparation binding differs')
    integrated = read(C / 'integration.json')
    require(integrated['all_pass'] is True and integrated['source_only'] is True and
            integrated['candidate_binary_sha256'] == CANDIDATE_SHA and len(integrated['source']) == 9 and
            all(source[rel] == checksum for rel, checksum in integrated['source'].items()),
            'Integration does not match tested source')
    require(configs == prepared['configs'] == read('test/rbdmk/build-grid-mpi-external/configs.json') and
            set(configs) == {'80', '160'}, 'Original configuration metadata differs')
    for box, atoms in (('80', 51345), ('160', 410763)):
        require(configs[box]['atoms'] == atoms and digest(configs[box]['path']) == configs[box]['sha256'],
                f'L{box}: original configuration changed')
    require(prepared['intended_formal_windows'] == 144 and prepared['intended_pilots'] == 24 and
            prepared['intended_profiles'] == 20 and prepared['intended_accuracy_cases'] == 8 and
            prepared['intended_force_comparisons'] == 29 and prepared['intended_moving_cases'] == 2,
            'Prepared campaign counts differ')
    return dict(all_pass=True, source_files=51, source_bytes=source_bytes,
                prepared_sha256=digest(B / 'prepared.json'), source_inventory_sha256=digest(C / 'source.json'),
                protocol_sha256=manifest['protocol'], evidence_sha256=prepared['evidence'],
                helper_sha256=prepared['dependencies'][HELPER], prior_gate_names=sorted(wanted_gates))


def load_case(tag, box, arm, nodes, phase):
    require((box, nodes) in SHAPES and arm in ARMS and Path(tag).name == tag, 'Invalid raw case identity')
    folder = B / 'runs' / tag
    invocation = read(folder / 'invocation.json')
    require(invocation['stage'] == invocation['arm'] == arm and invocation['controls'] == CONTROLS[arm],
            f'{tag}: arm/control record differs')
    env = invocation['environment']
    require(set(env) == set(NAMES) | {'RBDMK_NEAR_VEC', 'OMP_NUM_THREADS', 'RBDMK_TREE_STATS'} and
            {name: env[name] for name in NAMES} == CONTROLS[arm] and
            env['RBDMK_NEAR_VEC'] == '2' and env['OMP_NUM_THREADS'] == '1',
            f'{tag}: explicit runtime environment differs')
    binary, checksum = expected_binary(arm)
    require(invocation['binary'] == binary and invocation['binary_sha256'] == checksum,
            f'{tag}: executable differs')
    args = invocation['args']
    for token in (f'--nodes={nodes}', f'--ntasks={96 * nodes}', '--ntasks-per-node=96',
                  '--cpu-bind=cores', '--exact', '--nodelist=' + ','.join(manifest['hosts'][:nodes]), binary):
        require(args.count(token) == 1, f'{tag}: missing/duplicate launcher argument {token}')
    require(args.count('-in') == 1 and args.index('-in') + 1 < len(args) and
            project_path(args[args.index('-in') + 1]) == folder / 'input.lammps', f'{tag}: input path differs')
    variables = invocation['variables']
    require(variables['cfg'] == configs[str(box)]['path'] and float(variables['L']) == box,
            f'{tag}: original configuration differs')
    cli_vars = [(args[i + 1], args[i + 2]) for i, arg in enumerate(args) if arg == '-v' and i + 2 < len(args)]
    require(len(cli_vars) == len(variables) and len(dict(cli_vars)) == len(cli_vars) and
            dict(cli_vars) == {name: str(value) for name, value in variables.items()},
            f'{tag}: recorded variables differ from command arguments')
    template = [sha for rel, sha in manifest['protocol'].items() if Path(rel).name == 'in.' + phase]
    require(len(template) == 1 and digest(folder / 'input.lammps') == invocation['input_sha256'] == template[0],
            f'{tag}: unfrozen input template')
    log = text(folder / 'log.lammps')
    require(digest(folder / 'log.lammps') == invocation['log_sha256'] and
            not re.search(r'^\s*ERROR|\b(?:nan|inf)\b', log, re.M | re.I), f'{tag}: failed/changed output')
    require(re.search(r'^pair_style lj/cut/coul/rbdmk 10 10$', log, re.M), f'{tag}: fused pair/cutoff differs')
    # Ignore the earlier unexpanded command echoed by LAMMPS; validate every expanded numeric command.
    commands = re.findall(r'^kspace_style rbdmk ([0-9.eE+-]+) ([0-9.eE+-]+) (\d+) (\d+) (\d+) '
                          r'head (\d+) exchange tree$', log, re.M)
    require(commands and all(tuple(map(float, row)) == (.001, box / 4, 200, 200, 120, 6) for row in commands),
            f'{tag}: expanded algorithm parameters differ')
    modes = re.findall(r'^\s*RBDMK head: n=(\d+) \|H\|=(\d+)', log, re.M)
    require(modes and set(modes) == {('6', '1095')} and 'tail p=120' in log and 'TREE backend' in log,
            f'{tag}: head/sampling/tree differs')
    stage = re.findall(r'^\s*RBDMK stage controls: reuse=(\d+) overlap=(\d+) merge=(\d+)$', log, re.M)
    wanted_stage = (BITS[arm][0], BITS[arm][2], BITS[arm][3])
    require(stage and set(stage) == {wanted_stage}, f'{tag}: effective stage controls differ')
    pair = re.findall(r'^\s*RBDMK Pair kernel: (\S+)$', log, re.M)
    wanted_pair = 'avx512-x8-pack' if BITS[arm][4] == '1' else 'avx512-x8'
    require(pair and set(pair) == {wanted_pair} and invocation['pair_kernel'] == wanted_pair,
            f'{tag}: effective Pair mismatch/fallback')
    head_run = None
    if arm != 'archive':
        head = re.findall(r'^\s*RBDMK head controls: run_eval=(\d+)$', log, re.M)
        require(head and set(head) == {BITS[arm][5]}, f'{tag}: effective head-run control differs')
        head_run = int(BITS[arm][5])
    require(invocation['head_run_eval'] == head_run, f'{tag}: head-run record differs')
    return folder, invocation, log


def saved_identity(saved, invocation, folder, box, arm, nodes):
    require(saved['tag'] == folder.name and saved['arm'] == saved['stage'] == arm and
            saved['box_A'] == box and saved['nodes'] == nodes and saved['ranks'] == 96 * nodes and
            saved['controls'] == CONTROLS[arm] and saved['binary'] == invocation['binary'] and
            saved['binary_sha256'] == invocation['binary_sha256'] and
            saved['pair_kernel'] == invocation['pair_kernel'] and
            saved['head_run_eval'] == invocation['head_run_eval'] and
            saved['log_sha256'] == invocation['log_sha256'] and
            saved['invocation_sha256'] == digest(folder / 'invocation.json'), f'{folder.name}: result identity differs')


def timing(tag, box, arm, nodes, profile=False):
    folder, invocation, log = load_case(tag, box, arm, nodes, 'timing')
    v = invocation['variables']
    for name, value in (('rcut', 10), ('pf', 200), ('pn', 120), ('npl', 200), ('head', 6),
                        ('warmup', 200), ('offset', 9000000)):
        require(float(v[name]) == value, f'{tag}: {name} differs')
    require(v['method'] == 'sampled' and float(v['acc']) == .001, f'{tag}: method differs')
    loops = re.findall(r'^Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms$', log, re.M)
    require(len(loops) == 2, f'{tag}: expected separate warmup/formal loops')
    for row, steps in zip(loops, (200, int(v['steps']))):
        require(tuple(map(int, row[1:])) == (96 * nodes, steps, configs[str(box)]['atoms']) and
                np.isfinite(float(row[0])) and float(row[0]) > 0, f'{tag}: loop geometry/duration differs')
    require(re.search(r'^timestep 1e-6$', log, re.M) and
            re.search(r'^fix shk all shake 1e-6 100 0 b 1 a 1$', log, re.M) and
            re.search(r'^velocity all set 0 0 0$', log, re.M) and
            re.search(r'^run \d+ pre no$', log, re.M) and
            re.search(r'^WATER_DONE method=sampled kind=timing$', log, re.M), f'{tag}: timing protocol/incomplete run')
    require('kspace/variance' not in log and 'store/state' not in log, f'{tag}: timing has accuracy instrumentation')
    require(('RBDMK_TREE_STATS is set' in log) == profile and
            invocation['environment']['RBDMK_TREE_STATS'] == ('1' if profile else '0'),
            f'{tag}: instrumentation differs')
    components = {}
    for name in SECTIONS[:-1]:
        entries = re.findall(r'^' + name + r'\s*\|\s*(\S+)\s*\|\s*(\S+)\s*\|\s*(\S+)', log, re.M)
        require(len(entries) == 2, f'{tag}: {name} timing rows differ')
        low, mean, high = finite(entries[-1], f'{tag}: {name}', True)
        require(low <= mean + 1e-4 and mean <= high + 1e-4, f'{tag}: {name} min/mean/max order')
        components[name] = float(1000 * mean / int(v['steps']))
    other = re.findall(r'^Other\s*\|\s*\|\s*(\S+)\s*\|', log, re.M)
    require(len(other) == 2, f'{tag}: Other timing rows differ')
    components['Other'] = float(1000 * finite([other[-1]], f'{tag}: Other', True)[0] / int(v['steps']))
    seconds = float(loops[-1][0])
    result = dict(tag=tag, box_A=box, nodes=nodes, arm=arm, steps=int(v['steps']), loop_s=seconds,
                  ms_per_step=1000 * seconds / int(v['steps']), components_ms=components,
                  log_sha256=digest(folder / 'log.lammps'), invocation_sha256=digest(folder / 'invocation.json'))
    saved = read(folder / 'result.json')
    saved_identity(saved, invocation, folder, box, arm, nodes)
    equal(float(saved['loop_s']), seconds, f'{tag}: saved loop duration')
    equal(float(saved['ms_per_step']), result['ms_per_step'], f'{tag}: saved throughput')
    return result


def profile(box, arm, nodes):
    tag = f'profile.L{box}.n{nodes}.{arm}'
    result = timing(tag, box, arm, nodes, profile=True)
    require(result['steps'] == 500, f'{tag}: profile length differs')
    log = text(B / 'runs' / tag / 'log.lammps')
    sections = re.split(r'^RBDMK tree phase timers\s+\((\d+) steps, (\d+) ranks;', log, flags=re.M)
    require(len(sections) == 7 and int(sections[4]) == 500 and int(sections[5]) == 96 * nodes,
            f'{tag}: warmup/formal timer tables differ')
    # Names such as scatter recur in the communication table: stop before that boundary.
    parts = re.split(r'^RBDMK tree comm metrics\b', sections[6], maxsplit=1, flags=re.M)
    require(len(parts) == 2, f'{tag}: missing phase/communication boundary')
    number = r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
    phases = {}
    for name in PHASES:
        rows = re.findall(r'^\s*' + re.escape(name) + r'\s+' + number + r'\s+' + number + r'\s+' + number,
                          parts[0], re.M)
        require(len(rows) == 1, f'{tag}: {name} phase row differs')
        maximum, mean, imbalance = finite(rows[0], f'{tag}: {name}', True)
        require(maximum + 1e-4 >= mean, f'{tag}: phase maximum below rank mean')
        phases[name] = dict(max_ms_per_step=float(maximum), mean_ms_per_step=float(mean),
                            max_over_mean_rounded=float(imbalance))
    comm = re.split(r'^RBDMK tree comm metrics \[([^\]]+)\]\s+\(LAST STEP of the run, (\d+) ranks;',
                    'RBDMK tree comm metrics' + parts[1], flags=re.M)
    require(len(comm) == 7 and {comm[1], comm[4]} == {'tail channel (float)', 'head channel (fp32)'},
            f'{tag}: diagnostic channel coverage differs')
    channels = {}
    for index in (1, 4):
        require(int(comm[index + 1]) == 96 * nodes, f'{tag}: channel diagnostic rank count differs')
        body = comm[index + 2]
        total = re.findall(r'^\s*TOTAL\s+MPI messages (\d+)\s+MPI bytes (\d+).*?max endpoint load (\d+) B', body, re.M)
        inter = re.findall(r'^\s*SECTION15 aggregate inter-node bytes (\d+).*?messages (\d+)\s', body, re.M)
        require(len(total) == len(inter) == 1, f'{tag}: channel diagnostic totals differ')
        messages, wire_bytes, endpoint = map(int, total[0])
        inter_bytes, inter_messages = map(int, inter[0])
        channels[comm[index]] = dict(messages=messages, bytes=wire_bytes, max_endpoint_bytes=endpoint,
                                     channel_inter_node_bytes=inter_bytes, channel_inter_node_messages=inter_messages)
    aggregate = re.findall(r'^\s*SECTION15-TOTAL .*?PER STEP inter-node bytes (\d+).*?messages ' + number,
                           'RBDMK tree comm metrics' + parts[1], re.M)
    require(len(aggregate) == 1, f'{tag}: complete inter-node summary differs')
    result.update(phases=phases, communication_last_step=channels,
                  complete_inter_node_last_step=dict(bytes=int(aggregate[0][0]), messages=float(aggregate[0][1])),
                  interpretation='Diagnostic phase maxima can belong to different ranks and cannot be added. '
                                 'Far overlap changes timer attribution; last-step channel totals are not formal wall time.')
    return result


def accuracy(box, arm, nodes, saved):
    tag = f'accuracy.L{box}.n{nodes}.{arm}'
    folder, invocation, log = load_case(tag, box, arm, nodes, 'accuracy')
    require(arm in ('current', 'both_merged') and invocation['environment']['RBDMK_TREE_STATS'] == '0' and
            re.search(r'^timestep 0$', log, re.M) and 'fix shk' not in log and
            re.search(r'^(?:HEAD|STAGE)_ACCURACY_DONE\b', log, re.M), f'{tag}: fixed accuracy protocol differs')
    require(re.search(r'^pair_style lj/cut/coul/long 10 14$', log, re.M) and
            re.search(r'^pair_modify mix geometric table 0$', log, re.M) and
            re.search(r'^kspace_modify diff ik order 7$', log, re.M) and
            re.search(r'^kspace_style pppm 1e-10$', log, re.M) and
            re.search(r'^kspace_style pppm 1e-11$', log, re.M), f'{tag}: high-precision reference differs')
    reference = marker(log, 'HEAD_REFERENCE')
    norm, convergence = finite([reference['norm'], reference['convergence']], f'{tag}: reference', True)
    displacement = float(marker(log, 'HEAD_DISPLACEMENT')['maximum_squared'])
    require(norm > 0 and convergence <= 1e-6 and displacement == 0, f'{tag}: reference/coordinate gate failed')
    old_norm = old_report['force'][str(box)]['head6']['reference_norm']
    require(abs(norm / old_norm - 1) <= 1e-6, f'{tag}: archived electrostatic norm differs')
    arrays = {}
    for name, filename in (('variance', 'variance-blocks.dat'), ('mse', 'mse-blocks.dat')):
        path = project_path(folder / filename)
        require(path.stat().st_size <= 16384, f'{tag}: oversized scalar-only file')
        data = finite(np.loadtxt(path, ndmin=2), f'{tag}: {filename}', True)
        require(data.ndim == 2 and data.shape[1] == 2 and len(data) <= 10, f'{tag}: scalar block shape differs')
        data = data[data[:, 0] > 9000000]
        require(data.shape == (8, 2) and np.array_equal(data[:, 0], 9000000 + 32 * np.arange(1, 9)),
                f'{tag}: incomplete/nonmatching 256-draw blocks')
        arrays[name] = data[:, 1]
    variance, mse = arrays['variance'], arrays['mse'] / norm
    result = dict(reference_norm=float(norm), reference_convergence=float(convergence),
                  reference_norm_relative_delta=float(norm / old_norm - 1),
                  frozen_maximum_squared_displacement=displacement,
                  variance_absolute=float(variance.mean()), variance_blocks=variance.tolist(),
                  variance_relative=float(3 * configs[str(box)]['atoms'] * variance.mean() / norm),
                  mse_relative_blocks=mse.tolist(), rms_single_draw_relative=float(np.sqrt(mse.mean())),
                  blocks=8, block_size=32, variance_samples=256, force_error_samples=256,
                  log_sha256=digest(folder / 'log.lammps'), invocation_sha256=digest(folder / 'invocation.json'),
                  variance_file_sha256=digest(folder / 'variance-blocks.dat'),
                  mse_file_sha256=digest(folder / 'mse-blocks.dat'))
    saved_identity(saved, invocation, folder, box, arm, nodes)
    for name in ('reference_norm', 'reference_convergence', 'reference_norm_relative_delta',
                 'frozen_maximum_squared_displacement', 'variance_absolute', 'variance_relative',
                 'rms_single_draw_relative'):
        equal(float(saved[name]), result[name], f'{tag}: saved {name}')
    for name in ('variance_blocks', 'mse_relative_blocks'):
        require(np.allclose(saved[name], result[name], rtol=1e-12, atol=0), f'{tag}: saved {name} differs')
    require(saved['blocks'] == 8 and saved['block_size'] == 32 and saved['variance_samples'] ==
            saved['force_error_samples'] == 256, f'{tag}: sample count differs')
    return result


def verify_record(tag, box, arm, nodes, moving=False, pressure=False):
    folder, invocation, log = load_case(tag, box, arm, nodes, 'moving' if moving else 'verify')
    saved = read(folder / 'result.json')
    saved_identity(saved, invocation, folder, box, arm, nodes)
    v = invocation['variables']
    require(invocation['moving'] is moving and invocation['pressure'] is pressure and
            invocation['force_sample_limit'] == saved['force_sample_limit'] == 1024 and
            invocation['environment']['RBDMK_TREE_STATS'] == '0' and v['method'] == 'sampled' and
            int(v['offset']) == 9000000 and int(v['stride']) == math.ceil(configs[str(box)]['atoms'] / 1024) and
            int(v['pressure']) == int(pressure) and v['newton'] == ('off' if pressure else 'on'),
            f'{tag}: verification/sample/Newton controls differ')
    fields = {name: float(value) for name, value in marker(log, 'VERIFY_DONE').items()}
    fields.update({name: float(value) for name, value in marker(log, 'VERIFY_SUM').items()})
    require(set(fields) == {'energy', 'norm2', 'px', 'py', 'pz', 'sx', 'sy', 'sz'} and fields['norm2'] > 0,
            f'{tag}: global force markers differ')
    finite(list(fields.values()), f'{tag}: global force scalars')
    for name, value in fields.items():
        equal(float(saved[name]), value, f'{tag}: saved scalar {name}')
    require(saved['stats'] == fields and saved['projections'] == {name: fields[name] for name in ('px', 'py', 'pz')},
            f'{tag}: duplicate saved statistics differ')
    step, sample = selected_dump(folder / 'sample.dump')
    require(np.equal(sample[:, 0] % int(v['stride']), 0).all() and
            (sample[:, 0] <= configs[str(box)]['atoms']).all() and
            saved['sample_path'] == str(folder / 'sample.dump') and
            saved['sample_sha256'] == digest(folder / 'sample.dump'), f'{tag}: selected sample differs')
    pair_pressure = None
    if pressure:
        raw = marker(log, 'VERIFY_PRESSURE')
        require(set(raw) == set(PRESSURE) and re.search(r'^newton off$', log, re.M), f'{tag}: pressure marker differs')
        pair_pressure = {name: float(raw[name]) for name in PRESSURE}
        finite(list(pair_pressure.values()), f'{tag}: pair pressure')
        require(saved['pair_pressure'] == pair_pressure, f'{tag}: saved pressure tensor differs')
    else:
        require('pair_pressure' not in saved and re.search(r'^newton on$', log, re.M), f'{tag}: unexpected pressure/Newton')
    loops = re.findall(r'^Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms$', log, re.M)
    require(len(loops) == 1 and np.isfinite(float(loops[0][0])) and float(loops[0][0]) >= 0,
            f'{tag}: verification loop missing/nonfinite')
    if moving:
        raw = marker(log, 'MOVING_DONE')
        require(int(raw['steps']) == saved['moving_steps'] == int(v['steps']) == 200 and
                int(raw['finalstep']) == saved['finalstep'] == step == 9000200 and
                np.isfinite(float(raw['temp'])) and float(raw['temp']) > 0, f'{tag}: moving smoke incomplete')
        equal(float(saved['final_temperature']), float(raw['temp']), f'{tag}: final temperature differs')
        require(re.search(r'^timestep 0.5$', log, re.M) and
                re.search(r'^velocity all create 298 743987 mom yes rot yes dist gaussian$', log, re.M) and
                re.search(r'^fix shk all shake 1e-6 100 0 b 1 a 1$', log, re.M) and
                re.search(r'^neigh_modify delay 0 every 1 check no$', log, re.M) and
                tuple(map(int, loops[0][1:])) == (96 * nodes, 200, configs[str(box)]['atoms']),
                f'{tag}: moving protocol/loop differs')
    else:
        require(step == 9000000 and re.search(r'^timestep 0$', log, re.M) and 'fix shk' not in log and
                tuple(map(int, loops[0][1:])) == (96 * nodes, 0, configs[str(box)]['atoms']),
                f'{tag}: fixed-force coordinates/loop differs')
    return dict(fields=fields, sample=sample, step=step, pair_pressure=pair_pressure,
                log_sha256=digest(folder / 'log.lammps'), result_sha256=digest(folder / 'result.json'),
                invocation_sha256=digest(folder / 'invocation.json'), sample_sha256=digest(folder / 'sample.dump'),
                selected_atoms=len(sample), moving_steps=200 if moving else 0)


def correctness(saved):
    require(saved['all_pass'] is True and saved['force_cases'] == 26 and saved['pressure_cases'] == 2 and
            len(saved['comparisons']) == 29 and len(saved['moving']) == 2, 'Missing force/moving coverage')
    expected, identities = {}, {}
    for box, nodes in SHAPES:
        prefix = f'verify.L{box}.n{nodes}.'
        for arm in ARMS:
            identities[prefix + arm] = (box, arm, nodes, False, False)
            if arm != 'current':
                expected[(prefix + 'current', prefix + arm)] = 1e-12 if arm == 'both' else 1e-6
        expected[(prefix + 'archive', prefix + 'current_merged')] = 1e-12
        expected[(prefix + 'current_merged', prefix + 'both_merged')] = 1e-12
    pressure_tags = tuple(f'verify.L80.n4.{arm}.newtonoff.pressure' for arm in ('current', 'both_merged'))
    expected[pressure_tags] = 1e-6
    for tag, arm in zip(pressure_tags, ('current', 'both_merged')):
        identities[tag] = (80, arm, 4, False, True)
    require({(row['reference_tag'], row['candidate_tag']) for row in saved['comparisons']} == set(expected),
            'Missing/extra/duplicate fixed force comparisons')
    records = {tag: verify_record(tag, *identity) for tag, identity in identities.items()}
    result = []
    for row in saved['comparisons']:
        tags = row['reference_tag'], row['candidate_tag']
        tolerance = expected[tags]
        require(float(row['tolerance']) == tolerance and row['input_coordinates_equal'] is True,
                f'{tags}: force tolerance/coordinate gate changed')
        a, b = (records[tag] for tag in tags)
        aa, bb = a['sample'], b['sample']
        require(aa.shape == bb.shape and np.array_equal(aa[:, :4], bb[:, :4]) and a['step'] == b['step'],
                f'{tags}: selected IDs/input coordinates differ')
        delta = bb[:, 4:] - aa[:, 4:]
        force = float(np.linalg.norm(delta) / max(float(np.linalg.norm(aa[:, 4:])), 1.0))
        maximum = float(np.max(np.abs(delta), initial=0))
        af, bf = a['fields'], b['fields']
        norm = abs(bf['norm2'] - af['norm2']) / max(abs(af['norm2']), 1.0)
        energy = abs(bf['energy'] - af['energy']) / max(abs(af['energy']), 1.0)
        projection = max(abs(bf[key] - af[key]) for key in ('px', 'py', 'pz')) / max(np.sqrt(af['norm2']), 1.0)
        require(force <= tolerance and norm <= max(2 * tolerance, 1e-13) and
                energy <= max(2 * tolerance, 1e-13) and projection <= max(100 * tolerance, 1e-11),
                f'{tags}: force/energy/norm/projection gate failed')
        pressure_error = None
        if tags == pressure_tags:
            p0, p1 = (np.asarray([record['pair_pressure'][name] for name in PRESSURE]) for record in (a, b))
            pressure_error = float(np.linalg.norm(p1 - p0) / max(float(np.linalg.norm(p0)), 1.0))
            require(pressure_error <= max(2 * tolerance, 1e-12), f'{tags}: Newton-off pair pressure changed')
            equal(float(row['pair_pressure_relative_error']), pressure_error, f'{tags}: saved pressure error', 1e-15)
        else:
            require(row['pair_pressure_relative_error'] is None, f'{tags}: unexpected pressure comparison')
        for name, value in (('relative_force_error', force), ('max_absolute_force_difference', maximum),
                            ('norm_relative_error', norm), ('energy_relative_error', energy),
                            ('projection_relative_error', projection)):
            equal(float(row[name]), value, f'{tags}: saved {name}', 1e-15)
        require(row['reference_sample_sha256'] == a['sample_sha256'] and
                row['candidate_sample_sha256'] == b['sample_sha256'], f'{tags}: comparison sample hashes differ')
        result.append(dict(row, independent_force_relative_error=force, independent_norm_relative_error=norm,
                           independent_energy_relative_error=energy, independent_projection_relative_error=float(projection),
                           independent_pressure_relative_error=pressure_error))
    moving_tags = {f'moving.L80.n4.{arm}' for arm in ('current', 'both_merged')}
    require({row['tag'] for row in saved['moving']} == moving_tags, 'Missing/extra moving smoke cases')
    for row in saved['moving']:
        records[row['tag']] = verify_record(row['tag'], 80, row['arm'], 4, moving=True)
        equal(float(row['norm2']), records[row['tag']]['fields']['norm2'], f'{row["tag"]}: saved moving norm')
    raw = {tag: {name: value for name, value in record.items() if name != 'sample'} for tag, record in records.items()}
    require(len(raw) == 28, 'Raw force/moving record coverage differs')
    return dict(all_pass=True, comparisons=result, ordinary_force_cases=24, pressure_cases=2,
                moving=saved['moving'], raw_records=raw,
                interpretation='Identical-coordinate force gates use <=1024 selected atoms plus global statistics. '
                               'Moving cases check finite 200-step trajectories; their final forces are not compared.')


def placement():
    summaries = {}
    for nodes in (2, 4):
        folder = B / 'runs' / f'placement.n{nodes}'
        rows = [json.loads(line[len('MPI_PROBE '):]) for line in text(folder / 'launcher.log').splitlines()
                if line.startswith('MPI_PROBE ')]
        require(len(rows) == 96 * nodes and sorted(row['rank'] for row in rows) == list(range(96 * nodes)) and
                all(row['ranks'] == 96 * nodes for row in rows) and
                {row['host'] for row in rows} == set(manifest['hosts'][:nodes]), f'n{nodes}: placement geometry differs')
        hosts = {}
        for host in manifest['hosts'][:nodes]:
            local = [row for row in rows if row['host'] == host]
            require(len(local) == 96, f'{host}: ranks per node differ')
            used = set()
            for row in local:
                affinity = set(row['affinity'])
                require(affinity and all(isinstance(cpu, int) and cpu >= 0 for cpu in affinity) and not used & affinity,
                        f'{host}: empty/overlapping CPU affinity')
                used.update(affinity)
            hosts[host] = dict(ranks=96, affinity_union=sorted(used))
        require(read(folder / 'result.json') == rows, f'n{nodes}: saved placement differs')
        summaries[str(nodes)] = dict(ranks=96 * nodes, hosts=hosts, launcher_sha256=digest(folder / 'launcher.log'))
    return summaries


def paired_groups():
    driver = read(B / 'timing.json')
    require(isinstance(driver, list) and len(driver) == 144, 'Formal driver count differs')
    expected_sequence = [f'timing.L{box}.n{nodes}.r{repeat}.{arm}' for box, nodes in SHAPES
                         for repeat, order in enumerate(ORDERS) for arm in order]
    require([row['tag'] for row in driver] == expected_sequence, 'Actual six-round Williams order differs')
    driver_rows = {row['tag']: row for row in driver}
    require(len(driver_rows) == 144, 'Duplicate driver timing tags')
    windows = read(B / 'windows.json')
    require(set(windows) == {f'L{box}.n{nodes}' for box, nodes in SHAPES}, 'Timing shape coverage differs')
    rows, pilots, groups = [], [], {}
    for box, nodes in SHAPES:
        key = f'L{box}.n{nodes}'
        window = windows[key]
        require(window['target_s'] == 15 and window['required_minimum_s'] == 10 and
                window['warmup'] == window['pilot_steps'] == 200 and
                400 <= int(window['steps']) <= 50000 and int(window['steps']) % 200 == 0,
                f'{key}: calibration protocol differs')
        shape_pilots = [timing(f'pilot.{key}.{arm}', box, arm, nodes) for arm in ARMS]
        require(all(row['steps'] == 200 for row in shape_pilots), f'{key}: pilot length differs')
        pilots.extend(shape_pilots)
        fastest = min(row['ms_per_step'] for row in shape_pilots)
        expected_steps = max(400, 200 * math.ceil(15000 / fastest / 200))
        require(int(window['steps']) == expected_steps, f'{key}: step count not calibrated from fastest pilot')
        equal(float(window['fastest_pilot_ms']), fastest, f'{key}: saved fastest pilot differs')
        values = {arm: [] for arm in ARMS}
        for repeat, order in enumerate(ORDERS):
            for position, arm in enumerate(order):
                tag = f'timing.{key}.r{repeat}.{arm}'
                row = timing(tag, box, arm, nodes)
                row.update(round=repeat, position=position)
                require(row['steps'] == expected_steps and row['loop_s'] >= 10, f'{tag}: short/mismatched formal window')
                saved = driver_rows[tag]
                require(saved['arm'] == arm and saved['round'] == repeat and saved['position'] == position and
                        saved['log_sha256'] == row['log_sha256'] and
                        saved['invocation_sha256'] == row['invocation_sha256'], f'{tag}: driver record differs')
                equal(float(saved['ms_per_step']), row['ms_per_step'], f'{tag}: driver timing differs')
                values[arm].append(row)
                rows.append(row)
        minimum = min(row['loop_s'] for samples in values.values() for row in samples)
        equal(float(window['minimum_loop_s']), minimum, f'{key}: minimum formal duration differs')
        times = {arm: np.asarray([row['ms_per_step'] for row in samples]) for arm, samples in values.items()}
        component_ratios = {}
        for a, b in CONTRASTS:
            sections = {}
            for name in SECTIONS:
                aa = [row['components_ms'][name] for row in values[a]]
                bb = [row['components_ms'][name] for row in values[b]]
                sections[name] = interval(aa, bb) if min(aa + bb) > 0 else None
            component_ratios[f'{a}_over_{b}'] = sections
        # Resample common round indices for all four arms: do not multiply CIs from separate campaigns.
        comm_new = times['both'] / times['both_merged']
        comm_old = times['current'] / times['current_merged']
        interaction = interval(comm_new, comm_old)
        interaction['definition'] = '(both/both_merged)/(current/current_merged)'
        interaction['interpretation'] = '>1 means communication controls accelerate the combined computation more.'
        groups[key] = dict(steps=expected_steps, minimum_formal_s=minimum,
            median_ms={arm: float(np.median(samples)) for arm, samples in times.items()},
            paired_ratios={f'{a}_over_{b}': interval(times[a], times[b]) for a, b in CONTRASTS},
            communication_speedups=dict(current=interval(times['current'], times['current_merged']),
                                        both=interval(times['both'], times['both_merged'])),
            communication_combined_interaction=interaction, paired_component_ratios=component_ratios,
            median_components_ms={arm: {name: float(np.median([row['components_ms'][name] for row in samples]))
                                       for name in SECTIONS} for arm, samples in values.items()})
    require(len(rows) == 144 and len(pilots) == 24 and {row['tag'] for row in rows} == set(expected_sequence),
            'Formal/pilot coverage differs')
    return rows, pilots, groups


def ratio_text(value):
    lo, hi = value['ci95']
    return f'{value["ratio"]:.4f} [{lo:.4f}, {hi:.4f}]'


def report(result):
    lines = ['# Multi-node RBDMK computation and communication follow-up', '',
        'Original cfg1 SPC/E water: L80 (51,345 atoms) and L160 (410,763 atoms), '
        'two/four Genoa nodes, 96 MPI ranks/node and one thread/rank. All arms use '
        'head=6 (1,095 deterministic modes), pF=200, pN=120, npl=200, eps=1e-3, '
        'root=L/4 (20/40 A), 10 A LJ/Coulomb cutoffs and sampled Tree.', '',
        f'Campaign **{result["job"]}**: 144 formal windows, 24 pilots, 20 separate profiles, '
        'eight 256-draw accuracy cases, 26 fixed force cases, 29 force comparisons and '
        'two moving-coordinate smoke tests. Six paired Williams rounds per shape use '
        'a separate 200-step warmup; each formal window lasts at least 10 seconds.', '',
        '## Runtime controls', '',
        '| Arm | Cache | Pair SIMD | Far overlap | World reduction merge | Pair packing | Head XY runs |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        lines.append('| ' + arm + ' | ' + ' | '.join(BITS[arm]) + ' |')
    lines += ['', 'Archive is the preceding optimized binary with its four earlier controls enabled '
              '(1111). It already includes cache reuse, Pair SIMD and communication changes. '
              'Current uses the candidate binary with the two new computation controls and '
              'communication controls off. Both combines Pair metadata packing and head XY-run '
              'evaluation. All five candidate arms use one unchanged executable.', '',
              'Head runs reuse Wx*Wy products across contiguous modes, preserve mode order and '
              'do not cache particle phases across timesteps. Far overlap runs an asynchronous '
              'far structure-factor reduction concurrently with Tree work, then waits and applies '
              'the result before use. Merge combines world excursion/digest reductions; it does '
              'not merge the head and tail Tree channels.', '',
              '## Whole-step time', '', 'Median formal Loop time, ms/step.', '',
              '| Shape | Archive | Current | Both | Both + overlap | Both + overlap + merge | Current + overlap + merge |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for key, group in result['timing'].items():
        lines.append('| ' + key + ' | ' + ' | '.join(f'{group["median_ms"][arm]:.4f}' for arm in ARMS) + ' |')
    lines += ['', '## Paired speed ratios', '',
              'Geometric mean of six paired round time ratios; brackets are 95% intervals from '
              '20,000 paired bootstrap resamples (seed 20261010). Intervals are descriptive and '
              'unadjusted for multiple comparisons. A ratio >1 means the denominator is faster. '
              'An interval containing 1 does not resolve a difference within this allocation. '
              'Archive/current_merged measures candidate binary/refactor timing drift with matching '
              'controls; archive/both_merged compares the two tested optimized implementations.', '',
              '| Shape | Current/both | Current merged/both merged | Both/overlap | Overlap/merged | '
              'Archive/current merged | Archive/both merged |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for key, group in result['timing'].items():
        lines.append('| ' + key + ' | ' + ' | '.join(ratio_text(group['paired_ratios'][f'{a}_over_{b}'])
                                                    for a, b in CONTRASTS) + ' |')
    lines += ['', '## Interaction with communication', '',
              'Interaction = (both/both_merged)/(current/current_merged), computed by resampling '
              'the same six round indices for all four arms. Values >1 mean the communication '
              'controls give a larger multiplicative gain with both computation changes enabled. '
              'These are within-campaign effects; gains from earlier allocations are not multiplied.', '',
              '| Shape | Communication gain, current | Communication gain, both | Interaction |',
              '|---|---:|---:|---:|']
    for key, group in result['timing'].items():
        lines.append(f'| {key} | {ratio_text(group["communication_speedups"]["current"])} | '
                     f'{ratio_text(group["communication_speedups"]["both"])} | '
                     f'{ratio_text(group["communication_combined_interaction"])} |')
    lines += ['', '## Section timing', '',
              'Median average-rank sections, ms/step. Kspace includes internal MPI work. '
              'Section values inherit LAMMPS rounding; the JSON also records paired section '
              'ratios with intervals, and leaves ratios undefined when a rounded section is zero.', '',
              '| Shape | Arm | Pair | Kspace | Comm |', '|---|---|---:|---:|---:|']
    for key, group in result['timing'].items():
        for arm in ARMS:
            parts = group['median_components_ms'][arm]
            lines.append(f'| {key} | {arm} | {parts["Pair"]:.4f} | {parts["Kspace"]:.4f} | {parts["Comm"]:.4f} |')
    lines += ['', '## Separate Tree diagnostics', '',
              'Maximum rank averages in ms/step from separate 500-step runs. Maxima can occur '
              'on different ranks, so phase maxima are not additive. Overlap changes attribution '
              'of the far timer: it excludes the outstanding Iallreduce interval. Merged digest '
              'preparation is charged to the exchange path. Neither attribution change alone '
              'is a whole-step speedup. Wait includes arrival skew. Profiles and last-step '
              'byte/message diagnostics are excluded from formal timing ratios.', '',
              '| Shape | Arm | Inject | Evaluate | Reduce leaves | Lateral wait | Far | Tree total |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in result['profiles']:
        lines.append(f'| L{row["box_A"]}.n{row["nodes"]} | {row["arm"]} | ' + ' | '.join(
            f'{row["phases"][name]["max_ms_per_step"]:.4f}' for name in
            ('leaf inject', 'particle eval', 'reduce_leaves', 'lat wait', 'far field', 'TREE TOTAL')) + ' |')
    lines += ['', '## Force error and variance', '',
              'Current and both_merged are remeasured on every node/box shape at fixed coordinates, '
              'without SHAKE. Each uses 256 ordinary MSE force draws and eight independent '
              '32-draw variance blocks. PPPM 1e-11/order 7, table disabled and 14 A Coulomb cutoff '
              'provides the reference; convergence against 1e-10 must be <=1e-6. The stored '
              'electrostatic reference norm is also checked. Same-seed MSE/variance block changes '
              'must be <=1e-4 relative (absolute floor 1e-14).', '',
              '| Shape | Arm | Relative force RMS | Variance/component | Variance/current, 95% CI |',
              '|---|---|---:|---:|---:|']
    for key, arms in result['force'].items():
        for arm in ('current', 'both_merged'):
            values = arms[arm]
            lines.append(f'| {key} | {arm} | {100*values["rms_single_draw_relative"]:.4f}% | '
                         f'{values["variance_absolute"]:.8f} | {ratio_text(values["variance_over_current"])} |')
    comparisons = result['correctness']['comparisons']
    lines += ['', 'Variance units are (kcal/mol/A)^2. Force RMS is sqrt(MSE/reference electrostatic '
              'squared norm). Fixed force gates compare <=1024 selected atoms and global squared '
              'norm, energy and three projections. Matching Tree-control comparisons, including '
              'archive/current_merged and current_merged/both_merged, require 1e-12 relative '
              'selected-force agreement. Comparisons that change communication allow 1e-6 for '
              'legal float reduction-order changes. Newton-off pair pressure is checked separately.', '',
              f'Maximum selected-force relative difference across all 29 comparisons: '
              f'{max(row["independent_force_relative_error"] for row in comparisons):.6g}.', '',
              'The two moving cases check finite 200-step SHAKE trajectories with rebuilt neighbor '
              'lists. Final trajectories are not an identical-coordinate force comparison.', '',
              '## Evidence and limits', '',
              f'- Candidate SHA-256: `{CANDIDATE_SHA}`.',
              f'- Archive SHA-256: `{ARCHIVE_SHA}`.',
              '- Approved protocol, imported pure audit helper, prior build/audit proofs, frozen '
              '51-file source, original configuration, binaries and bounded raw outputs are hash checked.',
              '- Placement probes check 192/384 unique ranks and 96 disjoint CPU affinities per node.',
              '- One cfg1 configuration per size and one four-node allocation; intervals describe '
              'variation within this allocation.',
              '- Near-frozen throughput and short moving smoke tests do not establish long-time MD stability.',
              '- No new PPPM timing arm. Prior RBDMK/PPPM throughput comparisons used unequal force '
              'accuracy; this report makes no new PPPM speed claim.',
              '- Archive is already optimized. Archive/both_merged is not speedup over the original '
              'unoptimized implementation, and results from separate campaigns are not multiplied.', '',
              '- [Protocol](multi_node_hotspots/PLAN.md)',
              '- [Independent audit](multi_node_hotspots/audit.py)',
              '- [Result JSON](multi_node_hotspots_2026-10-10.json)',
              '- [144 formal windows](multi_node_hotspots_2026-10-10.csv)',
              '- [Manifest](build-multi-node-hotspots/manifest.json)',
              '- [Audit completion](build-multi-node-hotspots/audit-complete.json)']
    accounting = result['scheduler_accounting']
    lines += ['', f'Scheduler completion: {accounting["elapsed"]}, exit {accounting["exit_code"]}.' if accounting else
              'Campaign outputs pass; scheduler accounting is pending allocation exit.']
    project_path(PREFIX.with_suffix('.md')).write_text('\n'.join(lines) + '\n')


def main():
    global manifest, configs, old_report
    prepared = read(B / 'prepared.json')
    manifest = read(B / 'manifest.json')
    configs = manifest['configs']
    require(manifest['arms'] == list(ARMS) and manifest['controls'] == CONTROLS and
            manifest['control_names'] == list(NAMES) and manifest['control_bits'] == BITS and
            manifest['shapes'] == [list(shape) for shape in SHAPES] and
            manifest['orders'] == [list(order) for order in ORDERS] and
            len(manifest['hosts']) == len(set(manifest['hosts'])) == 4, 'Manifest controls/geometry/order differ')
    require(manifest['repetitions'] == 6 and manifest['minimum_loop_s'] == 10 and
            manifest['target_loop_s'] == 15 and manifest['warmup_steps'] == 200 and
            all(manifest[name] == count for name, count in COUNTS.items() if name != 'pressure_cases'),
            'Manifest timing/count protocol differs')
    require(manifest['binary'] == str(C / 'binary/lmp') and manifest['binary_sha256'] == CANDIDATE_SHA and
            manifest['archive'] == str(A / 'binary/lmp') and manifest['archive_sha256'] == ARCHIVE_SHA and
            manifest['common'] == dict(eps='1e-3', head=6, pf=200, pn=120, npl=200,
                                       root='box_A/4', lj_cutoff_A=10, coul_cutoff_A=10),
            'Manifest executable/algorithm differs')
    proofs = provenance(prepared)
    import_pure_helpers(prepared)
    old_report = read('test/rbdmk/head4_performance_2026-10-09.json')
    complete = read(B / 'complete.json')
    require(complete['all_pass'] is True and str(complete['job']) == str(manifest['job']) and
            all(complete[name] == count for name, count in COUNTS.items()) and complete['timing_rows'] == 144 and
            complete['binary_sha256'] == CANDIDATE_SHA and complete['archive_sha256'] == ARCHIVE_SHA and
            complete['prepared_sha256'] == manifest['prepared_sha256'] and
            complete['source_inventory_sha256'] == manifest['source_inventory_sha256'], 'Campaign completion differs')
    checks = correctness(read(B / 'correctness.json'))
    placed = placement()
    saved_force = read(B / 'accuracy.json')
    keys = {f'L{box}.n{nodes}' for box, nodes in SHAPES}
    require(set(saved_force) == keys and all(set(arms) == {'current', 'both_merged'} for arms in saved_force.values()),
            'Accuracy coverage differs')
    forces = {}
    for box, nodes in SHAPES:
        key = f'L{box}.n{nodes}'
        arms = {arm: accuracy(box, arm, nodes, saved_force[key][arm]) for arm in ('current', 'both_merged')}
        for arm, values in arms.items():
            for field in ('variance_blocks', 'mse_relative_blocks'):
                require(np.allclose(values[field], arms['current'][field], rtol=1e-4, atol=1e-14),
                        f'{key}.{arm}: force error/noise budget changed')
            values['variance_over_current'] = interval(values['variance_blocks'], arms['current']['variance_blocks'],
                                                        arithmetic=True)
        forces[key] = arms
    rows, pilots, groups = paired_groups()
    profiles = [profile(box, arm, nodes) for box, nodes in SHAPES for arm in CANDIDATES]
    accounting = None
    if project_path(B / 'slurm-accounting.json').is_file():
        accounting = read(B / 'slurm-accounting.json')
        require(str(accounting['job']) == str(manifest['job']) and accounting['state'] == 'COMPLETED' and
                accounting['exit_code'] == '0:0', 'Scheduler accounting incomplete/failed')
    result = dict(all_pass=True, job=manifest['job'], **COUNTS, ordinary_force_cases=24,
        stages=list(ARMS), controls=CONTROLS, binary_sha256=CANDIDATE_SHA, archive_sha256=ARCHIVE_SHA,
        bootstrap_resamples=20000, bootstrap_seed=20261010, paired_rounds=6,
        minimum_formal_loop_s=min(row['loop_s'] for row in rows), provenance=proofs, placement=placed,
        correctness=checks, force=forces, timing=groups, rows=rows, pilots=pilots, profiles=profiles,
        scheduler_accounting=accounting,
        limitations=['One cfg1 configuration per size and one four-node allocation.',
                     'Near-frozen throughput; long-time MD stability untested.',
                     'No new PPPM timing; earlier PPPM/RBDMK comparisons used unequal force accuracy.',
                     'Archive is already optimized; no cumulative original-baseline speedup is inferred.',
                     'Tree phase maxima are not additive; far overlap changes timer attribution.'])
    write(PREFIX.with_suffix('.json'), result)
    report(result)
    columns = ('tag', 'box_A', 'nodes', 'round', 'position', 'arm', 'steps', 'loop_s', 'ms_per_step',
               'log_sha256', 'invocation_sha256') + tuple(name + '_ms' for name in SECTIONS)
    with project_path(PREFIX.with_suffix('.csv')).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{name: row[name] for name in columns if name in row},
                             **{name + '_ms': row['components_ms'][name] for name in SECTIONS}})
    write(B / 'audit-complete.json', dict(all_pass=True, job=manifest['job'], **COUNTS,
        binary_sha256=CANDIDATE_SHA, archive_sha256=ARCHIVE_SHA,
        prepared_sha256=digest(B / 'prepared.json'), source_inventory_sha256=digest(C / 'source.json'),
        manifest_sha256=digest(B / 'manifest.json'), complete_sha256=digest(B / 'complete.json'),
        helper_sha256=proofs['helper_sha256'],
        outputs={str(PREFIX.with_suffix(ext).relative_to(P)): digest(PREFIX.with_suffix(ext))
                 for ext in ('.md', '.json', '.csv')}))
    print('MULTI_NODE_HOTSPOTS_AUDIT_ALL_PASS', flush=True)


if __name__ == '__main__':
    main()
