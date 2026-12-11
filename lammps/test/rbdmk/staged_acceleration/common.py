"""Bounded staged benchmark helpers; launches require an approved allocation."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
Q = P / 'test/rbdmk/staged_acceleration'
B = P / 'test/rbdmk/build-staged-acceleration'
BINARY = B / 'binary/lmp'
ARMS = ('baseline', 'cache', 'pair', 'overlap', 'merged', 'pppm4')
CONTROL_NAMES = ('RBDMK_REUSE_CACHES', 'RBDMK_PAIR_SIMD',
                 'RBDMK_TREE_OVERLAP', 'RBDMK_TREE_REDUCE_MERGE')
CONTROLS = {arm: dict(zip(CONTROL_NAMES, bits)) for arm, bits in zip(
    ARMS, ('0000', '1000', '1100', '1110', '1111', '0000'))}
OFFSET = 9000000
base = None
_base_environment = None
_active_arm = 'baseline'
_active_profile = False
_binary_hashes = {}


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            result.update(chunk)
    return result.hexdigest()


def _binary_sha(path):
    path = Path(path)
    info = path.stat()
    key = (str(path), info.st_size, info.st_mtime_ns)
    if key not in _binary_hashes:
        _binary_hashes[key] = sha(path)
    return _binary_hashes[key]


def _environment():
    result = _base_environment()
    result.update(CONTROLS[_active_arm])
    # Use the established production near kernels and one thread per MPI rank.
    # These are recorded alongside the staged switches, never inherited silently.
    result['RBDMK_NEAR_VEC'] = '2'
    result['OMP_NUM_THREADS'] = '1'
    if _active_profile:
        result['RBDMK_TREE_STATS'] = '1'
    return result


def _recorded_environment():
    env = _environment()
    names = CONTROL_NAMES + ('RBDMK_NEAR_VEC', 'OMP_NUM_THREADS', 'RBDMK_TREE_STATS')
    return {name: env.get(name, '0') for name in names}


def initialize():
    """Import the validated launcher without running its original campaign."""
    global base, _base_environment
    if base is None:
        source = P / 'test/rbdmk/head4_trial/campaign.py'
        spec = importlib.util.spec_from_file_location('rbdmk_staged_old_campaign', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        base = module
        _base_environment = base.environment
        base.environment = _environment
    base.OUT = B
    base.BINARY = BINARY
    base.OFFSET = OFFSET
    return base


def _controls_from_log(text, arm, require=True):
    if arm == 'pppm4':
        return None
    matches = re.findall(r'RBDMK stage controls: reuse=(\d+) overlap=(\d+) merge=(\d+)', text)
    if not matches:
        assert not require, 'The new binary must report its agreed staged controls.'
        return None
    expected = CONTROLS[arm]
    wanted = (expected['RBDMK_REUSE_CACHES'], expected['RBDMK_TREE_OVERLAP'],
              expected['RBDMK_TREE_REDUCE_MERGE'])
    assert all(row == wanted for row in matches), (arm, matches, wanted)
    return dict(reuse=int(wanted[0]), overlap=int(wanted[1]), merge=int(wanted[2]))


def _pair_kernel_from_log(text, arm, require=True):
    if arm == 'pppm4':
        return None
    kernels = re.findall(r'RBDMK Pair kernel: (\S+)', text)
    if not kernels:
        assert not require, 'The new binary must report its actual Pair kernel.'
        return None
    wanted = 'avx512-x8' if CONTROLS[arm]['RBDMK_PAIR_SIMD'] == '1' else 'scalar'
    assert all(kernel == wanted for kernel in kernels), (arm, kernels, wanted)
    return wanted


def _rewrite_invocation(folder, arm, binary, profile=False):
    path = folder / 'invocation.json'
    invocation = json.loads(path.read_text())
    invocation.update(arm=arm, stage=arm, environment=_recorded_environment(),
                      binary=str(binary), binary_sha256=_binary_sha(binary), profile=profile)
    save(path, invocation)
    return invocation


def launch(tag, hosts, box, arm, nodes=1, steps=200, accuracy=False, profile=False):
    """Keep the old timed/accuracy inputs; change only the staged environment."""
    global _active_arm, _active_profile
    assert os.environ.get('SLURM_JOB_ID'), 'Use an approved Slurm allocation.'
    assert arm in ARMS and nodes in (1, 2, 4)
    assert not (accuracy and arm == 'pppm4'), 'Accuracy campaign measures RBDMK arms.'
    initialize()
    previous = (_active_arm, _active_profile)
    _active_arm, _active_profile = arm, profile
    try:
        result = base.launch(tag, hosts, box, 'pppm4' if arm == 'pppm4' else 'head6',
                             nodes=nodes, steps=steps, accuracy=accuracy)
        folder = B / 'runs' / tag
        invocation = _rewrite_invocation(folder, arm, BINARY, profile)
        text = result[1] if accuracy else (folder / 'log.lammps').read_text()
        agreed = _controls_from_log(text, arm)
        pair_kernel = _pair_kernel_from_log(text, arm)
        invocation['pair_kernel'] = pair_kernel
        save(folder / 'invocation.json', invocation)
        if accuracy:
            return folder, text
        result.update(arm=arm, stage=arm, environment=invocation['environment'],
                      binary=str(BINARY), binary_sha256=invocation['binary_sha256'],
                      profile=profile, agreed_controls=agreed, pair_kernel=pair_kernel)
        save(folder / 'result.json', result)
        return result
    finally:
        _active_arm, _active_profile = previous


def verify(tag, hosts, box, arm, nodes, binary=None, moving=False, newton='on',
           offset=OFFSET, pressure=False):
    """Small ID-selected force sample plus statistics over every original atom."""
    global _active_arm, _active_profile
    assert os.environ.get('SLURM_JOB_ID'), 'Use an approved Slurm allocation.'
    assert arm in ARMS and nodes in (1, 2, 4) and newton in ('on', 'off')
    initialize()
    binary = Path(binary) if binary is not None else BINARY
    folder = B / 'runs' / tag
    folder.mkdir(exist_ok=False)
    inp = folder / 'input.lammps'
    inp.write_bytes((Q / ('in.moving' if moving else 'in.verify')).read_bytes())
    config = base.CONFIG[str(box)]
    values = dict(cfg=config['path'], L=box, offset=offset, newton=newton,
                  stride=math.ceil(config['atoms'] / 1024), pressure=int(pressure),
                  steps=200, method='pppm' if arm == 'pppm4' else 'sampled',
                  acc='1e-3', mesh=0, g=0)
    if arm == 'pppm4':
        mesh = base.ACCURACY[str(box)]['pppm']['0.0001']
        values.update(acc=mesh['target'], mesh=mesh['mesh'], g=mesh['gewald'])
    args = base.step(nodes, hosts, folder) + [str(binary), '-in', str(inp),
                                            '-log', 'log.lammps', '-screen', 'none']
    for key, value in values.items():
        args += ['-v', key, str(value)]
    previous = (_active_arm, _active_profile)
    _active_arm, _active_profile = arm, False
    try:
        save(folder / 'invocation.json', dict(args=args, variables=values,
             input_sha256=sha(inp), arm=arm, stage=arm, environment=_recorded_environment(),
             binary=str(binary), binary_sha256=_binary_sha(binary), moving=moving,
             force_sample_limit=1024, pressure=bool(pressure)))
        base.execute(args, folder)
        text = (folder / 'log.lammps').read_text()
        assert 'ERROR' not in text and not re.search(r'\b(?:nan|inf)\b', text, re.I), tag
        markers = re.findall(r'^VERIFY_DONE energy=(\S+) norm2=(\S+) px=(\S+) py=(\S+) pz=(\S+)$',
                             text, re.M)
        assert len(markers) == 1, (tag, markers)
        stats = dict(zip(('energy', 'norm2', 'px', 'py', 'pz'), map(float, markers[0])))
        assert all(math.isfinite(x) for x in stats.values()) and stats['norm2'] >= 0
        sums = re.findall(r'^VERIFY_SUM sx=(\S+) sy=(\S+) sz=(\S+)$', text, re.M)
        assert len(sums) == 1
        stats.update(dict(zip(('sx', 'sy', 'sz'), map(float, sums[0]))))
        agreed = _controls_from_log(text, arm, require=binary == BINARY)
        pair_kernel = _pair_kernel_from_log(text, arm, require=binary == BINARY)
        result = dict(tag=tag, arm=arm, stage=arm, box_A=box, nodes=nodes, ranks=96 * nodes,
                      sample_path=str(folder / 'sample.dump'), stats=stats,
                      projections={key: stats[key] for key in ('px', 'py', 'pz')},
                      environment=_recorded_environment(), binary=str(binary),
                      binary_sha256=_binary_sha(binary), agreed_controls=agreed,
                      pair_kernel=pair_kernel,
                      newton=newton, offset=offset, force_sample_limit=1024,
                      log_sha256=sha(folder / 'log.lammps'), **stats)
        sample = folder / 'sample.dump'
        assert sample.is_file()
        lines = sample.read_text().splitlines()
        assert len(lines) >= 9 and lines[0] == 'ITEM: TIMESTEP'
        assert 0 < int(lines[3]) <= 1024 and len(lines) == 9 + int(lines[3])
        assert lines[8] == 'ITEM: ATOMS id x y z fx fy fz'
        result['sample_sha256'] = sha(sample)
        if moving:
            marks = re.findall(r'^MOVING_DONE steps=(\d+) finalstep=(\d+) temp=(\S+)$', text, re.M)
            assert len(marks) == 1 and int(marks[0][0]) == 200
            assert int(marks[0][1]) == offset + 200 and math.isfinite(float(marks[0][2]))
            result.update(moving_steps=200, finalstep=offset + 200,
                          final_temperature=float(marks[0][2]),
                          interpretation='Moving trajectory smoke test; final forces are not an identical-coordinate gate.')
        if pressure:
            marks = re.findall(r'^VERIFY_PRESSURE scalar=(\S+) xx=(\S+) yy=(\S+) zz=(\S+) xy=(\S+) xz=(\S+) yz=(\S+)$',
                               text, re.M)
            assert len(marks) == 1
            result['pair_pressure'] = dict(zip(('scalar', 'xx', 'yy', 'zz', 'xy', 'xz', 'yz'),
                                               map(float, marks[0])))
            assert all(math.isfinite(x) for x in result['pair_pressure'].values())
        save(folder / 'result.json', result)
        print('STAGED_VERIFY_DONE', tag, stats['norm2'], flush=True)
        return result
    finally:
        _active_arm, _active_profile = previous


def accuracy_result(folder, text, box):
    """Parse scalar-only 256-draw results; reuse the audited stored reference norm."""
    initialize()
    match = re.search(r'^HEAD_REFERENCE norm=(\S+) convergence=(\S+)$', text, re.M)
    assert match
    norm, convergence = map(float, match.groups())
    assert norm > 0 and math.isfinite(norm) and 0 <= convergence <= 1e-6
    match = re.search(r'^HEAD_DISPLACEMENT maximum_squared=(\S+)$', text, re.M)
    assert match and float(match.group(1)) == 0
    arrays = []
    for name in ('variance-blocks.dat', 'mse-blocks.dat'):
        rows = []
        for line in (Path(folder) / name).read_text().splitlines():
            if not line.strip() or line.lstrip().startswith('#'):
                continue
            fields = line.split()
            assert len(fields) == 2, (name, fields)
            step, value = map(float, fields)
            if step > OFFSET:
                assert math.isfinite(step) and math.isfinite(value) and value >= 0
                rows.append((step, value))
        assert len(rows) == 8, (name, len(rows))
        assert [row[0] for row in rows] == [OFFSET + 32 * i for i in range(1, 9)]
        arrays.append([row[1] for row in rows])
    variance, mse = arrays
    old = json.loads((P / 'test/rbdmk/head4_performance_2026-10-09.json').read_text())
    old_norm = old['force'][str(box)]['head6']['reference_norm']
    assert abs(norm / old_norm - 1) < 1e-6, (box, norm, old_norm)
    invocation = json.loads((Path(folder) / 'invocation.json').read_text())
    result = dict(reference_norm=norm, reference_convergence=convergence,
                  reference_norm_relative_delta=norm / old_norm - 1,
                  frozen_maximum_squared_displacement=0.0,
                  variance_samples=256, force_error_samples=256, blocks=8, block_size=32,
                  variance_absolute=statistics.fmean(variance), variance_blocks=variance,
                  variance_relative=3 * base.CONFIG[str(box)]['atoms'] * statistics.fmean(variance) / norm,
                  mse_relative_blocks=[value / norm for value in mse],
                  rms_single_draw_relative=math.sqrt(statistics.fmean(mse) / norm),
                  stage=invocation['stage'], arm=invocation['arm'],
                  environment=invocation['environment'], binary_sha256=invocation['binary_sha256'],
                  pair_kernel=invocation['pair_kernel'])
    save(Path(folder) / 'result.json', result)
    print('STAGED_ACCURACY_DONE', box, invocation['stage'], result['rms_single_draw_relative'], flush=True)
    return result
