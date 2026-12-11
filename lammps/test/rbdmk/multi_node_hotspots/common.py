"""Explicit six-arm controls using the existing verified finite launchers.

Importing this module does not launch a process or hash large data. Numerical
calls require an approved Slurm allocation through the reused staged helper.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
Q = P / 'test/rbdmk/multi_node_hotspots'
B = P / 'test/rbdmk/build-multi-node-hotspots'
CANDIDATE = P / 'test/rbdmk/build-single-node-hotspots'
BINARY = CANDIDATE / 'binary/lmp'
BINARY_SHA = 'ba197b83df068438c5a8d976125f24a2b3ad2a7157254da9e728a1df726d7011'
ARCHIVE = P / 'test/rbdmk/build-staged-acceleration/binary/lmp'
ARCHIVE_SHA = '68942088464b118816abfa8b74470c4e417f7e55cf00320e96ccc587851b8323'
ARMS = ('archive', 'current', 'both', 'both_overlap', 'both_merged', 'current_merged')
CONTROL_NAMES = ('RBDMK_REUSE_CACHES', 'RBDMK_PAIR_SIMD',
                 'RBDMK_TREE_OVERLAP', 'RBDMK_TREE_REDUCE_MERGE',
                 'RBDMK_PAIR_PACK', 'RBDMK_HEAD_RUN_EVAL')
CONTROL_BITS = dict(zip(ARMS, ('111100', '110000', '110011', '111011', '111111', '111100')))
CONTROLS = {arm: dict(zip(CONTROL_NAMES, bits)) for arm, bits in CONTROL_BITS.items()}
SHAPES = ((80, 2), (80, 4), (160, 2), (160, 4))
ORDERS = tuple(tuple(ARMS[(index + repeat) % 6] for index in (0, 1, 5, 2, 4, 3))
               for repeat in range(6))
OFFSET = 9000000
_helper = None


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def path(value):
    """Stay inside the literal project, rejecting descendant symlinks."""
    target = Path(value)
    if not target.is_absolute():
        target = P / target
    require('..' not in target.parts and target.parts[:len(P.parts)] == P.parts,
            'Outside-project path: ' + str(target))
    current = P
    for part in target.parts[len(P.parts):]:
        current = current / part
        require(not current.is_symlink(), 'Symlink refused: ' + str(current))
    return target


def sha(value):
    result = hashlib.sha256()
    with path(value).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            result.update(chunk)
    return result.hexdigest()


def read(value):
    target = path(value)
    require(target.stat().st_size <= 8 * 1024 * 1024,
            'Unexpectedly large metadata: ' + str(target))
    return json.loads(target.read_text())


def save(value, content):
    path(value).write_text(json.dumps(content, indent=2, allow_nan=False) + '\n')


def _pair_kernel(text, arm, require=True):
    kernels = re.findall(r'^\s*RBDMK Pair kernel: (\S+)$', text, re.M)
    wanted = 'avx512-x8-pack' if CONTROLS[arm]['RBDMK_PAIR_PACK'] == '1' else 'avx512-x8'
    if not kernels:
        if require:
            raise RuntimeError('Missing effective Pair kernel: ' + arm)
        return None
    if set(kernels) != {wanted}:
        raise RuntimeError('Effective Pair kernel differs: ' + str((arm, kernels, wanted)))
    return wanted


def initialize():
    global _helper
    if _helper is None:
        spec = importlib.util.spec_from_file_location(
            'multi_node_staged_helpers', P / 'test/rbdmk/staged_acceleration/common.py')
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        helper.B, helper.BINARY = B, BINARY
        helper.ARMS, helper.CONTROL_NAMES, helper.CONTROLS = ARMS, CONTROL_NAMES, CONTROLS
        helper._active_arm = 'current'
        helper._pair_kernel_from_log = _pair_kernel
        helper.initialize()
        inherited_environment = helper._base_environment

        def clean_environment():
            # Diagnostic CSV paths and transport experiments must not leak from
            # the submitter into this fixed six-control protocol. The staged
            # environment adds only the agreed controls and near/profile flags.
            env = {name: value for name, value in inherited_environment().items()
                   if not name.startswith('RBDMK_')}
            env['RBDMK_TREE_STATS'] = '0'
            return env

        helper._base_environment = clean_environment
        _helper = helper
    return _helper


def binary_for(arm):
    require(arm in ARMS, 'Unknown arm: ' + str(arm))
    return ARCHIVE if arm == 'archive' else BINARY


def _finish(folder, arm, result, box, nodes, *, accuracy=False, profile=False, verify=False):
    invocation = read(folder / 'invocation.json')
    wanted = CONTROLS[arm]
    require(all(invocation['environment'].get(name) == value for name, value in wanted.items()),
            'Recorded environment differs: ' + arm)
    require(invocation['environment']['RBDMK_NEAR_VEC'] == '2' and
            invocation['environment']['OMP_NUM_THREADS'] == '1' and
            invocation['environment']['RBDMK_TREE_STATS'] == ('1' if profile else '0'),
            'Kernel/thread/profile environment differs: ' + arm)
    binary = binary_for(arm)
    require(invocation['binary'] == str(binary) and invocation['binary_sha256'] ==
            (ARCHIVE_SHA if arm == 'archive' else BINARY_SHA), 'Invocation binary differs: ' + arm)
    log = (folder / 'log.lammps').read_text()
    helper = initialize()
    agreed = helper._controls_from_log(log, arm, require=True)
    kernel = _pair_kernel(log, arm)
    head_run = None
    if arm != 'archive':
        runs = re.findall(r'^\s*RBDMK head controls: run_eval=(\d+)$', log, re.M)
        require(runs and set(runs) == {wanted['RBDMK_HEAD_RUN_EVAL']},
                'Effective head-run control differs: ' + arm)
        head_run = int(wanted['RBDMK_HEAD_RUN_EVAL'])
    commands = re.findall(r'^kspace_style rbdmk ([0-9.eE+-]+) ([0-9.eE+-]+) '
                          r'(\d+) (\d+) (\d+) head (\d+) exchange tree$', log, re.M)
    require(commands and all(tuple(map(float, row)) == (.001, box / 4, 200, 200, 120, 6)
                             for row in commands), 'Expanded RBDMK parameters differ: ' + arm)
    modes = re.findall(r'RBDMK head: n=(\d+) \|H\|=(\d+)', log)
    require(modes and set(modes) == {('6', '1095')}, 'Head modes differ: ' + arm)
    require(sha(folder / 'input.lammps') == invocation['input_sha256'], 'Run input changed')
    if not (accuracy or verify):
        variables = invocation['variables']
        require(variables['warmup'] == 200, 'Warmup differs')
        loops = re.findall(r'Loop time of (\S+) on (\d+) procs for (\d+) steps with (\d+) atoms', log)
        require(len(loops) == 2 and int(loops[0][1]) == 96 * nodes and
                int(loops[0][2]) == 200 and int(loops[1][1]) == 96 * nodes and
                int(loops[1][2]) == variables['steps'], 'Warm/formal loop geometry differs')
        require(all(math.isfinite(float(row[0])) and float(row[0]) > 0 for row in loops),
                'Nonfinite/nonpositive timing')
    if verify:
        require(all(math.isfinite(result[name]) for name in
                    ('energy', 'norm2', 'px', 'py', 'pz', 'sx', 'sy', 'sz')),
                'Nonfinite full-system force statistics')
        rows = (folder / 'sample.dump').read_text().splitlines()[9:]
        require(rows and all(len(row.split()) == 7 and
                all(math.isfinite(float(value)) for value in row.split()) for row in rows),
                'Nonfinite/malformed selected force sample')
    invocation.update(controls=wanted, pair_kernel=kernel, head_run_eval=head_run,
                      log_sha256=sha(folder / 'log.lammps'))
    save(folder / 'invocation.json', invocation)
    if result is not None:
        result.update(tag=folder.name, arm=arm, stage=arm, box_A=box, nodes=nodes,
                      ranks=96 * nodes, controls=wanted, head_run_eval=head_run,
                      pair_kernel=kernel, agreed_controls=agreed,
                      binary=str(binary), binary_sha256=invocation['binary_sha256'],
                      log_sha256=invocation['log_sha256'],
                      invocation_sha256=sha(folder / 'invocation.json'))
        save(folder / 'result.json', result)
    return result


def verify(tag, hosts, box, arm, nodes, **kwargs):
    require((box, nodes) in SHAPES, 'Unsupported shape')
    helper = initialize()
    record = helper.verify(tag, hosts, box, arm, nodes, binary=binary_for(arm), **kwargs)
    return _finish(B / 'runs' / tag, arm, record, box, nodes, verify=True)


def launch(tag, hosts, box, arm, nodes, steps=200, *, accuracy=False, profile=False):
    require((box, nodes) in SHAPES and arm in ARMS, 'Unsupported shape/arm')
    require(not ((accuracy or profile) and arm == 'archive'),
            'Archive is a timing and selected-force reference only')
    helper = initialize()
    previous_binary = helper.BINARY
    helper.BINARY = binary_for(arm)
    try:
        record = helper.launch(tag, hosts, box, arm, nodes, steps, accuracy=accuracy, profile=profile)
        folder = B / 'runs' / tag
        if accuracy:
            _finish(folder, arm, None, box, nodes, accuracy=True)
            record = helper.accuracy_result(folder, record[1], box)
        return _finish(folder, arm, record, box, nodes, accuracy=accuracy, profile=profile)
    finally:
        helper.BINARY = previous_binary
