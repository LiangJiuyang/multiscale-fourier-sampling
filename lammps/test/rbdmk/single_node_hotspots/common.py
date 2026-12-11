"""Isolated candidate controls around the previously verified finite launchers."""
import importlib.util
import json
import re
from pathlib import Path

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
Q = P / 'test/rbdmk/single_node_hotspots'
B = P / 'test/rbdmk/build-single-node-hotspots'
BINARY = B / 'binary/lmp'
ARCHIVE = P / 'test/rbdmk/build-staged-acceleration/binary/lmp'
ARCHIVE_SHA = '68942088464b118816abfa8b74470c4e417f7e55cf00320e96ccc587851b8323'
ARMS = ('archive', 'current', 'pair_pack', 'head_runs', 'both')
EXTRA_NAMES = ('RBDMK_PAIR_PACK', 'RBDMK_HEAD_RUN_EVAL')
EXTRA = dict(zip(ARMS, ('00', '00', '10', '01', '11')))
ACTIVE = 'current'
_helper = None


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def initialize():
    global _helper
    if _helper is None:
        spec = importlib.util.spec_from_file_location(
            'single_node_staged_helpers', P / 'test/rbdmk/staged_acceleration/common.py')
        h = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(h)
        h.B, h.BINARY = B, BINARY
        h.CONTROL_NAMES += EXTRA_NAMES
        old_environment = h._environment

        def candidate_environment():
            env = old_environment()
            env.update(dict(zip(EXTRA_NAMES, EXTRA[ACTIVE])))
            return env

        def candidate_pair_kernel(text, arm, require=True):
            kernels = re.findall(r'RBDMK Pair kernel: (\S+)', text)
            if not kernels:
                assert not require, 'Missing effective Pair kernel banner.'
                return None
            wanted = 'avx512-x8-pack' if EXTRA[ACTIVE][0] == '1' else 'avx512-x8'
            assert set(kernels) == {wanted}, (ACTIVE, kernels, wanted)
            return wanted

        h._environment = candidate_environment
        h._pair_kernel_from_log = candidate_pair_kernel
        h.initialize()
        _helper = h
    return _helper


def sha(path):
    return initialize().sha(Path(path))


def _finish(folder, arm, result, binary=BINARY):
    invocation_path = folder / 'invocation.json'
    invocation = json.loads(invocation_path.read_text())
    invocation.update(candidate_arm=arm, candidate_controls=dict(zip(EXTRA_NAMES, EXTRA[arm])))
    save(invocation_path, invocation)
    text = (folder / 'log.lammps').read_text()
    if Path(binary) == BINARY:
        controls = re.findall(r'RBDMK head controls: run_eval=(\d+)', text)
        assert controls and set(controls) == {EXTRA[arm][1]}, (arm, controls)
    if isinstance(result, dict):
        result.update(candidate_arm=arm, candidate_controls=invocation['candidate_controls'])
        save(folder / 'result.json', result)
    return result


def verify(tag, hosts, box, arm, **kwargs):
    global ACTIVE
    assert arm in ARMS
    ACTIVE = arm
    h = initialize()
    if arm == 'archive':
        kwargs['binary'] = ARCHIVE
    binary = kwargs.get('binary', BINARY)
    record = h.verify(tag, hosts, box, 'pair', 1, **kwargs)
    return _finish(B / 'runs' / tag, arm, record, binary)


def launch(tag, hosts, box, arm, steps=200, accuracy=False, profile=False):
    global ACTIVE
    assert arm in ARMS
    ACTIVE = arm
    h = initialize()
    assert not (accuracy and arm == 'archive'), 'Archive numerical control uses selected-force verification.'
    assert not (profile and arm == 'archive'), 'Profiles diagnose the four candidate controls.'
    binary = ARCHIVE if arm == 'archive' else BINARY
    previous_binary = h.BINARY
    h.BINARY = binary
    try:
        result = h.launch(tag, hosts, box, 'pair', 1, steps, accuracy=accuracy, profile=profile)
    finally:
        h.BINARY = previous_binary
    folder = B / 'runs' / tag
    if accuracy:
        _finish(folder, arm, None)
        record = h.accuracy_result(folder, result[1], box)
        _finish(folder, arm, record)
        return record
    return _finish(folder, arm, result, binary)
