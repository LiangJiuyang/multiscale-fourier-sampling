#!/usr/bin/env python3
"""Freeze named small files; no build, job, executable or water-data reads."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
Q = P / 'test/rbdmk/multi_node_hotspots'
B = P / 'test/rbdmk/build-multi-node-hotspots'
C = P / 'test/rbdmk/build-single-node-hotspots'
A = P / 'test/rbdmk/build-staged-acceleration'
BINARY_SHA = 'ba197b83df068438c5a8d976125f24a2b3ad2a7157254da9e728a1df726d7011'
ARCHIVE_SHA = '68942088464b118816abfa8b74470c4e417f7e55cf00320e96ccc587851b8323'
NAMES = ('PLAN.md', 'common.py', 'campaign.py', 'campaign.sbatch', 'audit.py', 'prepare.py')
DEPENDENCIES = (
    'test/rbdmk/staged_acceleration/common.py',
    'test/rbdmk/staged_acceleration/campaign.py',
    'test/rbdmk/staged_acceleration/in.verify',
    'test/rbdmk/staged_acceleration/in.moving',
    'test/rbdmk/head4_trial/campaign.py',
    'test/rbdmk/head4_trial/in.timing',
    'test/rbdmk/head4_trial/in.accuracy',
    'test/rbdmk/head4_trial/mpi_probe.py',
    'test/rbdmk/head4_performance_2026-10-09.json',
    'test/rbdmk/build-grid-mpi-external/configs.json',
    'test/rbdmk/build-grid-mpi-external/accuracy.json',
    'test/rbdmk/icpx_flags.sh',
    'cmake/Modules/RBDMKProduction.cmake',
    'test/rbdmk/single_node_hotspots_audit_corrected.py',
)
EVIDENCE = (
    C / 'source.json', C / 'prepared.json', C / 'build-complete.json',
    C / 'audit-complete.json', C / 'integration.json', C / 'manifest.json',
    A / 'build-complete.json', A / 'audit-complete.json', A / 'manifest.json',
)


def path(value):
    result = Path(value)
    if not result.is_absolute():
        result = P / result
    assert '..' not in result.parts and result.parts[:len(P.parts)] == P.parts
    current = P
    for part in result.parts[len(P.parts):]:
        current = current / part
        assert not current.is_symlink(), 'Preparation refuses descendant symlinks.'
    return result


def sha(value):
    item = path(value)
    assert item.stat().st_size <= 2 * 1024 * 1024, 'Preparation expects a small named file.'
    return hashlib.sha256(item.read_bytes()).hexdigest()


def read(value):
    item = path(value)
    assert item.stat().st_size <= 2 * 1024 * 1024, 'Preparation expects small metadata.'
    return json.loads(item.read_text())


def save(value, record):
    path(value).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')


def freeze():
    path(B)
    assert not (B / 'runs').exists() and not (B / 'manifest.json').exists(), 'Campaign already started.'
    if (B / 'prepared.json').exists():
        assert not read(B / 'prepared.json')['resources_approved'], 'Approved protocol is frozen.'
    build, previous, audited = (read(C / name) for name in
                                ('build-complete.json', 'prepared.json', 'audit-complete.json'))
    archive_build, archive_audit = (read(A / name) for name in
                                   ('build-complete.json', 'audit-complete.json'))
    candidate_manifest, archive_manifest = read(C / 'manifest.json'), read(A / 'manifest.json')
    source = read(C / 'source.json')
    assert build['all_pass'] and audited['all_pass'] and archive_build['all_pass'] and archive_audit['all_pass']
    assert source == build['source'] == previous['source'] and len(source) == 51
    assert build['binary'] == str(C / 'binary/lmp') and build['binary_sha256'] == BINARY_SHA
    assert archive_build['binary_sha256'] == ARCHIVE_SHA
    assert candidate_manifest['binary_sha256'] == BINARY_SHA
    assert archive_manifest['binary_sha256'] == ARCHIVE_SHA
    assert audited['manifest_sha256'] == sha(C / 'manifest.json')
    assert archive_audit['evidence']['manifest.json'] == sha(A / 'manifest.json')
    assert audited['prepared_sha256'] == sha(C / 'prepared.json')
    assert audited['source_inventory_sha256'] == sha(C / 'source.json')
    for rel in source:
        path(rel)
    for name in ('common.py', 'campaign.py', 'audit.py', 'prepare.py'):
        item = Q / name
        ast.parse(item.read_text(), filename=str(item))
    configs = read('test/rbdmk/build-grid-mpi-external/configs.json')
    assert set(configs) == {'80', '160'}
    for box, atoms in (('80', 51345), ('160', 410763)):
        assert configs[box]['atoms'] == atoms
        path(configs[box]['path'])
    binaries = dict(candidate=dict(path=str(C / 'binary/lmp'), sha256=BINARY_SHA),
                    archive=dict(path=str(A / 'binary/lmp'), sha256=ARCHIVE_SHA))
    for record in binaries.values():
        record['bytes'] = path(record['path']).stat().st_size
    protocol = {str((Q / name).relative_to(P)): sha(Q / name) for name in NAMES}
    dependencies = {rel: sha(rel) for rel in DEPENDENCIES}
    evidence = {str(item.relative_to(P)): sha(item) for item in EVIDENCE}
    B.mkdir(exist_ok=True)
    (B / 'tmp').mkdir(exist_ok=True)
    record = dict(all_pass=True, resources_approved=False, binaries=binaries, source=source,
                  source_inventory_sha256=sha(C / 'source.json'), protocol=protocol,
                  dependencies=dependencies, evidence=evidence, configs=configs,
                  source_files=len(source), source_bytes=previous['source_bytes'],
                  intended_formal_windows=144, intended_pilots=24,
                  intended_accuracy_cases=8, intended_profiles=20,
                  intended_force_comparisons=29, intended_moving_cases=2,
                  preparation_reads='Named protocol and metadata only; binary/config/source contents checked after approval.')
    save(B / 'prepared.json', record)
    print('MULTI_NODE_PREPARED approval=false formal=144 pilots=24')


def authorize(reason):
    assert reason.strip(), 'Record the explicit user approval.'
    assert not (B / 'runs').exists() and not (B / 'manifest.json').exists()
    record = read(B / 'prepared.json')
    assert record['all_pass'] and not record['resources_approved']
    for group in ('protocol', 'dependencies', 'evidence'):
        assert all(sha(rel) == digest for rel, digest in record[group].items()), group + ' changed'
    record.update(resources_approved=True, resource_approval=reason)
    save(B / 'prepared.json', record)
    print('MULTI_NODE_RESOURCES_APPROVED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approve-resources', metavar='EXPLICIT_USER_APPROVAL')
    args = parser.parse_args()
    if args.approve_resources is None:
        freeze()
    else:
        authorize(args.approve_resources)


if __name__ == '__main__':
    main()
