#!/usr/bin/env python3
"""Freeze only the explicit candidate file list after code review; no jobs."""
import ast
import hashlib
import json
from pathlib import Path

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
Q = P / 'test/rbdmk/single_node_hotspots'
B = P / 'test/rbdmk/build-single-node-hotspots'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not (B / 'binary').exists() and not (B / 'source.json').exists()
    baseline = json.loads((B / 'baseline-source.json').read_text())
    extra = ('test/rbdmk/test_pair_pack.cpp', 'test/rbdmk/test_head_run_eval.cpp')
    files = tuple(baseline) + extra
    assert len(files) == len(set(files))
    frozen = {rel: sha(B / 'source' / rel) for rel in files}
    for name in ('build.py', 'common.py', 'campaign.py', 'audit.py', 'prepare.py'):
        path = Q / name
        ast.parse(path.read_text(), filename=str(path))
    names = ('PLAN.md', 'build.py', 'build.sbatch', 'common.py', 'campaign.py',
             'campaign.sbatch', 'audit.py', 'prepare.py')
    protocol = {name: sha(Q / name) for name in names}
    (B / 'source.json').write_text(json.dumps(frozen, indent=2) + '\n')
    prepared = dict(source=frozen, protocol=protocol, resources_approved=False,
                    source_files=len(files), source_bytes=sum((B/'source'/rel).stat().st_size for rel in files),
                    intended_formal_windows=60, all_pass=True)
    (B / 'prepared.json').write_text(json.dumps(prepared, indent=2) + '\n')
    print('SINGLE_NODE_PREPARED', prepared['source_files'], prepared['source_bytes'])


if __name__ == '__main__':
    main()
