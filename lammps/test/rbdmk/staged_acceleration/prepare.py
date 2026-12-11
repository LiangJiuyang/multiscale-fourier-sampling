#!/usr/bin/env python3
"""Freeze an explicit, small list of project sources; no builds or submissions."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
Q = P / 'test/rbdmk/staged_acceleration'
B = P / 'test/rbdmk/build-staged-acceleration'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    spec = importlib.util.spec_from_file_location('staged_build_recipe', Q / 'build.py')
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    files = tuple(recipe.SOURCEFILES)
    assert len(set(files)) == len(files)
    assert all(not Path(rel).is_absolute() and '..' not in Path(rel).parts for rel in files)
    for name in ('build.py', 'common.py', 'campaign.py', 'audit.py', 'prepare.py'):
        path = Q / name
        ast.parse(path.read_text(), filename=str(path))
    B.mkdir(exist_ok=False)
    (B / 'tmp').mkdir()
    source = B / 'source'
    source.mkdir()
    frozen = {}
    for rel in files:
        path, target = P / rel, source / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        content = path.read_bytes()
        target.write_bytes(content)
        frozen[rel] = hashlib.sha256(content).hexdigest()
    (B / 'source.json').write_text(json.dumps(frozen, indent=2) + '\n')
    protocol_names = ('PLAN.md', 'prepare.py', 'build.py', 'build.sbatch', 'common.py',
                      'campaign.py', 'campaign.sbatch', 'audit.py', 'in.verify', 'in.moving')
    protocol = {name: sha(Q / name) for name in protocol_names}
    prepared = dict(all_pass=True, source_files=len(files),
                    source_bytes=sum((source / rel).stat().st_size for rel in files),
                    source=frozen, protocol=protocol,
                    build_ready=True, resources_approved=False,
                    intended_formal_windows=216)
    (B / 'prepared.json').write_text(json.dumps(prepared, indent=2) + '\n')
    print('STAGED_PREPARED', prepared['source_files'], prepared['source_bytes'])


if __name__ == '__main__':
    main()
