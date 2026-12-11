#!/usr/bin/env python3
"""Reuse the proven finite build recipe in the separately frozen candidate tree."""
import importlib.util
import json
from pathlib import Path

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
Q = P / 'test/rbdmk/single_node_hotspots'
B = P / 'test/rbdmk/build-single-node-hotspots'


def main():
    prepared = json.loads((B / 'prepared.json').read_text())
    assert prepared['resources_approved'], 'Additional single-node resources need user approval.'
    spec = importlib.util.spec_from_file_location(
        'single_node_build_recipe', P / 'test/rbdmk/staged_acceleration/build.py')
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    assert prepared['source'] == json.loads((B / 'source.json').read_text()), 'Prepared source manifest changed.'
    assert all(recipe.sha(Q / name) == digest for name, digest in prepared['protocol'].items()), 'Prepared build protocol changed.'
    recipe.B = B
    recipe.SOURCE = B / 'source'
    recipe.OUT = B / 'binary'
    recipe.GATES = B / 'gates'
    extras = ('test_pair_pack', 'test_head_run_eval')
    recipe.SERIAL_GATES += extras
    recipe.SOURCEFILES += tuple('test/rbdmk/' + name + '.cpp' for name in extras)
    original_run = recipe.run

    def isolated_run(args, log, **kwargs):
        # The imported function's default cwd was bound to the older binary dir.
        kwargs.setdefault('cwd', recipe.OUT)
        args = list(map(str, args))
        pack_gate = str(recipe.SOURCE / 'test/rbdmk/test_pair_pack.cpp')
        if args[0] == 'mpicxx' and pack_gate in args:
            # Exercise the exact production optimization level: this gate
            # checks compiler handling of masked division in short tails.
            args.insert(args.index(pack_gate), '-O3')
        return original_run(args, log, **kwargs)

    recipe.run = isolated_run
    recipe.main()
    assert all(recipe.sha(Q / name) == digest for name, digest in prepared['protocol'].items()), 'Protocol changed during build.'


if __name__ == '__main__':
    main()
