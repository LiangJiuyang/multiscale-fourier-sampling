#!/usr/bin/env python3
"""Build and gate a frozen, isolated overlay; never alter measured old builds.

Importing this module only exposes SOURCEFILES. Execution requires a Slurm
allocation and an already frozen source.json supplied by the preparation step.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time

P = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
B = P / 'test/rbdmk/build-staged-acceleration'
SOURCE = B / 'source'
OLD = P / 'test/rbdmk/build-grid-mpi'
CMAKE = OLD / 'lammps'
OUT = B / 'binary'
GATES = B / 'gates'
BASELINE_SHA = '9560ac6a8ed3fc02cb6a4cd088a570375b7c153d42ceea72e4205ea5e3c2677a'

ENGINES = (
    'math_pswf', 'rbdmk_comm', 'rbdmk_far', 'rbdmk_grid', 'rbdmk_grid_mpi',
    'rbdmk_kernels', 'rbdmk_near', 'rbdmk_nodecomm', 'rbdmk_nodemap',
    'rbdmk_nodeown', 'rbdmk_noderelay', 'rbdmk_tree', 'rbdmk_tree_comm',
    'rbdmk_treegeom',
)
PRODUCTION_SOURCES = (
    'src/force.cpp', 'src/KSPACE/rbdmk.cpp',
    'src/KSPACE/pair_lj_cut_coul_rbdmk.cpp',
) + tuple('src/KSPACE/' + name + '.cpp' for name in ENGINES)
EXTRA_HEADERS = (
    'rbdmk.h', 'rbdmk_exchange.h', 'rbdmk_halo_plan.h', 'rbdmk_simd.h',
    'rbdmk_pair_simd.h', 'pair_lj_cut_coul_rbdmk.h', 'pair_coul_rbdmk.h',
)
SERIAL_GATES = ('test_near_reuse', 'test_pair_simd', 'test_step_cache', 'test_treeinject')
MPI_GATES = ('test_treepipe', 'test_treeleaf')
SOURCEFILES = PRODUCTION_SOURCES + tuple(
    'src/KSPACE/' + name + '.h' for name in ENGINES
) + tuple('src/KSPACE/' + name for name in EXTRA_HEADERS) + (
    'src/math_const.h',
    'tools/verify_rbdmk_codegen.py', 'cmake/Modules/RBDMKProduction.cmake',
    'test/rbdmk/tree_test_util.h', 'test/rbdmk/head4_trial/in.timing',
) + tuple('test/rbdmk/' + name + '.cpp' for name in SERIAL_GATES + MPI_GATES)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def run(args, log, *, cwd=OUT, limit=300, env=None, expected_failure=False):
    """Wait for every finite command, terminating its process group on timeout."""
    args = list(map(str, args))
    start = time.monotonic()
    with log.open('w') as handle:
        process = subprocess.Popen(args, cwd=cwd, env=env, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = process.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            raise RuntimeError('Timed out: ' + shlex.join(args)) from None
    if (rc == 0) == expected_failure:
        raise RuntimeError('Unexpected exit {}: {}; log {}'.format(rc, shlex.join(args), log))
    return dict(command=args, returncode=rc, seconds=time.monotonic() - start,
                log=str(log.relative_to(B)), log_sha256=sha(log))


def recipes():
    rows = json.loads((CMAKE / 'compile_commands.json').read_text())
    by_name = {}
    for row in rows:
        name = Path(row['file']).name
        if name in {Path(rel).name for rel in PRODUCTION_SOURCES}:
            if name in by_name:
                raise RuntimeError('Ambiguous recorded compile recipe: ' + name)
            by_name[name] = row
    assert len(by_name) == len(PRODUCTION_SOURCES)
    return by_name


def compile_recipe(row, rel, obj, extras=()):
    args = shlex.split(row['command'])
    args[0] = 'mpicxx'  # supplied by the specifically authorized module environment
    args[args.index('-o') + 1] = str(obj)
    args[args.index(row['file'])] = str(SOURCE / rel)
    args[1:1] = ['-I' + str(SOURCE / 'src/KSPACE'), '-I' + str(SOURCE / 'src')]
    args[1:1] = list(extras)
    return args


def standalone_flags(row):
    args = shlex.split(row['command'])[1:]
    result = ['mpicxx', '-I' + str(SOURCE / 'src/KSPACE'), '-I' + str(SOURCE / 'src')]
    index = 0
    while index < len(args):
        token = args[index]
        if token == '-o':
            index += 2
            continue
        if token in ('-c', row['file']):
            index += 1
            continue
        result.append(token)
        index += 1
    # Preserve every locked ISA/FP/SVML flag, keep assertions active in gates.
    result += ['-O2', '-UNDEBUG']
    return result


def link_recipe(objects, target):
    args = shlex.split((CMAKE / 'CMakeFiles/lmp.dir/link.txt').read_text())
    args[0] = 'mpicxx'
    args[args.index('-o') + 1] = str(target)
    archive = args.index('liblammps.a')
    args[archive:archive + 1] = list(map(str, objects)) + [str(OLD / 'lammps-owner/liblammps.a')]
    for index, token in enumerate(args):
        if token.startswith('CMakeFiles/') and token.endswith('.o'):
            args[index] = str(CMAKE / token)
        elif token.endswith('/libfftw3_omp.so'):
            args[index] = '-lfftw3_omp'
        elif token.endswith('/libfftw3f.so'):
            args[index] = '-lfftw3f'
        elif token.endswith('/libfftw3.so'):
            args[index] = '-lfftw3'
    assert not any('whole-archive' in token for token in args)
    return args


def srun(binary, ranks, extra=()):
    return ['srun', '--nodes=1', '--ntasks=' + str(ranks), '--exact',
            '--cpus-per-task=1', '--mpi=pmix', '--cpu-bind=cores',
            '--kill-on-bad-exit=1', str(binary)] + list(map(str, extra))


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Run only in the approved build allocation'
    assert Path(os.environ['TMPDIR']) == B / 'tmp'
    baseline = OLD / 'lammps-setupfix/lmp'
    assert sha(baseline) == BASELINE_SHA, 'Measured baseline changed'
    frozen = json.loads((B / 'source.json').read_text())
    assert set(SOURCEFILES).issubset(frozen), 'Incomplete explicit freeze manifest'
    assert all(not Path(rel).is_absolute() and '..' not in Path(rel).parts
               for rel in frozen), 'Freeze paths must stay within the source directory'
    assert all(sha(SOURCE / rel) == digest for rel, digest in frozen.items()), 'Frozen source changed'
    OUT.mkdir(exist_ok=False)
    GATES.mkdir(exist_ok=False)
    commands = recipes()

    def compile_one(rel):
        name = Path(rel).name
        obj = OUT / (name + '.o')
        args = compile_recipe(commands[name], rel, obj)
        result = run(args, OUT / (name + '.build.log'), limit=600)
        result.update(source=rel, object_sha256=sha(obj))
        print('COMPILE_PASS', name, flush=True)
        return result

    # A fixed four workers bound memory, filesystem activity, and process count.
    with ThreadPoolExecutor(max_workers=4) as pool:
        compiled = list(pool.map(compile_one, PRODUCTION_SOURCES))
    objects = [OUT / (Path(rel).name + '.o') for rel in PRODUCTION_SOURCES]
    linked = run(link_recipe(objects, OUT / 'lmp'), OUT / 'link.log', limit=180)
    codegen = run(['python3', '-B', SOURCE / 'tools/verify_rbdmk_codegen.py',
                   '--build-dir', OUT], OUT / 'codegen.log', cwd=SOURCE, limit=120)

    # Verify that the new Pair object really contains packed eight-double arithmetic.
    pair_object = OUT / 'pair_lj_cut_coul_rbdmk.cpp.o'
    assembly = subprocess.check_output(['objdump', '-d', '--no-show-raw-insn',
                                        str(pair_object)], text=True, timeout=30)
    pair_codegen = {name: sum(name in line and '%zmm' in line
                             for line in assembly.splitlines())
                    for name in ('vsqrtpd', 'vdivpd', 'vmulpd')}
    assert all(pair_codegen.values()), 'Pair packed AVX-512 sqrt/div/multiply absent'
    save(OUT / 'pair-codegen.json', dict(all_pass=True, object_sha256=sha(pair_object),
                                       zmm_instruction_counts=pair_codegen))

    common_objects = [OUT / (name + '.cpp.o') for name in ENGINES]
    flags = standalone_flags(commands['rbdmk_near.cpp'])
    gates = {}
    for name in SERIAL_GATES + MPI_GATES:
        binary = GATES / name
        args = flags + [str(SOURCE / ('test/rbdmk/' + name + '.cpp'))]
        if name != 'test_pair_simd':
            args += list(map(str, common_objects)) + ['-lfftw3f', '-lfftw3']
        args += ['-o', str(binary)]
        built = run(args, GATES / (name + '.build.log'), limit=300)
        tested = []
        for ranks in ((1, 2, 4) if name in MPI_GATES else (1,)):
            log = GATES / (name + '.np' + str(ranks) + '.log')
            record = run(srun(binary, ranks), log, cwd=GATES, limit=300)
            text = log.read_text()
            assert re.search(r'\bPASS(?:ED)?\b', text), 'Missing gate pass: ' + str(log)
            assert not re.search(r'\bFAIL(?:ED)?\b', text), 'Gate failure: ' + str(log)
            tested.append(record)
            print('GATE_PASS', name, ranks, flush=True)
        gates[name] = dict(build=built, tests=tested, binary_sha256=sha(binary))

    red_obj = OUT / 'rbdmk.red-batch-digest.cpp.o'
    red_compile = run(compile_recipe(commands['rbdmk.cpp'], 'src/KSPACE/rbdmk.cpp', red_obj,
                                    ('-DRBDMK_RED_BATCH_DIGEST',)),
                      OUT / 'red-batch-digest.build.log', limit=600)
    red_objects = [red_obj if obj.name == 'rbdmk.cpp.o' else obj for obj in objects]
    red_binary = OUT / 'lmp-red-batch-digest'
    red_link = run(link_recipe(red_objects, red_binary), OUT / 'red-batch-digest.link.log', limit=180)
    negative = []
    data = P / 'test/rbdmk/build-grid-mpi-external/configs/spce_L80.data'
    for merge in (0, 1):
        case = GATES / ('red-digest.merge' + str(merge))
        case.mkdir()
        env = dict(os.environ, RBDMK_REUSE_CACHES='0', RBDMK_PAIR_SIMD='0',
                   RBDMK_TREE_OVERLAP='0', RBDMK_TREE_REDUCE_MERGE=str(merge))
        args = srun(red_binary, 4, ['-screen', 'none', '-log', case / 'log.lammps',
                    '-in', SOURCE / 'test/rbdmk/head4_trial/in.timing',
                    '-var', 'cfg', data, '-var', 'L', '80', '-var', 'method', 'sampled',
                    '-var', 'kind', 'force', '-var', 'offset', '9000000'])
        log = case / 'stderr.log'
        record = run(args, log, cwd=case, limit=60, env=env, expected_failure=True)
        text = log.read_text()
        assert 'RED-BATCH-DIGEST' in text and 'DIFFERENT random batches' in text
        ranks = {int(rank) for rank in re.findall(r'BATCH-IDENTITY FATAL \[rank (\d+)\]', text)}
        assert ranks == set(range(4)), 'Not all ranks entered digest failure path'
        assert not (case / 'forces.dump').exists(), 'Negative gate reached force output'
        negative.append(dict(merge=merge, failure_ranks=sorted(ranks), **record))
        print('NEGATIVE_GUARD_PASS', merge, flush=True)

    # Catch in-place changes even if a preparation or editor races the build.
    assert all(sha(SOURCE / rel) == digest for rel, digest in frozen.items())
    manifest = dict(all_pass=True, job=os.environ['SLURM_JOB_ID'],
                    source=frozen, baseline_sha256=BASELINE_SHA,
                    binary=str(OUT / 'lmp'), binary_sha256=sha(OUT / 'lmp'),
                    archive_sha256=sha(OLD / 'lammps-owner/liblammps.a'),
                    compiled=compiled, link=linked, codegen=codegen,
                    pair_codegen=pair_codegen, gates=gates,
                    red_compile=red_compile, red_link=red_link, negative=negative)
    save(B / 'build-complete.json', manifest)
    print('STAGED_BUILD_ALL_PASS', flush=True)


if __name__ == '__main__':
    main()
