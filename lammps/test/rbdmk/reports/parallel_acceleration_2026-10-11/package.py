#!/usr/bin/env python3
"""Package named small benchmark records, or verify this bundle offline.

--generate reads only the explicit project files below and writes this directory.
--verify reads only bundled files. It never launches a compiler, MPI or Slurm,
imports a campaign/auditor, or reads binaries, configurations or raw run files.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import posixpath
import re
import statistics

PROJECT = Path('/mnt/ceph/users/jliang/lammps-rbdmk')
RELATIVE = 'test/rbdmk/reports/parallel_acceleration_2026-10-11'
HERE = Path(__file__).parent
if not HERE.is_absolute():
    HERE = Path.cwd() / HERE
MAX_BYTES = 2 * 1024 * 1024
CAMPAIGNS = {
    'staged': ('staged_acceleration', 'build-staged-acceleration', 216, 31),
    'single': ('single_node_hotspots', 'build-single-node-hotspots', 60, 9),
    'multi': ('multi_node_hotspots', 'build-multi-node-hotspots', 144, 29),
}
PROVENANCE = {
    'staged': ('manifest.json', 'complete.json', 'audit-complete.json',
               'slurm-accounting.json', 'source.json', 'source-independent.json',
               'build-complete.json', 'prepared.json', 'correctness.json',
               'accuracy.json', 'windows.json', 'report-as-generated.md'),
    'single': ('manifest.json', 'complete.json', 'audit-complete.json',
               'slurm-accounting.json', 'source.json', 'integration.json',
               'build-complete.json', 'prepared.json', 'correctness.json',
               'accuracy.json', 'windows.json', 'report-as-generated.md'),
    'multi': ('manifest.json', 'complete.json', 'audit-complete.json',
              'slurm-accounting.json', 'prepared.json', 'correctness.json',
              'accuracy.json', 'windows.json', 'audit-parser-correction.json',
              'report-as-generated.md'),
}
LINK = re.compile(r'(?<!!)\[([^\]]+)\]\(([^)]+)\)')


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def path_under(root, relative):
    value = Path(relative)
    require(not value.is_absolute() and '..' not in value.parts,
            'Unsafe relative path: ' + str(value))
    path = root
    for part in value.parts:
        path = path / part
        require(not path.is_symlink(), 'Symlink refused: ' + str(path))
    return path


def bounded(path):
    require(path.stat().st_size <= MAX_BYTES, 'Oversized record: ' + str(path))
    return path.read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(relative):
    return json.loads(bounded(path_under(HERE, relative)))


def save(relative, data):
    path = path_under(HERE, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def inventory():
    files = []
    for key, (stem, folder, _, _) in CAMPAIGNS.items():
        base = 'test/rbdmk/'
        for extension in ('json', 'csv'):
            files.append((base + stem + '_2026-10-10.' + extension,
                          'data/' + key + '.' + extension))
        files.append((base + stem + '_2026-10-10.md', 'reports/' + key + '.md'))
        for name in PROVENANCE[key]:
            files.append((base + folder + '/' + name, 'provenance/' + key + '/' + name))
        files.append((base + stem + '/audit.py', 'auditors/' + key + '-frozen.py'))
        files.append((base + stem + '_audit_corrected.py', 'auditors/' + key + '-corrected.py'))
    files.append(('test/rbdmk/audit_parser_correction_2026-10-10.json',
                  'provenance/audit-parser-correction-previous.json'))
    require(len({a for a, _ in files}) == len(files) and
            len({b for _, b in files}) == len(files), 'Duplicate package paths')
    return files


def portable_markdown(original, packaged, raw, locations):
    """Rewrite presentation links reversibly; preserve all numerical text."""
    prefix = ('> Portable repository copy. Numerical text and tables are unchanged. '
              'Bundled links replace cluster paths; original hashes and reversible '
              'link changes are recorded in [the package manifest](' +
              posixpath.relpath('manifest.json', posixpath.dirname(packaged)) + ').\n\n')
    changes = []

    def replace(match):
        label, target = match.groups()
        target = target.strip()
        source = posixpath.normpath(posixpath.join(posixpath.dirname(original), target))
        if source in locations:
            destination = posixpath.relpath(locations[source], posixpath.dirname(packaged))
            replacement = '[' + label + '](' + destination + ')'
        else:
            replacement = label + ' (cluster-retained artifact: `' + source + '`)'
        if replacement != match.group(0):
            changes.append(dict(original=match.group(0), replacement=replacement))
        return replacement

    result = prefix + LINK.sub(replace, raw.decode())
    return result.encode(), dict(prefix=prefix, link_changes=changes,
                                 numerical_text_and_tables_unchanged=True)


def original_bytes(entry, data):
    transformation = entry.get('presentation')
    if not transformation:
        return data
    text = data.decode()
    require(text.startswith(transformation['prefix']), 'Portable report prefix changed')
    text = text[len(transformation['prefix']):]
    for change in reversed(transformation['link_changes']):
        require(change['replacement'] in text, 'Missing reversible report link')
        text = text.replace(change['replacement'], change['original'], 1)
    return text.encode()


def ratio(value):
    low, high = value['ci95']
    return f'{value["ratio"]:.4f} [{low:.4f}, {high:.4f}]'


def summary(results):
    output = {'same_binary_computation': {}, 'staged_baseline': {},
              'matched_tree_computation': {}, 'archive_comparisons': {}, 'force': {}}
    for box in (80, 160):
        for nodes in (1, 2, 4):
            shape = f'L{box}.n{nodes}'
            if nodes == 1:
                group = results['single']['timing'][str(box)]
                archive_key, archive_current = 'archive_over_both', 'archive_over_current'
            else:
                group = results['multi']['timing'][shape]
                archive_key, archive_current = 'archive_over_both_merged', 'archive_over_current_merged'
                output['matched_tree_computation'][shape] = group['paired_ratios']['current_merged_over_both_merged']
            value = group['paired_ratios']['current_over_both']
            output['same_binary_computation'][shape] = dict(value,
                time_reduction_percent=100 * (1 - 1 / value['ratio']))
            output['staged_baseline'][shape] = results['staged']['timing'][shape]['paired_ratios']['baseline_over_merged']
            output['archive_comparisons'][shape] = dict(
                candidate_drift=group['paired_ratios'][archive_current],
                archive_over_optimized=group['paired_ratios'][archive_key],
                tree_controls='00' if nodes == 1 else '11')
    for key, result in results.items():
        comparisons = result['correctness']['comparisons']
        output['force'][key] = dict(comparisons=len(comparisons),
            maximum_selected_relative_error=max(row['relative_force_error'] for row in comparisons),
            maximum_energy_relative_error=max(row['energy_relative_error'] for row in comparisons),
            maximum_norm_relative_error=max(row['norm_relative_error'] for row in comparisons),
            maximum_projection_relative_error=max(row['projection_relative_error'] for row in comparisons),
            maximum_pressure_relative_error=max((row.get('pair_pressure_relative_error') or 0) for row in comparisons))
    return output


def readme(results, figures):
    lines = ['# Verified RBDMK parallel acceleration', '',
        'This portable evidence bundle supports review of cache reuse, explicit Pair SIMD, '
        'Tree communication overlap/reduction merging, Pair metadata packing and head XY-run reuse. '
        'It contains 420 audited formal timing windows from three completed campaigns. '
        'All measurements used original cfg1 SPC/E water, L80 (51,345 atoms) or L160 '
        '(410,763 atoms), Genoa nodes with 96 MPI ranks/node and one thread/rank.', '',
        '## Scope and numerical budget', '',
        'All RBDMK arms use sampled Tree, head=6 (1,095 deterministic modes), pF=200, '
        'pN=120, npl=200, eps=1e-3, root=L/4 (20/40 Å) and 10 Å LJ/Coulomb cutoffs. '
        'Implementation switches retain this force estimator. Timing uses zero initial '
        'velocities and a nearly frozen 1e-6 fs timestep, with a separate 200-step warmup '
        'and at least 10 seconds per formal window.', '',
        'Ratios below are before/after whole-step times: >1 means faster execution. '
        'Intervals are 95% paired bootstrap intervals from six common rounds and 20,000 '
        'resamples (seed 20261010). They are descriptive, unadjusted for multiple comparisons '
        'and measure variation within each allocation. Time reduction is 100×(1−1/ratio). '
        'The campaigns use separate allocations; their gains are not multiplied.', '',
        '## Packing and head reuse: the same candidate binary', '',
        'Both arms enable cache reuse and Pair SIMD and disable both Tree controls. '
        '`current` disables Pair packing/head runs (110000); `both` enables them (110011). '
        'The bit order is cache, Pair SIMD, overlap, reduction merge, packing, head runs.', '',
        '| Shape | Current/both, paired 95% interval | Whole-step time reduction |',
        '|---|---:|---:|']
    for shape, value in figures['same_binary_computation'].items():
        lines.append(f'| {shape} | {ratio(value)} | {value["time_reduction_percent"]:.2f}% |')
    lines += ['', 'With both Tree controls enabled, the same-binary comparison '
              '`current_merged` (111100) / `both_merged` (111111) is:', '',
              '| Shape | Current merged/both merged, paired 95% interval |', '|---|---:|']
    for shape, value in figures['matched_tree_computation'].items():
        lines.append(f'| {shape} | {ratio(value)} |')
    lines += ['', 'The packing/head combination resolves a benefit in every measured shape. '
              'Packing alone improves both single-node sizes; head runs alone remain unresolved '
              'for single-node L80. Individual packing/head effects were not separately measured '
              'at two/four nodes.', '',
              '## Earlier cache, Pair SIMD and Tree stages', '',
              'The preceding campaign uses one earlier binary for baseline (0000) and final '
              'merged (1111) arms. This baseline is distinct from the later candidate `current` '
              'arm and from the already optimized archive.', '',
              '| Shape | Earlier baseline/merged, paired 95% interval |', '|---|---:|']
    for shape, value in figures['staged_baseline'].items():
        lines.append(f'| {shape} | {ratio(value)} |')
    lines += ['', 'Earlier whole-step cache benefits resolve at L80 one/two nodes; explicit '
              'Pair SIMD resolves at five of six shapes. Earlier overlap benefits resolve at '
              'L80 four nodes and L160 two nodes. Earlier merge increments remain unresolved '
              'at all six shapes. In the later multinode experiment, overlap increments remain '
              'unresolved at every shape; merge resolves at L80 two nodes and L160 two/four '
              'nodes conditional on packing, head runs and overlap. The combined Tree '
              'interaction intervals include 1 in all four later shapes.', '',
              '## Archive comparisons and candidate drift', '',
              'Archive is the preceding optimized executable, not the original unoptimized '
              'implementation. Matched-control archive/current measures candidate binary '
              'drift; archive/optimized measures the complete tested update within the later '
              'allocation. Tree bits are 00 for one-node rows and 11 for two/four-node rows.', '',
              '| Shape | Matched-control archive/current | Archive/optimized |', '|---|---:|---:|']
    for shape, values in figures['archive_comparisons'].items():
        lines.append(f'| {shape} | {ratio(values["candidate_drift"])} | {ratio(values["archive_over_optimized"])} |')
    lines += ['', 'Candidate drift is material for L80 four nodes, so the same-binary '
              'computation benefit and archive comparison are reported separately.', '',
              '## Force agreement and variance', '',
              '| Campaign | Force comparisons | Maximum selected relative force difference |',
              '|---|---:|---:|']
    for key, values in figures['force'].items():
        lines.append(f'| {key} | {values["comparisons"]} | {values["maximum_selected_relative_error"]:.6g} |')
    lines += ['', 'The latest 29 comparisons give exact equality of the parsed selected forces, '
              'energy, squared norm and force projections, including Newton-off pair pressure. '
              'They use 1,006 or 1,021 selected atoms per snapshot plus global statistics. '
              'At every latest box/node shape, current/full-optimization MSE and variance block '
              'files are byte-identical for the same seed. Each accuracy case uses 256 ordinary '
              'MSE draws and eight independent 32-draw variance blocks, fixed coordinates and '
              'no SHAKE force projection.', '',
              'Actual electrostatic force RMS is approximately **1.52768% (L80)** and '
              '**1.20228% (L160)**. Variance/component is approximately 0.05782677 and '
              '0.03623353 (kcal/mol/Å)². The PPPM 1e-11/order-7 reference uses table-disabled '
              '14 Å Coulomb forces; convergence against 1e-10 is 1.65–1.73×10⁻⁷ in the '
              'latest campaign. These optimizations preserve the existing force-error budget; '
              'eps=1e-3 does not establish 1e-3 or 1e-4 actual force accuracy.', '',
              'The earlier PPPM timing arm used a validated actual relative error of order '
              '1e-4. RBDMK/PPPM throughput therefore compares different force accuracy. '
              'No new PPPM timing was run in the two hotspot campaigns, and this bundle '
              'makes no equal-accuracy PPPM speedup claim.', '',
              'Moving-coordinate gates check finite 200-step SHAKE trajectories and rebuilt '
              'neighbors. They do not establish long-time MD stability. These results cover '
              'one cfg1 configuration per size and the tested Genoa/AVX-512 implementation.', '',
              '## Production integration prerequisites', '',
              'A fresh production rebuild is required because class layouts changed; rebuild '
              'all dependent objects, including the `src/force.cpp` style factories. '
              'The measured `rbdmk.cpp`/`rbdmk.h` also depend on the experimental exact-near '
              'grid implementation: the matching `rbdmk_grid.cpp`, `rbdmk_grid.h`, '
              '`rbdmk_grid_mpi.cpp` and `rbdmk_grid_mpi.h` plus FFTW3 and FFTW3F CMake '
              'wiring must accompany the source. The benchmarked backend here is sampled '
              'Tree; **no grid speedup is claimed**. Preserve the recorded Intel production '
              'ISA, precise floating-point and SVML flags. Generic CPUs have a scalar '
              'fallback; the measured SIMD path requires supported AVX-512 hardware.', '',
              '## Included evidence and verification', '',
              '| Campaign | Portable report | Exact audited JSON | Formal CSV | Audit marker |',
              '|---|---|---|---|---|']
    for key in CAMPAIGNS:
        lines.append(f'| {key} | [Report](reports/{key}.md) | [JSON](data/{key}.json) | '
                     f'[CSV](data/{key}.csv) | [Audit](provenance/{key}/audit-complete.json) |')
    lines += ['', '- [Package manifest and original/copied hashes](manifest.json).',
              '- [Machine-readable maintainer summary](summary.json).',
              '- [Earlier parser corrections](provenance/audit-parser-correction-previous.json).',
              '- [Latest parser correction](provenance/multi/audit-parser-correction.json).',
              '- [Source integration proof](provenance/single/integration.json).',
              '- [Earlier independent source proof](provenance/staged/source-independent.json).',
              '- [Offline package verifier](package.py).', '',
              'The scoped `.gitattributes` disables Git text conversion for this entire '
              'bundle, preserving archived bytes across checkout newline settings. '
              'It recognizes the archived CSV CRLF endings during whitespace checks.', '',
              'Run from any checkout with Python 3, without MPI or an allocation:', '',
              '```bash',
              'python3 -B test/rbdmk/reports/parallel_acceleration_2026-10-11/package.py --verify',
              '```', '',
              'This checks every packaged hash and Markdown target, restores portable report '
              'link transformations to verify their original hashes, checks included audit/build '
              'bindings, and recalculates medians and paired geometric means from all 420 '
              'formal CSV rows. It does not rerun experiments or reread cluster artifacts. '
              'Full audit sources are bundled for inspection; their cluster-specific paths '
              'are retained and they are not executed by the verifier.', '',
              'Manifests retain original project paths and hashes as provenance. Binaries, '
              'configuration data, raw run logs/snapshots, build objects and frozen source '
              'trees are excluded and remain on the cluster. Packaged JSONs/CSVs are exact '
              'copies; only report links and the portable-copy notice are changed. Parser '
              'corrections changed log matching, preserving numerical tolerances, counts '
              'and provenance gates. Original frozen campaign files remain unchanged.', '',
              'Separate diagnostic Tree phase maxima can occur on different ranks and cannot '
              'be added. Overlap changes the far timer attribution; merged digest preparation '
              'moves to the exchange path. Formal whole-step timing supports speed claims.']
    return ('\n'.join(lines) + '\n').encode()


def generate():
    require(HERE == PROJECT / RELATIVE, 'Generation is restricted to the original project bundle')
    require(path_under(PROJECT, RELATIVE) == HERE,
            'Generation requires a project directory without symlink ancestors')
    files = inventory()
    locations = dict(files)
    entries = []
    for original, packaged in files:
        raw = bounded(path_under(PROJECT, original))
        data, presentation = (portable_markdown(original, packaged, raw, locations)
                              if packaged.endswith('.md') else (raw, None))
        save(packaged, data)
        entry = dict(original_path=original, original_sha256=sha(raw), original_bytes=len(raw),
                     packaged_path=packaged, packaged_sha256=sha(data), packaged_bytes=len(data))
        if presentation:
            entry['presentation'] = presentation
        entries.append(entry)
    results = {key: load('data/' + key + '.json') for key in CAMPAIGNS}
    figures = summary(results)
    save('summary.json', json_bytes(figures))
    save('README.md', readme(results, figures))
    save('.gitattributes', b'* -text\ndata/*.csv whitespace=cr-at-eol\n')
    generated = {name: dict(sha256=sha(bounded(path_under(HERE, name))),
                            bytes=path_under(HERE, name).stat().st_size)
                 for name in ('README.md', 'summary.json', 'package.py', '.gitattributes')}
    save('manifest.json', json_bytes(dict(schema=1, packaged_date='2026-10-11',
        source_project=str(PROJECT), formal_windows=420, originals_modified=False,
        source_reads='Explicit listed small records only; no binaries/configurations/raw run files.',
        entries=entries, generated_files=generated,
        excluded=['Binaries', 'Original configuration data', 'Raw run logs and force snapshots',
                  'Build objects', 'Frozen source trees'])))
    verify()


def close(actual, expected, message):
    require(math.isfinite(actual) and math.isfinite(expected) and
            abs(actual - expected) <= 1e-12 * max(abs(expected), 1), message)


def verify():
    package = load('manifest.json')
    require(package['schema'] == 1 and package['formal_windows'] == 420 and
            package['originals_modified'] is False, 'Package metadata differs')
    entries = package['entries']
    registry = {entry['original_path']: entry for entry in entries}
    require(len(registry) == len(entries) and len({e['packaged_path'] for e in entries}) == len(entries),
            'Duplicate package inventory')
    for entry in entries:
        data = bounded(path_under(HERE, entry['packaged_path']))
        require(len(data) == entry['packaged_bytes'] and sha(data) == entry['packaged_sha256'],
                'Packaged bytes changed: ' + entry['packaged_path'])
        original = original_bytes(entry, data)
        require(len(original) == entry['original_bytes'] and sha(original) == entry['original_sha256'],
                'Original hash differs: ' + entry['original_path'])
    for name, expected in package['generated_files'].items():
        data = bounded(path_under(HERE, name))
        require(len(data) == expected['bytes'] and sha(data) == expected['sha256'], 'Generated file changed: ' + name)
    require('.gitattributes' in package['generated_files'] and
            bounded(path_under(HERE, '.gitattributes')) ==
            b'* -text\ndata/*.csv whitespace=cr-at-eol\n',
            'Git checkout byte preservation differs')
    markdown = ['README.md'] + [entry['packaged_path'] for entry in entries if entry['packaged_path'].endswith('.md')]
    links = 0
    for name in markdown:
        for _, target in LINK.findall(bounded(path_under(HERE, name)).decode()):
            require(':' not in target, 'Nonportable Markdown target: ' + target)
            relative = posixpath.normpath(posixpath.join(posixpath.dirname(name), target.split('#')[0]))
            require(path_under(HERE, relative).is_file(), 'Broken Markdown link: ' + name + ' -> ' + target)
            links += 1

    def binding(original, expected):
        require(original in registry and registry[original]['original_sha256'] == expected,
                'Included provenance binding differs: ' + original)

    results = {key: load('data/' + key + '.json') for key in CAMPAIGNS}
    rows_total = 0
    for key, (stem, folder, count, comparison_count) in CAMPAIGNS.items():
        result = results[key]
        prefix = 'test/rbdmk/' + folder + '/'
        audit = load('provenance/' + key + '/audit-complete.json')
        complete = load('provenance/' + key + '/complete.json')
        campaign = load('provenance/' + key + '/manifest.json')
        accounting = load('provenance/' + key + '/slurm-accounting.json')
        require(result['all_pass'] is True and audit['all_pass'] is True and complete['all_pass'] is True,
                'Incomplete campaign: ' + key)
        require(str(result['job']) == str(audit['job']) == str(complete['job']) == str(campaign['job']) == str(accounting['job'])
                and accounting['state'] == 'COMPLETED' and accounting['exit_code'] == '0:0', 'Scheduler binding differs')
        require(result['formal_windows'] == audit['formal_windows'] == complete['formal_windows'] == count,
                'Formal window count differs: ' + key)
        for original, expected in audit['outputs'].items():
            binding(original, expected)
        for name, expected in audit.get('evidence', {}).items():
            binding(prefix + name, expected)
        for name, expected in audit.get('additional_evidence', {}).items():
            binding(prefix + name, expected)
        for field, name in (('manifest_sha256', 'manifest.json'), ('complete_sha256', 'complete.json'),
                            ('prepared_sha256', 'prepared.json')):
            if field in audit:
                binding(prefix + name, audit[field])
        if 'source_inventory_sha256' in audit:
            source_prefix = prefix if key == 'single' else 'test/rbdmk/build-single-node-hotspots/'
            binding(source_prefix + 'source.json', audit['source_inventory_sha256'])
        correction = audit['audit_implementation']
        binding(correction['original'], correction['original_sha256'])
        binding(correction['corrected'], correction['corrected_sha256'])
        binding(correction['correction_record'], correction['correction_record_sha256'])
        require(correction['independent_review_passed'] is True, 'Parser correction review missing')
        annotation = audit.get('annotations')
        if annotation:
            require(annotation['metrics_unchanged'] is True, 'Report metrics changed')
            binding(annotation['original_report'], annotation['original_report_sha256'])
        require(len(result['correctness']['comparisons']) == comparison_count and
                result['correctness']['all_pass'] is True, 'Force coverage differs')
        rows = list(csv.DictReader(io.StringIO(bounded(path_under(HERE, 'data/' + key + '.csv')).decode())))
        require(len(rows) == count and len({row['tag'] for row in rows}) == count, 'CSV count/identity differs')
        require(all(float(row['loop_s']) >= 10 and int(row['steps']) > 0 for row in rows), 'Short formal window')
        rows_total += len(rows)
        for shape, group in result['timing'].items():
            box = int(shape) if key == 'single' else int(shape.split('.')[0][1:])
            nodes = 1 if key == 'single' else int(shape.split('.')[1][1:])
            samples = {}
            for arm, median in group['median_ms'].items():
                selected = [row for row in rows if int(row['box_A']) == box and int(row['nodes']) == nodes and row['arm'] == arm]
                require(len(selected) == 6 and {int(row['round']) for row in selected} == set(range(6)), 'Paired round coverage differs')
                samples[arm] = {int(row['round']): float(row['ms_per_step']) for row in selected}
                close(statistics.median(samples[arm].values()), median, 'CSV median differs')
            for label, value in group['paired_ratios'].items():
                a, b = label.split('_over_')
                center = math.exp(sum(math.log(samples[a][r] / samples[b][r]) for r in range(6)) / 6)
                close(center, value['ratio'], 'CSV paired geometric mean differs')
                require(0 < value['ci95'][0] <= value['ci95'][1], 'Invalid audited interval')
    require(rows_total == 420, 'Total formal windows differ')
    for key, expected_count in (('staged', 49), ('single', 51)):
        source = load('provenance/' + key + '/source.json')
        built = load('provenance/' + key + '/build-complete.json')
        prepared = load('provenance/' + key + '/prepared.json')
        require(len(source) == expected_count and source == built['source'] == prepared['source'] and
                built['all_pass'] is True and built['binary_sha256'] == results[key]['binary_sha256'],
                'Build/source inventory differs: ' + key)
    integrated = load('provenance/single/integration.json')
    source = load('provenance/single/source.json')
    require(integrated['all_pass'] is True and integrated['source_only'] is True and
            len(integrated['source']) == 9 and all(source[rel] == digest for rel, digest in integrated['source'].items()),
            'Tested integration source differs')
    require(results['multi']['binary_sha256'] == results['single']['binary_sha256'] and
            results['single']['archive_sha256'] == results['multi']['archive_sha256'] == results['staged']['binary_sha256'],
            'Candidate/archive identity differs')
    require(load('summary.json') == summary(results), 'Maintainer summary differs from audited results')
    print(f'PORTABLE_EVIDENCE_ALL_PASS: {len(entries)} copied records, {rows_total} formal rows, {links} working Markdown links')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--generate', action='store_true')
    actions.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    generate() if args.generate else verify()
