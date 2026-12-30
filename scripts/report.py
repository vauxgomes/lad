'''
Compares the current code with the last tag and writes a report: did the results
change, and are they better, worse, faster or slower?

    python scripts/report.py
    python scripts/report.py --baseline v0.7.0 --out /tmp/report

It runs the tests with coverage, models on random datasets and the full
benchmark. The tag is installed in a temporary environment and measured by the
same scripts. It fails when a test fails, when something does not run, or when a
result changes and benchmarks/expected_changes.md does not declare it.
'''

import argparse
import json
import math
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
import time
import venv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

from next_tag import parse_tag, read_version

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = ROOT / 'benchmarks' / 'expected_changes.md'

MODES = ('eager', 'lazy')
RESULTS = {'accuracy': 'accuracy', 'log_loss': 'log-loss', 'rules': 'rules', 'conditions': 'conditions'}
SHOWN = 20  # changed models listed in the report; the JSON files have all of them

# Smaller differences in time are noise, even on the same machine
SLOWER = 1.25
MIN_SECONDS = 0.001


# Comparison

def last_tag(tags):
    versions = {parsed: tag for tag in tags if (parsed := parse_tag(tag))}

    if not versions:
        raise ValueError('there is no version tag to compare with')

    return versions[max(versions)]


def parse_expected(text):
    ''' {mode: [reason, ...]} declared in expected_changes.md '''
    expected = {}

    for line in text.splitlines():
        if line.startswith('- '):
            match = re.fullmatch(r'- (eager|lazy) \((spec \d{4})\): (\S.*)', line.rstrip())
            if not match:
                raise ValueError(f"expected '- MODE (spec 0000): reason' in {EXPECTED.name}, got {line!r}")
            mode, spec, reason = match.groups()
            expected.setdefault(mode, []).append(f'{reason} ({spec})')

    return expected


def same(a, b):
    return a == b or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def same_rules(before, after):
    return len(before) == len(after) and all(
        (a['label'], a['conditions']) == (b['label'], b['conditions'])
        and a['scores'].keys() == b['scores'].keys()
        and all(same(a['scores'][name], b['scores'][name]) for name in a['scores'])
        for a, b in zip(before, after))


def model_change(before, after):
    ''' What changed between two results of the same model, or None '''
    if after is None:
        return 'missing in the current code'
    if 'unsupported' in after:
        return f"no longer accepts {', '.join(after['unsupported'])}"
    if 'error' in before or 'error' in after:
        if before.get('error') == after.get('error'):
            return None
        return f"{before.get('error', 'worked')} -> {after.get('error', 'works')}"

    changes = []
    different = sum(a != b for a, b in zip(before['predictions'], after['predictions']))

    if different:
        changes.append(f"{different} of {len(after['predictions'])} predictions")
    if not same_rules(before['rules'], after['rules']):
        if len(before['rules']) != len(after['rules']):
            changes.append(f"{len(before['rules'])} -> {len(after['rules'])} rules")
        else:
            changes.append('conditions or scores of the rules')

    return ', '.join(changes) or None


def compare_models(before, after):
    '''
    Results of random_models.py. Models that the tag cannot run, because it does
    not have the option, are counted but are not a change.
    '''
    found = {result['id']: result for result in after}
    compared, new, changed = 0, 0, []

    for result in before:
        if 'unsupported' in result:
            new += 1
            continue

        compared += 1
        change = model_change(result, found.get(result['id']))
        if change:
            changed.append({**result, 'change': change})

    return {'compared': compared, 'new': new, 'changed': changed,
            'errors': [result for result in after if 'error' in result]}


def average(folds, metric):
    ''' NaN when the file is older than the metric '''
    return mean(fold.get(metric, math.nan) for fold in folds)


def compare_benchmarks(before, after):
    ''' One row for each dataset and mode of run.py, over the same folds '''
    before, after = ({(r['dataset'], r['model']): r['folds'] for r in results if r['model'] in MODES}
                     for results in (before, after))
    rows = []

    for key in list(before) + [key for key in after if key not in before]:
        row = {'dataset': key[0], 'mode': key[1], 'missing': None, 'changed': []}
        rows.append(row)

        if key not in after or key not in before:
            row['missing'] = 'current' if key not in after else 'tag'
            continue

        old, new = before[key], after[key]
        if len(old) != len(new):
            raise ValueError(f'{key[0]} {key[1]}: different number of folds')

        row['changed'] = [name for metric, name in RESULTS.items()
                          if not all(same(a[metric], b[metric]) for a, b in zip(old, new))]

        differences = [0 if same(a['accuracy'], b['accuracy']) else b['accuracy'] - a['accuracy']
                       for a, b in zip(old, new)]
        row['better'] = sum(d > 0 for d in differences)
        row['worse'] = sum(d < 0 for d in differences)
        row['difference'] = mean(differences)

        for metric in (*RESULTS, 'balanced_accuracy', 'fit_time', 'predict_time'):
            row[metric] = average(old, metric), average(new, metric)

    return rows


def slower(times):
    before, after = times
    return after > SLOWER*before and after - before > MIN_SECONDS


# Report

def table(header, rows):
    lines = [header, ['--']*len(header), *rows]
    return ['| ' + ' | '.join(str(cell).replace('|', '\\|') for cell in line) + ' |' for line in lines]


def details(title, lines):
    return ['<details>', f'<summary>{title}</summary>', '', *lines, '', '</details>', '']


def describe_accuracy(rows):
    better, worse = (sum(row[key] for row in rows) for key in ('better', 'worse'))
    if not better and not worse:
        return 'the same in every fold'

    lower = [f"{row['dataset']} {row['mode']}" for row in rows if row['difference'] < 0]
    verdict = 'mixed' if lower and any(row['difference'] > 0 for row in rows) else 'worse' if lower else (
        'better' if any(row['difference'] > 0 for row in rows) else 'the same on average')
    text = f'{verdict} (folds better: {better}, worse: {worse})'

    return text + (f". ⚠️ Lower average in {', '.join(lower)}" if lower else '')


def describe_time(rows):
    parts = []

    for metric, name in (('fit_time', 'fit'), ('predict_time', 'predict')):
        before, after = (sum(row[metric][i] for row in rows) for i in (0, 1))
        speed = before/after
        parts.append(f'{name} about the same' if 1/SLOWER <= speed <= SLOWER else
                     f'{name} {speed:.1f}x faster' if speed > 1 else f'{name} {1/speed:.1f}x slower')

    slow = [f"{row['dataset']} {row['mode']} ({name})" for row in rows
            for metric, name in (('fit_time', 'fit'), ('predict_time', 'predict')) if slower(row[metric])]

    return ', '.join(parts) + (f". ⚠️ Slower in {', '.join(slow)}" if slow else '')


def build_report(tag, current, data, expected):
    '''
    Returns the Markdown text and whether the check passed.

    `data` has 'tests', 'coverage', 'models' and 'benchmark' (pairs with the
    files of the tag and of the current code) and 'errors', the steps that did
    not run. A missing result fails the report, and never means no change.
    '''
    errors = [error.splitlines()[0] for error in data['errors']]
    models = rows = None

    for name in ('models', 'benchmark'):
        before, after = data[name]
        if before is None or after is None:
            errors.append(f'{name}: no result to compare')
            continue

        for library in ('python', 'numpy', 'sklearn'):
            if before['versions'][library] != after['versions'][library]:
                errors.append(f'{name}: the tag and the current code ran on different versions of {library}')

        if name == 'models':
            models = compare_models(before['results'], after['results'])
            if not models['compared']:
                errors.append('models: nothing could be compared')
            if models['errors']:
                errors.append(f"models: {len(models['errors'])} failed in the current code, "
                              f"such as #{models['errors'][0]['id']}: {models['errors'][0]['error']}")
        else:
            rows = compare_benchmarks(before['results'], after['results'])
            if all(row['missing'] for row in rows):
                errors.append('benchmark: nothing could be compared')

    tests = data['tests']
    if tests is None:
        errors.append('tests: no result')
    elif not tests['total']:
        errors.append('tests: none was run')

    # Changes of each mode, wherever they were found
    changes = {mode: [] for mode in MODES}
    for mode, count in Counter(m['params']['mode'] for m in models['changed']).items() if models else ():
        changes[mode].append(f'{count} random models')
    for row in rows or ():
        if row['missing'] == 'current':
            changes[row['mode']].append(f"{row['dataset']} is missing")
        elif row['changed']:
            changes[row['mode']].append(f"{', '.join(row['changed'])} on {row['dataset']}")

    changed = [mode for mode in MODES if changes[mode]]
    undeclared = [mode for mode in changed if mode not in expected]
    passed = not (errors or undeclared or tests['failed'])

    # Conclusion
    lines = [f'# {tag} → {current}', '', f"**{'✅ Passed' if passed else '❌ Failed'}**", '']

    if undeclared:
        lines.append(f"- **Results:** ❌ changed in {' and '.join(undeclared)}, and "
                     'benchmarks/expected_changes.md does not declare it')
    elif changed:
        lines.append(f"- **Results:** changed in {' and '.join(changed)}, as declared")
    elif models is None or rows is None:
        lines.append('- **Results:** unknown, because the comparison is incomplete')
    else:
        lines.append('- **Results:** no change')

    compared = [row for row in rows or () if not row['missing']]
    if compared:
        lines += [f'- **Accuracy:** {describe_accuracy(compared)}', f'- **Time:** {describe_time(compared)}']

    if tests:
        lines.append(f"- **Tests:** {tests['total'] - tests['failed'] - tests['skipped']} passed, "
                     f"{tests['failed']} failed, {tests['skipped']} skipped")
    if data['coverage']:
        lines.append(f"- **Coverage:** {data['coverage']['totals']['percent_covered']:.1f}% of the lines")
    lines += [f'- **Error:** {error}' for error in errors] + ['']

    # Details
    if tests and tests['failures']:
        lines += ['## Failed tests', '', *(f'- `{name}`' for name in tests['failures']), '']

    if changed or expected:
        lines += ['## Changes', '']
        for mode in changed:
            lines.append(f"- **{mode}**, {'declared' if mode in expected else 'not declared'}: "
                         + '; '.join(changes[mode]))
        for mode, reasons in expected.items():
            lines += [f'- Declared for {mode}: {reason}' for reason in reasons]
            if mode not in changed:
                lines.append(f'- ⚠️ A change is declared for {mode}, but none was found')
        lines.append('')

    if rows:
        lines += ['## Benchmark', '', 'Average of the folds, before → after. Better and worse count the folds '
                  'where accuracy changed. Balanced is the average of the accuracy of each class.', '']
        cells = []
        for row in rows:
            if row['missing']:
                where = 'current code' if row['missing'] == 'current' else 'tag'
                cells.append([row['dataset'], row['mode'], f'missing in the {where}'] + ['']*8)
                continue
            cells.append([
                row['dataset'], row['mode'], '{:.1%} → {:.1%}'.format(*row['accuracy']), row['better'], row['worse'],
                '{:.1%} → {:.1%}'.format(*row['balanced_accuracy']), '{:.2f} → {:.2f}'.format(*row['log_loss']), '{:.1f} → {:.1f}'.format(*row['rules']),
                '{:.2f} → {:.2f}'.format(*row['conditions']),
                *('{:.1f} → {:.1f} ms'.format(*(1e3*t for t in row[m])) + (' ⚠️' if slower(row[m]) else '')
                  for m in ('fit_time', 'predict_time'))])
        lines += table(['Dataset', 'Mode', 'Accuracy', 'Better', 'Worse', 'Balanced', 'Log-loss', 'Rules',
                        'Conditions', 'Fit', 'Predict'], cells) + ['']

    if models:
        seed = data['models'][1]['seed']
        lines += ['## Random models', '', f"{models['compared']} models compared, {len(models['changed'])} changed. "
                  f"{models['new']} use options that {tag} does not have. Seed: {seed}.", '']
        if models['changed']:
            lines += table(['Model', 'Parameters', 'Dataset', 'Change'], [
                [f"#{m['id']}", ' '.join(f'{k}={v}' for k, v in m['params'].items()), m['dataset'], m['change']]
                for m in models['changed'][:SHOWN]])
            if len(models['changed']) > SHOWN:
                lines += ['', f"And {len(models['changed']) - SHOWN} more, in the JSON files."]
            lines += ['', f'To repeat one of them: `python benchmarks/random_models.py --seed {seed} --only ID`', '']

    if data['coverage']:
        lines += details('Coverage of each file', table(['File', 'Lines not covered'], [
            [f'`{name}`', len(file['missing_lines'])] for name, file in data['coverage']['files'].items()]))

    for error in data['errors']:
        lines += details('Output of ' + error.splitlines()[0], ['```', *error.splitlines()[1:], '```'])

    return '\n'.join(lines), passed


# Measurement

def read_tests(path):
    ''' Counts and failures of a JUnit file '''
    cases = list(ElementTree.parse(path).iter('testcase'))
    failures = [f"{case.get('classname')}::{case.get('name')}" for case in cases
                if case.find('failure') is not None or case.find('error') is not None]

    return {'total': len(cases), 'failed': len(failures), 'failures': failures,
            'skipped': sum(case.find('skipped') is not None for case in cases)}


def run_step(name, command, errors, env=None, accept=(0,)):
    ''' A step that fails is reported, and the others still run '''
    start = time.perf_counter()
    done = subprocess.run([str(part) for part in command], cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f'{name}: {time.perf_counter() - start:.0f} s', flush=True)

    if done.returncode not in accept:
        errors.append(f'{name}: exit code {done.returncode}\n' + '\n'.join(done.stdout.splitlines()[-30:]))
        print(done.stdout, flush=True)


def install_tag(tag, folder, errors):
    '''
    Environment with only the tag. The libraries are the ones of the current
    environment, through a .pth file: they are the same on both sides, and the
    package of the tag comes first in the path.
    '''
    venv.create(folder, with_pip=True)
    python = folder / ('Scripts' if os.name == 'nt' else 'bin') / 'python'
    run_step(f'install {tag}', [python, '-m', 'pip', 'install', '--quiet', '--no-deps',
                                f'lad @ git+{ROOT.as_uri()}@{tag}'], errors)

    site = Path(sysconfig.get_path('purelib', vars={'base': str(folder), 'platbase': str(folder)}))
    libraries = [path for path in sys.path if path.endswith(('site-packages', 'dist-packages'))]
    (site / 'libraries.pth').write_text('\n'.join(libraries) + '\n')

    return python


def measure(tag, out, n_models, seed, real=False):
    ''' Runs everything and returns the data of build_report '''
    files = {name: out / name for name in (
        'tests.xml', 'coverage.json', 'models-before.json', 'models-after.json',
        'benchmark-before.json', 'benchmark-after.json')}
    for path in files.values():
        path.unlink(missing_ok=True)  # an old result must not be taken as a new one

    errors = []
    env = {name: value for name, value in os.environ.items() if name != 'PYTHONPATH'}
    here = {**env, 'PYTHONPATH': str(ROOT)}  # the code of this folder, even if another one is installed

    def run_tests():
        # Exit code 1 means that a test failed, which is already in the file
        run_step('tests', [sys.executable, '-m', 'pytest', 'tests', '-q', '--cov=lad',
                           f"--junitxml={files['tests.xml']}", f"--cov-report=json:{files['coverage.json']}"],
                 errors, {**here, 'COVERAGE_FILE': str(out / '.coverage')}, accept=(0, 1))

    def run_script(name, script, moment, python, environment, *options):
        run_step(f'{name} {moment}', [python, ROOT / 'benchmarks' / script, *options,
                                      '--out', files[f'{name}-{moment}.json']], errors, environment)

    with tempfile.TemporaryDirectory() as folder:
        # Only the benchmark measures time, so the rest runs in parallel before it
        with ThreadPoolExecutor() as executor:
            installed = executor.submit(install_tag, tag, Path(folder) / 'env', errors)
            steps = [executor.submit(run_tests)]
            sides = ('before', installed.result(), env), ('after', sys.executable, here)
            steps += [executor.submit(run_script, 'models', 'random_models.py', *side,
                                      '--models', n_models, '--seed', seed) for side in sides]
            for step in steps:
                step.result()

        for side in sides:
            run_script('benchmark', 'run.py', *side, '--full', *(['--real'] if real else []))

    loaded = {name: json.loads(path.read_text()) if path.suffix == '.json' and path.exists() else None
              for name, path in files.items()}
    tests = files['tests.xml']

    for name in ('models', 'benchmark'):
        measured = loaded[f'{name}-before.json']
        if measured and parse_tag(f"v{measured['versions']['lad']}") != parse_tag(tag):
            errors.append(f"{name}: measured version {measured['versions']['lad']} instead of {tag}")

    return {'tests': read_tests(tests) if tests.exists() else None, 'coverage': loaded['coverage.json'],
            'models': (loaded['models-before.json'], loaded['models-after.json']),
            'benchmark': (loaded['benchmark-before.json'], loaded['benchmark-after.json']), 'errors': errors}


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline', metavar='TAG', help='tag to compare with, from v0.7.0 on (default: the last one)')
    parser.add_argument('--models', type=int, default=800, help='number of random models (default: 800)')
    parser.add_argument('--seed', type=int, default=0, help='seed of the random datasets (default: 0)')
    parser.add_argument('--real', action='store_true', help='add public datasets to the benchmark, with download')
    parser.add_argument('--out', type=Path, default=ROOT / 'report', help='folder of the report and its data')
    args = parser.parse_args()

    try:
        tags = git('tag', '--list').split()
        tag = args.baseline or last_tag(tags)
        if tag not in tags or parse_tag(tag) is None:
            raise ValueError(f'{tag!r} is not a version tag of this repository')
        expected = parse_expected(EXPECTED.read_text())
    except ValueError as error:
        sys.exit(f'Error: {error}')

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    current = f"{read_version((ROOT / 'lad' / '__init__.py').read_text())} ({git('describe', '--always', '--dirty', '--exclude', '*')})"

    text, passed = build_report(tag, current, measure(tag, out, args.models, args.seed, args.real), expected)
    (out / 'report.md').write_text(text, encoding='utf-8')
    print(f"\n{text}\n\nWritten to {out / 'report.md'}")

    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
