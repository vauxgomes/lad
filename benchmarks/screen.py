'''
Compares a candidate, a prototype in candidates/, with the current classifier.
The parameters of both are chosen inside the training set of each fold.

    python benchmarks/screen.py --candidate NAME --quick     # only to find errors
    python benchmarks/screen.py --candidate NAME
    python benchmarks/screen.py --candidate NAME --select balanced
'''

import argparse
import hashlib
import importlib
import json
import os
import platform
import sys
import time
import warnings
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.stats import wilcoxon
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, fbeta_score, log_loss,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import StratifiedKFold

import lad
from real_data import RESERVED, load_real
from run import DATASETS, SPLITS

REPETITIONS = 5
JOBS = 6
MAX_GRID = 24
QUICK = ['iris', 'wine', 'moons', 'unbalanced']
RESULTS = Path(__file__).resolve().parent.parent/'.results'/'screen'

SELECT = {'accuracy': accuracy_score, 'balanced': balanced_accuracy_score}

# What the size route measures in each mode
SIZE = {'eager': 'rules', 'lazy': 'conditions'}

DECISIVE = ['accuracy', 'balanced_accuracy', 'f1_macro', 'rules', 'conditions']
INFORMATIVE = ['mcc', 'log_loss', 'auc', 'f2_rare', 'fit_time', 'predict_time']

Variant = namedtuple('Variant', 'baseline grid build')


def load_candidate(name):
    ''' {name: Variant}, from VARIANTS or, when there is only one, from BASELINE, GRID and build '''
    module = importlib.import_module(f'candidates.{name}')
    variants = getattr(module, 'VARIANTS', None) or {name: (module.BASELINE, module.GRID, module.build)}
    variants = {key: Variant(*variant) for key, variant in variants.items()}

    for key, variant in variants.items():
        if variant.baseline not in SIZE:
            raise ValueError(f'{key}: the baseline must be one of {list(SIZE)}, got {variant.baseline!r}')
        if not 1 <= len(variant.grid) <= MAX_GRID:
            raise ValueError(f'{key}: the grid must have 1 to {MAX_GRID} combinations, got {len(variant.grid)}')

    return variants


def rare_class(y):
    ''' Code of the smallest class, when it has at most half of the instances of the largest one '''
    counts = np.bincount(y)
    return int(counts.argmin()) if 2*counts.min() <= counts.max() else None


def get_scores(y, predictions, probabilities, rare):
    ''' Every metric that depends only on the predictions, with the classes as codes from 0 '''
    labels = np.arange(np.shape(probabilities)[1])
    scores = np.asarray(probabilities)

    return {
        'accuracy': float(accuracy_score(y, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(y, predictions)),
        'f1_macro': float(f1_score(y, predictions, labels=labels, average='macro', zero_division=0)),
        'mcc': float(matthews_corrcoef(y, predictions)),
        'log_loss': float(log_loss(y, scores, labels=labels)),
        'auc': float(roc_auc_score(y, scores[:, 1] if len(labels) == 2 else scores, multi_class='ovr',
                                   labels=labels)),
        'f2_rare': None if rare is None else float(
            fbeta_score(y, predictions, beta=2, labels=[rare], average='macro', zero_division=0)),
    }


def choose(variant, X, y, select):
    ''' Best combination of the grid in a cross-validation of the training set; the first one wins a tie '''
    scores = [[] for _ in variant.grid]

    with warnings.catch_warnings():
        # A class with 5 instances has only 4 in the training set
        warnings.filterwarnings('ignore', message='The least populated class')
        warnings.filterwarnings('ignore', message='y_pred contains classes not in y_true')

        for train, test in StratifiedKFold(SPLITS, shuffle=True, random_state=0).split(X, y):
            for params, values in zip(variant.grid, scores):
                clf = variant.build(**params).fit(X[train], y[train])
                values.append(SELECT[select](y[test], clf.predict(X[test])))

    # Rounded because equal averages may differ in the last digit
    return variant.grid[int(np.argmax(np.round(np.mean(scores, axis=1), 12)))]


def evaluate(variant, X, y, seed, select):
    ''' One repetition of the outer folds, the same ones of run.py '''
    classes, codes = np.unique(y, return_inverse=True)
    folds = []

    for train, test in StratifiedKFold(SPLITS, shuffle=True, random_state=seed).split(X, y):
        params = choose(variant, X[train], y[train], select)

        start = time.perf_counter()
        clf = variant.build(**params).fit(X[train], y[train])
        fitted = time.perf_counter()
        predictions = np.searchsorted(classes, clf.predict(X[test]))
        predicted = time.perf_counter()

        # Before predict_proba, because the lazy mode adds rules when it predicts. A model without rules,
        # such as a k-NN used for comparison, has no size
        rules = getattr(clf, 'rules_', None)
        sizes = None if rules is None else [len(rule.conditions) for rule in rules]
        probabilities = clf.predict_proba(X[test])

        folds.append({
            'seed': seed,
            'params': params,
            'test': test.tolist(),
            'predictions': predictions.tolist(),
            'probabilities': probabilities.tolist(),
            **get_scores(codes[test], predictions, probabilities, rare_class(codes)),
            'rules': None if sizes is None else len(sizes),
            'conditions': None if sizes is None else float(np.mean(sizes)) if sizes else 0.0,
            'fit_time': fitted - start,
            'predict_time': predicted - fitted,
        })

    return folds


def run_job(candidate, name, X, y, seed, select):
    ''' Runs in another process, which imports the candidate again '''
    return evaluate(load_candidate(candidate)[name], X, y, seed, select)


def measure(candidate, name, data, repetitions, select, jobs):
    ''' {dataset: {classes, target, rare, folds}} '''
    folds = {}

    with ProcessPoolExecutor(jobs) as executor:
        # The largest datasets first, so that none is left alone at the end
        order = sorted(data, key=lambda dataset: -data[dataset][0].size)
        futures = {executor.submit(run_job, candidate, name, *data[dataset], seed, select): (dataset, seed)
                   for dataset in order for seed in range(repetitions)}

        for done, future in enumerate(as_completed(futures), 1):
            folds[futures[future]] = future.result()
            print(f'\r{name}: {done}/{len(futures)}', end='', file=sys.stderr, flush=True)
        print(file=sys.stderr)

    results = {}
    for dataset, (_, y) in data.items():
        classes, codes = np.unique(y, return_inverse=True)
        results[dataset] = {'classes': classes.tolist(), 'target': codes.tolist(), 'rare': rare_class(codes),
                            'folds': [fold for seed in range(repetitions) for fold in folds[dataset, seed]]}

    return results


def hash_lad():
    folder, digest = Path(lad.__file__).parent, hashlib.sha256()

    for path in sorted(folder.rglob('*.py')):
        digest.update(str(path.relative_to(folder)).encode() + b'\0' + path.read_bytes() + b'\0')

    return digest.hexdigest()


def get_result(candidate, name, data, repetitions, select, profile, folder, jobs, reuse=False):
    ''' Measures a variant and saves it. With reuse, a saved result measured in the same way is enough '''
    variant = load_candidate(candidate)[name]
    key = {'lad': hash_lad(), 'python': platform.python_version(), 'numpy': np.__version__,
           'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'grid': variant.grid, 'select': select,
           'repetitions': repetitions, 'datasets': list(data)}

    names = [candidate] if name == candidate else [candidate, name]
    path = folder/('-'.join([*names, select, profile]) + '.json')

    if reuse and path.exists():
        saved = json.loads(path.read_text())
        if saved['key'] == key:
            return saved

    result = {'candidate': candidate, 'variant': name, 'baseline': variant.baseline, 'key': key,
              'results': measure(candidate, name, data, repetitions, select, jobs)}
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result) + '\n')

    return result


def values(result, metric):
    ''' {dataset: value of each fold}; NaN where the metric does not apply '''
    return {dataset: np.array([fold[metric] for fold in r['folds']], dtype=float)
            for dataset, r in result['results'].items()}


def averages(result):
    ''' {metric: average of each dataset} '''
    return {metric: np.array([folds.mean() for folds in values(result, metric).values()])
            for metric in DECISIVE + INFORMATIVE}


def get_p_value(change):
    ''' One-sided paired Wilcoxon test: is the change positive? '''
    change = np.round(change, 12)
    return float(wilcoxon(change, alternative='greater').pvalue) if change.any() else 1.0


def judge(before, after, size):
    '''
    Checks the three routes, with the average of each dataset as the unit.
    Returns {route: (approved, details)}
    '''
    change = {metric: np.round(np.mean(after[metric] - before[metric]), 12)
              for metric in ('accuracy', 'balanced_accuracy', 'f1_macro')}
    p = {metric: get_p_value(after[metric] - before[metric]) for metric in ('accuracy', 'balanced_accuracy')}

    # Without any rule in the reference, there is nothing to reduce
    reduction = np.round(np.median(1 - np.divide(after[size], before[size], out=np.ones(len(before[size])),
                                                 where=before[size] != 0)), 12)

    accuracy, balanced, f1 = (f'{name} {change[metric]*100:+.2f}' for name, metric in
                              (('accuracy', 'accuracy'), ('balanced', 'balanced_accuracy'), ('F1', 'f1_macro')))

    return {
        'accuracy': (bool(change['accuracy'] > 0 and p['accuracy'] < 0.1 and change['balanced_accuracy'] >= -0.003),
                     f"{accuracy} (p = {p['accuracy']:.3f}), {balanced}"),
        'size': (bool(reduction >= 0.2 and change['accuracy'] >= -0.003 and change['balanced_accuracy'] >= -0.003),
                 f'{reduction:.0%} fewer {size} (median), {accuracy}, {balanced}'),
        'rare class': (bool(change['balanced_accuracy'] > 0 and p['balanced_accuracy'] < 0.1
                            and change['accuracy'] >= -0.01 and change['f1_macro'] >= 0),
                       f"{balanced} (p = {p['balanced_accuracy']:.3f}), {accuracy}, {f1}"),
    }


def count(change):
    ''' How many got better and worse '''
    change = np.round(change, 12)
    return f'{(change > 0).sum()} / {(change < 0).sum()}'


def print_comparison(reference, result):
    ''' Markdown tables, with "reference → candidate" in each cell '''
    names = list(result['results'])
    before, after = averages(reference), averages(result)
    folds = {metric: (values(reference, metric), values(result, metric)) for metric in DECISIVE[:3]}

    print(f"\n## {result['variant']} against {reference['variant']}, chosen by {result['key']['select']}\n")
    print('| Dataset | Accuracy | Better / worse | Balanced | Better / worse | F1 macro | Better / worse '
          '| Rules | Conditions per rule | F2 of the rare class |')
    print('|' + ' -- |'*10)

    def cell(metric, i, scale, digits):
        pair = before[metric][i]*scale, after[metric][i]*scale
        return '' if np.isnan(pair).all() else ' → '.join('–' if np.isnan(v) else f'{v:.{digits}f}' for v in pair)

    for i, name in enumerate(names):
        cells = [name]
        for metric, (a, b) in folds.items():
            cells += [cell(metric, i, 100, 1), count(b[name] - a[name])]
        cells += [cell('rules', i, 1, 1), cell('conditions', i, 1, 2), cell('f2_rare', i, 100, 1)]
        print('| ' + ' | '.join(cells) + ' |')

    print('\n| Metric | Reference | Candidate | Change | Datasets better / worse | Folds better / worse |')
    print('|' + ' -- |'*6)

    for metric in DECISIVE + INFORMATIVE:
        a, b = before[metric], after[metric]
        kept = ~np.isnan(a) & ~np.isnan(b)
        if not kept.any():
            continue

        # In these, lower is better
        sign = -1 if metric in ('rules', 'conditions', 'log_loss', 'fit_time', 'predict_time') else 1
        x, y = values(reference, metric), values(result, metric)
        changes = np.concatenate([y[name] - x[name] for name, keep in zip(names, kept) if keep])
        print(f'| {metric} | {a[kept].mean():.4f} | {b[kept].mean():.4f} | {(b - a)[kept].mean():+.4f} '
              f'| {count(sign*(b - a)[kept])} | {count(sign*changes)} |')

    print('\nParameters chosen, in number of folds:')
    chosen = {}
    for r in result['results'].values():
        for fold in r['folds']:
            text = ' '.join(f'{k}={v}' for k, v in fold['params'].items()) or 'none'
            chosen[text] = chosen.get(text, 0) + 1
    print(', '.join(f'{text}: {n}' for text, n in sorted(chosen.items(), key=lambda item: -item[1])))

    size = SIZE[result['baseline']]
    print()
    for route, (approved, details) in judge(before, after, size).items():
        print(f"- Route {route}: {'PASSES' if approved else 'fails'}. {details}")

    if 'monk2' in names and len(names) > 1:
        kept = np.array(names) != 'monk2'
        routes = judge(*({metric: v[kept] for metric, v in scores.items()} for scores in (before, after)), size)
        print('\nWithout monk2, only for information: '
              + '; '.join(f"{route} {'passes' if approved else 'fails'} ({details})"
                          for route, (approved, details) in routes.items()))


def choose_datasets(names=None, quick=False, reserved=False):
    ''' Names of the datasets, repetitions and name of the profile '''
    refused = [name for name in names or [] if name in RESERVED]
    if refused and not reserved:
        raise SystemExit(f"Reserved for the confirmation, only with --reserved: {', '.join(refused)}")

    available = list(RESERVED) if reserved else list(DATASETS)
    unknown = [name for name in names or [] if name not in available]
    if unknown:
        raise SystemExit(f"Unknown dataset: {', '.join(unknown)}. Options: {', '.join(available)}")
    if quick and reserved:
        raise SystemExit('--quick and --reserved cannot be used together')

    profile = '-'.join(['reserved']*reserved + ['quick']*quick + ['partial']*bool(names)) or 'full'
    return names or (QUICK if quick else available), 1 if quick else REPETITIONS, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--candidate', required=True, metavar='NAME', help='file in candidates/, without .py')
    parser.add_argument('--select', choices=SELECT, default='accuracy',
                        help='what chooses the parameters inside the training set')
    parser.add_argument('--quick', action='store_true', help='one repetition of a few datasets, only to find errors')
    parser.add_argument('--dataset', nargs='+', metavar='NAME', help='only these datasets')
    parser.add_argument('--reserved', action='store_true',
                        help='the reserved datasets, only for the final confirmation')
    parser.add_argument('--jobs', type=int, default=JOBS)
    parser.add_argument('--folder', type=Path, default=RESULTS, help='where the results are saved')
    args = parser.parse_args()

    names, repetitions, profile = choose_datasets(args.dataset, args.quick, args.reserved)
    variants = load_candidate(args.candidate)
    data = {name: load_real(name) if name in RESERVED else DATASETS[name][0]() for name in names}

    # One thread for each process, which inherits this
    for library in ('OMP', 'OPENBLAS', 'MKL'):
        os.environ[f'{library}_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'

    common = data, repetitions, args.select, profile, args.folder, args.jobs

    for name, variant in variants.items():
        reference = get_result(variant.baseline, variant.baseline, *common, reuse=True)
        result = reference if args.candidate == variant.baseline else get_result(args.candidate, name, *common)
        print_comparison(reference, result)

    if profile != 'full':
        print('\nThis is not the full set of datasets: it does not decide anything')


if __name__ == '__main__':
    main()
