'''
Compares classifiers on the same cross-validation folds.

    python benchmarks/run.py --out before.json
    python benchmarks/run.py --mode eager --param purity=0.8,0.95
    python benchmarks/run.py --compare before.json after.json
'''

import argparse
import itertools
import json
import platform
import time
from ast import literal_eval
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import (load_breast_cancer, load_digits, load_iris, load_wine, make_blobs, make_circles,
                              make_classification, make_moons)
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

import lad
from lad import LADClassifier
from real_data import NAMES as REAL, load_real
from rules import read_rules

MODES = ['eager', 'lazy']
SPLITS = 5
JOBS = 4


def load_cancer():
    ''' First 10 attributes (the averages) of the breast cancer dataset '''
    X, y = load_breast_cancer(return_X_y=True)
    return X[:, :10], y


def load_monk(problem):
    ''' Monk's problems: every combination of attributes, with 5% of the labels flipped '''
    sizes = (3, 3, 2, 3, 4, 2)
    X = np.array(np.meshgrid(*[range(1, size + 1) for size in sizes])).reshape(len(sizes), -1).T.astype(float)

    if problem == 1:
        y = (X[:, 0] == X[:, 1]) | (X[:, 4] == 1)
    elif problem == 2:
        y = (X == 1).sum(axis=1) == 2
    else:
        y = ((X[:, 4] == 3) & (X[:, 3] == 1)) | ((X[:, 4] != 4) & (X[:, 1] != 3))

    y = y.astype(int)
    y[np.random.RandomState(0).rand(len(y)) < 0.05] ^= 1
    return X, y


# Name: (loader, repetitions of the cross-validation in the default profile).
# The ones with 0 are only in the full profile, or when given by name
DATASETS = {
    'iris': (lambda: load_iris(return_X_y=True), 5),
    'wine': (lambda: load_wine(return_X_y=True), 5),
    'cancer10': (load_cancer, 1),
    'monk1': (lambda: load_monk(1), 1),
    'monk2': (lambda: load_monk(2), 0),
    'monk3': (lambda: load_monk(3), 0),
    'cancer30': (lambda: load_breast_cancer(return_X_y=True), 0),
    'digits3': (lambda: load_digits(n_class=3, return_X_y=True), 0),
    'digits5': (lambda: load_digits(n_class=5, return_X_y=True), 0),
    'moons': (lambda: make_moons(300, noise=0.25, random_state=0), 0),
    'circles': (lambda: make_circles(300, noise=0.15, factor=0.5, random_state=0), 0),
    'blobs5': (lambda: make_blobs(300, n_features=4, centers=5, cluster_std=3, random_state=0), 0),
    'mixed4': (lambda: make_classification(400, 12, n_informative=5, n_redundant=3, n_classes=4, flip_y=0.05,
                                           random_state=0), 0),
    'unbalanced': (lambda: make_classification(400, 8, n_informative=4, weights=[0.9], flip_y=0.02,
                                               random_state=0), 0),
}

DATASETS |= {name: (partial(load_real, name), 0) for name in REAL}


def rule_sizes(clf):
    ''' Number of conditions of each rule; a tree has one rule per leaf '''
    if isinstance(clf, LADClassifier):
        return [len(conditions) for _, conditions, _ in read_rules(clf)]

    if isinstance(clf, DecisionTreeClassifier):
        tree, sizes, stack = clf.tree_, [], [(0, 0)]
        while stack:
            node, depth = stack.pop()
            if tree.children_left[node] == -1:
                sizes.append(depth)
            else:
                stack += [(tree.children_left[node], depth + 1), (tree.children_right[node], depth + 1)]
        return sizes

    return []


def evaluate(clf, X, y, repetitions):
    folds = []

    for seed in range(repetitions):
        for train, test in StratifiedKFold(SPLITS, shuffle=True, random_state=seed).split(X, y):
            start = time.perf_counter()
            clf.fit(X[train], y[train])
            fitted = time.perf_counter()
            predictions = clf.predict(X[test])
            predicted = time.perf_counter()

            sizes = rule_sizes(clf)
            folds.append({
                'accuracy': float(np.mean(predictions == y[test])),
                'balanced_accuracy': float(balanced_accuracy_score(y[test], predictions)),
                'log_loss': float(log_loss(y[test], clf.predict_proba(X[test]), labels=clf.classes_)),
                'rules': len(sizes),
                'conditions': float(np.mean(sizes)) if sizes else 0.0,
                'fit_time': fitted - start,
                'predict_time': predicted - fitted,
            })

    return folds


def run_dataset(name, modes, variants, full):
    ''' Runs in its own process, one per dataset '''
    loader, repetitions = DATASETS[name]
    X, y = loader()

    models = [(mode, params, LADClassifier(mode=mode, **params)) for mode in modes for params in variants]
    models += [('tree', {}, DecisionTreeClassifier(random_state=0)), ('dummy', {}, DummyClassifier())]

    return [{'dataset': name, 'model': model, 'params': params,
             'folds': evaluate(clf, X, y, 5 if full else max(repetitions, 1))}
            for model, params, clf in models]


def label(result):
    params = ' '.join(f'{k}={v}' for k, v in result['params'].items())
    return f"{result['model']} {params}".strip()


def values(result, metric):
    # Older files do not have every metric
    return np.array([fold.get(metric, np.nan) for fold in result['folds']])


def print_results(results):
    print(f"{'dataset':<33}{'model':<32}{'accuracy':>15}{'balanced':>10}{'log-loss':>10}{'rules':>8}{'cond.':>7}{'fit':>10}{'predict':>10}{'folds':>7}")

    for r in results:
        accuracy = values(r, 'accuracy')
        print(f"{r['dataset']:<33}{label(r):<32}{accuracy.mean():>8.1%} ±{accuracy.std():>5.1%}{values(r, 'balanced_accuracy').mean():>10.1%}{values(r, 'log_loss').mean():>10.2f}"
              f"{values(r, 'rules').mean():>8.1f}{values(r, 'conditions').mean():>7.2f}"
              f"{values(r, 'fit_time').mean()*1e3:>8.1f}ms{values(r, 'predict_time').mean()*1e3:>8.1f}ms{len(accuracy):>7}")


def print_comparison(pairs):
    ''' Each pair holds two results measured on the same folds '''
    print(f"{'dataset':<33}{'before -> after':<46}{'accuracy':>9}{'better':>8}{'worse':>7}{'tie':>5}"
          f"{'balanced':>10}{'log-loss':>10}{'rules':>8}{'cond.':>7}{'fit':>8}{'predict':>9}")

    for before, after in pairs:
        if len(before['folds']) != len(after['folds']):
            raise SystemExit(f"{before['dataset']} {label(before)}: different number of folds")

        difference = values(after, 'accuracy') - values(before, 'accuracy')
        change = {m: values(after, m).mean() - values(before, m).mean()
                  for m in ('balanced_accuracy', 'log_loss', 'rules', 'conditions')}
        speed = {m: values(before, m).sum()/values(after, m).sum() for m in ('fit_time', 'predict_time')}
        names = label(after) if label(before) == label(after) else f'{label(before)} -> {label(after)}'

        print(f"{before['dataset']:<33}{names:<46}{difference.mean():>+9.1%}{(difference > 0).sum():>8}"
              f"{(difference < 0).sum():>7}{(difference == 0).sum():>5}{change['balanced_accuracy']:>+10.1%}{change['log_loss']:>+10.2f}{change['rules']:>+8.1f}"
              f"{change['conditions']:>+7.2f}{speed['fit_time']:>7.1f}x{speed['predict_time']:>8.1f}x")


def compare_files(before, after):
    before, after = (json.loads(Path(path).read_text())['results'] for path in (before, after))
    found = {(r['dataset'], label(r)): r for r in after}
    pairs = [(r, found[r['dataset'], label(r)]) for r in before if (r['dataset'], label(r)) in found]

    if not pairs:
        raise SystemExit('The files have no result in common')

    print_comparison(pairs)

    if len(pairs) < max(len(before), len(after)):
        print('\nResults present in only one of the files were ignored')


def compare_variants(results, variants):
    ''' Compares every variant with the first one, for the same dataset and mode '''
    pairs = []

    for r in results:
        if r['model'] in MODES and r['params'] != variants[0]:
            base = next(b for b in results if (b['dataset'], b['model'], b['params'])
                        == (r['dataset'], r['model'], variants[0]))
            pairs.append((base, r))

    if pairs:
        print()
        print_comparison(pairs)


def parse_value(text):
    try:
        return literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def parse_variants(params):
    ''' ['a=1,2', 'b=x'] -> [{'a': 1, 'b': 'x'}, {'a': 2, 'b': 'x'}] '''
    names, options = [], []

    for param in params:
        name, separator, text = param.partition('=')
        if not separator or name not in LADClassifier().get_params() or name == 'mode':
            raise SystemExit(f'Invalid parameter: {param}')
        names.append(name)
        options.append([parse_value(v) for v in text.split(',')])

    return [dict(zip(names, combination)) for combination in itertools.product(*options)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', nargs='+', choices=DATASETS, metavar='NAME',
                        help=f"default: iris, wine, cancer10 and monk1. Options: {', '.join(DATASETS)}")
    parser.add_argument('--mode', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--param', action='append', default=[], metavar='NAME=V1,V2',
                        help='LADClassifier parameter; several values are compared with the first')
    parser.add_argument('--full', action='store_true', help='every dataset that needs no download, with 5 repetitions')
    parser.add_argument('--real', action='store_true', help='add the datasets downloaded from OpenML')
    parser.add_argument('--out', type=Path, help='store the result of each fold as JSON')
    parser.add_argument('--compare', nargs=2, metavar=('BEFORE', 'AFTER'))
    args = parser.parse_args()

    if args.compare:
        return compare_files(*args.compare)

    variants = parse_variants(args.param)
    names = args.dataset or [name for name, (_, repetitions) in DATASETS.items()
                             if (args.real if name in REAL else args.full or repetitions)]

    with ProcessPoolExecutor(min(JOBS, len(names))) as executor:
        futures = [executor.submit(run_dataset, name, args.mode, variants, args.full) for name in names]
        results = [result for future in futures for result in future.result()]

    print_results(results)
    compare_variants(results, variants)

    if args.out:
        versions = {'lad': lad.__version__, 'python': platform.python_version(),
                    'numpy': np.__version__, 'sklearn': sklearn.__version__}
        args.out.write_text(json.dumps({'versions': versions, 'results': results}, indent=1) + '\n')


if __name__ == '__main__':
    main()
