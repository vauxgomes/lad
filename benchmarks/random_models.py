'''
Trains models on random datasets and stores their rules and predictions, to
check whether two versions of the code give the same results.

    python benchmarks/random_models.py --out models.json
    python benchmarks/random_models.py --only 37        # repeats a single model
'''

import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import sklearn

import lad
from lad import LADClassifier
from rules import read_rules

JOBS = 2  # the report runs two versions at the same time


def random_dataset(rng):
    ''' Training set, its labels and a test set with instances never seen '''
    rows, attributes, classes = rng.integers(20, 81), rng.integers(1, 5), rng.integers(2, 5)

    X = rng.normal(size=(rows + 30, attributes))
    if rng.random() < 0.5:
        X = np.round(2*X)  # repeated values and instances

    # Half of the datasets have something to learn, with some noise
    y = rng.integers(classes, size=len(X))
    if rng.random() < 0.5:
        total = X.sum(axis=1)
        learnable = np.searchsorted(np.quantile(total, np.arange(1, classes)/classes), total)
        y = np.where(rng.random(len(X)) < 0.1, y, learnable)

    y[:2] = 0, 1  # never a single class

    if rng.random() < 0.5:
        y = np.array(['a', 'b', 'c', 'd'])[y]

    return X[:rows], y[:rows], X[rows:]


def random_params(rng, i):
    ''' Alternates the modes. Options newer than 0.8.0 are only given when they are not the default '''
    params = {'mode': ('eager', 'lazy')[i % 2],
              'purity': float(rng.choice([0.7, 0.8, 0.9, 0.95, 1.0])),
              'tolerance': float(rng.choice([0.0, 0.0, 0.1, 0.5]))}

    if i % 8 in (4, 5):
        params['weighting'] = 'boosting'
    if i % 8 == 6:
        params['criterion'] = str(rng.choice(['coverage', 'discrepancy']))

    return params


def as_json(value):
    ''' NumPy scalar or array as Python values '''
    return np.asarray(value).tolist()


def run_model(seed, i):
    ''' Each model has its own generator, so it can be repeated alone '''
    rng = np.random.default_rng([seed, i])
    X, y, X_test = random_dataset(rng)
    params = random_params(rng, i)
    model = {'id': i, 'params': params,
             'dataset': f'{X.shape[0]} rows, {X.shape[1]} attributes, {len(np.unique(y))} classes'}

    unsupported = sorted(set(params) - set(LADClassifier().get_params()))
    if unsupported:
        return {**model, 'unsupported': unsupported}

    try:
        clf = LADClassifier(**params).fit(X, y)
        predictions = as_json(clf.predict(X_test))
        rules = [{'label': as_json(label),
                  'conditions': sorted([as_json(attribute), operator, as_json(value)]
                                       for attribute, operator, value in conditions),
                  'scores': {name: as_json(score) for name, score in scores.items()}}
                 for label, conditions, scores in read_rules(clf)]
    except Exception as error:  # one broken model must not hide the others
        return {**model, 'error': f'{type(error).__name__}: {error}'}

    # The order in which the rules are stored is not a result
    rules.sort(key=lambda rule: (rule['label'], rule['conditions']))

    return {**model, 'predictions': predictions, 'rules': rules}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', type=int, default=800)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--only', type=int, metavar='ID', help='run and print a single model')
    parser.add_argument('--out', type=Path, help='store the results as JSON')
    args = parser.parse_args()

    if args.only is not None:
        return print(json.dumps(run_model(args.seed, args.only), indent=1))

    with ProcessPoolExecutor(JOBS) as executor:
        results = list(executor.map(partial(run_model, args.seed), range(args.models), chunksize=50))

    print(f"{len(results)} models, {sum('error' in r for r in results)} with errors, "
          f"{sum('unsupported' in r for r in results)} not supported by version {lad.__version__}")

    if args.out:
        versions = {'lad': lad.__version__, 'python': platform.python_version(),
                    'numpy': np.__version__, 'sklearn': sklearn.__version__}
        args.out.write_text(json.dumps({'versions': versions, 'seed': args.seed, 'results': results}) + '\n')


if __name__ == '__main__':
    main()
