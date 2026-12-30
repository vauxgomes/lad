import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.datasets import load_iris, load_wine
from sklearn.model_selection import train_test_split

from lad.binarizer.cutpoint import CutpointBinarizer
from lad.featureselection.greedy import GreedySetCover
from lad.rulegenerator.eager import MaxPatterns
from lad.rulegenerator.lazy import LazyPatterns

GOLDEN = Path(__file__).parent / 'golden'
LOADERS = {'iris': load_iris, 'wine': load_wine}


def pytest_addoption(parser):
    parser.addoption('--update-golden', action='store_true',
                     help='rewrite tests/golden with the current results')


def split(name):
    X, y = LOADERS[name](return_X_y=True)
    return train_test_split(X, y, test_size=0.33, random_state=1)


@pytest.fixture(scope='session')
def iris():
    return split('iris')


@pytest.fixture
def golden(request):
    ''' Compares a result with the stored one, or stores it with --update-golden '''
    def check(name, result):
        path = GOLDEN / f'{name}.json'

        if request.config.getoption('--update-golden'):
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(result, indent=1) + '\n')

        expected = json.loads(path.read_text())

        assert result['predictions'] == expected['predictions']
        assert len(result['rules']) == len(expected['rules'])

        for rule, expected_rule in zip(result['rules'], expected['rules']):
            assert rule['label'] == expected_rule['label']
            assert rule['conditions'] == expected_rule['conditions']
            assert rule['scores'] == pytest.approx(expected_rule['scores'])

    return check


def get_rules(model):
    '''
    Rules of a classifier or rule generator, in its order. This is the only
    place in the tests that knows how the rules are stored.
    '''
    scores = ('weight', 'purity', 'confidence', 'support', 'lift')

    return [SimpleNamespace(
        label=rule.label,
        conditions=sorted((c.attribute, c.operator, c.value) for c in rule.conditions),
        scores={name: float(getattr(rule, name)) for name in scores if getattr(rule, name) is not None})
        for rule in model.rules_]


def covers(conditions, X):
    X = np.asarray(X, dtype=float)
    mask = np.ones(len(X), bool)

    for att, operator, value in conditions:
        mask &= X[:, att] <= value if operator == '<=' else X[:, att] > value

    return mask


def build(X, y, mode='eager', purity=0.95, criterion='purity', **boosting):
    ''' Runs the pipeline up to a fitted rule generator, without LADClassifier '''
    X, y = np.asarray(X, dtype=float), np.asarray(y)

    binarizer, selector = CutpointBinarizer(), GreedySetCover()
    Xbin = selector.fit_transform(binarizer.fit_transform(X, y), y)

    if mode == 'eager':
        model = MaxPatterns(binarizer, selector, purity, criterion, **boosting)
    else:
        model = LazyPatterns(binarizer, selector, **boosting)

    model.fit(Xbin, y)
    return model
