import json

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

import screen
from real_data import NAMES, RESERVED
from run import DATASETS
from screen import (DECISIVE, INFORMATIVE, Variant, averages, choose, choose_datasets, evaluate, get_result,
                    get_scores, judge, load_candidate, print_comparison, rare_class)

DATASETS_USED = ['iris', 'unbalanced']


@pytest.fixture(scope='module')
def eager(tmp_path_factory):
    ''' Result of the reference in two datasets, one of them with a rare class, as read from the file '''
    folder = tmp_path_factory.mktemp('screen')
    data = {name: DATASETS[name][0]() for name in DATASETS_USED}
    data['unbalanced'] = tuple(values[:200] for values in data['unbalanced'])
    get_result('eager', 'eager', data, 1, 'accuracy', 'test', folder, jobs=2)

    return json.loads((folder/'eager-accuracy-test.json').read_text()), data, folder


# Contract of the candidates

@pytest.mark.parametrize('name', ['eager', 'lazy'])
def test_references_follow_the_contract(name):
    (variant,) = load_candidate(name).values()

    assert variant.baseline == name
    assert all(variant.build(**params).get_params()['mode'] == name for params in variant.grid)


@pytest.mark.parametrize('baseline, size', [('eager', 0), ('eager', 25), ('tree', 1)])
def test_invalid_candidates_are_refused(monkeypatch, baseline, size):
    module = type('Module', (), {'BASELINE': baseline, 'GRID': [{}]*size, 'build': None})
    monkeypatch.setattr(screen.importlib, 'import_module', lambda name: module)

    with pytest.raises(ValueError):
        load_candidate('any')


def test_a_file_may_have_variants(monkeypatch):
    module = type('Module', (), {'VARIANTS': {'a': ('eager', [{}], None), 'b': ('lazy', [{}, {}], None)}})
    monkeypatch.setattr(screen.importlib, 'import_module', lambda name: module)

    assert {name: variant.baseline for name, variant in load_candidate('any').items()} == {'a': 'eager', 'b': 'lazy'}


# Measurement

def test_metrics_calculated_again_from_the_saved_predictions_are_the_same(eager):
    result, _, _ = eager

    for name, r in result['results'].items():
        target = np.array(r['target'])
        assert (r['rare'] is None) == (name == 'iris')

        for fold in r['folds']:
            again = get_scores(target[fold['test']], fold['predictions'], fold['probabilities'], r['rare'])
            assert again == {metric: fold[metric] for metric in again}


def test_folds_cover_each_instance_once(eager):
    for r in eager[0]['results'].values():
        assert sorted(i for fold in r['folds'] for i in fold['test']) == list(range(len(r['target'])))


def test_reference_is_reused_only_while_nothing_changes(eager, monkeypatch):
    result, data, folder = eager
    arguments = ('eager', 'eager', data, 1, 'accuracy', 'test', folder, 1)
    measured = []
    monkeypatch.setattr(screen, 'measure', lambda *args: measured.append(args) or result['results'])

    assert get_result(*arguments, reuse=True) == result
    assert not measured

    monkeypatch.setattr(screen, 'hash_lad', lambda: 'another')
    get_result(*arguments, reuse=True)
    assert len(measured) == 1


class Recorder(ClassifierMixin, BaseEstimator):
    ''' Always answers the first class, and keeps the instances it receives: the first attribute is their number '''
    calls = []

    def __init__(self, option=0):
        self.option = option

    def fit(self, X, y):
        self.calls.append(('fit', set(X[:, 0])))
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        self.calls.append(('predict', set(X[:, 0])))
        return np.repeat(self.classes_[0], len(X))

    def predict_proba(self, X):
        return np.tile(np.eye(len(self.classes_))[0], (len(X), 1))


def test_parameters_are_chosen_without_the_test_fold():
    X, y = np.arange(60.0).reshape(-1, 1), np.repeat(['a', 'b'], 30)
    Recorder.calls.clear()
    folds = evaluate(Variant('eager', [{'option': 0}, {'option': 1}], Recorder), X, y, 0, 'accuracy')

    # For each outer fold: 5 inner ones for each of the 2 options, and the final fit, each with its predict
    size = 2*5*2 + 2
    assert len(Recorder.calls) == 5*size

    for i, fold in enumerate(folds):
        *inner, fit, predict = Recorder.calls[i*size:(i + 1)*size]
        test = set(map(float, fold['test']))

        assert not any(test & seen for _, seen in inner)
        assert fit == ('fit', set(X[:, 0]) - test)
        assert predict == ('predict', test)

    # Without rules_ there is no size, and in a tie the first option stays
    assert all(fold['rules'] is None and fold['params'] == {'option': 0} for fold in folds)


class Constant(Recorder):
    ''' Answers the class given '''

    def predict(self, X):
        return np.repeat(self.option, len(X))


def test_parameters_are_chosen_by_the_metric_asked():
    # The class 0 has more instances, but 0 and 1 have the same balanced accuracy, and the first option wins the tie
    X, y = np.zeros((50, 1)), np.repeat([0, 1], [40, 10])
    variant = Variant('eager', [{'option': 1}, {'option': 0}], Constant)

    assert choose(variant, X, y, 'accuracy') == {'option': 0}
    assert choose(variant, X, y, 'balanced') == {'option': 1}


def test_rare_class_has_at_most_half_of_the_largest():
    assert rare_class(np.repeat([0, 1], [20, 10])) == 1
    assert rare_class(np.repeat([0, 1], [20, 11])) is None
    assert rare_class(np.repeat([0, 1, 2], [5, 20, 15])) == 0


def test_class_never_predicted_counts_as_zero():
    scores = get_scores([0, 0, 0, 1], [0, 0, 0, 0], [[1, 0]]*4, 1)

    assert scores['f2_rare'] == 0
    assert scores['f1_macro'] == pytest.approx((6/7)/2)


# Decision

def test_candidate_equal_to_the_reference_changes_nothing_and_is_not_approved(eager, capsys):
    result, data, folder = eager
    again = get_result('eager', 'eager', data, 1, 'accuracy', 'again', folder, jobs=2)
    before, after = averages(result), averages(again)

    for metric in DECISIVE + INFORMATIVE:
        if not metric.endswith('_time'):
            np.testing.assert_array_equal(before[metric], after[metric])

    assert not any(approved for approved, _ in judge(before, after, 'rules').values())

    print_comparison(result, again)
    assert 'PASSES' not in capsys.readouterr().out


def approved(size='rules', **change):
    ''' Routes that approve a change in the average of 10 datasets, given in points, or as a fraction for the size '''
    metrics = ('accuracy', 'balanced_accuracy', 'f1_macro')
    before = {metric: np.full(10, 0.8) for metric in metrics} | {'rules': np.full(10, 20.0), 'conditions': np.full(10, 4.0)}
    after = {metric: before[metric] + np.array(change.get(metric, 0))/100 for metric in metrics}
    after |= {metric: before[metric]*(1 - np.array(change.get(metric, 0))) for metric in ('rules', 'conditions')}

    return {route for route, (passed, _) in judge(before, after, size).items() if passed}


HALF = [1, -1]*5  # goes up and down, so the average is zero


@pytest.mark.parametrize('change, routes', [
    ({'accuracy': 1}, {'accuracy'}),
    ({'accuracy': 1, 'balanced_accuracy': -0.3}, {'accuracy'}),
    ({'accuracy': 1, 'balanced_accuracy': -0.4}, set()),
    ({'accuracy': HALF}, set()),
    # One dataset alone raises the average, but not the test
    ({'accuracy': [9] + [0]*9}, set()),
    ({'accuracy': -1}, set()),
])
def test_accuracy_route(change, routes):
    assert approved(**change) == routes


@pytest.mark.parametrize('change, routes', [
    ({'rules': 0.2}, {'size'}),
    ({'rules': 0.19}, set()),
    ({'rules': 0.2, 'accuracy': -0.3, 'balanced_accuracy': -0.3}, {'size'}),
    ({'rules': 0.5, 'accuracy': -0.4}, set()),
    ({'rules': 0.5, 'balanced_accuracy': -0.4}, set()),
    # The median ignores a large drop in a few datasets
    ({'rules': [0.9]*4 + [0]*6}, set()),
    ({'conditions': 0.5}, set()),
    ({'size': 'conditions', 'conditions': 0.5}, {'size'}),
    ({'rules': np.nan}, set()),
])
def test_size_route(change, routes):
    assert approved(**change) == routes


@pytest.mark.parametrize('change, routes', [
    ({'balanced_accuracy': 1}, {'rare class'}),
    ({'balanced_accuracy': 1, 'accuracy': -1}, {'rare class'}),
    ({'balanced_accuracy': 1, 'accuracy': -1.1}, set()),
    ({'balanced_accuracy': 1, 'f1_macro': -0.1}, set()),
    ({'balanced_accuracy': HALF}, set()),
    ({'balanced_accuracy': -1}, set()),
])
def test_rare_class_route(change, routes):
    assert approved(**change) == routes


# Reserved datasets

def test_reserved_datasets_are_refused_without_the_option():
    for name in RESERVED:
        with pytest.raises(SystemExit, match='--reserved'):
            choose_datasets(['iris', name])

    assert choose_datasets(['car'], reserved=True)[0] == ['car']
    assert choose_datasets(reserved=True)[0] == list(RESERVED)


def test_reserved_datasets_are_apart_from_the_others():
    assert len(RESERVED) >= 10
    assert not set(RESERVED) & (set(NAMES) | set(DATASETS))

    for quick in (False, True):
        assert not set(choose_datasets(quick=quick)[0]) & set(RESERVED)
    with pytest.raises(SystemExit):
        choose_datasets(['iris'], reserved=True)
