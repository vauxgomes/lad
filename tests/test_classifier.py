import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_array
from sklearn.exceptions import NotFittedError
from sklearn.utils.estimator_checks import parametrize_with_checks

from conftest import LOADERS, get_rules, split
from lad import LADClassifier

MODES = ['eager', 'lazy']


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('dataset', LOADERS)
def test_results_match_the_golden_file(golden, dataset, mode):
    X_train, X_test, y_train, _ = split(dataset)
    clf = LADClassifier(mode=mode).fit(X_train, y_train)
    predictions = clf.predict(X_test).tolist()

    golden(f'{dataset}-{mode}', {
        'predictions': predictions,
        'rules': [{'label': int(r.label), 'conditions': [list(c) for c in r.conditions], 'scores': r.scores}
                  for r in get_rules(clf)]})


@pytest.mark.parametrize('mode', MODES)
def test_accuracy_on_iris(iris, mode):
    X_train, X_test, y_train, y_test = iris
    clf = LADClassifier(mode=mode).fit(X_train, y_train)

    assert np.mean(clf.predict(X_test) == y_test) >= 0.9


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('dataset', LOADERS)
def test_probabilities_are_valid(dataset, mode):
    X_train, X_test, y_train, _ = split(dataset)
    clf = LADClassifier(mode=mode).fit(X_train, y_train)
    proba = clf.predict_proba(X_test)

    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1)
    assert ((proba > 0) & (proba < 1)).any()
    assert np.array_equal(proba.argmax(axis=1), clf.predict(X_test))


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('names', [[10, 20, 30], ['a', 'b', 'c']])
def test_predict_proba_with_arbitrary_labels(iris, mode, names):
    X_train, X_test, y_train, _ = iris
    clf = LADClassifier(mode=mode).fit(X_train, np.array(names)[y_train])

    proba = clf.predict_proba(X_test)

    assert proba.shape == (len(X_test), 3)
    assert np.allclose(proba.sum(axis=1), 1)
    assert clf.classes_.tolist() == names
    assert np.array_equal(clf.classes_[proba.argmax(axis=1)], clf.predict(X_test))


def test_criterion_reaches_the_rules(iris):
    X, _, y, _ = iris

    assert get_rules(LADClassifier(criterion='coverage').fit(X, y)) != get_rules(LADClassifier().fit(X, y))


def test_purity_and_tolerance_reach_the_rules():
    X = [[0, 0], [0, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 0]]
    y = [0, 0, 1, 1, 1, 1, 0]

    strict = LADClassifier(purity=1.0).fit(X, y)
    loose = LADClassifier(purity=0.8).fit(X, y)
    assert get_rules(strict) != get_rules(loose)

    X, y = [[0], [1], [4]], [0, 1, 0]
    assert len(get_rules(LADClassifier().fit(X, y))) == 3
    assert len(get_rules(LADClassifier(tolerance=2).fit(X, y))) == 2


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('X', [[[0], [1], [2]], [[0]]], ids=['one class', 'one instance'])
def test_single_class_is_always_predicted(mode, X):
    clf = LADClassifier(mode=mode).fit(X, [3]*len(X))

    assert clf.predict([[-5], [5]]).tolist() == [3, 3]
    assert clf.predict_proba([[5]]).tolist() == [[1.0]]


@pytest.mark.parametrize('mode', MODES)
def test_values_outside_the_training_range(mode):
    clf = LADClassifier(mode=mode).fit([[0], [1]], [0, 1])

    assert clf.predict([[-100], [100]]).tolist() == [0, 1]


@pytest.mark.parametrize('mode', MODES)
def test_printed_rules(mode):
    clf = LADClassifier(mode=mode).fit([[0], [1]], [0, 1])
    clf.predict([[0], [1]])

    assert str(clf).splitlines()[1:] == ['0 \u2192 att0 <= 0.5', '1 \u2192 att0 > 0.5']


@pytest.mark.parametrize('mode', MODES)
def test_printed_cutpoint_keeps_its_value(mode):
    clf = LADClassifier(mode=mode).fit([[12345], [12347]], [0, 1])
    clf.predict([[12345], [12347]])

    for line in str(clf).splitlines()[1:]:
        assert float(line.split()[-1]) == 12346


@pytest.mark.parametrize('mode', MODES)
def test_constant_attributes_predict_the_most_frequent_class(mode):
    clf = LADClassifier(mode=mode).fit([[1], [1], [1]], [0, 1, 1])

    assert clf.predict([[1]]).tolist() == [1]


# pytest 9 refuses the generator that older versions of scikit-learn pass to it
CHECKS = parametrize_with_checks([LADClassifier(mode=mode) for mode in MODES] + [
    LADClassifier(mode=mode, weighting='boosting') for mode in MODES]).mark


@pytest.mark.parametrize(CHECKS.args[0], list(CHECKS.args[1]), **CHECKS.kwargs)
def test_scikit_learn_conventions(estimator, check):
    check(estimator)


@pytest.mark.parametrize('params, message', [
    ({'mode': 'other'}, 'mode must be'),
    ({'criterion': 'other'}, 'criterion must be'),
    ({'weighting': 'other'}, 'weighting must be'),
    ({'n_rounds': 0}, 'n_rounds must be'),
    ({'max_conditions': 0}, 'max_conditions must be'),
    ({'n_rounds': 1.5}, 'n_rounds must be'),
    ({'smoothing': -1}, 'smoothing must be'),
    ({'smoothing': float('nan')}, 'smoothing must be'),
    ({'smoothing': '1'}, 'smoothing must be'),
    ({'purity': 0}, 'purity must be'),
    ({'purity': 1.1}, 'purity must be'),
])
def test_invalid_parameters_are_refused(params, message):
    with pytest.raises(ValueError, match=message):
        LADClassifier(**params).fit([[0], [1]], [0, 1])


@pytest.mark.parametrize('mode', MODES)
def test_sparse_matrix_is_refused(mode):
    with pytest.raises(TypeError, match='[Ss]parse'):
        LADClassifier(mode=mode).fit(csr_array([[0], [1]]), [0, 1])


def test_rules_need_a_fitted_classifier():
    with pytest.raises(NotFittedError):
        LADClassifier().rules_

    assert str(LADClassifier(mode='lazy')) == "LADClassifier(mode='lazy')"


def test_lazy_rules_accumulate_until_the_next_fit():
    X, y = [[0], [1]], [0, 1]
    clf = LADClassifier(mode='lazy').fit(X, y)
    assert clf.rules_ == []

    clf.predict([[1]])
    clf.predict([[0]])
    clf.predict([[0]])
    assert [rule.label for rule in clf.rules_] == [0, 1]

    assert clf.fit(X, y).rules_ == []


def test_changing_the_returned_list_does_not_change_the_classifier():
    clf = LADClassifier().fit([[0], [1]], [0, 1])
    clf.rules_.clear()

    assert len(clf.rules_) == 2


@pytest.mark.parametrize('mode', MODES)
def test_printed_rules_use_the_names_of_the_columns(mode):
    X = pd.DataFrame({'age': [0, 1]})
    clf = LADClassifier(mode=mode).fit(X, ['a', 'b'])
    clf.predict(X)

    assert str(clf).splitlines()[1:] == ['a \u2192 age <= 0.5', 'b \u2192 age > 0.5']
