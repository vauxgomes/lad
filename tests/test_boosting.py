from itertools import combinations

import numpy as np
import pytest

from conftest import LOADERS, build, covers, get_rules, split
from lad import LADClassifier
from lad.rulegenerator.boosting import get_boosted_weights

# Four equal instances of class 0 and two different ones of class 1. The first
# rule, of class 0, gets one of class 1 wrong. The others are pure.
COUNTS = np.array([[4, 0], [0, 1], [0, 1]])
COVERED = np.array([[1, 1, 0], [0, 0, 1], [0, 1, 0]], dtype=bool)
COLUMNS = np.array([0, 1, 1])


def test_two_rounds_computed_by_hand():
    # There are 12 pairs (instance, class), so each one starts with 1/12, which
    # is also the smoothing. Every rule has Z = 11/12 and the first one wins:
    # 7/12 + 2*sqrt(4/12 * 1/12) for it, and 11/12 + 0 for the others.
    first = np.log((4 + 1)/(1 + 1))/2

    # Its four hits are divided by sqrt(2.5) and its error is multiplied by it.
    # In twelfths, the total is now 11.11. The Z of the first rule goes to 0.99
    # and the one of the others to 1 - 1/11.11 = 0.91, so the second one wins.
    total = 7 + 4/np.sqrt(2.5) + np.sqrt(2.5)
    second = np.log((1/total + 1/12)/(1/12))/2

    assert get_boosted_weights(COVERED, COLUMNS, COUNTS, 1) == pytest.approx([first, 0, 0])
    assert get_boosted_weights(COVERED, COLUMNS, COUNTS, 2) == pytest.approx([first, second, 0])


def test_same_rule_can_be_chosen_again():
    once, twice = (get_boosted_weights(COVERED[1:2], COLUMNS[1:2], COUNTS, n)[0] for n in (1, 2))

    assert once < twice < 2*once


def test_rule_that_is_not_right_more_often_than_wrong_gets_no_weight():
    # It covers one instance of each class
    weights = get_boosted_weights(np.array([[True, True]]), np.array([0]), np.array([[1, 0], [0, 1]]), 5)

    assert weights.tolist() == [0]


def test_rounding_errors_do_not_choose_a_rule():
    # Right in 6 instances and wrong in 6, but the sums of the weights differ
    counts = np.array([[2, 3], [2, 2], [2, 1]])

    assert get_boosted_weights(np.ones((1, 3), dtype=bool), np.array([0]), counts, 5).tolist() == [0]


@pytest.mark.parametrize('n_rounds', [1, 10, 1000])
@pytest.mark.parametrize('purity', [0.7, 1.0])
@pytest.mark.parametrize('dataset', LOADERS)
def test_weights_and_probabilities_are_valid(dataset, purity, n_rounds):
    X_train, X_test, y_train, _ = split(dataset)
    clf = LADClassifier(purity=purity, weighting='boosting', n_rounds=n_rounds).fit(X_train, y_train)
    weights = np.array([rule.weight for rule in clf.rules_])
    proba = clf.predict_proba(X_test)

    assert np.isfinite(weights).all() and (weights > 0).all()
    assert 0 < len(weights) <= n_rounds
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1)
    assert np.array_equal(clf.classes_[proba.argmax(axis=1)], clf.predict(X_test))


def test_boosting_only_changes_weights_and_drops_rules(iris):
    X, _, y, _ = iris

    def get_conditions(**params):
        return [(r.label, r.conditions, r.scores['purity']) for r in get_rules(LADClassifier(**params).fit(X, y))]

    every, boosted = get_conditions(), get_conditions(weighting='boosting', n_rounds=5)

    assert boosted == [rule for rule in every if rule in boosted]
    assert 0 < len(boosted) < len(every)


@pytest.mark.parametrize('X, y, expected', [
    ([[0], [1], [2]], [3, 3, 3], 3),
    ([[1], [1], [1]], [0, 1, 1], 1),
    ([[1], [1], [1], [1]], [0, 1, 0, 1], 0),
], ids=['one class', 'constant attribute', 'no rule left'])
@pytest.mark.parametrize('mode', ['eager', 'lazy'])
def test_edge_cases(X, y, expected, mode):
    clf = LADClassifier(mode=mode, weighting='boosting').fit(X, y)

    assert clf.predict([[1]]).tolist() == [expected]
    assert np.isfinite(clf.predict_proba([[1]])).all()


def build_lazy(X, y, **params):
    return build(X, y, mode='lazy', weighting='boosting', **params)


@pytest.mark.parametrize('max_conditions', [1, 2, 3, 20])
def test_lazy_candidates_match_the_direct_enumeration(iris, max_conditions):
    X, _, y, _ = iris
    model = build_lazy(X, y, max_conditions=max_conditions)
    rows = model._index.rows

    for instance in rows[::4]:
        expected = {}  # covered rows: first of the shortest combinations

        for size in range(1, min(max_conditions, rows.shape[1]) + 1):
            for attributes in combinations(range(rows.shape[1]), size):
                mask = tuple(all(row[a] == instance[a] for a in attributes) for row in rows)

                if any(mask):
                    expected.setdefault(mask, attributes)

        candidates, covered = model._combine(instance)

        assert [tuple(c) for c in candidates] == list(expected.values())
        assert [tuple(c) for c in covered] == list(expected)


def test_combinations_with_the_same_coverage_become_the_shortest():
    # att0 and att1 are equal, and att2 only matters along with one of them
    model = build_lazy([[0], [1]], [0, 1])
    model.fit(np.array([[1, 1, 1], [1, 1, 0], [0, 0, 1]], dtype=bool), np.array([0, 1, 1]))

    candidates, covered = model._combine(np.array([True, True, True]))

    assert [c.tolist() for c in candidates] == [[0], [2], [0, 2]]
    assert covered.tolist() == [[False, True, True], [True, False, True], [False, False, True]]


def test_lazy_votes_computed_by_hand():
    # The only combination, att0 <= 0.5, covers two instances of class 0 and one
    # of class 1. Of the 8 pairs, class 0 gets 2 right and 1 wrong, and class 1
    # the opposite. So class 0 is chosen, with the smoothing of 1/8
    model = build_lazy([[0], [0], [0], [1]], [0, 0, 1, 1], n_rounds=1)
    instance = np.array([[0]])

    assert model.predict(instance).tolist() == [0]
    assert model.predict_proba(instance).tolist() == [[1, 0]]

    rule, = get_rules(model)
    assert rule.conditions == [(0, '<=', 0.5)]
    assert rule.scores == pytest.approx({
        'weight': np.log((2 + 1)/(1 + 1))/2, 'confidence': 2/3, 'support': 2/4, 'lift': 4/3})


def test_lazy_without_chosen_rules_uses_the_frequency_of_the_classes():
    # Every combination covers one instance of each class
    model = build_lazy([[0], [1]], [0, 1])
    model.fit(np.array([[1], [1], [0]], dtype=bool), np.array([0, 1, 1]))
    instance = np.array([[0]])

    assert model.predict_proba(instance)[0] == pytest.approx([1/3, 2/3])
    assert model.predict(instance).tolist() == [1]
    assert model.rules_ == []


@pytest.mark.parametrize('n_rounds, max_conditions', [(1, 1), (10, 3), (200, 20)])
@pytest.mark.parametrize('dataset', LOADERS)
def test_lazy_probabilities_and_explanations_are_valid(dataset, n_rounds, max_conditions):
    X, X_test, y, _ = split(dataset)
    params = {'n_rounds': n_rounds, 'max_conditions': max_conditions}
    model = build_lazy(X, y, **params)
    proba, predictions = model.predict_proba(X_test), model.predict(X_test)

    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1)
    assert np.array_equal(proba.argmax(axis=1), predictions)

    for instance, prediction in zip(X_test[:15], predictions):
        single = build_lazy(X, y, **params)
        assert single.predict(instance[None]).tolist() == [prediction]

        for rule in get_rules(single):
            assert rule.label == prediction
            assert covers(rule.conditions, instance[None])[0]
            assert len(rule.conditions) <= max_conditions
            assert 0 < rule.scores['weight'] < np.inf
            assert np.mean(y[covers(rule.conditions, X)] == prediction) == pytest.approx(rule.scores['confidence'])
