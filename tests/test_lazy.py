import pickle

import numpy as np
import pytest

from conftest import build, covers, get_rules
from lad.binarizer import cutpoint
from lad.binarizer.cutpoint import CutpointBinarizer, binarize
from lad.featureselection.greedy import GreedySetCover
from lad.rulegenerator import lazy
from lad.rulegenerator.coverage import CoverageIndex
from lad.rulegenerator.lazy import LazyPatterns


@pytest.fixture
def searches(monkeypatch):
    ''' Instances searched since the start of the test, once for each class '''
    found, search = [], CoverageIndex.search

    def spy(self, instance):
        found.append(instance.tolist())
        return search(self, instance)

    monkeypatch.setattr(CoverageIndex, 'search', spy)
    return found


def explain(X, y, instance):
    ''' Prediction and the single rule created for the instance '''
    model = build(X, y, mode='lazy')
    prediction, = model.predict(np.array([instance], dtype=float))
    rule, = get_rules(model)

    assert rule.label == prediction
    assert covers(rule.conditions, [instance])[0]

    return int(prediction), rule


def test_scores_computed_by_hand():
    # x = 0 is covered by two instances of class 0 and only one of class 1
    prediction, rule = explain([[0], [0], [0], [1]], [0, 0, 1, 1], [0])

    assert prediction == 0
    assert rule.conditions == [(0, '<=', 0.5)]
    assert rule.scores == pytest.approx({'confidence': 2/3, 'support': 2/4, 'lift': 4/3})


def test_removes_condition_when_support_grows():
    X = [[0, 0], [0, 1], [1, 1], [1, 0]]
    y = [0, 1, 1, 2]

    prediction, rule = explain(X, y, [0, 1])

    assert prediction == 1
    assert rule.conditions == [(1, '>', 0.5)]
    assert rule.scores['support'] == pytest.approx(2/4)


def test_keeps_condition_when_nothing_improves():
    # Without att0 the rule covers the same instance, so it is not simplified
    prediction, rule = explain([[0, 0], [0, 0], [0, 1], [1, 0]], [0, 0, 1, 2], [0, 1])

    assert prediction == 1
    assert rule.conditions == [(0, '<=', 0.5), (1, '>', 0.5)]


@pytest.mark.parametrize('instance, condition', [([0], (0, '<=', 0.5)), ([2], (0, '>', 1.5))])
def test_redundant_conditions_are_merged(instance, condition):
    # Both cutpoints (0.5 and 1.5) stay in the rule, but only one matters
    _, rule = explain([[0], [1], [2]], [0, 1, 2], instance)

    assert rule.conditions == [condition]


def test_unseen_combination_is_generalized():
    # (1, 1) is not in the training set: classes 1 and 2 tie, the last one wins
    prediction, rule = explain([[0, 0], [0, 0], [0, 1], [1, 0]], [0, 0, 1, 2], [1, 1])

    assert prediction == 2
    assert rule.conditions == [(0, '>', 0.5)]


def test_rule_explains_the_prediction(iris):
    ''' The stored rule must be the one that won, not the last one evaluated '''
    X, X_test, y, _ = iris

    for instance in X_test:
        prediction, rule = explain(X, y, instance)
        covered = y[covers(rule.conditions, X)]

        assert np.bincount(covered).argmax() == prediction
        assert np.mean(covered == prediction) == pytest.approx(rule.scores['confidence'])


def test_rules_survive_repeated_predictions(iris):
    X, X_test, y, _ = iris
    model = build(X, y, mode='lazy')

    first, rules = model.predict(X_test), get_rules(model)
    second = model.predict(X_test)

    assert np.array_equal(first, second)
    assert get_rules(model) == rules


def test_batch_and_single_predictions_agree(iris):
    X, X_test, y, _ = iris
    model = build(X, y, mode='lazy')

    assert model.predict(X_test).tolist() == [model.predict(x[None])[0] for x in X_test]


def test_repeated_instances_are_not_searched_again(iris, searches):
    X, X_test, y, _ = iris
    model = build(X, y, mode='lazy')

    first = model.predict(X_test)
    n_searches = len(searches)

    assert n_searches == 3*len({tuple(row) for row in searches})
    assert n_searches < 3*len(X_test)

    assert np.array_equal(model.predict(X_test), first)
    assert np.array_equal(model.predict(X_test[::-1]), first[::-1])
    assert len(searches) == n_searches


def test_fit_forgets_the_previous_predictions():
    Xbin, X = np.array([[True], [False]]), np.array([[0.0], [1.0]])
    model = build(X, [0, 1], mode='lazy')

    assert model.predict(X).tolist() == [0, 1]

    model.fit(Xbin, np.array([1, 0]))

    assert model.rules_ == []
    assert model.predict(X).tolist() == [1, 0]
    assert len(model.rules_) == 2


def test_cache_has_a_limit(iris, monkeypatch):
    X, X_test, y, _ = iris
    expected = build(X, y, mode='lazy')
    predictions = expected.predict(X_test)

    monkeypatch.setattr(lazy, 'CACHE_SIZE', 2)
    model = build(X, y, mode='lazy')

    assert np.array_equal(model.predict(X_test), predictions)
    assert get_rules(model) == get_rules(expected)
    assert len(model._cache) == 2


def test_least_recently_used_leaves_the_cache_first(searches, monkeypatch):
    monkeypatch.setattr(lazy, 'CACHE_SIZE', 2)
    model = build([[0], [1], [2]], [0, 1, 2], mode='lazy')

    for value in (0, 1, 0, 2):  # 2 takes the place of 1
        model.predict(np.array([[value]]))

    searches.clear()
    model.predict(np.array([[0]]))
    assert searches == []

    model.predict(np.array([[1]]))
    assert len(searches) == 3


def test_cache_is_not_pickled(iris):
    X, X_test, y, _ = iris
    model = build(X, y, mode='lazy')
    predictions = model.predict(X_test)

    restored = pickle.loads(pickle.dumps(model))

    assert model._cache and not restored._cache
    assert get_rules(restored) == get_rules(model)
    assert np.array_equal(restored.predict(X_test), predictions)


def test_probabilities_are_the_corrected_confidences_of_the_best_rules():
    # x = 0 is covered by two instances of class 0 and one of class 1, whose
    # best rules have votes (2 + 1)/(3 + 2) and (1 + 1)/(3 + 2)
    model = build([[0], [0], [0], [1]], [0, 0, 1, 1], mode='lazy')

    assert model.predict_proba(np.array([[0]]))[0] == pytest.approx([3/5, 2/5])


def test_tied_confidences_go_to_the_last_class():
    # (1, 1) is not in the training set. Classes 1 and 2 have a rule that covers
    # one instance, with vote 2/4, and nothing is found for class 0, with 1/3
    model = build([[0, 0], [0, 0], [0, 1], [1, 0]], [0, 0, 1, 2], mode='lazy')
    instance = np.array([[1, 1]])

    assert model.predict_proba(instance)[0] == pytest.approx([2/8, 3/8, 3/8])
    assert model.predict_proba(instance).argmax() == 2
    assert model.predict(instance).tolist() == [2]


def test_prediction_always_has_the_highest_probability():
    # From (0, 0), the rule of class 0 is right in 1 of 1 and the one of class 1
    # in 9 of 10. The confidence prefers the first, but the votes are 2/3 and
    # 10/12, so they are exchanged
    model = build([[0, 0], [1, 1]] + [[1, 0]]*9, [0, 0] + [1]*9, mode='lazy')
    instance = np.array([[0, 0]])

    assert model.predict(instance).tolist() == [0]
    assert model.predict_proba(instance)[0] == pytest.approx([5/9, 4/9])


def test_smoothing_prefers_the_rule_with_more_support():
    # The same case: 1 of 1 against 9 of 10. With smoothing 2, the scores are
    # (1 + 2*2/11)/(1 + 2) = 0.45 and (9 + 2*9/11)/(10 + 2) = 0.89
    model = build([[0, 0], [1, 1]] + [[1, 0]]*9, [0, 0] + [1]*9, mode='lazy', smoothing=2)
    instance = np.array([[0, 0]])

    assert model.predict(instance).tolist() == [1]
    assert model.predict_proba(instance).argmax() == 1

    rule, = get_rules(model)
    assert rule.conditions == [(1, '<=', 0.5)]
    assert rule.scores == pytest.approx({'confidence': 9/10, 'support': 9/11, 'lift': 11/10})


def test_smoothing_also_changes_the_pruning():
    # att0 gives a rule that is right in 1 of 1, and att1 one in 9 of 10. The
    # frequency of class 0 is 9/12, so with smoothing 10 the scores are
    # 8.5/11 = 0.77 and 16.5/20 = 0.83
    X, y = [[0, 0]] + [[1, 0]]*9 + [[1, 1]]*2, [0] + [0]*8 + [1] + [1]*2
    instance = np.array([[0, 0]])
    rules = {}

    for smoothing in (0, 10):
        model = build(X, y, mode='lazy', smoothing=smoothing)
        assert model.predict(instance).tolist() == [0]
        rules[smoothing], = get_rules(model)

    assert rules[0].scores['confidence'] == 1
    assert rules[10].conditions == [(1, '<=', 0.5)]
    assert rules[10].scores['confidence'] == pytest.approx(9/10)


def test_instance_far_from_the_training_set_has_equal_probabilities():
    # Every training instance violates two or more conditions, so no removal
    # makes the rule cover something
    Xbin = np.array([[0, 0, 0], [0, 0, 1]], dtype=bool)
    model = build([[0, 0, 0], [1, 1, 1]], [0, 1], mode='lazy')
    model._cutpoints = [(i, 0.5) for i in range(3)]
    model.fit(Xbin, np.array([0, 1]))
    instance = np.array([[0, 0, 1]])  # The binary attributes are the opposite: (1, 1, 0)

    assert model.predict_proba(instance)[0] == pytest.approx([0.5, 0.5])
    assert model.predict(instance).tolist() == [1]


def test_probabilities_reuse_the_search_of_the_predictions(iris, searches):
    X, X_test, y, _ = iris
    model = build(X, y, mode='lazy')
    model.predict(X_test)
    searches.clear()

    model.predict_proba(X_test)

    assert searches == []


def test_only_the_selected_cutpoints_are_calculated(iris, monkeypatch):
    X, X_test, y, _ = iris
    binarizer, selector = CutpointBinarizer(), GreedySetCover()
    Xbin = selector.fit_transform(binarizer.fit_transform(X, y), y)
    selected = [binarizer.get_cutpoints()[i] for i in selector.get_selected()]
    assert len(selected) < len(binarizer.get_cutpoints())

    calculated = []

    def spy(X, cutpoints):
        calculated.extend(cutpoints)
        return binarize(X, cutpoints)

    # Both modules, in case the prediction goes back to the binarizer
    monkeypatch.setattr(lazy, 'binarize', spy)
    monkeypatch.setattr(cutpoint, 'binarize', spy)
    LazyPatterns(binarizer, selector).fit(Xbin, y).predict(X_test)

    assert calculated == selected
