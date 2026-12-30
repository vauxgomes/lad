from types import SimpleNamespace

import numpy as np
import pytest

from conftest import build, covers, get_rules
from lad.rule import Rule
from lad.rulegenerator.coverage import CoverageIndex
from lad.rulegenerator.eager import CRITERIA, MaxPatterns


def as_dict(model):
    ''' (label, conditions) -> weight '''
    return {(int(r.label), tuple(r.conditions)): pytest.approx(r.scores['weight'])
            for r in get_rules(model)}


def test_rules_and_weights_computed_by_hand():
    # (0, 1) appears once in each class: the tie goes to class 0, with weight
    # 2 of the 3 instances that generated rules of that class.
    X = [[1, 1], [0, 1], [0, 0], [0, 1]]
    y = [1, 0, 0, 1]

    assert as_dict(build(X, y)) == {
        (0, ((0, '<=', 0.5), (1, '>', 0.5))): 2/3,
        (0, ((1, '<=', 0.5),)): 1/3,
        (1, ((0, '>', 0.5),)): 1.0,
    }


def test_repeated_instances_count_in_the_weights():
    model = build([[0], [0], [0], [1], [2]], [0, 0, 0, 1, 0])

    assert as_dict(model) == {
        (0, ((0, '<=', 0.5),)): 0.75,
        (0, ((0, '>', 1.5),)): 0.25,
        (1, ((0, '<=', 1.5), (0, '>', 0.5))): 1.0,
    }


def test_votes_are_weighted_and_not_counted():
    X = [[0, 1, 0], [1, 1, 0], [0, 1, 1], [0, 0, 0], [0, 1, 0]]
    y = [1, 1, 0, 0, 0]
    model = build(X, y)
    instance = [[1, 0, 1]]

    # Two rules of class 0 (0.25 each) against one of class 1 (1.0)
    votes = sorted((int(r.label), r.scores['weight'])
                   for r in get_rules(model) if covers(r.conditions, instance)[0])

    assert votes == [(0, 0.25), (0, 0.25), (1, 1.0)]
    assert model.predict(np.array(instance)).tolist() == [1]
    assert model.predict_proba(np.array(instance))[0] == pytest.approx([0.5/1.5, 1/1.5])


def test_tied_votes_go_to_the_first_class():
    # One rule for each class, both with weight 1
    X, y = [[0, 0], [1, 1]], ['b', 'a']
    model = build(X, y)
    model.rules_ = [Rule(label, (), weight=1.0) for label in ('a', 'b')]

    assert model.predict_proba(np.array([[0, 0]])).tolist() == [[0.5, 0.5]]
    assert model.predict(np.array([[0, 0]])).tolist() == ['a']


def test_uncovered_instance_gets_the_most_frequent_class():
    X = [[0, 0], [0, 1], [1, 0], [1, 0], [0, 1]]
    y = [0, 1, 0, 1, 0]
    model = build(X, y)
    instance = np.array([[1, 1]])

    assert not any(covers(r.conditions, instance)[0] for r in get_rules(model))
    assert model.predict(instance).tolist() == [0]
    assert model.predict_proba(instance)[0] == pytest.approx([3/5, 2/5])


def test_purity_allows_shorter_rules():
    # att0 > 0.5 holds four instances of class 1 and one of class 0
    X = [[0, 0], [0, 1], [1, 1], [1, 1], [1, 1], [1, 1], [1, 0]]
    y = [0, 0, 1, 1, 1, 1, 0]

    strict = [r for r in get_rules(build(X, y, purity=1.0)) if r.label == 1]
    loose = [r for r in get_rules(build(X, y, purity=0.8)) if r.label == 1]

    assert [len(r.conditions) for r in strict] == [2]
    assert [len(r.conditions) for r in loose] == [1]
    assert loose[0].scores['purity'] == pytest.approx(0.8)


def test_discrepancy_breaks_ties_between_equally_pure_removals():
    # From (1, 1, 1) any condition can be removed. The average distances to the
    # uncovered instances of class 1 are 4/3, 1 and 5/3, so the second goes first.
    Xbin = np.array([[1, 1, 1], [0, 0, 1], [0, 0, 1], [1, 0, 0], [0, 0, 0]], dtype=bool)
    y = np.array([1, 1, 1, 1, 0])
    binarizer = SimpleNamespace(get_cutpoints=lambda: {i: (i, 0.5) for i in range(3)})
    selector = SimpleNamespace(get_selected=lambda: np.arange(3))

    model = MaxPatterns(binarizer, selector, 0.95)
    model.fit(Xbin, y)

    assert sorted(r.conditions for r in get_rules(model) if r.label == 1) == [
        [(0, '<=', 0.5)], [(2, '<=', 0.5)]]


@pytest.fixture
def criteria_case():
    '''
    Binary instances and labels for which each criterion ends in another rule.

    From the first instance, (1, 1, 1) of class 1, every removal still covers
    two instances of the class. The purities are 1, 2/3 and 1, and the
    discrepancies 1.11, 0.6 and 0.76. The first condition to go is 2 by purity,
    1 by discrepancy and 0 by coverage. The second removal leaves only one.
    '''
    Xbin = np.array([[1, 1, 1], [1, 1, 1], [0, 0, 1], [1, 0, 0], [1, 0, 0],
                     [0, 0, 0], [0, 0, 0], [0, 0, 1], [1, 0, 1]], dtype=bool)

    return Xbin, np.array([1, 1, 1, 1, 1, 0, 0, 0, 0])


@pytest.mark.parametrize('criterion, attribute, purity', [
    ('purity', 1, 2/2), ('discrepancy', 0, 4/5), ('coverage', 2, 3/5)])
def test_criterion_chooses_the_condition_to_remove(criteria_case, criterion, attribute, purity):
    Xbin, y = criteria_case
    binarizer = SimpleNamespace(get_cutpoints=lambda: {i: (i, 0.5) for i in range(3)})
    selector = SimpleNamespace(get_selected=lambda: np.arange(3))
    model = MaxPatterns(binarizer, selector, 0.6, criterion)

    attributes, found, label = model._prune(CoverageIndex(Xbin, y), Xbin[0])

    assert attributes.tolist() == [attribute]
    assert found == pytest.approx(purity)
    assert label == 1


@pytest.mark.parametrize('criterion', CRITERIA)
@pytest.mark.parametrize('purity', [0.8, 0.95, 1.0])
def test_rules_are_pure_and_have_no_removable_condition(iris, purity, criterion):
    X, _, y, _ = iris
    rules = get_rules(build(X, y, purity=purity, criterion=criterion))

    def get_purity(conditions, label):
        return np.mean(y[covers(conditions, X)] == label)

    assert rules
    for r in rules:
        assert get_purity(r.conditions, r.label) == pytest.approx(r.scores['purity'])
        assert r.scores['purity'] >= purity

        if len(r.conditions) > 1:
            for i in range(len(r.conditions)):
                shorter = r.conditions[:i] + r.conditions[i + 1:]
                covered = y[covers(shorter, X)]
                assert np.bincount(covered).max()/len(covered) < purity


def test_every_training_instance_is_covered(iris):
    X, _, y, _ = iris

    assert np.any([covers(r.conditions, X) for r in get_rules(build(X, y))], axis=0).all()
