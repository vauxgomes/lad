import numpy as np
import pytest

from lad.rulegenerator.coverage import CoverageIndex


def direct(Xbin, y, weight, instance, attributes):
    ''' Coverage and distances by class, reading the whole table '''
    violations = (Xbin[:, attributes] != instance[attributes]).sum(axis=1)
    labels = np.unique(y)

    return (
        [weight[(violations == 0) & (y == label)].sum() for label in labels],
        [(weight*violations)[y == label].sum() for label in labels])


def check_search(Xbin, y, weight, instance, index, rng):
    ''' Compares every step with the direct calculation, until one condition is left '''
    search = index.search(instance)
    active = list(range(Xbin.shape[1]))

    while True:
        coverage, _ = direct(Xbin, y, weight, instance, active)
        assert search.coverage == pytest.approx(np.array(coverage))

        attributes, coverages, distances = search.candidates()
        assert attributes.tolist() == active

        for position, attribute in enumerate(active):
            remaining = [a for a in active if a != attribute]
            coverage, distance = direct(Xbin, y, weight, instance, remaining)

            assert coverages[position] == pytest.approx(np.array(coverage))
            assert distances[position] == pytest.approx(np.array(distance))

        if len(active) == 1:
            break

        removed = int(rng.choice(active))
        search.remove(removed)
        active.remove(removed)


@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize('n_classes', [2, 3])
@pytest.mark.parametrize('seed', range(5))
def test_matches_the_direct_calculation(seed, n_classes, weighted):
    rng = np.random.default_rng(seed)
    Xbin = rng.random((60, 6)) < 0.4
    y = rng.permutation(np.arange(60) % n_classes)
    weight = rng.random(60) if weighted else np.ones(60)
    index = CoverageIndex(Xbin, y, weight if weighted else None)

    for instance in Xbin[:10]:
        check_search(Xbin, y, weight, instance, index, rng)


@pytest.mark.parametrize('weighted', [False, True])
def test_instance_outside_the_training_set(weighted):
    rng = np.random.default_rng(0)
    Xbin = rng.random((60, 6)) < 0.4
    instance = Xbin[0].copy()
    Xbin = Xbin[(Xbin != instance).any(axis=1)]
    y = np.arange(len(Xbin)) % 3
    weight = rng.random(len(Xbin)) if weighted else np.ones(len(Xbin))
    index = CoverageIndex(Xbin, y, weight)

    assert index.search(instance).coverage.tolist() == [0, 0, 0]
    check_search(Xbin, y, weight, instance, index, rng)


def test_groups_equal_instances():
    Xbin = np.array([[1, 0], [0, 1], [1, 0], [1, 0]])
    index = CoverageIndex(Xbin, np.array(['b', 'a', 'a', 'b']), [1, 2, 3, 4])

    assert index.classes.tolist() == ['a', 'b']
    assert index.rows.tolist() == [[False, True], [True, False]]
    assert index.weights.tolist() == [[2, 0], [3, 5]]
    assert index.totals.tolist() == [5, 5]


def test_searches_are_independent():
    Xbin = np.array([[0, 0], [0, 1], [1, 1]])
    index = CoverageIndex(Xbin, np.array([0, 1, 1]))
    changed, untouched = index.search(Xbin[0]), index.search(Xbin[0])

    changed.remove(1)

    assert changed.coverage.tolist() == [1, 1]
    assert untouched.coverage.tolist() == [1, 0]
    assert untouched.candidates()[0].tolist() == [0, 1]
    assert index.search(Xbin[0]).coverage.tolist() == [1, 0]


def test_only_active_conditions_can_be_removed():
    search = CoverageIndex(np.array([[0, 0], [1, 1]]), np.array([0, 1])).search([0, 0])
    search.remove(0)

    for attribute in (0, 2):
        with pytest.raises(ValueError, match='not active'):
            search.remove(attribute)


def test_without_attributes():
    ''' There may be no cutpoints '''
    search = CoverageIndex(np.empty((3, 0)), np.array([0, 1, 1])).search([])

    assert search.coverage.tolist() == [1, 2]
    assert [len(result) for result in search.candidates()] == [0, 0, 0]
