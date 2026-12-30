import numpy as np
import pytest

from lad.featureselection.greedy import GreedySetCover


def select(Xbin, y):
    selector = GreedySetCover()
    selector.fit(np.array(Xbin, dtype=bool), np.array(y))
    return selector.get_selected().tolist()


def test_one_column_that_separates_everything_is_enough():
    # Columns 0 and 1 separate only part of the pairs; column 2 separates all
    Xbin = [[0, 1, 0], [0, 0, 0], [1, 0, 1], [0, 0, 1]]

    assert select(Xbin, [0, 0, 1, 1]) == [2]


def test_adds_columns_until_every_pair_is_separated():
    # Each class differs from the others in one column only
    Xbin = [[1, 0, 0], [0, 1, 0], [0, 0, 0]]

    assert select(Xbin, [0, 1, 2]) == [0, 1]


def test_tie_goes_to_the_first_column():
    assert select([[0, 0], [1, 1]], [0, 1]) == [0]


def test_identical_instances_of_different_classes_do_not_loop():
    Xbin = [[1, 0], [1, 0], [0, 0]]

    assert select(Xbin, [0, 1, 1]) == [0]


@pytest.mark.parametrize('seed', range(10))
def test_every_separable_pair_stays_separated(seed):
    random = np.random.RandomState(seed)
    Xbin = random.rand(30, 8) < 0.5
    y = random.randint(0, 3, 30)
    selected = select(Xbin, y)

    for i in range(len(y)):
        for j in range(i):
            if y[i] != y[j] and (Xbin[i] != Xbin[j]).any():
                assert (Xbin[i, selected] != Xbin[j, selected]).any()


def select_by_pairs(Xbin, y):
    ''' Direct selection, with one row for each pair of different classes '''
    pairs = np.array([Xbin[i] != Xbin[j] for i in range(len(y)) for j in range(i) if y[i] != y[j]])
    selected = []

    while pairs.any():
        selected.append(int(pairs.sum(axis=0).argmax()))
        pairs = pairs[~pairs[:, selected[-1]]]

    return sorted(selected)


@pytest.mark.parametrize('n_classes', [2, 3, 4])
@pytest.mark.parametrize('seed', range(10))
def test_matches_the_direct_selection(seed, n_classes):
    random = np.random.RandomState(seed)
    Xbin = random.rand(40, 10) < random.uniform(0.1, 0.9, 10)
    y = random.permutation(np.arange(40) % n_classes)

    assert select(Xbin, y) == select_by_pairs(Xbin, y)


def test_transform_keeps_the_selected_columns_in_order():
    Xbin = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]], dtype=bool)
    selector = GreedySetCover()

    transformed = selector.fit_transform(Xbin, np.array([0, 1, 2]))

    assert selector.get_selected().tolist() == [0, 2]
    assert transformed.tolist() == Xbin[:, [0, 2]].tolist()


def test_nothing_is_selected_without_columns():
    selector = GreedySetCover()
    Xbin = np.empty((3, 0), dtype=bool)

    assert selector.fit_transform(Xbin, np.array([0, 1, 1])).shape == (3, 0)
    assert selector.get_selected().tolist() == []
