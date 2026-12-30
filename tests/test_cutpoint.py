import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine

from lad.binarizer.cutpoint import CutpointBinarizer


def cutpoints(X, y, **params):
    fitted = CutpointBinarizer(**params).fit(np.array(X, dtype=float), np.array(y))
    return [(int(att), float(value)) for att, value in fitted.values()]


def test_cutpoint_is_the_midpoint_between_classes():
    assert cutpoints([[1], [2], [5], [6]], [0, 0, 1, 1]) == [(0, 3.5)]


def test_no_cutpoint_between_values_of_the_same_class():
    assert cutpoints([[1], [2], [3]], [0, 0, 0]) == []


def test_value_shared_by_two_classes_is_a_transition():
    # 2 appears in both classes, so it is isolated on both sides
    assert cutpoints([[1], [2], [2], [3]], [0, 0, 1, 1]) == [(0, 1.5), (0, 2.5)]


def test_order_of_the_instances_is_irrelevant():
    assert cutpoints([[5], [1], [6], [2]], [1, 0, 1, 0]) == [(0, 3.5)]


def test_tolerance_ignores_close_values():
    X, y = [[0], [1], [4]], [0, 1, 0]

    assert cutpoints(X, y) == [(0, 0.5), (0, 2.5)]
    assert cutpoints(X, y, tolerance=2) == [(0, 2.5)]


def test_constant_attribute_has_no_cutpoint():
    assert cutpoints([[7, 0], [7, 1]], [0, 1]) == [(1, 0.5)]


def test_very_negative_values():
    assert cutpoints([[-30000], [-20000]], [0, 1]) == [(0, -25000)]


def test_transform_is_true_up_to_the_cutpoint():
    binarizer = CutpointBinarizer()
    binarizer.fit(np.array([[0., 10.], [1., 20.]]), np.array([0, 1]))

    Xbin = binarizer.transform(np.array([[0.5, 15.1], [0.6, 15.0]]))

    assert Xbin.dtype == bool
    assert Xbin.tolist() == [[True, False], [False, True]]


def test_refit_discards_previous_cutpoints():
    binarizer = CutpointBinarizer()
    binarizer.fit(np.array([[0.], [1.], [2.]]), np.array([0, 1, 0]))
    binarizer.fit(np.array([[0.], [4.]]), np.array([0, 1]))

    assert list(binarizer.get_cutpoints().values()) == [(0, 2.0)]


def fit_by_value(X, y, tolerance):
    ''' Direct creation, which compares the labels of each value with the ones of the previous '''
    found = []

    for attribute, column in enumerate(X.T):
        values = np.unique(column)
        labels = [set(y[column == value]) for value in values]

        for i in range(1, len(values)):
            gap = values[i] - values[i - 1]

            if gap > tolerance and (len(labels[i]) > 1 or labels[i] != labels[i - 1]):
                found.append((attribute, values[i - 1] + gap/2.0))

    return found


@pytest.mark.parametrize('tolerance', [0.0, 0.05, 0.5])
@pytest.mark.parametrize('load', [load_iris, load_wine, load_breast_cancer])
def test_matches_the_direct_creation_in_real_data(load, tolerance):
    X, y = load(return_X_y=True)
    fitted = CutpointBinarizer(tolerance).fit(X, y)

    assert list(fitted) == list(range(len(fitted)))
    assert list(fitted.values()) == fit_by_value(X, y, tolerance)


@pytest.mark.parametrize('tolerance', [0.0, 0.5])
@pytest.mark.parametrize('n_classes', [2, 3, 4])
@pytest.mark.parametrize('seed', range(10))
def test_matches_the_direct_creation_in_random_data(seed, n_classes, tolerance):
    random = np.random.RandomState(seed)
    y = np.array(['a', 'b', 'c', 'd'])[random.randint(0, n_classes, 50)]

    # Few values, so that they repeat; one attribute is made of integers and one is constant
    X = np.column_stack([random.randint(-5, 5, (50, 2))/10, random.randint(0, 20, 50), random.rand(50), np.ones(50)])

    assert list(CutpointBinarizer(tolerance).fit(X, y).values()) == fit_by_value(X, y, tolerance)
