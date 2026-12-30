from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from lad.rule import Condition, Rule

CUTPOINTS = [(0, 1.5), (0, 3.5), (2, 10.0)]


def test_translates_binary_attributes():
    rule = Rule.from_binary('a', [0, 2], [False, True], CUTPOINTS, weight=0.5)

    assert rule == Rule('a', (Condition(0, '>', 1.5), Condition(2, '<=', 10.0)), weight=0.5)


@pytest.mark.parametrize('values, condition', [
    ([True, True], Condition(0, '<=', 1.5)),
    ([False, False], Condition(0, '>', 3.5)),
])
def test_keeps_only_the_strictest_condition(values, condition):
    assert Rule.from_binary('a', [0, 1], values, CUTPOINTS).conditions == (condition,)


def test_interval_keeps_both_sides():
    rule = Rule.from_binary('a', [0, 1], [False, True], CUTPOINTS)

    assert set(rule.conditions) == {Condition(0, '>', 1.5), Condition(0, '<=', 3.5)}


def test_covers_includes_the_cutpoint_only_on_the_left():
    X = np.array([[1.0], [1.5], [1.6]])

    assert Rule('a', (Condition(0, '<=', 1.5),)).covers(X).tolist() == [True, True, False]
    assert Rule('a', (Condition(0, '>', 1.5),)).covers(X).tolist() == [False, False, True]


def test_every_condition_must_be_satisfied():
    rule = Rule('a', (Condition(0, '>', 0), Condition(1, '>', 0)))

    assert rule.covers(np.array([[1, 1], [1, 0], [0, 1]])).tolist() == [True, False, False]


def test_rule_without_conditions_covers_everything():
    assert Rule('a', ()).covers(np.zeros((2, 1))).tolist() == [True, True]


def test_description():
    rule = Rule('a', (Condition(0, '<=', 12346.0), Condition(1, '>', 5.949999999999999)))

    assert str(rule) == 'a \u2192 att0 <= 12346 AND att1 > 5.95'
    assert rule.describe(['x', 'y']) == 'a \u2192 x <= 12346 AND y > 5.95'


def test_rule_cannot_be_changed():
    with pytest.raises(FrozenInstanceError):
        Rule('a', ()).label = 'b'
