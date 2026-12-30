from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Condition:
    ''' Comparison between an attribute (column of X) and a value '''

    attribute: int
    operator: str  # '<=' or '>'
    value: float

    def covers(self, X):
        column = X[:, self.attribute]
        return column <= self.value if self.operator == '<=' else column > self.value

    def describe(self, feature_names=None):
        name = f'att{self.attribute}' if feature_names is None else feature_names[self.attribute]
        return f'{name} {self.operator} {self.value:.10g}'

    def __str__(self):
        return self.describe()


@dataclass(frozen=True)
class Rule:
    '''
    Predicts a label when every condition is satisfied.

    Attributes
    ----------
    label:
        The predicted class.

    conditions: tuple of Condition
        At most one condition for each attribute and operator. A rule without
        conditions covers everything.

    weight, purity: float
        Eager rules, and the weight also in the lazy rules chosen by boosting.
        Weight of the vote, and fraction of the covered
        training instances that belong to the class.

    confidence, support, lift: float
        Lazy rules only. Fraction of the covered training instances that belong
        to the class, fraction of the training set that is covered and belongs
        to the class, and confidence divided by the frequency of the class.
    '''

    label: object
    conditions: tuple
    weight: float = None
    purity: float = None
    confidence: float = None
    support: float = None
    lift: float = None

    @classmethod
    def from_binary(cls, label, attributes, values, cutpoints, **scores):
        '''
        Translates a rule over binary attributes into the original ones.

        Binary attribute i is True when X[:, attribute] <= value, where
        (attribute, value) is cutpoints[i]. Conditions made redundant by a
        stricter one are dropped.
        '''
        strictest = {}

        for i, is_true in zip(attributes, values):
            attribute, value = cutpoints[i]
            key = (int(attribute), '<=' if is_true else '>')
            pick = min if is_true else max
            strictest[key] = pick(float(value), strictest.get(key, float(value)))

        return cls(label, tuple(Condition(*key, value) for key, value in strictest.items()), **scores)

    def covers(self, X):
        ''' Boolean mask with the rows of X that satisfy every condition '''
        mask = np.ones(len(X), dtype=bool)

        for condition in self.conditions:
            mask &= condition.covers(X)

        return mask

    def describe(self, feature_names=None):
        ''' LABEL -> CONDITION_1 AND CONDITION_2 AND CONDITION_n '''
        return f'{self.label} \u2192 ' + ' AND '.join(c.describe(feature_names) for c in self.conditions)

    def __str__(self):
        return self.describe()
