'''
References:
https://scikit-learn.org/stable/developers/develop.html
'''

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from lad.binarizer.cutpoint import CutpointBinarizer
from lad.featureselection.greedy import GreedySetCover
from lad.rulegenerator.eager import CRITERIA, WEIGHTINGS, MaxPatterns
from lad.rulegenerator.lazy import LazyPatterns

try:
    from sklearn.utils.validation import validate_data
except ImportError:  # scikit-learn < 1.6
    def validate_data(estimator, *args, **kwargs):
        return estimator._validate_data(*args, **kwargs)

__author__ = 'Vaux Gomes'


class LADClassifier(ClassifierMixin, BaseEstimator):
    '''
    LAD Classifier

    Numeric attributes are turned into binary ones by cutpoints, a small set of
    cutpoints that separates the classes is selected, and rules are built over
    them.

    The eager mode follows the Maximized Prime Patterns heuristic described in
    the "Maximum Patterns in Datasets" paper. It generates one pattern (rule)
    per observation, while attempting to: (i) maximize the coverage of other
    observations belonging to the same class, and (ii) prevent the coverage of
    too many observations from outside that class. The lazy mode builds a rule
    for each instance when it is classified.

    Parameters
    ----------
    tolerance: float
        Tolerance for cutpoint generation. A cutpoint is only created between
        two values that differ by more than this. (Default = 0.0)

    purity: float
        Minimum purity of the eager rules, in the interval (0, 1]: fraction of
        the training instances covered by a rule that belong to its class. A
        rule can only be below it when identical instances have different
        classes. (Default = 0.95)

    mode: str
        When the rules are generated: 'eager', in fit, or 'lazy', in predict.
        (Default = 'eager')

    criterion: str
        What the eager rules favor when a condition is removed: 'purity',
        'discrepancy' (closer to the instances of the class than to the others)
        or 'coverage' (more instances of the class). The minimum purity is
        respected in every case. 'discrepancy' is experimental and may be
        removed. (Default = 'purity')

    weighting: str
        How the eager rules get the weight of their votes: 'frequency', the
        fraction of the training instances of the class that generated the
        rule, or 'boosting', learned from the errors of the other rules. With
        'boosting', the rules without weight leave the model. In the lazy mode,
        'frequency' uses only the best rule, and 'boosting' chooses and weighs
        several, among the combinations of conditions of each instance.
        (Default = 'frequency')

    n_rounds: int
        Maximum number of boosting rounds. Each one adds weight to one rule, so
        it also limits the number of rules. Choose it by cross-validation inside
        the training set, along with purity or max_conditions. Ignored when
        weighting is 'frequency'. (Default = 10)

    max_conditions: int
        Maximum number of conditions that boosting combines in a rule of the
        lazy mode. The number of combinations, and the time of predict, grow
        fast with it. Ignored in the other cases. (Default = 3)

    smoothing: float
        How much the lazy mode distrusts rules supported by few instances: the
        confidence is mixed with the frequency of the class, as if this number
        of instances was added to the ones covered by the rule. High values
        favor the most frequent class. Choose it by cross-validation inside the
        training set. Ignored in the eager mode and with boosting.
        (Default = 0, the confidence itself)

    Attributes
    ----------
    classes_: array
        The classes, in the order of the columns of predict_proba.

    rules_: list of lad.rule.Rule
        The rules, sorted by label. In the lazy mode, the rules used in every
        prediction since fit.

    model_: MaxPatterns or LazyPatterns
        The rule generator.
    '''

    def __init__(self, tolerance=0.0, purity=0.95, mode='eager', criterion='purity',
                 weighting='frequency', n_rounds=10, max_conditions=3, smoothing=0):
        self.tolerance = tolerance
        self.purity = purity
        self.mode = mode
        self.criterion = criterion
        self.weighting = weighting
        self.n_rounds = n_rounds
        self.max_conditions = max_conditions
        self.smoothing = smoothing

    def fit(self, X, y):
        if self.mode not in ('eager', 'lazy'):
            raise ValueError(f"mode must be 'eager' or 'lazy', got {self.mode!r}")

        if not 0 < self.purity <= 1:
            raise ValueError(f'purity must be in the interval (0, 1], got {self.purity!r}')

        if self.criterion not in CRITERIA:
            raise ValueError(f'criterion must be one of {CRITERIA}, got {self.criterion!r}')

        if self.weighting not in WEIGHTINGS:
            raise ValueError(f'weighting must be one of {WEIGHTINGS}, got {self.weighting!r}')

        for name in ('n_rounds', 'max_conditions'):
            value = getattr(self, name)

            if not isinstance(value, Integral) or value < 1:
                raise ValueError(f'{name} must be a positive integer, got {value!r}')

        if not isinstance(self.smoothing, Real) or not 0 <= self.smoothing < np.inf:
            raise ValueError(f'smoothing must be a finite number, 0 or more, got {self.smoothing!r}')

        X, y = validate_data(self, X, y)
        check_classification_targets(y)
        self.classes_ = np.unique(y)

        binarizer = CutpointBinarizer(self.tolerance)
        selector = GreedySetCover()
        Xbin = selector.fit_transform(binarizer.fit_transform(X, y), y)

        if self.mode == 'eager':
            self.model_ = MaxPatterns(
                binarizer, selector, self.purity, self.criterion, self.weighting, self.n_rounds)
        else:
            self.model_ = LazyPatterns(
                binarizer, selector, self.weighting, self.n_rounds, self.max_conditions, self.smoothing)

        self.model_.fit(Xbin, y)

        return self

    def predict(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)

        return self.model_.predict(X)

    def predict_proba(self, X):
        '''
        Votes of the rules for each class, divided by their total. They are not
        calibrated probabilities: use CalibratedClassifierCV when that matters.

        In the eager mode, the vote of a class is the weight of its rules that
        cover the instance. An instance without rules gets the frequency of the
        classes in the training set. In the lazy mode, it is the confidence of
        the best rule of the class, with Laplace's correction: (correct + 1) /
        (covered + number of classes). With boosting, the vote is the total
        weight of the rules chosen for the class, in both modes.

        The highest value is always the class given by predict. When the
        correction prefers another class, the two exchange their votes.
        '''
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)

        return self.model_.predict_proba(X)

    @property
    def rules_(self):
        check_is_fitted(self)
        return list(self.model_.rules_)

    def __str__(self):
        ''' The rules, with the names of the attributes when they are known '''
        if not hasattr(self, 'model_'):
            return repr(self)

        names = getattr(self, 'feature_names_in_', None)
        lines = [f'{type(self.model_).__name__} Set of Rules [{len(self.rules_)}]:']

        return '\n'.join(lines + [rule.describe(names) for rule in self.rules_])
