from itertools import combinations

import numpy as np

from lad.binarizer.cutpoint import binarize
from lad.rule import Rule
from lad.rulegenerator.boosting import get_boosted_weights
from lad.rulegenerator.coverage import CoverageIndex

# Votes kept to answer repeated instances; the least recently used leaves first
CACHE_SIZE = 10_000


class LazyPatterns():
    '''
    Lazy rule generator: builds the rules when an instance is classified.

    For each class, a rule starts with every condition of the instance.
    Conditions are removed one at a time while the confidence, the support or
    the lift improves, in this order. The best rule gives the prediction.

    With smoothing, the confidence is replaced by the m-estimate, (correct +
    smoothing*frequency)/(covered + smoothing), so that a rule supported by few
    instances is worth less. The rules still show their real confidence.

    With boosting, the candidates are every combination of up to max_conditions
    conditions of the instance, for every class. The boosting chooses some of
    them in n_rounds rounds, and the class with the highest total weight wins.
    It runs again for each instance, only with the rules that cover it.

    The result depends only on the binary instance, so it is kept and reused
    when an equal one appears again. This cache has a limit and is not pickled.

    Attributes
    ----------
    rules_: list of Rule
        The distinct rules used in every prediction since fit, sorted by label.
        With boosting, the ones that voted for the predicted class. The weight
        of a rule depends on the instance, so it may appear with several.

    References
    ----------
    Gomes, V. S. D. Boosted Lazy Associative Classifier. Master's dissertation,
    Universidade Federal de Minas Gerais, 2017. BLACk: boosting, for each
    instance, over the rules made of its attributes. The mode with boosting
    follows it, with the conditions of LAD.
    '''

    def __init__(self, binarizer, selector, weighting='frequency', n_rounds=10, max_conditions=3, smoothing=0):
        self._weighting = weighting
        self._n_rounds = n_rounds
        self._max_conditions = max_conditions
        self._smoothing = smoothing

        cutpoints = binarizer.get_cutpoints()
        self._cutpoints = [cutpoints[i] for i in selector.get_selected()]

    def fit(self, Xbin, y):
        self._index = CoverageIndex(Xbin, y)
        self._total = len(y)
        self._frequencies = self._index.totals/self._total
        self._cache = {}  # binary instance, as bytes: votes
        self.rules_ = []

        if self._weighting == 'boosting':
            n_attributes = self._index.rows.shape[1]
            sizes = range(1, min(self._max_conditions, n_attributes) + 1)

            # Arrays of shape (n_combinations, size), from the shortest ones
            self._combinations = [np.array(list(combinations(range(n_attributes), size))) for size in sizes]

        return self

    def predict(self, X):
        return self._index.classes[self._vote(X).argmax(axis=1)]

    def predict_proba(self, X):
        votes = self._vote(X)

        return votes/votes.sum(axis=1, keepdims=True)

    def __getstate__(self):
        return {**self.__dict__, '_cache': {}}

    def _vote(self, X):
        ''' Vote for each class, for each instance. The rules used are stored '''
        rows, first, inverse = np.unique(binarize(X, self._cutpoints), axis=0, return_index=True, return_inverse=True)
        votes = np.empty((len(rows), len(self._index.classes)))

        # In the order of the instances, which is the order of the rules
        for i in np.argsort(first):
            votes[i] = self._get_votes(rows[i])

        self.rules_.sort(key=lambda rule: rule.label)

        # The shape of the inverse with an axis depends on the version of numpy
        return votes[inverse.reshape(-1)]

    def _get_votes(self, instance):
        ''' Votes of the instance, from the cache when they are there '''
        key = instance.tobytes()
        votes = self._cache.pop(key, None)

        if votes is None:
            explain = self._explain_with_boosting if self._weighting == 'boosting' else self._explain
            rules, votes = explain(instance)
            self.rules_ += [rule for rule in rules if rule not in self.rules_]

            if len(self._cache) >= CACHE_SIZE:
                del self._cache[next(iter(self._cache))]

        self._cache[key] = votes  # Last position: the most recently used

        return votes

    def _explain(self, instance):
        '''
        Best rule that covers the instance, in a list, and vote for each class. The last
        class wins the ties.

        The vote is the confidence of the best rule of the class with Laplace's
        correction, so that a rule supported by few instances is worth less.
        The class of the best rule always gets the highest vote.
        '''
        best, votes = None, []

        for column in range(len(self._index.classes)):
            attributes, scores, coverage = self._prune(instance, column)
            votes.append((coverage[column] + 1)/(coverage.sum() + len(coverage)))

            if best is None or scores >= best[2]:
                best = column, attributes, scores, coverage

        column, attributes, (confidence, support, lift), coverage = best

        if self._smoothing:
            confidence = self._get_scores(coverage[None], column)[0][0]

        rule = Rule.from_binary(self._index.classes[column], attributes, instance[attributes], self._cutpoints,
                                confidence=confidence, support=support, lift=lift)

        # The correction may prefer another class: they exchange their votes.
        # The factor only decides the exact ties
        highest = np.argmax(votes)
        votes[column], votes[highest] = votes[highest], votes[column]
        votes[column] *= 1 + 1e-9

        return [rule], votes

    def _explain_with_boosting(self, instance):
        '''
        Rules chosen for the class with the most votes, and vote for each class:
        the total weight of its rules. The first class wins the ties. Without
        rules, what is left is the frequency of the classes.
        '''
        candidates, covered = self._combine(instance)
        n_classes = len(self._index.classes)
        columns = np.tile(np.arange(n_classes), len(candidates))
        weights = get_boosted_weights(
            np.repeat(covered, n_classes, axis=0), columns, self._index.weights, self._n_rounds)
        votes = np.bincount(columns, weights, minlength=n_classes)

        if not votes.any():
            return [], self._frequencies

        column = votes.argmax()
        weights = weights[column::n_classes]
        scores = self._get_scores(covered.astype(float) @ self._index.weights, column)
        rules = []

        for i in np.flatnonzero(weights):
            confidence, support, lift = scores[i]
            rules.append(Rule.from_binary(
                self._index.classes[column], candidates[i], instance[candidates[i]], self._cutpoints,
                weight=float(weights[i]), confidence=confidence, support=support, lift=lift))

        return rules, votes

    def _combine(self, instance):
        '''
        Combinations of the conditions of the instance, as arrays of attributes,
        and which rows each one covers. Those that cover nothing are left out,
        and only the first of the shortest is kept for each set of rows.
        '''
        equal = self._index.rows == instance
        none = np.empty((0, len(equal)), dtype=bool)  # With a single class, there are no conditions
        covered = np.concatenate([none] + [equal[:, group].all(axis=2).T for group in self._combinations])

        keys = np.packbits(covered, axis=1)
        _, first = np.unique(keys.view(f'V{keys.shape[1]}').ravel(), return_index=True)
        first = np.sort(first[covered[first].any(axis=1)])

        attributes = [combination for group in self._combinations for combination in group]

        return [attributes[i] for i in first], covered[first]

    def _prune(self, instance, column):
        ''' Attributes kept in the rule of an instance for a class, its scores and coverage '''
        search = self._index.search(instance)
        scores = self._get_scores(search.coverage[None], column, self._smoothing)[0]
        attributes, coverages, _ = search.candidates()

        while len(attributes) > 1:
            candidates = self._get_scores(coverages, column, self._smoothing)
            best = max(range(len(candidates)), key=candidates.__getitem__)

            if candidates[best] <= scores:
                break

            scores = candidates[best]
            search.remove(attributes[best])
            attributes, coverages, _ = search.candidates()

        return attributes, scores, search.coverage

    def _get_scores(self, coverages, column, smoothing=0):
        '''
        Confidence, or its m-estimate, support and lift for a class, for each row
        of coverages
        '''
        counts, covered = coverages[:, column], coverages.sum(axis=1)
        confidences = np.divide(counts, covered, out=np.zeros(len(counts)), where=counts > 0)
        lifts = np.where(counts > 0, confidences/self._frequencies[column], 2)

        if smoothing:
            confidences = (counts + smoothing*self._frequencies[column])/(covered + smoothing)

        return list(zip(confidences, counts/self._total, lifts))
