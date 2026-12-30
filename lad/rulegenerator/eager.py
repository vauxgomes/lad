import numpy as np

from lad.rule import Rule
from lad.rulegenerator.boosting import get_boosted_weights
from lad.rulegenerator.coverage import CoverageIndex

CRITERIA = ('purity', 'discrepancy', 'coverage')
WEIGHTINGS = ('frequency', 'boosting')


class MaxPatterns():
    '''
    Eager rule generator: builds one rule for each distinct training instance
    and predicts by weighted vote.

    A rule starts with every condition of its instance. Conditions are removed
    one at a time while the purity stays at the minimum or above it.

    The criterion chooses, among the conditions that can be removed, the one
    that leaves the best rule. The first condition wins the remaining ties.

    - purity: highest purity, then lowest discrepancy
    - discrepancy: lowest discrepancy, then highest purity (experimental)
    - coverage: most covered instances of the class, then highest purity

    The weighting gives the weight of the vote of each rule.

    - frequency: fraction of the instances of its class that generated it
    - boosting: learned in n_rounds rounds; rules never chosen are dropped

    Attributes
    ----------
    rules_: list of Rule
        The rules, sorted by label.
    '''

    def __init__(self, binarizer, selector, purity, criterion='purity', weighting='frequency', n_rounds=10):
        self._min_purity = purity
        self._criterion = criterion
        self._weighting = weighting
        self._n_rounds = n_rounds

        cutpoints = binarizer.get_cutpoints()
        self._cutpoints = [cutpoints[i] for i in selector.get_selected()]

    def fit(self, Xbin, y):
        index = CoverageIndex(Xbin, y)
        self._classes = index.classes
        self._frequencies = index.totals/index.totals.sum()

        generated = {}  # (label, attributes, values): number of instances
        purities = {}

        for instance, repetitions in zip(index.rows, index.weights.sum(axis=1)):
            attributes, purity, label = self._prune(index, instance)
            key = (label, tuple(attributes), tuple(instance[attributes]))

            generated[key] = generated.get(key, 0) + repetitions
            purities[key] = purity

        if self._weighting == 'boosting':
            weights = self._get_boosted_weights(index, generated)
        else:
            weights = self._get_frequencies(generated)

        self.rules_ = [
            Rule.from_binary(*key, self._cutpoints, weight=float(weight), purity=purities[key])
            for key, weight in zip(generated, weights) if weight > 0]
        self.rules_.sort(key=lambda rule: rule.label)

        return self

    def predict(self, X):
        return self._classes[self._vote(X).argmax(axis=1)]

    def predict_proba(self, X):
        votes = self._vote(X)

        return votes/votes.sum(axis=1, keepdims=True)

    def _vote(self, X):
        ''' Weight of the rules that cover each instance, by class '''
        votes = np.zeros((len(X), len(self._classes)))

        for rule in self.rules_:
            votes[rule.covers(X), np.searchsorted(self._classes, rule.label)] += rule.weight

        # Without rules, what is left is the frequency of the classes
        votes[~votes.any(axis=1)] = self._frequencies

        return votes

    @staticmethod
    def _get_frequencies(generated):
        ''' Fraction of the instances of the class of each rule that generated it '''
        totals = {}

        for (label, *_), n in generated.items():
            totals[label] = totals.get(label, 0) + n

        return [n/totals[label] for (label, *_), n in generated.items()]

    def _get_boosted_weights(self, index, generated):
        covered = np.array([(index.rows[:, list(attributes)] == values).all(axis=1)
                            for _, attributes, values in generated])
        columns = np.searchsorted(index.classes, [label for label, *_ in generated])

        return get_boosted_weights(covered, columns, index.weights, self._n_rounds)

    def _prune(self, index, instance):
        ''' Attributes kept in the rule of an instance, its purity and label '''
        search = index.search(instance)
        attributes, coverages, distances = search.candidates()

        while len(attributes) > 1:
            purities = coverages.max(axis=1)/coverages.sum(axis=1)
            pure = np.flatnonzero(purities >= self._min_purity)

            if len(pure) == 0:
                break

            best = self._choose(index.totals, purities[pure], coverages[pure], distances[pure])
            search.remove(attributes[pure[best]])
            attributes, coverages, distances = search.candidates()

        coverage = search.coverage

        return attributes, coverage.max()/coverage.sum(), index.classes[np.argmax(coverage)]

    def _choose(self, totals, purities, coverages, distances):
        ''' Position of the best candidate '''
        if self._criterion == 'coverage':
            order = -coverages.max(axis=1), -purities
        else:
            order = -purities, self._get_discrepancies(totals, coverages, distances)

            if self._criterion == 'discrepancy':
                order = order[::-1]

        # The last key of lexsort is the first to be compared
        return np.lexsort(order[::-1])[0]

    @staticmethod
    def _get_discrepancies(totals, coverages, distances):
        '''
        Ratio, for each candidate, between the average distances to the
        uncovered instances of its class and of the others
        '''
        candidates, labels = np.arange(len(coverages)), coverages.argmax(axis=1)
        uncovered = totals - coverages

        same_distance, same_count = distances[candidates, labels], uncovered[candidates, labels]
        other_distance, other_count = distances.sum(axis=1) - same_distance, uncovered.sum(axis=1) - same_count

        average_same = np.maximum(1, same_distance)/np.maximum(1, same_count)
        average_others = np.maximum(1, other_distance)/np.maximum(1, other_count)

        return average_same/average_others
