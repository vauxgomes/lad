import numpy as np


class CoverageIndex():
    '''
    Binary training set, grouped to answer coverage questions quickly.

    It holds no search state, so any number of searches can share it.

    Parameters
    ----------
    Xbin: array of shape (n_instances, n_attributes)
        Binary training instances.

    y: array of shape (n_instances,)
        Their labels.

    sample_weight: array of shape (n_instances,), optional
        Their weights. (Default = 1 for every instance)

    Attributes
    ----------
    classes: array of shape (n_classes,)
        The sorted labels, in the order of the columns of every result.

    rows: array of shape (n_rows, n_attributes)
        The distinct instances, sorted.

    weights: array of shape (n_rows, n_classes)
        Total weight of the instances of each class that are equal to each row.

    totals: array of shape (n_classes,)
        Total weight of each class.
    '''

    def __init__(self, Xbin, y, sample_weight=None):
        self.rows, row = np.unique(np.asarray(Xbin, dtype=bool), axis=0, return_inverse=True)
        self.classes, label = np.unique(y, return_inverse=True)

        # The shape of the inverse with an axis depends on the version of numpy
        cell = row.reshape(-1)*len(self.classes) + label
        shape = len(self.rows), len(self.classes)

        if sample_weight is None:
            sample_weight = np.ones(len(cell))

        self.weights = np.bincount(cell, sample_weight, minlength=shape[0]*shape[1]).reshape(shape)
        self.totals = self.weights.sum(axis=0)

    def search(self, instance):
        ''' Starts the search of a rule that covers the instance, seen in training or not '''
        return RuleSearch(self, instance)


class RuleSearch():
    '''
    Rule being simplified: starts with every condition of an instance and loses
    one at a time.

    It tells what each removal would do, but the choice belongs to the caller.
    The arrays it returns must not be changed.

    Attributes
    ----------
    coverage: array of shape (n_classes,)
        Weight covered by the current conditions, by class.
    '''

    def __init__(self, index, instance):
        self._weights = index.weights
        self._differs = index.rows != np.asarray(instance, dtype=bool)
        self._distances = self._differs.T.astype(float) @ index.weights

        # Active conditions that each row violates: the rule covers those with 0
        self._violations = self._differs.sum(axis=1)
        self._active = np.ones(index.rows.shape[1], dtype=bool)
        self._candidates = None

        self.coverage = index.weights[self._violations == 0].sum(axis=0)

    def candidates(self):
        '''
        Effect of removing each active condition.

        Returns
        -------
        attributes: array of shape (n_active,)
            The active conditions, in ascending order.

        coverage: array of shape (n_active, n_classes)
            Weight covered without each condition, by class.

        distances: array of shape (n_active, n_classes)
            Sum of the weighted distances from the instance to the training set
            without each condition, by class. The distance is the number of
            violated conditions, so covered instances add nothing.
        '''
        if self._candidates is None:
            attributes = np.flatnonzero(self._active)

            # A removal only adds the rows that violate that condition alone
            single = self._violations == 1
            gains = self._differs[single][:, attributes].T.astype(float) @ self._weights[single]

            distances = self._distances[attributes]
            self._candidates = (
                attributes, self.coverage + gains, distances.sum(axis=0) - distances)

        return self._candidates

    def remove(self, attribute):
        ''' Removes an active condition '''
        attributes, coverage, _ = self.candidates()
        position = np.flatnonzero(attributes == attribute)

        if len(position) == 0:
            raise ValueError(f'condition {attribute!r} is not active')

        self.coverage = coverage[position[0]]
        self._violations = self._violations - self._differs[:, attribute]
        self._active[attribute] = False
        self._candidates = None
