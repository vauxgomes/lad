import numpy as np


def binarize(X, cutpoints):
    ''' One column for each (attribute, value): True when attribute <= value '''
    Xbin = np.empty((len(X), len(cutpoints)), dtype=bool)

    for i, (attribute, value) in enumerate(cutpoints):
        Xbin[:, i] = X[:, attribute] <= value

    return Xbin


class CutpointBinarizer():
    '''
    Turns numeric attributes into binary ones.

    A cutpoint is created halfway between two consecutive values of an attribute
    when the classes change from one to the other. Each cutpoint becomes a
    column that is True when the attribute is lower than or equal to it.

    Attributes
    ----------
    tolerance: float
        Values that differ by this much or less are not separated.
    '''

    def __init__(self, tolerance=0.0):
        self._tolerance = tolerance
        self._cutpoints = {}

    def get_cutpoints(self):
        ''' {column: (attribute, value)} '''
        return self._cutpoints

    def fit(self, X, y):
        self._cutpoints.clear()

        classes, labels = np.unique(y, return_inverse=True)

        for attribute, column in enumerate(X.T):
            values, rows = np.unique(column, return_inverse=True)

            # Which classes have each value
            has = np.zeros((len(values), len(classes)), dtype=bool)
            has[rows, labels] = True

            # A value shared by classes is always separated from the previous one
            changed = (has[1:].sum(axis=1) > 1) | (has[1:] != has[:-1]).any(axis=1)
            gaps = values[1:] - values[:-1]
            middles = values[:-1] + gaps/2.0

            for value in middles[changed & (gaps > self._tolerance)]:
                self._cutpoints[len(self._cutpoints)] = (attribute, value)

        return self._cutpoints

    def transform(self, X):
        return binarize(X, self._cutpoints.values())

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)
