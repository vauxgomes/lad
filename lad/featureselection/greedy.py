import numpy as np


class GreedySetCover():
    '''
    Selects columns until every pair of instances of different classes that can
    be separated is separated, always taking the one that separates most pairs.
    '''

    def __init__(self):
        self._selected = []

    def get_selected(self):
        return np.array(self._selected, dtype=int)

    def fit(self, Xbin, y):
        self._selected.clear()
        labels = np.unique(y, return_inverse=True)[1]
        cells = np.zeros(len(labels), dtype=int)

        # There are no columns when no cutpoint could be created
        while Xbin.shape[1]:
            separated = self._count_separated(Xbin, labels, cells)
            best = np.argmax(separated)

            if separated[best] == 0:
                break

            cells = np.unique(2*cells + Xbin[:, best], return_inverse=True)[1]
            self._selected.append(best)

        self._selected.sort()

    def transform(self, Xbin):
        return Xbin[:, self._selected]

    def fit_transform(self, Xbin, y):
        self.fit(Xbin, y)
        return self.transform(Xbin)

    @staticmethod
    def _count_separated(Xbin, labels, cells):
        '''
        Pairs that each column would separate, among those not separated yet.

        Instances in the same cell are equal in every selected column. A column
        separates the pairs with one instance on each side of it, except those
        of the same class.
        '''
        order = np.lexsort((labels, cells))
        new_cell = np.diff(cells[order], prepend=-1) != 0
        new_group = new_cell | (np.diff(labels[order], prepend=-1) != 0)

        def count_pairs(starts):
            starts = np.flatnonzero(starts)
            sizes = np.diff(starts, append=len(order))
            true = np.add.reduceat(Xbin[order], starts, axis=0, dtype=np.int64)

            return (true*(sizes[:, None] - true)).sum(axis=0)

        return count_pairs(new_cell) - count_pairs(new_group)
