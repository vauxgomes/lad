''' Reference of the lazy mode, with the smoothing chosen inside the training set '''

from functools import partial

from lad import LADClassifier

BASELINE = 'lazy'
GRID = [{'smoothing': smoothing} for smoothing in (0, 0.5, 1, 2, 5, 10)]
build = partial(LADClassifier, mode='lazy')
