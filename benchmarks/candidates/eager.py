''' Reference of the eager mode, with the minimum purity chosen inside the training set '''

from functools import partial

from lad import LADClassifier

BASELINE = 'eager'
GRID = [{'purity': purity} for purity in (0.95, 0.9, 0.8, 0.7)]
build = partial(LADClassifier, mode='eager')
