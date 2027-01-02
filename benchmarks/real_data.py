'''
Public datasets from https://www.openml.org, downloaded once and kept in the
folder of scikit-learn (~/scikit_learn_data).
'''

import numpy as np
from sklearn.datasets import fetch_openml

# With this version of each one, the data never changes
VERSION = 1

NAMES = ['balance-scale', 'banknote-authentication', 'blood-transfusion-service-center', 'diabetes', 'ecoli', 'glass',
         'haberman', 'heart-statlog', 'ionosphere', 'seeds', 'sonar', 'tic-tac-toe', 'vehicle', 'vertebra-column']

# Name: version. Kept apart to confirm a result, so no model may run on them before that: screen.py refuses
# them without --reserved. They are every dataset of the OpenML-CC18 collection that is not in NAMES and has,
# after prepare, 100 to 2,000 instances, up to 30 attributes and 2 to 10 classes. The exception is wdbc, which
# is the same data as cancer30
RESERVED = {'analcatdata_dmft': 1, 'breast-w': 1, 'car': 3, 'climate-model-simulation-crashes': 4, 'cmc': 1,
            'credit-approval': 1, 'credit-g': 1, 'dresses-sales': 2, 'eucalyptus': 1, 'ilpd': 1, 'kc2': 1,
            'mfeat-morphological': 1, 'pc1': 1, 'steel-plates-fault': 3}

MIN_INSTANCES = 5  # of each class, one for each fold


def prepare(data, target):
    ''' Numeric attributes, without missing values nor classes too small for the folds '''
    X = np.column_stack([data[name] if data[name].dtype.kind in 'fiu' else data[name].astype('category').cat.codes
                         for name in data]).astype(float)
    y = np.array(target.astype(str).tolist())

    complete = ~np.isnan(X).any(axis=1)
    X, y = X[complete], y[complete]

    classes, counts = np.unique(y, return_counts=True)
    kept = np.isin(y, classes[counts >= MIN_INSTANCES])

    return X[kept], y[kept]


def load_real(name):
    dataset = fetch_openml(name, version=RESERVED.get(name, VERSION), as_frame=True, parser='auto')
    return prepare(dataset.data, dataset.target)
