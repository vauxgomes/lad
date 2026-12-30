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
    dataset = fetch_openml(name, version=VERSION, as_frame=True, parser='auto')
    return prepare(dataset.data, dataset.target)
