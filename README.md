![Header](img/header.png)

# Summary
 - [Project](#project)
   - [Description](#description)
   - [Related publications](#related-publications)
 - [Example](#example)
 - [Installation](#installation)
 - [Citation](#citation)


# Project

This is an open source implementation of the Logical Analysis of Data (LAD) Algorithm.

### Description

Logical Analysis of Data (LAD) is a rule-based machine learning algorithm based on ideas from Optimization and Boolean Function Theory. The LAD methodology was originally conceived by Peter L. Hammer, from Rutgers University, and has been described and developed in a number of papers since the late 80's. It has also been applied to classification problems arising in areas such as Medicine, Economics, and Bioinformatics. A list with representative publications about LAD will be made available here shortly.

LAD algorithm consists of dectecting hidden patterns capable of distinguishing observations in one class from all the other observations. The patterns are human readable which are used for reasoning of the decisions made by the classifier. 

> A Java implementation of a binary LAD classifier can be found [here](https://lia.ufc.br/~tiberius/lad/downloads.htm).

### Related publications
 - **Maximum Patterns in Datasets**. Bonates, T.O., P.L. Hammer, A. Kogan. Discrete Applied Mathematics, vol. 156(6), 846-861, 2008. [Link](https://www.sciencedirect.com/science/article/pii/S0166218X07002089)
 
 - **An Implementation of Logical Analysis of Data**. Boros, E., P.L. Hammer, T. Ibaraki, A. Kogan, E. Mayoraz, I. Muchnik. IEEE Transactions on Knowledge and Data Engineering, vol 12(2), 292-306, 2000. [Link](https://ieeexplore.ieee.org/abstract/document/842268?casa_token=y2NyWCbn7SsAAAAA:LCrKLdntpx-5GRNVdtU4F-Cnfs4VqsfWZTspa_yvgy_acfHvZjoZt_ZXKtHAOdiZGioUiNAN6m4FwQ)

 - **Classificação Supervisionada de Dados via Otimização e Funções Booleanas**. Gomes, V.S.D., T. O. Bonates. Anais do II Workshop Técnico-Científico de Computação, p.21-27, Mossoró, RN, Brazil, 2011.

 - **Improved Boosting Algorithms Using Confidence-rated Predictions**. Schapire, R.E., Y. Singer. Machine Learning, vol. 37(3), 297-336, 1999. Used by `weighting='boosting'`. [Link](https://doi.org/10.1023/A:1007614523901)

 - **A Simple, Fast, and Effective Rule Learner**. Cohen, W.W., Y. Singer. Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-99), 1999. Used by `weighting='boosting'`. [Link](https://aaai.org/papers/049-aaai99-049-a-simple-fast-and-effective-rule-learner/)

 - **Boosted Lazy Associative Classifier**. Gomes, V.S.D. Master's dissertation, Universidade Federal de Minas Gerais, Belo Horizonte, MG, Brazil, 2017. The BLACk algorithm, followed by `mode='lazy'` with `weighting='boosting'`. [Link](https://hdl.handle.net/1843/SLSC-BBZNAY) [Code](https://github.com/vauxgomes/black)

# Example
As the code was implemented following sklean's classifiers documentation, its usage is quite straightforward. See the code below.

```py
from lad import LADClassifier

from sklearn import datasets
from sklearn.model_selection import cross_val_score

# Dataset
X, y = datasets.load_iris(return_X_y=True)

# Classifier
lad = LADClassifier()

# CV
scores = cross_val_score(lad, X, y, cv=10, scoring="accuracy")
```

### Reading the rules

`print(lad)` shows the rules, with the names of the columns when the classifier is fitted with a
DataFrame. They are also available as objects:

```py
lad.fit(X, y)

for rule in lad.rules_:
    print(rule.label, rule.weight, rule.purity)

    for condition in rule.conditions:
        print(condition.attribute, condition.operator, condition.value)

    rule.covers(X)  # which instances satisfy the rule
```

With `mode='lazy'` the rules are created by `predict`, so `rules_` starts empty and holds the rules
used since `fit`. They have `confidence`, `support` and `lift` instead of `weight` and `purity`.

`predict_proba` returns the votes of the rules divided by their total. They show how much the rules
agree, but are not calibrated probabilities; wrap the classifier in scikit-learn's
`CalibratedClassifierCV` when you need them. The highest value is
always the class given by `predict`.

For a smaller set of rules, use `weighting='boosting'`: it learns the weights of the eager rules and
drops the ones it does not need. It may cost some accuracy and makes `predict_proba` less reliable;
see the [comparison](benchmarks/README.md#boosting-of-the-weights-in-the-eager-mode). Choose
`n_rounds` and `purity` by cross-validation inside the training set.

With `mode='lazy'`, it combines up to `max_conditions` conditions of each instance and explains the
prediction with a few short rules, which also have a `weight`. It was more accurate in the
[comparison](benchmarks/README.md#boosting-in-the-lazy-mode), but only with `n_rounds` and
`max_conditions` chosen inside the training set, and `predict` is slower.

When one class is much rarer than the others, or the data is noisy, choose `purity` (eager) by
cross-validation inside the training set. In the lazy mode, `smoothing` makes rules supported by few
instances count less, but it may give up the rare class. See the
[comparison](benchmarks/README.md#below-the-most-frequent-class).

Please, refer to the [examples.py](examples.py) file for another example.

# Installation

Choose one of the following in order to install this classifier.

Requires Python 3.12 or newer. NumPy and scikit-learn are installed automatically.

1. Clone this repository and install it:

    ```sh
    $ git clone https://github.com/vauxgomes/lad.git
    ```
    ```sh
    $ cd lad
    $ python -m pip install .
    ```

2. Install it with pip:

    ```sh
    $ python -m pip install git+https://github.com/vauxgomes/lad.git
    ```

To work on the code, install it in editable mode with the development tools and run the tests:

```sh
$ python -m pip install -e ".[dev]"
$ python -m pytest tests
```


# Citation

In case you want to cite this project:

```bibtex
@software{V.S.D. Gomes,
    author = {Gomes, Vaux Sandino Diniz},
    month = {12},
    title = {{Logical Analysis of Data a Python Implementation}},
    version = {0.7.0},
    year = {2026}
}
```