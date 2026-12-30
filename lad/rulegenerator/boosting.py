import numpy as np

# Differences below this are rounding errors
PRECISION = 12


def get_boosted_weights(covered, columns, counts, n_rounds):
    '''
    Weights of ready-made rules, learned by boosting.

    A rule is a weak classifier that says "it belongs to my class" about the
    instances it covers and abstains on the others. There is a weight for each
    pair (instance, class), as in AdaBoost.MH. In each round, the rule that best
    separates the pairs by their current weights gains weight, and the pairs it
    gets wrong become more important than the ones it gets right. The same rule
    can be chosen again. The first rule wins the ties.

    References
    ----------
    Schapire, R. E., Singer, Y. Improved Boosting Algorithms Using
    Confidence-rated Predictions. Machine Learning, 37(3), 297-336, 1999.
    AdaBoost.MH, the choice of the rule and the smoothing of the weights.

    Cohen, W. W., Singer, Y. A Simple, Fast, and Effective Rule Learner.
    AAAI-99, 1999. SLIPPER: boosting of rules that abstain, with positive
    weights only.

    Parameters
    ----------
    covered: array of bool, of shape (n_rules, n_rows)
        Which distinct training instances each rule covers.

    columns: array of int, of shape (n_rules,)
        Column of counts with the class of each rule.

    counts: array of shape (n_rows, n_classes)
        Number of instances of each class that are equal to each row.

    n_rounds: int
        Maximum number of rounds. It stops before if no rule is right more often
        than wrong.

    Returns
    -------
    weights: array of shape (n_rules,)
        Never negative. It is 0 for the rules that were not chosen.
    '''
    weights = np.zeros(len(covered))
    rules, masks = np.arange(len(covered)), covered.astype(float)
    smoothing = 1/(2*counts.sum())

    # Weight of the pairs in which the instance is of the class, and is not
    same = counts.astype(float)
    other = counts.sum(axis=1, keepdims=True) - same

    for _ in range(n_rounds):
        total = same.sum() + other.sum()
        same, other = same/total, other/total

        right, wrong = (masks @ same)[rules, columns], (masks @ other)[rules, columns]
        candidates = np.flatnonzero(right - wrong > 10**-PRECISION)

        if len(candidates) == 0:
            break

        # Rounded, so that the first rule wins the ties in any computer
        scores = np.round(1 - right - wrong + 2*np.sqrt(right*wrong), PRECISION)
        best = candidates[scores[candidates].argmin()]
        step = np.log((right[best] + smoothing)/(wrong[best] + smoothing))/2

        weights[best] += step
        same[covered[best], columns[best]] *= np.exp(-step)
        other[covered[best], columns[best]] *= np.exp(step)

    return weights
