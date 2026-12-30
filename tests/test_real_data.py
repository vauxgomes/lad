import numpy as np
import pandas as pd

from real_data import prepare


def test_prepare_gives_numbers_without_missing_values_nor_rare_classes():
    data = pd.DataFrame({'number': [1.0, 2, 3, 4, 5, 6, np.nan], 'text': list('abababa')})
    X, y = prepare(data, pd.Series(['x']*5 + ['rare', 'x'], dtype='category'))

    assert X.tolist() == [[1, 0], [2, 1], [3, 0], [4, 1], [5, 0]]
    assert y.tolist() == ['x']*5
