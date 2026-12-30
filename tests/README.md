# Tests

```sh
$ python -m pip install -e ".[dev]"
$ python -m pytest tests
```

| File | What it covers |
| -- | -- |
| `test_cutpoint.py` | Creation of the binary cutpoints |
| `test_greedy.py` | Selection of the cutpoints |
| `test_coverage.py` | Coverage index, compared with the direct calculation |
| `test_eager.py`, `test_lazy.py` | Rules, scores and predictions of each mode |
| `test_boosting.py` | Weights learned by boosting, and the rules it chooses in each mode |
| `test_rule.py` | Conditions and rules |
| `test_classifier.py` | `LADClassifier`, edge cases, golden files and scikit-learn conventions |
| `test_next_tag.py` | Script that decides the tag of a new version |
| `test_report.py` | Report that compares the code with the last tag, and the scripts that feed it |
| `test_real_data.py` | Preparation of the public datasets of the benchmark |
| `conftest.py` | Shared fixtures and `get_rules`, the only code that knows how rules are stored |

The scikit-learn conventions take most of the 30 seconds of the suite. To skip them, use
`-k 'not conventions'`.

Known bugs are marked with `xfail(strict=True)`. When one is fixed its test starts to fail, and the
mark must be removed.

## Golden files

`golden/*.json` holds the rules, scores and predictions for Iris and Wine. They must not change
when the code is refactored or optimized: a difference there is a bug.

Update them only when the algorithm changes on purpose, and explain the difference in the spec that
changed it:

```sh
$ python -m pytest tests --update-golden
$ git diff tests/golden
```
