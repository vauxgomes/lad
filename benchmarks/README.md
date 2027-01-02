# Benchmark

Measures accuracy, log-loss, size of the rule set and time, always on the same cross-validation folds. No
download is needed, except with `--real`. The default profile takes about 20 seconds.

```sh
# Every dataset and mode, with a decision tree and a dummy classifier as references
$ python benchmarks/run.py

# Before and after a change in the code
$ python benchmarks/run.py --out before.json
$ python benchmarks/run.py --out after.json
$ python benchmarks/run.py --compare before.json after.json

# Values of a LADClassifier parameter, each one compared with the first
$ python benchmarks/run.py --mode eager --dataset iris wine --param purity=0.95,0.8,1.0
```

Use `--full` for every dataset that needs no download, with 5 repetitions of the 5 folds; the default
uses only four of them, and repeats only Iris and Wine. `--real` adds the public ones.

## How to read it

- **Look at `better` and `worse`, not only at the average.** They count the folds where accuracy
  changed. A small gain with a balanced count is noise.
- **Do not pick a parameter by its result here**: that would be choosing on the test data. Use
  `GridSearchCV` inside the training set.
- **Balanced** is the average of the accuracy of each class. When one class is rare, accuracy is high even
  for a model that never finds it.
- **Log-loss** measures `predict_proba`: lower is better. A wrong prediction given as certain costs
  36, so a single one weighs a lot in the average of a fold. The votes are not calibrated.
- **Rules:** in the tree, each leaf is a rule. In the lazy mode, only the rules created for the test
  instances of the fold are counted, so the number is not comparable with the eager one.
- **Time** depends on what else the computer is doing. To compare it, run nothing at the same time.
  Accuracy and rules do not change between runs.

## Trying an idea before changing the code

`screen.py` compares a prototype with the current classifier, in the 28 datasets, with 5 repetitions of the
5 folds of this benchmark. The parameters of both are chosen in each fold, with 5 folds inside the training
set. The prototype is a file in [candidates/](candidates/):

```python
# benchmarks/candidates/my_idea.py
BASELINE = 'eager'                                  # or 'lazy': the mode it is compared with
GRID = [{'purity': 0.95}, {'purity': 0.8}]          # up to 24 combinations

def build(**params):                                # a scikit-learn classifier, with rules_
    ...
```

To test variants, give `VARIANTS = {name: (baseline, grid, build)}` in place of the three names. Leave the
current behavior out of the grid; otherwise the comparison would hide in it. The combinations are fitted one
after the other on the same training set, in the same process, so a prototype may keep what they share.

```sh
$ python benchmarks/screen.py --candidate my_idea --quick              # a few datasets, only to find errors
$ python benchmarks/screen.py --candidate my_idea
$ python benchmarks/screen.py --candidate my_idea --select balanced    # chooses by balanced accuracy
```

The unit of the decision is the dataset, with the average of its folds, because the folds reuse the same
data. The test is the paired, one-sided Wilcoxon. A prototype passes by any of these routes:

| Route | Needs | And must not |
| -- | -- | -- |
| Accuracy | Higher accuracy, p < 0.10 | Lose more than 0.3 points of balanced accuracy |
| Size | 20% fewer rules (eager) or conditions per rule (lazy), in the median | Lose more than 0.3 points of accuracy or balanced accuracy |
| Rare class | Higher balanced accuracy, p < 0.10 | Lose more than 1 point of accuracy, or any macro F1 |

- **Passing is not a proof.** With many ideas on the same datasets, some look good by chance. That is why
  other public datasets are reserved in [real_data.py](real_data.py): no model runs on them before the final
  confirmation, and `screen.py` refuses them without `--reserved`.
- **The other metrics are only informative:** MCC, log-loss, AUC, time and, when the smallest class has at
  most half of the instances of the largest, its F2.
- **The references are measured once** and reused until `lad/`, the grid or a library changes, so the times
  may come from different runs. Do not compare them without measuring both again.
- **Everything is saved** in `.results/screen/`, ignored by git: the predictions, the probabilities, the test
  instances and the chosen parameters of each fold. `get_scores` calculates the metrics from them.

## Report before a release

`scripts/report.py` compares the current code with the last tag. GitHub runs it on every push to
`release` and on pull requests to `master`; the report is in the summary of the run, in the Actions
tab, and in its `report` artifact, with the data. To run it on your computer:

```sh
$ git fetch --tags
$ python scripts/report.py                      # writes to report/, ignored by git
$ python scripts/report.py --baseline v0.7.0    # another tag, from v0.7.0 on
```

It takes about a minute. The tag is installed
in a temporary environment, with the same NumPy and scikit-learn; this needs internet access. It runs
the tests with coverage, 800 models on random datasets (`random_models.py`) and this benchmark with
`--full`.

The report starts with the conclusion:

- **Results** says whether any rule, score or prediction changed. When something changed on purpose,
  declare it in [expected_changes.md](expected_changes.md), by mode; the change is still shown.
- **Accuracy** counts the folds that got better and worse. Read it as explained above.
- **Time** is only marked as slower (⚠️) above 25% and 1 ms per fold. Even so, repeat the run before
  concluding anything, because the machines of GitHub vary.

| It fails when | It only warns when |
| -- | -- |
| A test fails | Accuracy is lower |
| Something does not run, or a result is missing | Fit or predict is slower |
| A result changed and was not declared | A declared change was not found |

The `Benchmark` workflow writes the same report from a larger battery: 10,000 random models and the
public datasets. It runs on every push to `release`, apart from the others, because it takes longer
and needs a download, which can fail. To run it on your computer:

```sh
$ python scripts/report.py --real --models 10000
```

Models that use an option the tag does not have are counted, but not compared. A model that changed can
be repeated alone, with the seed and the number shown in the report:

```sh
$ python benchmarks/random_models.py --seed 0 --only 37
```

## Datasets

| Name | Data |
| -- | -- |
| `iris`, `wine` | As in scikit-learn |
| `cancer10` | Breast cancer, first 10 attributes |
| `monk1` | Monk-1, all 432 combinations, with 5% of the labels flipped |

Only with `--full` or by name:

| Name | Data |
| -- | -- |
| `monk2`, `monk3` | The other two Monk's problems, in the same way |
| `cancer30` | Breast cancer, all the attributes |
| `digits3`, `digits5` | Images of the digits 0 to 2 and 0 to 4, with 64 attributes |
| `moons`, `circles` | Two classes with a curved border, in 2 attributes |
| `blobs5` | 5 groups that overlap, one for each class |
| `mixed4` | 4 classes, with useful, redundant and useless attributes |
| `unbalanced` | About 10% of the instances in the second class |

Only with `--real` or by name, 14 public datasets from [OpenML](https://www.openml.org), listed in
[real_data.py](real_data.py). They are downloaded once. Instances with missing values are left out,
and so are classes with fewer than 5 instances.

## Baseline

A development version before 0.7.0, with default parameters, `--full` (25 folds), Python 3.14.6, NumPy 2.5.5 and
scikit-learn 1.10.0, on 2026-12-28.

| Dataset | Model | Accuracy | Rules | Conditions per rule |
| -- | -- | -- | -- | -- |
| iris | eager | 95.1% ± 4.0% | 9.0 | 2.09 |
| | lazy | 94.0% ± 3.9% | 4.9 | 3.13 |
| | tree | 94.4% ± 4.5% | 8.1 | 3.68 |
| | dummy | 33.3% ± 0.0% | | |
| wine | eager | 91.6% ± 4.7% | 9.1 | 2.34 |
| | lazy | 91.4% ± 5.4% | 6.2 | 2.78 |
| | tree | 91.4% ± 4.7% | 8.6 | 3.26 |
| | dummy | 39.9% ± 1.5% | | |
| cancer10 | eager | 93.0% ± 2.9% | 33.2 | 2.48 |
| | lazy | 92.9% ± 2.9% | 21.6 | 5.44 |
| | tree | 91.8% ± 2.6% | 25.8 | 5.32 |
| | dummy | 62.7% ± 0.4% | | |
| monk1 | eager | 90.0% ± 2.7% | 78.7 | 4.85 |
| | lazy | 92.3% ± 2.2% | 44.4 | 4.33 |
| | tree | 80.8% ± 5.1% | 100.4 | 7.96 |
| | dummy | 49.8% ± 0.3% | | |

Average time per fold in the default profile, on the same date:

| Dataset | Eager fit | Lazy fit | Lazy predict |
| -- | -- | -- | -- |
| iris | 27 ms | 4 ms | 17 ms |
| wine | 42 ms | 13 ms | 21 ms |
| cancer10 | 1698 ms | 102 ms | 170 ms |
| monk1 | 1656 ms | 16 ms | 90 ms |

## Pruning criterion of the eager mode

`criterion` chooses which condition leaves the rule, always respecting the minimum `purity`.
Measured with `--full` (25 folds) on 2026-12-28. "Better / worse" counts the folds against
`purity`, for the same dataset and minimum purity. The 5 repetitions reuse the same data, so the
folds are not independent.

| Dataset | Min. purity | Criterion | Accuracy | Rules | Conditions per rule | Better / worse |
| -- | -- | -- | -- | -- | -- | -- |
| iris | 0.8 | `purity` | 94.3% | 7.3 | 1.51 | |
| | | `discrepancy` | 94.1% | 7.7 | 1.56 | 3 / 6 |
| | | `coverage` | 95.2% | 4.8 | 1.46 | 5 / 3 |
| | 0.9 | `purity` | 94.4% | 7.6 | 1.75 | |
| | | `discrepancy` | 94.1% | 7.2 | 1.67 | 2 / 3 |
| | | `coverage` | 94.7% | 4.9 | 1.51 | 4 / 4 |
| | 0.95 | `purity` | 95.1% | 9.0 | 2.09 | |
| | | `discrepancy` | 94.1% | 8.6 | 2.05 | 0 / 6 |
| | | `coverage` | 94.4% | 6.8 | 1.93 | 0 / 4 |
| | 1.0 | `purity` | 94.0% | 11.0 | 2.48 | |
| | | `discrepancy` | 94.0% | 11.0 | 2.48 | 0 / 0 |
| | | `coverage` | 93.9% | 8.8 | 2.44 | 1 / 2 |
| wine | 0.8 | `purity` | 88.0% | 7.1 | 1.62 | |
| | | `discrepancy` | 89.2% | 7.6 | 1.68 | 11 / 5 |
| | | `coverage` | 86.4% | 6.9 | 1.71 | 4 / 8 |
| | 0.9 | `purity` | 91.3% | 7.9 | 1.99 | |
| | | `discrepancy` | 90.8% | 8.9 | 2.01 | 8 / 11 |
| | | `coverage` | 89.6% | 7.8 | 2.02 | 3 / 7 |
| | 0.95 | `purity` | 91.6% | 9.1 | 2.34 | |
| | | `discrepancy` | 91.4% | 9.7 | 2.37 | 3 / 4 |
| | | `coverage` | 90.9% | 8.2 | 2.37 | 2 / 6 |
| | 1.0 | `purity` | 91.8% | 10.4 | 2.64 | |
| | | `discrepancy` | 91.8% | 10.4 | 2.64 | 0 / 0 |
| | | `coverage` | 91.6% | 8.4 | 2.63 | 1 / 4 |
| cancer10 | 0.8 | `purity` | 91.4% | 14.8 | 1.31 | |
| | | `discrepancy` | 91.0% | 13.3 | 1.29 | 6 / 12 |
| | | `coverage` | 90.9% | 6.6 | 1.43 | 11 / 12 |
| | 0.9 | `purity` | 92.4% | 20.7 | 2.00 | |
| | | `discrepancy` | 92.1% | 20.0 | 2.01 | 8 / 10 |
| | | `coverage` | 91.6% | 14.1 | 2.16 | 6 / 15 |
| | 0.95 | `purity` | 93.0% | 33.2 | 2.48 | |
| | | `discrepancy` | 92.7% | 30.4 | 2.58 | 6 / 12 |
| | | `coverage` | 92.6% | 20.3 | 2.84 | 5 / 12 |
| | 1.0 | `purity` | 93.0% | 54.2 | 3.44 | |
| | | `discrepancy` | 93.0% | 54.2 | 3.44 | 0 / 0 |
| | | `coverage` | 92.8% | 39.1 | 3.54 | 5 / 8 |
| monk1 | 0.8 | `purity` | 94.4% | 45.0 | 4.24 | |
| | | `discrepancy` | 90.4% | 68.8 | 4.81 | 1 / 22 |
| | | `coverage` | 93.9% | 26.4 | 4.48 | 4 / 4 |
| | 0.9 | `purity` | 93.7% | 52.6 | 4.83 | |
| | | `discrepancy` | 93.5% | 48.2 | 5.04 | 1 / 4 |
| | | `coverage` | 94.5% | 29.4 | 5.04 | 11 / 1 |
| | 0.95 | `purity` | 90.0% | 78.7 | 4.85 | |
| | | `discrepancy` | 90.2% | 77.4 | 4.89 | 8 / 6 |
| | | `coverage` | 92.7% | 46.2 | 4.84 | 20 / 4 |
| | 1.0 | `purity` | 87.5% | 115.4 | 4.73 | |
| | | `discrepancy` | 87.5% | 115.4 | 4.73 | 0 / 0 |
| | | `coverage` | 88.7% | 73.7 | 4.77 | 17 / 7 |

- **`coverage` gives fewer rules in every case**, usually with slightly longer ones. Accuracy drops
  a little on wine and cancer10 at every minimum purity. On monk1, it is higher from 0.9 up. On
  iris, the result depends on the minimum purity.
- **`discrepancy` rarely helps.** It wins clearly only on wine with 0.8, where `purity` with 0.9 or
  more is still better, and loses clearly on monk1 with 0.8. With 1.0 it is equal to `purity`,
  because every candidate is equally pure. It stays as experimental until a comparison with more
  datasets.

## Boosting of the weights in the eager mode

`weighting='boosting'` learns the weights of the rules that are already built and drops the ones
without weight. Measured on 2026-12-28, on the 25 outer folds of `--full`. In each of them, the
parameters were chosen by `GridSearchCV`, by accuracy, with 5 folds inside the training set:

- `purity` in 0.95, 0.9, 0.8 and 0.7, for both
- `n_rounds` in 5, 10, 20, 50, 100 and 200, for `boosting`

"Better / worse" counts the folds of `boosting` against `frequency`. The default (`frequency` with
`purity=0.95`, no search) is there as a reference. Time is the one of the search and the final fit,
in 6 processes: `boosting` has 6 times more combinations to try.

| Dataset | Weighting | Accuracy | Better / worse | Log-loss | Better / worse | Rules | Conditions per rule | Time |
| -- | -- | -- | -- | -- | -- | -- | -- | -- |
| iris | default | 95.1% ± 4.0% | | 1.42 | | 9.0 | 2.09 | |
| | `frequency` | 94.8% ± 3.9% | | 1.06 | | 8.8 | 1.99 | 0.08 s |
| | `boosting` | 94.3% ± 3.9% | 0 / 4 | 1.32 | 9 / 11 | 5.2 | 1.66 | 0.17 s |
| wine | default | 91.6% ± 4.7% | | 2.35 | | 9.1 | 2.34 | |
| | `frequency` | 91.4% ± 4.6% | | 2.20 | | 8.8 | 2.23 | 0.06 s |
| | `boosting` | 91.0% ± 5.5% | 7 / 9 | 2.40 | 9 / 15 | 5.4 | 1.95 | 0.28 s |
| cancer10 | default | 93.0% ± 2.9% | | 0.98 | | 33.2 | 2.48 | |
| | `frequency` | 93.1% ± 2.6% | | 0.85 | | 29.0 | 2.29 | 0.5 s |
| | `boosting` | 92.3% ± 2.9% | 4 / 15 | 1.56 | 2 / 23 | 9.8 | 2.00 | 2.6 s |
| monk1 | default | 90.0% ± 2.7% | | 1.66 | | 78.7 | 4.85 | |
| | `frequency` | 94.4% ± 2.9% | | 1.28 | | 49.8 | 4.64 | 0.8 s |
| | `boosting` | 94.0% ± 3.4% | 5 / 7 | 1.87 | 4 / 21 | 10.3 | 3.08 | 4.4 s |

- **It gives a smaller model, not a more accurate one.** There are 38% to 79% fewer rules, and they
  are shorter. Accuracy drops 0.4 to 0.8 points. The loss is clear on cancer10; on wine and monk1
  the count is almost balanced.
- **`predict_proba` gets worse in every dataset.** With few rules, it is more common that only one
  class votes, which gives a probability of 1. Up to 2% of the test instances are left without any
  rule and get the most frequent class.
- **The gain of monk1 over the default comes from `purity`**, since `frequency` has it too.
- **Too many rounds hurt when the labels are noisy.** On monk1 with `purity=0.9`, accuracy goes from
  93.7% with 10 rounds to 85.4% with 50 and 76.8% with 200. In the other datasets, little changes
  after 20 rounds.
- **The rounds themselves are cheap:** 10 of them add up to 6 ms to a fit, and 200 add 4 to 26 ms.

## Boosting in the lazy mode

In the lazy mode, `weighting='boosting'` combines the conditions of each instance, up to
`max_conditions` of them, and the boosting chooses and weighs some of these rules. Measured on
2026-12-28, on the 25 outer folds of `--full`.

"Chosen" had its parameters selected in each fold by accuracy, with 5 folds inside the training set:
`n_rounds` in 5, 10, 20, 50 and 100, and `max_conditions` from 1 to 4. "Default" uses 10 rounds and 3
conditions. The mode without boosting has no parameter to choose. "Better / worse" counts the folds
against it, and rules are the ones that explain each prediction.

| Dataset | Boosting | Accuracy | Better / worse | Log-loss | Better / worse | Rules per prediction | Conditions per rule |
| -- | -- | -- | -- | -- | -- | -- | -- |
| iris | no | 94.0% ± 3.9% | | 0.48 | | 1 | 3.00 |
| | chosen | 94.8% ± 3.7% | 8 / 2 | 0.62 | 15 / 10 | 1.7 | 1.71 |
| | default | 94.0% ± 4.0% | 2 / 2 | 0.51 | 17 / 8 | 1.7 | 1.97 |
| wine | no | 91.4% ± 5.4% | | 0.48 | | 1 | 2.81 |
| | chosen | 91.8% ± 4.7% | 8 / 5 | 0.33 | 23 / 2 | 2.0 | 2.07 |
| | default | 92.0% ± 5.1% | 6 / 1 | 0.31 | 24 / 1 | 2.0 | 2.44 |
| cancer10 | no | 92.9% ± 2.9% | | 0.29 | | 1 | 4.43 |
| | chosen | 93.8% ± 2.9% | 15 / 5 | 0.21 | 25 / 0 | 4.2 | 2.31 |
| | default | 94.1% ± 2.4% | 17 / 5 | 0.19 | 25 / 0 | 5.9 | 2.61 |
| monk1 | no | 92.3% ± 2.2% | | 0.58 | | 1 | 4.06 |
| | chosen | 94.1% ± 2.7% | 19 / 2 | 0.65 | 10 / 15 | 3.8 | 3.13 |
| | default | 89.9% ± 3.4% | 5 / 19 | 0.48 | 17 / 8 | 4.6 | 2.74 |

Average time per fold with the default parameters:

| Dataset | Fit, without and with | Predict, without and with |
| -- | -- | -- |
| iris | 2.4 and 3.2 ms | 4.2 and 8.0 ms |
| wine | 11.8 and 10.6 ms | 8.6 and 10.3 ms |
| cancer10 | 72.8 and 61.7 ms | 40.4 and 172.6 ms |
| monk1 | 4.6 and 3.7 ms | 51.5 and 220.4 ms |

- **With chosen parameters, accuracy goes up in every dataset**, by 0.4 to 1.8 points. The count is
  clear on cancer10 and monk1, and weaker on wine.
- **The parameters matter.** With the default ones, monk1 loses 2.4 points: 4 conditions were chosen
  there in almost every fold, and 3 are not enough. Few rounds are usually better: 5 was the most
  common choice in every dataset.
- **Log-loss improves clearly on wine and cancer10.** On iris and monk1, the average with chosen
  parameters is worse.
- **A prediction is explained by 2 to 4 short rules instead of a long one.**
- **`predict` takes up to 4 times longer.** More than 4 conditions were not measured.
- **Against the eager mode** with `purity` chosen in the same way, it ties on iris (5 / 5), is a
  little better on wine (6 / 4) and cancer10 (14 / 9), and worse on monk1 (3 / 8).

## Below the most frequent class

With the default parameters, each mode is less accurate than always answering the most frequent class in
4 of the 28 datasets. The data of these datasets is noisy and, in most of them, one class is rare. Two
remedies were measured on 2026-12-29, on 25 folds of each dataset:

- **Lazy mode:** `smoothing`, chosen among 0, 0.5, 1, 2, 5 and 10
- **Eager mode:** `purity`, chosen among 0.95, 0.9, 0.8 and 0.7

The parameter was chosen in each fold, with 5 folds inside the training set, by accuracy or by balanced
accuracy, the average of the accuracy of each class. Always answering the same class gives a balanced
accuracy of 50% with two classes, however accurate it is.

Average change over the 28 datasets, and folds that got better and worse:

| Mode | Chosen by | Accuracy | Better / worse | Balanced accuracy | Better / worse | Datasets below the most frequent class |
| -- | -- | -- | -- | -- | -- | -- |
| lazy | accuracy | +1.15 | 246 / 107 | -1.30 | 155 / 226 | 4 → 3 |
| | balanced accuracy | +0.30 | 132 / 87 | +0.05 | 130 / 107 | 4 → 4 |
| eager | accuracy | +1.08 | 252 / 87 | -0.45 | 179 / 183 | 4 → 2 |
| | balanced accuracy | +0.67 | 197 / 85 | +0.34 | 187 / 114 | 4 → 4 |

- **With a rare class, use the eager mode and choose `purity` inside the training set.** By accuracy, it
  passes the most frequent class on blood-transfusion and ties on haberman, and still finds part of the
  rare class (balanced accuracy of 57%).
- **`smoothing` does not solve the problem.** Chosen by accuracy, it gets close to the most frequent class
  on blood-transfusion, haberman and unbalanced, but by giving up the rare one: balanced accuracy drops to
  51% or 52%. On diabetes, it drops from 66% to 57%.
- **`smoothing` may help a little when no class is rare:** both measures go up on heart-statlog,
  cancer30, monk1 and iris, however it is chosen. On digits3 and blobs5 they go down a little.
- **Choose by the measure that matters.** By balanced accuracy, there is almost nothing to lose, but
  accuracy stays below the most frequent class in the same number of datasets.
- **monk2 is a different problem:** it needs long rules. A lower `purity` makes the eager mode worse at
  telling the classes apart, and no `smoothing` was ever chosen.
- Using the m-estimate only to prune, or Laplace's correction in its place, was worse than the option that
  stayed in the code.

Accuracy / balanced accuracy, in %. "Better / worse" counts the folds against the default, for each
measure.

<details>
<summary>Lazy mode, with <code>smoothing</code></summary>

| Dataset | Most frequent class | Default | Chosen by accuracy | Better / worse | Chosen by balanced accuracy | Better / worse |
| -- | -- | -- | -- | -- | -- | -- |
| balance-scale | 45.8 | 90.5 / 65.4 | 90.5 / 65.5 | 3 / 1, 3 / 1 | 90.5 / 65.5 | 3 / 1, 3 / 1 |
| banknote-authentication | 55.5 | 98.8 / 98.8 | 98.8 / 98.8 | 0 / 0, 0 / 0 | 98.8 / 98.8 | 0 / 0, 0 / 0 |
| blobs5 | 20.0 | 86.1 / 86.1 | 85.6 / 85.6 | 6 / 8, 6 / 8 | 86.0 / 86.0 | 6 / 7, 6 / 7 |
| blood-transfusion-service-center | 76.2 | 67.4 / 58.4 | 75.8 / 51.3 | 25 / 0, 4 / 21 | 67.9 / 58.6 | 1 / 0, 1 / 0 |
| cancer10 | 62.7 | 92.9 / 92.5 | 93.5 / 92.6 | 9 / 11, 9 / 13 | 93.3 / 92.5 | 7 / 10, 7 / 12 |
| cancer30 | 62.7 | 93.1 / 92.6 | 93.8 / 93.0 | 15 / 4, 15 / 6 | 93.7 / 92.9 | 13 / 3, 13 / 5 |
| circles | 50.0 | 89.3 / 89.3 | 89.3 / 89.3 | 6 / 6, 6 / 6 | 89.1 / 89.1 | 5 / 7, 5 / 7 |
| diabetes | 65.1 | 64.0 / 65.9 | 67.3 / 56.6 | 20 / 4, 0 / 25 | 64.0 / 65.9 | 0 / 0, 0 / 0 |
| digits3 | 33.9 | 96.0 / 96.0 | 95.8 / 95.8 | 0 / 5, 0 / 5 | 95.8 / 95.8 | 0 / 5, 0 / 5 |
| digits5 | 20.2 | 93.3 / 93.3 | 93.1 / 93.1 | 0 / 3, 0 / 3 | 93.1 / 93.1 | 0 / 4, 0 / 4 |
| ecoli | 43.1 | 76.7 / 64.7 | 79.5 / 65.0 | 15 / 2, 12 / 12 | 77.7 / 64.3 | 7 / 1, 5 / 6 |
| glass | 35.5 | 67.4 / 60.0 | 69.7 / 58.2 | 15 / 3, 6 / 13 | 67.7 / 58.7 | 3 / 2, 2 / 3 |
| haberman | 73.5 | 67.3 / 61.8 | 72.7 / 50.6 | 20 / 4, 1 / 24 | 67.4 / 61.7 | 1 / 0, 0 / 1 |
| heart-statlog | 55.6 | 77.3 / 77.4 | 80.1 / 79.1 | 17 / 6, 17 / 8 | 80.3 / 79.5 | 18 / 4, 18 / 6 |
| ionosphere | 64.1 | 82.6 / 78.6 | 82.9 / 78.2 | 9 / 5, 8 / 8 | 82.5 / 78.1 | 4 / 5, 4 / 7 |
| iris | 33.3 | 94.0 / 94.0 | 94.7 / 94.7 | 6 / 1, 6 / 1 | 94.7 / 94.7 | 6 / 1, 6 / 1 |
| mixed4 | 25.0 | 51.0 / 51.1 | 51.9 / 51.9 | 9 / 5, 10 / 5 | 51.9 / 51.9 | 9 / 5, 10 / 5 |
| monk1 | 49.8 | 92.3 / 92.3 | 92.8 / 92.8 | 11 / 3, 11 / 3 | 92.8 / 92.8 | 11 / 3, 11 / 3 |
| monk2 | 67.1 | 79.5 / 70.3 | 79.5 / 70.3 | 0 / 0, 0 / 0 | 79.5 / 70.3 | 0 / 0, 0 / 0 |
| monk3 | 53.2 | 94.1 / 94.2 | 94.2 / 94.2 | 4 / 4, 4 / 4 | 94.3 / 94.3 | 6 / 3, 6 / 3 |
| moons | 50.0 | 92.3 / 92.3 | 92.7 / 92.7 | 8 / 4, 8 / 4 | 92.7 / 92.7 | 8 / 5, 8 / 5 |
| seeds | 33.3 | 91.0 / 91.0 | 91.0 / 91.0 | 6 / 5, 6 / 5 | 91.0 / 91.0 | 6 / 5, 6 / 5 |
| sonar | 53.4 | 72.8 / 72.6 | 73.2 / 72.8 | 7 / 4, 7 / 8 | 73.2 / 72.8 | 7 / 4, 7 / 8 |
| tic-tac-toe | 65.3 | 97.2 / 95.9 | 97.2 / 95.9 | 0 / 0, 0 / 0 | 97.2 / 95.9 | 0 / 0, 0 / 0 |
| unbalanced | 89.0 | 85.6 / 62.2 | 88.8 / 51.9 | 20 / 2, 1 / 24 | 85.5 / 61.4 | 0 / 1, 0 / 1 |
| vehicle | 25.8 | 54.8 / 55.3 | 55.0 / 55.1 | 8 / 9, 8 / 11 | 54.8 / 55.0 | 4 / 6, 4 / 7 |
| vertebra-column | 48.4 | 78.9 / 73.0 | 78.7 / 72.6 | 4 / 5, 4 / 5 | 79.0 / 73.0 | 4 / 2, 4 / 2 |
| wine | 39.9 | 91.4 / 91.3 | 91.5 / 91.3 | 3 / 3, 3 / 3 | 91.5 / 91.3 | 3 / 3, 4 / 3 |

</details>

<details>
<summary>Eager mode, with <code>purity</code></summary>

| Dataset | Most frequent class | Default | Chosen by accuracy | Better / worse | Chosen by balanced accuracy | Better / worse |
| -- | -- | -- | -- | -- | -- | -- |
| balance-scale | 45.8 | 79.6 / 58.1 | 82.8 / 60.0 | 23 / 1, 21 / 3 | 81.9 / 59.7 | 19 / 0, 19 / 0 |
| banknote-authentication | 55.5 | 96.0 / 96.0 | 96.0 / 96.0 | 0 / 0, 0 / 0 | 96.0 / 96.0 | 0 / 0, 0 / 0 |
| blobs5 | 20.0 | 88.1 / 88.1 | 87.8 / 87.8 | 3 / 8, 3 / 8 | 87.5 / 87.5 | 3 / 10, 3 / 10 |
| blood-transfusion-service-center | 76.2 | 72.3 / 60.1 | 77.1 / 57.6 | 25 / 0, 6 / 19 | 75.7 / 61.6 | 23 / 0, 18 / 5 |
| cancer10 | 62.7 | 93.0 / 92.2 | 93.0 / 92.3 | 3 / 2, 4 / 3 | 93.0 / 92.3 | 4 / 3, 5 / 4 |
| cancer30 | 62.7 | 92.9 / 92.0 | 92.7 / 91.8 | 1 / 2, 3 / 2 | 92.4 / 91.6 | 0 / 4, 2 / 4 |
| circles | 50.0 | 89.5 / 89.5 | 89.3 / 89.3 | 3 / 3, 3 / 3 | 89.3 / 89.3 | 3 / 3, 3 / 3 |
| diabetes | 65.1 | 73.6 / 70.2 | 75.6 / 70.4 | 20 / 4, 12 / 13 | 74.4 / 70.1 | 11 / 6, 8 / 9 |
| digits3 | 33.9 | 95.0 / 95.0 | 95.0 / 95.0 | 0 / 1, 0 / 1 | 95.0 / 95.0 | 0 / 1, 0 / 1 |
| digits5 | 20.2 | 91.4 / 91.5 | 91.4 / 91.5 | 0 / 0, 0 / 0 | 91.4 / 91.5 | 0 / 0, 0 / 0 |
| ecoli | 43.1 | 80.5 / 66.1 | 81.1 / 64.1 | 13 / 5, 10 / 11 | 81.3 / 65.6 | 11 / 3, 9 / 7 |
| glass | 35.5 | 67.7 / 61.4 | 68.2 / 61.0 | 10 / 4, 9 / 9 | 67.6 / 61.4 | 5 / 4, 6 / 5 |
| haberman | 73.5 | 67.7 / 60.7 | 73.5 / 57.3 | 23 / 2, 7 / 18 | 71.1 / 61.5 | 15 / 0, 11 / 5 |
| heart-statlog | 55.6 | 81.4 / 80.9 | 82.7 / 82.2 | 13 / 4, 13 / 5 | 82.9 / 82.3 | 14 / 4, 14 / 4 |
| ionosphere | 64.1 | 86.8 / 84.3 | 87.2 / 85.0 | 6 / 3, 7 / 3 | 87.1 / 84.8 | 6 / 3, 7 / 3 |
| iris | 33.3 | 95.1 / 95.1 | 94.9 / 94.9 | 0 / 1, 0 / 1 | 94.9 / 94.9 | 0 / 1, 0 / 1 |
| mixed4 | 25.0 | 54.6 / 54.6 | 58.3 / 58.3 | 19 / 3, 19 / 3 | 58.3 / 58.3 | 19 / 3, 19 / 3 |
| monk1 | 49.8 | 90.0 / 90.0 | 94.3 / 94.3 | 23 / 0, 24 / 1 | 94.1 / 94.1 | 23 / 0, 24 / 1 |
| monk2 | 67.1 | 60.8 / 59.6 | 64.5 / 51.3 | 20 / 4, 2 / 22 | 62.3 / 59.9 | 11 / 2, 8 / 6 |
| monk3 | 53.2 | 93.6 / 93.6 | 93.7 / 93.8 | 6 / 3, 7 / 3 | 93.7 / 93.8 | 6 / 3, 7 / 3 |
| moons | 50.0 | 92.5 / 92.5 | 92.1 / 92.1 | 0 / 4, 0 / 4 | 92.1 / 92.1 | 0 / 4, 0 / 4 |
| seeds | 33.3 | 93.3 / 93.3 | 92.8 / 92.8 | 2 / 6, 2 / 6 | 92.3 / 92.3 | 1 / 8, 1 / 8 |
| sonar | 53.4 | 72.4 / 72.3 | 72.6 / 72.3 | 5 / 6, 5 / 7 | 72.3 / 72.0 | 5 / 7, 5 / 8 |
| tic-tac-toe | 65.3 | 98.7 / 98.1 | 98.7 / 98.1 | 0 / 0, 0 / 0 | 98.7 / 98.1 | 0 / 0, 0 / 0 |
| unbalanced | 89.0 | 87.2 / 61.8 | 88.6 / 56.0 | 17 / 5, 5 / 18 | 87.5 / 61.6 | 3 / 0, 2 / 1 |
| vehicle | 25.8 | 65.1 / 65.3 | 65.0 / 65.3 | 10 / 8, 10 / 10 | 65.0 / 65.3 | 10 / 8, 10 / 10 |
| vertebra-column | 48.4 | 82.1 / 76.8 | 82.1 / 76.4 | 7 / 5, 7 / 7 | 82.0 / 76.5 | 5 / 4, 6 / 5 |
| wine | 39.9 | 91.6 / 91.8 | 91.2 / 91.5 | 0 / 3, 0 / 3 | 91.1 / 91.4 | 0 / 4, 0 / 4 |

</details>
