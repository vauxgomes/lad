import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from random_models import run_model
from report import build_report, compare_benchmarks, compare_models, last_tag, parse_expected, read_tests
from rules import read_rules

VERSIONS = {'lad': '1.0.0', 'python': '3.14.0', 'numpy': '2.0.0', 'sklearn': '1.10.0'}


def model(i=0, mode='eager', **changes):
    rule = {'label': 0, 'conditions': [[0, '<=', 1.5]], 'scores': {'weight': 0.5}}
    return {'id': i, 'params': {'mode': mode}, 'dataset': '20 rows', 'predictions': [0, 1, 1],
            'rules': [rule], **changes}


def benchmark(accuracies=(0.8, 0.9), mode='eager', time=0.1, **changes):
    fold = {'log_loss': 0.5, 'rules': 5, 'conditions': 2.0, 'fit_time': time, 'predict_time': time, **changes}
    return {'dataset': 'iris', 'model': mode, 'folds': [{**fold, 'accuracy': a} for a in accuracies]}


def report(after=None, rows=None, expected=(), **changes):
    ''' Report of a run where only the given results differ from the tag '''
    def pair(before, after):
        return tuple({'versions': VERSIONS, 'seed': 3, 'results': results} for results in (before, after))

    data = {'tests': {'total': 10, 'failed': 0, 'skipped': 1, 'failures': []}, 'coverage': None, 'errors': [],
            'models': pair([model()], [model()] if after is None else after),
            'benchmark': pair([benchmark()], [benchmark()] if rows is None else rows), **changes}

    return build_report('v1.0.0', '1.1.0 (abc)', data, dict(expected))


def test_no_change_passes():
    text, passed = report()

    assert passed
    assert '**Results:** no change' in text
    assert '**Accuracy:** the same in every fold' in text


@pytest.mark.parametrize('accuracies, counts, verdict', [
    ((0.9, 0.9), (1, 0), 'better (folds better: 1, worse: 0)'),
    ((0.7, 0.9), (0, 1), 'worse (folds better: 0, worse: 1)'),
    ((0.9, 0.8), (1, 1), 'the same on average (folds better: 1, worse: 1)'),
    ((0.8, 0.9), (0, 0), 'the same in every fold'),
])
def test_accuracy_of_each_fold(accuracies, counts, verdict):
    row, = compare_benchmarks([benchmark()], [benchmark(accuracies)])
    text, _ = report(rows=[benchmark(accuracies)])

    assert (row['better'], row['worse']) == counts
    assert f'**Accuracy:** {verdict}' in text


def test_balanced_accuracy_is_shown_and_may_be_missing():
    text, passed = report(rows=[benchmark(balanced_accuracy=0.625)])

    assert passed
    assert 'nan% → 62.5%' in text  # the files of the tag may be older than the metric


def test_undeclared_change_fails_and_shows_the_model():
    text, passed = report(after=[model(predictions=[0, 1, 0])])

    assert not passed
    assert 'changed in eager' in text
    assert '| #0 | mode=eager | 20 rows | 1 of 3 predictions |' in text
    assert '--seed 3 --only ID' in text


def test_declared_change_passes_and_is_still_shown():
    text, passed = report(rows=[benchmark((0.7, 0.8))], expected={'eager': ['new pruning (spec 0099)']})

    assert passed
    assert 'changed in eager, as declared' in text
    assert 'new pruning (spec 0099)' in text
    assert 'Lower average in iris eager' in text


def test_a_declaration_only_covers_its_mode():
    _, passed = report(after=[model(predictions=[0, 0, 0])], expected={'lazy': ['reason (spec 0099)']})
    assert not passed


def test_declared_change_that_was_not_found_is_only_a_warning():
    text, passed = report(expected={'lazy': ['reason (spec 0099)']})

    assert passed
    assert 'A change is declared for lazy, but none was found' in text


def test_slower_is_only_a_warning():
    text, passed = report(rows=[benchmark(time=0.2)])

    assert passed
    assert 'fit 2.0x slower' in text and 'Slower in iris eager (fit)' in text


def test_missing_results_fail_and_never_mean_no_change():
    for name in ('models', 'benchmark'):
        text, passed = report(**{name: (None, None)})
        assert not passed
        assert f'{name}: no result to compare' in text and 'no change' not in text

    assert not report(tests=None)[1]
    assert not report(after=[])[1]
    assert not report(rows=[])[1]


def test_failed_step_and_failed_test_fail_the_report():
    text, passed = report(errors=['benchmark after: exit code 1\nthe output'])
    assert not passed and 'benchmark after: exit code 1' in text and 'the output' in text

    text, passed = report(tests={'total': 10, 'failed': 1, 'skipped': 0, 'failures': ['tests.test_x::test_y']})
    assert not passed and '`tests.test_x::test_y`' in text


def test_different_libraries_fail_the_report():
    pair = [{'versions': {**VERSIONS, 'numpy': numpy}, 'seed': 0, 'results': [model()]} for numpy in ('1', '2')]
    text, passed = report(models=pair)

    assert not passed and 'different versions of numpy' in text


def test_changes_in_rules():
    def change(edit):
        after = deepcopy(model())
        edit(after['rules'])
        return [m['change'] for m in compare_models([model()], [after])['changed']]

    assert change(lambda rules: None) == []
    assert change(lambda rules: rules[0]['scores'].update(weight=0.5 + 1e-15)) == []
    assert change(lambda rules: rules[0]['scores'].update(weight=0.6)) == ['conditions or scores of the rules']
    assert change(lambda rules: rules[0].update(conditions=[[0, '>', 1.5]])) == ['conditions or scores of the rules']
    assert change(lambda rules: rules.clear()) == ['1 -> 0 rules']


def test_options_and_errors_of_the_models():
    unsupported = {'id': 0, 'params': {'mode': 'eager'}, 'dataset': '', 'unsupported': ['weighting']}
    error = {'id': 0, 'params': {'mode': 'eager'}, 'dataset': '', 'error': 'ValueError: x'}

    new = compare_models([unsupported], [model()])
    assert (new['compared'], new['new'], new['changed']) == (0, 1, [])

    assert compare_models([model()], [unsupported])['changed'][0]['change'] == 'no longer accepts weighting'
    assert compare_models([error], [model()])['changed'][0]['change'] == 'ValueError: x -> works'
    assert compare_models([model()], [error])['errors'] == [error]


def test_expected_changes_file():
    assert parse_expected('# Title\n\n    - eager (spec 0000): example\n') == {}
    assert parse_expected('- lazy (spec 0011): one\n- lazy (spec 0012): two\n') == {
        'lazy': ['one (spec 0011)', 'two (spec 0012)']}

    for line in ('- eager: no spec', '- both (spec 0011): x', '- eager (spec 0011):'):
        with pytest.raises(ValueError, match='expected'):
            parse_expected(line)


def test_last_tag_is_chosen_by_number():
    assert last_tag(['v0.7', 'v0.10.0', 'v0.9.0', 'nightly']) == 'v0.10.0'

    with pytest.raises(ValueError, match='no version tag'):
        last_tag(['nightly'])


def test_reads_the_junit_file(tmp_path):
    path = tmp_path / 'tests.xml'
    path.write_text('<testsuites><testsuite><testcase classname="a" name="ok"/>'
                    '<testcase classname="a" name="bad"><failure/></testcase>'
                    '<testcase classname="a" name="skip"><skipped/></testcase></testsuite></testsuites>')

    assert read_tests(path) == {'total': 3, 'failed': 1, 'skipped': 1, 'failures': ['a::bad']}


@pytest.mark.parametrize('i', range(8))
def test_random_models_can_be_repeated(i):
    result = run_model(0, i)

    assert 'error' not in result and result['rules']
    assert json.loads(json.dumps(result)) == run_model(0, i)


def test_reads_the_private_rules_of_old_versions():
    class MaxPatterns:
        def __init__(self):
            self.__rules = [{'label': 'a', 'attributes': [2, 0], 'conditions': [True, False],
                             'values': [1.5, 3.0], 'purity': 1.0, 'weight': np.float64(0.5)}]

    assert read_rules(SimpleNamespace(model=MaxPatterns())) == [
        ('a', [(2, '<=', 1.5), (0, '>', 3.0)], {'weight': 0.5, 'purity': 1.0})]
