'''
Reads the rules of a fitted LADClassifier, whatever its version. The benchmarks
also run on published versions, and up to 0.8.0 the rules were private.
'''

SCORES = ('weight', 'purity', 'confidence', 'support', 'lift')


def read_rules(clf):
    ''' List of (label, conditions, scores), with conditions as (attribute, operator, value) '''
    if hasattr(clf, 'model_'):
        return [(rule.label,
                 [(c.attribute, c.operator, c.value) for c in rule.conditions],
                 {name: getattr(rule, name) for name in SCORES if getattr(rule, name) is not None})
                for rule in clf.rules_]

    return [(rule['label'],
             [(attribute, '<=' if is_true else '>', value)
              for attribute, is_true, value in zip(rule['attributes'], rule['conditions'], rule['values'])],
             {name: rule[name] for name in SCORES if name in rule})
            for rule in getattr(clf.model, f'_{type(clf.model).__name__}__rules')]
