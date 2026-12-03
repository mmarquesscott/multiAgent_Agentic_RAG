"""Regression tests for explicit and coordinated BPoR sample-size scopes."""
from src.utils.question_intent_identifier import QuestionIntentIdentifier

UK = 'uk_sample_size'
OVERALL = 'overall_sample_size'
SCOPE = 'sample_size_scope'
BOTH = {UK, OVERALL}
CASES = [
    ('L01', 'Compare UK and overall planned sample sizes.', '', BOTH, set()),
    ('L02', 'Compare overall and UK sample sizes.', '', BOTH, set()),
    ('L03', 'Compare UK and overall recruitment targets.', '', BOTH, set()),
    ('L04', 'Compare UK sample size and overall planned sample size.', '', BOTH, set()),
    ('L05', 'What are the UK sample sizes?', '', {UK}, set()),
    ('L06', 'What are the overall planned sample sizes?', '', {OVERALL}, set()),
    ('L07', 'What are the recruitment targets?', '', set(), {SCOPE}),
    ('L08', 'Compare United Kingdom and worldwide sample sizes.', '', BOTH, set()),
    ('L09', 'Compare global and UK target sample sizes.', '', BOTH, set()),
    ('L10', 'Compare UK recruitment targets and global sample sizes.', '', BOTH, set()),
    ('L11', 'List studies recruiting in the UK.', '', set(), set()),
    ('L12', 'Compare UK and overall study durations.', '', set(), set()),
    ('L13', 'Compare UK or overall sample sizes.', '', set(), {OVERALL}),
    ('L14', 'Compare overall sample sizes, not UK sample sizes.', '', set(), BOTH),
    ('L15', 'Compare sample sizes.', 'Compare UK and overall sample sizes.', set(), BOTH | {SCOPE}),
    ('L16', 'Compare UK sample sizes.', 'Compare UK and overall sample sizes.', {UK}, {OVERALL}),
    ('L17', 'Compare UK and overall planned sample size.', '', BOTH, set()),
    ('L18', 'List total recruitment targets.', '', {OVERALL}, set()),
]

def run_tests():
    identifier = QuestionIntentIdentifier()
    failed = 0
    relevant = BOTH | {SCOPE}
    for name, question, normalized, confirmed, ambiguous in CASES:
        result = identifier.identify(question, 'BPoR', normalized)
        actual = (set(result['confirmed_intents']) & relevant, set(result['ambiguous_intents']) & relevant)
        ok = actual == (confirmed, ambiguous) and result['intent_context_complete'] is False
        failed += not ok
        print(f'{name}: {"PASSED" if ok else "FAILED"} | {question}')
        if not ok:
            print('  Expected:', confirmed, ambiguous, 'Actual:', actual)
    print(f'Total tests: {len(CASES)}\nPassed: {len(CASES)-failed}\nFailed: {failed}')
    return failed

if __name__ == '__main__':
    raise SystemExit(bool(run_tests()))
