from src.utils.sql_semantic_validator import SQLSemanticValidator
from src.utils.question_intent_identifier import QuestionIntentIdentifier

validator = SQLSemanticValidator(dialect='sqlite')
intent = 'managing_specialty'
rule = dict(rule_id='RECRUITMENT_SPECIALTY_001', description='Require managing specialty', validation_type='required_filter', table='StudySpecialty', column='IsManagingSpecialty', operator='=', value=1, mandatory=True, applies_when={'intent': intent})

def context(complete=False, **groups):
    return dict(intent_context_complete=complete, **groups)

cases = [
    ('A01', rule, context(confirmed_intents=[intent]), True),
    ('A02', rule, context(negated_intents=[intent]), False),
    ('A03', rule, context(ambiguous_intents=[intent]), None),
    ('A04', rule, context(conflicting_intents=[intent], negated_intents=[intent]), None),
    ('A05', rule, context(confirmed_intents=['aggregate_count']), None),
    ('A06', rule, context(True, confirmed_intents=['aggregate_count']), False),
    ('A07', rule, context(candidate_intents=[intent]), None),
    ('A08', rule, context(confirmed_intents=[intent], ambiguous_intents=[intent]), None),
    ('A09', rule, context(confirmed_intents=[intent], negated_intents=[intent]), None),
    ('A10', rule, [intent], True),
    ('A11', rule, ['aggregate_count'], False),
    ('A12', rule, [], None),
    ('A13', {}, context(), True),
    ('A14', {'applies_when': {'any_intent': [intent, 'specialty_filter']}}, context(confirmed_intents=['specialty_filter']), True),
    ('A15', {'applies_when': {'any_intent': [intent, 'specialty_filter']}}, context(negated_intents=[intent]), None),
    ('A16', {'applies_when': {'any_intent': [intent, 'specialty_filter']}}, context(negated_intents=[intent, 'specialty_filter']), False),
    ('A17', {'applies_to': ['aggregate_count'], 'applies_when': {'intent': intent}}, context(confirmed_intents=['aggregate_count', intent]), True),
    ('A18', {'applies_to': ['aggregate_count'], 'applies_when': {'intent': intent}}, context(confirmed_intents=['aggregate_count']), None),
    ('A19', {'applies_when': {'unsupported': intent}}, context(), None),
    ('A20', rule, context(confirmed_intents=intent), None),
]

def run_tests():
    results = []
    for test_id, r, ctx, expected in cases:
        actual = validator.is_applicable(r, ctx)
        ok = actual is expected
        results.append(ok)
        print(f'{test_id}: {"PASSED" if ok else "FAILED"} | expected={expected} actual={actual}')
    identifier = QuestionIntentIdentifier()
    sql = validator.parse_sql('SELECT COUNT(*) FROM StudySpecialty WHERE IsManagingSpecialty = 1')
    questions = [
        ('A21', 'Total recruitment for Cancer Managing Specialty', '', 'PASS', 'deterministic'),
        ('A22', 'How many studies with Cancer as a non-managing specialty?', '', 'NOT_APPLICABLE', 'deterministic'),
        ('A23', 'Total recruitment for Cancer MS', 'Total recruitment for Cancer Managing Specialty', 'UNKNOWN', 'llm_required'),
        ('A24', 'How many studies where Cancer is not the managing specialty?', 'How many studies with Cancer Managing Specialty?', 'UNKNOWN', 'llm_required'),
        ('A25', 'How many studies?', '', 'UNKNOWN', 'llm_required'),
    ]
    for test_id, question, normalized, status, method in questions:
        ctx = identifier.identify(question, 'CPMS', normalized_question=normalized)
        result = validator.validate_rule(parsed_query=sql, rule=rule, question_intents=ctx)
        ok = (result['status'], result['validation_method']) == (status, method)
        results.append(ok)
        print(f'{test_id}: {"PASSED" if ok else "FAILED"} | expected={status}/{method} actual={result["status"]}/{result["validation_method"]}')
    print(f'Total tests: {len(results)}\nPassed: {sum(results)}\nFailed: {len(results)-sum(results)}')
    assert all(results), 'Conditional applicability tests failed.'

if __name__ == '__main__':
    run_tests()
