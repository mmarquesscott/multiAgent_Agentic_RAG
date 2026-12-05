"""Stage 4f.1: actual CPMS metric applicability regression test.
Run from project root: python -m tests.test_metric_rule_applicability
No database queries or LLM calls are made.
"""
import json
from pathlib import Path
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.utils.semantic_context_selector import SemanticContextSelector
from src.utils.sql_semantic_validator import SQLSemanticValidator

BASE = 'SELECT COUNT(*) FROM StudyParticipantActivity'
APPROVED = BASE + " WHERE ActivityUploadStatus = 'Approved'"
BOTH = BASE + " WHERE ActivityUploadStatus IN ('Approved', 'Rejected')"
CASES = [
    ('MA01', 'How many approved activity records?', '', APPROVED, True),
    ('MA02', 'How many approved and rejected activity records?', '', BOTH, False),
    ('MA03', 'Count activity records, including unapproved records.', '', BASE, False),
    ('MA04', 'How many activity records, not just approved activity records?', '', BASE, False),
    ('MA05', 'How many approved activity records or rejected records?', '', BOTH, None),
    ('MA06', 'Count activity records, including unapproved records.', 'How many approved activity records?', BASE, None),
    ('MA07', 'How many total participant activity records?', '', BASE, False),
]
RULE_IDS = ('APPROVED_ACTIVITY_001', 'APPROVED_ACTIVITY_002')

def run_tests():
    selector = SemanticContextSelector(Path('data/semantic_layers/cpms_semantic_layer.json'))
    identifier = QuestionIntentIdentifier()
    validator = SQLSemanticValidator()
    passed = 0
    report = []
    for case_id, question, normalized, sql, expected in CASES:
        intents = identifier.identify(question, 'CPMS', normalized_question=normalized)
        context = selector.get_context(question, sql_query=sql, intent_context=intents)
        selected = json.loads(context)
        rules = {r['rule_id']: r for r in validator.extract_validation_rules(context)}
        result = validator.validate(sql, context, question_intents=intents, rule_context_complete=False)
        checks = {r['rule_id']: r for r in result['all_rule_checks']}
        assertions = {'sql_parsed': result['sql_parsed'] is True}
        details = []
        for rid in RULE_IDS:
            rule = rules.get(rid)
            check = checks.get(rid, {})
            actual = validator.is_applicable(rule, intents) if rule else None
            expected_status = {True:'PASS', False:'NOT_APPLICABLE', None:'UNKNOWN'}[expected]
            expected_method = 'llm_required' if expected is None else 'deterministic'
            if case_id == 'MA07':
                # An absent approved-only metric is also safe for a general count.
                ok = rule is None or (actual is False and check.get('status') == expected_status and check.get('validation_method') == expected_method)
            else:
                ok = rule is not None and actual is expected and check.get('status') == expected_status and check.get('validation_method') == expected_method
            assertions[rid] = ok
            details.append({'rule_id':rid,'present':rule is not None,'expected_applicability':expected,'actual_applicability':actual,'expected_status':expected_status,'actual_status':check.get('status'),'actual_method':check.get('validation_method'),'evidence':check.get('evidence')})
        ok = all(assertions.values())
        passed += int(ok)
        print(f'{case_id}: {"PASSED" if ok else "GAP"} | {question}')
        print('  Selected metrics:', selected['selection_metadata']['selected_metrics'])
        for d in details:
            print(f"  {d['rule_id']}: present={d['present']} applicability={d['actual_applicability']} expected={expected} status={d['actual_status']} expected_status={d['expected_status']}")
        report.append({'id':case_id,'question':question,'normalized_question':normalized,'sql':sql,'intents':intents,'assertions':assertions,'rules':details,'passed':ok})
    path = Path('data/metric_rule_applicability_results.json')
    path.write_text(json.dumps({'total':len(CASES),'passed':passed,'gaps':len(CASES)-passed,'cases':report},indent=2),encoding='utf-8')
    print(f'Total tests: {len(CASES)}\nPassed: {passed}\nGaps: {len(CASES)-passed}\nReport: {path.resolve()}')
    return passed == len(CASES)

if __name__ == '__main__':
    raise SystemExit(0 if run_tests() else 1)
