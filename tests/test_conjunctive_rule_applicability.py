"""Independent conjunction tests; no database or LLM calls."""
from itertools import product
from src.utils.sql_semantic_validator import SQLSemanticValidator

A = 'activity_record_count'
B = 'approved_activity'
RULE = {'rule_id': 'APPROVED_ACTIVITY_001', 'mandatory': True,
        'validation_type': 'row_count', 'table': 'StudyParticipantActivity',
        'applies_when': {'all_intents': [A, B]}}

def context(a, b):
    return {'confirmed_intents': [i for i, v in [(A,a),(B,b)] if v is True],
            'negated_intents': [i for i, v in [(A,a),(B,b)] if v is False],
            'intent_context_complete': False}

def run_tests():
    v = SQLSemanticValidator()
    cases = []
    for a,b in product([True,False,None], repeat=2):
        expected = False if False in (a,b) else None if None in (a,b) else True
        cases.append((RULE, context(a,b), expected))
    cases.extend([
        (RULE, {'confirmed_intents':[A,B], 'ambiguous_intents':[A]}, None),
        (RULE, {'confirmed_intents':[A,B], 'conflicting_intents':[B]}, None),
        (RULE, {'confirmed_intents':[A,B], 'negated_intents':[A]}, None),
        (RULE, {'confirmed_intents':[B], 'candidate_intents':[A]}, None),
        (RULE, {'confirmed_intents':[B], 'intent_context_complete':True}, False),
        (RULE, [A,B], True), (RULE, [B], False), (RULE, [], None),
        ({'applies_when':{'all_intents':[]}}, context(True,True), None),
        ({'applies_when':{'all_intents':A}}, context(True,True), None),
        ({'applies_when':{'all_intents':[A,7]}}, context(True,True), None),
        ({'applies_when':{'all_intents':[A,B], 'intent':'managing_specialty'}}, context(True,True), None),
        ({'applies_when':{'all_intents':[A,B], 'any_intent':[A,'other']}}, context(True,True), True),
        ({'applies_to':['other'], 'applies_when':{'all_intents':[A,B]}}, context(True,True), None),
        ({'applies_when':{'all_intents':[A,B], 'unsupported':True}}, context(True,True), None),
        (RULE, {'confirmed_intents':['unique_study_count_with_activity',B]}, None),
    ])
    results=[]
    for n,(rule,ctx,expected) in enumerate(cases,1):
        actual=v.is_applicable(rule,ctx)
        ok=actual is expected
        results.append(ok)
        print(f'CJ{n:02}: {"PASSED" if ok else "FAILED"} | expected={expected} actual={actual}')
    for n,(ctx,expected) in enumerate([(context(False,True),'NOT_APPLICABLE'),(context(None,True),'UNKNOWN')],len(cases)+1):
        result=v.validate_rule(None,RULE,ctx)
        ok=result['status']==expected and result['mandatory'] is True and (expected!='UNKNOWN' or result['validation_method']=='llm_required')
        results.append(ok)
        print(f'CJ{n:02}: {"PASSED" if ok else "FAILED"} | expected={expected} actual={result["status"]}')
    print(f'Total tests: {len(results)}\nPassed: {sum(results)}\nFailed: {len(results)-sum(results)}')
    return all(results)

if __name__=='__main__':
    raise SystemExit(0 if run_tests() else 1)
