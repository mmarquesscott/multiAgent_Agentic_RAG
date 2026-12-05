"""Controlled tests of the actual answer correction agent; no API calls."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

from src.agents.sql_answer_correction_agent import SQLAnswerCorrectionAgent, SYSTEM_PROMPT


class MockLLM:
    def __init__(self):
        self.calls = []
        self.content = '  Corrected answer.  '
        self.error = None

    def invoke(self, messages):
        self.calls.append(copy.deepcopy(messages))
        if self.error:
            raise self.error
        return SimpleNamespace(content=self.content)


def fixture(db):
    table = 'Study' if db == 'CPMS_RAG' else 'studyBPoR'
    query = f'SELECT COUNT(*) FROM {table}'
    record = dict(database=db, query=query, result='[(250,)]', sql_executed=True,
                  result_complete=True, result_truncated=False, execution_error=None)
    result = dict(database=db, final_sql_query=query, final_sql_result=record['result'],
                  answer='205 studies.', sql_executed=True, answer_verified=False,
                  accepted_execution_history=[record])
    feedback = dict(action='REGENERATE_ANSWER', retry_allowed=True,
                    failed_dimensions=['answer_faithfulness'], failed_rule_ids=[],
                    correction_instructions=['Correct the count.'], previous_sql=query)
    return dict(question='How many studies?', sql_result=result,
                correction_feedback=feedback, semantic_context='{"grain":"study"}')


def run_case(db, name):
    args = fixture(db)
    r, f = args['sql_result'], args['correction_feedback']
    record = r['accepted_execution_history'][0]
    llm = MockLLM()
    budget = 100000
    expected = None
    expected_calls = 0
    if name == 'valid': expected_calls = 1
    elif name in ('zero', 'empty_rows'):
        record['result'] = r['final_sql_result'] = '[(0,)]' if name == 'zero' else '[]'
        expected_calls = 1
    elif name == 'supporting_queries':
        support = dict(record, query='SELECT 1', result='[(1,)]')
        r['accepted_execution_history'].insert(0, support)
        expected_calls = 1
    elif name == 'unicode':
        args['question'] = 'How many studies in São Paulo?'
        expected_calls = 1
    elif name == 'missing_question': args['question'] = ' '
    elif name == 'missing_context': args['semantic_context'] = ''
    elif name == 'failed_execution': r['sql_executed'] = False
    elif name == 'wrong_action': f['action'] = 'REGENERATE_SQL'
    elif name == 'retry_denied': f['retry_allowed'] = False
    elif name == 'mixed_failure': f['failed_dimensions'].append('aggregation_correctness')
    elif name == 'failed_rule': f['failed_rule_ids'] = ['RULE_1']
    elif name == 'missing_instructions': f['correction_instructions'] = []
    elif name == 'wrong_database': r['database'] = 'Other'
    elif name == 'missing_sql': r['final_sql_query'] = ''
    elif name == 'missing_result': r['final_sql_result'] = None
    elif name == 'missing_answer': r['answer'] = ''
    elif name == 'feedback_mismatch': f['previous_sql'] = 'SELECT 2'
    elif name == 'missing_history': r['accepted_execution_history'] = []
    elif name == 'record_database': record['database'] = 'Other'
    elif name == 'record_failed': record['sql_executed'] = False
    elif name == 'record_incomplete': record['result_complete'] = False
    elif name == 'record_truncated': record['result_truncated'] = True
    elif name == 'record_error': record['execution_error'] = 'error'
    elif name == 'result_mismatch': record['result'] = '[(999,)]'
    elif name == 'missing_match': record['query'] = 'SELECT 2'
    elif name == 'conflicting_duplicate': r['accepted_execution_history'].append(dict(record, result='[(999,)]'))
    elif name == 'support_truncated': r['accepted_execution_history'].append(dict(record, query='SELECT 1', result_truncated=True))
    elif name == 'oversized': budget = 10
    elif name == 'empty_output': llm.content = ' '; expected_calls = 1
    elif name == 'nontext_output': llm.content = [{'text':'answer'}]; expected_calls = 1
    elif name == 'model_exception': llm.error = RuntimeError('model failure'); expected_calls = 1
    else: raise AssertionError(name)
    success = name in ('valid','zero','empty_rows','supporting_queries','unicode')
    expected = None if success else RuntimeError if name == 'model_exception' else ValueError
    before = copy.deepcopy(args)
    agent = SQLAnswerCorrectionAgent(llm=llm, max_input_chars=budget)
    caught = None
    output = None
    try:
        output = agent.regenerate(**args)
    except Exception as exc:
        caught = exc
    assert (caught is None if success else isinstance(caught, expected)), repr(caught)
    assert len(llm.calls) == expected_calls, 'Unexpected model call count'
    assert args == before, 'Input mutated'
    if success:
        assert output == 'Corrected answer.'
        messages = llm.calls[0]
        assert messages[0] == ('system', SYSTEM_PROMPT)
        assert messages[1][0] == 'human'
        payload = json.loads(messages[1][1])
        assert payload == dict(question=args['question'], database=db,
            semantic_context=args['semantic_context'], previous_answer=r['answer'],
            final_sql=r['final_sql_query'], final_result=r['final_sql_result'],
            execution_evidence=[{'query': x['query'], 'result': x['result']} for x in r['accepted_execution_history']],
            correction_instructions=f['correction_instructions'])
    return expected_calls


CASES = '''valid zero empty_rows supporting_queries unicode missing_question missing_context failed_execution wrong_action retry_denied mixed_failure failed_rule missing_instructions wrong_database missing_sql missing_result missing_answer feedback_mismatch missing_history record_database record_failed record_incomplete record_truncated record_error result_mismatch missing_match conflicting_duplicate support_truncated oversized empty_output nontext_output model_exception'''.split()


def main():
    rows = []
    for db in ('CPMS_RAG','BPoR'):
        for name in CASES:
            row = dict(database=db, scenario=name)
            try:
                row.update(passed=True, model_calls=run_case(db,name))
            except Exception as exc:
                row.update(passed=False, error=repr(exc))
            rows.append(row)
            print(db,name,'PASS' if row['passed'] else 'FAIL '+row['error'])
    passed = sum(r['passed'] for r in rows)
    path = Path('data/sql_answer_correction_agent_results.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(passed=passed,total=len(rows),scenarios=rows),indent=2),encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; report: {path}')
    if passed != len(rows): raise SystemExit(1)


if __name__ == '__main__': main()
