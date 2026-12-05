"""Compare backed-up and current SQLAgent.answer with identical mocked evidence."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from src.agents.sql_agent_before_correction import SQLAgent as Baseline
from src.agents.sql_agent import SQLAgent as Updated
from src.agents.sql_constants import SQL_CORRECTION_FEEDBACK_HEADER


def run(cls, database, question, context, responses, explicit=False):
    agent = cls.__new__(cls)
    agent.database_name = database
    agent.agent = Mock()
    agent.agent.invoke.side_effect = copy.deepcopy(responses)
    kwargs = {'correction_feedback': None} if explicit else {}
    result = agent.answer(question, context, **kwargs)
    prompts = [c.args[0] for c in agent.agent.invoke.call_args_list]
    assert prompts, 'No executor invocation'
    assert all(SQL_CORRECTION_FEEDBACK_HEADER not in p['input'] for p in prompts)
    assert result['answer_verified'] is False
    result = dict(result)
    result.pop('execution_time', None)
    # Additive evidence is evaluated by the dedicated evidence suite.
    result.pop('attempt_history', None)
    return {'calls': prompts, 'result': result}


def main():
    rows = []
    for database, table in [('CPMS_RAG', 'StudyParticipantActivity'), ('BPoR', 'studyBPoR')]:
        question = 'How many records are there?'
        context = json.dumps({'database': database, 'metric': 'record count'})
        sql = f'SELECT COUNT(*) FROM {table};'
        def response(observation='[(7,)]', answer='7 records', query=sql):
            return {'output': answer, 'intermediate_steps': [(SimpleNamespace(tool='sql_db_query', tool_input=query), observation)]}
        failure = response('Error: controlled failure')
        truncation = response('[RESULT TRUNCATED: controlled]')
        no_query = {'output': 'No query', 'intermediate_steps': []}
        cases = [
            ('success', [response()], context),
            ('zero_count', [response('[(0,)]', '0 records')], context),
            ('empty_rows', [response('[]', 'No records')], context),
            ('query_error_retry', [failure, response()], context),
            ('exception_retry', [RuntimeError('controlled exception'), response()], context),
            ('truncation_retry', [truncation, response()], context),
            ('errors_exhausted', [failure, failure], context),
            ('truncation_exhausted', [truncation, truncation], context),
            ('no_query_retry', [no_query, response()], context),
            ('no_query_exhausted', [no_query, no_query], context),
            ('no_semantic_context', [response()], ''),
            ('exceptions_exhausted', [RuntimeError('controlled exception')]*2, context),
        ]
        for name, responses, ctx in cases:
            detail = ''
            try:
                a = run(Baseline, database, question, ctx, responses)
                b = run(Updated, database, question, ctx, responses)
                c = run(Updated, database, question, ctx, responses, explicit=True)
                for label, candidate in [('B', b), ('C', c)]:
                    assert a['calls'] == candidate['calls'], f'A/{label}: executor calls differ'
                    assert a['result'].keys() == candidate['result'].keys(), f'A/{label}: return keys differ'
                    differences = [k for k in a['result'] if a['result'][k] != candidate['result'][k]]
                    assert not differences, f'A/{label}: differing fields {differences}'
                passed = True
            except Exception as exc:
                passed = False
                detail = f'{type(exc).__name__}: {exc}'
            rows.append(dict(database=database, scenario=name, passed=passed, detail=detail))
            print(f'{database} {name}: {"PASS" if passed else "FAIL"} {detail}')
    passed = sum(r['passed'] for r in rows)
    path = Path('data/sql_agent_backward_compatibility_results.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'total':len(rows), 'passed':passed, 'results':rows}, indent=2), encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; report: {path}')
    return 0 if passed == len(rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
