"""Controlled feedback propagation tests; no database or API calls."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from src.agents.sql_agent import SQLAgent
from src.agents.sql_constants import SQL_CORRECTION_FEEDBACK_HEADER, SQL_CORRECTION_RULES


def main():
    rows = []
    for database, table, column in [('CPMS_RAG','StudyParticipantActivity','StudyId'), ('BPoR','studyBPoR','idtrial')]:
        question = 'How many distinct studies are recorded?'
        context = json.dumps({'database': database, 'metric': 'distinct study identifiers'})
        old = f'SELECT COUNT(*) FROM {table};'
        new = f'SELECT COUNT(DISTINCT {column}) FROM {table};'
        feedback = dict(action='REGENERATE_SQL', retry_allowed=True, previous_sql=old,
                        failed_dimensions=['aggregation_correctness'], failed_rule_ids=[],
                        correction_instructions=['Count distinct study identifiers.'])
        def result(sql=new, observation='[(7,)]', answer='7 studies'):
            return {'output':answer,'intermediate_steps':[(SimpleNamespace(tool='sql_db_query',tool_input=sql),observation)]}
        def run(name, responses, fb, check, error=None):
            agent = SQLAgent.__new__(SQLAgent)
            agent.database_name = database
            agent.agent = Mock()
            agent.agent.invoke.side_effect = responses
            original = copy.deepcopy(fb)
            try:
                try:
                    output = agent.answer(question, context, correction_feedback=fb)
                except (ValueError, TypeError) as exc:
                    if error is None or not isinstance(exc,error):
                        raise
                    assert agent.agent.invoke.call_count == 0, 'Invalid feedback reached executor'
                else:
                    assert error is None, 'Expected rejection'
                    prompts = [c.args[0]['input'] for c in agent.agent.invoke.call_args_list]
                    assert prompts and all(question in p and context in p for p in prompts), 'Question/context lost'
                    assert output['answer_verified'] is False
                    if fb is not None:
                        block = SQLAgent.build_correction_feedback_block(fb)
                        assert all(p.count(block)==1 for p in prompts), 'Feedback missing or duplicated'
                    check(output,prompts)
                assert fb == original, 'Feedback mutated'
                passed, detail = True, ''
            except Exception as exc:
                passed, detail = False, f'{type(exc).__name__}: {exc}'
            rows.append(dict(database=database,scenario=name,passed=passed,detail=detail))
            print(f'{database} {name}: {"PASS" if passed else "FAIL"} {detail}')
        def success(out,p):
            assert len(p)==1 and out['attempts']==1 and out['accepted_attempt']==1
            assert out['sql_executed'] and out['final_sql_query']==new and out['final_sql_result']=='[(7,)]'
            assert len(out['execution_history'])==1 and out['execution_history'][0]['query']==new
        def ordinary(out,p):
            success(out,p)
            assert SQL_CORRECTION_FEEDBACK_HEADER not in p[0] and SQL_CORRECTION_RULES not in p[0]
        def retry(out,p):
            assert len(p)==2 and out['attempts']==2 and out['accepted_attempt']==2
            assert 'PREVIOUS ATTEMPT FEEDBACK:' in p[1]
            assert out['final_sql_query']==new and out['final_sql_result']=='[(7,)]'
            assert out['sql_executed'] and len(out['accepted_execution_history'])==1
        def failed_query(out,p):
            retry(out,p)
            assert 'Error: controlled failure' in p[1]
            assert len(out['execution_history'])==2 and not out['execution_history'][0]['sql_executed']
        def exception_retry(out,p):
            retry(out,p)
            assert 'controlled exception' in p[1] and len(out['agent_errors'])==1
        def truncated(out,p):
            retry(out,p)
            assert 'Result truncated: True' in p[1] and out['execution_history'][0]['result_truncated']
        def exhausted(out,p):
            assert len(p)==2 and out['attempts']==2 and not out['sql_executed']
            assert out['accepted_attempt'] is None
        run('ordinary', [result()], None, ordinary)
        run('regenerate_sql', [result()], feedback, success)
        run('retrieve_evidence', [result()], dict(feedback,action='RETRIEVE_EVIDENCE'), success)
        run('failed_query_retry', [result(old,'Error: controlled failure'),result()], feedback, failed_query)
        run('exception_retry', [RuntimeError('controlled exception'),result()], feedback, exception_retry)
        run('truncated_retry', [result(old,'[RESULT TRUNCATED: controlled]'),result()], feedback, truncated)
        run('exhausted_internal_attempts', [result(old,'Error: controlled failure')]*2, feedback, exhausted)
        for name, changes in [('invalid_action',{'action':'ACCEPT'}),('answer_action',{'action':'REGENERATE_ANSWER'}),('retry_denied',{'retry_allowed':False}),('missing_sql',{'previous_sql':''}),('empty_instructions',{'correction_instructions':[]}),('oversized',{'previous_sql':'x'*20001}),('invalid_dimensions',{'failed_dimensions':'aggregation'})]:
            run(name, [], dict(feedback,**changes), None, ValueError)
        run('invalid_type', [], 'invalid', None, TypeError)
    report=Path('data/sql_agent_correction_feedback_results.json')
    report.parent.mkdir(parents=True,exist_ok=True)
    passed=sum(r['passed'] for r in rows)
    report.write_text(json.dumps({'total':len(rows),'passed':passed,'results':rows},indent=2),encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; report: {report}')
    return 0 if passed==len(rows) else 1

if __name__=='__main__':
    raise SystemExit(main())
