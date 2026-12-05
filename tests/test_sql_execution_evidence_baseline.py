"""Controlled SQL evidence baseline; no organisational database or LLM calls."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from sqlalchemy import create_engine, text
from langchain_community.utilities import SQLDatabase
from src.agents.sql_agent import SQLAgent, LimitedSQLQueryTool


def main():
    rows = []
    for database in ('CPMS_RAG', 'BPoR'):
        query = 'SELECT COUNT(*) FROM evidence;'
        def response(observation='[(7,)]', answer='7 records'):
            return dict(output=answer, intermediate_steps=[(SimpleNamespace(tool='sql_db_query', tool_input=query), observation)])
        def invoke(responses):
            agent = SQLAgent.__new__(SQLAgent)
            agent.database_name = database
            agent.agent = Mock()
            agent.agent.invoke.side_effect = responses
            out = agent.answer('How many records?', '{}')
            return out, [c.args[0]['input'] for c in agent.agent.invoke.call_args_list]
        def run(scenario, check):
            try:
                checks, details = check()
                gaps = [k for k,v in checks.items() if not v]
                status = 'GAP' if gaps else 'PASS'
                row = dict(database=database, scenario=scenario, status=status, gaps=gaps, checks=checks, details=details)
            except Exception as exc:
                row = dict(database=database, scenario=scenario, status='ERROR', error=f'{type(exc).__name__}: {exc}')
            rows.append(row)
            print(database, scenario, row['status'], row.get('gaps', row.get('error', '')))
        def first():
            out,_ = invoke([response()])
            h=out['execution_history']
            return dict(accepted=out['accepted_attempt']==1, query=len(h)==1 and h[0]['query']==query, result=out['final_sql_result']=='[(7,)]', unverified=out['answer_verified'] is False), {}
        def retry():
            out,_=invoke([response('Error: controlled failure','Initial rejected candidate'),response()])
            h=out['execution_history']
            attempts=out.get('attempt_history',[])
            return dict(two_queries=len(h)==2 and [r['attempt'] for r in h]==[1,2], failed_retained=not h[0]['sql_executed'], accepted=out['accepted_attempt']==2, rejected_candidate=any(r.get('candidate_answer')=='Initial rejected candidate' for r in attempts)), {'returned_keys':sorted(out)}
        def feedback():
            out,prompts=invoke([response('Error: controlled failure'),response()])
            attempts=out.get('attempt_history',[])
            return dict(feedback_delivered=len(prompts)==2 and 'PREVIOUS ATTEMPT FEEDBACK:' in prompts[1] and 'controlled failure' in prompts[1], feedback_preserved=any('controlled failure' in str(r.get('retry_feedback','')) for r in attempts)), {}
        def timing():
            out,_=invoke([response('Error: controlled failure'),response()])
            attempts=out.get('attempt_history',[])
            return dict(total_duration=out['execution_time']>=0, attempt_durations=len(attempts)==2 and all(type(r.get('execution_time')) in (int,float) and r['execution_time']>=0 for r in attempts)), {}
        def truncation(cell):
            with tempfile.TemporaryDirectory() as directory:
                engine=create_engine('sqlite:///'+str(Path(directory)/'evidence.db'))
                try:
                    original='X'*450 if cell else 'Y'*290
                    count=1 if cell else 60
                    with engine.begin() as conn:
                        conn.execute(text('CREATE TABLE evidence (id INTEGER PRIMARY KEY, value TEXT)'))
                        conn.execute(text('INSERT INTO evidence(value) VALUES (:value)'),[{'value':original} for _ in range(count)])
                    db=SQLDatabase(engine, include_tables=['evidence'], sample_rows_in_table_info=0,max_string_length=300)
                    tool=LimitedSQLQueryTool(db=db)
                    observation=tool.invoke({'query':'SELECT value FROM evidence ORDER BY id'})
                    classification=SQLAgent.classify_sql_result(observation)
                    shortened=(original not in observation) if cell else ('RESULT TRUNCATED' in observation)
                    detected=classification['result_truncated'] is True and classification['result_complete'] is False
                    return dict(truncation_handled=(detected if shortened else classification['result_complete'] is True), successful_execution=classification['sql_executed'] is True), dict(original_cell_length=len(original), row_count=count, observation_length=len(observation), shortening_observed=shortened, classification=classification)
                finally:
                    engine.dispose()
        for name,check in [('SE01',first),('SE02',retry),('SE03',feedback),('SE04',timing),('SE05',lambda:truncation(False)),('SE06',lambda:truncation(True))]:
            run(name,check)
    passed=sum(r['status']=='PASS' for r in rows)
    gaps=sum(r['status']=='GAP' for r in rows)
    errors=sum(r['status']=='ERROR' for r in rows)
    path=Path('data/sql_execution_evidence_baseline_results.json')
    if path.exists(): path=Path('data/sql_execution_evidence_baseline_rerun.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(total=len(rows),passed=passed,gaps=gaps,errors=errors,results=rows),indent=2),encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; gaps: {gaps}; errors: {errors}; report: {path}')
    return int(passed!=len(rows))

if __name__=='__main__':
    raise SystemExit(main())
