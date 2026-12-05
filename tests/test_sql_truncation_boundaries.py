"""Actual SQL tool boundary checks using synthetic SQLite data only."""
import json
import tempfile
from pathlib import Path
from sqlalchemy import create_engine, text
from langchain_community.utilities import SQLDatabase
from src.agents.sql_agent import SQLAgent, LimitedSQLQueryTool


def main():
    rows = []
    # For a single ASCII string, repr([(value,)]) adds seven characters.
    cases = [
        ('TB01', 'X'*299, None, 0, 'SELECT value FROM evidence', False),
        ('TB02', 'X'*300, None, 0, 'SELECT value FROM evidence', False),
        ('TB03', 'X'*301, None, 0, 'SELECT value FROM evidence', False),
        ('TB04', 'X'*450, None, 0, 'SELECT value FROM evidence', False),
        ('TB05', 'Further information is available...', None, 0, 'SELECT value FROM evidence', False),
        ('TB06', 'Further information is available…', None, 0, 'SELECT value FROM evidence', False),
        *[(f'TB{i:02}', 'X'*(n-len(repr([('',)]))), None, 0, 'SELECT value FROM evidence', n>12000) for i,n in [(7,11999),(8,12000),(9,12001)]],
        ('TB10', 'X'*450, 'Y'*700, 0, 'SELECT value, other FROM evidence', False),
        ('TB11', 'X', None, 0, 'SELECT value FROM evidence WHERE 0', False),
        ('TB12', None, None, 0, 'SELECT value FROM evidence', False),
        ('TB13', 'X', None, 0, 'SELECT COUNT(*) FROM evidence WHERE 0', False),
        ('TB14', 'X'*450, None, 300, 'SELECT value FROM evidence', True),
        ('TB15', 'X'*299, None, 300, 'SELECT value FROM evidence', False),
    ]
    for database in ('CPMS_RAG','BPoR'):
        for scenario,value,other,limit,query,truncated in cases:
            row = dict(database=database, scenario=scenario, cell_limit=limit)
            try:
                with tempfile.TemporaryDirectory() as directory:
                    engine=create_engine('sqlite:///'+str(Path(directory)/'boundary.db'))
                    try:
                        with engine.begin() as conn:
                            conn.execute(text('CREATE TABLE evidence (value TEXT, other TEXT)'))
                            conn.execute(text('INSERT INTO evidence VALUES (:value,:other)'),dict(value=value,other=other))
                            expected=repr([tuple(r) for r in conn.execute(text(query)).fetchall()])
                        db=SQLDatabase(engine,include_tables=['evidence'],sample_rows_in_table_info=0,max_string_length=limit)
                        raw=db.run(query)
                        observation=LimitedSQLQueryTool(db=db).invoke({'query':query})
                        flags=SQLAgent.classify_sql_result(observation)
                        checks=dict(executed=flags['sql_executed'] is True,complete=flags['result_complete'] is (not truncated),truncated=flags['result_truncated'] is truncated)
                        if not truncated: checks['exact_evidence']=observation==expected
                        if scenario in ('TB07','TB08','TB09'): checks['boundary_length']=len(expected)=={'TB07':11999,'TB08':12000,'TB09':12001}[scenario]
                        if scenario=='TB14': checks['legacy_shortening_observed']=raw!=expected
                        row.update(checks=checks,gaps=[k for k,v in checks.items() if not v],expected_length=len(expected),raw_length=len(raw),observation_length=len(observation),classification=flags)
                        row['status']='GAP' if row['gaps'] else 'PASS'
                    finally:
                        engine.dispose()
            except Exception as exc:
                row.update(status='ERROR',error=f'{type(exc).__name__}: {exc}')
            rows.append(row)
            print(database,scenario,row['status'],row.get('gaps',row.get('error','')))
    passed=sum(r['status']=='PASS' for r in rows)
    gaps=sum(r['status']=='GAP' for r in rows)
    errors=sum(r['status']=='ERROR' for r in rows)
    path=Path('data/sql_truncation_boundaries_results.json')
    if path.exists(): path=Path('data/sql_truncation_boundaries_rerun.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(total=len(rows),passed=passed,gaps=gaps,errors=errors,results=rows),indent=2),encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; gaps: {gaps}; errors: {errors}; report: {path}')
    return int(passed!=len(rows))

if __name__=='__main__':
    raise SystemExit(main())
