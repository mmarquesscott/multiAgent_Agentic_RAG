"""Controlled orchestration tests using the real correction policy."""
from copy import deepcopy
import json
from pathlib import Path
from src.utils.sql_corrective_execution import run_corrective_execution
from src.utils.sql_correction_policy import DIMENSIONS


def main():
    rows=[]
    for db in ('CPMS_RAG','BPoR'):
        for name, grades, expected, count in [
            ('initial_accept',['FULL'],'ACCEPT',0),
            ('sql_recovery',['sql','FULL'],'ACCEPT',1),
            ('two_retries',['sql','sql','FULL'],'ACCEPT',2),
            ('exhaustion',['sql']*3,'STOP',2),
            ('evidence',['evidence','FULL'],'ACCEPT',1),
            ('answer',['answer','FULL'],'ACCEPT',1),
            ('no_answer_callback',['answer'],'STOP',0),
            ('unknown',['unknown'],'STOP',0),
            ('clarify',['clarify'],'REQUEST_CLARIFICATION',0),
            ('wrong_database',['FULL'],'STOP',0),
            ('missing_evidence',['FULL'],'STOP',0),
            ('exception',['sql','FULL'],'STOP',1),
        ]:
            calls=[]; reflections=[]; answers=[]
            def execute(q,c,f):
                calls.append((q,c,deepcopy(f)))
                if name=='exception' and len(calls)==2: raise RuntimeError('controlled')
                sql='SELECT '+str(len(calls))
                return dict(database='wrong' if name=='wrong_database' else db, answer='result', sql_executed=True, final_sql_query=sql, final_sql_result='[(1,)]', accepted_execution_history=[] if name=='missing_evidence' else [dict(database=db,query=sql,result='[(1,)]',sql_executed=True,result_complete=True,result_truncated=False,execution_error=None)])
            def reflect(q,r):
                grade=grades[len(reflections)]; reflections.append(deepcopy(r))
                dims={k:'PASS' for k in DIMENSIONS}
                checks=[]
                if grade=='sql': dims['aggregation_correctness']='FAIL'
                if grade=='evidence': dims['evidence_completeness']='FAIL'
                if grade=='answer': dims['answer_faithfulness']='FAIL'
                if grade=='unknown': dims['aggregation_correctness']='UNKNOWN'
                if grade=='clarify': checks=[dict(status='UNKNOWN',uncertainty_type='unresolved_question_intent')]
                return dict(context_grade='FULL' if grade=='FULL' else 'PARTIAL',llm_validation=dims,deterministic_validation={'sql_parsed':True},consolidated_rule_checks=checks,mandatory_rule_compliance='PASS',sql_context_truncated=False)
            def revise(q,r,f):
                answers.append(f); return 'revised result'
            out=run_corrective_execution(question='original',database=db,semantic_context='context',execute_sql=execute,reflect=reflect,regenerate_answer=None if name=='no_answer_callback' else revise)
            passed=(out['correction_action']==expected and out['reflection_retry_count']==count and out['accepted']==(expected=='ACCEPT') and (out['answer'] is not None)==out['accepted'] and all(q=='original' and c=='context' for q,c,f in calls) and all(f is not None and f['previous_sql'] for q,c,f in calls[1:]) and all(r['answer_verified'] is False for r in reflections))
            if name=='answer': passed=passed and len(calls)==1 and len(answers)==1 and reflections[0]['final_sql_query']==reflections[1]['final_sql_query'] and out['answer']=='revised result'
            rows.append(dict(database=db,name=name,passed=passed,expected=expected,actual=out['correction_action'],retries=out['reflection_retry_count']))
            print(db,name,expected,out['correction_action'],'PASS' if passed else 'FAIL')
    report=dict(total=len(rows),passed=sum(r['passed'] for r in rows),results=rows)
    p=Path('data/sql_corrective_execution_results.json'); p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"Passed: {report['passed']}/{report['total']}; report: {p}")
    return int(report['passed']!=report['total'])

if __name__=='__main__': raise SystemExit(main())
