"""Controlled evidence baseline; gaps are reported, not treated as runtime errors."""
from copy import deepcopy
from pathlib import Path
import json
from src.utils.sql_corrective_execution import run_corrective_execution
from src.utils.sql_correction_policy import DIMENSIONS

CASES = [('CE01',['FULL']),('CE02',['sql','FULL']),('CE03',['answer','FULL']),('CE04',['evidence','FULL']),('CE05',['exception']),('CE06',['sql','sql','FULL'])]

def evaluate(db, case, grades):
    calls=[]; reflections=[]; revisions=[]; originals=[]
    def execute(q,c,f):
        n=len(calls)+1; calls.append(deepcopy(f))
        sql=f'SELECT {n}'; value=f'[({n},)]'
        record=dict(database=db,query=sql,result=value,sql_executed=True,result_complete=True,result_truncated=False,execution_error=None)
        records=[record]
        if case=='CE04' and n==2:
            records.insert(0,dict(record,query='SELECT COUNT(*) FROM Study' if db=='CPMS_RAG' else 'SELECT COUNT(*) FROM studyBPoR',result='[(10,)]'))
        result=dict(database=db,answer=f'candidate {n}',sql_executed=True,final_sql_query=sql,final_sql_result=value,accepted_execution_history=records,execution_history=deepcopy(records),execution_time=0.1,attempts=1)
        originals.append(result)
        return result
    def reflect(q,r):
        grade=grades[len(reflections)]; reflections.append(deepcopy(r))
        if grade=='exception': raise RuntimeError('controlled reflection failure')
        dims={k:'PASS' for k in DIMENSIONS}
        mapping={'sql':'aggregation_correctness','answer':'answer_faithfulness','evidence':'evidence_completeness'}
        if grade in mapping: dims[mapping[grade]]='FAIL'
        return dict(context_grade='FULL' if grade=='FULL' else 'PARTIAL',llm_validation=dims,deterministic_validation={'sql_parsed':True},consolidated_rule_checks=[],mandatory_rule_compliance='PASS',sql_context_truncated=False)
    def revise(q,r,f):
        revisions.append(deepcopy(r)); return 'revised candidate'
    out=run_corrective_execution(question='controlled question',database=db,semantic_context='{}',execute_sql=execute,reflect=reflect,regenerate_answer=revise)
    cycles=out['cycles']; results=[c.get('result',{}) for c in cycles]
    checks={}
    checks['ordered_cycles']=[c['cycle'] for c in cycles]==list(range(len(grades)))
    checks['outcome']=out['accepted']==(case!='CE05') and out['correction_action']==('STOP' if case=='CE05' else 'ACCEPT')
    checks['callback_counts']=len(calls)==(1 if case=='CE03' else len(grades)) and len(reflections)==len(grades) and len(revisions)==int(case=='CE03')
    checks['snapshots']=len(results)==len(reflections) and all(all(r.get(k)==s.get(k) for k in ('final_sql_query','final_sql_result','answer','execution_history','accepted_execution_history')) for r,s in zip(results,reflections))
    checks['verification']=all(r.get('answer_verified') is (case!='CE05' and i==len(results)-1) for i,r in enumerate(results))
    checks['effective_decisions']=all(c.get('effective_action') for c in cycles)
    if case=='CE03':
        checks['explicit_reuse']=cycles[-1].get('sql_evidence_reused') is True and cycles[-1].get('sql_executed_in_cycle') is False and cycles[-1].get('cycle_type')=='REGENERATE_ANSWER'
        checks['unchanged_sql']=results[0].get('execution_history')==results[-1].get('execution_history') and results[-1].get('answer')=='revised candidate'
    if case=='CE04': checks['additional_evidence']=len(results[-1].get('accepted_execution_history',[]))==2
    if case=='CE05': checks['exception_retained']=cycles[-1].get('error_type')=='RuntimeError' and out['answer'] is None and bool(results[-1].get('final_sql_query'))
    if case=='CE06':
        originals[0]['execution_history'][0]['result']='MUTATED'
        checks['independent_snapshots']=results[0].get('execution_history')==reflections[0]['execution_history'] and len({r.get('final_sql_query') for r in results})==3
    checks={k:bool(v) for k,v in checks.items()}
    return dict(database=db,scenario=case,passed=all(checks.values()),checks=checks,failed_checks=[k for k,v in checks.items() if not v],observed_cycles=cycles,sql_invocations=len(calls),reflection_invocations=len(reflections),answer_corrections=len(revisions))

def main():
    rows=[]
    for db in ('CPMS_RAG','BPoR'):
        for case,grades in CASES:
            try: row=evaluate(db,case,grades)
            except Exception as exc: row=dict(database=db,scenario=case,passed=False,error_type=type(exc).__name__,error=str(exc))
            rows.append(row)
            print(db,case,'PASS' if row['passed'] else 'ERROR' if 'error' in row else 'GAP',row.get('failed_checks',row.get('error','')))
    passed=sum(r['passed'] for r in rows); errors=sum('error' in r for r in rows)
    report=dict(total=len(rows),passed=passed,gaps=len(rows)-passed-errors,errors=errors,results=rows)
    p=Path('data/corrective_cycle_evidence_baseline_results.json'); p.parent.mkdir(exist_ok=True)
    if p.exists(): p=p.with_name('corrective_cycle_evidence_baseline_rerun.json')
    p.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; gaps: {report["gaps"]}; errors: {errors}; report: {p}')
    return int(passed!=len(rows))
if __name__=='__main__': raise SystemExit(main())
