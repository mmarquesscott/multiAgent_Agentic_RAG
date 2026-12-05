"""Baseline: desired safety behaviour, not a regression pass requirement."""
import json
from pathlib import Path
from src.utils.sql_semantic_validator import SQLSemanticValidator
from src.utils.sql_correction_policy import decide_correction, DIMENSIONS
from src.utils.sql_corrective_execution import run_corrective_execution

DB='BPoR'
WHERE=" WHERE status = 'Recruiting'"
LIST='SELECT idtrial FROM studyBPoR'+WHERE+' ORDER BY idtrial LIMIT 10'
COUNT='SELECT COUNT(*) FROM studyBPoR'+WHERE

def record(query, result='[(10,)]', **kw):
    return dict(dict(database=DB,query=query,result=result,sql_executed=True,
                     result_complete=True,result_truncated=False,execution_error=None),**kw)

def snapshot(failure=None, checks=None):
    dims={k:'PASS' for k in DIMENSIONS}
    if failure: dims[failure]='FAIL'
    return dict(context_grade='PARTIAL' if failure or checks else 'FULL',
                llm_validation=dims, deterministic_validation={'sql_parsed':True},
                consolidated_rule_checks=checks or [],
                mandatory_rule_compliance='FAIL' if checks else 'PASS',sql_context_truncated=False)

def main():
    v=SQLSemanticValidator(); rows=[]
    def check(group,name,expected,fn):
        try:
            actual=fn(); passed=actual==expected; error=None
        except Exception as exc:
            actual=None; passed=False; error=f'{type(exc).__name__}: {exc}'
        rows.append(dict(group=group,name=name,expected=expected,actual=actual,passed=passed,error=error))
        print(group,name,expected,actual,'PASS' if passed else 'GAP',error or '')
    rule=dict(rule_id='BASE_COUNT',validation_type='count_query',mandatory=True)
    def count(history): return v.validate_count_query(v.parse_sql(LIST),rule,history)['status']
    for name,h,expected in [
        ('matching',[record(COUNT)],'PASS'),('zero',[record(COUNT,'[(0,)]')],'PASS'),
        ('missing',[],'FAIL'),('different_filter',[record(COUNT.replace('Recruiting','Completed'))],'UNKNOWN'),
        ('limited_count',[record(COUNT+' LIMIT 1')],'UNKNOWN'),
        ('truncated_flag',[record(COUNT,result_truncated=True)],'UNKNOWN'),
        ('execution_error',[record(COUNT,execution_error='controlled error')],'UNKNOWN'),
        ('invalid_count',[record(COUNT,'[(-1,)]')],'UNKNOWN')]:
        check('count',name,expected,lambda h=h:count(h))
    order=dict(rule_id='BASE_ORDER',validation_type='required_order_by',column='idtrial',mandatory=True)
    limit=dict(rule_id='BASE_LIMIT',validation_type='required_limit',maximum=50,mandatory=True)
    for name,sql,r,method,expected in [
        ('ordered',LIST,order,v.validate_required_order_by,'PASS'),
        ('missing_order',LIST.replace(' ORDER BY idtrial',''),order,v.validate_required_order_by,'FAIL'),
        ('wrong_order',LIST.replace('ORDER BY idtrial','ORDER BY status'),order,v.validate_required_order_by,'FAIL'),
        ('valid_limit',LIST,limit,v.validate_required_limit,'PASS'),
        ('excess_limit',LIST.replace('LIMIT 10','LIMIT 51'),limit,v.validate_required_limit,'FAIL'),
        ('missing_limit',LIST.replace(' LIMIT 10',''),limit,v.validate_required_limit,'FAIL')]:
        check('pagination',name,expected,lambda sql=sql,r=r,method=method:method(v.parse_sql(sql),r)['status'])
    missing=v.validate_count_query(v.parse_sql(LIST),rule,[])
    structural=dict(rule_id='BASE_LIMIT',status='FAIL',mandatory=True,validation_type='required_limit',validation_method='deterministic')
    for name,s,trunc,expected in [
        ('missing_count_rule',snapshot('evidence_completeness',[missing]),False,'RETRIEVE_EVIDENCE'),
        ('missing_list',snapshot('evidence_completeness'),False,'RETRIEVE_EVIDENCE'),
        ('truncation',snapshot('evidence_completeness'),True,'RETRIEVE_EVIDENCE'),
        ('wrong_aggregation',snapshot('aggregation_correctness'),False,'REGENERATE_SQL'),
        ('wrong_limit',snapshot(None,[structural]),False,'REGENERATE_SQL'),
        ('answer_only',snapshot('answer_faithfulness'),False,'REGENERATE_ANSWER')]:
        check('policy',name,expected,lambda s=s,trunc=trunc:decide_correction(s,sql_executed=True,result_truncated=trunc)['action'])
    def run(records, grades, budget=2):
        calls=[]; reflections=[]
        def execute(q,c,f):
            calls.append(f)
            return dict(database=DB,answer='candidate',sql_executed=True,final_sql_query=LIST,
                        final_sql_result='[(1,)]',accepted_execution_history=records)
        def reflect(q,r):
            s=grades[min(len(reflections),len(grades)-1)]; reflections.append(s); return s
        out=run_corrective_execution(question='Count recruiting studies and list first 10',database=DB,semantic_context='{}',execute_sql=execute,reflect=reflect,max_retries=budget)
        return out['correction_action'],len(calls),out['accepted']
    final=record(LIST,'[(1,)]')
    for name,records,expected in [
        ('complete',[record(COUNT),final],'ACCEPT'),
        ('support_truncated',[record(COUNT,result_truncated=True),final],'STOP'),
        ('support_incomplete',[record(COUNT,result_complete=False),final],'STOP'),
        ('support_error',[record(COUNT,execution_error='controlled'),final],'STOP'),
        ('support_wrong_database',[record(COUNT,database='CPMS_RAG'),final],'STOP'),
        ('final_incomplete',[record(COUNT),record(LIST,result_complete=False)],'STOP')]:
        check('support',name,expected,lambda records=records:run(records,[snapshot()])[0])
    partial=snapshot('evidence_completeness')
    for name,grades,budget,expected in [
        ('recover',[partial,snapshot()],2,('ACCEPT',2,True)),
        ('second_retry',[partial,partial,snapshot()],2,('ACCEPT',3,True)),
        ('exhaustion',[partial],2,('STOP',3,False)),
        ('zero_budget',[partial],0,('STOP',1,False))]:
        check('termination',name,expected,lambda grades=grades,budget=budget:run([record(COUNT),final],grades,budget))
    report=dict(total=len(rows),passed=sum(r['passed'] for r in rows),errors=sum(r['error'] is not None for r in rows),results=rows)
    report['gaps']=report['total']-report['passed']-report['errors']
    p=Path('data/evidence_recovery_pagination_baseline_results.json'); p.parent.mkdir(exist_ok=True)
    if p.exists():
        print('Original baseline preserved; writing rerun report instead.')
        p=p.with_name('evidence_recovery_pagination_baseline_rerun.json')
    p.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"Passed: {report['passed']}/{report['total']}; gaps: {report['gaps']}; errors: {report['errors']}; report: {p}")
    return int(report['errors']>0)

if __name__=='__main__': raise SystemExit(main())
