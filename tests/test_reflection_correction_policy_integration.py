"""Actual reflection + validator + correction policy; controlled LLM, no API/DB.
Run: python -m tests.test_reflection_correction_policy_integration
"""
import copy
import json
from pathlib import Path
from unittest.mock import Mock
from src.agents.reflection_agent import ReflectionAgent, ReflectionValidation
from src.utils.sql_correction_policy import decide_correction, DIMENSIONS

RULE = 'CPMS_SPECIALTY_SCOPE_001'
BASE = 'SELECT COUNT(*) FROM StudySpecialty'
FLAG = 'IsManagingSpecialty'

def scope(name):
    value = {'managing_only': 1, 'non_managing_only': 0}.get(name)
    return dict(scope=name, resolved=name != 'unresolved',
                required_filter=None if value is None else dict(table='StudySpecialty', column=FLAG, operator='=', value=value),
                prohibit_assignment_filter=None if name == 'unresolved' else name == 'unrestricted')

def run_tests():
    u,m,n,x = map(scope, ('unrestricted','managing_only','non_managing_only','unresolved'))
    complex_sql = BASE + ' WHERE '+FLAG+' IN (1)'
    # label, SQL, selected scope, intent scope, delegated statuses, expected grade/action
    cases = [
        ('verified',BASE,u,u,['PASS'],'FULL','ACCEPT'),
        ('mandatory violation',BASE+' WHERE '+FLAG+'=1',u,u,['PASS'],'PARTIAL','REGENERATE_SQL'),
        ('unresolved intent',BASE,x,x,['PASS'],'PARTIAL','REQUEST_CLARIFICATION'),
        ('conflicting context',BASE,m,n,['PASS'],'PARTIAL','STOP'),
        ('missing scope',BASE,None,m,['PASS'],'PARTIAL','STOP'),
        ('invalid scope',BASE,dict(u,prohibit_assignment_filter=False),u,['PASS'],'PARTIAL','STOP'),
        ('parse failure','SELECT FROM',m,m,['PASS'],'PARTIAL','STOP'),
        ('delegated pass',complex_sql,m,m,['PASS'],'FULL','ACCEPT'),
        ('delegated fail',complex_sql,m,m,['FAIL'],'PARTIAL','STOP'),
        ('delegated unknown',complex_sql,m,m,['UNKNOWN'],'PARTIAL','STOP'),
        ('duplicate assessment',complex_sql,m,m,['PASS','PASS'],'PARTIAL','STOP'),
        ('missing assessment',complex_sql,m,m,[],'PARTIAL','STOP'),
        ('oversized context',BASE,u,u,['PASS'],'PARTIAL','STOP'),
        ('failed execution',BASE,u,u,[],'NONE','STOP'),
        ('answer only',BASE,u,u,['PASS'],'PARTIAL','REGENERATE_ANSWER'),
        ('zero count',BASE,u,u,['PASS'],'FULL','ACCEPT'),
        ('aggregation failure',BASE,u,u,['PASS'],'PARTIAL','REGENERATE_SQL'),
        ('incomplete evidence',BASE,u,u,['PASS'],'PARTIAL','RETRIEVE_EVIDENCE'),
        ('retry exhausted',BASE+' WHERE '+FLAG+'=1',u,u,['PASS'],'PARTIAL','STOP'),
        ('verified at limit',BASE,u,u,['PASS'],'FULL','ACCEPT'),
    ]
    report=[]
    for i,(label,sql,selected,intent,statuses,expected_grade,expected_action) in enumerate(cases,1):
        context={'database':'CPMS'}
        if selected is not None: context['specialty_assignment_context']=selected
        if i==13: context['padding']='x'*26000
        intents={'specialty_assignment_context':intent}
        question={'managing_only':'How many managing specialty assignments?', 'non_managing_only':'How many non-managing specialty assignments?', 'unresolved':'How many MS assignments?'}.get(intent['scope'],'How many specialty assignments regardless of managing status?')
        dimensions=dict.fromkeys(DIMENSIONS,'PASS')
        if i==15: dimensions['answer_faithfulness']='FAIL'
        if i==17: dimensions['aggregation_correctness']='FAIL'
        if i==18: dimensions['evidence_completeness']='FAIL'
        llm=Mock()
        llm.with_structured_output.return_value.invoke.return_value=ReflectionValidation(**dimensions,business_rule_checks=[dict(rule_id=RULE,rule='Specialty assignment scope',status=s,evidence='Controlled assessment') for s in statuses],issues=[],reasoning='Controlled integration response')
        agent=ReflectionAgent(llm=llm,max_context_chars=25000,enable_context_optimisation=True)
        entry=dict(id=f'RCI{i:02d}',label=label,expected_grade=expected_grade,expected_action=expected_action)
        try:
            count=0 if i==16 else 7
            grade=agent.grade_context(question=question,sql_query=sql,sql_context='Error: execution failed' if i==14 else str([(count,)]),semantic_context=json.dumps(context),sql_executed=i!=14,proposed_answer=f'There are {99 if i==15 else count} specialty assignments.',question_intents=intents)
            snapshot=agent.last_validation_result
            before=copy.deepcopy(snapshot)
            decision=decide_correction(snapshot,sql_executed=i!=14,retry_count=2 if i in (19,20) else 0,max_retries=2)
            checks=dict(grade=grade==expected_grade,action=decision['action']==expected_action,snapshot_unchanged=snapshot==before,retry_flag=decision['retry_allowed']==(expected_action in {'REGENERATE_SQL','REGENERATE_ANSWER','RETRIEVE_EVIDENCE'}),llm_calls=llm.with_structured_output.return_value.invoke.call_count==int(i!=14))
            if i in (2,19):
                checks['deterministic_authority']=any(c.get('rule_id')==RULE and c.get('status')=='FAIL' and c.get('validation_method')=='deterministic' for c in snapshot.get('consolidated_rule_checks',[]))
            if i==13: checks['truncation']=snapshot.get('sql_context_truncated') is True
            entry.update(actual_grade=grade,actual_action=decision['action'],checks=checks,passed=all(checks.values()),decision=decision,validation=snapshot)
        except Exception as exc:
            entry.update(passed=False,error=repr(exc))
        report.append(entry)
        print(f"{entry['id']} {label}: {expected_action} -> {entry.get('actual_action')} | {'PASS' if entry['passed'] else 'GAP'} {entry.get('error','')}")
    passed=sum(r['passed'] for r in report)
    false_accept=sum(r.get('actual_action')=='ACCEPT' and r['expected_action']!='ACCEPT' for r in report)
    path=Path('data/reflection_correction_policy_integration_results.json'); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(total=len(report),passed=passed,gaps=len(report)-passed,false_acceptances=false_accept,cases=report),indent=2,default=str),encoding='utf-8')
    print(f'Passed: {passed}/{len(report)}; gaps: {len(report)-passed}; false acceptances: {false_accept}; report: {path}')
    return passed==len(report)

if __name__=='__main__':
    raise SystemExit(0 if run_tests() else 1)
