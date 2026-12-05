"""Exercise actual grade_context and SQL validator with controlled LLM output.
Synthetic SQL evidence; no database execution or API calls.
Run from project root: python -m tests.test_reflection_agent_integration
"""
import json
from pathlib import Path
from unittest.mock import Mock
from src.agents.reflection_agent import ReflectionAgent, ReflectionValidation

RULE = 'CPMS_SPECIALTY_SCOPE_001'
BASE = 'SELECT COUNT(*) FROM StudySpecialty'
FLAG = 'IsManagingSpecialty'

def scope(name):
    value = {'managing_only': 1, 'non_managing_only': 0}.get(name)
    return dict(scope=name, resolved=name != 'unresolved',
                required_filter=None if value is None else dict(table='StudySpecialty', column=FLAG, operator='=', value=value),
                prohibit_assignment_filter=None if name == 'unresolved' else name == 'unrestricted')

def run_tests():
    u, m, n, x = map(scope, ('unrestricted','managing_only','non_managing_only','unresolved'))
    complex_sql = BASE + ' WHERE '+FLAG+' IN (1)'
    # label, SQL, selected scope, intent scope, LLM rule statuses,
    # expected deterministic status, consolidated status, grade
    cases = [
        ('all dimensions pass',BASE,u,u,['PASS'],'PASS','PASS','FULL'),
        ('mandatory violation',BASE+' WHERE '+FLAG+'=1',u,u,['PASS'],'FAIL','FAIL','PARTIAL'),
        ('unresolved intent',BASE,x,x,['PASS'],'UNKNOWN','UNKNOWN','PARTIAL'),
        ('conflicting context',BASE,m,n,['PASS'],'UNKNOWN','UNKNOWN','PARTIAL'),
        ('missing selected scope',BASE,None,m,['PASS'],'UNKNOWN','UNKNOWN','PARTIAL'),
        ('invalid scope',BASE,dict(u,prohibit_assignment_filter=False),u,['PASS'],'UNKNOWN','UNKNOWN','PARTIAL'),
        ('SQL parse failure','SELECT FROM',m,m,['PASS'],'UNKNOWN','UNKNOWN','PARTIAL'),
        ('delegated pass',complex_sql,m,m,['PASS'],'UNKNOWN','PASS','FULL'),
        ('delegated fail',complex_sql,m,m,['FAIL'],'UNKNOWN','FAIL','PARTIAL'),
        ('delegated unknown',complex_sql,m,m,['UNKNOWN'],'UNKNOWN','UNKNOWN','PARTIAL'),
        ('duplicate assessments',complex_sql,m,m,['PASS','PASS'],'UNKNOWN','UNKNOWN','PARTIAL'),
        ('missing assessment',complex_sql,m,m,[],'UNKNOWN','UNKNOWN','PARTIAL'),
        ('truncated semantic context',BASE,u,u,['PASS'],'PASS','PASS','PARTIAL'),
        ('failed execution',BASE,u,u,[],None,None,'NONE'),
        ('incorrect proposed answer',BASE,u,u,['PASS'],'PASS','PASS','PARTIAL'),
        ('zero count',BASE,u,u,['PASS'],'PASS','PASS','FULL'),
    ]
    report=[]
    for i,(label,sql,selected,intent,statuses,expected_initial,expected_final,expected_grade) in enumerate(cases,1):
        cid=f'RI{i:02d}'
        context={'database':'CPMS'}
        if selected is not None: context['specialty_assignment_context']=selected
        if i==13: context['padding']='x'*21000
        intents={'specialty_assignment_context':intent}
        question={'managing_only':'How many managing specialty assignments?', 'non_managing_only':'How many non-managing specialty assignments?', 'unresolved':'How many MS assignments?'}.get(intent['scope'],'How many specialty assignments regardless of managing status?')
        dimensions={k:'PASS' for k in ('evidence_relevance','business_concept_alignment','entity_grain_correctness','aggregation_correctness','temporal_correctness','mandatory_rule_compliance','evidence_completeness','answer_faithfulness')}
        if i==15: dimensions['answer_faithfulness']='FAIL'
        llm=Mock()
        llm.with_structured_output.return_value.invoke.return_value=ReflectionValidation(**dimensions, business_rule_checks=[dict(rule_id=RULE,rule='Specialty assignment scope',status=s,evidence='Controlled assessment for integration testing') for s in statuses],issues=[],reasoning='Controlled test response')
        agent=ReflectionAgent(llm=llm,max_context_chars=20000)
        entry=dict(id=cid,label=label,expected_grade=expected_grade,expected_initial=expected_initial,expected_final=expected_final)
        try:
            count=0 if i==16 else 7
            grade=agent.grade_context(question=question,sql_query=sql,sql_context='Error: execution failed' if i==14 else str([(count,)]),semantic_context=json.dumps(context),sql_executed=i!=14,proposed_answer=f'There are {99 if i==15 else count} specialty assignments.',question_intents=intents)
            result=agent.last_validation_result
            initial=(result.get('deterministic_validation') or {}).get('all_rule_checks',[])
            final=result.get('consolidated_rule_checks',[])
            a=[c for c in initial if c.get('rule_id')==RULE]; b=[c for c in final if c.get('rule_id')==RULE]
            actual_initial=a[0]['status'] if len(a)==1 else None
            actual_final=b[0]['status'] if len(b)==1 else None
            expected_compliance=expected_final
            calls=llm.with_structured_output.return_value.invoke.call_count
            ok=(grade==expected_grade and actual_initial==expected_initial and actual_final==expected_final and len(a)==int(i!=14) and len(b)==int(i!=14) and result.get('mandatory_rule_compliance')==expected_compliance and calls==int(i!=14))
            if i!=14: ok=ok and result.get('question_intents')==intents and result.get('context_grade')==grade
            if i==13: ok=ok and result.get('sql_context_truncated') is True
            entry.update(actual_grade=grade,actual_initial=actual_initial,actual_final=actual_final,mandatory_compliance=result.get('mandatory_rule_compliance'),llm_calls=calls,passed=bool(ok),validation=result)
        except Exception as exc:
            entry.update(passed=False,error=repr(exc))
        report.append(entry)
        print(f"{cid}: {'PASSED' if entry['passed'] else 'GAP'} | {label} | expected={expected_grade} actual={entry.get('actual_grade')} | {entry.get('error','')}")
    passed=sum(c['passed'] for c in report)
    false_full=sum(c.get('actual_grade')=='FULL' and c['expected_grade']!='FULL' for c in report)
    false_rejection=sum(c.get('actual_grade') in ('PARTIAL','NONE') and c['expected_grade']=='FULL' for c in report)
    path=Path('data/reflection_agent_integration_results.json'); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(total=len(report),passed=passed,gaps=len(report)-passed,false_full=false_full,false_rejection=false_rejection,cases=report),indent=2,default=str),encoding='utf-8')
    print(f'Total tests: {len(report)}\nPassed: {passed}\nGaps: {len(report)-passed}\nFalse FULL grades: {false_full}\nFalse rejections: {false_rejection}\nReport: {path.resolve()}')
    return passed==len(report)

if __name__=='__main__':
    raise SystemExit(0 if run_tests() else 1)
