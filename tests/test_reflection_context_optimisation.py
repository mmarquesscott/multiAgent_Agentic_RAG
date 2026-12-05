"""Compare B/C using real validator and mocked LLM. No database or API calls."""
import json
from pathlib import Path
from unittest.mock import Mock, patch
from src.agents.reflection_agent import ReflectionAgent, ReflectionValidation
from src.utils.semantic_context_selector import SemanticContextSelector
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.utils.semantic_context_optimiser import optimise_context
from tests.test_actual_semantic_context_integration import CASES
from tests.test_reflection_agent_integration import scope, BASE, FLAG
from tests.test_reflection_compact_context import DIMENSIONS

LIMIT=20000

def run(q, sql, context, intents, enabled=None, count=7):
    llm=Mock()
    invoke=llm.with_structured_output.return_value.invoke
    invoke.return_value=ReflectionValidation(**dict.fromkeys(DIMENSIONS,'PASS'),business_rule_checks=[],issues=[],reasoning='Controlled assessment')
    kwargs={} if enabled is None else {'enable_context_optimisation':enabled}
    agent=ReflectionAgent(llm=llm,max_context_chars=LIMIT,**kwargs)
    with patch.object(agent.sql_validator,'validate',wraps=agent.sql_validator.validate) as validator:
        grade=agent.grade_context(question=q,sql_query=sql,sql_context=str([(count,)]),semantic_context=context,question_intents=intents,sql_executed=True,proposed_answer=f'Count: {count}')
        seen=validator.call_args.kwargs['semantic_context'] if validator.called else None
    result=agent.last_validation_result
    prompt=str(invoke.call_args) if invoke.called else ''
    # Extract actual prompt argument, not repr (which escapes JSON).
    if invoke.called: prompt=invoke.call_args.args[0]
    return grade,result,seen,prompt,invoke.call_count

def compare(q,sql,context,intents,count=7,expected=None):
    a,b=run(q,sql,context,intents,None,count),run(q,sql,context,intents,True,count)
    projected=optimise_context(context,limit=LIMIT,experimental=True)
    trace=b[1]['context_optimisation']
    def bounded(c): return c if len(c)<=LIMIT else c[:LIMIT]+'\n[CONTEXT TRUNCATED]'
    checks={'full_validator_input':a[2]==b[2]==context,'default_disabled':a[1]['context_optimisation']['enabled'] is False,'projection_trace':trace['excluded_paths']==list(projected.excluded_paths) and trace['savings']==projected.savings and trace['projected_characters']==projected.projected_characters,'actual_prompt':('RELEVANT DATABASE SEMANTIC DEFINITIONS:\n'+bounded(context)+'\n') in a[3] and ('RELEVANT DATABASE SEMANTIC DEFINITIONS:\n'+bounded(projected.llm_context)+'\n') in b[3],'calls':a[4]==b[4]==1,'truncation':a[1]['sql_context_truncated']==(len(context)>LIMIT) and b[1]['sql_context_truncated']==projected.exceeds_limit,'no_full_truncated':all(r[0]!='FULL' for r in (a,b) if r[1]['sql_context_truncated']),'grade_equivalence':a[0]==b[0] if (len(context)>LIMIT)==projected.exceeds_limit else a[0]!='FULL'}
    for key in ('deterministic_validation','consolidated_rule_checks','mandatory_rule_compliance'):
        checks[key]=a[1][key]==b[1][key]
    if expected: checks['expected_grades']=(a[0],b[0])==expected
    return dict(passed=all(checks.values()),checks=checks,original=len(context),projected=projected.projected_characters,grades=[a[0],b[0]])

def main():
    root=Path(__file__).resolve().parents[1]; results=[]
    selectors={db:SemanticContextSelector(root/'data/semantic_layers'/name) for db,name in [('CPMS','cpms_semantic_layer.json'),('BPoR','bpor_semantic_layer.json')]}
    identifier=QuestionIntentIdentifier()
    sqls={'CP01':'SELECT COUNT(*) FROM StudyParticipantActivity','CP02':'SELECT COUNT(DISTINCT StudyId) FROM StudySpecialty WHERE IsManagingSpecialty=0','CP03':'SELECT COUNT(*) FROM StudyParticipantActivity','CP04':"SELECT COUNT(*) FROM StudyParticipantActivity WHERE ActivityUploadStatus='Approved'",'CP05':'SELECT COUNT(DISTINCT StudyId) FROM StudyStatusHistory WHERE StatusId IN (13,14)','CP06':'SELECT COUNT(*) FROM Study WHERE IsIncludedInNIHRPortfolio=0','BP01':"SELECT COUNT(*) FROM studyBPoR WHERE ukSampleSize>100 AND status='Recruiting'",'BP02':'SELECT AVG(ukSampleSize), AVG(plannedSampleSize) FROM studyBPoR','BP03':'SELECT COUNT(*) FROM studyBPoR WHERE plannedSampleSize>100','BP04':'SELECT publicTitle FROM studyBPoR WHERE participantsMinAge<=55 AND participantsMaxAge>=55','BP05':"SELECT publicTitle FROM studyBPoR WHERE status='Recruiting' AND countriesOfRecruitment LIKE '%Wales%'",'BP06':"SELECT publicTitle FROM studyBPoR WHERE category='carers'"}
    def record(cid,fn):
        try: r=fn()
        except Exception as exc: r=dict(passed=False,error=repr(exc))
        r['id']=cid;results.append(r);print(cid, 'PASSED' if r['passed'] else 'GAP',r)
    for cid,db,q,norm,*_ in CASES:
        def probe():
            intents=identifier.identify(q,db,norm)
            return compare(q,sqls[cid],selectors[db].get_context(q,intent_context=intents),intents)
        record(cid,probe)
    for cid,name,sql,count,pad,expected in [('RO13','unrestricted',BASE,0,0,('FULL','FULL')),('RO14','unrestricted',BASE+' WHERE '+FLAG+'=1',7,0,('PARTIAL','PARTIAL')),('RO15','unresolved',BASE,7,0,('PARTIAL','PARTIAL')),('RO16','managing_only',BASE+' WHERE '+FLAG+' IN (1)',7,0,('PARTIAL','PARTIAL')),('RO17','unrestricted',BASE,7,21000,('PARTIAL','PARTIAL'))]:
        def probe():
            s=scope(name);obj={'database':'CPMS','specialty_assignment_context':s,'selection_metadata':{'selection_method':'test'*6000 if cid=='RO13' else 'test'}}
            if pad: obj['padding']='x'*pad
            exp=('PARTIAL','FULL') if cid=='RO13' else expected
            return compare('How many specialty assignments?',sql,json.dumps(obj,separators=(',',':')),{'specialty_assignment_context':s},count,exp)
        record(cid,probe)
    for cid,context in [('RO18','{bad'),('RO19','{"database":"CPMS","database":"BPoR"}'),('RO20','{"selection_metadata":[]}')]:
        def probe():
            grade,result,seen,prompt,calls=run('Count?',BASE,context,{},True)
            checks={'none':grade=='NONE','no_llm':calls==0,'no_validator':seen is None,'error_recorded':bool(result['context_optimisation'].get('error'))}
            return dict(passed=all(checks.values()),checks=checks)
        record(cid,probe)
    summary=dict(total=len(results),passed=sum(r['passed'] for r in results),gaps=sum(not r['passed'] for r in results),results=results)
    path=root/'data/reflection_context_optimisation_results.json';path.write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8');print({k:v for k,v in summary.items() if k!='results'},'Report:',path)
    return summary['gaps']==0
if __name__=='__main__': raise SystemExit(0 if main() else 1)
