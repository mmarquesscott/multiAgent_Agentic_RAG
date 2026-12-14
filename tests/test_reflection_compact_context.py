"""Configuration B: compare actual ReflectionAgent with mocked LLM; no SQL execution."""
import json
from pathlib import Path
from unittest.mock import Mock
from src.agents.reflection_agent import ReflectionAgent, ReflectionValidation
from src.utils.semantic_context_selector import SemanticContextSelector
from src.utils.semantic_context_selector_before_compact import SemanticContextSelector as BaselineSelector
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from tests.test_actual_semantic_context_integration import CASES
from tests.test_reflection_agent_integration import scope, BASE, FLAG, RULE

LIMIT = 20000
DIMENSIONS = ('evidence_relevance','business_concept_alignment','entity_grain_correctness','aggregation_correctness','temporal_correctness','mandatory_rule_compliance','evidence_completeness','answer_faithfulness')

def evaluate(question, sql, context, intents, count=7):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.return_value = ReflectionValidation(**dict.fromkeys(DIMENSIONS,'PASS'), business_rule_checks=[], issues=[], reasoning='Controlled assessment; not live semantic verification')
    agent = ReflectionAgent(llm=llm,max_context_chars=LIMIT)
    rules = agent.sql_validator.extract_validation_rules(context, question_intents=intents)
    grade = agent.grade_context(question=question, sql_query=sql, sql_context=str([(count,)]), semantic_context=context, sql_executed=True, proposed_answer=f'Count: {count}', question_intents=intents)
    result = agent.last_validation_result
    deterministic = result.get('deterministic_validation')
    return dict(grade=grade, rules=rules, deterministic=deterministic, prepared=agent._prepare_validation_context(deterministic), consolidated=result.get('consolidated_rule_checks'), compliance=result.get('mandatory_rule_compliance'), truncated=result.get('sql_context_truncated'), calls=llm.with_structured_output.return_value.invoke.call_count)

def compare(question, sql, a, b, intents, count=7, expected=None):
    x,y = (evaluate(question,sql,c,intents,count) for c in (a,b))
    checks = dict(structural=json.loads(a)==json.loads(b), rules=x['rules']==y['rules'], deterministic=x['deterministic']==y['deterministic'] and x['deterministic'] is not None, tasks=x['prepared']==y['prepared'], consolidated=x['consolidated']==y['consolidated'], compliance=x['compliance']==y['compliance'], truncation=x['truncated']==(len(a)>LIMIT) and y['truncated']==(len(b)>LIMIT), calls=x['calls']==y['calls']==1, no_full_when_truncated=all(r['grade']!='FULL' for r in (x,y) if r['truncated']), grade_equivalence=(x['grade']==y['grade'] if x['truncated']==y['truncated'] else x['grade']!='FULL'))
    if expected is not None: checks['expected_grades']=(x['grade'],y['grade'])==expected
    return dict(original_characters=len(a),compact_characters=len(b),original_grade=x['grade'],compact_grade=y['grade'],original_truncated=x['truncated'],compact_truncated=y['truncated'],rule_count=len(x['rules']),checks=checks,passed=all(checks.values()))

def main():
    root=Path(__file__).resolve().parents[1]
    selectors={db:(BaselineSelector(root/'data/semantic_layers'/name),SemanticContextSelector(root/'data/semantic_layers'/name)) for db,name in [('CPMS','cpms_semantic_layer.json'),('BPoR','bpor_semantic_layer.json')]}
    identifier=QuestionIntentIdentifier(); results=[]
    # These are serialization probes, not reference answers to the questions.
    sqls={'CP01':'SELECT COUNT(*) FROM StudyParticipantActivity','CP02':'SELECT COUNT(DISTINCT StudyId) FROM StudySpecialty WHERE IsManagingSpecialty=0','CP03':'SELECT COUNT(*) FROM StudyParticipantActivity','CP04':"SELECT COUNT(*) FROM StudyParticipantActivity WHERE ActivityUploadStatus='Approved'",'CP05':'SELECT COUNT(DISTINCT StudyId) FROM StudyStatusHistory WHERE StatusId IN (13,14)','CP06':'SELECT COUNT(*) FROM Study WHERE IsIncludedInNIHRPortfolio=0','BP01':"SELECT COUNT(*) FROM studyBPoR WHERE ukSampleSize>100 AND status='Recruiting'",'BP02':'SELECT AVG(ukSampleSize), AVG(plannedSampleSize) FROM studyBPoR','BP03':'SELECT COUNT(*) FROM studyBPoR WHERE plannedSampleSize>100','BP04':'SELECT publicTitle FROM studyBPoR WHERE participantsMinAge<=55 AND participantsMaxAge>=55','BP05':"SELECT publicTitle FROM studyBPoR WHERE status='Recruiting' AND countriesOfRecruitment LIKE '%Wales%'",'BP06':"SELECT publicTitle FROM studyBPoR WHERE category='carers'"}
    def record(cid, fn):
        try: r=fn()
        except Exception as exc: r=dict(passed=False,error=repr(exc))
        r['id']=cid; results.append(r)
        print(f"{cid}: {'PASSED' if r['passed'] else 'GAP'} | {r.get('original_characters')} -> {r.get('compact_characters')} chars | {r.get('original_grade')} -> {r.get('compact_grade')} | {r.get('error',r.get('checks'))}")
    for cid,db,q,norm,*_ in CASES:
        def probe():
            intents=identifier.identify(q,db,norm); old,new=selectors[db]
            return compare(q,sqls[cid],old.get_context(q,intent_context=intents),new.get_context(q,intent_context=intents),intents)
        record(cid,probe)
    u=scope('unrestricted'); m=scope('managing_only'); unresolved=scope('unresolved')
    # Controlled known outcomes, including a formatting-only threshold crossing.
    for cid,s,sql,count,padding,expected in [('RC13',u,BASE,0,0,('FULL','FULL')),('RC14',u,BASE+' WHERE '+FLAG+'=1',7,0,('PARTIAL','PARTIAL')),('RC15',unresolved,BASE,7,0,('PARTIAL','PARTIAL')),('RC16',m,BASE+' WHERE '+FLAG+' IN (1)',7,0,('PARTIAL','PARTIAL')),('RC17',u,BASE,7,21000,('PARTIAL','PARTIAL')),('RC18',u,BASE,7,-1,('PARTIAL','FULL'))]:
        def probe():
            obj={'database':'CPMS','specialty_assignment_context':s}
            if padding>0: obj['padding']='x'*padding
            if padding==-1: obj['padding']=['x']*3000
            a=json.dumps(obj,indent=2,ensure_ascii=False); b=json.dumps(obj,separators=(',',':'),ensure_ascii=False)
            return compare('How many specialty assignments?',sql,a,b,{'specialty_assignment_context':s},count,expected)
        record(cid,probe)
    summary=dict(total=len(results),passed=sum(r['passed'] for r in results),gaps=sum(not r['passed'] for r in results),results=results)
    path=root/'data/reflection_compact_context_results.json'; path.write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    print(f"Total: {summary['total']}\nPassed: {summary['passed']}\nGaps: {summary['gaps']}\nReport: {path}")
    return summary['gaps']==0

if __name__=='__main__': raise SystemExit(0 if main() else 1)
