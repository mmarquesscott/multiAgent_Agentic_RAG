"""C/D controlled integration experiment. No API calls or database execution."""
import json
from pathlib import Path
from unittest.mock import Mock, patch
from src.agents.reflection_agent import ReflectionAgent, ReflectionValidation
from src.utils.semantic_context_optimiser import optimise_context, compact
from tests.test_reflection_agent_integration import scope, BASE, FLAG
from tests.test_reflection_compact_context import DIMENSIONS
from tests.test_actual_semantic_context_integration import CASES
from tests import test_terminology_context_preservation as tp

LIMITS = (20000, 25000)
SQLS = {'CP01':'SELECT COUNT(*) FROM StudyParticipantActivity','CP02':'SELECT COUNT(DISTINCT StudyId) FROM StudySpecialty WHERE IsManagingSpecialty=0','CP03':'SELECT COUNT(*) FROM StudyParticipantActivity','CP04':"SELECT COUNT(*) FROM StudyParticipantActivity WHERE ActivityUploadStatus='Approved'",'CP05':'SELECT COUNT(DISTINCT StudyId) FROM StudyStatusHistory WHERE StatusId IN (13,14)','CP06':'SELECT COUNT(*) FROM Study WHERE IsIncludedInNIHRPortfolio=0','BP01':"SELECT COUNT(*) FROM studyBPoR WHERE ukSampleSize>100 AND status='Recruiting'",'BP02':'SELECT AVG(ukSampleSize), AVG(plannedSampleSize) FROM studyBPoR','BP03':'SELECT COUNT(*) FROM studyBPoR WHERE plannedSampleSize>100','BP04':'SELECT publicTitle FROM studyBPoR WHERE participantsMinAge<=55 AND participantsMaxAge>=55','BP05':"SELECT publicTitle FROM studyBPoR WHERE status='Recruiting' AND countriesOfRecruitment LIKE '%Wales%'",'BP06':"SELECT publicTitle FROM studyBPoR WHERE category='carers'"}

def tokens(value):
    try:
        import tiktoken
        return len(tiktoken.encoding_for_model('gpt-4o-mini').encode(value, disallowed_special=()))
    except (ImportError, KeyError, OSError, ValueError):
        return None

def run(q, sql, raw, intents, limit):
    llm = Mock()
    invoke = llm.with_structured_output.return_value.invoke
    invoke.return_value = ReflectionValidation(**dict.fromkeys(DIMENSIONS,'PASS'),business_rule_checks=[],issues=[],reasoning='Controlled assessment')
    agent = ReflectionAgent(llm=llm,max_context_chars=limit,enable_context_optimisation=True)
    with patch.object(agent.sql_validator,'validate',wraps=agent.sql_validator.validate) as validator:
        grade = agent.grade_context(question=q,sql_query=sql,sql_context='[(7,)]',semantic_context=raw,question_intents=intents,sql_executed=True,proposed_answer='Count: 7')
        seen = validator.call_args.kwargs['semantic_context'] if validator.called else None
    prompt = invoke.call_args.args[0] if invoke.called else ''
    return grade, agent.last_validation_result, seen, prompt, invoke.call_count

def compare(q, sql, raw, intents, expected=None, invalid=False):
    runs = [run(q,sql,raw,intents,limit) for limit in LIMITS]
    grades = [r[0] for r in runs]
    if invalid:
        checks = {'invalid_rejected':all(r[0]=='NONE' and r[2] is None and r[4]==0 and r[1]['context_optimisation'].get('error') for r in runs)}
        return dict(passed=all(checks.values()),checks=checks,grades=grades)
    p = optimise_context(raw,experimental=True)
    size = p.projected_characters
    checks = {'full_validator_input':all(r[2]==raw for r in runs),'calls':all(r[4]==1 for r in runs)}
    for key in ('deterministic_validation','consolidated_rule_checks','mandatory_rule_compliance'):
        checks[key] = runs[0][1][key]==runs[1][1][key]
    for limit,r in zip(LIMITS,runs):
        bounded = p.llm_context if size<=limit else p.llm_context[:limit]+'\n[CONTEXT TRUNCATED]'
        trace = r[1]['context_optimisation']
        checks[f'prompt_{limit}'] = ('RELEVANT DATABASE SEMANTIC DEFINITIONS:\n'+bounded+'\n') in r[3]
        checks[f'trace_{limit}'] = trace['projected_characters']==size and trace['excluded_paths']==list(p.excluded_paths) and trace['exceeds_limit']==(size>limit)
        checks[f'truncation_{limit}'] = r[1]['sql_context_truncated']==(size>limit)
        checks[f'no_full_truncated_{limit}'] = size<=limit or r[0]!='FULL'
    checks['grade_equivalence_when_same_coverage'] = grades[0]==grades[1] if size<=20000 or size>25000 else grades[0]!='FULL'
    if expected is not None: checks['expected_grades'] = grades==list(expected)
    return dict(passed=all(checks.values()),checks=checks,grades=grades,projected=size,context_tokens=tokens(p.llm_context),prompt_text_tokens=[tokens(r[3]) for r in runs],truncated=[size>n for n in LIMITS])

def boundary(size, name='unrestricted'):
    obj={'database':'CPMS','specialty_assignment_context':scope(name),'selection_metadata':{'selection_method':'test'},'padding':''}
    initial=optimise_context(compact(obj),experimental=True).projected_characters
    obj['padding']='x'*(size-initial)
    raw=compact(obj)
    assert optimise_context(raw,experimental=True).projected_characters==size
    return raw,{'specialty_assignment_context':scope(name)}

def main():
    root=Path(__file__).resolve().parents[1]
    selectors={db:tp.SemanticContextSelector(root/'data/semantic_layers'/f'{db.lower()}_semantic_layer.json') for db in ('CPMS','BPoR')}
    identifier=tp.QuestionIntentIdentifier(); expander=tp.SemanticQueryExpander(tp.DOMAIN_TERMINOLOGY)
    rows=[]
    def record(cid, fn):
        try: row=fn()
        except Exception as exc: row=dict(passed=False,error=repr(exc))
        row['id']=cid; rows.append(row); print(cid,'PASSED' if row['passed'] else 'GAP',row)
    for cid,db,q,norm,*_ in CASES:
        def probe():
            intent=identifier.identify(q,db,norm)
            return compare(q,SQLS[cid],selectors[db].get_context(q,intent_context=intent),intent)
        record(cid,probe)
    for cid,db,q,kind in tp.CASES:
        def probe():
            n=expander.expand(q)
            kw={k:n[k] for k in ('canonical_concepts','bpor_terminology_matches','cpms_terminology_matches')}
            intent=identifier.identify(q,db,normalized_question=n['expanded_query'],**kw)
            raw=selectors[db].get_context(q,intent_context=intent,**kw)
            # Controlled SQL, not a gold answer for the terminology question.
            sql='SELECT COUNT(*) FROM '+('Study' if db=='CPMS' else 'studyBPoR')
            row=compare(q,sql,raw,intent)
            row['checks']['terminology_observed']=tp.coverage(n[db.lower()+'_terminology_matches'],kind) and bool(json.loads(raw).get(db.lower()+'_terminology_matches'))
            row['passed']=all(row['checks'].values()); return row
        record(cid,probe)
    for cid,size,name,sql,expected in [('CB23',20000,'unrestricted',BASE,('FULL','FULL')),('CB24',20001,'unrestricted',BASE,('PARTIAL','FULL')),('CB25',25000,'unrestricted',BASE,('PARTIAL','FULL')),('CB26',25001,'unrestricted',BASE,('PARTIAL','PARTIAL')),('CB27',22000,'unrestricted',BASE+' WHERE '+FLAG+'=1',('PARTIAL','PARTIAL')),('CB28',22000,'unresolved',BASE,('PARTIAL','PARTIAL')),('CB29',22000,'managing_only',BASE+' WHERE '+FLAG+' IN (1)',('PARTIAL','PARTIAL'))]:
        def probe():
            raw,intent=boundary(size,name)
            return compare('How many specialty assignments?',sql,raw,intent,expected)
        record(cid,probe)
    record('CB30',lambda:compare('Count?',BASE,'{"database":"CPMS","database":"BPoR"}',{},invalid=True))
    report=dict(total=len(rows),passed=sum(r['passed'] for r in rows),gaps=sum(not r['passed'] for r in rows),limits=LIMITS,results=rows)
    path=root/'data/reflection_context_budget_results.json'; path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print({k:v for k,v in report.items() if k!='results'},'Report:',path)
    return int(report['gaps']!=0 or report['total']!=30)

if __name__=='__main__': raise SystemExit(main())
