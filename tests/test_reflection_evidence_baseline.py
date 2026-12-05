"""Offline reflection evidence contract baseline; synthetic data only."""
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch
from src.agents.reflection_agent import ReflectionAgent, ReflectionValidation
from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.utils.semantic_context_optimiser import optimise_context
from src.utils.sql_correction_policy import DIMENSIONS

LIMIT=25000

def evaluate(db, case):
    table='Study' if db=='CPMS_RAG' else 'studyBPoR'
    q='How many studies?'; sql=f'SELECT COUNT(*) FROM {table}'
    context=json.dumps({'database':db,'selection_metadata':{'selection_method':'synthetic diagnostic'}},indent=2)
    llm=Mock(); invoke=llm.with_structured_output.return_value.invoke
    def response(fail=False):
        dims=dict.fromkeys(DIMENSIONS,'PASS')
        if fail: dims['aggregation_correctness']='FAIL'
        return ReflectionValidation(**dims,business_rule_checks=[],issues=[],reasoning='Controlled assessment')
    invoke.return_value=response()
    agent=ReflectionAgent(llm=llm,max_context_chars=LIMIT,enable_context_optimisation=True)
    checks={}; observed={}
    if case=='RE06':
        g=MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
        g.sql_agent_cpms=Mock(); g.sql_agent_bpor=Mock(); g.reflection_agent=agent
        g.question_intent_identifier=Mock(); g.question_intent_identifier.identify.return_value={'confirmed_intents':['aggregate_count'],'intent_context_complete':False}
        g.cpms_semantic_selector=Mock(); g.bpor_semantic_selector=Mock()
        selector=g.cpms_semantic_selector if db=='CPMS_RAG' else g.bpor_semantic_selector
        active=g.sql_agent_cpms if db=='CPMS_RAG' else g.sql_agent_bpor
        contexts=[]; evidence=[]
        def select(**kw):
            value=json.dumps({'database':db,'probe':len(contexts),'query':kw.get('sql_query','')}); contexts.append(value); return value
        selector.get_context.side_effect=select
        def execute(**kw):
            n=active.answer.call_count; query=sql+f' /* {n} */'; value=f'[({n},)]'
            r=dict(database=db,query=query,result=value,sql_executed=True,result_complete=True,result_truncated=False,execution_error=None)
            return dict(database=db,answer=f'Count: {n}',final_sql_query=query,final_sql_result=value,sql_executed=True,accepted_execution_history=[r],execution_history=[r],answer_verified=False)
        active.answer.side_effect=execute
        invoke.side_effect=[response(True),response()]
        original=agent.grade_context
        def capture(**kw):
            evidence.append(deepcopy(kw)); return original(**kw)
        with patch.object(agent,'grade_context',side_effect=capture):
            out=(g.run_sql_cpms if db=='CPMS_RAG' else g.run_sql_bpor)(dict(question=q,expanded_question=q,canonical_concepts=[],max_reflection_retries=2))
        cycles=out['sql_correction_history']; checks['two_assessments']=len(evidence)==len(cycles)==2
        checks['validation_history']=len(out['reflection_history'])==2
        checks['per_cycle_context']=len(cycles)==2 and all(c.get('validation',{}).get('original_semantic_context')==e['semantic_context'] for c,e in zip(cycles,evidence))
        checks['per_cycle_evidence']=len(cycles)==2 and all(c.get('validation',{}).get('reflection_evidence')==e['sql_context'] for c,e in zip(cycles,evidence))
        observed=dict(cycles=cycles,captured_assessments=evidence,action=out['correction_action'])
    else:
        kwargs=dict(question=q,sql_query=sql,sql_context='[(7,)]',semantic_context=context,sql_executed=True,proposed_answer='Count: 7',question_intents=['aggregate_count'])
        if case=='RE03': kwargs['sql_context']='x'*(LIMIT+1)
        if case=='RE05': kwargs.update(sql_context='',sql_executed=False)
        with patch.object(agent.sql_validator,'validate',wraps=agent.sql_validator.validate) as validator:
            grade=agent.grade_context(**kwargs)
            seen=validator.call_args.kwargs['semantic_context'] if validator.called else None
        r=agent.last_validation_result; observed=dict(grade=grade,snapshot=r,llm_calls=invoke.call_count)
        if case=='RE01':
            checks['validation_snapshot']=all(k in r for k in ('llm_validation','deterministic_validation','consolidated_rule_checks','mandatory_rule_compliance','context_grade')) and r.get('context_grade')==grade and invoke.call_count==1
        elif case=='RE02':
            projected=optimise_context(context,limit=LIMIT,experimental=True).llm_context
            checks['full_validator_input']=seen==context
            checks['original_context']=r.get('original_semantic_context')==context
            checks['llm_context']=r.get('llm_semantic_context')==projected
        elif case=='RE03':
            checks['safe_grade']=grade!='FULL' and r.get('sql_context_truncated') is True
            flags=r.get('truncation_flags',{})
            checks['individual_flags']=flags.get('sql_context') is True and all(flags.get(k) is False for k in ('sql_query','semantic_context','proposed_answer','website_context','dataset_context'))
        elif case=='RE04':
            t=r.get('reflection_seconds'); checks['reflection_duration']=type(t) in (int,float) and t>=0
        elif case=='RE05':
            checks['safe_none']=grade=='NONE' and invoke.call_count==0
            checks['failure_snapshot']=r.get('context_grade')=='NONE' and bool(r.get('failure_reason'))
    checks={k:bool(v) for k,v in checks.items()}
    return dict(database=db,scenario=case,passed=all(checks.values()),checks=checks,failed_checks=[k for k,v in checks.items() if not v],observed=observed)

def main():
    rows=[]
    for db in ('CPMS_RAG','BPoR'):
        for i in range(1,7):
            case=f'RE{i:02d}'
            try: row=evaluate(db,case)
            except Exception as exc: row=dict(database=db,scenario=case,passed=False,error_type=type(exc).__name__,error=str(exc))
            rows.append(row); print(db,case,'PASS' if row['passed'] else 'ERROR' if 'error' in row else 'GAP',row.get('failed_checks',row.get('error','')))
    passed=sum(r['passed'] for r in rows); errors=sum('error' in r for r in rows)
    report=dict(total=len(rows),passed=passed,gaps=len(rows)-passed-errors,errors=errors,results=rows)
    p=Path('data/reflection_evidence_baseline_results.json'); p.parent.mkdir(exist_ok=True)
    if p.exists(): p=p.with_name('reflection_evidence_baseline_rerun.json')
    p.write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; gaps: {report["gaps"]}; errors: {errors}; report: {p}')
    return int(passed!=len(rows))
if __name__=='__main__': raise SystemExit(main())
