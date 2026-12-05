"""Consecutive independent questions through the real compiled Supervisor graph.
External agent responses are controlled; no database or model calls are made.
"""
import json
import traceback
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.utils.sql_correction_policy import DIMENSIONS

C, B, W = 'sql_cpms', 'sql_bpor', 'website'
CASES = [
 (C,'full',C,'reject'), (B,'full',B,'reject'),
 (C,'full',B,'reject'), (B,'full',C,'reject'),
 (C,'reject',B,'full'), (B,'reject',C,'full'),
 (C,'exhaust',C,'full'), (B,'exhaust',B,'full'),
 (C,'full',W,'full'), (B,'full',W,'full'),
 (W,'full',C,'full'), (W,'full',B,'full'),
 (C,'exception',B,'full'), (B,'clarify',C,'full'),
 (C,'answer',B,'full'), (B,'evidence',C,'full'),
]

def run_case(index, case):
    g = MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
    g.router_llm=Mock(); g.sql_agent_cpms=Mock(); g.sql_agent_bpor=Mock()
    g.website_agent=Mock(); g.reflection_agent=Mock(); g.answer_agent=Mock()
    g.sql_answer_correction_agent=Mock(); g.question_intent_identifier=Mock()
    g.question_intent_identifier.identify.return_value={'confirmed_intents':['aggregate_count'],'intent_context_complete':False}
    g.cpms_semantic_selector=Mock(); g.bpor_semantic_selector=Mock()
    def context(**kw):
        return json.dumps({'tables':[], 'question':kw['question'], 'query':kw['sql_query']})
    for selector in (g.cpms_semantic_selector,g.bpor_semantic_selector):
        selector.get_context.side_effect=context
    g.graph=g._build_graph()  # real LangGraph, not a mocked invoke
    snapshots=[]; outputs=[]; details=[]
    for turn,(route,mode) in enumerate((case[:2],case[2:]),1):
        marker=f'ISOLATION_{index:02d}_TURN_{turn}_END'
        question=f'How many studies? {marker}'
        db='CPMS_RAG' if route==C else 'BPoR'
        table='Study' if route==C else 'studyBPoR'
        calls={'sql':0,'reflect':0,'answer':0,'website':0}
        g.router_llm.invoke.return_value=SimpleNamespace(content=route)
        def execute(**kw):
            calls['sql']+=1
            assert kw['question']==question
            assert marker in kw['semantic_context']
            if calls['sql']==1: assert kw.get('correction_feedback') is None
            if mode=='exception': raise RuntimeError('controlled SQL failure')
            query=f'SELECT COUNT(*) FROM {table} /* {marker}_{calls["sql"]} */'
            record=dict(database=db,query=query,result='[(7,)]',sql_executed=True,result_complete=True,result_truncated=False,execution_error=None)
            return dict(database=db,answer=f'candidate {marker}',final_sql_query=query,final_sql_result=record['result'],sql_executed=True,accepted_execution_history=[record],execution_history=[record],answer_verified=False)
        def inactive(**kw): raise AssertionError('Wrong SQL agent invoked')
        g.sql_agent_cpms.answer.side_effect=execute if route==C else inactive
        g.sql_agent_bpor.answer.side_effect=execute if route==B else inactive
        def reflect(**kw):
            calls['reflect']+=1
            assert kw['question']==question
            if route==W: return 'FULL'
            assert g.reflection_agent.last_validation_result=={}, 'Stale reflection snapshot'
            assert marker in kw['sql_query'] and marker in kw['proposed_answer']
            dims={k:'PASS' for k in DIMENSIONS}; checks=[]; grade='FULL'
            if mode=='reject':
                grade='PARTIAL'; dims['business_concept_alignment']='FAIL'
            elif mode=='clarify':
                grade='PARTIAL'; checks=[dict(status='UNKNOWN',uncertainty_type='unresolved_question_intent')]
            elif mode=='exhaust' or (mode in ('answer','evidence') and calls['reflect']==1):
                grade='PARTIAL'; dims[{'exhaust':'entity_grain_correctness','answer':'answer_faithfulness','evidence':'evidence_completeness'}[mode]]='FAIL'
            g.reflection_agent.last_validation_result=dict(context_grade=grade,llm_validation=dims,deterministic_validation={'sql_parsed':True},consolidated_rule_checks=checks,mandatory_rule_compliance='PASS',sql_context_truncated=False,question=question)
            return grade
        g.reflection_agent.grade_context.side_effect=reflect
        def regenerate(**kw):
            calls['answer']+=1; assert kw['question']==question
            assert marker in kw['sql_result']['final_sql_query']
            return f'revised {marker}'
        g.sql_answer_correction_agent.regenerate.side_effect=regenerate
        def retrieve(q):
            calls['website']+=1; assert q==question
            return [SimpleNamespace(metadata={'source':marker},page_content=marker)]
        g.website_agent.retrieve.side_effect=retrieve
        g.website_agent.format_docs.side_effect=lambda docs: docs[0].page_content
        g.answer_agent.generate.side_effect=lambda **kw: f'website answer {marker}'
        out=g.answer(question,question_id=marker)
        assert out['route']==route and out['question']==question
        assert out['question_id']==marker
        assert out['max_reflection_retries']==2
        if turn==2:
            old=f'ISOLATION_{index:02d}_TURN_1_END'
            assert old not in repr(out), 'Previous question marker leaked'
            assert outputs[0]==snapshots[0], 'First output mutated by second invocation'
        if route==W:
            assert out['answer']==f'website answer {marker}' and out['context_grade']=='FULL'
            assert out['answer_verified'] is None and out['answer_published'] is None
            assert out['sql_executed'] is None and out['sql_query']==''
            assert out['sql_result'] is None and out['sql_answer'] is None
            assert out['correction_action'] is None and out['correction_feedback'] is None
            assert out['initial_sql_query'] is None and out['initial_context_grade'] is None
            assert out['correction_termination_reason'] is None
            assert out['reflection_retry_count']==0 and calls['sql']==0
            for key in ('reflection_history','sql_correction_history','sql_execution_history','sql_full_execution_history','sql_accepted_execution_history'):
                assert out[key]==[],key
            assert out['sql_validation_result']=={} and out['website_context']==marker
            assert calls['website']==1 and len(out['sources'])==1
        else:
            accepted=mode in ('full','answer','evidence')
            assert out['answer_published'] is accepted and out['answer_verified'] is accepted
            assert out['correction_action']==('ACCEPT' if accepted else 'REQUEST_CLARIFICATION' if mode=='clarify' else 'STOP'),out['correction_termination_reason']
            retries={'exhaust':2,'answer':1,'evidence':1}.get(mode,0)
            assert out['reflection_retry_count']==retries
            assert len(out['sql_correction_history'])==retries+1
            assert len(out['reflection_history'])==retries+1
            assert calls['sql']=={'exhaust':3,'evidence':2}.get(mode,1)
            assert calls['answer']==int(mode=='answer')
            assert calls['reflect']==(0 if mode=='exception' else retries+1)
            assert out['website_context']==out['dataset_context']==''
            assert out['website_docs']==out['dataset_docs']==[] and calls['website']==0
            if retries==0: assert out['correction_feedback'] is None
            if accepted:
                assert out['context_grade']=='FULL' and out['sql_executed'] is True
                assert marker in out['answer'] and out['sources']
            else:
                assert marker not in out['answer'] and out['sources']==[]
            if mode=='exception':
                assert out['sql_query']=='' and out['sql_executed'] is False
                assert out['sql_accepted_execution_history']==[]
            else:
                assert marker in out['initial_sql_query'] and marker in out['sql_query']
                assert all(r['database']==db and marker in r['query'] for r in out['sql_accepted_execution_history'])
        outputs.append(out); snapshots.append(deepcopy(out))
        details.append(dict(route=route,mode=mode,calls=dict(calls),published=out['answer_published'],retries=out['reflection_retry_count']))
    return details

def main():
    rows=[]
    for i,case in enumerate(CASES,1):
        row=dict(scenario=f'SI{i:02d}',sequence=case)
        try: row.update(passed=True,turns=run_case(i,case))
        except Exception:
            row.update(passed=False,error=traceback.format_exc())
        rows.append(row); print(row['scenario'],*case,'PASS' if row['passed'] else 'FAIL')
        if not row['passed']: print(row['error'])
    passed=sum(r['passed'] for r in rows)
    p=Path('data/supervisor_state_isolation_results.json'); p.parent.mkdir(exist_ok=True)
    if p.exists(): p=p.with_name('supervisor_state_isolation_rerun.json')
    p.write_text(json.dumps(dict(total=len(rows),passed=passed,results=rows),indent=2),encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; report: {p}')
    return int(passed!=len(rows))
if __name__=='__main__': raise SystemExit(main())
