"""Offline integration of real Supervisor routes and answer agent with mocked boundaries."""
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.agents.sql_answer_correction_agent import SQLAnswerCorrectionAgent
from src.utils.sql_correction_policy import DIMENSIONS

# name, reflection sequence, final action, SQL calls, model calls, retries
CASES = [
 ('initial_full','full','ACCEPT',1,0,0),
 ('answer','answer full','ACCEPT',1,1,1),
 ('second_retry','answer answer full','ACCEPT',1,2,2),
 ('persistent','answer answer answer','STOP',1,2,2),
 ('sql_then_answer','grain answer full','ACCEPT',2,1,2),
 ('answer_then_sql','answer grain full','ACCEPT',2,1,2),
 ('evidence_then_answer','evidence answer full','ACCEPT',2,1,2),
 ('zero','answer full','ACCEPT',1,1,1),
 ('empty','answer full','ACCEPT',1,1,1),
 ('support','answer full','ACCEPT',1,1,1),
 ('missing_result','answer','STOP',1,0,0),
 ('mismatch','answer','STOP',1,0,0),
 ('incomplete_support','answer','STOP',1,0,0),
 ('clarify','clarify','REQUEST_CLARIFICATION',1,0,0),
 ('model_exception','answer','STOP',1,1,1),
 ('empty_output','answer','STOP',1,1,1),
 ('stale_snapshot','answer full','STOP',1,1,1),
 ('oversized','answer','STOP',1,0,1),
 ('zero_budget','answer','STOP',1,0,0),
 ('disabled','answer','STOP',1,0,0),
]

def run_case(db, case):
    name, modes, action, sql_calls, model_calls, retries = case
    modes=modes.split(); g=MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
    cpms=db=='CPMS_RAG'; table='Study' if cpms else 'studyBPoR'; key='Id' if cpms else 'idtrial'
    original='How many studies?' if name not in ('empty','support') else 'List studies and give the total number of studies.'
    expanded=original+' (study records)'
    state=dict(question=original, expanded_question=expanded, canonical_concepts=['study'], max_reflection_retries=0 if name=='zero_budget' else 2)
    saved=deepcopy(state); executions=[]; reflections=[]; contexts=[]; payloads=[]; events=[]
    g.sql_agent_cpms=Mock(); g.sql_agent_bpor=Mock(); g.reflection_agent=Mock(); g.question_intent_identifier=Mock()
    g.question_intent_identifier.identify.return_value={'confirmed_intents':['aggregate_count'],'intent_context_complete':False}
    selector=Mock(); g.cpms_semantic_selector=selector; g.bpor_semantic_selector=selector
    def context(**kw):
        assert kw['question']==original
        value=json.dumps({'tables':[], 'query':kw['sql_query'], 'selection':len(contexts)})
        contexts.append(value); return value
    selector.get_context.side_effect=context
    def execute(**kw):
        events.append('sql'); assert kw['question']==expanded and kw['semantic_context']==contexts[0]
        n=len(executions)+1; query=f'SELECT COUNT(*) FROM {table} /* {n} */'; value='[(0,)]' if name=='zero' else '[(250,)]'
        if name in ('empty','support'): query=f'SELECT {key} FROM {table} LIMIT 10'; value='[]' if name=='empty' else '[(1,)]'
        record=dict(database=db,query=query,result=value,sql_executed=True,result_complete=True,result_truncated=False,execution_error=None)
        history=[record]
        if name in ('support','incomplete_support','empty'):
            history.insert(0,dict(record,query=f'SELECT COUNT(*) FROM {table}',result='[(0,)]' if name=='empty' else '[(250,)]',result_complete=name!='incomplete_support'))
        result=dict(database=db,answer=f'candidate {n}',final_sql_query=query,final_sql_result=None if name=='missing_result' else '[(999,)]' if name=='mismatch' else value,sql_executed=True,accepted_execution_history=history,execution_history=history,answer_verified=False)
        executions.append(deepcopy(result)); return result
    active=g.sql_agent_cpms if cpms else g.sql_agent_bpor; inactive=g.sql_agent_bpor if cpms else g.sql_agent_cpms
    active.answer.side_effect=execute
    def reflect(**kw):
        events.append('reflect'); assert kw['question']==original and kw['semantic_context']==contexts[-1]
        mode=modes[len(reflections)]; reflections.append(deepcopy(kw)); dims={k:'PASS' for k in DIMENSIONS}; checks=[]
        if mode=='answer': dims['answer_faithfulness']='FAIL'
        if mode=='grain': dims['entity_grain_correctness']='FAIL'
        if mode=='evidence': dims['evidence_completeness']='FAIL'
        if mode=='clarify': checks=[dict(status='UNKNOWN',uncertainty_type='unresolved_question_intent')]
        grade='FULL' if mode=='full' else 'PARTIAL'
        if not(name=='stale_snapshot' and len(reflections)==2):
            g.reflection_agent.last_validation_result=dict(context_grade=grade,llm_validation=dims,deterministic_validation={'sql_parsed':True},consolidated_rule_checks=checks,mandatory_rule_compliance='PASS',sql_context_truncated=False)
        return grade
    g.reflection_agent.grade_context.side_effect=reflect
    llm=Mock()
    def invoke(messages):
        events.append('model'); payload=json.loads(messages[1][1]); payloads.append(payload)
        assert payload['question']==original and payload['database']==db
        assert payload['semantic_context']==reflections[-1]['semantic_context']
        assert payload['previous_answer']==reflections[-1]['proposed_answer']
        r=executions[-1]; assert payload['final_sql']==r['final_sql_query'] and payload['final_result']==r['final_sql_result']
        assert payload['execution_evidence']==[dict(query=x['query'],result=x['result']) for x in r['accepted_execution_history']]
        if name=='model_exception': raise RuntimeError('controlled')
        return SimpleNamespace(content=' ' if name=='empty_output' else f'revised {len(payloads)}')
    llm.invoke.side_effect=invoke
    g.sql_answer_correction_agent=None if name=='disabled' else SQLAnswerCorrectionAgent(llm=llm,max_input_chars=10 if name=='oversized' else 100000)
    out=(g.run_sql_cpms if cpms else g.run_sql_bpor)(state)
    assert out['correction_action']==action, out['correction_termination_reason']
    assert out['reflection_retry_count']==retries
    assert active.answer.call_count==sql_calls and inactive.answer.call_count==0
    assert llm.invoke.call_count==model_calls
    assert len(reflections)==len(modes), (events,modes)
    assert state==saved
    assert out['answer_published']==(action=='ACCEPT')
    assert out['answer_verified'] is (action=='ACCEPT')
    cycles=out['sql_correction_history']; assert len(cycles)==retries+1
    for previous,current in zip(cycles,cycles[1:]):
        if (current.get('feedback') or {}).get('action')=='REGENERATE_ANSWER' and 'result' in current:
            a=deepcopy(previous['result']); b=deepcopy(current['result'])
            assert a.pop('answer_verified') is False
            assert b.pop('answer_verified') is (current.get('effective_action') == 'ACCEPT')
            a.pop('answer'); b.pop('answer'); assert a==b, 'Answer correction changed SQL evidence'
    if action=='ACCEPT':
        assert out['context_grade']=='FULL' and out['sources'] and out['answer']==reflections[-1]['proposed_answer']
    else:
        assert not out['sources'] and not out['answer'].startswith(('candidate','revised'))
    return dict(sql_calls=sql_calls,model_calls=model_calls,reflection_calls=len(reflections),retries=retries,action=action,events=events)

def main():
    rows=[]
    for db in ('CPMS_RAG','BPoR'):
        for case in CASES:
            row=dict(database=db,scenario=case[0])
            try: row.update(run_case(db,case),passed=True)
            except Exception as exc: row.update(passed=False,error=repr(exc))
            rows.append(row); print(db,case[0],'PASS' if row['passed'] else 'FAIL '+row['error'])
    passed=sum(r['passed'] for r in rows); p=Path('data/supervisor_answer_correction_results.json'); p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(dict(total=len(rows),passed=passed,results=rows),indent=2),encoding='utf-8'); print(f'Passed: {passed}/{len(rows)}; report: {p}'); return int(passed!=len(rows))
if __name__=='__main__': raise SystemExit(main())
