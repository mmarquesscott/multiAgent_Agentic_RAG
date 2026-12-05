"""Offline BPoR route integration; run from project root."""
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock
from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.utils.sql_correction_policy import DIMENSIONS

CASES = [
 ('initial_full',['full'],'ACCEPT',0),
 ('uk_sample_size',['uk','full'],'ACCEPT',1),
 ('overall_sample_size',['overall','full'],'ACCEPT',1),
 ('aggregation',['aggregation','full'],'ACCEPT',1),
 ('recruitment_status',['status','full'],'ACCEPT',1),
 ('clinical_classification',['clinical','full'],'ACCEPT',1),
 ('temporal',['temporal','full'],'ACCEPT',1),
 ('two_retries',['grain','aggregation','full'],'ACCEPT',2),
 ('exhaustion',['grain']*3,'STOP',2),
 ('clarification',['clarify'],'REQUEST_CLARIFICATION',0),
 ('unknown',['unknown'],'STOP',0),
 ('answer_callback_absent',['answer'],'STOP',0),
 ('evidence_recovery',['evidence','full'],'ACCEPT',1),
 ('missing_evidence',['full'],'STOP',0),
 ('wrong_database',['full'],'STOP',0),
 ('stale_snapshot',['full'],'STOP',0),
 ('correction_exception',['grain','full'],'STOP',1),
 ('zero_budget',['grain'],'STOP',0),
 ('failed_execution',['full'],'STOP',0),
 ('zero_count',['full'],'ACCEPT',0),
]

def run_case(name, grades, expected, retries):
    g=MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
    g.bpor_semantic_selector=Mock()
    g.bpor_semantic_selector.get_context.side_effect=lambda **kw: json.dumps({'tables':[], 'query':kw['sql_query']})
    g.sql_agent_bpor=Mock(); g.reflection_agent=Mock()
    g.sql_agent_cpms=Mock()
    original='List recruiting cancer studies and how many have a UK sample size above 100.' if name=='evidence_recovery' else 'How many recruiting cancer studies have a UK sample size above 100?'
    if name=='overall_sample_size': original=original.replace('UK sample size','overall sample size')
    expanded=original.replace('cancer','cancer (clinical category)')
    matches=[{'term':'cancer','source':'BPoR','semantic_type':'clinical_category','protected':False}]
    state=dict(question=original,expanded_question=expanded,canonical_concepts=['cancer'],bpor_terminology_matches=matches,max_reflection_retries=0 if name=='zero_budget' else 2)
    saved=deepcopy(state); executions=[]; validations=[]
    def execute(**kw):
        executions.append(deepcopy(kw)); n=len(executions)
        if name=='correction_exception' and n==2: raise RuntimeError('controlled')
        column='plannedSampleSize' if name=='overall_sample_size' else 'ukSampleSize'
        if n==1 and name in ('uk_sample_size','overall_sample_size'):
            column='plannedSampleSize' if column=='ukSampleSize' else 'ukSampleSize'
        status='Completed' if name=='recruitment_status' and n==1 else 'Recruiting'
        category='diabetes' if name=='clinical_classification' and n==1 else 'cancer'
        sql=f"SELECT COUNT(*) FROM studyBPoR WHERE status='{status}' AND category='{category}' AND {column}>100 /* cycle {n} */"
        if name=='evidence_recovery':
            sql="SELECT idtrial FROM studyBPoR WHERE status='Recruiting' AND category='cancer' AND ukSampleSize>100" + (' LIMIT 10' if n==1 else '')
        ok=name!='failed_execution'
        # Match the production SQL Agent execution-evidence contract.
        database='CPMS_RAG' if name=='wrong_database' else 'BPoR'
        history=[] if name=='missing_evidence' else [dict(database=database,query=sql,result='[(0,)]' if name=='zero_count' else f'[( {n}, )]',sql_executed=ok,result_complete=ok,result_truncated=False,execution_error=None if ok else 'controlled')]
        return dict(database=database,answer=f'candidate {n}',final_sql_query=sql,final_sql_result=history[-1]['result'] if history else None,sql_executed=ok,accepted_execution_history=history,execution_history=history)
    def reflect(**kw):
        mode=grades[len(validations)]; validations.append(deepcopy(kw))
        dims={k:'PASS' for k in DIMENSIONS}; checks=[]; compliance='PASS'
        mapping={'grain':'entity_grain_correctness','aggregation':'aggregation_correctness','temporal':'temporal_correctness','answer':'answer_faithfulness','evidence':'evidence_completeness'}
        if mode in mapping: dims[mapping[mode]]='FAIL'
        if mode=='unknown': dims['aggregation_correctness']='UNKNOWN'
        if mode=='clarify': checks=[dict(status='UNKNOWN',uncertainty_type='unresolved_question_intent')]
        if mode in ('uk','overall','status','clinical'):
            compliance='FAIL'; checks=[dict(status='FAIL',mandatory=True,rule_id='TEST_'+mode.upper(),validation_type='required_column' if mode in ('uk','overall') else 'required_filter',validation_method='deterministic',evidence='Controlled structural failure: '+mode)]
        grade='FULL' if mode=='full' else 'PARTIAL'
        if name!='stale_snapshot':
            g.reflection_agent.last_validation_result=dict(context_grade=grade,llm_validation=dims,deterministic_validation={'sql_parsed':True},consolidated_rule_checks=checks,mandatory_rule_compliance=compliance,sql_context_truncated=False)
        return grade
    g.sql_agent_bpor.answer.side_effect=execute; g.reflection_agent.grade_context.side_effect=reflect
    out=g.run_sql_bpor(state)
    assert out['correction_action']==expected, out['correction_termination_reason']
    assert out['reflection_retry_count']==retries
    assert out['answer_published']==(expected=='ACCEPT')
    assert len(executions)==1+retries
    assert len(out['sql_correction_history'])==1+retries
    assert state==saved
    assert g.sql_agent_cpms.answer.call_count==0
    assert 'correction_feedback' not in executions[0]
    for e in executions:
        assert e['question']==expanded and e['semantic_context']==out['pre_sql_semantic_context']
    for e in executions[1:]: assert e['correction_feedback']['previous_sql'] and e['correction_feedback']['retry_allowed'] is True
    calls=g.bpor_semantic_selector.get_context.call_args_list
    assert len(calls)==1+len(validations)
    assert calls[0].kwargs['sql_query']==''
    for c in calls:
        assert c.kwargs['question']==original and c.kwargs['bpor_terminology_matches']==matches
    for c,v in zip(calls[1:],validations):
        assert v['question']==original and 'clinical_discovery' in v['question_intents']
        assert 'aggregate_count' in v['question_intents']
        assert ('paginated_record_list' in v['question_intents']) == (name=='evidence_recovery' and 'LIMIT' in v['sql_query'])
        assert c.kwargs['sql_query']==v['sql_query']==json.loads(v['semantic_context'])['query']
    if name=='evidence_recovery':
        assert 'paginated_record_list' in validations[0]['question_intents']
        assert 'paginated_record_list' not in out['question_intents']
        assert 'record_list_with_total' in out['question_intents']
    if expected=='ACCEPT':
        assert out['answer']==f'candidate {len(executions)}' and out['context_grade']=='FULL' and out['sources']
        assert out['sql_query']==validations[-1]['sql_query']
    else:
        assert not out['sources'] and not out['answer'].startswith('candidate')
    if validations and name!='stale_snapshot':
        assert out['initial_sql_query']==validations[0]['sql_query']
    return dict(name=name,passed=True,action=out['correction_action'],retries=retries)

def main():
    rows=[]
    for case in CASES:
        try: row=run_case(*case)
        except Exception as exc: row=dict(name=case[0],passed=False,error=repr(exc))
        rows.append(row); print(row['name'], 'PASS' if row['passed'] else 'FAIL', row.get('error',''))
    passed=sum(r['passed'] for r in rows)
    p=Path('data/supervisor_bpor_corrective_execution_results.json'); p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(dict(total=len(rows),passed=passed,results=rows),indent=2),encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; report: {p}')
    return int(passed!=len(rows))
if __name__=='__main__': raise SystemExit(main())
