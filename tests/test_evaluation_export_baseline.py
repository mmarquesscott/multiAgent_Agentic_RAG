"""Offline SQL evaluation export contract baseline. Synthetic data only."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.utils import evaluation_logger
from src.utils.sql_correction_policy import DIMENSIONS


def evaluate(db, case, path):
    route = 'sql_cpms' if db == 'CPMS_RAG' else 'sql_bpor'
    table = 'Study' if db == 'CPMS_RAG' else 'studyBPoR'
    qid = f'{db}_{case}'
    checks = {}
    if case == 'EE02':
        for run in ('run1', 'run2'):
            evaluation_logger.save_evaluation_record(dict(question_id=qid, run_id=run, database=db))
        records = json.loads(path.read_text(encoding='utf-8'))
        checks['both_runs_preserved'] = {r.get('run_id') for r in records} == {'run1','run2'}
        return checks, dict(records=records)
    g = MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
    for name in ('router_llm','sql_agent_cpms','sql_agent_bpor','website_agent','reflection_agent','answer_agent','sql_answer_correction_agent','question_intent_identifier','cpms_semantic_selector','bpor_semantic_selector'):
        setattr(g,name,Mock())
    g.router_llm.invoke.return_value = SimpleNamespace(content=route)
    g.question_intent_identifier.identify.return_value = {'confirmed_intents':['aggregate_count'],'intent_context_complete':False}
    for selector in (g.cpms_semantic_selector,g.bpor_semantic_selector):
        selector.get_context.side_effect = lambda **kw: json.dumps({'database':db,'query':kw.get('sql_query','')})
    active = g.sql_agent_cpms if db == 'CPMS_RAG' else g.sql_agent_bpor
    def execute(**kw):
        n=active.answer.call_count
        query=f'SELECT COUNT(*) FROM {table} /* cycle {n} */'
        r=dict(database=db,query=query,result='[(7,)]',sql_executed=True,result_complete=True,result_truncated=False,execution_error=None)
        return dict(database=db,answer=f'candidate {n}: 7',final_sql_query=query,final_sql_result=r['result'],sql_executed=True,accepted_execution_history=[r],execution_history=[r],answer_verified=False)
    active.answer.side_effect=execute
    def reflect(**kw):
        dims=dict.fromkeys(DIMENSIONS,'PASS'); grade='FULL'
        if case=='EE05' and g.reflection_agent.grade_context.call_count==1:
            dims['aggregation_correctness']='FAIL'; grade='PARTIAL'
        if case=='EE06':
            dims['business_concept_alignment']='FAIL'; grade='PARTIAL'
        g.reflection_agent.last_validation_result=dict(context_grade=grade,llm_validation=dims,deterministic_validation={'sql_parsed':True},consolidated_rule_checks=[],mandatory_rule_compliance='PASS',sql_context_truncated=False)
        return grade
    g.reflection_agent.grade_context.side_effect=reflect
    g.graph=g._build_graph()
    out=g.answer('How many studies?',evaluation_mode=True,question_id=qid,question_type='simple')
    records=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    record=next((r for r in reversed(records) if r.get('question_id')==qid),{})
    checks['route_correct']=out.get('route')==route
    if case=='EE01':
        checks['published']=out.get('answer_published') is True
        checks['sql_record_saved']=bool(record) and record.get('sql_query')==out.get('sql_query')
    elif case=='EE03':
        out2=g.answer('How many studies?',evaluation_mode=True,question_id=qid,question_type='simple')
        records=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
        ids=[r.get('run_id') for r in records if r.get('question_id')==qid]
        checks['unique_run_identity']=len(ids)==2 and all(isinstance(i,str) and i.strip() for i in ids) and len(set(ids))==2
    elif case=='EE04':
        config=record.get('configuration',{})
        checks['configuration_preserved']=isinstance(config,dict) and config.get('max_reflection_retries')==2 and all(k in config for k in ('sql_model','reflection_model','max_context_chars','enable_context_optimisation','semantic_layer_version'))
    elif case=='EE05':
        cycles=out.get('sql_correction_history',[])
        checks['two_cycles_in_state']=len(cycles)==2
        checks['complete_history_exported']=len(cycles)==2 and record.get('sql_correction_history')==cycles and record.get('reflection_history')==out.get('reflection_history')
    elif case=='EE06':
        checks['safe_withholding']=out.get('answer_published') is False and out.get('answer_verified') is False and 'candidate' not in (out.get('answer') or '') and not out.get('sources')
        cycles=out.get('sql_correction_history',[])
        checks['rejected_evidence_exported']=bool(cycles) and record.get('sql_correction_history')==cycles and record.get('answer_published') is False and record.get('answer_verified') is False
    return checks,dict(records=records,state=out)


def main():
    rows=[]
    for db in ('CPMS_RAG','BPoR'):
        for i in range(1,7):
            case=f'EE{i:02d}'
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)/'evaluation.json'
                    with patch.object(evaluation_logger,'OUTPUT_FILE',path):
                        checks,observed=evaluate(db,case,path)
                checks={k:bool(v) for k,v in checks.items()}
                row=dict(database=db,scenario=case,passed=all(checks.values()),checks=checks,failed_checks=[k for k,v in checks.items() if not v],observed=observed)
            except Exception as exc:
                row=dict(database=db,scenario=case,passed=False,error_type=type(exc).__name__,error=str(exc))
            rows.append(row)
            print(db,case,'PASS' if row['passed'] else 'ERROR' if 'error' in row else 'GAP',row.get('failed_checks',row.get('error','')))
    passed=sum(r['passed'] for r in rows); errors=sum('error' in r for r in rows)
    report=dict(total=len(rows),passed=passed,gaps=len(rows)-passed-errors,errors=errors,results=rows)
    p=Path('data/evaluation_export_baseline_results.json'); p.parent.mkdir(exist_ok=True)
    if p.exists(): p=p.with_name('evaluation_export_baseline_rerun.json')
    p.write_text(json.dumps(report,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; gaps: {report["gaps"]}; errors: {errors}; report: {p}')
    return int(passed!=len(rows))
if __name__=='__main__': raise SystemExit(main())
