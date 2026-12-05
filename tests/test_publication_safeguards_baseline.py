"""Controlled publication baseline. No live SQL or LLM calls."""
import json
from pathlib import Path
from unittest.mock import Mock, patch
from contextlib import redirect_stdout
from io import StringIO
from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.utils.sql_corrective_execution import run_corrective_execution
from src.utils.sql_correction_policy import DIMENSIONS
from scripts import ask_question_multi_agent as cli


def main():
    rows = []
    def check(category, name, fn):
        try:
            passed = bool(fn()); error = None
        except Exception as exc:
            passed = False; error = repr(exc)
        rows.append(dict(category=category, name=name, passed=passed, error=error))
        print(category, name, 'PASS' if passed else ('ERROR '+error if error else 'GAP'))

    for name, answer, grade, executed, expected in [
        ('valid','candidate','FULL',True,True), ('partial','candidate','PARTIAL',True,False),
        ('none','candidate','NONE',True,False), ('failed','candidate','FULL',False,False),
        ('invalid_grade','candidate','OTHER',True,False), ('null_answer',None,'FULL',True,False),
        ('blank_answer','  ','FULL',True,False), ('nontext',42,'FULL',True,False),
        ('truthy_integer','candidate','FULL',1,False), ('truthy_string','candidate','FULL','yes',False)]:
        check('contract',name,lambda: MultiAgentRAGGraph._publication_decision(answer,grade,executed)[2] is expected)

    def cycle(db, mode):
        def execute(q,c,f):
            record=dict(database=db,query='SELECT 1',result='[(1,)]',sql_executed=True,result_complete=True,result_truncated=False,execution_error=None)
            return dict(database=db,answer='candidate',sql_executed=True,final_sql_query='SELECT 1',final_sql_result='[(1,)]',accepted_execution_history=[] if mode=='missing' else [record])
        def reflect(q,r):
            dims={k:'PASS' for k in DIMENSIONS}
            if mode=='partial': dims['aggregation_correctness']='UNKNOWN'
            return dict(context_grade='PARTIAL' if mode=='partial' else 'FULL',llm_validation=dims,mandatory_rule_compliance='PASS',deterministic_validation={'sql_parsed':True},consolidated_rule_checks=[],sql_context_truncated=False)
        return run_corrective_execution(question='original',database=db,semantic_context='{}',execute_sql=execute,reflect=reflect)
    for db in ('CPMS_RAG','BPoR'):
        for mode in ('valid','missing','partial'):
            def flag():
                out=cycle(db,mode)
                return out['cycles'][-1]['result'].get('answer_verified') is (mode=='valid') and out['accepted'] is (mode=='valid')
            check('verification',db+'_'+mode,flag)
            def decision():
                out=cycle(db,mode); last=out['cycles'][-1]
                # Require explicit effective action when policy is overridden.
                effective=last.get('effective_action',last['decision']['action'])
                return effective==out['correction_action'] and out['accepted'] is (mode=='valid') and (out['answer'] is not None)==out['accepted']
            check('effective_decision',db+'_'+mode,decision)

    for route in ('sql_cpms','sql_bpor'):
        for mode in ('valid','unpublished','partial','failed','wrong_action'):
            def display():
                marker='CONTROLLED_CANDIDATE_927'
                result=dict(answer=marker,route=route,context_grade='PARTIAL' if mode=='partial' else 'FULL',sql_executed=mode!='failed',answer_published=mode!='unpublished',answer_verified=True,correction_action='STOP' if mode=='wrong_action' else 'ACCEPT',sources=[])
                agent=Mock(); agent.answer.return_value=result
                normalizer=Mock(); normalizer.expand.return_value=dict(original_query='question',expanded_query='question')
                stream=StringIO()
                with patch.object(cli,'create_rag_agent',return_value=agent), patch.object(cli,'SemanticQueryExpander',return_value=normalizer), patch.object(cli,'setup_logging',return_value='controlled.log'), patch('builtins.input',side_effect=['question','quit']), redirect_stdout(stream):
                    cli.main()
                return (marker in stream.getvalue()) is (mode=='valid')
            check('cli',route+'_'+mode,display)

    g=MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
    g.graph=Mock(); g.graph.invoke.side_effect=lambda state: state
    first=g.answer('CPMS question'); first.update(route='sql_cpms',answer='old',answer_published=True,sql_executed=True,reflection_retry_count=2,correction_action='ACCEPT')
    first['reflection_history'].append({'context_grade':'FULL'}); first['sql_correction_history'].append({'answer':'old'})
    second=g.answer('BPoR question'); third=g.answer('Website question')
    for name, fn in [
        ('answer_reset',lambda: second['answer'] is None), ('publication_reset',lambda: second['answer_published'] is None),
        ('execution_reset',lambda: second['sql_executed'] is None), ('retry_reset',lambda: second['reflection_retry_count']==0),
        ('action_reset',lambda: second['correction_action'] is None), ('reflection_history_reset',lambda: second['reflection_history']==[] and first['reflection_history'] is not second['reflection_history']),
        ('correction_history_reset',lambda: second['sql_correction_history']==[] and first['sql_correction_history'] is not second['sql_correction_history']),
        ('website_state_reset',lambda: third['route'] is None and third['answer'] is None and third['answer_published'] is None and third['reflection_history']==[])]:
        check('state_initialisation',name,fn)
    report=dict(total=len(rows),passed=sum(r['passed'] for r in rows),errors=sum(r['error'] is not None for r in rows),results=rows)
    report['gaps']=report['total']-report['passed']-report['errors']
    p=Path('data/publication_safeguards_baseline_results.json'); p.parent.mkdir(exist_ok=True)
    if p.exists(): p=p.with_name('publication_safeguards_baseline_rerun.json')
    p.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"Passed: {report['passed']}/{report['total']}; gaps: {report['gaps']}; errors: {report['errors']}; report: {p}")
    return int(report['errors']>0)

if __name__=='__main__': raise SystemExit(main())
