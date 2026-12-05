"""Controlled eligibility and callback gating tests for both SQL routes."""
from copy import deepcopy
from pathlib import Path
import json
from src.utils.sql_correction_policy import DIMENSIONS
from src.utils.sql_corrective_execution import run_corrective_execution


def main():
    rows = []
    for db in ('CPMS_RAG', 'BPoR'):
        for case in ('valid','zero','empty_rows','supporting_query','missing_result','mismatch','missing_records','wrong_database','incomplete','truncated','error','support_incomplete','support_truncated','missing_match','unknown_rule','relevance_na','alignment_na','completeness_na','unknown_dimension','context_truncated'):
            rec = dict(database=db, query='SELECT 1', result='[(1,)]', sql_executed=True, result_complete=True, result_truncated=False, execution_error=None)
            result = dict(database=db, answer='old answer', sql_executed=True, final_sql_query=rec['query'], final_sql_result=rec['result'], accepted_execution_history=[rec])
            dims = dict.fromkeys(DIMENSIONS, 'PASS'); dims['answer_faithfulness']='FAIL'
            v = dict(context_grade='PARTIAL', llm_validation=dims, deterministic_validation={'sql_parsed':True}, consolidated_rule_checks=[], mandatory_rule_compliance='PASS', sql_context_truncated=False)
            if case in ('zero','empty_rows'): rec['result']=result['final_sql_result']='[(0,)]' if case=='zero' else '[]'
            if case in ('supporting_query','support_incomplete','support_truncated'):
                support=dict(rec,query='SELECT 2'); result['accepted_execution_history'].append(support)
                if case=='support_incomplete': support['result_complete']=False
                if case=='support_truncated': support['result_truncated']=True
            if case=='missing_result': result.pop('final_sql_result')
            if case=='mismatch': result['final_sql_result']='[(9,)]'
            if case=='missing_records': result['accepted_execution_history']=[]
            if case=='wrong_database': rec['database']='wrong'
            if case=='incomplete': rec['result_complete']=False
            # Truncated final evidence is classified as evidence recovery, not answer correction.
            if case=='truncated': rec['result_truncated']=True
            if case=='error': rec['execution_error']='controlled'
            if case=='missing_match': rec['query']='SELECT 2'
            if case=='unknown_rule': v['consolidated_rule_checks']=[dict(status='UNKNOWN',mandatory=False)]
            if case=='relevance_na': dims['evidence_relevance']='NOT_APPLICABLE'
            if case=='alignment_na': dims['business_concept_alignment']='NOT_APPLICABLE'
            if case=='completeness_na': dims['evidence_completeness']='NOT_APPLICABLE'
            if case=='unknown_dimension': dims['aggregation_correctness']='UNKNOWN'
            if case=='context_truncated': v['sql_context_truncated']=True
            calls=[]; reflections=[]; revisions=[]
            def execute(q,c,f):
                calls.append(f)
                return deepcopy(result)
            def reflect(q,r):
                reflections.append(deepcopy(r)); snap=deepcopy(v)
                if revisions: snap['context_grade']='FULL'; snap['llm_validation']['answer_faithfulness']='PASS'
                return snap
            def revise(q,r,f):
                revisions.append(deepcopy(r)); return 'corrected answer'
            out=run_corrective_execution(question='original',database=db,semantic_context='context',execute_sql=execute,reflect=reflect,regenerate_answer=revise)
            expected=case in ('valid','zero','empty_rows','supporting_query')
            passed=out['accepted']==expected and len(revisions)==int(expected)
            if expected:
                a,b=map(deepcopy,reflections); a.pop('answer'); b.pop('answer')
                passed=passed and a==b and len(calls)==1 and out['reflection_retry_count']==1
            elif case!='truncated': passed=passed and out['reflection_retry_count']==0 and len(calls)==1
            rows.append(dict(database=db,case=case,passed=passed,action=out['correction_action'],retries=out['reflection_retry_count'],answer_calls=len(revisions)))
            print(db,case,'PASS' if passed else 'FAIL')
    n=sum(r['passed'] for r in rows); p=Path('data/answer_correction_eligibility_results.json'); p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(dict(total=len(rows),passed=n,results=rows),indent=2),encoding='utf-8'); print(f'Passed: {n}/{len(rows)}; report: {p}'); return int(n!=len(rows))

if __name__=='__main__': raise SystemExit(main())
