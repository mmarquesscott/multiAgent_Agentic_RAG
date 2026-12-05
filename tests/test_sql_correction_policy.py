"""Isolated policy tests: no LLM, database or production graph calls."""
import json
from pathlib import Path
from copy import deepcopy
try:
    from src.utils.sql_correction_policy import decide_correction, DIMENSIONS
except ModuleNotFoundError as exc:
    if exc.name not in ('src', 'src.utils'):
        raise
    from sql_correction_policy import decide_correction, DIMENSIONS


def main():
    base = dict(context_grade='PARTIAL', llm_validation={k:'PASS' for k in DIMENSIONS},
                deterministic_validation={'sql_parsed':True,'all_rule_checks':[]},
                consolidated_rule_checks=[], mandatory_rule_compliance='PASS',
                sql_context_truncated=False, context_optimisation={})
    cases=[]
    def add(name, expected, changes=None, flags=None, dims=None, rule=None):
        v=deepcopy(base); v.update(changes or {}); v['llm_validation'].update(dims or {})
        if rule: v['consolidated_rule_checks']=[rule]
        cases.append((name,expected,v,dict(sql_executed=True, **(flags or {})) if not flags or 'sql_executed' not in flags else flags))
    add('verified','ACCEPT',{'context_grade':'FULL'})
    add('full_without_execution','STOP',{'context_grade':'FULL'},{'sql_executed':False})
    add('full_with_failure','STOP',{'context_grade':'FULL'},dims={'aggregation_correctness':'FAIL'})
    for k in ('aggregation_correctness','entity_grain_correctness','temporal_correctness'):
        add(k,'REGENERATE_SQL',dims={k:'FAIL'})
    add('answer_only','REGENERATE_ANSWER',dims={'answer_faithfulness':'FAIL'})
    add('incomplete_evidence','RETRIEVE_EVIDENCE',dims={'evidence_completeness':'FAIL'})
    add('confirmed_truncation','RETRIEVE_EVIDENCE',{'sql_context_truncated':True},{'result_truncated':True})
    add('ambiguous_truncation','STOP',{'sql_context_truncated':True})
    add('oversized_context','STOP',{'context_optimisation':{'exceeds_limit':True}})
    add('invalid_context','STOP',{'context_optimisation':{'error':'invalid JSON'}})
    add('budget_exhausted','STOP',flags={'retry_count':2},dims={'aggregation_correctness':'FAIL'})
    add('verified_at_limit','ACCEPT',{'context_grade':'FULL'},{'retry_count':2})
    add('unknown_dimension','STOP',dims={'aggregation_correctness':'UNKNOWN'})
    add('mixed_unknown_failure','STOP',dims={'aggregation_correctness':'FAIL','business_concept_alignment':'UNKNOWN'})
    add('execution_failure','STOP',flags={'sql_executed':False})
    add('unclassified_partial','STOP')
    add('semantic_failure','STOP',dims={'business_concept_alignment':'FAIL'})
    add('relevance_failure','STOP',{'context_grade':'NONE'},dims={'evidence_relevance':'FAIL'})
    for kind in ('unresolved_question_intent','conflicting_semantic_context','missing_semantic_context','invalid_semantic_context','sql_parse_failure','unsupported_sql_structure'):
        add(kind,'REQUEST_CLARIFICATION' if kind=='unresolved_question_intent' else 'STOP',rule={'status':'UNKNOWN','uncertainty_type':kind,'mandatory':True})
    add('structural_rule','REGENERATE_SQL',{'mandatory_rule_compliance':'FAIL'},rule={'status':'FAIL','rule_id':'R1','validation_type':'required_filter','validation_method':'deterministic','evidence':'Missing required filter'})
    add('semantic_rule','STOP',{'mandatory_rule_compliance':'FAIL'},rule={'status':'FAIL','rule_id':'R2','validation_type':'semantic'})
    add('missing_dimension','STOP',{'llm_validation':{}})
    add('parse_failure','STOP',{'deterministic_validation':{'sql_parsed':False}})
    add('sql_and_answer_failure','REGENERATE_SQL',dims={'aggregation_correctness':'FAIL','answer_faithfulness':'FAIL'})
    add('full_truncated','STOP',{'context_grade':'FULL'},{'result_truncated':True})
    results=[]
    for name,expected,v,flags in cases:
        before=deepcopy(v); actual=decide_correction(v,**flags)
        passed=actual['action']==expected and v==before and actual['retry_allowed']==(expected in {'REGENERATE_SQL','REGENERATE_ANSWER','RETRIEVE_EVIDENCE'})
        row=dict(name=name,expected=expected,actual=actual,passed=passed)
        results.append(row); print(name,expected,actual['action'],'PASS' if passed else 'FAIL')
    report=dict(total=len(results),passed=sum(r['passed'] for r in results),results=results)
    path=Path('data/sql_correction_policy_results.json'); path.parent.mkdir(exist_ok=True); path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"Passed: {report['passed']}/{report['total']}; report: {path}")
    return int(report['passed']!=report['total'])

if __name__=='__main__':
    raise SystemExit(main())
