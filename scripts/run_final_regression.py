"""Sequential, explicit architecture-freeze regression runner."""
import csv
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

GROUPS = {
    'Terminology and intents': '''bpor_terminology cpms_terminology cpms_normalisation_integration terminology_driven_intents metric_grain_intents question_intent_linguistic_variations''',
    'Semantic context': '''actual_semantic_context_integration cpms_selector_scope metric_grain_selector specialty_assignment_context semantic_context_intent_integration''',
    'Deterministic validation': '''sql_semantic_validator semantic_validator_stage2 semantic_validator_stage3 conditional_rule_applicability conjunctive_rule_applicability scoped_grain_applicability metric_grain_applicability metric_rule_applicability independent_specialty_filtering_configuration_c specialty_scope_sql_robustness validation_uncertainty_classification''',
    'Reflection and optimisation': '''reflection_rule_protection reflection_agent_integration semantic_context_compact semantic_context_optimiser semantic_context_preservation terminology_context_preservation semantic_context_budget reflection_context_optimisation reflection_context_budget''',
    'SQL execution': '''sql_agent_correction_feedback sql_agent_backward_compatibility_evidence sql_execution_evidence_baseline sql_truncation_boundaries''',
    'Corrective reflection': '''sql_correction_policy reflection_correction_policy_integration supervisor_correction_state sql_corrective_execution corrective_cycle_evidence_baseline supervisor_cpms_corrective_execution supervisor_bpor_corrective_execution answer_correction_eligibility sql_answer_correction_agent supervisor_answer_correction evidence_recovery_pagination_baseline''',
    'Publication and isolation': '''publication_safeguards_baseline supervisor_state_isolation cli_publication_integration cli_clarification''',
    'Evaluation evidence': '''reflection_evidence_baseline evaluation_export_baseline evaluation_export_consistency''',
}

def counts(output):
    output = output.replace("\r", "")
    patterns = [
        (r'(?im)^\s*Passed:\s*(\d+)\s*/\s*(\d+)', False),
        (r"(?i)['\"]total['\"]\s*:\s*(\d+)\s*,\s*['\"]passed['\"]\s*:\s*(\d+)", True),
        (r'(?im)^Total(?: tests| test cases)?:\s*(\d+)\s+Passed(?: test cases)?:\s*(\d+)', True),
    ]
    for pattern, reverse in patterns:
        matches = list(re.finditer(pattern, output))
        if matches:
            a,b = map(int,matches[-1].groups())
            return (b,a) if reverse else (a,b)
    match = re.search(r'(?m)^Ran (\d+) tests? in [^\n]+\n\s*OK\s*$', output)
    if match:
        n = int(match.group(1)); return n,n
    return None,None


def main():
    root = Path.cwd()
    suites = [(group,'test_'+name) for group,names in GROUPS.items() for name in names.split()]
    missing = [name for _,name in suites if not (root/'tests'/f'{name}.py').is_file()]
    if missing:
        print('Missing modules:', ', '.join(missing)); return 2
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest = root/'data'/'final_regression'/stamp
    dest.mkdir(parents=True,exist_ok=False)
    rows=[]
    def save():
        known=[r for r in rows if r['total'] is not None]
        report={'run_id':stamp,'python':sys.version,'planned_suites':len(suites),'completed_suites':len(rows),'passed_suites':sum(r['status']=='PASS' for r in rows),'reported_scenarios':sum(r['total'] for r in known),'reported_passed':sum(r['passed'] for r in known),'unparsed_suites':sum(r['total'] is None for r in rows),'results':rows}
        (dest/'regression_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        with (dest/'regression_results.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for i,(group,name) in enumerate(suites,1):
        print(f'[{i}/{len(suites)}] {name}',flush=True)
        start=time.perf_counter()
        try:
            proc=subprocess.run([sys.executable,'-m','tests.'+name],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
            output=proc.stdout.decode('utf-8',errors='replace'); code=proc.returncode
        except subprocess.TimeoutExpired as exc:
            output=(exc.stdout or b'').decode('utf-8',errors='replace')+'\nTIMEOUT';code=124
        passed,total=counts(output)
        structural = name == 'test_bpor_terminology' and bool(re.search(r'(?m)^All structural assertions passed\.\s*$', output.replace('\r','')))
        status='FAIL' if code!=0 or (total is not None and (passed!=total or total<=0)) else 'REVIEW' if total is None and not structural else 'PASS'
        log=dest/(name+'.log');log.write_text(output,encoding='utf-8')
        rows.append(dict(component=group,suite=name,status=status,exit_code=code,passed=passed,total=total,seconds=round(time.perf_counter()-start,3),log=log.name))
        save();print(f'  {status}: {passed}/{total} (exit {code})',flush=True)
    print('Reports:',dest)
    return int(any(r['status']!='PASS' for r in rows))

if __name__=='__main__':
    raise SystemExit(main())
