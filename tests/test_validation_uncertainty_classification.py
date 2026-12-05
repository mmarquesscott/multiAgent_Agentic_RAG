"""Specialty scope uncertainty policy; no database or LLM calls."""
import json
from pathlib import Path
from src.utils.sql_semantic_validator import SQLSemanticValidator

RULE = 'CPMS_SPECIALTY_SCOPE_001'
BASE = 'SELECT COUNT(*) FROM StudySpecialty'
F = 'IsManagingSpecialty'

def scope(name):
    value = {'managing_only': 1, 'non_managing_only': 0}.get(name)
    return dict(scope=name, resolved=name != 'unresolved',
                required_filter=None if value is None else dict(table='StudySpecialty', column=F, operator='=', value=value),
                prohibit_assignment_filter=None if name == 'unresolved' else name == 'unrestricted')

def run_tests():
    m, n, u = map(scope, ('managing_only', 'non_managing_only', 'unrestricted'))
    cases = [
        ('join', BASE+' s JOIN Study a ON a.Id=s.StudyId WHERE s.'+F+'=1', m,m,'UNKNOWN','unsupported_sql_structure',True),
        ('IN', BASE+' WHERE '+F+' IN (1)',m,m,'UNKNOWN','unsupported_sql_structure',True),
        ('uncorrelated EXISTS', 'SELECT COUNT(*) FROM Study a WHERE EXISTS (SELECT 1 FROM StudySpecialty s WHERE s.'+F+'=1)',m,m,'UNKNOWN','unsupported_sql_structure',True),
        ('unresolved',BASE,scope('unresolved'),scope('unresolved'),'UNKNOWN','unresolved_question_intent',False),
        ('conflict',BASE,m,n,'UNKNOWN','conflicting_semantic_context',False),
        ('missing',BASE,None,m,'UNKNOWN','missing_semantic_context',False),
        ('malformed',BASE,dict(u,prohibit_assignment_filter=False),u,'UNKNOWN','invalid_semantic_context',False),
        ('parse failure','SELECT FROM',m,m,'UNKNOWN','sql_parse_failure',False),
        ('compliant',BASE,u,u,'PASS',None,False),
        ('violation',BASE+' WHERE '+F+'=1',u,u,'FAIL',None,False),
        ('invalid metadata type',BASE,'invalid',m,'UNKNOWN','invalid_semantic_context',False),
        ('unsupported scope',BASE,dict(m,scope='other'),m,'UNKNOWN','invalid_semantic_context',False),
    ]
    validator=SQLSemanticValidator(); report=[]
    for i,(label,sql,selected,intent,status,kind,allowed) in enumerate(cases,1):
        context={'database':'CPMS'}
        if selected is not None: context['specialty_assignment_context']=selected
        result=validator.validate(sql,context,question_intents={'specialty_assignment_context':intent})
        checks=[c for c in result['all_rule_checks'] if c['rule_id']==RULE]
        check=checks[0] if len(checks)==1 else {}
        expected=dict(status=status,uncertainty_type=kind,llm_required=allowed,llm_resolution_allowed=allowed,validation_method='llm_required' if allowed else 'deterministic')
        actual={k:check.get(k) for k in expected}
        delegated=any(c['rule_id']==RULE for c in result['llm_required_rules'])
        ok=len(checks)==1 and actual==expected and delegated==allowed and all(k in check for k in expected)
        cid=f'UC{i:02d}'
        print(f'{cid}: {"PASSED" if ok else "GAP"} | {label} | {actual}')
        report.append(dict(id=cid,label=label,expected=expected,actual=actual,delegated=delegated,passed=ok,checks=checks))
    passed=sum(c['passed'] for c in report)
    path=Path('data/validation_uncertainty_classification_results.json'); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(total=len(report),passed=passed,gaps=len(report)-passed,cases=report),indent=2),encoding='utf-8')
    print(f'Total tests: {len(report)}\nPassed: {passed}\nGaps: {len(report)-passed}\nReport: {path.resolve()}')
    return passed==len(report)

if __name__=='__main__':
    raise SystemExit(0 if run_tests() else 1)
