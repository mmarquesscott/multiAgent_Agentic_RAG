"""Isolated AST robustness experiment; no database or LLM calls."""
import json
from pathlib import Path
from src.utils.sql_semantic_validator import SQLSemanticValidator

RULE = 'CPMS_SPECIALTY_SCOPE_001'
U, M, N = 'unrestricted', 'managing_only', 'non_managing_only'
BASE = "SELECT COUNT(DISTINCT StudyId) FROM StudySpecialty WHERE Specialty = 'Cancer'"
ALIAS = "SELECT COUNT(DISTINCT s.StudyId) FROM StudySpecialty s WHERE s.Specialty = 'Cancer'"
EXISTS = "SELECT COUNT(*) FROM StudyParticipantActivity a WHERE EXISTS (SELECT 1 FROM StudySpecialty s WHERE s.StudyId = a.StudyId AND s.Specialty = 'Cancer'"
F = 'IsManagingSpecialty'
CASES = [
 ('direct unrestricted', U, BASE, 'PASS'),
 ('qualified equality', M, ALIAS+' AND s.'+F+' = 1', 'PASS'),
 ('reversed equality', N, ALIAS+' AND 0 = s.'+F, 'PASS'),
 ('parentheses', M, BASE+' AND ('+F+' = 1)', 'PASS'),
 ('case insensitive', M, BASE+' AND ismanagingspecialty = 1', 'PASS'),
 ('quoted identifier', N, BASE+' AND "IsManagingSpecialty" = 0', 'PASS'),
 ('unrequested alias filter', U, ALIAS+' AND s.'+F+' = 0', 'FAIL'),
 ('missing managing filter', M, BASE, 'FAIL'),
 ('wrong non-managing filter', N, BASE+' AND '+F+' = 1', 'FAIL'),
 ('IN predicate', M, BASE+' AND '+F+' IN (1)', 'UNKNOWN'),
 ('NOT predicate', N, BASE+' AND NOT ('+F+' = 1)', 'UNKNOWN'),
 ('inequality', U, BASE+' AND '+F+' <> 0', 'UNKNOWN'),
 ('OR bypass', M, BASE+' AND ('+F+' = 1 OR Specialty = \'Cancer\')', 'UNKNOWN'),
 ('contradictory equalities', M, BASE+' AND '+F+' = 1 AND '+F+' = 0', 'UNKNOWN'),
 ('duplicate equality', M, BASE+' AND '+F+' = 1 AND '+F+' = 1', 'PASS'),
 ('projection only', U, 'SELECT StudyId, '+F+' FROM StudySpecialty', 'PASS'),
 ('grouping only', U, 'SELECT '+F+', COUNT(*) FROM StudySpecialty GROUP BY '+F, 'PASS'),
 ('projection not required filter', M, 'SELECT StudyId, '+F+' FROM StudySpecialty', 'FAIL'),
 ('conditional aggregate', U, 'SELECT COUNT(CASE WHEN '+F+' = 1 THEN 1 END) FROM StudySpecialty', 'UNKNOWN'),
 ('HAVING', U, 'SELECT '+F+', COUNT(*) FROM StudySpecialty GROUP BY '+F+' HAVING '+F+' = 1', 'UNKNOWN'),
 ('explicit join', M, 'SELECT COUNT(*) FROM Study a JOIN StudySpecialty s ON a.Id=s.StudyId WHERE s.'+F+'=1', 'UNKNOWN'),
 ('correlated unrestricted', U, EXISTS+')', 'PASS'),
 ('correlated managing', M, EXISTS+' AND s.'+F+'=1)', 'PASS'),
 ('correlated non-managing', N, EXISTS+' AND s.'+F+'=0)', 'PASS'),
 ('correlated unwanted filter', U, EXISTS+' AND s.'+F+'=1)', 'FAIL'),
 ('correlated missing filter', M, EXISTS+')', 'FAIL'),
 ('uncorrelated EXISTS', M, 'SELECT COUNT(*) FROM Study a WHERE EXISTS (SELECT 1 FROM StudySpecialty s WHERE s.'+F+'=1)', 'UNKNOWN'),
 ('multiple EXISTS', M, EXISTS+' AND s.'+F+'=1) AND EXISTS (SELECT 1 FROM StudySpecialty t WHERE t.StudyId=a.StudyId)', 'UNKNOWN'),
 ('negative EXISTS', M, EXISTS.replace('WHERE EXISTS','WHERE NOT EXISTS',1)+' AND s.'+F+'=1)', 'UNKNOWN'),
 ('wrong qualifier', M, ALIAS+' AND t.'+F+'=1', 'UNKNOWN'),
 ('unqualified inner flag', M, EXISTS+' AND '+F+'=1)', 'UNKNOWN'),
 ('CTE', M, 'WITH x AS (SELECT * FROM StudySpecialty) SELECT COUNT(*) FROM x WHERE '+F+'=1', 'UNKNOWN'),
 ('derived source', U, 'SELECT COUNT(*) FROM (SELECT * FROM StudySpecialty WHERE '+F+'=1) s', 'UNKNOWN'),
 ('unresolved intent', 'unresolved', BASE+' AND '+F+'=1', 'UNKNOWN'),
 ('invalid SQL', M, 'SELECT FROM', 'UNKNOWN'),
 ('Study correlation', M, 'SELECT COUNT(*) FROM Study a WHERE EXISTS (SELECT 1 FROM StudySpecialty s WHERE s.StudyId=a.Id AND s.'+F+'=1)', 'PASS'),
]

def scope(name):
    value = {M:1,N:0}.get(name)
    return dict(scope=name, resolved=name!='unresolved', required_filter=None if value is None else dict(table='StudySpecialty',column=F,operator='=',value=value), prohibit_assignment_filter=None if name=='unresolved' else name==U)

def run_tests():
    validator=SQLSemanticValidator()
    report=[]
    def check(label, sql, context, intents, expected):
        result=validator.validate(sql,context,question_intents=intents,rule_context_complete=False)
        checks=[r for r in result['all_rule_checks'] if r['rule_id']==RULE]
        actual=checks[0]['status'] if len(checks)==1 else 'ABSENT' if not checks else 'DUPLICATE'
        ok=actual==expected
        cid=f'SR{len(report)+1:02d}'
        print(f'{cid}: {"PASSED" if ok else "GAP"} | {label} | expected={expected} actual={actual}')
        for r in checks: print('  '+r['evidence'])
        report.append(dict(id=cid,label=label,sql=sql,context=context,intents=intents,expected=expected,actual=actual,passed=ok,checks=checks,false_confirmation=actual=='PASS' and expected!='PASS'))
    for label,name,sql,expected in CASES:
        s=scope(name)
        check(label,sql,dict(database='CPMS_RAG',specialty_assignment_context=s),dict(specialty_assignment_context=s),expected)
    s=scope(M)
    check('conflicting scope metadata',BASE+' AND '+F+'=1',dict(database='CPMS',specialty_assignment_context=s),dict(specialty_assignment_context=scope(N)),'UNKNOWN')
    check('malformed scope metadata',BASE,dict(database='CPMS',specialty_assignment_context=dict(scope=U,resolved=True,prohibit_assignment_filter=False)),{},'UNKNOWN')
    check('missing selected scope',BASE,dict(database='CPMS'),dict(specialty_assignment_context=s),'UNKNOWN')
    check('BPoR isolation','SELECT COUNT(*) FROM studyBPoR',dict(database='BPoR',specialty_assignment_context=s),{},'ABSENT')
    passed=sum(r['passed'] for r in report)
    false_confirmations=sum(r['false_confirmation'] for r in report)
    path=Path('data/specialty_scope_sql_robustness_results.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(total=len(report),passed=passed,gaps=len(report)-passed,false_confirmations=false_confirmations,cases=report),indent=2),encoding='utf-8')
    print(f'Total tests: {len(report)}\nPassed: {passed}\nGaps: {len(report)-passed}\nFalse confirmations: {false_confirmations}\nReport: {path.resolve()}')
    return passed==len(report)

if __name__=='__main__':
    raise SystemExit(0 if run_tests() else 1)
