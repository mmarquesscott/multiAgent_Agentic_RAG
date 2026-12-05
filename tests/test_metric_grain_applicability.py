"""Stage 4f.1b baseline: run python -m tests.test_metric_grain_applicability.
Reference SQL is inspected, not executed. No LLM calls or database access.
GAP denotes a mismatch with the proposed grain-aware contract, not necessarily
incorrect SQL. Multiple COUNT projections are deliberately expected to defer.
"""
import json
from pathlib import Path
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.utils.semantic_context_selector import SemanticContextSelector
from src.utils.sql_semantic_validator import SQLSemanticValidator

A='total_participant_activity_records'
P='approved_participant_activity_records'
R='participant_recruitment_count'
S='unique_studies_with_activity'
T='unique_sites_with_activity'
H='historical_status_record_count'
U='historical_unique_study_count'
V='historical_recruiting_study_count'
AR='ACTIVITY_COUNT_001'; PR='APPROVED_ACTIVITY_001'; PF='APPROVED_ACTIVITY_002'
RR='RECRUITMENT_COUNT_001'; RF='RECRUITMENT_SPECIALTY_001'
SR='UNIQUE_STUDIES_001'; TR='SITE_COUNT_001'; TN='SITE_COUNT_002'; TB='SITE_COUNT_003'
ALL=(AR,PR,PF,RR,RF,SR,TR,TN,TB)
SITE="SiteName IS NOT NULL AND TRIM(SiteName) <> ''"
APP="ActivityUploadStatus = 'Approved'"
FY="ActivityDate >= '2025-04-01' AND ActivityDate < '2026-04-01'"
def activity(expr, where=''):
    return 'SELECT '+expr+' FROM StudyParticipantActivity'+(' WHERE '+where if where else '')
# Each case: question, reference SQL, required candidate metrics, rules required
# to apply, alternative rules allowed to apply (equivalent row-count definitions).
CASES=[
('MG01','How many participant activity records were recorded?',activity('COUNT(*)'),[A],[AR],[RR]),
('MG02','What was the total recruitment during 2025/26?',activity('COUNT(*)',FY),[R],[RR],[AR]),
('MG03','How many studies recorded recruitment activity?',activity('COUNT(DISTINCT StudyId)'),[S],[SR],[]),
('MG04','How many sites recorded recruitment activity?',activity('COUNT(DISTINCT SiteName)',SITE),[T],[TR,TN,TB],[]),
('MG05','How many distinct studies have approved activity records?',activity('COUNT(DISTINCT StudyId)',APP),[S,P],[SR,PF],[]),
('MG06','How many sites recorded approved recruitment activity?',activity('COUNT(DISTINCT SiteName)',SITE+' AND '+APP),[T,P],[TR,TN,TB,PF],[]),
('MG07','How many approved activity records were recorded?',activity('COUNT(*)',APP),[P],[PR,PF],[AR,RR]),
('MG08','How many studies have activity records, regardless of approval status?',activity('COUNT(DISTINCT StudyId)'),[S],[SR],[]),
('MG09','How many distinct studies with activity and total activity records were recorded?',activity('COUNT(DISTINCT StudyId), COUNT(*)'),[S,A],[SR,AR],[RR]),
('MG10','How many sites and studies recorded recruitment activity?',activity("COUNT(DISTINCT CASE WHEN "+SITE+" THEN SiteName END), COUNT(DISTINCT StudyId)"),[S,T],[SR,TR,TN,TB],[]),
('MG11','How many studies are currently recruiting?',"SELECT COUNT(*) FROM Study WHERE StudyStatus IN ('Open to Recruitment','Open, With Recruitment')",[],[],[]),
('MG12','How many studies were recruiting during 2025/26?',"SELECT COUNT(DISTINCT StudyId) FROM StudyStatusHistory WHERE StatusId IN (8,9) AND StatusStartDate < '2026-04-01' AND (StatusEndDate IS NULL OR StatusEndDate > '2025-04-01')",[V],[],[]),
('MG13','How many historical status records exist?','SELECT COUNT(*) FROM StudyStatusHistory',[H],[],[]),
('MG14','How many distinct studies have historical status records?','SELECT COUNT(DISTINCT StudyId) FROM StudyStatusHistory',[U],[],[]),
('MG15','How many activity records have missing site names?',activity('COUNT(*)',"SiteName IS NULL OR TRIM(SiteName) = ''"),[A],[AR],[RR]),
]

def run_tests():
    selector=SemanticContextSelector(Path('data/semantic_layers/cpms_semantic_layer.json'))
    identifier=QuestionIntentIdentifier(); validator=SQLSemanticValidator()
    report=[]
    for cid,q,sql,metrics,required,optional in CASES:
        intents=identifier.identify(q,'CPMS')
        pre=json.loads(selector.get_context(q,intent_context=intents))
        context=selector.get_context(q,sql_query=sql,intent_context=intents)
        selected=json.loads(context)
        before=pre['selection_metadata']['selected_metrics']; after=selected['selection_metadata']['selected_metrics']
        rules={r['rule_id']:r for r in validator.extract_validation_rules(context)}
        result=validator.validate(sql,context,question_intents=intents,rule_context_complete=False)
        checks={r['rule_id']:r for r in result['all_rule_checks']}
        assertions={'sql_parsed':result['sql_parsed'] is True,'required_metrics_pre':set(metrics)<=set(before),'required_metrics_post':set(metrics)<=set(after)}
        # Current-status question: historical metric may be relevant background,
        # but record candidate overlap separately as a selection warning.
        warnings=[]
        if cid=='MG11' and V in before+after: warnings.append('Historical recruiting metric retrieved for current status question; inspect generation scope.')
        details=[]
        for rid in ALL:
            rule=rules.get(rid); check=checks.get(rid,{})
            actual=validator.is_applicable(rule,intents) if rule else None
            status=check.get('status'); method=check.get('validation_method')
            if rid in required or (rid in optional and rule is not None and actual is True):
                expected='APPLICABLE'
                # Current deterministic validator cannot bind multiple aggregates
                # to separate metric rules. MG10 site exclusions are expression-local.
                deferred=cid in ('MG09','MG10')
                ok=rule is not None and actual is True and (status=='PASS' or (deferred and status=='UNKNOWN' and method=='llm_required'))
            else:
                expected='ABSENT_OR_NOT_APPLICABLE'
                ok=rule is None or (actual is False and status=='NOT_APPLICABLE')
            assertions[rid]=ok
            details.append(dict(rule_id=rid,present=rule is not None,expected=expected,actual_applicability=actual,status=status,method=method,evidence=check.get('evidence'),passed=ok))
        ok=all(assertions.values())
        print(f'{cid}: {"PASSED" if ok else "GAP"} | {q}')
        print('  Pre-SQL metrics:',before,'\n  Post-SQL metrics:',after)
        for key,value in assertions.items():
            if not value: print('  Failed assertion:',key)
        for d in details:
            if d['present'] or not d['passed']: print(' ',d['rule_id'],d['expected'],'actual=',d['actual_applicability'],'status=',d['status'])
        for w in warnings: print('  WARNING:',w)
        report.append(dict(id=cid,question=q,reference_sql=sql,intents=intents,pre_sql_metrics=before,post_sql_metrics=after,assertions=assertions,rules=details,warnings=warnings,passed=ok))
    passed=sum(c['passed'] for c in report)
    path=Path('data/metric_grain_applicability_results.json')
    path.write_text(json.dumps(dict(total=len(report),passed=passed,gaps=len(report)-passed,cases=report),indent=2),encoding='utf-8')
    print(f'Total tests: {len(report)}\nPassed: {passed}\nGaps: {len(report)-passed}\nReport: {path.resolve()}')
    return passed==len(report)

if __name__=='__main__':
    raise SystemExit(0 if run_tests() else 1)
