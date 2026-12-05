"""Stage 4f.1c Step 2: candidate retrieval only; no SQL execution or validation."""
import json
from pathlib import Path
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.utils.semantic_context_selector import SemanticContextSelector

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


def main():
    root=Path(__file__).resolve().parents[1]
    selector=SemanticContextSelector(root/'data/semantic_layers/cpms_semantic_layer.json')
    identifier=QuestionIntentIdentifier()
    results=[]
    for cid,q,sql,metrics,_,_ in CASES:
        intents=identifier.identify(q,'CPMS')
        gaps=[]; stages={}
        if cid=='MG11': expected={'Study':{'Id','StudyStatus'}}
        elif cid in ('MG12','MG13','MG14'):
            expected={'StudyStatusHistory':{'StudyId','StatusId','StatusStartDate','StatusEndDate'}}
        else:
            cols={'ActivityDate'}
            if S in metrics: cols.add('StudyId')
            if T in metrics or cid=='MG15': cols.add('SiteName')
            if P in metrics: cols.add('ActivityUploadStatus')
            expected={'StudyParticipantActivity':cols}
        for stage,query in [('pre',''),('post',sql)]:
            ctx=json.loads(selector.get_context(q,sql_query=query,intent_context=intents))
            meta=ctx['selection_metadata']; selected=set(meta['selected_metrics'])
            cols={t['table']:{c['name'] for c in t['columns']} for t in ctx['tables']}
            if set(metrics)-selected: gaps.append(f'{stage}: missing metrics {sorted(set(metrics)-selected)}')
            for table,required in expected.items():
                missing=required-cols.get(table,set())
                if missing: gaps.append(f'{stage}: {table} missing {sorted(missing)}')
            if cid=='MG11' and selected & {H,U,V}: gaps.append(f'{stage}: unexpected historical metric')
            if cid=='MG15' and T in selected: gaps.append(f'{stage}: unexpected site count metric')
            if meta['rule_context_complete'] is not False: gaps.append(f'{stage}: unsafe complete context')
            stages[stage]={'metrics':sorted(selected),'columns':{k:sorted(v) for k,v in cols.items()}}
        results.append({'id':cid,'question':q,'passed':not gaps,'gaps':gaps,'stages':stages})
        print(f'{cid}: {"PASSED" if not gaps else "GAP"} | {q}')
        for gap in gaps: print('  '+gap)
    passed=sum(r['passed'] for r in results)
    out=root/'data/metric_grain_selector_results.json'
    out.write_text(json.dumps({'total':len(results),'passed':passed,'gaps':len(results)-passed,'results':results},indent=2),encoding='utf-8')
    print(f'Total tests: {len(results)}\nPassed: {passed}\nGaps: {len(results)-passed}\nReport: {out}')
    return passed==len(results)
if __name__=='__main__':
    raise SystemExit(0 if main() else 1)
