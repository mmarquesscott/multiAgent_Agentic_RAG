"""Verify selector coverage on actual semantic layers; no SQL or LLM calls."""
import json
from pathlib import Path
from src.utils.semantic_context_selector import SemanticContextSelector
from src.utils.question_intent_identifier import QuestionIntentIdentifier

CASES = [
('CP01','CPMS','What was the total recruitment for Cancer Managing Specialty during the 2025/26 financial year?', '', {'StudyParticipantActivity':['StudyId','ActivityDate'],'StudySpecialty':['StudyId','Specialty','IsManagingSpecialty']}, ['participant_recruitment_count'], [], {'confirmed_intents':['managing_specialty','participant_recruitment','temporal_analysis']}),
('CP02','CPMS','How many studies have Cancer as a non-managing specialty?', '', {'StudySpecialty':['StudyId','Specialty','IsManagingSpecialty']}, [], [], {'negated_intents':['managing_specialty']}),
('CP03','CPMS','Total recruitment for Cancer MS.', 'Total recruitment for Cancer Managing Specialty', {'StudySpecialty':['StudyId','Specialty','IsManagingSpecialty'],'StudyParticipantActivity':['StudyId','ActivityDate']}, ['participant_recruitment_count'], [], {'ambiguous_intents':['managing_specialty']}),
('CP04','CPMS','How many approved activity records were recorded during 2025/26?', '', {'StudyParticipantActivity':['ActivityUploadStatus','ActivityDate']}, ['approved_participant_activity_records'], [], {'confirmed_intents':['approved_activity']}),
('CP05','CPMS','How many studies were previously suspended?', '', {'StudyStatusHistory':['StudyId','StatusId','StudyStatus','StatusStartDate','StatusEndDate']}, [], [], {'confirmed_intents':['historical_study_status']}),
('CP06','CPMS','How many studies are outside the NIHR Portfolio?', '', {'Study':['Id','IsIncludedInNIHRPortfolio']}, [], [], {'negated_intents':['portfolio_membership']}),
('BP01','BPoR','How many currently recruiting studies have a UK sample size above 100?', '', {'studyBPoR':['ukSampleSize','status','sampleSizeUnit','sampleSizeQualifier']}, [], ['sample_size','recruitment_status'], {'confirmed_intents':['uk_sample_size','recruitment_status']}),
('BP02','BPoR','Compare UK and overall planned sample sizes.', '', {'studyBPoR':['ukSampleSize','plannedSampleSize','sampleSizeUnit','sampleSizeQualifier']}, [], ['sample_size'], {'confirmed_intents':['uk_sample_size','overall_sample_size']}),
('BP03','BPoR','How many studies have a recruitment target above 100?', '', {'studyBPoR':['ukSampleSize','plannedSampleSize']}, [], ['sample_size'], {'ambiguous_intents':['sample_size_scope']}),
('BP04','BPoR','Find studies suitable for a 55-year-old participant.', '', {'studyBPoR':['participantsMinAge','participantsMaxAge','participantsInclusionCriteria','participantsExclusionCriteria']}, [], ['participant_eligibility'], {'confirmed_intents':['participant_eligibility']}),
('BP05','BPoR','List studies recruiting in Wales.', '', {'studyBPoR':['countriesOfRecruitment','status']}, [], ['recruitment_geography','recruitment_status'], {'confirmed_intents':['recruitment_geography']}),
('BP06','BPoR','Find studies about carers.', '', {'studyBPoR':['condition','category','publicTitle','scientificTitle']}, [], ['clinical_classification'], {'ambiguous_intents':['clinical_discovery']}),
]

def rule_ids(obj):
    if isinstance(obj, dict):
        return ({obj['rule_id']} if isinstance(obj.get('rule_id'),str) else set()).union(*(rule_ids(v) for v in obj.values()))
    if isinstance(obj,list): return set().union(*(rule_ids(v) for v in obj))
    return set()

def run_tests():
    root=Path(__file__).resolve().parents[1]
    selectors={db:SemanticContextSelector(root/'data'/'semantic_layers'/name) for db,name in [('CPMS','cpms_semantic_layer.json'),('BPoR','bpor_semantic_layer.json')]}
    identifier=QuestionIntentIdentifier(); results=[]
    for id,db,q,norm,expected_cols,metrics,groups,intents in CASES:
        r={'id':id,'database':db,'question':q,'normalized_question':norm,'gaps':[]}
        try:
            s=selectors[db]; ic=identifier.identify(q,db,norm)
            before=s.get_context(q); after=s.get_context(q,intent_context=ic); ctx=json.loads(after); meta=ctx['selection_metadata']
            cols={t['table']:[c['name'] for c in t['columns']] for t in ctx['tables']}
            def require(label,expected,actual):
                missing=set(expected)-set(actual)
                if missing:r['gaps'].append(f'{label}: missing {sorted(missing)}')
            for t,c in expected_cols.items(): require(t,c,cols.get(t,[]))
            require('metrics',metrics,meta['selected_metrics']); require('groups',groups,meta['candidate_rule_groups'])
            for k,v in intents.items():require(k,v,ic.get(k,[]))
            if id in ('CP02','CP03') and 'managing_specialty' in ic.get('confirmed_intents',[]):r['gaps'].append('Unsafe confirmed managing specialty')
            if id=='CP01' and not any(j['metric']=='participant_recruitment_count' and j['applicability']=='applicable' for j in meta['candidate_join_requirements']):r['gaps'].append('Expected applicable recruitment join')
            if meta['rule_context_complete'] is not False:r['gaps'].append('Unexpected complete context')
            r.update(intent_context=ic,selected_columns=cols,selection_metadata=meta,selected_rule_ids=sorted(rule_ids(ctx)),baseline_characters=len(before),intent_characters=len(after),character_change=len(after)-len(before),selected_context=ctx)
        except Exception as e:r['gaps'].append(f'{type(e).__name__}: {e}')
        r['passed']=not r['gaps'];results.append(r)
        print(f"{id}: {'PASSED' if r['passed'] else 'GAP'} | {q}")
        for gap in r['gaps']:print('  '+gap)
        if 'character_change' in r:print(f"  Context characters: {r['baseline_characters']} -> {r['intent_characters']}")
    passed=sum(r['passed'] for r in results)
    out=root/'data'/'actual_semantic_context_integration_results.json'
    out.write_text(json.dumps({'total':len(results),'passed':passed,'gaps':len(results)-passed,'results':results},indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'Total tests: {len(results)}\nPassed: {passed}\nGaps: {len(results)-passed}\nReport: {out}')
    return passed==len(results)

if __name__=='__main__':raise SystemExit(0 if run_tests() else 1)
