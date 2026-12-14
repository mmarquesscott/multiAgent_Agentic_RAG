"""Independent selector tests using minimal synthetic semantic layers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from src.utils.semantic_context_selector import SemanticContextSelector
from src.utils.question_intent_identifier import QuestionIntentIdentifier


def table(name, columns, metrics=()):
    return {'table': name, 'columns': [{'name': c} for c in columns], 'metrics': list(metrics)}


def run_tests():
    join = {'from_table':'StudyParticipantActivity','from_column':'StudyId','to_table':'StudySpecialty','to_column':'StudyId','required_columns':['StudySpecialty.Specialty'],'applies_when':{'any_intent':['specialty_filter','managing_specialty']}}
    metric = {'name':'participant_recruitment_count','semantic_aliases':['total recruitment'],'required_columns':['StudyId','ActivityDate'],'join_requirements':[join],'validation_rules':[{'rule_id':'R1','table':'StudySpecialty','column':'IsManagingSpecialty','applies_when':{'intent':'managing_specialty'}}]}
    cpms = {'database':'CPMS_RAG','tables':[table('StudyParticipantActivity',['StudyId','ActivityDate','ActivityUploadStatus'],[metric,{'name':'approved_participant_activity_records'}]),table('StudySpecialty',['StudyId','Specialty','IsManagingSpecialty']),table('Study',['Id','IsIncludedInNIHRPortfolio']),table('StudyStatusHistory',['StudyId','StatusId','StudyStatus','StatusStartDate','StatusEndDate'])]}
    groups = ['sample_size','recruitment_status','recruitment_geography','clinical_classification','clinical_phase','participant_eligibility','study_identification']
    bpor = {'database':'BPoR','tables':[table('studyBPoR',['idtrial','ukSampleSize','plannedSampleSize','sampleSizeUnit','sampleSizeQualifier','status','countriesOfRecruitment','condition','category','publicTitle','scientificTitle','phase','participantsMinAge','participantsMaxAge'])], 'validation_rules':{g:{'rules':[{'rule_id':g}]} for g in groups}}
    with TemporaryDirectory() as d:
        paths = [Path(d)/f'{i}.json' for i in range(2)]
        for path, layer in zip(paths,[cpms,bpor]): path.write_text(json.dumps(layer),encoding='utf-8')
        c,b = [SemanticContextSelector(p) for p in paths]
        identifier = QuestionIntentIdentifier()
        def get(selector,q,db,normalized=''):
            return json.loads(selector.get_context(q,intent_context=identifier.identify(q,db,normalized)))
        def cols(r,t): return {x['name'] for a in r['tables'] if a['table']==t for x in a['columns']}
        def meta(r): return r['selection_metadata']
        def joins(r): return meta(r)['candidate_join_requirements']
        def rg(r): return set(meta(r)['candidate_rule_groups'])
        tests = []
        def check(name,fn):
            try: ok=bool(fn())
            except Exception as exc: ok=False; print(type(exc).__name__,str(exc))
            tests.append(ok); print(f'{name}: {"PASSED" if ok else "FAILED"}')
        r=get(c,'Total recruitment for Cancer Managing Specialty','CPMS')
        check('S01 positive join',lambda: joins(r)[0]['applicability']=='applicable')
        check('S02 cross-table columns',lambda: {'StudyId','Specialty','IsManagingSpecialty'}<=cols(r,'StudySpecialty'))
        r=get(c,'Count studies where Cancer is not the managing specialty','CPMS')
        check('S03 negated concept retained',lambda: 'IsManagingSpecialty' in cols(r,'StudySpecialty'))
        r=get(c,'Total recruitment for Cancer MS','CPMS','Total recruitment for Cancer Managing Specialty')
        check('S04 ambiguous concept retained',lambda: 'IsManagingSpecialty' in cols(r,'StudySpecialty'))
        check(
            'S05 ambiguous specialty retains candidate join',
            lambda: (
                bool(joins(r))
                and joins(r)[0]['applicability'] == 'unknown'
            )
        )
        r=get(c,'How many approved activity records?','CPMS')
        check('S06 approved metric',lambda: 'approved_participant_activity_records' in meta(r)['selected_metrics'])
        r=get(c,'How many studies outside the NIHR Portfolio?','CPMS')
        check('S07 negated portfolio column',lambda: 'IsIncludedInNIHRPortfolio' in cols(r,'Study'))
        r=get(c,'How many studies were previously suspended?','CPMS')
        check('S08 historical dates',lambda: {'StatusStartDate','StatusEndDate'}<=cols(r,'StudyStatusHistory'))
        r=get(b,'How many currently recruiting studies have a UK sample size above 100?','BPoR')
        check('S09 sample and status columns',lambda: {'ukSampleSize','status'}<=cols(r,'studyBPoR'))
        check('S10 sample and status groups',lambda: {'sample_size','recruitment_status'}<=rg(r))
        r=get(b,'How many studies have a recruitment target above 100?','BPoR')
        check('S11 ambiguous scope columns',lambda: {'ukSampleSize','plannedSampleSize'}<=cols(r,'studyBPoR'))
        r=get(b,'Find studies about carers','BPoR')
        check('S12 clinical discovery group',lambda: 'clinical_classification' in rg(r))
        check('S13 clinical columns',lambda: {'condition','category'}<=cols(r,'studyBPoR'))
        r=json.loads(c.get_context('Total recruitment'))
        check('S14 legacy join unknown',lambda: joins(r)[0]['applicability']=='unknown')
        check('S15 incomplete rule context',lambda: meta(r)['rule_context_complete'] is False)
        check('S16 negated join condition',lambda: c.is_applicable({'applies_when':{'intent':'managing_specialty'}},{'negated_intents':['managing_specialty']}) is False)
        check('S17 conflicting join condition',lambda: c.is_applicable({'applies_when':{'intent':'managing_specialty'}},{'confirmed_intents':['managing_specialty'],'conflicting_intents':['managing_specialty']}) is None)
        check('S18 missing intent unknown',lambda: c.is_applicable(join,{'confirmed_intents':['aggregate_count']}) is None)
        def mismatch():
            try: c.get_context('test',intent_context={'database':'BPoR'})
            except ValueError: return True
            return False
        check('S19 database mismatch',mismatch)
        check('S20 grouped adapter metadata',lambda: meta(get(b,'List studies','BPoR'))['grouped_validation_pending_adapter'] is False)
    print(f'Total tests: {len(tests)}\nPassed: {sum(tests)}\nFailed: {len(tests)-sum(tests)}')
    return all(tests)

if __name__=='__main__':
    raise SystemExit(0 if run_tests() else 1)
