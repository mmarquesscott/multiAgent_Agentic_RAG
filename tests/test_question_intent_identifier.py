from src.utils.question_intent_identifier import QuestionIntentIdentifier

CASES = [
 ('I01','CPMS','What was the total recruitment for Cancer Managing Specialty during the 2025/26 financial year?', '', {'aggregate_count','participant_recruitment','specialty_filter','managing_specialty','temporal_analysis'}, set()),
 ('I02','CPMS','How many approved activity records?', '', {'aggregate_count','approved_activity'}, {'managing_specialty'}),
 ('I03','CPMS','How many studies were previously suspended?', '', {'aggregate_count','historical_study_status'}, set()),
 ('I04','CPMS','List studies included in the NIHR Portfolio', '', {'record_list','portfolio_membership'}, set()),
 ('I05','CPMS','Compare recruitment activity across regions during Q1', '', {'comparative_analysis','participant_recruitment','temporal_analysis'}, set()),
 ('I06','BPoR','How many currently recruiting studies have a UK sample size above 100?', '', {'aggregate_count','recruitment_status','uk_sample_size'}, {'overall_sample_size','recruitment_geography'}),
 ('I07','BPoR','List Phase III clinical trials', '', {'record_list','clinical_phase'}, set()),
 ('I08','BPoR','Find studies suitable for a 55-year-old', '', {'record_list','participant_eligibility'}, set()),
 ('I09','BPoR','List studies recruiting in Scotland and provide the total number of studies', '', {'record_list','aggregate_count','record_list_with_total','recruitment_geography'}, {'uk_sample_size'}),
 ('I10','BPoR','What is the overall planned sample size?', '', {'overall_sample_size'}, {'uk_sample_size'}),
 ('I11','CPMS','How many studies?', '', {'aggregate_count'}, {'managing_specialty','approved_activity'}),
 ('I12','CPMS_RAG','Total recruitment for Cancer MS', 'Total recruitment for Cancer Managing Specialty', {'aggregate_count','participant_recruitment','managing_specialty','specialty_filter'}, set()),
 ('I13','BPoR','Explain this', '', set(), {'aggregate_count','managing_specialty'}),
 ('I14','BPoR','How many studies?', '', {'aggregate_count'}, {'portfolio_membership','approved_activity'}),
]

def run_tests():
    identifier = QuestionIntentIdentifier()
    passed = 0
    for tid, db, q, normalized, required, forbidden in CASES:
        result = identifier.identify(q, db, normalized)
        actual = set(result['candidate_intents'])
        ok = required <= actual and not (forbidden & actual) and result['intent_context_complete'] is False and set(result['intent_evidence']) == actual
        passed += ok
        print(f'{tid}: {"PASSED" if ok else "FAILED"} | {sorted(actual)}')
        if not ok:
            print('Missing:', required-actual, 'Unexpected forbidden:', forbidden & actual)
    print(f'Total tests: {len(CASES)}\nPassed: {passed}\nFailed: {len(CASES)-passed}')
    assert passed == len(CASES)

if __name__ == '__main__':
    run_tests()
