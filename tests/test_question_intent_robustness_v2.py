from src.utils.question_intent_identifier import QuestionIntentIdentifier

# Expected confirmed, negated, ambiguous, conflicting and forbidden confirmed intents.
CASES = [
('R01','CPMS','Count activity records, including unapproved records.','',{'aggregate_count'},{'approved_activity'},set(),set(),{'approved_activity'}),
('R02','CPMS','Count studies where Cancer is not the managing specialty.','',{'aggregate_count','specialty_filter'},{'managing_specialty'},set(),set(),{'managing_specialty'}),
('R03','CPMS','How many currently suspended studies?','',{'aggregate_count'},set(),set(),set(),{'historical_study_status'}),
('R04','CPMS','How many studies were previously suspended?','',{'aggregate_count','historical_study_status'},set(),set(),set(),set()),
('R05','BPoR','How many studies have a UK sample size above 100?','',{'aggregate_count','uk_sample_size'},set(),set(),set(),{'recruitment_geography','overall_sample_size'}),
('R06','BPoR','Find studies about carers.','',{'record_list'},set(),{'clinical_discovery'},set(),{'participant_eligibility'}),
('R07','BPoR','How many studies have a recruitment target above 100?','',{'aggregate_count'},set(),{'sample_size_scope'},set(),{'uk_sample_size','overall_sample_size'}),
('R08','BPoR','List studies that are not recruiting.','',{'record_list'},{'recruitment_status'},set(),set(),{'recruitment_status'}),
('R09','CPMS','How many approved and rejected activity records?','',{'aggregate_count'},{'approved_activity'},set(),set(),{'approved_activity'}),
('R10','CPMS','How many activity records, not just approved activity records?','',{'aggregate_count'},{'approved_activity'},set(),set(),{'approved_activity'}),
('R11','CPMS','How many studies outside the NIHR Portfolio?','',{'aggregate_count'},{'portfolio_membership'},set(),set(),{'portfolio_membership'}),
('R12','CPMS','How many studies with Cancer as a non-managing specialty?','',{'aggregate_count','specialty_filter'},{'managing_specialty'},set(),set(),{'managing_specialty'}),
('R13','CPMS','How many studies where Cancer is not the managing specialty?','How many studies with Cancer Managing Specialty?',{'aggregate_count','specialty_filter'},{'managing_specialty'},set(),{'managing_specialty'},{'managing_specialty'}),
('R14','BPoR','Compare UK sample size and overall planned sample size.','',{'comparative_analysis','uk_sample_size','overall_sample_size'},set(),set(),set(),set()),
('R15','BPoR','List studies recruiting in Wales.','',{'record_list','recruitment_geography'},set(),set(),set(),{'uk_sample_size'}),
('R16','CPMS','How many studies with MS?','',{'aggregate_count'},set(),{'ambiguous_abbreviation'},set(),{'managing_specialty'}),
('R17','CPMS','Total recruitment for Cancer MS','Total recruitment for Cancer Managing Specialty',{'aggregate_count','participant_recruitment'},set(),{'managing_specialty','ambiguous_abbreviation'},set(),{'managing_specialty'}),
('R18','CPMS','How many approved activity records or rejected records?','',{'aggregate_count'},set(),{'approved_activity'},set(),{'approved_activity'}),
('R19','CPMS','How many approved activity records?','',{'aggregate_count','approved_activity'},set(),set(),set(),set()),
('R20','CPMS','Total recruitment for Cancer Managing Specialty','',{'aggregate_count','managing_specialty','specialty_filter','participant_recruitment'},set(),set(),set(),set()),
]

def run_tests():
    identifier = QuestionIntentIdentifier()
    passed = 0
    for tid, db, q, norm, yes, neg, amb, conflict, forbidden in CASES:
        r = identifier.identify(q, db, norm)
        c, n, a, f = (set(r[k]) for k in ('confirmed_intents','negated_intents','ambiguous_intents','conflicting_intents'))
        candidates = set(r['candidate_intents'])
        ok = (yes <= c and neg <= n and amb <= a and conflict <= f and not forbidden & c and not c & (n|a|f) and c|n|a|f == candidates and set(r['intent_evidence']) == candidates and r['intent_context_complete'] is False)
        passed += ok
        print(f'{tid}: {"PASSED" if ok else "FAILED"} | {q}')
        print('Confirmed:', sorted(c), '| Negated:', sorted(n), '| Ambiguous:', sorted(a), '| Conflicting:', sorted(f))
    print(f'Total tests: {len(CASES)}\nPassed: {passed}\nFailed: {len(CASES)-passed}')
    assert passed == len(CASES)

if __name__ == '__main__':
    run_tests()
