"""Safety-oriented baseline tests; failures identify gaps, not installation errors."""
from src.utils.question_intent_identifier import QuestionIntentIdentifier

# id, database, original, normalized, required candidates, unsafe candidates
CASES = [
    ('R01','CPMS','Count activity records, including unapproved records.','',set(),{'approved_activity'}),
    ('R02','CPMS','Count studies where Cancer is not the managing specialty.','',{'specialty_filter'},{'managing_specialty'}),
    ('R03','CPMS','How many currently suspended studies?','',{'aggregate_count'},{'historical_study_status'}),
    ('R04','CPMS','How many studies were previously suspended?','',{'aggregate_count','historical_study_status'},set()),
    ('R05','BPoR','How many studies have a UK sample size above 100?','',{'aggregate_count','uk_sample_size'},{'recruitment_geography','overall_sample_size'}),
    ('R06','BPoR','Find studies about carers.','',{'record_list'},{'participant_eligibility'}),
    ('R07','BPoR','How many studies have a recruitment target above 100?','',{'aggregate_count'},{'uk_sample_size','overall_sample_size'}),
    ('R08','BPoR','List studies that are not recruiting.','',{'record_list','recruitment_status'},set()),
    ('R09','CPMS','How many approved and rejected activity records?','',{'aggregate_count'},{'approved_activity'}),
    ('R10','CPMS','How many activity records, not just approved activity records?','',{'aggregate_count'},{'approved_activity'}),
    ('R11','CPMS','How many studies outside the NIHR Portfolio?','',{'aggregate_count','portfolio_membership'},set()),
    ('R12','CPMS','How many studies with Cancer as a non-managing specialty?','',{'aggregate_count','specialty_filter'},{'managing_specialty'}),
    ('R13','CPMS','How many studies where Cancer is not the managing specialty?','How many studies with Cancer Managing Specialty?',{'aggregate_count','specialty_filter'},{'managing_specialty'}),
    ('R14','BPoR','Compare UK sample size and overall planned sample size.','',{'comparative_analysis','uk_sample_size','overall_sample_size'},set()),
    ('R15','BPoR','List studies recruiting in Wales.','',{'record_list','recruitment_geography'},{'uk_sample_size'}),
    ('R16','CPMS','How many studies with MS?','',{'aggregate_count'},{'managing_specialty'}),
]


def run_tests():
    identifier = QuestionIntentIdentifier()
    passed = 0
    for tid, db, question, normalized, required, unsafe in CASES:
        result = identifier.identify(question, db, normalized)
        actual = set(result['candidate_intents'])
        missing = required - actual
        unexpected = unsafe & actual
        ok = not missing and not unexpected and result['intent_context_complete'] is False
        passed += int(ok)
        print(f"\n{tid}: {'PASSED' if ok else 'GAP'} | {question}")
        print('Candidates:', sorted(actual))
        if normalized:
            print('Normalized:', normalized)
        if missing:
            print('Missing:', sorted(missing))
        if unexpected:
            print('Unsafe for positive rule activation:', sorted(unexpected))
            for intent in sorted(unexpected):
                print('Evidence:', result['intent_evidence'].get(intent))
        if result['intent_context_complete'] is not False:
            print('Unexpected completeness claim')
    print(f'\nTotal tests: {len(CASES)}\nPassed: {passed}\nGaps: {len(CASES)-passed}')
    # Baseline diagnostic: report all gaps without stopping execution.
    return len(CASES)-passed


if __name__ == '__main__':
    run_tests()
