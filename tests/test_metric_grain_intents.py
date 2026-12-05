from src.utils.question_intent_identifier import QuestionIntentIdentifier

A='activity_record_count'; S='unique_study_count_with_activity'; T='unique_site_count_with_activity'; H='historical_status_record_count'; U='historical_unique_study_count'; R='historical_recruiting_study_count'; C='current_study_status'
CASES=[
('How many participant activity records were recorded?', {A}),
('What was the total recruitment during 2025/26?', {A}),
('How many studies recorded recruitment activity?', {S}),
('How many sites recorded recruitment activity?', {T}),
('How many distinct studies have approved activity records?', {S}),
('How many sites recorded approved recruitment activity?', {T}),
('How many approved activity records were recorded?', {A}),
('How many studies have activity records, regardless of approval status?', {S}),
('How many distinct studies with activity and total activity records were recorded?', {S,A}),
('How many sites and studies recorded recruitment activity?', {S,T}),
('How many studies are currently recruiting?', {C}),
('How many studies were recruiting during 2025/26?', {U,R}),
('How many historical status records exist?', {H}),
('How many distinct studies have historical status records?', {U}),
('How many activity records have missing site names?', {A}),
]
def main():
    identifier=QuestionIntentIdentifier(); passed=0
    for i,(q,expected) in enumerate(CASES,1):
        result=identifier.identify(q,'CPMS_RAG'); actual=set(result['confirmed_intents']) & identifier.GRAINS
        ok=actual==expected
        if i in (5,6,7): ok=ok and 'approved_activity' in result['confirmed_intents']
        passed+=ok
        print(f'GI{i:02}: {"PASSED" if ok else "GAP"} | {q} | expected={sorted(expected)} actual={sorted(actual)}')
    print(f'Total tests: {len(CASES)}\nPassed: {passed}\nGaps: {len(CASES)-passed}')
    return passed==len(CASES)
if __name__=='__main__':
    raise SystemExit(0 if main() else 1)
