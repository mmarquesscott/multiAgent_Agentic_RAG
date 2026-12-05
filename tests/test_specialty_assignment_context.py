from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.terminology.cpms_terminology import CPMSTerminology

CASES = [('SF01', 'How many Cancer studies?', '', 'unrestricted'), ('SF02', 'How many Cancer studies?', '', 'unrestricted'), ('SF03', 'How many Cancer studies?', '', 'unrestricted'), ('SF04', 'How many Diabetes studies?', '', 'unrestricted'), ('SF05', 'How many Diabetes studies?', '', 'unrestricted'), ('SF06', 'How many Diabetes studies?', '', 'unrestricted'), ('SF07', 'How many Cancer Managing Specialty studies?', '', 'managing_only'), ('SF08', 'How many Cancer Managing Specialty studies?', '', 'managing_only'), ('SF09', 'How many Cancer non-managing specialty studies?', '', 'non_managing_only'), ('SF10', 'How many Cancer non-managing specialty studies?', '', 'non_managing_only'), ('SF11', 'What was the total recruitment for Cancer?', '', 'unrestricted'), ('SF12', 'What was the total recruitment for Cancer?', '', 'unrestricted'), ('SF13', 'What was the total recruitment for Diabetes?', '', 'unrestricted'), ('SF14', 'Total recruitment for Cancer MS.', '', 'unresolved'), ('SF15', 'How many Cancer studies regardless of managing specialty?', '', 'unrestricted'), ('SF16', 'How many distinct studies recorded recruitment activity for Cancer Managing Specialty?', '', 'managing_only'), ('SF17', 'How many sites recorded recruitment activity for Cancer Managing Specialty?', '', 'managing_only'), ('SF18', 'How many approved activity records for Cancer Managing Specialty?', '', 'managing_only'), ('SF19', 'How many Cancer non-managing specialty studies?', 'How many Cancer Managing Specialty studies?', 'unresolved'), ('SF20', 'How many Diabetes Managing Specialty studies?', '', 'managing_only'), ('SF21', 'How many Cancer non-managing specialty studies?', '', 'non_managing_only'), ('SF22', 'How many Cancer studies regardless of managing specialty?', '', 'unrestricted'), ('EX01', 'How many Cancer studies with both managing and non-managing specialties?', '', 'unrestricted'), ('EX02', 'How many Cancer studies?', 'How many Cancer Managing Specialty studies?', 'unresolved'), ('EX03', 'How many Cancer studies with primary specialty?', '', 'unresolved'), ('EX04', 'How many Cancer studies or Diabetes Managing Specialty studies?', '', 'unresolved'), ('EX05', 'How many activity records?', '', 'unresolved')]

def main():
    identifier = QuestionIntentIdentifier()
    terminology = CPMSTerminology()
    passed = 0
    for cid, q, normalized, expected in CASES:
        result = identifier.identify(q, 'CPMS', normalized_question=normalized,
                                     cpms_terminology_matches=terminology.identify_terms(q))
        ctx = result['specialty_assignment_context']
        value = {'managing_only': 1, 'non_managing_only': 0}.get(expected)
        expected_filter = None if value is None else dict(table='StudySpecialty', column='IsManagingSpecialty', operator='=', value=value)
        ok = (ctx['scope'] == expected and ctx['resolved'] == (expected != 'unresolved') and ctx['required_filter'] == expected_filter and ctx['prohibit_assignment_filter'] is (True if expected == 'unrestricted' else None if expected == 'unresolved' else False) and result['intent_context_complete'] is False)
        passed += ok
        print(f"{cid}: {'PASSED' if ok else 'GAP'} | expected={expected} actual={ctx['scope']}")
    ok = 'specialty_assignment_context' not in identifier.identify('How many Cancer studies?', 'BPoR')
    passed += ok
    print(f"BP01: {'PASSED' if ok else 'GAP'} | BPoR isolation")
    total = len(CASES)+1
    print(f'Total tests: {total}\nPassed: {passed}\nGaps: {total-passed}')
    return passed == total

if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
