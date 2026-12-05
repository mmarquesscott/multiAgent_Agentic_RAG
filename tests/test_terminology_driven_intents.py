import unittest
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.terminology.cpms_terminology import CPMSTerminology

class TestTerminologyDrivenIntents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = CPMSTerminology()
        cls.i = QuestionIntentIdentifier()

    def identify(self, q, **kwargs):
        return self.i.identify(q, 'CPMS', cpms_terminology_matches=self.t.identify_terms(q), **kwargs)

    def test_reference_vocabulary(self):
        for term in sorted(set(self.t.specialty_index) | set(self.t.subspecialty_index)):
            q = f'How many {term} studies?'
            with self.subTest(term=term):
                r = self.identify(q)
                self.assertIn('specialty_filter', r['candidate_intents'])
                self.assertNotIn('managing_specialty', r['confirmed_intents'])
                self.assertIsNone(r['specialty_assignment_context']['required_filter'])

    def test_scope(self):
        for term in ('Cancer', 'Diabetes', 'Breast Cancer', 'Tuberculosis', 'Renal'):
            for suffix, scope, value in [(' studies?', 'unrestricted', None), (' managing specialty studies?', 'managing_only', 1), (' non-managing specialty studies?', 'non_managing_only', 0)]:
                with self.subTest(term=term, scope=scope):
                    r = self.identify('How many '+term+suffix)['specialty_assignment_context']
                    self.assertEqual(r['scope'], scope)
                    self.assertEqual(r['required_filter']['value'] if r['required_filter'] else None, value)

    def test_no_evidence(self):
        r = self.i.identify('How many Cancer studies?', 'CPMS')
        self.assertNotIn('specialty_filter', r['candidate_intents'])
        self.assertEqual(r['specialty_assignment_context']['scope'], 'unresolved')

    def test_protected_negated(self):
        q = 'How many Cancer studies?'
        for flag in ('protected','negated'):
            matches = self.t.identify_terms(q)
            for m in matches: m[flag] = True
            r = self.i.identify(q, 'CPMS', cpms_terminology_matches=matches)
            self.assertNotIn('specialty_filter', r['candidate_intents'])

    def test_rewrite_conflict(self):
        r = self.identify('How many Cancer studies?', normalized_question='How many Cancer managing specialty studies?')
        self.assertEqual(r['specialty_assignment_context']['scope'], 'unresolved')

    def test_bpor_isolation(self):
        q = 'How many Cancer studies?'
        self.assertEqual(self.i.identify(q,'BPoR'), self.i.identify(q,'BPoR',cpms_terminology_matches=self.t.identify_terms(q)))

if __name__ == '__main__': unittest.main(verbosity=2)
