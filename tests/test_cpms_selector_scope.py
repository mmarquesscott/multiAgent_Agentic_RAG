import json
import unittest
from pathlib import Path
from src.utils.semantic_context_selector import SemanticContextSelector
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.terminology.cpms_terminology import CPMSTerminology

ROOT = Path(__file__).resolve().parents[1]

class TestCPMSSelectorScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selector = SemanticContextSelector(ROOT / 'data/semantic_layers/cpms_semantic_layer.json')
        cls.bpor = SemanticContextSelector(ROOT / 'data/semantic_layers/bpor_semantic_layer.json')
        cls.matcher = CPMSTerminology()
        cls.identifier = QuestionIntentIdentifier()

    def context(self, q, sql='', matches=None):
        matches = self.matcher.identify_terms(q) if matches is None else matches
        intent = self.identifier.identify(q, 'CPMS', cpms_terminology_matches=matches)
        return json.loads(self.selector.get_context(q, sql_query=sql, intent_context=intent, cpms_terminology_matches=matches))

    def test_scopes(self):
        for term in ('Cancer', 'Diabetes', 'Renal'):
            for suffix, scope, value in [(' studies?', 'unrestricted', None), (' managing specialty studies?', 'managing_only', 1), (' non-managing specialty studies?', 'non_managing_only', 0)]:
                with self.subTest(term=term, scope=scope):
                    c = self.context('How many '+term+suffix)
                    a = c['specialty_assignment_context']
                    self.assertEqual(a['scope'], scope)
                    self.assertEqual(a['required_filter']['value'] if a['required_filter'] else None, value)
                    self.assertEqual(a['prohibit_assignment_filter'], scope == 'unrestricted')
                    t = next(t for t in c['tables'] if t['table']=='StudySpecialty')
                    self.assertIn('IsManagingSpecialty', [x['name'] for x in t['columns']])

    def test_subspecialty(self):
        c = self.context('How many Breast Cancer studies?')
        self.assertIn('StudySubSpecialty', [t['table'] for t in c['tables']])
        self.assertIn('StudySpecialty', [t['table'] for t in c['tables']])
        self.assertTrue(all(not m['allow_parent_expansion'] for m in c['cpms_terminology_matches']))

    def test_post_sql_does_not_change_scope(self):
        q = 'How many Cancer studies?'
        self.assertEqual(self.context(q)['specialty_assignment_context'], self.context(q, 'SELECT COUNT(*) FROM StudySpecialty WHERE IsManagingSpecialty=1')['specialty_assignment_context'])

    def test_unresolved(self):
        a = self.context('Total recruitment for Cancer MS')['specialty_assignment_context']
        self.assertEqual(a['scope'], 'unresolved')
        self.assertIsNone(a['required_filter'])

    def test_missing_evidence(self):
        c = self.context('How many Cancer studies?', matches=[])
        self.assertNotIn('cpms_terminology_matches', c)
        self.assertNotIn('specialty_assignment_context', c)

    def test_bpor_isolation(self):
        q = 'How many Cancer studies?'
        self.assertEqual(self.bpor.get_context(q), self.bpor.get_context(q, cpms_terminology_matches=self.matcher.identify_terms(q)))

if __name__ == '__main__':
    unittest.main(verbosity=2)
