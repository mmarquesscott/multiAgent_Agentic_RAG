import unittest
from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY
from src.retrieval.semantic_query_expander import SemanticQueryExpander

class TestCPMSNormalisation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enabled = SemanticQueryExpander(DOMAIN_TERMINOLOGY)
        cls.disabled = SemanticQueryExpander(DOMAIN_TERMINOLOGY, enable_cpms_terminology=False)

    def test_cancer(self):
        r = self.enabled.expand('How many Cancer studies?')
        self.assertEqual({(m['semantic_type'], m['reference_id']) for m in r['cpms_terminology_matches']}, {('specialty',3),('subspecialty',33)})

    def test_breast_cancer(self):
        r = self.enabled.expand('How many Breast Cancer studies?')
        self.assertEqual([m['reference_id'] for m in r['cpms_terminology_matches']], [32])

    def test_tuberculosis(self):
        r = self.enabled.expand('How many Tuberculosis studies?')
        self.assertEqual({m['parent_specialty_id'] for m in r['cpms_terminology_matches']}, {16,28})

    def test_protection(self):
        for q in ['Find "Cancer Research Programme"', 'Studies at Cancer NHS Trust']:
            with self.subTest(q=q):
                matches = self.enabled.expand(q)['cpms_terminology_matches']
                self.assertTrue(matches)
                self.assertTrue(all(m['protected'] for m in matches))

    def test_negation(self):
        matches = self.enabled.expand('Studies without Cancer')['cpms_terminology_matches']
        self.assertTrue(matches)
        self.assertTrue(all(m['negated'] for m in matches))

    def test_offsets(self):
        q = '  How many Breast   Cancer studies?'
        for m in self.enabled.expand(q)['cpms_terminology_matches']:
            self.assertEqual(q[m['start']:m['end']], 'Breast   Cancer')
        self.assertTrue(self.enabled.expand(q)['cpms_terminology_matches'])

    def test_existing_output_unchanged(self):
        for q in ['Find recruiting studies for type 2 diabetes', 'How many Cancer studies?', 'How many Breast Cancer studies?', 'What is the role of NIHR RDN?', 'Find "Cancer Research Programme"', 'Studies without Cancer', 'How many Tuberculosis studies?']:
            with self.subTest(q=q):
                a,b = self.enabled.expand(q),self.disabled.expand(q)
                self.assertEqual(b.pop('cpms_terminology_matches'), [])
                a.pop('cpms_terminology_matches')
                self.assertEqual(a,b)

    def test_bpor_recognition(self):
        r = self.enabled.expand('Find recruiting studies for type 2 diabetes')
        self.assertTrue(any(m['matched_term']=='type 2 diabetes' and m['semantic_type']=='clinical_condition' for m in r['bpor_terminology_matches']))

    def test_disable_bpor(self):
        n = SemanticQueryExpander(DOMAIN_TERMINOLOGY, enable_bpor_terminology=False)
        r = n.expand('How many Cancer studies?')
        self.assertEqual(r['bpor_terminology_matches'], [])
        self.assertTrue(r['cpms_terminology_matches'])

if __name__ == '__main__':
    unittest.main(verbosity=2)
