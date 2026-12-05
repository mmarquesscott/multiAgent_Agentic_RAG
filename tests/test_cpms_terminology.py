"""Run with python -m tests.test_cpms_terminology from project root."""
import json
import unittest
from pathlib import Path
from src.terminology.cpms_terminology import CPMSTerminology

class TestCPMSTerminology(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = CPMSTerminology()
        cls.data = json.loads(cls.matcher.terminology_path.read_text(encoding='utf-8'))

    def test_reference_lookup(self):
        for key, lookup in [('specialties', self.matcher.lookup_specialty), ('subspecialties', self.matcher.lookup_subspecialty)]:
            for r in self.data[key]:
                with self.subTest(kind=key, id=r['reference_id']):
                    self.assertIn(r, lookup(r['canonical_term']))
        self.assertEqual(sum(map(len,self.matcher.specialty_index.values())),36)
        self.assertEqual(sum(map(len,self.matcher.subspecialty_index.values())),375)

    def test_all_reference_mentions(self):
        for r in self.data['specialties'] + self.data['subspecialties']:
            with self.subTest(kind=r['semantic_type'], id=r['reference_id']):
                matches = self.matcher.identify_terms(r['canonical_term'])
                self.assertTrue(any(m['reference_id']==r['reference_id'] and m['semantic_type']==r['semantic_type'] for m in matches))

    def test_ambiguity(self):
        for term, refs in self.data['term_index'].items():
            with self.subTest(term=term):
                matches = self.matcher.identify_terms(term)
                self.assertEqual({(m['semantic_type'],m['reference_id']) for m in matches}, {(r['semantic_type'],r['reference_id']) for r in refs})
                self.assertTrue(all(m['ambiguous']==(len(refs)>1) for m in matches))

    def test_original_offsets(self):
        q = '  Find BREAST   CANCER studies.'
        matches = self.matcher.identify_terms(q)
        self.assertTrue(matches)
        for m in matches:
            self.assertEqual(q[m['start']:m['end']], 'BREAST   CANCER')
            self.assertFalse(m['allow_parent_expansion'])

    def test_negation(self):
        matches = self.matcher.identify_terms('Studies without Cancer')
        self.assertTrue(matches)
        self.assertTrue(all(m['negated'] for m in matches))

    def test_protection(self):
        q = 'Find "Cancer Research Programme"'
        matches = self.matcher.identify_terms(q,[{'start':5,'end':len(q)}])
        self.assertTrue(matches)
        self.assertTrue(all(m['protected'] for m in matches))

    def test_negative_control(self):
        self.assertEqual(self.matcher.identify_terms('What is the weather tomorrow?'), [])
        self.assertEqual(self.matcher.identify_terms('cancerous'), [])

if __name__ == '__main__':
    unittest.main(verbosity=2)
