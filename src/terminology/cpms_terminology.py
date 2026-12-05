"""Reference-derived CPMS candidate recognition; no SQL or query expansion."""
import json
import re
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class CPMSTerminology:
    def __init__(self, terminology_path=None):
        self.terminology_path = Path(terminology_path or PROJECT_ROOT / 'data/terminology/cpms_clinical_terminology.json')
        self.load_terminology()

    @staticmethod
    def normalise(text):
        return ' '.join(text.split()).casefold()

    def load_terminology(self):
        data = json.loads(self.terminology_path.read_text(encoding='utf-8'))
        if data['database'] != 'CPMS':
            raise ValueError('Expected CPMS terminology')
        self.specialty_index = defaultdict(list)
        self.subspecialty_index = defaultdict(list)
        parents = {r['reference_id']: r for r in data['specialties']}
        for key, index, kind in [('specialties', self.specialty_index, 'specialty'), ('subspecialties', self.subspecialty_index, 'subspecialty')]:
            seen = set()
            for record in data[key]:
                term = self.normalise(record['canonical_term'])
                rid = record['reference_id']
                if not term or rid in seen or record['semantic_type'] != kind:
                    raise ValueError(f'Invalid {kind} record: {rid}')
                if kind == 'subspecialty' and record['parent_specialty_id'] not in parents:
                    raise ValueError(f'Orphan subspecialty: {rid}')
                seen.add(rid)
                index[term].append(record)
        self.patterns = [(term, re.compile(r'(?<!\w)' + r'\s+'.join(re.escape(t) for t in term.split()) + r'(?!\w)', re.IGNORECASE)) for term in sorted(set(self.specialty_index) | set(self.subspecialty_index), key=lambda t: (-len(t), t))]

    def lookup_specialty(self, term):
        return [dict(r) for r in self.specialty_index.get(self.normalise(term), [])]

    def lookup_subspecialty(self, term):
        return [dict(r) for r in self.subspecialty_index.get(self.normalise(term), [])]

    @staticmethod
    def detect_negation(question, start):
        match = re.search(r'\b(?:non[-\s]*|without\s+|no\s+|not\s+|absence of\s+|free from\s+|excluding\s+)$', question[:start], re.I)
        return {'negated': bool(match), 'negation_expression': match.group().strip() if match else None}

    def identify_terms(self, question, protected_entities=None):
        """Return all reference candidates at selected spans in original text."""
        protected_entities = protected_entities or []
        hits = []
        for term, pattern in self.patterns:
            for match in pattern.finditer(question):
                if self.normalise(match.group()) == term:
                    hits.append((match.start(), match.end(), term))
        occupied = []
        results = []
        for start, end, term in sorted(hits, key=lambda h: (-(h[1]-h[0]), h[0], h[2])):
            if any(start < b and end > a for a,b in occupied):
                continue
            occupied.append((start,end))
            specialties = self.lookup_specialty(term)
            subspecialties = self.lookup_subspecialty(term)
            records = specialties + subspecialties
            protected = any(start < e['end'] and end > e['start'] for e in protected_entities)
            for record in records:
                results.append({**record, 'reference_source': record['source'], 'source': 'CPMS', 'matched_term': term, 'original': question[start:end], 'start': start, 'end': end, 'match_type': 'exact', 'protected': protected, 'ambiguous': len(records)>1, 'cross_level_ambiguity': bool(specialties and subspecialties), **self.detect_negation(question,start), 'requires_contextual_validation': True, 'allow_parent_expansion': False})
        return sorted(results, key=lambda r: (r['start'], r['end'], r['semantic_type'], r['reference_id']))
