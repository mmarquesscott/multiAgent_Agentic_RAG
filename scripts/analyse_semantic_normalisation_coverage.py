import json
import csv
import re
from pathlib import Path
from collections import Counter
from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY
from src.retrieval.semantic_query_expander import SemanticQueryExpander

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'data/evaluation_questions.json'
OUTPUT = ROOT / 'data/evaluation/semantic_retrieval'

def main():
    questions = json.loads(INPUT.read_text(encoding='utf-8'))
    if isinstance(questions, dict):
        questions = questions['questions']
    if len(questions) != 59 or len({q['question_id'] for q in questions}) != 59:
        raise ValueError('Expected 59 unique questions')
    expander = SemanticQueryExpander(DOMAIN_TERMINOLOGY, enable_bpor_terminology=False)
    rows = []
    for q in questions:
        original = q['question']
        result = expander.expand(original)
        rows.append({'question_id': q['question_id'], 'question_type': q['question_type'],
                     'original_query': original, 'expanded_query': result['expanded_query'],
                     'query_changed': original != result['expanded_query'],
                     'canonical_concepts': result['canonical_concepts'],
                     'ambiguous_terms': result['ambiguous_terms'],
                     'acronym_definition_candidate': bool(re.search(r'\b(?:stand for|acronym for)\b', original, re.I)),
                     'normalisation_result': result})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'normalisation_coverage.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    fields = [k for k in rows[0] if k != 'normalisation_result']
    with (OUTPUT / 'normalisation_coverage.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row[k], list) else row[k] for k in fields})
    print('Terminology entries:', len(DOMAIN_TERMINOLOGY))
    print('BPoR terminology enabled: False')
    for category in ['OVERALL', *sorted({r['question_type'] for r in rows})]:
        group = [r for r in rows if category == 'OVERALL' or r['question_type'] == category]
        n = len(group)
        print(f"{category}: total={n}, changed={sum(r['query_changed'] for r in group)}, unchanged={sum(not r['query_changed'] for r in group)}, concepts={sum(bool(r['canonical_concepts']) for r in group)}, ambiguity={sum(bool(r['ambiguous_terms']) for r in group)}, acronym_definition_candidates={sum(r['acronym_definition_candidate'] for r in group)}")
    print('\n=== CHANGED QUESTIONS ===')
    for r in rows:
        if r['query_changed']:
            print(r['question_id'], r['original_query'], '\n  ->', r['expanded_query'])
    print('\nOutput:', OUTPUT)

if __name__ == '__main__':
    main()
