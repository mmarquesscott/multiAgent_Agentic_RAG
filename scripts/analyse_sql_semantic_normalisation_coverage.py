import csv
import json
from collections import Counter
from pathlib import Path

from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY
from src.retrieval.semantic_query_expander import SemanticQueryExpander

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'data/evaluation/sql_ablation_benchmark_bpor_routing_final.json'
OUTPUT = ROOT / 'data/evaluation/sql_semantic_normalisation'
CONFIGS = {'S0': (False, False), 'S1': (True, False),
           'S2': (False, True), 'S3': (True, True)}


def main():
    benchmark = json.loads(INPUT.read_text(encoding='utf-8-sig'))
    questions = []
    for database, domain in benchmark['domains'].items():
        for q in domain['questions']:
            questions.append(dict(q, database=database.upper()))
    counts = Counter(q['database'] for q in questions)
    print('=== BENCHMARK VALIDATION ===')
    print('Total questions:', len(questions))
    print('Questions per database:', dict(counts))
    if counts != {'CPMS': 30, 'BPOR': 30}:
        raise ValueError('Expected 30 questions per database')
    if len({q['id'] for q in questions}) != 60:
        raise ValueError('Expected 60 unique question IDs')
    rows = []
    for config, (curated, derived) in CONFIGS.items():
        for database in ('CPMS', 'BPOR'):
            expander = SemanticQueryExpander(
                terminology=DOMAIN_TERMINOLOGY if curated else [],
                enable_bpor_terminology=derived and database == 'BPOR',
                enable_cpms_terminology=derived and database == 'CPMS')
            group = []
            for q in questions:
                if q['database'] != database:
                    continue
                original = q['question']
                r = expander.expand(original)
                expanded = r['expanded_query']
                canonical = r['canonical_concepts']
                ambiguous = r['ambiguous_terms']
                cpms = r['cpms_terminology_matches']
                bpor = r['bpor_terminology_matches']
                if not curated and (expanded != original or canonical or ambiguous):
                    raise ValueError(f'Curated isolation failed: {config} {q["id"]}')
                if (not derived and (cpms or bpor)) or (database == 'CPMS' and bpor) or (database == 'BPOR' and cpms):
                    raise ValueError(f'Database terminology isolation failed: {config} {q["id"]}')
                row = dict(configuration=config, database=database,
                           question_id=q['id'], difficulty=q['difficulty'],
                           original_query=original, expanded_query=expanded,
                           query_changed=original != expanded,
                           canonical_concepts=canonical, canonical_count=len(canonical),
                           ambiguous_terms=ambiguous, ambiguous_count=len(ambiguous),
                           cpms_matches=cpms, cpms_match_count=len(cpms),
                           bpor_matches=bpor, bpor_match_count=len(bpor),
                           protected_entities=r.get('protected_entities', []),
                           normalisation_result=r)
                group.append(row)
            rows.extend(group)
            print(f'\n{config} | {database} | Total: {len(group)}')
            for field in ('query_changed', 'canonical_count', 'ambiguous_count', 'cpms_match_count', 'bpor_match_count'):
                print(f'{field}: {sum(bool(row[field]) for row in group)}')
    if len(rows) != 240:
        raise ValueError('Expected 240 records')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'normalisation_coverage.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding='utf-8')
    fields = [k for k in rows[0] if k != 'normalisation_result']
    with (OUTPUT / 'normalisation_coverage.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row[k], ensure_ascii=False) if isinstance(row[k], (list, dict)) else row[k] for k in fields})
    print('\n=== VALIDATION ===')
    print('Total records:', len(rows))
    print('All ablation isolation checks passed.')
    print('Output:', OUTPUT)


if __name__ == '__main__':
    main()
