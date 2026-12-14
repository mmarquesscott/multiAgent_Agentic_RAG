"""Read-only structural validation; does not run retrieval or normalisation."""
import json, argparse, collections
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('data/evaluation/semantic_retrieval_questions.json'))
    parser.add_argument('--corpus',type=Path,default=Path('data/website_chunks.json'))
    args=parser.parse_args()
    rows=json.loads(args.dataset.read_text(encoding='utf-8')); corpus=json.loads(args.corpus.read_text(encoding='utf-8'))
    ids={c['chunk_id'] for c in corpus}; errors=[]
    if len(rows)!=60: errors.append('Expected 60 questions')
    if {r['question_id'] for r in rows}!={f'SR{i:03}' for i in range(1,61)}: errors.append('Incorrect IDs')
    if len({r['question'].strip().casefold() for r in rows})!=len(rows): errors.append('Duplicate wording')
    counts=collections.Counter(r['category'] for r in rows)
    if len(counts)!=6 or set(counts.values())!={10}: errors.append('Incorrect category balance')
    for r in rows:
        if not r['reference_chunk_ids'] or not set(r['reference_chunk_ids'])<=ids: errors.append(r['question_id']+' invalid references')
        if not r['expected_answer'].strip(): errors.append(r['question_id']+' missing answer')
    print('Questions:',len(rows)); print('Categories:',dict(counts)); print('Approved:',sum(r['manually_validated'] for r in rows)); print('Structural errors:',len(errors)); print('\n'.join(errors)); print('Structural validation:', 'FAIL' if errors else 'PASS'); print('Technical review pending:',sum(r['technical_validation_status']!='complete' for r in rows)); print('Structural pass does not establish semantic correctness or answer completeness.')
    return bool(errors)
if __name__=='__main__': raise SystemExit(main())
