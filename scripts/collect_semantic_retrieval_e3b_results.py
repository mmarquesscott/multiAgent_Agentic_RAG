import json
import hashlib
from collections import Counter
import argparse
from pathlib import Path
from scripts.ask_question_multi_agent import load_website_chunks
from src.retrieval.langchain_bm25_retriever import BM25LangChainRetriever
from src.retrieval.langchain_chroma_retriever import LangChainChromaRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.semantic_query_expander import SemanticQueryExpander
from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY

DATA = Path('data')
OUT = DATA / 'evaluation/semantic_retrieval_e3b'

def load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def save(name, value):
    path = OUT / name
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)

def rank(retriever, query, ids):
    rows = []
    for c in retriever.retrieve_candidates(query):
        cid = c['chunk_id']
        if cid not in ids:
            raise ValueError(f'Unknown chunk: {cid}')
        v, b = float(c['vector_score']), float(c['bm25_score'])
        d = c.get('metadata', {}).get('distance')
        rows.append(dict(chunk_id=cid, distance=None if d is None else float(d),
                         vector_score=v, bm25_score=b,
                         retrieved_by_dense=c['retrieved_by_dense'],
                         retrieved_by_bm25=c['retrieved_by_bm25'],
                         fusion_score=0.6*v+0.4*b))
    if len(rows) < 3 or len({r['chunk_id'] for r in rows}) != len(rows):
        raise ValueError('Insufficient or duplicate candidates')
    rows.sort(key=lambda r: (-r['fusion_score'], r['chunk_id']))
    for i, r in enumerate(rows, 1):
        r['rank'] = i
    return rows

def verify_configuration():
    manifest = OUT / 'configuration/expected_configuration_hashes.txt'
    for line in manifest.read_text(encoding='utf-8-sig').splitlines()[1:]:
        expected, path = line.split(maxsplit=1)
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected.lower():
            raise ValueError(f'Configuration hash mismatch: {path}')
    for name in ('hybrid_retriever.py', 'langchain_bm25_retriever.py',
                 'langchain_chroma_retriever.py', 'semantic_query_expander.py'):
        if Path('src/retrieval', name).read_bytes() != (OUT/'configuration'/name).read_bytes():
            raise ValueError(f'Active implementation differs from archive: {name}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['baseline', 'normalised'], required=True)
    args = parser.parse_args()
    verify_configuration()
    target = 'baseline_rankings.json' if args.phase == 'baseline' else 'normalised_rankings.json'
    outputs = [target] if args.phase == 'baseline' else [target, 'e3b_relevance_pool.json', 'normalisation_coverage.json']
    for name in outputs:
        if (OUT/name).exists():
            raise FileExistsError(OUT/name)
    questions = load(DATA/'evaluation/semantic_retrieval_questions.json')
    qids = {q['question_id'] for q in questions}
    if len(questions) != 60 or qids != {f'SR{i:03d}' for i in range(1,61)}:
        raise ValueError('Expected 60 unique SR questions')
    categories = ('acronym_expansion', 'linguistic_variants', 'multiple_domain_concepts',
                  'overlapping_terminology', 'ambiguous_terminology', 'control')
    if Counter(q['category'] for q in questions) != Counter({c:10 for c in categories}):
        raise ValueError('Unexpected category distribution')
    if any(q['manually_validated'] is not True or q['technical_validation_status'] != 'complete' for q in questions):
        raise ValueError('Unapproved question')
    baseline = {}
    if args.phase == 'normalised':
        records = load(OUT/'baseline_rankings.json')
        baseline = {r['question_id']:r for r in records}
        if len(records) != 60 or set(baseline) != qids or any(
            baseline[q['question_id']]['query'] != q['question'] or
            baseline[q['question_id']]['original_question'] != q['question'] or
            baseline[q['question_id']]['reused_baseline'] for q in questions):
            raise ValueError('Baseline questions differ')
    chunks = load_website_chunks()
    ids = {c.chunk_id for c in chunks}
    if len(ids) != 5321:
        raise ValueError('Unexpected corpus size')
    if any(not set(q['reference_chunk_ids']) <= ids for q in questions):
        raise ValueError('Unknown reference chunk')
    for r in baseline.values():
        rows = r['all_candidates']
        if len(rows) < 3 or r['top_candidates'] != rows[:3] or len({x['chunk_id'] for x in rows}) != len(rows) or any(x['chunk_id'] not in ids for x in rows):
            raise ValueError('Invalid baseline candidates')
    dense = LangChainChromaRetriever(collection_name='nihr_rag', persist_directory='./data/chroma_db', embedding_model='text-embedding-3-small', k=20, search_type='similarity')
    sparse = BM25LangChainRetriever(chunks=chunks, top_k=20, remove_stop_words=False)
    retriever = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse, dense_weight=.6, sparse_weight=.4, candidate_k=20, top_k=3)
    normalizer = SemanticQueryExpander(terminology=DOMAIN_TERMINOLOGY, enable_bpor_terminology=False) if args.phase == 'normalised' else None
    results, coverage = [], []
    for q in questions:
        qid, original = q['question_id'], q['question']
        info = normalizer.expand(original) if normalizer is not None else None
        query = info['expanded_query'] if info is not None else original
        changed = query != original
        reused = args.phase == 'normalised' and not changed
        rows = baseline[qid]['all_candidates'] if reused else rank(retriever, query, ids)
        results.append(dict(question_id=qid, category=q['category'], query=query,
                            original_question=original, reused_baseline=reused,
                            top_candidates=rows[:3], all_candidates=rows,
                            query_changed=changed, normalisation_result=info))
        if info is not None:
            coverage.append(dict(question_id=qid, category=q['category'], original_question=original,
                                 expanded_query=query, query_changed=changed,
                                 expected_query_change=q['expected_query_change'],
                                 change_flag_agrees=changed == q['expected_query_change'],
                                 normalisation_result=info))
        print(qid, 'reused' if reused else 'retrieved', flush=True)
    save(target, results)
    if args.phase == 'normalised':
        pairs = {(q['question_id'], r['chunk_id']) for q in list(baseline.values())+results for r in q['top_candidates']}
        save('e3b_relevance_pool.json', [dict(question_id=q, chunk_id=c) for q,c in sorted(pairs)])
        save('normalisation_coverage.json', coverage)
        print('Changed queries:', sum(r['query_changed'] for r in coverage), '/60')
        print('Unchanged queries reused:', sum(r['reused_baseline'] for r in results), '/60')
        print('Change flag disagreements:', sum(not r['change_flag_agrees'] for r in coverage))
        print('Common relevance pool:', len(pairs))
    else:
        print('Baseline questions retrieved:', len(results))


if __name__ == '__main__':
    main()
