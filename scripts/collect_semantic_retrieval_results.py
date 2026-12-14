import json
import math
import argparse
from pathlib import Path
from scripts.ask_question_multi_agent import load_website_chunks
from src.retrieval.langchain_bm25_retriever import BM25LangChainRetriever
from src.retrieval.langchain_chroma_retriever import LangChainChromaRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.semantic_query_expander import SemanticQueryExpander
from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY

DATA = Path('data')
OUT = DATA / 'evaluation/semantic_retrieval'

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

def compare(old, new):
    order = [r['chunk_id'] for r in old] == [r['chunk_id'] for r in new]
    scores = order and all((a[k] is None and b[k] is None) or
        (a[k] is not None and b[k] is not None and math.isclose(a[k], b[k], rel_tol=1e-6, abs_tol=1e-6))
        for a,b in zip(old,new) for k in ('distance','vector_score','bm25_score','fusion_score'))
    return dict(rank_order_identical=order, scores_within_tolerance=scores)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['baseline','normalised'], required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    target = 'baseline_rankings.json' if args.phase == 'baseline' else 'normalised_rankings.json'
    if (OUT / target).exists():
        raise FileExistsError(OUT / target)
    questions = load(DATA / 'evaluation_questions.json')
    if isinstance(questions, dict): questions = questions['questions']
    qids = {q['question_id'] for q in questions}
    if len(questions) != 59 or len(qids) != 59: raise ValueError('Expected 59 unique questions')
    normalizer = SemanticQueryExpander(terminology=DOMAIN_TERMINOLOGY, enable_bpor_terminology=False)
    expanded = {q['question_id']: normalizer.expand(q['question'])['expanded_query'] for q in questions}
    if sum(expanded[q['question_id']] != q['question'] for q in questions) != 20:
        raise ValueError('Expansion coverage changed')
    historical = load(DATA / 'fusion_results.json')
    old = {q['question_id']: q['top_candidates'] for c in historical if math.isclose(c['alpha'], .6) and math.isclose(c['beta'], .4) for q in c['questions']}
    if set(old) != qids: raise ValueError('Historical question IDs differ')
    baseline = {} if args.phase == 'baseline' else {r['question_id']: r for r in load(OUT/'baseline_rankings.json')}
    if args.phase == 'normalised' and (set(baseline) != qids or any(baseline[q['question_id']]['query'] != q['question'] for q in questions)):
        raise ValueError('Baseline questions differ')
    chunks = load_website_chunks()
    ids = {c.chunk_id for c in chunks}
    if len(ids) != 5321: raise ValueError('Unexpected corpus size')
    dense = LangChainChromaRetriever(collection_name='nihr_rag', persist_directory='./data/chroma_db', embedding_model='text-embedding-3-small', k=20, search_type='similarity')
    sparse = BM25LangChainRetriever(chunks=chunks, top_k=20, remove_stop_words=False)
    retriever = HybridRetriever(dense_retriever=dense, sparse_retriever=sparse, dense_weight=.6, sparse_weight=.4, candidate_k=20, top_k=3)
    results, checks = [], []
    for q in questions:
        qid, original = q['question_id'], q['question']
        query = original if args.phase == 'baseline' else expanded[qid]
        reused = args.phase == 'normalised' and query == original
        rows = baseline[qid]['all_candidates'] if reused else rank(retriever, query, ids)
        results.append(dict(question_id=qid, query=query, original_question=original, reused_baseline=reused, top_candidates=rows[:3], all_candidates=rows))
        if args.phase == 'baseline': checks.append(dict(question_id=qid, **compare(old[qid], rows[:3])))
        print(qid, 'reused' if reused else 'retrieved', flush=True)
    save(target, results)
    if args.phase == 'baseline':
        save('baseline_reproducibility.json', checks)
        print('Identical top-three order:', sum(c['rank_order_identical'] for c in checks), '/59')
        print('Identical order and scores within tolerance:', sum(c['scores_within_tolerance'] for c in checks), '/59')
    else:
        pairs = {(q['question_id'], r['chunk_id']) for c in historical for q in c['questions'] for r in q['top_candidates']}
        pairs.update((q['question_id'], r['chunk_id']) for q in list(baseline.values())+results for r in q['top_candidates'])
        if any(q not in qids or c not in ids for q,c in pairs): raise ValueError('Invalid historical pool pair')
        save('e3_relevance_pool.json', [dict(question_id=q, chunk_id=c) for q,c in sorted(pairs)])
        print('Common relevance pool:', len(pairs))

if __name__ == '__main__':
    main()
