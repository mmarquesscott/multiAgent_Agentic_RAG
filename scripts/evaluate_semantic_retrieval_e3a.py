"""Offline E3a evaluation. Run as python -m scripts.evaluate_semantic_retrieval_e3a."""
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from scripts import llm_semantic_retrieval_judge as judge

METRICS = ('ndcg_at_3','strict_precision_at_3','inclusive_precision_at_3','strict_mrr_at_3','inclusive_mrr_at_3','mean_relevance_at_3')

def metrics(grades, ideal):
    def dcg(g):
        return sum((2**v-1)/math.log2(i+2) for i,v in enumerate(g))
    def rr(t):
        return next((1/(i+1) for i,v in enumerate(grades) if v>=t),0.)
    return dict(zip(METRICS,[dcg(grades)/dcg(ideal) if dcg(ideal) else 0.,sum(v==2 for v in grades)/3,sum(v>=1 for v in grades)/3,rr(2),rr(1),sum(grades)/3]))

def evaluate(root):
    out=root/'data/evaluation/semantic_retrieval'
    for name,h in {**judge.EXPECTED,'e3_relevance_judgments.json':'a466896562efd98bf738996797e69c59d7dd5375e370cb8ff2a23a553e0e510c'}.items():
        p=root/name if name.startswith('data/') else out/name
        judge.require(hashlib.sha256(p.read_bytes()).hexdigest()==h,f'Hash mismatch: {p}')
    load=lambda name: judge.load(out/name)
    q={r['question_id']:r for r in judge.load(root/'data/evaluation_questions.json')}
    chunks={r['chunk_id']:r['content'] for r in judge.load(root/'data/website_chunks.json')}
    a,b=({r['question_id']:r for r in load(name)} for name in ('baseline_rankings.json','normalised_rankings.json'))
    pool={(r['question_id'],r['chunk_id']) for r in load('e3_relevance_pool.json')}
    j=load('e3_relevance_judgments.json')
    grades={}
    for key,r in j.items():
        pair=tuple(json.loads(key)); qid,cid=pair
        expected=dict(question_id=qid,chunk_id=cid,question=q[qid]['question'],question_sha256=judge.digest(q[qid]['question']),chunk_sha256=judge.digest(chunks[cid]),model=judge.MODEL,temperature=0,prompt_sha256=judge.digest(judge.SYSTEM),origin='fresh_e3a')
        judge.require(all(r.get(k)==v for k,v in expected.items()),f'Provenance mismatch: {pair}')
        judge.require(type(r['relevance']) is int and r['relevance'] in (0,1,2) and bool(r['reason'].strip()),'Invalid judgement')
        grades[pair]=r['relevance']
    judge.require(len(j)==len(grades)==len(pool)==322 and set(grades)==pool,'Pool mismatch')
    judge.require(len(q)==59 and set(a)==set(b)==set(q),'Question mismatch')
    historical=judge.load(root/'data/fusion_results.json')
    historical_pairs={(r['question_id'],c['chunk_id']) for config in historical for r in config['questions'] for c in r['top_candidates']}
    judge.require(len(historical_pairs)==307,'Historical pool mismatch')
    union=set(); rows=[]; errors=[]
    for qid in sorted(q):
        ids=[[c['chunk_id'] for c in r[qid]['top_candidates']] for r in (a,b)]
        judge.require(all(len(x)==len(set(x))==3 for x in ids),'Invalid top three')
        union.update((qid,c) for x in ids for c in x)
        g=[[grades[qid,c] for c in x] for x in ids]
        ideal=sorted((v for (k,c),v in grades.items() if k==qid),reverse=True)[:3]
        ma,mb=[metrics(x,ideal) for x in g]
        changed=a[qid]['query']!=b[qid]['query']
        judge.require(changed or ids[0]==ids[1],'Unchanged ranking mismatch')
        row=dict(acronym_definition_candidate=bool(re.search(r'\b(?:stand for|acronym for)\b',q[qid]['question'],re.I)),question_id=qid,category=q[qid]['question_type'],query_changed=changed,original_question=q[qid]['question'],expanded_query=b[qid]['query'])
        for m in METRICS:
            row.update({f'baseline_{m}':ma[m],f'normalised_{m}':mb[m],f'delta_{m}':mb[m]-ma[m]})
        d=row['delta_ndcg_at_3']; row['outcome']='tie' if abs(d)<1e-12 else 'improved' if d>0 else 'deteriorated'
        rows.append(row)
        errors.append({**row,'baseline_chunk_ids':json.dumps(ids[0]),'normalised_chunk_ids':json.dumps(ids[1]),'baseline_grades':json.dumps(g[0]),'normalised_grades':json.dumps(g[1]),'ideal_grades':json.dumps(ideal),'baseline_reasons':json.dumps([j[json.dumps([qid,c])]['reason'] for c in ids[0]]),'normalised_reasons':json.dumps([j[json.dumps([qid,c])]['reason'] for c in ids[1]])})
    judge.require(union | historical_pairs == pool and len(union-historical_pairs)==15 and sum(r['query_changed'] for r in rows)==20,'Ranking union or coverage mismatch')
    groups={'all':rows,'changed':[r for r in rows if r['query_changed']],'unchanged':[r for r in rows if not r['query_changed']]}
    groups['excluding_definitions']=[r for r in rows if not r['acronym_definition_candidate']]
    groups['changed_excluding_definitions']=[r for r in groups['changed'] if not r['acronym_definition_candidate']]
    judge.require([len(v) for v in groups.values()]==[59,20,39,51,16],'Subset mismatch')
    categories={c:[r for r in rows if r['category']==c] for c in sorted({r['category'] for r in rows})}
    def summary(name,rs):
        return {'group':name,'questions':len(rs),**{f'{p}_{m}':float(np.mean([r[f'{p}_{m}'] for r in rs])) for m in METRICS for p in ('baseline','normalised','delta')}}
    summaries=[summary(k,v) for k,v in groups.items()]
    stats={}
    for k in groups:
        d=np.round([r['delta_ndcg_at_3'] for r in groups[k]],12)
        rng=np.random.default_rng(42)
        boot=rng.choice(d,size=(50000,len(d)),replace=True).mean(axis=1)
        w=wilcoxon(d,zero_method='wilcox',alternative='two-sided',method='approx') if np.any(d) else None
        stats[k]={'n':len(d),'mean_delta':float(d.mean()),'wilcoxon_statistic':float(w.statistic) if w else 0.,'p_value':float(w.pvalue) if w else 1.,'bootstrap_ci_95':np.quantile(boot,[.025,.975]).tolist(),'improved':int(sum(d>0)),'deteriorated':int(sum(d<0)),'ties':int(sum(d==0))}
    stats['method']={'primary':'all questions, nDCG@3','subsets':'supplementary, not independent; definition candidates identified by original wording stand for or acronym for','wilcoxon':'two-sided normal approximation, zero differences excluded, no continuity correction, differences rounded to 12 decimals','bootstrap':'paired percentile, 50000 resamples, seed 42','ideal':'common top-three pool, exponential gain, zero ideal gives zero nDCG','grade_counts':dict(Counter(grades.values()))}
    def write(name,rs):
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    write('e3a_question_metrics.csv',rows);write('e3a_summary_metrics.csv',summaries);write('e3a_category_metrics.csv',[summary(k,v) for k,v in categories.items()]);write('e3a_error_analysis.csv',sorted(errors,key=lambda r:r['delta_ndcg_at_3']))
    (out/'e3a_statistical_results.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print('Validation: PASS; 322 judgements; 59 questions')
    for r in summaries: print(r['group'],f"nDCG@3: {r['baseline_ndcg_at_3']:.6f} -> {r['normalised_ndcg_at_3']:.6f}")
    print(json.dumps(stats,indent=2))

if __name__=='__main__':
    evaluate(Path(__file__).resolve().parents[1])
