"""Offline E1 reassessment; run python -m scripts.reassess_fusion_e1."""
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import wilcoxon

INPUTS = {
    'data/fusion_results.json': '7d69e13d734e10b881b2a6ced51d6956d73c1222f213cecdb18871655f515f28',
    'data/evaluation_questions.json': 'c8ed30672f5550df01522cfb2fd7888d2b33f56dbb8ae1612a458c1e46263429',
    'data/website_chunks.json': '24c37c4e19bc396846c5bdef441417300d24aeaaf62e6273d94976bede8f7eb0',
    'data/evaluation/semantic_retrieval/e3_relevance_judgments.json': 'a466896562efd98bf738996797e69c59d7dd5375e370cb8ff2a23a553e0e510c',
    'data/fusion_top3_comparison.csv': '6bee1e7a9eb74114ff03304cce8bd5bdf08c4236d8d0f8bf61565082174dabdf',
}
METRICS = ('ndcg_at_3','precision_at_3_strict','precision_at_3_inclusive','mrr_at_3_strict','mrr_at_3_inclusive','mean_relevance_at_3')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def unique_object(items):
    result = {}
    for k,v in items:
        require(k not in result, f'Duplicate JSON key: {k}')
        result[k]=v
    return result

def digest(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()

def metrics(g, ideal):
    def dcg(values):
        return sum((2**v-1)/math.log2(i+2) for i,v in enumerate(values))
    def rr(t):
        return next((1/(i+1) for i,v in enumerate(g) if v>=t),0.)
    return dict(zip(METRICS,[dcg(g)/dcg(ideal) if dcg(ideal) else 0.,sum(v==2 for v in g)/3,sum(v>=1 for v in g)/3,rr(2),rr(1),sum(g)/3]))

def evaluate(root):
    for path,h in INPUTS.items():
        require(hashlib.sha256((root/path).read_bytes()).hexdigest()==h, f'Input hash mismatch: {path}')
    def load(path):
        return json.loads((root/path).read_text(encoding='utf-8-sig'),object_pairs_hook=unique_object)
    f,q,c,j=[load(p) for p in list(INPUTS)[:4]]
    questions={r['question_id']:r for r in q}
    chunks={r['chunk_id']:r['content'] for r in c}
    require(len(q)==len(questions)==59 and len(chunks)==5321,'Corpus/question count mismatch')
    grades={}
    for key,r in j.items():
        pair=tuple(json.loads(key)); qid,cid=pair
        expected={'question_id':qid,'chunk_id':cid,'question':questions[qid]['question'],'question_sha256':digest(questions[qid]['question']),'chunk_sha256':digest(chunks[cid]),'model':'gpt-4.1-mini','temperature':0,'origin':'fresh_e3a','prompt_sha256':'d42ea7a396a1bed1fee6d098f68dca06432ca9b4e9d7ae1d7929c7d1e4c1005a'}
        require(all(r.get(k)==v for k,v in expected.items()),f'Judgement provenance mismatch: {pair}')
        require(pair not in grades and type(r['relevance']) is int and r['relevance'] in (0,1,2) and bool(r['reason'].strip()),'Invalid judgement')
        grades[pair]=r['relevance']
    require(len(grades)==322,'Fresh judgement count mismatch')
    configs={}; pool=set()
    for config in f:
        a=float(config['alpha']); b=float(config['beta'])
        require(a not in configs and abs(a+b-1)<1e-10,'Invalid weights')
        ranks={}
        for r in config['questions']:
            qid=r['question_id']; cs=r['top_candidates']; ids=[x['chunk_id'] for x in cs]
            require(qid not in ranks and len(ids)==len(set(ids))==3 and [x['rank'] for x in cs]==[1,2,3],'Invalid ranking')
            ranks[qid]=ids; pool.update((qid,cid) for cid in ids)
        require(set(ranks)==set(questions),'Question coverage mismatch')
        configs[a]=ranks
    require(set(configs)=={i/10 for i in range(11)} and len(pool)==307 and pool<=set(grades),'Historical pool mismatch')
    ideals={qid:sorted([grades[p] for p in pool if p[0]==qid],reverse=True)[:3] for qid in questions}
    rows=[]; summaries=[]; scores={}
    for a,ranks in sorted(configs.items()):
        group=[]
        for qid in sorted(questions):
            ids=ranks[qid]; g=[grades[qid,cid] for cid in ids]; ideal=ideals[qid]
            group.append(dict(alpha=a,beta=round(1-a,1),question_id=qid,question_type=questions[qid]['question_type'],chunk_ids=json.dumps(ids),grades=json.dumps(g),ideal_grades=json.dumps(ideal),**metrics(g,ideal)))
        rows.extend(group); scores[a]=np.array([r['ndcg_at_3'] for r in group])
        summaries.append(dict(alpha=a,beta=round(1-a,1),questions=len(group),**{m:float(np.mean([r[m] for r in group])) for m in METRICS}))
    with (root/list(INPUTS)[4]).open(encoding='utf-8-sig',newline='') as stream:
        old_rows=list(csv.DictReader(stream))
    old={float(r['alpha']):r for r in old_rows}
    require(len(old_rows)==len(old)==11 and set(old)==set(configs) and all(int(r['questions'])==59 for r in old.values()),'Historical summary mismatch')
    comparison=[dict(alpha=r['alpha'],beta=r['beta'],questions=59,**{f'{prefix}_{m}':value for m in METRICS for prefix,value in [('original',float(old[r['alpha']][m])),('reassessed',r[m]),('delta',r[m]-float(old[r['alpha']][m]))]}) for r in summaries]
    stats={}
    for a in (0.,1.,.7):
        d=np.round(scores[.6]-scores[a],12)
        w=wilcoxon(d,zero_method='wilcox',alternative='two-sided',method='approx',correction=False) if np.any(d) else None
        boot=np.random.default_rng(42).choice(d,size=(50000,len(d)),replace=True).mean(axis=1)
        stats[str(a)]=dict(n=len(d),mean_delta=float(d.mean()),wilcoxon_statistic=float(w.statistic) if w else 0.,p_value=float(w.pvalue) if w else 1.,bootstrap_ci_95=np.quantile(boot,[.025,.975]).tolist(),improved=int(sum(d>0)),deteriorated=int(sum(d<0)),ties=int(sum(d==0)))
    running=0.
    for i,k in enumerate(sorted(stats,key=lambda k:stats[k]['p_value'])):
        running=max(running,min(1.,(3-i)*stats[k]['p_value']));stats[k]['holm_adjusted_p']=running
    best=max(summaries,key=lambda r:r['ndcg_at_3'])
    report=dict(validation='PASS',historical_pool_pairs=len(pool),fresh_judgements=len(grades),excluded_pairs=len(set(grades)-pool),historical_pool_grade_counts=dict(Counter(grades[p] for p in pool)),best_configuration=best,comparisons=stats,input_hashes=INPUTS,method={'primary':'macro nDCG@3; original E1 pool only; exponential gain; zero ideal gives zero','wilcoxon':'paired two-sided normal approximation; zero differences excluded; no continuity correction; differences rounded to 12 decimals','holm':'three comparisons; adjusted p-values','bootstrap':'paired percentile, 50000 resamples, seed 42; individual unadjusted intervals','limitation':'Exploratory comparisons on weight-selection dataset; not independent confirmation; LLM judgements not yet manually audited.'})
    out=root/'data/evaluation/fusion_reassessment';out.mkdir(parents=True,exist_ok=True)
    for name,rs in [('e1_reassessed_question_metrics.csv',rows),('e1_reassessed_summary.csv',summaries),('e1_original_vs_reassessed.csv',comparison)]:
        with (out/name).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rs[0]));writer.writeheader();writer.writerows(rs)
    (out/'e1_statistical_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Validation: PASS; 59 questions; 11 configurations; 307 historical pairs; 649 rankings')
    for r in summaries: print(f"alpha={r['alpha']:.1f} beta={r['beta']:.1f} nDCG@3={r['ndcg_at_3']:.6f}")
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    evaluate(Path(__file__).resolve().parents[1])
