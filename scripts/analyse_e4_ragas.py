import argparse, csv, hashlib, json, platform
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import wilcoxon

METRICS = ['faithfulness','answer_relevancy','context_recall','context_precision','answer_correctness','answer_similarity']

def main():
    p=argparse.ArgumentParser(); p.add_argument('--scores',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    raw=a.scores.read_bytes(); rows=list(csv.DictReader(raw.decode('utf-8-sig').splitlines(keepends=True)))
    pairs={}
    for r in rows:
        key=(r['dataset'],r['question_id']); c=r['configuration']
        if c not in ('baseline','normalised') or c in pairs.setdefault(key,{}): raise ValueError('Unexpected or duplicate configuration')
        pairs[key][c]=r
    if len(rows)!=238 or {d:sum(k[0]==d for k in pairs) for d in ('e3a','e3b')}!={'e3a':59,'e3b':60}: raise ValueError('Unexpected benchmark size')
    for pair in pairs.values():
        b,n=pair['baseline'],pair['normalised']
        for field in ('question','reference','question_type','query_changed'):
            if b[field]!=n[field]: raise ValueError('Pair mismatch: '+field)
        if b['query_changed'] not in ('True','False'): raise ValueError('Invalid change flag')
    results=[]
    for dataset in ('e3a','e3b'):
        for subset in ('all','changed','unchanged'):
            selected=[v for k,v in sorted(pairs.items()) if k[0]==dataset and (subset=='all' or v['baseline']['query_changed']==str(subset=='changed'))]
            family=[]
            for metric in METRICS:
                b=np.array([float(v['baseline'][metric]) for v in selected]); n=np.array([float(v['normalised'][metric]) for v in selected]); d=n-b
                if not np.isfinite(d).all(): raise ValueError('Nonfinite score')
                # Round differences for rank stability; retain raw differences for means and CI.
                ranks=np.round(d,12)
                pv=float(wilcoxon(ranks,zero_method='wilcox',alternative='two-sided',method='approx').pvalue) if np.any(ranks) else 1.0
                rng=np.random.default_rng(42); boot=np.concatenate([d[rng.integers(0,len(d),size=(1000,len(d)))].mean(axis=1) for _ in range(100)])
                lo,hi=np.quantile(boot,[.025,.975]); family.append(dict(dataset=dataset,subset=subset,metric=metric,n=len(d),baseline=float(b.mean()),normalised=float(n.mean()),difference=float(d.mean()),ci_low=float(lo),ci_high=float(hi),p=pv,improved=int(sum(ranks>0)),deteriorated=int(sum(ranks<0)),tied=int(sum(ranks==0))))
            running=0
            for i,r in enumerate(sorted(family,key=lambda r:r['p'])):
                running=max(running,min(1,(6-i)*r['p'])); r['p_holm']=running
            results.extend(family)
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/'paired_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    manifest=dict(scores_sha256=hashlib.sha256(raw).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,bootstrap_resamples=100000,seed=42,test='two-sided Wilcoxon normal approximation, zero_method=wilcox, differences rounded to 12 decimals',holm='six metrics within each dataset and subset; subgroup analyses exploratory',results=results)
    (a.output/'statistics.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for r in results:
        if r['subset']=='all': print(r['dataset'],r['metric'],f"delta={r['difference']:+.4f} CI=[{r['ci_low']:.4f},{r['ci_high']:.4f}] Holm p={r['p_holm']:.4f}")
    print('Analysis saved:',a.output)
if __name__=='__main__': main()
