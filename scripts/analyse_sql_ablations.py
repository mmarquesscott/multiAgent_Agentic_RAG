"""Reproduce paired SQL ablation statistics without database or LLM calls."""
import argparse, csv, hashlib, itertools, json, math, random, statistics
from pathlib import Path

PILOT={'CPMS-S-04','CPMS-M-02','CPMS-C-10','BPOR-V2-S-06','BPOR-V2-M-02','BPOR-V2-C-08'}
SEED=42
N_BOOT=100000

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def require(ok,msg):
    if not ok: raise ValueError(msg)
def read(run,configs,stages):
    a=run/'independent_accuracy_v3'; m=load(a/'manual_adjudication.json')
    for name,h in m['outputs_sha256'].items(): require(digest(a/name)==h,f'Hash mismatch: {name}')
    require(digest(a/'scores.csv')==m['source_scores_sha256'],'Original scores changed')
    require(digest(run/'results.json')==m['source_results_sha256'],'Original results changed')
    if 'source_transitions_sha256' in m: require(digest(a/'reflection_transitions.csv')==m['source_transitions_sha256'],'Transitions changed')
    with (a/'scores_adjudicated.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    d={}; meta={}
    for r in rows:
        q=r['question_id']; k=(r['configuration'],r['stage'],q)
        require(k not in d and r['execution_accuracy'] in ('0','1'),'Duplicate or unresolved score')
        d[k]=int(r['execution_accuracy']); v=(r['database'],r['complexity'])
        require(q not in meta or meta[q]==v,'Inconsistent metadata'); meta[q]=v
    require(len(meta)==60 and set(d)==set(itertools.product(configs,stages,meta)),'Incomplete paired design')
    return d,meta,load(run/'results.json'),digest(a/'scores_adjudicated.csv')
def paired(a,b):
    up=sum(x==0 and y==1 for x,y in zip(a,b)); down=sum(x==1 and y==0 for x,y in zip(a,b)); n=up+down
    p=min(1,2*sum(math.comb(n,k) for k in range(min(up,down)+1))/2**n) if n else 1.0
    return dict(n=len(a),correct_a=sum(a),correct_b=sum(b),improved=up,deteriorated=down,preserved_correct=sum(x==y==1 for x,y in zip(a,b)),remained_incorrect=sum(x==y==0 for x,y in zip(a,b)),difference_pp=100*(sum(b)-sum(a))/len(a),p=p)
def bootstrap(values):
    rng=random.Random(SEED); n=len(values)
    samples=sorted(100*sum(rng.choices(values,k=n))/n for _ in range(N_BOOT))
    return [samples[int(.025*(N_BOOT-1))],samples[int(.975*(N_BOOT-1))]]
def cochran(cols):
    k=len(cols); totals=list(map(sum,cols)); rowtot=list(map(sum,zip(*cols))); t=sum(totals); den=k*t-sum(x*x for x in rowtot)
    q=(k-1)*(k*sum(x*x for x in totals)-t*t)/den if den else 0
    # Chi-square survival for df=3 (four configurations).
    p=math.erfc(math.sqrt(q/2))+math.sqrt(2*q/math.pi)*math.exp(-q/2)
    return {'Q':q,'df':3,'p':p,'degenerate':not bool(den)}
def holm(rows):
    last=0
    for i,r in enumerate(sorted(rows,key=lambda x:x['p'])):
        last=max(last,min(1,(len(rows)-i)*r['p'])); r['p_holm']=last

def analyse(d,meta,configs,stage,ids):
    cols={c:[d[c,stage,q] for q in ids] for c in configs}; pairs=[]
    for a,b in itertools.combinations(configs,2): pairs.append(dict(a=a,b=b,**paired(cols[a],cols[b])))
    holm(pairs)
    out={'accuracy':{c:sum(v)/len(ids) for c,v in cols.items()},'pairwise':pairs}
    if len(configs)==2: out['bootstrap_ci_pp']=bootstrap([b-a for a,b in zip(*cols.values())])
    else:
        out['cochran']=cochran(list(cols.values())); a,b,c,e=[cols[x] for x in configs]
        contrasts={'curated':[(y-x+w-z)/2 for x,y,z,w in zip(a,b,c,e)],'derived':[(z-x+w-y)/2 for x,y,z,w in zip(a,b,c,e)],'interaction':[w-z-y+x for x,y,z,w in zip(a,b,c,e)]}
        out['factorial']={k:{'effect_pp':100*statistics.mean(v),'bootstrap_ci_pp':bootstrap(v)} for k,v in contrasts.items()}
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--layer-dir',type=Path,required=True); p.add_argument('--normalisation-dir',type=Path,required=True); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    L=['L0','L1']; S=['S0','S1','S2','S3']; pre='pre_reflection'; post='post_reflection'
    l,lm,lr,lh=read(args.layer_dir,L,[pre]); s,sm,sr,sh=read(args.normalisation_dir,S,[pre,post]); require(lm==sm,'Benchmark metadata differ'); ids=sorted(lm); require(PILOT<=set(ids),'Pilot IDs missing')
    out={'method':{'seed':SEED,'bootstrap_resamples':N_BOOT,'ci':'paired percentile, 95%, empirical quantile indices','holm_family':'all pairwise comparisons within each analysis','subgroups':'exploratory, not adjusted across subgroups'},'score_hashes':{'layer':lh,'normalisation':sh}}
    for name,d,cs in [('layer',l,L),('normalisation',s,S)]:
        o={}; out[name]=o
        for label,qs in [('full',ids),('exclude_pilot',[q for q in ids if q not in PILOT])]: o[label]=analyse(d,lm,cs,pre,qs)
        o['subgroups']={}
        for i in (0,1):
            for v in sorted({m[i] for m in lm.values()}): o['subgroups'][v]=analyse(d,lm,cs,pre,[q for q in ids if lm[q][i]==v])
    out['normalisation']['post_reflection']=analyse(s,sm,S,post,ids)
    alt=dict(s)
    for c in ('S2','S3'):
        for stage in (pre,post):
            key=(c,stage,'BPOR-V2-M-02'); require(alt[key]==0,'Unexpected projection score'); alt[key]=1
    out['normalisation']['projection_scenario']=analyse(alt,sm,S,pre,ids)
    out['normalisation']['projection_scenario']['caveat']='Hypothetical acceptance of two reviewed projection mismatches only; not a comprehensive projection-tolerant rescoring.'
    out['reflection']={c:paired([s[c,pre,q] for q in ids],[s[c,post,q] for q in ids]) for c in S}
    out['efficiency']={}
    for c in L:
        rs=[r for r in lr if r['configuration']==c]; require(len(rs)==60,'Missing layer records'); out['efficiency'][c]={'mean_runner_seconds':statistics.mean(r['elapsed_seconds'] for r in rs),'mean_agent_seconds':statistics.mean(r['result']['execution_time'] for r in rs),'mean_static_prompt_tokens':statistics.mean(r['static_prompt_tokens'] for r in rs),'mean_dynamic_context_tokens':statistics.mean(r['dynamic_context_tokens'] for r in rs)}
    out['publication']={}
    for c in S:
        rs=[r for r in sr if r['configuration']==c]; require(len(rs)==60,'Missing normalisation records'); tp=fp=tn=fn=0
        for r in rs:
            y=s[c,post,r['question_id']]; published=r['evaluation']['answer_published']; require(isinstance(published,bool),'Invalid publication flag')
            tp+=published and y; fp+=published and not y; tn+=not published and not y; fn+=not published and y
        out['publication'][c]=dict(tp=tp,fp=fp,tn=tn,fn=fn,retries=sum(r['evaluation']['reflection_retry_count'] for r in rs))
        out['efficiency'][c]={'mean_runner_seconds':statistics.mean(r['elapsed_seconds'] for r in rs)}
    args.output.mkdir(parents=True,exist_ok=False); (args.output/'statistics.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps({k:out[k]['full'] for k in ('layer','normalisation')},indent=2)); print('Analysis saved:',args.output/'statistics.json')
if __name__=='__main__': main()
