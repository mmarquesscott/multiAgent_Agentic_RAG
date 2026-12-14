"""Offline partial human-adjusted sensitivity analysis; no API calls."""
import argparse,csv,json,hashlib,math,re,statistics
from pathlib import Path
from collections import Counter
H={
'fusion_results.json':'7d69e13d734e10b881b2a6ced51d6956d73c1222f213cecdb18871655f515f28',
'e3_relevance_judgments.json':'a466896562efd98bf738996797e69c59d7dd5375e370cb8ff2a23a553e0e510c',
'e3b_relevance_judgments.json':'39641478f340266b2e7f13506787c277671e25958915d050cf579adf49f3475f',
'e3a_baseline_rankings.json':'a2656bc0059158f23f521cddd2a513ceb180a56fbcf91568521d5b230decbc0c',
'e3a_normalised_rankings.json':'4d3a20848ab97616d1949b4604f7d0a116ab155e0aa3a195b860b94a86d80de2',
'e3b_baseline_rankings.json':'bcc97d37b7e96e1eeb70adbf1382315c54d733b5bfa568bcd2d0e64ad3b68f06',
'e3b_normalised_rankings.json':'d55d30f20cc83e8e1ea0d8d8619d196e2b9399dd34c69b8101ddebb88f32b8b9',
'paired_judgements.csv':'4a0f8f386c0e514b3880da848d420a9839ab877e1936691ad07bc1900af41a37',
'agreement_results.json':'0f44f3d6c12d9a536974c7d99c1ce8b057bc7fc12b3319a65d3eb85ef631136f'}
M=('ndcg_at_3','strict_precision_at_3','inclusive_precision_at_3','strict_mrr_at_3','inclusive_mrr_at_3','mean_relevance_at_3')
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(g,ideal):
    dcg=lambda x:sum((2**v-1)/math.log2(i+2) for i,v in enumerate(x))
    rr=lambda t:next((1/(i+1) for i,v in enumerate(g) if v>=t),0.)
    return dict(zip(M,[dcg(g)/dcg(ideal) if dcg(ideal) else 0.,sum(v==2 for v in g)/3,sum(v>=1 for v in g)/3,rr(2),rr(1),sum(g)/3]))
def main(root,dry=False,flat=None):
    data=root/'data'; audit=data/'evaluation/relevance_audit'; out=audit/'sensitivity'
    paths={}; hashes={}
    def read(name,folder,alternates=()):
        candidates=[flat/name] if flat else [folder/name,*[folder/x for x in alternates]]
        if flat and name=='fusion_results.json': candidates.insert(0,flat/'fusion_results(1).json')
        p=next((p for p in candidates if p.exists() and sha(p)==H[name]),None)
        check(p is not None,'Missing or hash mismatch: '+name+'; checked '+str(candidates))
        paths[name]=str(p);hashes[name]=sha(p)
        if name.endswith('.csv'):
            with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
        return json.loads(p.read_text(encoding='utf-8-sig'))
    a=data/'evaluation/semantic_retrieval'; b=data/'evaluation/semantic_retrieval_e3b'
    original={}; adjusted={}; ranks={}; metadata={}
    for exp,folder,jname,n in [('E3a',a,'e3_relevance_judgments.json',322),('E3b',b,'e3b_relevance_judgments.json',221)]:
        j=read(jname,folder); g={tuple(json.loads(k)):v['relevance'] for k,v in j.items()}
        check(len(g)==n and all(type(v)==int and v in (0,1,2) for v in g.values()),'Invalid pool '+exp)
        original[exp]=g;adjusted[exp]=g.copy();ranks[exp]={};metadata[exp]={}
        for mode in ('baseline','normalised'):
            rows=read(exp.lower()+'_'+mode+'_rankings.json',folder,(mode+'_rankings.json',))
            ranks[exp][mode]={r['question_id']:[c['chunk_id'] for c in r['top_candidates']] for r in rows}
            metadata[exp][mode]={r['question_id']:r for r in rows}
            check(len(rows)==len(ranks[exp][mode])==(59 if exp=='E3a' else 60),'Question coverage')
    report=read('agreement_results.json',audit/'results');check(report['validation']=='PASS','Audit not validated')
    pairs=read('paired_judgements.csv',audit/'results');seen=set();strata=Counter();changes=Counter()
    for r in pairs:
        e=r['experiment'];p=(r['question_id'],r['chunk_id']);l=int(r['llm_grade']);h=int(r['manual_grade'])
        check((e,p) not in seen and original[e].get(p)==l and h in (0,1,2),'Audit mismatch '+str(p));seen.add((e,p));strata[e,l]+=1;changes[e]+=h!=l;adjusted[e][p]=h
    check(len(pairs)==len(seen)==90 and len({r['audit_id'] for r in pairs})==90 and len(strata)==6 and set(strata.values())=={15} and sum(changes.values())==44,'Audit counts mismatch')
    f=read('fusion_results.json',data);ranks['E1']={str(float(c['alpha'])):{r['question_id']:[x['chunk_id'] for x in r['top_candidates']] for r in c['questions']} for c in f}
    pool=lambda rs:{(q,c) for rr in rs.values() for q,ids in rr.items() for c in ids}
    p1=pool(ranks['E1']);check(len(p1)==307 and set(ranks['E1'])=={str(i/10) for i in range(11)},'E1 pool mismatch')
    check(pool(ranks['E3a'])|p1==set(original['E3a']) and pool(ranks['E3b'])==set(original['E3b']),'Ranking pool mismatch')
    original['E1']={p:original['E3a'][p] for p in p1};adjusted['E1']={p:adjusted['E3a'][p] for p in p1}
    summaries=[];details={};stats={}
    for e in ('E1','E3a','E3b'):
        rows=[]; scores={}; qset=set(next(iter(ranks[e].values())))
        for label,rs in ranks[e].items():
            check(set(rs)==qset and len(rs)==(60 if e=='E3b' else 59),'Ranking coverage')
            for q,ids in sorted(rs.items()):
                check(len(ids)==len(set(ids))==3,'Invalid top three')
                row=dict(configuration=label,question_id=q,chunk_ids=json.dumps(ids))
                if e!='E1':
                    x=metadata[e]['baseline'][q];y=metadata[e]['normalised'][q];row.update(query_changed=x['query']!=y['query'],definition=bool(re.search(r'\b(?:stand for|acronym for)\b',x['query'],re.I)))
                for tag,g in [('original',original[e]),('adjusted',adjusted[e])]:
                    ideal=sorted([v for (qid,c),v in g.items() if qid==q],reverse=True)[:3];vals=[g[q,c] for c in ids]
                    row.update({tag+'_grades':json.dumps(vals),tag+'_ideal':json.dumps(ideal),**{tag+'_'+k:v for k,v in metrics(vals,ideal).items()}})
                rows.append(row)
        details[e]=rows
        for label in ranks[e]:
            rr=[r for r in rows if r['configuration']==label];groups={'all':rr}
            if e!='E1':groups.update(changed=[r for r in rr if r['query_changed']],unchanged=[r for r in rr if not r['query_changed']])
            if e=='E3a':groups.update(excluding_definitions=[r for r in rr if not r['definition']],changed_excluding_definitions=[r for r in rr if r['query_changed'] and not r['definition']])
            for group,rs in groups.items():
                s=dict(experiment=e,configuration=label,group=group,questions=len(rs))
                for m in M:
                    for tag in ('original','adjusted'):s[tag+'_'+m]=statistics.mean(r[tag+'_'+m] for r in rs)
                    s['change_'+m]=s['adjusted_'+m]-s['original_'+m]
                summaries.append(s)
    lookup={(r['experiment'],r['configuration'],r['group']):r for r in summaries}
    expected={('E1','0.6'):.8155353146832848,('E3a','baseline'):.797483,('E3a','normalised'):.830487,('E3b','baseline'):.924988,('E3b','normalised'):.856421}
    for (e,c),v in expected.items():check(abs(lookup[e,c,'all']['original_ndcg_at_3']-v)<1e-6,'Original score not reproduced '+e+c)
    contrasts=[]
    for e in ('E3a','E3b'):
        for group in {r['group'] for r in summaries if r['experiment']==e}:
            x=lookup[e,'baseline',group];y=lookup[e,'normalised',group];r=dict(experiment=e,group=group)
            for m in M:
                for tag in ('original','adjusted'):r[tag+'_delta_'+m]=y[tag+'_'+m]-x[tag+'_'+m]
                r['sensitivity_'+m]=r['adjusted_delta_'+m]-r['original_delta_'+m]
            contrasts.append(r)
    best={tag:max([r for r in summaries if r['experiment']=='E1'],key=lambda r:r[tag+'_ndcg_at_3'])['configuration'] for tag in ('original','adjusted')}
    print('Validation: PASS; 543 pairs; 90 audited; 44 changed; original nDCG reproduced')
    print('E1 audited overlap:',sum((r['question_id'],r['chunk_id']) in p1 for r in pairs if r['experiment']=='E3a'),'changed:',sum(original['E1'][p]!=adjusted['E1'][p] for p in p1))
    print('E1 best alpha:',best)
    for r in contrasts:
        if r['group']=='all':print(r['experiment'],r['original_delta_ndcg_at_3'],r['adjusted_delta_ndcg_at_3'])
    if dry:return
    check(not out.exists() or not any(out.iterdir()),'Output exists; preserve previous results')
    out.mkdir(parents=True,exist_ok=True)
    def write(name,rs):
        with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    write('sensitivity_summary.csv',summaries);write('semantic_normalisation_contrasts.csv',contrasts)
    for e,rs in details.items():write(e.lower()+'_question_sensitivity.csv',rs)
    write('e1_fusion_sensitivity.csv',[r for r in summaries if r['experiment']=='E1'])
    (out/'human_adjusted_relevance_judgements.json').write_text(json.dumps({e:[dict(question_id=p[0],chunk_id=p[1],original_grade=v,adjusted_grade=adjusted[e][p],audited=(e,p) in seen) for p,v in original[e].items()] for e in ('E3a','E3b')},indent=2),encoding='utf-8')
    (out/'sensitivity_manifest.json').write_text(json.dumps(dict(validation='PASS',input_hashes=hashes,input_paths=paths,script_hash=sha(Path(__file__)),best_alpha=best,changed=dict(changes),method='Descriptive partial label replacement; unweighted macro retrieval metrics; original pool-specific ideal DCG recomputed; no inferential tests or retuning.'),indent=2),encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dry-run',action='store_true');p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);args=p.parse_args();main(args.root,args.dry_run)
