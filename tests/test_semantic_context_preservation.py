"""Offline semantic inventory comparison of configurations B and C."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict
from src.utils.semantic_context_optimiser import optimise_context, compact

APPROVED = {'/selection_metadata/'+k for k in ('selection_method','available_rule_groups','candidate_rule_groups','intent_mapped_rule_groups','intent_mapped_columns','intent_mapped_metrics','selected_metrics')}
GROUPS = {'business_rules':'business_rules','query_rules':'query_rules','validation_rules':'validation_rules','mandatory':'mandatory_flags','applies_when':'applicability','applies_to':'applicability','applicability':'applicability','tables':'tables','columns':'columns','metrics':'metrics','relationships':'relationships','logical_associations':'logical_associations','cpms_terminology_matches':'terminology','bpor_terminology_matches':'terminology','canonical_concepts':'canonical_concepts','specialty_assignment_context':'specialty_scope','rule_context_complete':'completeness','candidate_join_requirements':'join_requirements','query_guidance':'query_guidance'}

def inventory(obj):
    out=defaultdict(dict)
    def walk(v,p=''):
        if isinstance(v,dict):
            for k,w in v.items():
                q=p+'/'+k.replace('~','~0').replace('/','~1')
                if q in APPROVED: continue
                if k in GROUPS: out[GROUPS[k]][q]=compact(w)
                if p=='/selection_metadata': out['retained_metadata'][q]=compact(w)
                walk(w,q)
        elif isinstance(v,list):
            for i,w in enumerate(v): walk(w,p+'/'+str(i))
    walk(obj)
    return out

def diff(a,b,p=''):
    if type(a)!=type(b): return [(p,'changed')]
    if isinstance(a,dict):
        rows=[]
        for k in sorted(a.keys()|b.keys()):
            q=p+'/'+k.replace('~','~0').replace('/','~1')
            if k not in b: rows.append((q,'removed'))
            elif k not in a: rows.append((q,'added'))
            else: rows.extend(diff(a[k],b[k],q))
        return rows
    if isinstance(a,list):
        if len(a)!=len(b): return [(p,'changed')]
        return [d for i,(x,y) in enumerate(zip(a,b)) for d in diff(x,y,p+'/'+str(i))]
    return [] if a==b else [(p,'changed')]

def assess(case_id,obj):
    raw=compact(obj); r=optimise_context(raw,experimental=True); projected=json.loads(r.llm_context)
    changes=diff(obj,projected); unexpected=[d for d in changes if d[1]!='removed' or d[0] not in APPROVED]
    before,after=inventory(obj),inventory(projected); dims={}
    for name in sorted(set(GROUPS.values())|{'retained_metadata'}):
        a,b=before[name],after[name]; matched=sum(p in b and b[p]==v for p,v in a.items())
        dims[name]={'original':len(a),'preserved':matched,'added':len(b.keys()-a.keys()),'passed':a==b,'coverage':'observed' if a or b else 'not_observed'}
    passed=not unexpected and set(r.excluded_paths)=={p for p,t in changes if t=='removed'} and all(d['passed'] for d in dims.values()) and compact(obj)==raw
    return dict(id=case_id,passed=passed,dimensions=dims,excluded_paths=r.excluded_paths,unexpected_changes=unexpected,original=len(raw),projected=len(r.llm_context))

def main():
    root=Path(__file__).resolve().parents[1]; p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=root/'data/semantic_context_size_baseline.json'); p.add_argument('--output',type=Path,default=root/'data/semantic_context_preservation_results.json'); a=p.parse_args()
    if a.input.resolve()==a.output.resolve(): p.error('Input and output must differ')
    source=a.input.read_bytes(); cases=json.loads(source)['results']; ids=[c['id'] for c in cases]
    if len(ids)!=12 or set(ids)!={f'{prefix}{i:02}' for prefix in ('CP','BP') for i in range(1,7)}: raise ValueError('Expected 12 distinct CPMS/BPoR baseline scenarios')
    rows=[assess(c['id'],c['selected_context']) for c in cases]
    synthetic=assess('SP13',{'database':'CPMS','logical_associations':[{'id':'association'}],'cpms_terminology_matches':[{'original':'Cancer'}],'bpor_terminology_matches':[{'original':'cancer'}],'specialty_assignment_context':{'resolved':False},'tables':[{'selected_metrics':['keep'],'validation_rules':[{'rule_id':'R','mandatory':True,'applies_when':{'intent':'x'}}]}],'selection_metadata':{'selected_metrics':['omit'],'rule_context_complete':False,'unknown_field':{'keep':True}}})
    aggregate={}
    for name in rows[0]['dimensions']:
        n=sum(r['dimensions'][name]['original'] for r in rows); m=sum(r['dimensions'][name]['preserved'] for r in rows); added=sum(r['dimensions'][name]['added'] for r in rows)
        aggregate[name]=dict(original=n,preserved=m,added=added,percent=100*m/n if n else None)
    unchanged=a.input.read_bytes()==source
    for r in rows+[synthetic]: print(r['id'], 'PASSED' if r['passed'] else 'FAILED', '| excluded',len(r['excluded_paths']),'| unexpected',len(r['unexpected_changes']))
    for k,v in aggregate.items(): print(k, f"{v['preserved']}/{v['original']}" if v['original'] else 'NOT OBSERVED', '| added',v['added'])
    total=14; passed=sum(r['passed'] for r in rows)+synthetic['passed']+unchanged
    report=dict(total=total,passed=passed,gaps=total-passed,source_sha256=hashlib.sha256(source).hexdigest(),source_unchanged=unchanged,original_characters=sum(r['original'] for r in rows),projected_characters=sum(r['projected'] for r in rows),inventory=aggregate,results=rows,synthetic=synthetic)
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(report,indent=2),encoding='utf-8'); print('Total:',total,'Passed:',passed,'Gaps:',total-passed); print('Report:',a.output); return int(passed!=total)
if __name__=='__main__': raise SystemExit(main())
