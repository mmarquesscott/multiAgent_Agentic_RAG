"""Offline projection checks against saved baseline contexts; no SQL or LLM."""
import argparse
import json
from pathlib import Path
from src.utils.semantic_context_optimiser import optimise_context, compact

KEYS = ('selection_method','available_rule_groups','candidate_rule_groups','intent_mapped_rule_groups','intent_mapped_columns','intent_mapped_metrics','selected_metrics')

def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=root/'data/semantic_context_size_baseline.json')
    p.add_argument('--output', type=Path, default=root/'data/semantic_context_optimiser_results.json')
    a = p.parse_args()
    if a.input.resolve()==a.output.resolve(): p.error('Input and output must differ')
    source = a.input.read_bytes(); cases=json.loads(source)['results']
    rows=[]
    for c in cases:
        original=compact(c['selected_context']); expected=json.loads(original)
        meta=expected.get('selection_metadata', {})
        paths=tuple('/selection_metadata/'+k for k in KEYS if k in meta)
        for k in KEYS: meta.pop(k,None)
        r=optimise_context(original,experimental=True)
        checks={'projection':json.loads(r.llm_context)==expected,'paths':r.excluded_paths==paths,'default_preserves':optimise_context(original).llm_context==original,'sizes':r.original_characters==len(original) and r.projected_characters==len(r.llm_context) and r.savings>=0,'limit':r.exceeds_limit==(len(r.llm_context)>20000),'source_unchanged':compact(c['selected_context'])==original,'idempotent':optimise_context(r.llm_context,experimental=True).llm_context==r.llm_context}
        rows.append(dict(id=c['id'],passed=all(checks.values()),checks=checks,original=r.original_characters,projected=r.projected_characters,savings=r.savings,exceeds_limit=r.exceeds_limit,excluded_paths=r.excluded_paths))
        print(f"{c['id']}: {'PASSED' if all(checks.values()) else 'FAILED'} | {r.original_characters} -> {r.projected_characters} | savings {r.savings}")
    edge={}
    for name,raw in [('invalid_json','{'),('duplicate_keys','{"a":1,"a":2}'),('invalid_metadata','{"selection_metadata":null}'),('non_object','[]')]:
        try: optimise_context(raw,experimental=True); edge[name]=False
        except ValueError: edge[name]=True
    raw=compact({'tables':[{'selected_metrics':['keep']}],'selection_metadata':{'selected_metrics':['omit'],'rule_context_complete':False,'unknown_key':'keep'}})
    r=optimise_context(raw,experimental=True)
    edge['nested_and_unknown_preserved']=json.loads(r.llm_context)=={'tables':[{'selected_metrics':['keep']}],'selection_metadata':{'rule_context_complete':False,'unknown_key':'keep'}}
    edge['boundary']=not optimise_context('{}',limit=2).exceeds_limit and optimise_context('{}',limit=1).exceeds_limit
    edge['source_file_unchanged']=a.input.read_bytes()==source
    report=dict(total=len(rows)+len(edge),passed=sum(r['passed'] for r in rows)+sum(edge.values()),original_characters=sum(r['original'] for r in rows),projected_characters=sum(r['projected'] for r in rows),oversized=sum(r['exceeds_limit'] for r in rows),edge_checks=edge,results=rows)
    report['gaps']=report['total']-report['passed']
    for k,v in report.items():
        if k!='results': print(f'{k}: {v}')
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Report:',a.output); return int(report['gaps']>0)
if __name__=='__main__': raise SystemExit(main())
