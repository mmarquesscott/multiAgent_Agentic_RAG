"""Read-only audit of selected contexts; candidate savings are not permission to omit content."""
import argparse
import hashlib
import json
from collections import defaultdict, Counter
from pathlib import Path


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def walk(value, path=()):
    yield path, value
    if isinstance(value, dict):
        for key, child in value.items():
            yield from walk(child, path + (key,))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield from walk(child, path + (i,))


def pointer(path):
    return '/' + '/'.join(str(x).replace('~','~0').replace('/','~1') for x in path) if path else ''


def audit(case, limit):
    ctx = case['selected_context']
    size = len(compact(ctx))
    texts = defaultdict(list)
    rules, fields = [], []
    for path, value in walk(ctx):
        if path:
            fields.append({'path': pointer(path), 'characters': len(compact(value)), 'type': type(value).__name__})
        if isinstance(value, str) and len(value.strip()) >= 40:
            texts[value].append(pointer(path))
        if isinstance(value, dict) and isinstance(value.get('rule_id'), str):
            status = value.get('applicability')
            if status not in ('applicable','not_applicable','unknown','unconditional'):
                status = 'unassessed'  # absence of annotation is not evidence of non-applicability
            rules.append({'path': pointer(path), 'rule_id': value['rule_id'], 'mandatory': value.get('mandatory'), 'applicability': status, 'conditional': bool(value.get('applies_when') or value.get('applies_to')), 'characters': len(compact(value))})
    duplicates = [{'text': t, 'paths': paths, 'repeated_value_characters': (len(paths)-1)*len(compact(t))} for t, paths in texts.items() if len(paths)>1]
    duplicates.sort(key=lambda d: -d['repeated_value_characters'])
    meta = ctx.get('selection_metadata', {})
    # Only inventory candidates; no production projection or deletion is authorised.
    candidates = ('selection_method','available_rule_groups','candidate_rule_groups','intent_mapped_rule_groups','intent_mapped_columns','intent_mapped_metrics','selected_metrics')
    savings = {}
    for key in candidates:
        if key in meta:
            trial = json.loads(compact(ctx))
            del trial['selection_metadata'][key]
            savings[key] = size-len(compact(trial))
    trial = json.loads(compact(ctx))
    for key in savings:
        del trial['selection_metadata'][key]
    projected = len(compact(trial))
    return {'id':case['id'],'database':case['database'],'question':case['question'],'compact_characters':size,'excess':max(0,size-limit),'largest_nested_fields':sorted(fields,key=lambda f:-f['characters'])[:30],'exact_repeated_text':duplicates,'rule_inventory':rules,'rule_applicability_counts':dict(Counter(r['applicability'] for r in rules)),'metadata_candidate_savings':savings,'hypothetical_metadata_only_characters':projected,'hypothetical_savings':size-projected,'protected_metadata_keys':[k for k in meta if k not in savings],'selected_context_sha256':hashlib.sha256(compact(ctx).encode()).hexdigest()}


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=root/'data'/'semantic_context_size_baseline.json')
    p.add_argument('--output',type=Path,default=root/'data'/'semantic_context_redundancy_results.json')
    p.add_argument('--limit',type=int,default=20000)
    a=p.parse_args()
    if a.input.resolve()==a.output.resolve(): p.error('Input and output must differ')
    raw=a.input.read_bytes(); source=json.loads(raw)
    rows=[audit(c,a.limit) for c in source['results']]
    report={'source_sha256':hashlib.sha256(raw).hexdigest(),'limit':a.limit,'total':len(rows),'total_compact_characters':sum(r['compact_characters'] for r in rows),'oversized':sum(r['excess']>0 for r in rows),'hypothetical_oversized':sum(r['hypothetical_metadata_only_characters']>a.limit for r in rows),'results':rows}
    for r in rows:
        print(f"{r['id']}: {r['compact_characters']} chars | exact repeated text groups {len(r['exact_repeated_text'])} | metadata candidate savings {r['hypothetical_savings']} | hypothetical size {r['hypothetical_metadata_only_characters']}")
        print('  Rule applicability:',r['rule_applicability_counts'])
        print('  Largest fields:',[(f['path'],f['characters']) for f in r['largest_nested_fields'][:5]])
    for k in ('total','total_compact_characters','oversized','hypothetical_oversized'): print(f'{k}: {report[k]}')
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print('Report:',a.output)

if __name__=='__main__': main()
