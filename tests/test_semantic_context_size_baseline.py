"""Read-only size audit of the existing 12-case selector experiment report."""
import argparse
import json
from collections import Counter
from pathlib import Path
import hashlib


def render(obj, compact=False):
    return json.dumps(obj, ensure_ascii=False, default=str, **({'separators': (',', ':')} if compact else {'indent': 2}))


def walk(obj, path='$'):
    if isinstance(obj, dict):
        yield path, obj
        for key, value in obj.items():
            yield from walk(value, f'{path}.{key}')
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from walk(value, f'{path}[{i}]')


def analyse(report, limit=20000):
    rows = []
    for case in report['results']:
        ctx = case['selected_context']
        raw = render(ctx)
        compact = render(ctx, True)
        rules = [{'path': p, 'rule_id': v['rule_id'], 'mandatory': v.get('mandatory'), 'definition': v} for p,v in walk(ctx) if isinstance(v.get('rule_id'), str)]
        counts = Counter(r['rule_id'] for r in rules)
        exact = Counter(render(r['definition'], True) for r in rules)
        sections = {k: len(render({k:v}))-2 for k,v in ctx.items()}
        # Each standalone object contributes its interior; commas and outer braces are overhead.
        overhead = len(raw)-sum(sections.values())
        row = dict(id=case['id'], database=case['database'], question=case['question'], baseline_characters=case['baseline_characters'], intent_characters=case['intent_characters'], reconstructed_characters=len(raw), length_matches_report=len(raw)==case['intent_characters'], compact_characters=len(compact), whitespace_savings=len(raw)-len(compact), exceeds_limit=len(raw)>limit, compact_exceeds_limit=len(compact)>limit, section_characters=sections, serialization_overhead=overhead, estimated_tokens_chars_div_4=round(len(raw)/4), rule_occurrences=rules, repeated_rule_ids={k:v for k,v in counts.items() if v>1}, identical_rule_repetitions=sum(v-1 for v in exact.values()), selected_columns={t['table']:[c['name'] for c in t['columns']] for t in ctx.get('tables',[])}, relationships=ctx.get('relationships',[]), logical_associations=ctx.get('logical_associations',[]), selected_context=ctx)
        assert json.loads(compact)==ctx
        rows.append(row)
    return dict(total=len(rows), limit=limit, exceeds_limit=sum(r['exceeds_limit'] for r in rows), compact_exceeds_limit=sum(r['compact_exceeds_limit'] for r in rows), length_mismatches=sum(not r['length_matches_report'] for r in rows), total_characters=sum(r['reconstructed_characters'] for r in rows), total_compact_characters=sum(r['compact_characters'] for r in rows), results=rows)


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=root/'data'/'actual_semantic_context_integration_results.json')
    p.add_argument('--output',type=Path,default=root/'data'/'semantic_context_size_baseline.json')
    args=p.parse_args()
    if args.input.resolve()==args.output.resolve(): p.error('Input and output must differ')
    source=args.input.read_bytes()
    report=analyse(json.loads(source))
    report['source_sha256']=hashlib.sha256(source).hexdigest()
    report['source_file']=str(args.input)
    for r in report['results']:
        print(f"{r['id']}: {r['baseline_characters']} -> {r['reconstructed_characters']} chars | compact {r['compact_characters']} | repeated IDs {len(r['repeated_rule_ids'])}")
        print('  Largest sections:', sorted(r['section_characters'].items(),key=lambda x:-x[1])[:3])
    for k in ('total','exceeds_limit','compact_exceeds_limit','length_mismatches','total_characters','total_compact_characters'): print(f'{k}: {report[k]}')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(render(report),encoding='utf-8')
    print(f'Report: {args.output}')
    return int(report['length_mismatches']>0)

if __name__=='__main__': raise SystemExit(main())
