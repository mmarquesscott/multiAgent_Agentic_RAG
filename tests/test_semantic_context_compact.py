"""Compare compact selector against the backed-up formatted selector."""
import json
from pathlib import Path
from src.utils.semantic_context_selector import SemanticContextSelector
from src.utils.semantic_context_selector_before_compact import SemanticContextSelector as BaselineSelector
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from tests.test_actual_semantic_context_integration import CASES


def main():
    root = Path(__file__).resolve().parents[1]
    selectors = {db: (BaselineSelector(root / 'data/semantic_layers' / name),
                      SemanticContextSelector(root / 'data/semantic_layers' / name))
                 for db, name in [('CPMS', 'cpms_semantic_layer.json'), ('BPoR', 'bpor_semantic_layer.json')]}
    identifier = QuestionIntentIdentifier()
    results = []
    for case_id, db, q, norm, *_ in CASES:
        old, new = selectors[db]
        intent = identifier.identify(q, db, norm)
        for phase, kwargs in [('unenriched', {}), ('intent_enriched', {'intent_context': intent})]:
            a, b = old.get_context(q, **kwargs), new.get_context(q, **kwargs)
            equivalent = json.loads(a) == json.loads(b)
            exact_compact = b == json.dumps(json.loads(a), separators=(',', ':'), ensure_ascii=False, default=str)
            passed = equivalent and exact_compact and len(b) <= len(a)
            results.append(dict(id=case_id, database=db, phase=phase, original_characters=len(a), compact_characters=len(b), equivalent=equivalent, exact_compact=exact_compact, passed=passed))
            print(f'{case_id} {phase}: {"PASSED" if passed else "GAP"} | {len(a)} -> {len(b)} chars')
    enriched = [r for r in results if r['phase'] == 'intent_enriched']
    summary = dict(total=len(results), passed=sum(r['passed'] for r in results), gaps=sum(not r['passed'] for r in results), original_characters=sum(r['original_characters'] for r in enriched), compact_characters=sum(r['compact_characters'] for r in enriched), exceeds_limit=sum(r['original_characters'] > 20000 for r in enriched), compact_exceeds_limit=sum(r['compact_characters'] > 20000 for r in enriched), results=results)
    out = root / 'data/semantic_context_compact_results.json'
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    for k,v in summary.items():
        if k != 'results': print(f'{k}: {v}')
    print(f'Report: {out}')
    return summary['gaps'] == 0

if __name__ == '__main__':
    raise SystemExit(0 if main() else 1)
