"""Offline terminology preservation using current normalisation and selector."""
import json
from pathlib import Path
from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY
from src.retrieval.semantic_query_expander import SemanticQueryExpander
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.utils.semantic_context_selector import SemanticContextSelector
from src.utils.semantic_context_optimiser import optimise_context, compact

ROOT = Path(__file__).resolve().parents[1]
APPROVED = ('selection_method','available_rule_groups','candidate_rule_groups','intent_mapped_rule_groups','intent_mapped_columns','intent_mapped_metrics','selected_metrics')
CASES = [
 ('TP01','CPMS','How many Cancer studies?','cross_level_ambiguity'),
 ('TP02','CPMS','How many Breast Cancer studies?','subspecialty'),
 ('TP03','CPMS','How many Tuberculosis studies?','multi_parent'),
 ('TP04','CPMS','Studies without Cancer','negated'),
 ('TP05','CPMS','Find "Cancer Research Programme"','protected'),
 ('TP06','BPoR','Find studies in chest and breathing issues','clinical_category'),
 ('TP07','BPoR','Find studies for type 2 diabetes','clinical_condition'),
 ('TP08','BPoR','Find studies without cancer','negated'),
 ('TP09','BPoR','Find "Cancer Research Programme"','protected'),
 ('TP10','BPoR','Find diabetes studies','category_condition'),
]

def coverage(matches, kind):
    types={m.get('semantic_type') for m in matches}
    if kind=='multi_parent': return len({m.get('parent_specialty_id') for m in matches if m.get('parent_specialty_id') is not None})>1
    if kind=='category_condition': return {'clinical_category','clinical_condition'} <= types
    if kind=='subspecialty': return any(m.get('semantic_type')==kind and m.get('parent_specialty_id') is not None for m in matches)
    if kind in ('clinical_category','clinical_condition'): return kind in types
    return any(m.get(kind) is True for m in matches)

def main():
    expander=SemanticQueryExpander(DOMAIN_TERMINOLOGY)
    identifier=QuestionIntentIdentifier()
    selectors={db:SemanticContextSelector(ROOT/'data/semantic_layers'/f'{db.lower()}_semantic_layer.json') for db in ('CPMS','BPoR')}
    rows=[]
    for cid,db,q,kind in CASES:
        n=expander.expand(q)
        key=db.lower()+'_terminology_matches'
        rulekey='cpms_terminology_interpretation_rules' if db=='CPMS' else 'terminology_interpretation_rules'
        matches=n[key]
        intent=identifier.identify(q,db,normalized_question=n['expanded_query'],canonical_concepts=n['canonical_concepts'],bpor_terminology_matches=n['bpor_terminology_matches'],cpms_terminology_matches=n['cpms_terminology_matches'])
        raw=selectors[db].get_context(q,canonical_concepts=n['canonical_concepts'],intent_context=intent,bpor_terminology_matches=n['bpor_terminology_matches'],cpms_terminology_matches=n['cpms_terminology_matches'])
        before=json.loads(raw)
        result=optimise_context(raw,experimental=True)
        after=json.loads(result.llm_context)
        expected=json.loads(raw)
        removed=[]
        for k in APPROVED:
            if k in expected.get('selection_metadata',{}):
                del expected['selection_metadata'][k]; removed.append('/selection_metadata/'+k)
        checks={'coverage':coverage(matches,kind),'selector_matches':bool(matches) and before.get(key)==matches,'projection_matches':bool(before.get(key)) and before.get(key)==after.get(key),'interpretation_rules':bool(before.get(rulekey)) and before.get(rulekey)==after.get(rulekey),'whole_projection':compact(expected)==compact(after),'trace':set(removed)==set(result.excluded_paths),'route_isolation':('bpor_terminology_matches' if db=='CPMS' else 'cpms_terminology_matches') not in before}
        row=dict(id=cid,database=db,question=q,coverage_target=kind,checks=checks,passed=all(checks.values()),match_count=len(matches),matches=matches,original=result.original_characters,projected=result.projected_characters,exceeds_limit=result.exceeds_limit,excluded_paths=result.excluded_paths)
        rows.append(row); print(cid,'PASSED' if row['passed'] else 'FAILED',checks,'| matches',len(matches),'|',row['original'],'->',row['projected'])
    report=dict(total=len(rows),passed=sum(r['passed'] for r in rows),gaps=sum(not r['passed'] for r in rows),results=rows)
    output=ROOT/'data/terminology_context_preservation_results.json'; output.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print({k:v for k,v in report.items() if k!='results'},'Report:',output)
    return int(bool(report['gaps']))
if __name__=='__main__': raise SystemExit(main())
