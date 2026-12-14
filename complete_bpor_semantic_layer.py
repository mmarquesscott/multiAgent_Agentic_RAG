"""Enrich BPoR semantic metadata without modifying the source JSON or database."""
import argparse
import json
import sqlite3
from pathlib import Path
from collections import Counter

DOMAINS = {
 'recruitment_status': ('RS', 'Status describes the dataset snapshot, not live or historical recruitment.', "Use exact LOWER(TRIM(status)) comparisons; distinguish literal not recruiting from all non-recruiting statuses.", 'Check exact status predicates and do not infer historical or site-level recruitment.'),
 'study_type': ('ST', 'Study type is distinct from study design and phase; combined types require an explicit inclusion policy.', 'Use normalized studyType labels and state whether combined types and patient registries are included.', 'Check inclusion policy and ensure combined studies are not silently double counted.'),
 'clinical_phase': ('PH', 'Combined phases differ from exclusive single phases.', 'Use exact normalized phase labels from value_mappings; distinguish unknown and not applicable.', 'Check Roman and Arabic variants and whether combined phases are requested.'),
 'participant_eligibility': ('EL', 'Recorded sex and age restrictions are not proof of individual eligibility.', 'Distinguish female-only from female-eligible; do not interpret missing age bounds or sentinel values without confirmation.', 'Check sex inclusion policy, age units and missing bounds; do not guarantee eligibility.'),
 'clinical_classification': ('CL', 'Observed category-condition relationships are not synonyms or clinical equivalence.', 'Use exact normalized categories for category questions; retain condition and title evidence for disease-specific textual candidates.', 'Do not report keyword candidate counts as verified clinical counts without adequate evidence.'),
 'recruitment_geography': ('GE', 'UK recruitment scope includes constituent nations; generic UK does not establish a specific nation.', 'Match complete trimmed semicolon-separated country tokens; for UK scope include United Kingdom, England, Scotland, Wales and Northern Ireland.', 'Check country token boundaries and distinguish geography from site counts or actual recruitment.'),
 'funding_and_sponsorship': ('FU', 'Recorded funder and sponsor are different roles; NIHR support does not necessarily mean NIHR funding.', 'Use studyFundedBy for funding; NIHR name variants are candidate matching terms, not an exhaustive validated organisation mapping.', 'Check funding field and qualify textual matches; do not confuse NICE with NIHR.'),
 'temporal_interpretation': ('TM', 'UK financial years run April to March; recorded dates do not establish actual events without source confirmation.', 'Use the requested date field and inclusive start/exclusive end. FY 2025/26 is 2025-04-01 to 2026-04-01 exclusive; quarters start April, July, October and January. Use explicit reference dates.', 'Check date dimension, boundaries, valid dates and planned versus actual interpretation.'),
 'publications_and_results': ('PR', 'Publication references may describe protocols rather than results.', 'Distinguish resultReport from publications; check nonblank values and known placeholders; identify explicit results labels when required.', 'Do not infer absence of published results from missing database references or infer findings from links.'),
 'study_identification': ('ID', 'One row per internal registered study record, not necessarily one unique real-world study.', 'Use COUNT(*) for study records and trialIdentifyingNumber for external registry identifiers.', 'Check grain and distinguish registry identifiers from internal identifiers.'),
 'source_systems': ('SO', 'CPMS, ISRCTN and CT.gov are contributing source systems with different completeness.', 'Use TRIM(sourceName) for grouping; use all relevant records as completeness denominator.', 'Check source scope and do not treat missing source attributes as zero.'),
}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=Path('data/semantic_layers/bpor_semantic_layer.json'))
    ap.add_argument('--database',type=Path,default=Path('data/BPoR_RAG.db'))
    ap.add_argument('--output',type=Path,default=Path('data/semantic_layers/bpor_semantic_layer_enriched.json'))
    ap.add_argument('--report',type=Path,default=Path('data/semantic_layers/bpor_semantic_layer_validation_report.json'))
    a=ap.parse_args()
    paths=[p.resolve() for p in (a.input,a.database,a.output,a.report)]
    if len(set(paths))!=4 or a.output.exists() or a.report.exists():
        ap.error('Use distinct paths and new output/report filenames; existing files are never overwritten.')
    d=json.loads(a.input.read_text(encoding='utf-8-sig'))
    cols=next(t['columns'] for t in d['tables'] if t['table']=='studyBPoR')
    c={x['name']:x for x in cols}
    errors=[]
    if len(c)!=len(cols): errors.append('Duplicate column definitions')
    if len(cols)!=50: errors.append(f'Expected 50 semantic columns, found {len(cols)}')
    with sqlite3.connect(a.database.resolve().as_uri()+'?mode=ro',uri=True) as db:
        physical={r[1]:r[2].upper() for r in db.execute('PRAGMA table_info(studyBPoR)')}
        if set(c)!=set(physical): errors.append(f'Column differences: missing={sorted(set(physical)-set(c))}; extra={sorted(set(c)-set(physical))}')
        for n in set(c)&set(physical):
            if c[n]['data_type'].upper()!=physical[n]: errors.append(f'Type mismatch: {n}')
        profiles={}
        for n in ('status','studyType','phase','participantsSex','sourceName','category'):
            profiles[n]={r[0]:r[1] for r in db.execute(f'SELECT LOWER(TRIM("{n}")), COUNT(*) FROM studyBPoR GROUP BY 1') if r[0] is not None}
        total=db.execute('SELECT COUNT(*) FROM studyBPoR').fetchone()[0]
    mappings={
      'status':{'not recruiting status':['not recruiting'],'not currently recruiting':['not recruiting','completed','stopped']},
      'studyType':{'exclusively interventional':['interventional'],'includes interventional':['interventional','observational and interventional'],'exclusively observational':['observational'],'includes observational':['observational','observational [patient registry]','observational and interventional'],'expanded access':['expanded access','expanded_access']},
      'participantsSex':{'female only':['female'],'male only':['male'],'female eligible':['female','all','both','female / male'],'male eligible':['male','all','both','female / male'],'both sexes eligible':['all','both','female / male']},
      'phase':{'exclusive phase 3':['phase 3','phase iii','phase3,'],'includes phase 3':['phase 3','phase iii','phase3,','phase 2/phase 3','phase ii/iii','phase2, phase3,','phase iii/iv']},
      'sourceName':{'clinicaltrials.gov':['ct.gov'],'isrctn':['isrctn'],'cpms':['cpms']},
      'category':{'oncology':['cancer'],'cardiovascular category':['heart and circulation'],'respiratory category':['chest and breathing issues']},
    }
    for i,roman in enumerate(('i','ii','iii','iv'),1):
        mappings['phase'][f'exclusive phase {i}']=[f'phase {i}',f'phase {roman}',f'phase{i},']
    for n, mapping in mappings.items():
        col=c[n]; col['normalisation_expression']=f'LOWER(TRIM({n}))'; col['case_sensitive']=False
        col['value_mappings']={**col.get('value_mappings',{}),**mapping}
        if n!='category': col['allowed_values']=sorted(v for v in profiles[n] if v)
        for alias, values in col['value_mappings'].items():
            for value in values:
                if value not in profiles[n]: errors.append(f'Unobserved mapping: {n}: {alias} -> {value}')
    c['category']['invalid_values']=['categoriser_blank','']
    c['category']['mapping_scope']='Proposed reporting-category mappings only; not clinical equivalence.'
    c['studyType']['mapping_scope']='Proposed evaluation policy; confirm inclusion of patient registries and combined types with domain experts.'
    c['participantsSex']['mapping_scope']='Recorded sex classification only; not full eligibility.'
    c['studyFundedBy']['candidate_terms']=['NIHR','National Institute for Health Research','National Institute for Health and Care Research','National Institute of Health Research','National Insititute for Health Research']
    c['studyFundedBy']['mapping_scope']='Candidate textual variants; not exhaustive or independently validated.'
    for domain,(code,br,qr,vr) in DOMAINS.items():
        for section,prefix,field,rule in [('business_rules','BR','rule',br),('query_rules','QR','instruction',qr),('validation_rules','VR','validation',vr)]:
            group=d.setdefault(section,{}).setdefault(domain,{'description':domain.replace('_',' ').capitalize(),'rules':[]})
            rid=f'BPOR-{prefix}-{code}-01'
            if not any(r.get('rule_id')==rid for r in group['rules']):
                group['rules'].append({'rule_id':rid,'name':domain.replace('_',' ').capitalize(),field:rule})
    for r in d['query_rules']['sample_size']['rules']:
        if r['rule_id']=='BPOR-QR-SS-14': r['instruction']+=' For data-quality audits, do not filter out the inconsistencies being investigated.' if 'data-quality audits' not in r['instruction'] else ''
    ids=[r['rule_id'] for section in ('business_rules','query_rules','validation_rules') for group in d[section].values() for r in group['rules']]
    errors.extend(f'Duplicate rule ID: {k}' for k,v in Counter(ids).items() if v>1)
    d['database']='BPoR'
    d.setdefault('data_quality',{})['categorical_profiles']={'description':'Observed normalized snapshot counts, not query answers or business approval.','total_records':total,'values':profiles}
    report={'passed':not errors,'database_columns':len(physical),'semantic_columns':len(cols),'rule_count':len(ids),'errors':errors,'limitations':['Mapping presence does not validate business meaning.','Age units, sentinel conventions, funding equivalence and clinical relevance require domain confirmation.','No LLM or Reflection Agent execution performed.']}
    a.report.parent.mkdir(parents=True,exist_ok=True)
    with a.report.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps(report,indent=2))
    if errors: raise SystemExit('Validation failed; enriched JSON not written.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f: json.dump(d,f,indent=2,ensure_ascii=False)
    print('Enriched semantic layer:',a.output)

if __name__=='__main__': main()
