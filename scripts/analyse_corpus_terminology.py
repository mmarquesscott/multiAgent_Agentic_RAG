"""Exploratory E3 corpus terminology analysis; standard library only."""
import argparse
import csv
import hashlib
import json
import re
import runpy
import statistics
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def pattern(s, flags=0):
    return re.compile(r'(?<!\w)' + r'\s+'.join(map(re.escape, s.split())) + r'(?!\w)', flags)

def abbreviation(s):
    letters = [c for c in s if c.isalpha()]
    return 2 <= len(letters) <= 18 and len(s.split()) <= 3 and sum(c.isupper() for c in letters) >= 2 and (s.isupper() or not any(c.isspace() for c in s))

def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def ratio(a,b):
    return a/b if b else None

def ranks(values):
    result = [0.0]*len(values)
    order = sorted(range(len(values)), key=values.__getitem__)
    i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]: j+=1
        for k in order[i:j]: result[k]=(i+j+1)/2
        i=j
    return result

def spearman(rows):
    x=[r['mean_acronym_proportion'] for r in rows]; y=[r['delta_ndcg_at_3'] for r in rows]
    return statistics.correlation(ranks(x),ranks(y)) if len(set(x))>1 and len(set(y))>1 else None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,default=ROOT/'data/website_chunks.json')
    p.add_argument('--terminology',type=Path,default=ROOT/'data/terminology/domain_terminology.py')
    p.add_argument('--e3a',type=Path,default=ROOT/'data/evaluation/semantic_retrieval/e3a_question_metrics.csv')
    p.add_argument('--e3b',type=Path,default=ROOT/'data/evaluation/semantic_retrieval_e3b/e3b_question_metrics.csv')
    p.add_argument('--output',type=Path,default=ROOT/'data/evaluation/corpus_terminology')
    a=p.parse_args()
    expected={a.corpus:'24c37c4e19bc396846c5bdef441417300d24aeaaf62e6273d94976bede8f7eb0',a.terminology:'ee679173f471c8d6ecf986e5e07d150b56bad294a00bbb8ba853247235dad7d0'}
    for path,h in expected.items():
        if sha(path)!=h: raise ValueError(f'Frozen input hash mismatch: {path}')
    corpus={}
    for c in json.loads(a.corpus.read_text(encoding='utf-8')):
        cid=c['chunk_id']; pair=(c['content'],c['source'])
        if cid in corpus and corpus[cid]!=pair: raise ValueError(f'Conflicting chunk: {cid}')
        corpus[cid]=pair
    if len(corpus)!=5321: raise ValueError('Expected 5321 unique chunks')
    dictionary=runpy.run_path(str(a.terminology))['DOMAIN_TERMINOLOGY']
    pairs={}; mappings=defaultdict(set)
    for entry in dictionary:
        full=entry['canonical_term']
        for ab in set(entry.get('acronyms',[])) | {v for v in entry.get('variants',[]) if abbreviation(v)}:
            if ab.casefold()==full.casefold(): continue
            pairs[(ab,full)]=bool(entry.get('ambiguous',False)); mappings[ab.casefold()].add(full.casefold())
    sources=defaultdict(list)
    for content,source in corpus.values():
        u=urlsplit(source); group=u.netloc
        if group=='sites.google.com': group += '/'+'/'.join(u.path.strip('/').split('/')[:2])
        sources[group].append(content)
    def count(ab,full,texts):
        ap=pattern(ab); fp=pattern(full,re.I); ao=fo=only_a=only_f=both=0
        for text in texts:
            fs=list(fp.finditer(text)); aa=[m for m in ap.finditer(text) if not any(m.start()<n.end() and n.start()<m.end() for n in fs)]
            na,nf=len(aa),len(fs); ao+=na; fo+=nf
            only_a+=bool(na and not nf); only_f+=bool(nf and not na); both+=bool(na and nf)
        return dict(total_chunks=len(texts),acronym_occurrences=ao,full_term_occurrences=fo,acronym_only_chunks=only_a,full_term_only_chunks=only_f,both_chunks=both,neither_chunks=len(texts)-only_a-only_f-both,acronym_chunks=only_a+both,full_term_chunks=only_f+both,acronym_proportion=ratio(ao,ao+fo),acronym_only_chunk_proportion=ratio(only_a,only_a+only_f+both))
    totals=[]; bysource=[]; lookup={}
    for (ab,full),flag in sorted(pairs.items()):
        meta=dict(acronym=ab,full_term=full,ambiguous=flag or len(mappings[ab.casefold()])>1)
        row={**meta,**count(ab,full,[v[0] for v in corpus.values()])}; totals.append(row); lookup[(ab,full)]=row
        for source,texts in sorted(sources.items()): bysource.append({**meta,'source_group':source,**count(ab,full,texts)})
    questions=[]; termrows=[]
    for experiment,path,n in [('E3a',a.e3a,59),('E3b',a.e3b,60)]:
        with path.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        if len(rows)!=n or len({r['question_id'] for r in rows})!=n: raise ValueError(f'Invalid {experiment} metrics')
        for r in rows:
            original=r['original_question']; expanded=r['expanded_query']; delta=float(r['delta_ndcg_at_3']); definition=bool(re.search(r'\b(?:stand for|acronym for)\b',original,re.I))
            matched=[]; eligible=[]
            for (ab,full),t in lookup.items():
                # Count only actual newly introduced acronym-parenthesis expansions.
                exp=pattern(ab+' ('+full+')',re.I)
                if len(exp.findall(expanded))<=len(exp.findall(original)): continue
                matched.append(ab+' = '+full)
                if not t['ambiguous'] and t['acronym_proportion'] is not None: eligible.append(t['acronym_proportion'])
                termrows.append(dict(experiment=experiment,question_id=r['question_id'],definition_candidate=definition,delta_ndcg_at_3=delta,**t))
            questions.append(dict(experiment=experiment,question_id=r['question_id'],category=r['category'],original_question=original,expanded_query=expanded,query_changed=original!=expanded,definition_candidate=definition,delta_ndcg_at_3=delta,expanded_acronyms='; '.join(matched),expanded_pair_count=len(matched),eligible_pair_count=len(eligible),mean_acronym_proportion=statistics.mean(eligible) if eligible else None))
    summary={}
    for experiment in ['E3a','E3b']:
        summary[experiment]={}
        for label,exclude in [('all_expanded',False),('excluding_definitions',True)]:
            subset=[r for r in questions if r['experiment']==experiment and r['mean_acronym_proportion'] is not None and (not exclude or not r['definition_candidate'])]
            summary[experiment][label]={'questions':len(subset),'spearman_rho':spearman(subset),'mean_delta':statistics.mean(r['delta_ndcg_at_3'] for r in subset) if subset else None}
    a.output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('corpus_terminology.csv',totals),('corpus_terminology_by_source.csv',bysource),('e3_question_terminology.csv',questions),('e3_expanded_terms.csv',termrows)]: write_csv(a.output/name,rows)
    report=dict(unique_chunks=len(corpus),dictionary_entries=len(dictionary),abbreviation_full_term_pairs=len(pairs),source_groups={k:len(v) for k,v in sources.items()},input_hashes={str(p):sha(p) for p in [a.corpus,a.terminology,a.e3a,a.e3b,Path(__file__)]},association=summary,limitations=['Exact case-sensitive abbreviation and case-insensitive canonical phrase counts; inferred abbreviation variants use a heuristic. Plurals and alternative full forms are not automatically included.','Ambiguous pairs are flagged and excluded from question-level association; other surface matches may still be ambiguous.','Counts are at deduplicated chunk level, not unique document mentions; overlapping chunks may repeat text.','Both-form chunks do not establish explicit definitions. Abbreviations embedded in the canonical phrase are excluded from abbreviation counts.','Association is exploratory, question-level, unweighted mean across distinct eligible expanded pairs; no causal or significance claim. Non-acronym expansions are excluded.'])
    (a.output/'corpus_terminology_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
