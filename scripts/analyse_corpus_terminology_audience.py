"""Offline E3c audience extension; preserves original results."""
import argparse, csv, json, re, runpy, statistics
from pathlib import Path
from urllib.parse import urlsplit
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
BASE=Path(__file__).with_name('analyse_corpus_terminology.py')
base=runpy.run_path(str(BASE))
sha,pattern,ratio,write_csv=[base[k] for k in ('sha','pattern','ratio','write_csv')]
PUBLIC='general_public'; PRO='research_professionals'
SOURCES={'bepartofresearch.nihr.ac.uk':PUBLIC,'www.gov.uk':PRO,'www.hra.nhs.uk':PRO,'sites.google.com/nihr.ac.uk/pof':PRO,'sites.google.com/nihr.ac.uk/pof-support-pages':PRO}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,default=ROOT/'data/website_chunks.json')
    p.add_argument('--original-results',type=Path,default=ROOT/'data/evaluation/corpus_terminology')
    p.add_argument('--output',type=Path,default=ROOT/'data/evaluation/corpus_terminology/audience')
    a=p.parse_args()
    for path,h in [(a.corpus,'24c37c4e19bc396846c5bdef441417300d24aeaaf62e6273d94976bede8f7eb0'),(BASE,'b5ff165a717ddd3b161f84d1504ae2caf024f3b0530737ccc20ae4337cfbd5f6')]:
        if sha(path)!=h: raise ValueError(f'Frozen hash mismatch: {path}')
    original=a.original_results/'corpus_terminology.csv'
    with original.open(encoding='utf-8-sig',newline='') as f: old=list(csv.DictReader(f))
    if len(old)!=195 or len({(r['acronym'],r['full_term']) for r in old})!=195: raise ValueError('Invalid pair list')
    corpus={}
    for c in json.loads(a.corpus.read_text(encoding='utf-8')):
        u=urlsplit(c['source']); s=u.netloc
        if s=='sites.google.com': s+='/'+'/'.join(u.path.strip('/').split('/')[:2])
        n=c['metadata']['token_count']; v=(c['content'],SOURCES[s],n)
        if type(n) is not int or n<=0: raise ValueError('Invalid token count')
        if c['chunk_id'] in corpus and corpus[c['chunk_id']]!=v: raise ValueError('Conflicting duplicate')
        corpus[c['chunk_id']]=v
    groups={g:[v for v in corpus.values() if v[1]==g] for g in (PUBLIC,PRO)}
    if [len(groups[g]) for g in (PUBLIC,PRO)]!=[925,4396]: raise ValueError('Unexpected group sizes')
    rows=[]; summaries=[]; shared=[]
    for g,docs in groups.items():
        tokens=sum(v[2] for v in docs); sa=set(); sf=set(); ca=set(); cf=set()
        for r in old:
            ab,full=r['acronym'],r['full_term']; amb=r['ambiguous']=='True'
            ap,fp=pattern(ab),pattern(full,re.I); na=nf=oa=of=both=0
            for i,(txt,_,_) in enumerate(docs):
                fs=list(fp.finditer(txt)); aa=[m for m in ap.finditer(txt) if not any(m.start()<n.end() and n.start()<m.end() for n in fs)]
                na+=len(aa); nf+=len(fs); oa+=bool(aa and not fs); of+=bool(fs and not aa); both+=bool(aa and fs)
                if not amb:
                    sa.update((i,m.start(),m.end()) for m in aa); sf.update((i,m.start(),m.end()) for m in fs)
                    if aa: ca.add(i)
                    if fs: cf.add(i)
            rows.append(dict(audience=g,acronym=ab,full_term=full,ambiguous=amb,chunks=len(docs),tokens=tokens,acronym_occurrences=na,full_term_occurrences=nf,acronym_only_chunks=oa,full_term_only_chunks=of,both_chunks=both,neither_chunks=len(docs)-oa-of-both,acronym_proportion=ratio(na,na+nf),acronym_per_1000_tokens=1000*na/tokens,full_term_per_1000_tokens=1000*nf/tokens))
        summaries.append(dict(audience=g,chunks=len(docs),tokens=tokens,acronym_occurrences=len(sa),full_term_occurrences=len(sf),acronym_per_1000_tokens=1000*len(sa)/tokens,full_term_per_1000_tokens=1000*len(sf)/tokens,acronym_proportion=ratio(len(sa),len(sa)+len(sf)),chunks_with_acronym=len(ca),percent_chunks_with_acronym=100*len(ca)/len(docs),chunks_with_full_term=len(cf),percent_chunks_with_full_term=100*len(cf)/len(docs)))
    lookup={(r['audience'],r['acronym'],r['full_term']):r for r in rows}
    for r in old:
        ab,full=r['acronym'],r['full_term']; x,y=[lookup[g,ab,full] for g in (PUBLIC,PRO)]
        for k in ('acronym_occurrences','full_term_occurrences','acronym_only_chunks','full_term_only_chunks','both_chunks','neither_chunks'):
            if x[k]+y[k]!=int(r[k]): raise ValueError(f'Original count mismatch: {ab} {full} {k}')
        if x['ambiguous'] or x['acronym_proportion'] is None or y['acronym_proportion'] is None: continue
        shared.append(dict(acronym=ab,full_term=full,public_acronym_occurrences=x['acronym_occurrences'],public_full_term_occurrences=x['full_term_occurrences'],professional_acronym_occurrences=y['acronym_occurrences'],professional_full_term_occurrences=y['full_term_occurrences'],public_acronym_proportion=x['acronym_proportion'],professional_acronym_proportion=y['acronym_proportion'],difference_percentage_points=100*(y['acronym_proportion']-x['acronym_proportion'])))
    d=[r['difference_percentage_points'] for r in shared]
    report=dict(validation='PASS',audiences=summaries,shared_unambiguous_pairs=len(d),professional_higher=sum(v>1e-10 for v in d),public_higher=sum(v< -1e-10 for v in d),equal=sum(abs(v)<=1e-10 for v in d),mean_shared_difference_pp=statistics.mean(d),median_shared_difference_pp=statistics.median(d),input_hashes={str(p):sha(p) for p in [a.corpus,BASE,original,Path(__file__)]},limitations=['Researcher-supplied audience labels; one public website, confounding source, topic and audience.','Stored token counts; overlapping chunks can repeat text.','Aggregate counts exclude flagged ambiguous pairs and deduplicate identical spans within each form; distinct overlapping spans may remain. Dictionary surface matches, not all abbreviations or independent concept mentions.','Shared pairs observed in either form in both groups; low-frequency pairs retained. Descriptive unweighted comparison, no causal or significance inference.'])
    a.output.mkdir(parents=True,exist_ok=True)
    for name,data in [('audience_summary.csv',summaries),('audience_terminology.csv',rows),('audience_shared_terminology.csv',shared)]: write_csv(a.output/name,data)
    (a.output/'audience_analysis_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
