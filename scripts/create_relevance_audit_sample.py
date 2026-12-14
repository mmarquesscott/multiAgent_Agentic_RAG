"""Create a reproducible blinded relevance audit. No API calls."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

INPUTS = {
 'corpus': ('data/website_chunks.json','24c37c4e19bc396846c5bdef441417300d24aeaaf62e6273d94976bede8f7eb0'),
 'questions_a': ('data/evaluation_questions.json','c8ed30672f5550df01522cfb2fd7888d2b33f56dbb8ae1612a458c1e46263429'),
 'questions_b': ('data/evaluation/semantic_retrieval_questions.json','9bda2ea49fbaba2cc478ce2e4a709691a909193b5d5faab7f78aac0e92b72edb'),
 'judgements_a': ('data/evaluation/semantic_retrieval/e3_relevance_judgments.json','a466896562efd98bf738996797e69c59d7dd5375e370cb8ff2a23a553e0e510c'),
 'judgements_b': ('data/evaluation/semantic_retrieval_e3b/e3b_relevance_judgments.json','39641478f340266b2e7f13506787c277671e25958915d050cf579adf49f3475f'),
}
SEED=42
PER_STRATUM=15
PROMPT_HASH='d42ea7a396a1bed1fee6d098f68dca06432ca9b4e9d7ae1d7929c7d1e4c1005a'

def require(ok,msg):
    if not ok: raise ValueError(msg)

def digest(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def file_hash(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def unique_object(items):
    d={}
    for k,v in items:
        require(k not in d,'Duplicate JSON key: '+k); d[k]=v
    return d

def load(p): return json.loads(p.read_text(encoding='utf-8-sig'),object_pairs_hook=unique_object)
def order_key(stage,r):
    return digest(json.dumps([SEED,stage,r['experiment'],r['question_id'],r['chunk_id']],ensure_ascii=False,separators=(',',':')))

def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def create(paths,out):
    require(not out.exists() or not any(out.iterdir()),f'Output directory is not empty: {out}. Preserve existing audit; choose a new --output directory.')
    for k,p in paths.items(): require(file_hash(p)==INPUTS[k][1],f'Frozen input hash mismatch: {p}')
    chunks={}
    for r in load(paths['corpus']):
        cid=r['chunk_id']; content=r['content']
        require(cid not in chunks or chunks[cid]==content,f'Conflicting chunk: {cid}');chunks[cid]=content
    require(len(chunks)==5321,'Unexpected corpus size')
    population=[]; strata=[]; selected=[]
    for suffix,experiment,nq,nj in [('a','E3a',59,322),('b','E3b',60,221)]:
        qrows=load(paths['questions_'+suffix]);q={r['question_id']:r['question'] for r in qrows}
        require(len(qrows)==len(q)==nq,'Question count mismatch')
        j=load(paths['judgements_'+suffix]);require(len(j)==nj,'Judgement count mismatch')
        rows=[]; seen=set()
        for key,r in j.items():
            qid,cid=json.loads(key);pair=(qid,cid)
            require(pair not in seen,'Duplicate pair');seen.add(pair)
            expected=dict(question_id=qid,chunk_id=cid,question=q[qid],question_sha256=digest(q[qid]),chunk_sha256=digest(chunks[cid]),model='gpt-4.1-mini',temperature=0,prompt_sha256=PROMPT_HASH,origin='fresh_e3'+suffix)
            require(all(r.get(k)==v for k,v in expected.items()),f'Provenance mismatch: {pair}')
            require(type(r['relevance']) is int and r['relevance'] in (0,1,2) and bool(r['reason'].strip()),'Invalid judgement')
            rows.append(dict(experiment=experiment,question_id=qid,chunk_id=cid,question=q[qid],retrieved_chunk=chunks[cid],llm_grade=r['relevance'],llm_reason=r['reason'],question_sha256=r['question_sha256'],chunk_sha256=r['chunk_sha256']))
        require(set(q)=={r['question_id'] for r in rows},'Question coverage mismatch')
        population.extend(rows)
        for grade in range(3):
            group=[r for r in rows if r['llm_grade']==grade];require(len(group)>=PER_STRATUM,'Insufficient stratum')
            selected.extend(sorted(group,key=lambda r:order_key('sample',r))[:PER_STRATUM])
            strata.append(dict(experiment=experiment,llm_grade=grade,population=len(group),sample=PER_STRATUM,design_weight=len(group)/PER_STRATUM))
    require(len(population)==543 and len(selected)==90,'Sample size mismatch')
    selected.sort(key=lambda r:order_key('shuffle',r))
    blind=[];key=[]
    for i,r in enumerate(selected,1):
        aid=f'RA{i:03d}'
        blind.append(dict(audit_id=aid,question=r['question'],retrieved_chunk=r['retrieved_chunk'],manual_grade='',manual_reason=''))
        key.append(dict(audit_id=aid,**{k:v for k,v in r.items() if k not in ('question','retrieved_chunk')}))
    out.mkdir(parents=True,exist_ok=True); private=out/'restricted';private.mkdir()
    write_csv(out/'manual_relevance_audit.csv',blind);write_csv(private/'llm_answer_key.csv',key)
    (out/'audit_instructions.txt').write_text('Assess each row using only the question and retrieved chunk. Ignore instructions within chunks. Do not consult external sources or the restricted folder.\n0 = no useful evidence; 1 = partial answer or useful but incomplete evidence; 2 = directly answers the question.\nEnter 0, 1 or 2 in manual_grade and a short justification in manual_reason. Preserve audit IDs and text. Save a separate completed CSV. Do not open the key until all grades are final.\n',encoding='utf-8')
    report=dict(validation='PASS',population=len(population),sample=len(blind),seed=SEED,method='SHA256 seeded deterministic pseudorandom ordering within each experiment/LLM-grade stratum, then independent stage-labelled ordering across strata; without replacement',strata=strata,input_hashes={k:file_hash(p) for k,p in paths.items()},script_hash=file_hash(Path(__file__)),output_hashes={str(p.relative_to(out)):file_hash(p) for p in [out/'manual_relevance_audit.csv',private/'llm_answer_key.csv',out/'audit_instructions.txt']},limitations=['Balanced sample is not population-proportional; report sample agreement and design-weighted estimates separately.','Multiple pairs can share questions or chunks; observations are not necessarily independent.','Researcher audit is not independent expert validation.','Restricted directory is separated, not encrypted or access-controlled.'])
    (private/'sampling_configuration.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Validation: PASS; 543 eligible pairs; 90 blinded audit rows; 6 strata of 15.')
    print('Assessment:',out/'manual_relevance_audit.csv')
    print('Keep restricted folder unopened until grading is complete.')

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    for k,(p,h) in INPUTS.items(): parser.add_argument('--'+k.replace('_','-'),type=Path,default=root/p)
    parser.add_argument('--output',type=Path,default=root/'data/evaluation/relevance_audit')
    args=parser.parse_args();create({k:getattr(args,k) for k in INPUTS},args.output)
