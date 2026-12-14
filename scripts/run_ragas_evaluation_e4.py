"""Score frozen E4 answer pairs using RAGAS 0.4.3; resumable, no retrieval."""
import argparse
import csv
import importlib.metadata as md
import math
import os
import sys
from pathlib import Path
from scripts.run_answer_evaluation_e4 import ROOT, OUT, load, save, digest, filehash, prepare

ALIASES = {'faithfulness': ('faithfulness',), 'answer_relevancy': ('answer_relevancy','response_relevancy'), 'context_recall': ('context_recall','llm_context_recall'), 'context_precision': ('llm_context_precision_with_reference','context_precision'), 'answer_correctness': ('answer_correctness',), 'answer_similarity': ('answer_similarity','semantic_similarity')}
PILOT = {'Q0001','Q0035','SR021','SR001','SR051'}

def inputs(r):
    return dict(user_input=r['question'].strip(), response=r['generated_answer'].strip(), retrieved_contexts=[c.strip() for c in r['retrieved_contexts']], reference=r['reference'].strip())

def collect(root, pilot=False):
    base=root/OUT
    report=load(base/'configuration/validation_report.json')
    expected=prepare(root,report)
    if pilot: expected=[r for r in expected if r['question_id'] in PILOT]
    manifest=load(base/'configuration/answer_generation_manifest.json')
    if manifest['validated_hashes']!=report['hashes']: raise ValueError('Generation manifest mismatch')
    for line in (base/'configuration/implementation_hashes.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        h,p=line.split(maxsplit=1)
        if filehash(root/p.strip()).lower()!=h.lower(): raise ValueError(f'Implementation changed: {p}')
    records={}
    for ds in ('e3a','e3b'):
        for mode in ('baseline','normalised'):
            for r in load(base/ds/f'{mode}_answers.json'):
                k=(ds,mode,r['question_id'])
                if k in records: raise ValueError(f'Duplicate record {k}')
                records[k]=r
    selected=[]
    for e in expected:
        k=(e['dataset'],e['configuration'],e['question_id'])
        r=records.get(k)
        if r is None: raise ValueError(f'Missing answer {k}')
        if any(r.get(f)!=v for f,v in e.items()): raise ValueError(f'Frozen input mismatch {k}')
        if r['input_hash']!=digest([manifest,e['dataset'],e['question_id'],e['question'],e['retrieved_contexts']]): raise ValueError(f'Input hash mismatch {k}')
        if r['context_grade'] not in ('FULL','PARTIAL','NONE') or r['reflection_validation'].get('failure_reason') or not r['generated_answer'].strip() or r['processed_question']!=e['question']: raise ValueError(f'Invalid answer {k}')
        selected.append(r)
    return selected

def score_value(raw, aliases):
    for k in aliases:
        if k in raw:
            try:
                v=float(raw[k]); return v if math.isfinite(v) else None
            except (ValueError,TypeError): return None
    return None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true'); p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if md.version('ragas')!='0.4.3': raise ValueError('Expected RAGAS 0.4.3')
    rows=collect(ROOT,a.pilot)
    base=ROOT/OUT; out=base/'ragas_results'; out.mkdir(exist_ok=True)
    groups={}
    for r in rows: groups.setdefault(digest([r['dataset'],r['question_id'],inputs(r)]),[]).append(r)
    print(f'Selected {len(rows)} records; {len(groups)} unique metric inputs')
    if a.dry_run: return 0
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    if not os.getenv('OPENAI_API_KEY'): raise RuntimeError('OPENAI_API_KEY missing')
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerCorrectness, Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy, SemanticSimilarity
    llm=LangchainLLMWrapper(ChatOpenAI(model='gpt-4o-mini',temperature=0))
    emb=LangchainEmbeddingsWrapper(OpenAIEmbeddings(model='text-embedding-3-small'))
    manifest=dict(script_hash=filehash(Path(__file__)), generation_manifest_hash=filehash(base/'configuration/answer_generation_manifest.json'), python=sys.version, packages={k:md.version(k) for k in ('ragas','langchain-openai','langchain-core','openai','pydantic')}, model='gpt-4o-mini',temperature=0,embedding='text-embedding-3-small',relevancy_strictness=5,metrics=list(ALIASES))
    mp=base/'configuration/ragas_scoring_manifest.json'
    if mp.exists() and load(mp)!=manifest: raise ValueError('Scoring configuration changed')
    save(mp,manifest)
    cp=out/'metric_cache.json'; cache=load(cp) if cp.exists() else {}
    def metrics():
        return [Faithfulness(llm=llm),ResponseRelevancy(llm=llm,embeddings=emb,strictness=5),LLMContextRecall(llm=llm),LLMContextPrecisionWithReference(llm=llm),AnswerCorrectness(llm=llm,embeddings=emb),SemanticSimilarity(embeddings=emb)]
    results=[]
    for i,(key,group) in enumerate(groups.items(),1):
        r=group[0]; ck=digest([manifest,key]); scores=cache.get(ck,{})
        missing=[k for k in ALIASES if scores.get(k) is None]
        if missing:
            try:
                selected=[m for k,m in zip(ALIASES,metrics()) if k in missing]
                raw=evaluate(dataset=EvaluationDataset(samples=[SingleTurnSample(**inputs(r))]),metrics=selected,raise_exceptions=False,show_progress=False,batch_size=3).scores
                if len(raw)!=1: raise RuntimeError('Unexpected score count')
                for k in missing: scores[k]=score_value(raw[0],ALIASES[k])
                print(f'{i}/{len(groups)} {r["question_id"]}: {scores}',flush=True)
            except Exception as exc:
                print(f'ERROR {r["question_id"]}: {exc}',file=sys.stderr)
                with (out/'metric_failures.jsonl').open('a',encoding='utf-8') as f:
                    import json
                    f.write(json.dumps({'key':ck,'question_id':r['question_id'],'error':str(exc)})+'\n')
            cache[ck]=scores; save(cp,cache)
        else: print(f'{i}/{len(groups)} {r["question_id"]}: cached')
        for j,item in enumerate(group):
            result={k:item[k] for k in ('dataset','configuration','question_id','question_type','question','generated_answer','reference','context_grade','query_changed','input_hash')}
            result.update(metric_input_hash=ck,shared_metric_input=j>0,**{k:scores.get(k) for k in ALIASES})
            results.append(result)
        save(out/('pilot_scores.json' if a.pilot else 'scores.json'),results)
    path=out/('pilot_scores.csv' if a.pilot else 'scores.csv')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    missing=sum(r[k] is None for r in results for k in ALIASES)
    print(f'Saved {len(results)} records; missing metric scores: {missing}; {path}')
    return int(missing>0)

if __name__=='__main__': sys.exit(main())
