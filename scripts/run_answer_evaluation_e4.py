"""Generate paired E4 website answers from validated frozen rankings; resumable."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OUT = 'data/Evaluation/ragas_semantic_normalisation'
DATASETS = {'e3a': ('data/evaluation_questions.json', 'semantic_retrieval'),
            'e3b': ('data/Evaluation/semantic_retrieval_questions.json', 'semantic_retrieval_e3b')}

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def prepare(root, report):
    if report['status'] != 'PASS' or report['frozen_only']:
        raise ValueError('Full validation PASS required')
    for name, expected in report['hashes'].items():
        if filehash(root/name) != expected:
            raise ValueError(f'File changed since validation: {name}')
    corpus = {r['chunk_id']: r['content'] for r in load(root/'data/website_chunks.json')}
    rows = []
    for ds, (qfile, folder) in DATASETS.items():
        questions = load(root/qfile)
        ranks = {mode: {r['question_id']:r for r in load(root/f'data/Evaluation/{folder}/{ds}_{mode}_rankings.json')} for mode in ('baseline','normalised')}
        for q in questions:
            qid = q['question_id']
            ref = q['reference'] if ds=='e3a' else q['expected_answer']
            source = q['reference_source'] if ds=='e3a' else {'verified': q['manually_validated'] is True and q['technical_validation_status']=='complete', 'method':'researcher validation', 'sources':q['reference_sources']}
            if source.get('verified') is not True or not ref.strip():
                raise ValueError(f'Unverified reference: {qid}')
            for mode in ranks:
                r = ranks[mode][qid]
                ids = [c['chunk_id'] for c in r['top_candidates']]
                contexts = [corpus[c] for c in ids]
                if len(contexts)!=3 or not all(c.strip() for c in contexts):
                    raise ValueError(f'Invalid contexts: {qid}')
                rows.append(dict(dataset=ds, question_id=qid, configuration=mode, question=q['question'], question_type=q.get('question_type',q.get('category')), retrieval_query=r['query'], query_changed=ranks['normalised'][qid]['query']!=q['question'], retrieved_chunk_ids=ids, retrieved_contexts=contexts, reference=ref.strip(), reference_source=source))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['e3a','e3b','all'],default='all')
    p.add_argument('--question-id'); p.add_argument('--limit',type=int)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if args.limit is not None and args.limit<1: p.error('--limit must be positive')
    report=load(ROOT/OUT/'configuration/validation_report.json')
    rows=prepare(ROOT,report)
    if importlib.metadata.version('ragas') != '0.4.3': raise ValueError('RAGAS version mismatch')
    rows=[r for r in rows if args.dataset in ('all',r['dataset']) and (not args.question_id or r['question_id']==args.question_id)]
    if args.limit: rows=rows[:2*args.limit]
    if not rows: raise ValueError('No selected questions')
    print(f'Selected {len(rows)} paired records; {len({digest([r["dataset"],r["question_id"],r["question"],r["retrieved_contexts"]]) for r in rows})} unique inputs')
    if args.dry_run: return 0
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    if not os.getenv('OPENAI_API_KEY'): raise RuntimeError('OPENAI_API_KEY missing')
    from src.agents.answer_agent import AnswerAgent
    from src.agents.reflection_agent import ReflectionAgent
    from src.agents.website_rag_agent import WebsiteRAGAgent
    reflection=ReflectionAgent(model='gpt-4o-mini',max_context_chars=20000,enable_context_optimisation=False)
    answer=AnswerAgent(model='gpt-4o-mini')
    formatter=WebsiteRAGAgent(retriever=None)
    manifest={'validated_hashes':report['hashes'],'script_hash':filehash(Path(__file__)), 'python':sys.version,'packages':{d:importlib.metadata.version(d) for d in ('ragas','langchain-openai','langchain-core','openai','pydantic')},'model':'gpt-4o-mini','temperature':0,'max_context_chars':20000,'context_optimisation':False,'none_policy':'AnswerAgent.generate with NONE','reuse':'identical question and ordered formatted context within pair'}
    mpath=ROOT/OUT/'configuration/answer_generation_manifest.json'
    if mpath.exists() and load(mpath)!=manifest: raise ValueError('Generation configuration changed; do not mix runs')
    save(mpath,manifest)
    cachepath=ROOT/OUT/'answer_input_cache.json'
    cache=load(cachepath) if cachepath.exists() else {}
    failed=0
    for r in rows:
        qid=r['question_id']; ds=r['dataset']; mode=r['configuration']
        key=digest([manifest,ds,qid,r['question'],r['retrieved_contexts']])
        path=ROOT/OUT/ds/f'{mode}_answers.json'
        records=load(path) if path.exists() else []
        existing=[x for x in records if x['question_id']==qid]
        if existing:
            if len(existing)!=1 or existing[0]['input_hash']!=key: raise ValueError(f'Checkpoint mismatch: {qid} {mode}')
            print(f'{ds} {qid} {mode}: already complete'); continue
        try:
            context=formatter.format_docs([SimpleNamespace(page_content=c) for c in r['retrieved_contexts']])
            if len(context)>20000: raise ValueError('Context exceeds reflection limit')
            reused=key in cache and 'generated_answer' in cache[key]
            if key not in cache:
                t=perf_counter(); grade=reflection.grade_context(question=r['question'],website_context=context)
                validation=reflection.last_validation_result
                if grade not in ('FULL','PARTIAL','NONE') or validation.get('failure_reason'): raise RuntimeError(f'Reflection failed: {validation.get("failure_reason")}')
                cache[key]={'context_grade':grade,'reflection_validation':validation,'reflection_seconds':perf_counter()-t,'origin_configuration':mode}
                save(cachepath,cache)
            item=cache[key]
            if 'generated_answer' not in item:
                t=perf_counter(); response=answer.generate(question=r['question'],website_context=context,context_grade=item['context_grade'])
                if not isinstance(response,str) or not response.strip(): raise RuntimeError('Empty answer')
                item.update(generated_answer=response,answer_seconds=perf_counter()-t)
                save(cachepath,cache)
            record=dict(r,**item,input_hash=key,website_context=context,processed_question=r['question'],reused_identical_input=reused)
            save(path,records+[record]); print(f'{ds} {qid} {mode}: {item["context_grade"]}; reused={reused}')
        except Exception as exc:
            failed+=1
            errors=ROOT/OUT/'answer_failures.jsonl'
            with errors.open('a',encoding='utf-8') as f: f.write(json.dumps(dict(dataset=ds,question_id=qid,configuration=mode,error=str(exc)))+'\n')
            print(f'FAILED {ds} {qid} {mode}: {exc}',file=sys.stderr)
    return int(failed>0)

if __name__=='__main__': sys.exit(main())
