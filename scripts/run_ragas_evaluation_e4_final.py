"""Final E4 scoring: five standard metrics plus independently diagnosed relevancy."""
import argparse
import csv
import importlib.metadata as md
import json
import math
import os
import sys
from pathlib import Path
from scripts.run_ragas_evaluation_e4 import ROOT, OUT, collect, inputs, digest, load, save, filehash, score_value, ALIASES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if md.version('ragas') != '0.4.3':
        raise ValueError('Expected RAGAS 0.4.3')
    rows = collect(ROOT, a.pilot)
    groups = {}
    for r in rows:
        groups.setdefault(digest([r['dataset'], r['question_id'], inputs(r)]), []).append(r)
    print(f'Selected {len(rows)} records; {len(groups)} unique metric inputs', flush=True)
    if a.dry_run:
        return 0
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics import AnswerCorrectness, Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy, SemanticSimilarity
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    load_dotenv(ROOT / '.env')
    if not os.getenv('OPENAI_API_KEY'):
        raise RuntimeError('OPENAI_API_KEY missing')
    llm = LangchainLLMWrapper(ChatOpenAI(model='gpt-4o-mini', temperature=0))
    emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model='text-embedding-3-small'))
    base = ROOT / OUT
    out = base / 'ragas_results_final'
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(script_hash=filehash(Path(__file__)), helper_hash=filehash(Path(sys.modules[collect.__module__].__file__)), generation_manifest_hash=filehash(base/'configuration/answer_generation_manifest.json'), python=sys.version, packages={k:md.version(k) for k in ('ragas','langchain-openai','langchain-core','openai','pydantic')}, model='gpt-4o-mini', temperature=0, embedding='text-embedding-3-small', strictness=5, metrics=list(ALIASES), independent_relevancy=True, batch_size=3)
    mp = out/'scoring_manifest.json'
    if mp.exists() and load(mp) != manifest:
        raise ValueError('Final scoring configuration changed; preserve existing results')
    save(mp, manifest)
    cp = out/'metric_cache.json'
    cache = load(cp) if cp.exists() else {}
    captured = []

    class DiagnosticResponseRelevancy(ResponseRelevancy):
        def _calculate_score(self, answers, row):
            questions = [v.question for v in answers]
            flags = [bool(v.noncommittal) for v in answers]
            official = float(super()._calculate_score(answers, row))
            sims = []
            if questions and all(questions):
                sims = [float(v) for v in self.calculate_similarity(row['user_input'], questions)]
            sims = [v if math.isfinite(v) else None for v in sims]
            captured.append(dict(requested_generations=5, actual_generations=len(questions), generated_questions=questions, noncommittal_flags=flags, all_noncommittal=all(flags) if flags else None, cosine_similarities=sims, ungated_mean_cosine=sum(sims)/len(sims) if sims and all(v is not None for v in sims) else None, hook_official_score=official if math.isfinite(official) else None))
            return official

    def evaluate_one(r, metrics):
        raw = evaluate(dataset=EvaluationDataset(samples=[SingleTurnSample(**inputs(r))]), metrics=metrics, raise_exceptions=True, show_progress=False, batch_size=3).scores
        if len(raw) != 1:
            raise RuntimeError('Unexpected score count')
        return raw[0]

    def failure(r, stage, exc):
        print(f'ERROR {r["question_id"]} {stage}: {exc}', file=sys.stderr, flush=True)
        with (out/'metric_failures.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(dict(dataset=r['dataset'], question_id=r['question_id'], configuration=r['configuration'], stage=stage, error=str(exc)))+'\n')

    results = []
    for i,(key,group) in enumerate(groups.items(),1):
        r = group[0]
        ck = digest([manifest,key])
        entry = cache.get(ck, {'scores':{}, 'diagnostics':None})
        scores = entry['scores']
        print(f'{i}/{len(groups)} {r["question_id"]} {r["configuration"]}', flush=True)
        factories = {'faithfulness':lambda:Faithfulness(llm=llm), 'context_recall':lambda:LLMContextRecall(llm=llm), 'context_precision':lambda:LLMContextPrecisionWithReference(llm=llm), 'answer_correctness':lambda:AnswerCorrectness(llm=llm,embeddings=emb), 'answer_similarity':lambda:SemanticSimilarity(embeddings=emb)}
        missing = [k for k in factories if scores.get(k) is None]
        if missing:
            try:
                raw = evaluate_one(r,[factories[k]() for k in missing])
                for k in missing:
                    scores[k] = score_value(raw, ALIASES[k])
                    if scores[k] is None:
                        failure(r,k,'Missing or non-finite score')
            except Exception as exc:
                failure(r,'five_metrics',exc)
            cache[ck]=entry; save(cp,cache)
        if scores.get('answer_relevancy') is None:
            captured.clear()
            try:
                raw = evaluate_one(r,[DiagnosticResponseRelevancy(llm=llm,embeddings=emb,strictness=5)])
                if len(captured)!=1:
                    raise RuntimeError('Expected one diagnostic callback')
                d = captured[0]
                entry['diagnostics']=d
                v = score_value(raw,ALIASES['answer_relevancy'])
                if d['actual_generations']!=5 or v is None or d['ungated_mean_cosine'] is None:
                    raise RuntimeError('Incomplete five-generation relevancy evaluation')
                scores['answer_relevancy']=v
            except Exception as exc:
                scores['answer_relevancy']=None
                failure(r,'answer_relevancy',exc)
            cache[ck]=entry; save(cp,cache)
        print(f'  scores={scores}; generations={(entry.get("diagnostics") or {}).get("actual_generations")}',flush=True)
        for j,item in enumerate(group):
            result={k:item[k] for k in ('dataset','configuration','question_id','question_type','question','generated_answer','reference','context_grade','query_changed','input_hash')}
            result.update(metric_input_hash=ck,shared_metric_input=j>0,**{k:scores.get(k) for k in ALIASES})
            result['relevancy_diagnostics']=entry.get('diagnostics')
            results.append(result)
        save(out/('pilot_scores.json' if a.pilot else 'scores.json'),results)
    path=out/('pilot_scores.csv' if a.pilot else 'scores.csv')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader()
        for r in results:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    missing=sum(r[k] is None for r in results for k in ALIASES)
    print(f'Saved {len(results)} records; missing metric scores: {missing}; {path}')
    return int(missing>0)

if __name__=='__main__':
    sys.exit(main())
