"""Independent Answer Relevancy diagnostics for the frozen E4 pilot."""
import argparse
import csv
import importlib.metadata as md
import json
import os
import math
from pathlib import Path
from scripts.run_ragas_evaluation_e4 import ROOT, OUT, collect, inputs, digest, load, save, filehash, score_value


def finite(x):
    x = float(x)
    return x if math.isfinite(x) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if md.version('ragas') != '0.4.3':
        raise ValueError('Expected RAGAS 0.4.3')
    rows = collect(ROOT, True)
    base = ROOT / OUT / 'ragas_results'
    pilot_path = base / 'pilot_scores.json'
    pilot = load(pilot_path)
    index = {(r['dataset'], r['configuration'], r['question_id']): r for r in pilot}
    if len(pilot) != 10 or len(index) != 10:
        raise ValueError('Expected ten distinct pilot records')
    groups = {}
    for r in rows:
        p = index[(r['dataset'], r['configuration'], r['question_id'])]
        for field in ('input_hash', 'question', 'generated_answer', 'reference', 'context_grade'):
            if p[field] != r[field]:
                raise ValueError(f'Pilot mismatch: {r["question_id"]} {field}')
        key = digest([r['dataset'], r['question_id'], inputs(r)])
        groups.setdefault(key, []).append((r, p))
    if len(rows) != 10 or len(groups) != 9:
        raise ValueError('Unexpected pilot size')
    print(f'Selected {len(rows)} records; {len(groups)} unique diagnostic inputs')
    if args.dry_run:
        return 0
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics import ResponseRelevancy
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    load_dotenv(ROOT / '.env')
    if not os.getenv('OPENAI_API_KEY'):
        raise RuntimeError('OPENAI_API_KEY missing')
    llm = LangchainLLMWrapper(ChatOpenAI(model='gpt-4o-mini', temperature=0))
    emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model='text-embedding-3-small'))
    captured = []

    class DiagnosticResponseRelevancy(ResponseRelevancy):
        def _calculate_score(self, answers, row):
            questions = [a.question for a in answers]
            flags = [bool(a.noncommittal) for a in answers]
            official = finite(super()._calculate_score(answers, row))
            # Separate embedding call, as in the original DebugResponseRelevancy.
            similarities = []
            diagnostic_error = None
            if questions and all(questions):
                try:
                    similarities = [finite(v) for v in self.calculate_similarity(row['user_input'], questions)]
                except Exception as exc:
                    diagnostic_error = str(exc)
            mean = sum(similarities) / len(similarities) if similarities and all(v is not None for v in similarities) else None
            captured.append(dict(generated_questions=questions, noncommittal_flags=flags,
                                 actual_generations=len(questions), all_noncommittal=all(flags) if flags else None,
                                 cosine_similarities=similarities, ungated_mean_cosine=mean,
                                 hook_official_score=official, diagnostic_error=diagnostic_error))
            return official if official is not None else float('nan')

    out = base / 'diagnostics'
    manifest = dict(script_hash=filehash(Path(__file__)), pilot_hash=filehash(pilot_path),
                    scoring_manifest_hash=filehash(ROOT / OUT / 'configuration/ragas_scoring_manifest.json'),
                    packages={k:md.version(k) for k in ('ragas','langchain-openai','langchain-core','openai')},
                    model='gpt-4o-mini', temperature=0, embedding='text-embedding-3-small', strictness=5)
    mp = out / 'diagnostic_manifest.json'
    if mp.exists() and load(mp) != manifest:
        raise ValueError('Diagnostic configuration changed; preserve existing diagnostics before starting a new run')
    save(mp, manifest)
    cp = out / 'diagnostic_cache.json'
    cache = load(cp) if cp.exists() else {}
    results = []
    for i, (key, group) in enumerate(groups.items(), 1):
        r, p = group[0]
        d = cache.get(key)
        if d is None:
            captured.clear()
            metric = DiagnosticResponseRelevancy(llm=llm, embeddings=emb, strictness=5)
            print(f'{i}/9 {r["question_id"]} {r["configuration"]}: evaluating', flush=True)
            raw = evaluate(dataset=EvaluationDataset(samples=[SingleTurnSample(**inputs(r))]),
                           metrics=[metric], raise_exceptions=True, show_progress=False, batch_size=3).scores
            if len(raw) != 1 or len(captured) != 1:
                raise RuntimeError('Expected one score and one diagnostic callback')
            d = dict(captured[0], diagnostic_score=score_value(raw[0], ('answer_relevancy','response_relevancy')))
            if d['diagnostic_score'] is None or d['diagnostic_error']:
                raise RuntimeError(f'Incomplete diagnostic: {d}')
            cache[key] = d
            save(cp, cache)
        print(f'{i}/9 {r["question_id"]}: generations={d["actual_generations"]}, flags={d["noncommittal_flags"]}, cosine={d["ungated_mean_cosine"]}, score={d["diagnostic_score"]}', flush=True)
        for j, (item, original) in enumerate(group):
            results.append(dict(dataset=item['dataset'], question_id=item['question_id'], configuration=item['configuration'],
                                question=item['question'], generated_answer=item['generated_answer'], context_grade=item['context_grade'],
                                original_score=original['answer_relevancy'], requested_generations=5,
                                diagnostic_input_hash=key, shared_diagnostic_input=j>0, **d))
        save(out / 'answer_relevancy_diagnostics.json', results)
    with (out / 'answer_relevancy_diagnostics.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        for row in results:
            writer.writerow({k:json.dumps(v, ensure_ascii=False) if isinstance(v,list) else v for k,v in row.items()})
    print(f'Saved {len(results)} diagnostic records; original pilot unchanged: {filehash(pilot_path)==manifest["pilot_hash"]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
