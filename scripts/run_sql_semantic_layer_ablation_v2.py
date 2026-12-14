"""Run paired schema-only/domain-enriched SQL experiments from project root."""
import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / 'data/experiments/frozen_sql_resources/revised_20261211_status_fix'
BENCHMARK = ROOT / 'data/evaluation/revised_sql_semantic_layer_benchmark.json'
OUTPUT = ROOT / 'data/experiments/semantic_layer_ablation'
PILOT = {'CPMS-S-04','CPMS-M-02','CPMS-C-10','BPOR-V2-S-06','BPOR-V2-M-02','BPOR-V2-C-08'}
LAYERS = {'CPMS_RAG':'cpms_semantic_layer.json','BPoR':'bpor_semantic_layer.json'}
MODEL = 'gpt-4o-mini'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    tmp.replace(path)

def fingerprints():
    frozen = json.loads((SNAPSHOT/'resource_manifest.json').read_text(encoding='utf-8'))['sha256']
    expected = {k.replace('\\','/'):v.lower() for k,v in frozen.items()}
    if expected.get('data/semantic_layers/cpms_semantic_layer.json') != '1ed6afbb05c288feb2b42e2daee31dbd62c056c464b736cb748fb0e806fcfee6':
        raise RuntimeError('Unexpected CPMS semantic layer fingerprint')
    own = Path(__file__).resolve().relative_to(ROOT).as_posix()
    if own not in expected:
        raise RuntimeError('Runner absent from revised snapshot')
    for name, value in expected.items():
        if digest(SNAPSHOT/name) != value:
            raise RuntimeError(f'Frozen resource changed: {name}')
    actual_manifest = digest(SNAPSHOT/'resource_manifest.json')
    actual = {}
    for name, value in expected.items():
        actual[name] = digest(ROOT/name)
        if actual[name] != value:
            raise RuntimeError(f'Resource changed: {name}')
    for db in ('CPMS_RAG.db','BPoR_RAG.db'):
        for suffix in ('-wal','-journal'):
            if (ROOT/'data'/(db+suffix)).exists():
                raise RuntimeError(f'Active SQLite sidecar: {db+suffix}')
    actual[(SNAPSHOT/"resource_manifest.json").relative_to(ROOT).as_posix()] = actual_manifest
    return actual

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['pilot','full'], default='pilot')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    before = fingerprints()
    rows = json.loads(BENCHMARK.read_text(encoding='utf-8-sig'))
    assert len(rows)==60 and len({r['question_id'] for r in rows})==60
    assert Counter((r['database'],r['complexity'].lower()) for r in rows)==Counter({(d,c):10 for d in LAYERS for c in ('simple','medium','complex')})
    selected = [r for r in rows if args.mode=='full' or r['question_id'] in PILOT]
    assert len(selected)==(6 if args.mode=='pilot' else 60)
    # Do not pass benchmark annotations or reference SQL into agent-facing code.
    plan = [(r['question_id'],r['database'],r['complexity'],r['question'],c) for r in selected for c in ('L0','L1')]
    random.Random(42).shuffle(plan)
    print(f'Validated resources: {len(before)}; planned runs: {len(plan)}')
    if args.dry_run:
        print('DRY RUN PASSED — no model calls'); return
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=ROOT/'.env')
    import tiktoken
    from src.agents.sql_agent import SQLAgent, ControlledSQLCheckerTool
    from src.utils.semantic_context_selector import SemanticContextSelector
    from src.utils.question_intent_identifier import QuestionIntentIdentifier
    enc = tiktoken.encoding_for_model(MODEL)
    out = OUTPUT/args.mode/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)
    save(out/'experiment_manifest.json', {'mode':args.mode,'model':MODEL,'seed':42,'expected_runs':len(plan),'plan':[{'question_id':p[0],'database':p[1],'configuration':p[4]} for p in plan],'sha256':before,'resource_snapshot':SNAPSHOT.relative_to(ROOT).as_posix(),'normalisation':False,'reflection':False,'routing':'fixed'})
    results=[]
    for i,(qid,db,complexity,question,config) in enumerate(plan,1):
        print(f'[{i}/{len(plan)}] {config} {qid}', flush=True)
        agent=None
        started=time.perf_counter()
        record={'configuration':config,'question_id':qid,'database':db,'complexity':complexity,'question':question,'status':'error'}
        try:
            enabled=config=='L1'
            agent=SQLAgent(database_name=db,model=MODEL,enable_semantic_layer=enabled)
            assert bool(agent.semantic_layer)==enabled
            assert any(isinstance(t,ControlledSQLCheckerTool) for t in agent.agent.tools)
            assert agent.agent.max_iterations==10 and agent.agent.max_execution_time==60
            context=''; intent={}
            if enabled:
                selector=SemanticContextSelector(ROOT/'data/semantic_layers'/LAYERS[db])
                if db=='CPMS_RAG':
                    intent=QuestionIntentIdentifier().identify(question=question,database='CPMS',normalized_question=question,canonical_concepts=[],cpms_terminology_matches=[])
                    context=selector.get_context(question=question,sql_query='',canonical_concepts=[],intent_context=intent,cpms_terminology_matches=[])
                else:
                    context=selector.get_context(question=question,sql_query='',canonical_concepts=[],bpor_terminology_matches=[])
                assert isinstance(context,str) and context.strip()
            else:
                assert 'SEMANTIC LAYER:' not in agent.prompt_prefix
            record.update(static_prompt_tokens=len(enc.encode(agent.prompt_prefix)),dynamic_context_tokens=len(enc.encode(context)),semantic_context=context,intent_context=intent)
            result=agent.answer(question=question,semantic_context=context,correction_feedback=None)
            steps=result.pop('intermediate_steps',[])
            record.update(result=result,tool_steps=[{'tool':a.tool,'input':a.tool_input,'observation':str(o)} for a,o in steps],status='completed')
        except Exception as exc:
            record.update(error_type=type(exc).__name__,error=str(exc))
        finally:
            if agent is not None: agent.engine.dispose()
        record['elapsed_seconds']=time.perf_counter()-started
        save(out/f'{config}_{qid}.json',record)
        results.append(record)
        save(out/'results.json',results)
    fields=['configuration','question_id','database','complexity','status','elapsed_seconds','static_prompt_tokens','dynamic_context_tokens','sql_executed','any_sql_executed','any_complete_result','total_sql_queries','attempts','final_sql_query','error_type']
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for r in results: writer.writerow({**r,**r.get('result',{})})
    unchanged=False
    try: unchanged=fingerprints()==before
    finally:
        errors=sum(r['status']=='error' for r in results)
        save(out/'completion.json',{'runs':len(results),'errors':errors,'resources_unchanged':unchanged,'independent_accuracy_scored':False})
    print(f'Runs: {len(results)}; runner errors: {errors}; resources unchanged: {unchanged}')
    print('Output:',out)
    if errors or not unchanged: raise SystemExit(1)

if __name__=='__main__':
    main()
