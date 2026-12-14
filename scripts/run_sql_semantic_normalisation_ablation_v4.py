"""Fixed-route semantic normalisation ablation: pilot/full, frozen resources."""
import argparse
import random
from collections import Counter
import csv
import hashlib
import json
import time
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/evaluation/sql_semantic_normalisation_v2'
BENCHMARK = ROOT / 'data/evaluation/sql_ablation_benchmark_corrected.json'
COVERAGE = BASE / 'normalisation_coverage.json'
SNAPSHOT = ROOT / 'data/experiments/frozen_sql_resources/revised_20261211_status_fix'
IDS = ('CPMS-S-04','CPMS-M-02','CPMS-C-10','BPOR-V2-S-06','BPOR-V2-M-02','BPOR-V2-C-08')
CONFIGS = {'S0':(False,False),'S1':(True,False),'S2':(False,True),'S3':(True,True)}

def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    tmp.replace(path)

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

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
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY
    from src.retrieval.semantic_query_expander import SemanticQueryExpander
    questions = {q['id']:(db.upper(),q) for db,d in json.loads(BENCHMARK.read_text(encoding='utf-8-sig'))['domains'].items() for q in d['questions']}
    rows = json.loads(COVERAGE.read_text(encoding='utf-8-sig'))
    coverage = {(r['configuration'],r['question_id']):r for r in rows}
    assert len(questions)==60 and len(rows)==len(coverage)==240
    assert Counter((db,q['difficulty'].lower()) for db,q in questions.values()) == Counter({(db,c):10 for db in ('CPMS','BPOR') for c in ('simple','medium','complex')})
    for config,(curated,derived) in CONFIGS.items():
        for db in ('CPMS','BPOR'):
            expander = SemanticQueryExpander(terminology=DOMAIN_TERMINOLOGY if curated else [],enable_bpor_terminology=derived and db=='BPOR',enable_cpms_terminology=derived and db=='CPMS')
            for qid,(database,q) in questions.items():
                if database != db: continue
                r=coverage[config,qid]
                assert r['database']==db and r['original_query']==q['question'], qid
                assert r['normalisation_result']==expander.expand(q['question']), f'Stale coverage: {config} {qid}'
    selected = IDS if args.mode == 'pilot' else tuple(sorted(questions))
    plan = [(qid,config) for qid in selected for config in CONFIGS]
    random.Random(42).shuffle(plan)
    assert len(plan) == (24 if args.mode == 'pilot' else 240)
    if fingerprints() != before: raise RuntimeError('Resources changed during validation')
    print(f'Validated resources: {len(before)}; planned runs: {len(plan)}')
    if args.dry_run:
        print('DRY RUN PASSED — no model calls')
        return
    from src.agents.supervisor_graph import MultiAgentRAGGraph
    from src.agents.sql_agent import SQLAgent, ControlledSQLCheckerTool
    from src.agents.reflection_agent import ReflectionAgent
    from src.agents.answer_agent import AnswerAgent
    from src.agents.sql_answer_correction_agent import SQLAnswerCorrectionAgent
    from src.utils.logging_config import setup_logging
    setup_logging()
    class FixedRouteGraph(MultiAgentRAGGraph):
        def choose_source(self,state):
            return {'route':self.fixed_route,'current_question':state.get('expanded_question') or state['question'],'retry_count':0}
    cpms=SQLAgent(database_name='CPMS_RAG',enable_semantic_layer=True)
    bpor=SQLAgent(database_name='BPoR',enable_semantic_layer=True)
    for agent in (cpms,bpor):
        if not any(isinstance(t,ControlledSQLCheckerTool) for t in agent.agent.tools):
            raise RuntimeError('ControlledSQLCheckerTool is not active; fix duplicate toolkit branch first.')
    graph=FixedRouteGraph(sql_agent_cpms=cpms,sql_agent_bpor=bpor,website_agent=None,reflection_agent=ReflectionAgent(max_context_chars=25000,enable_context_optimisation=True),answer_agent=AnswerAgent(),sql_answer_correction_agent=SQLAnswerCorrectionAgent())
    out=BASE/args.mode/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True,exist_ok=False)
    save(out/'experiment_manifest.json',{'mode':args.mode,'routing':'fixed','seed':42,'configurations':CONFIGS,'question_ids':selected,'expected_runs':len(plan),'plan':[{'question_id':qid,'configuration':config,'database':questions[qid][0]} for qid,config in plan],'sha256':before,'resource_snapshot':SNAPSHOT.relative_to(ROOT).as_posix(),'semantic_layer':True,'reflection':True})
    results=[]
    for qid,config in plan:
        db,q=questions[qid]
        graph.fixed_route={'CPMS':'sql_cpms','BPOR':'sql_bpor'}[db]
        r=coverage[config,qid]; started=time.perf_counter()
        record={'configuration':config,'question_id':qid,'database':db,'difficulty':q['difficulty'],'expected_route':graph.fixed_route,'question':q['question'],'normalisation_result':r['normalisation_result']}
        print(f'{len(results)+1}/{len(plan)} {config} {qid}',flush=True)
        try:
            state=graph.answer(question=q['question'],expanded_question=r['expanded_query'],normalisation_result=deepcopy(r['normalisation_result']),evaluation_mode=False,question_id=qid,question_type=q['difficulty'])
            assert state['route']==graph.fixed_route
            record['evaluation']=graph._sql_evaluation_record(state,f'SQL_SN_{args.mode.upper()}_{config}',time.perf_counter()-started)
            record['status']='COMPLETED'
        except Exception as exc:
            record.update(status='ERROR',error_type=type(exc).__name__,error=str(exc))
        record['elapsed_seconds']=time.perf_counter()-started
        results.append(record)
        save(out/f'{config}_{qid}.json',record)
        save(out/'results.json',results)
        fields=['configuration','question_id','database','difficulty','status','elapsed_seconds','route','sql_executed','initial_context_grade','context_grade','answer_published','answer_verified','correction_action','reflection_retry_count','error_type']
        with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
            for item in results:
                merged={**item,**(item.get('evaluation') or {}),'configuration':item['configuration'],'database':item['database']}
                writer.writerow({k:merged.get(k) for k in fields})
    unchanged=False
    try:
        unchanged=before==fingerprints()
    finally:
        cpms.engine.dispose()
        bpor.engine.dispose()
        save(out/'completion.json',{'runs':len(results),'errors':sum(r['status']=='ERROR' for r in results),'resources_unchanged':unchanged})
    print('Output:',out,'Resources unchanged:',unchanged)
    if not unchanged or any(r['status']=='ERROR' for r in results): raise SystemExit(1)

if __name__=='__main__':
    main()
