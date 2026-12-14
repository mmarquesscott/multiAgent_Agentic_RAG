"""Fixed-route diagnostic pilot. Run from project root with python -m scripts.run_sql_semantic_normalisation_ablation."""
import csv
import hashlib
import json
import time
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'data/evaluation/sql_semantic_normalisation'
BENCHMARK = ROOT / 'data/evaluation/sql_ablation_benchmark_bpor_routing_final.json'
COVERAGE = BASE / 'normalisation_coverage.json'
IDS = ('CPMS-S-04','CPMS-M-02','CPMS-C-10','BPOR-V2-S-06','BPOR-V2-M-02','BPOR-V2-C-08')
CONFIGS = {'S0':(False,False),'S1':(True,False),'S2':(False,True),'S3':(True,True)}

def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    tmp.replace(path)

def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    from src.agents.supervisor_graph import MultiAgentRAGGraph
    from src.agents.sql_agent import SQLAgent, ControlledSQLCheckerTool
    from src.agents.reflection_agent import ReflectionAgent
    from src.agents.answer_agent import AnswerAgent
    from src.agents.sql_answer_correction_agent import SQLAnswerCorrectionAgent
    from src.utils.logging_config import setup_logging
    from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY
    from src.retrieval.semantic_query_expander import SemanticQueryExpander
    setup_logging()
    questions = {q['id']:(db.upper(),q) for db,d in json.loads(BENCHMARK.read_text(encoding='utf-8-sig'))['domains'].items() for q in d['questions']}
    rows = json.loads(COVERAGE.read_text(encoding='utf-8-sig'))
    coverage = {(r['configuration'],r['question_id']):r for r in rows}
    assert len(questions)==60 and len(rows)==len(coverage)==240
    for config,(curated,derived) in CONFIGS.items():
        for db in ('CPMS','BPOR'):
            expander = SemanticQueryExpander(terminology=DOMAIN_TERMINOLOGY if curated else [],enable_bpor_terminology=derived and db=='BPOR',enable_cpms_terminology=derived and db=='CPMS')
            for qid,(database,q) in questions.items():
                if database != db: continue
                r=coverage[config,qid]
                assert r['database']==db and r['original_query']==q['question'], qid
                assert r['normalisation_result']==expander.expand(q['question']), f'Stale coverage: {config} {qid}'
    class FixedRouteGraph(MultiAgentRAGGraph):
        def choose_source(self,state):
            return {'route':self.fixed_route,'current_question':state.get('expanded_question') or state['question'],'retry_count':0}
    cpms=SQLAgent(database_name='CPMS_RAG')
    bpor=SQLAgent(database_name='BPoR')
    for agent in (cpms,bpor):
        if not any(isinstance(t,ControlledSQLCheckerTool) for t in agent.agent.tools):
            raise RuntimeError('ControlledSQLCheckerTool is not active; fix duplicate toolkit branch first.')
    graph=FixedRouteGraph(sql_agent_cpms=cpms,sql_agent_bpor=bpor,website_agent=None,reflection_agent=ReflectionAgent(max_context_chars=25000,enable_context_optimisation=True),answer_agent=AnswerAgent(),sql_answer_correction_agent=SQLAnswerCorrectionAgent())
    out=BASE/'pilot'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True,exist_ok=False)
    paths=[BENCHMARK,COVERAGE,ROOT/'data/CPMS_RAG.db',ROOT/'data/BPoR_RAG.db',ROOT/'data/semantic_layers/cpms_semantic_layer.json',ROOT/'data/semantic_layers/bpor_semantic_layer.json']
    paths += sorted((ROOT/'src').rglob('*.py')) + sorted((ROOT/'data/terminology').rglob('*.py')) + [Path(__file__)]
    def hashes():
        result={}
        for p in paths:
            with p.open('rb') as f: result[str(p.relative_to(ROOT))]=hashlib.file_digest(f,'sha256').hexdigest()
        return result
    before=hashes()
    save(out/'experiment_manifest.json',{'mode':'fixed_route_pilot','configurations':CONFIGS,'question_ids':IDS,'expected_runs':24,'sha256':before})
    results=[]
    for qid in IDS:
        db,q=questions[qid]
        graph.fixed_route={'CPMS':'sql_cpms','BPOR':'sql_bpor'}[db]
        for config in CONFIGS:
            r=coverage[config,qid]; started=time.perf_counter()
            record={'configuration':config,'question_id':qid,'database':db,'difficulty':q['difficulty'],'expected_route':graph.fixed_route,'question':q['question'],'normalisation_result':r['normalisation_result']}
            print(f'{len(results)+1}/24 {config} {qid}',flush=True)
            try:
                state=graph.answer(question=q['question'],expanded_question=r['expanded_query'],normalisation_result=deepcopy(r['normalisation_result']),evaluation_mode=False,question_id=qid,question_type=q['difficulty'])
                assert state['route']==graph.fixed_route
                record['evaluation']=graph._sql_evaluation_record(state,f'SQL_SN_PILOT_{config}',time.perf_counter()-started)
                record['status']='COMPLETED'
            except Exception as exc:
                record.update(status='ERROR',error_type=type(exc).__name__,error=str(exc))
            record['elapsed_seconds']=time.perf_counter()-started
            results.append(record)
            save(out/f'{config}_{qid}.json',record)
            save(out/'pilot_results.json',results)
            fields=['configuration','question_id','database','difficulty','status','elapsed_seconds','route','sql_executed','initial_context_grade','context_grade','answer_published','answer_verified','correction_action','reflection_retry_count','error_type']
            with (out/'pilot_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
                for item in results:
                    merged={**item,**(item.get('evaluation') or {}),'configuration':item['configuration'],'database':item['database']}
                    writer.writerow({k:merged.get(k) for k in fields})
    unchanged=before==hashes()
    save(out/'pilot_completion.json',{'runs':len(results),'errors':sum(r['status']=='ERROR' for r in results),'resources_unchanged':unchanged})
    print('Pilot output:',out,'Resources unchanged:',unchanged)
    if not unchanged: raise RuntimeError('Resources changed during pilot')

if __name__=='__main__':
    main()
