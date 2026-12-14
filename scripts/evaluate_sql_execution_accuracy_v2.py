"""Independent L0/L1 and S0–S3 execution accuracy; no LLM calls."""
import argparse, csv, hashlib, json, math, sqlite3, time, tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BENCH=ROOT/'data/evaluation/revised_sql_semantic_layer_benchmark.json'
DB={'CPMS_RAG':'data/CPMS_RAG.db','BPoR':'data/BPoR_RAG.db'}
ORDERED={'CPMS-M-04','BPOR-V2-C-01','BPOR-V2-C-08'}
ABS_TOL=1e-8
REL_TOL=1e-9

def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def execute(path,sql):
    if not isinstance(sql,str) or not sql.strip(): raise ValueError('Missing SQL')
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        con.execute('PRAGMA query_only=ON')
        allowed={sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ,sqlite3.SQLITE_FUNCTION,sqlite3.SQLITE_RECURSIVE}
        con.set_authorizer(lambda action,a,b,c,d: sqlite3.SQLITE_OK if action in allowed and not (action==sqlite3.SQLITE_FUNCTION and (b or '').lower()=='load_extension') else sqlite3.SQLITE_DENY)
        deadline=time.monotonic()+60
        con.set_progress_handler(lambda: int(time.monotonic()>deadline),1000)
        cur=con.execute(sql)
        if cur.description is None: raise ValueError('Not a result query')
        rows=cur.fetchmany(100001)
        if len(rows)>100000: raise ValueError('Evaluation row limit exceeded')
        return len(cur.description),rows

def equal_cell(a,b):
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):
        if isinstance(a,int) and isinstance(b,int): return a==b
        return math.isclose(a,b,rel_tol=REL_TOL,abs_tol=ABS_TOL)
    return type(a)==type(b) and a==b

def equal_row(a,b): return len(a)==len(b) and all(equal_cell(x,y) for x,y in zip(a,b))

def compare(expected,actual,ordered=False):
    nc,a=expected; mc,b=actual
    if nc!=mc or len(a)!=len(b): return False
    if ordered: return all(equal_row(x,y) for x,y in zip(a,b))
    if Counter(a)==Counter(b): return True
    # Match residual rows one-to-one, preserving duplicates; augmenting paths
    # avoid greedy matching errors with overlapping numerical tolerances.
    ca,cb=Counter(a),Counter(b)
    left=list((ca-cb).elements()); right=list((cb-ca).elements())
    if len(left)*len(right)>2_000_000: raise ValueError('Tolerance comparison limit exceeded')
    edges=[[j for j,y in enumerate(right) if equal_row(x,y)] for x in left]
    match={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen: continue
            seen.add(j)
            if j not in match or augment(match[j],seen): match[j]=i; return True
        return False
    return all(augment(i,set()) for i in range(len(left)))

def self_test():
    assert compare((1,[(1,),(2,),(1,)]),(1,[(2,),(1,),(1,)]))
    assert not compare((1,[(1,),(1,)]),(1,[(1,),(2,)]))
    assert not compare((1,[(1,),(2,)]),(1,[(2,),(1,)]),True)
    assert compare((2,[(None,0.3)]),(2,[(None,0.30000000001)]))
    assert not compare((1,[(None,)]),(1,[(0,)]))
    assert not compare((1,[]),(2,[]))
    assert not compare((1,[(1,)]),(1,[('1',)]))
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'test.db'
        with closing(sqlite3.connect(p)) as c:
            c.execute('CREATE TABLE t(x)')
            c.execute('INSERT INTO t VALUES (1)')
            c.commit()
        assert execute(p,'WITH q AS (SELECT x FROM t) SELECT count(*) FROM q')==(1,[(1,)])
        for sql in ['DELETE FROM t','PRAGMA query_only=OFF','SELECT 1; SELECT 2']:
            try: execute(p,sql)
            except sqlite3.Error: pass
            else: raise AssertionError(sql)
    print('SELF TEST PASSED — no model calls')

SN_BENCH=ROOT/'data/evaluation/sql_ablation_benchmark_corrected.json'

def canonical_db(db):
    return {'CPMS':'CPMS_RAG','CPMS_RAG':'CPMS_RAG','BPOR':'BPoR','BPoR':'BPoR'}[db]

def stages(record, normalisation):
    if not normalisation:
        result=record.get('result') or {}
        return [('pre_reflection',result.get('final_sql_query'),result.get('accepted_execution_history') or [])]
    e=record.get('evaluation') or {}
    cycles=e.get('sql_correction_history') or []
    initial=(cycles[0].get('result') or {}) if cycles else {}
    return [('pre_reflection',e.get('initial_sql_query'),initial.get('accepted_execution_history') or []),
            ('post_reflection',e.get('final_sql_query'),e.get('sql_accepted_execution_history') or [])]

def transition(a,b):
    if a is None or b is None: return 'pending'
    return {(1,1):'preserved_correct',(0,1):'improved',(1,0):'deteriorated',(0,0):'remained_incorrect'}[a,b]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true'); ap.add_argument('--run-dir',type=Path)
    args=ap.parse_args()
    if args.self_test:
        self_test()
        r={'evaluation':{'initial_sql_query':'SELECT 1','final_sql_query':'SELECT 2','sql_correction_history':[{'result':{'accepted_execution_history':[{},{}]}}]}}
        assert stages(r,True)==[('pre_reflection','SELECT 1',[{},{}]),('post_reflection','SELECT 2',[])]
        assert stages({'result':{'final_sql_query':'SELECT 1'}},False)==[('pre_reflection','SELECT 1',[])]
        assert transition(0,1)=='improved' and transition(1,0)=='deteriorated' and transition(None,1)=='pending'
        print('STAGE AND TRANSITION TESTS PASSED'); return
    if not args.run_dir: ap.error('--run-dir required')
    p=args.run_dir
    manifest=json.loads((p/'experiment_manifest.json').read_text(encoding='utf-8'))
    completion=json.loads((p/'completion.json').read_text(encoding='utf-8'))
    if completion['resources_unchanged'] is not True: raise RuntimeError('Run resources changed')
    configs={r['configuration'] for r in manifest['plan']}
    normalisation=configs=={'S0','S1','S2','S3'}
    if not normalisation and configs!={'L0','L1'}: raise RuntimeError('Unknown experiment configurations')
    hashes={k.replace(chr(92),'/'):v.lower() for k,v in manifest['sha256'].items()}
    resources=[BENCH,*[ROOT/x for x in DB.values()]]+([SN_BENCH] if normalisation else [])
    def verify():
        for f in resources:
            if digest(f)!=hashes[f.relative_to(ROOT).as_posix()]: raise RuntimeError(f'Fingerprint mismatch: {f}')
        for db in DB.values():
            for suffix in ('-wal','-journal'):
                if (ROOT/(db+suffix)).exists(): raise RuntimeError('SQLite sidecar present')
    verify()
    benchmark={r['question_id']:r for r in json.loads(BENCH.read_text(encoding='utf-8-sig'))}
    if len(benchmark)!=60: raise RuntimeError('Invalid benchmark size')
    if normalisation:
        nested=json.loads(SN_BENCH.read_text(encoding='utf-8-sig'))['domains']
        aligned={q['id']:(canonical_db(db.upper()),q) for db,d in nested.items() for q in d['questions']}
        if set(aligned)!=set(benchmark): raise RuntimeError('Benchmark IDs differ')
        for qid,(db,q) in aligned.items():
            ref=benchmark[qid]
            if (db,q['question'],q['ground_truth_sql'])!=(ref['database'],ref['question'],ref['ground_truth_sql']): raise RuntimeError(f'Benchmark alignment mismatch: {qid}')
    result_path=p/'results.json'; result_hash=digest(result_path)
    records=json.loads(result_path.read_text(encoding='utf-8'))
    key=lambda r:(r['configuration'],r['question_id'],canonical_db(r['database']))
    keys=list(map(key,records)); planned=list(map(key,manifest['plan']))
    if Counter(keys)!=Counter(planned) or len(keys)!=len(set(keys)) or len(records)!=manifest['expected_runs'] or completion['runs']!=len(records): raise RuntimeError('Incomplete or duplicate run records')
    refs={}; scores=[]; pairs=[]
    for r in records:
        qid=r['question_id']; q=benchmark[qid]; db=canonical_db(r['database']); ordered=qid in ORDERED
        if q['database']!=db or q['question']!=r['question']: raise RuntimeError(f'Benchmark mismatch: {qid}')
        if qid not in refs: refs[qid]=execute(ROOT/DB[db],q['ground_truth_sql'])
        ref=refs[qid]; pair=[]
        for stage,sql,history in stages(r,normalisation):
            row={'configuration':r['configuration'],'question_id':qid,'database':db,'complexity':q['complexity'],'stage':stage,'ordered':ordered,'reference_rows':len(ref[1]),'generated_rows':None,'execution_accuracy':0,'independent_execution_success':False,'status':'missing_sql','multiple_queries_review':len(history)>1,'final_sql_query':sql,'error':''}
            if r['status'].lower()!='completed': row.update(status='runner_error',error=r.get('error',''))
            elif sql:
                try:
                    actual=execute(ROOT/DB[db],sql); row.update(generated_rows=len(actual[1]),independent_execution_success=True)
                except (sqlite3.Error,ValueError) as e: row.update(status='execution_error',error=str(e))
                else:
                    try:
                        correct=compare(ref,actual,ordered); row.update(execution_accuracy=int(correct),status='correct' if correct else 'mismatch')
                    except (ValueError,RecursionError) as e: row.update(execution_accuracy=None,status='comparison_review',error=str(e))
            scores.append(row); pair.append(row['execution_accuracy'])
        if normalisation:
            pairs.append(dict(configuration=r['configuration'],question_id=qid,database=db,complexity=q['complexity'],pre_accuracy=pair[0],post_accuracy=pair[1],transition=transition(*pair),reflection_retry_count=(r.get('evaluation') or {}).get('reflection_retry_count'),answer_published=(r.get('evaluation') or {}).get('answer_published')))
    verify()
    if digest(result_path)!=result_hash: raise RuntimeError('Results changed during scoring')
    out=p/'independent_accuracy_v2'; out.mkdir(exist_ok=False)
    def write_csv(name,rows):
        with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_csv('scores.csv',scores)
    groups=defaultdict(list)
    for r in scores:
        for db,c in [(r['database'],r['complexity']),(r['database'],'all'),('all',r['complexity']),('all','all')]: groups[(db,c,r['configuration'],r['stage'])].append(r)
    summary=[]
    for (db,c,config,stage),rs in sorted(groups.items()):
        n=len(rs); correct=sum(r['execution_accuracy']==1 for r in rs); pending=sum(r['execution_accuracy'] is None for r in rs)
        summary.append(dict(database=db,complexity=c,configuration=config,stage=stage,n=n,correct=correct,pending=pending,execution_accuracy=correct/n if not pending else None,execution_success_rate=sum(r['independent_execution_success'] for r in rs)/n))
    write_csv('summary.csv',summary)
    if pairs:
        write_csv('reflection_transitions.csv',pairs)
        counts=[]
        for config in sorted(configs):
            rs=[r for r in pairs if r['configuration']==config]; c=Counter(r['transition'] for r in rs)
            counts.append(dict(configuration=config,n=len(rs),**{k:c[k] for k in ('preserved_correct','improved','deteriorated','remained_incorrect','pending')}))
        write_csv('reflection_summary.csv',counts)
    (out/'scoring_manifest.json').write_text(json.dumps(dict(ordered_ids=sorted(ORDERED),abs_tol=ABS_TOL,rel_tol=REL_TOL,sqlite_version=sqlite3.sqlite_version,sha256={f.relative_to(ROOT).as_posix():digest(f) for f in resources},evaluator_sha256=digest(Path(__file__)),results_sha256=result_hash,metric='final_query_execution_accuracy_by_stage',runs=len(records),scores=len(scores)),indent=2),encoding='utf-8')
    print(f'Scored {len(records)} runs; {len(scores)} stage scores; output: {out}')
if __name__=='__main__': main()
