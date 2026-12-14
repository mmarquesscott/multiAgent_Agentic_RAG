import argparse, collections, csv, hashlib, json, sqlite3, time
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--benchmark',type=Path,default=Path('data/evaluation/revised_sql_semantic_layer_benchmark.json'))
    p.add_argument('--cpms',type=Path,default=Path('data/CPMS_RAG.db'))
    p.add_argument('--bpor',type=Path,default=Path('data/BPoR_RAG.db'))
    p.add_argument('--output',type=Path,default=Path('data/experiments/semantic_layer_ablation/ground_truth_validation'))
    a=p.parse_args(); paths={'CPMS_RAG':a.cpms,'BPoR':a.bpor}
    records=json.loads(a.benchmark.read_text(encoding='utf-8-sig'))
    ids=[r['question_id'] for r in records]
    expected={(d,c):10 for d in paths for c in ('simple','medium','complex')}
    if len(ids)!=60 or len(set(ids))!=60 or collections.Counter((r['database'],r['complexity']) for r in records)!=expected:
        raise ValueError('Invalid benchmark distribution or duplicate IDs')
    inputs={'benchmark':a.benchmark,**paths}; before={k:sha(v) for k,v in inputs.items()}
    results=[]
    allowed={sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ,sqlite3.SQLITE_FUNCTION,sqlite3.SQLITE_RECURSIVE}
    for db,path in paths.items():
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as conn:
            conn.execute('PRAGMA query_only=ON')
            conn.set_authorizer(lambda action,*args: sqlite3.SQLITE_OK if action in allowed and not (action==sqlite3.SQLITE_FUNCTION and str(args[1]).lower()=='load_extension') else sqlite3.SQLITE_DENY)
            for r in records:
                if r['database']!=db: continue
                out={k:r[k] for k in ('question_id','database','complexity','question','ground_truth_sql')}
                start=time.monotonic(); deadline=start+60
                conn.set_progress_handler(lambda: int(time.monotonic()>deadline),10000)
                try:
                    cur=conn.execute(r['ground_truth_sql']); rows=cur.fetchall()
                    if cur.description is None: raise ValueError('No result columns')
                    out.update(status='PASS',columns=[c[0] for c in cur.description],rows=rows,row_count=len(rows),review_flags=[])
                    if not rows: out['review_flags'].append('EMPTY_RESULT')
                    if any(v is None for row in rows for v in row): out['review_flags'].append('NULL_PRESENT')
                    if any(isinstance(v,(int,float)) and v==0 for row in rows for v in row): out['review_flags'].append('ZERO_PRESENT')
                except (sqlite3.Error,ValueError) as e:
                    out.update(status='FAIL',error=str(e),review_flags=[])
                out['seconds']=round(time.monotonic()-start,4); results.append(out)
                print(out['question_id'],out['status'],out.get('error',out['review_flags']))
            conn.set_authorizer(None)
        conn.close()
    after={k:sha(v) for k,v in inputs.items()}; unchanged=before==after
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'ground_truth_results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    fields=['question_id','database','complexity','status','row_count','review_flags','error','seconds']
    with (a.output/'validation_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(results)
    failed=sum(r['status']=='FAIL' for r in results)
    manifest={'inputs':{k:str(v) for k,v in inputs.items()},'sha256_before':before,'sha256_after':after,'inputs_unchanged':unchanged,'total':len(results),'passed':len(results)-failed,'failed':failed,'flagged':sum(bool(r['review_flags']) for r in results),'sqlite_version':sqlite3.sqlite_version,'execution_validation_passed':failed==0 and unchanged,'semantic_validation_completed':False}
    (a.output/'validation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2)); return int(failed>0 or not unchanged)

if __name__=='__main__': raise SystemExit(main())
