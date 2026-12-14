import argparse,csv,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write(p,rows):
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run-dir',type=Path,required=True); run=ap.parse_args().run_dir
    a=run/'independent_accuracy_v3'; source=a/'scores.csv'; trans=a/'reflection_transitions.csv'
    assert digest(source)=='c471771da1efaa86bd4a1f9ea7f3f1a4ae8524671ba872dd68c4727dd70b3623', 'Unexpected source scores'
    assert digest(trans)=='6ec4800593da699f334ca6d4f289a2d245d10e537588550aef120f4e211a0169', 'Unexpected transitions'
    rows=read(source); transitions=read(trans)
    configs=('S0','S1','S2','S3'); stages=('pre_reflection','post_reflection')
    decisions={(c,'BPOR-V2-M-06'):'Invalid CATEGORISER_BLANK category displaces a valid top-five category.' for c in configs}
    decisions.update({('S2','BPOR-V2-M-02'):'Additional condition column; strict projection mismatch.',('S3','BPOR-V2-M-02'):'Internal ID replaces start date; strict projection mismatch.',('S0','BPOR-V2-C-07'):'Case-sensitive completed status filter returns empty results; required aggregation absent.'})
    key=lambda r:(r['configuration'],r['question_id'],r['stage'])
    expected={(c,q,s) for c,q in decisions for s in stages}
    assert len(rows)==480 and len({key(r) for r in rows})==480
    assert {key(r) for r in rows if not r['execution_accuracy']}==expected
    audit=[]
    for r in rows:
        r['automated_status']=r['status']; r['automated_execution_accuracy']=r['execution_accuracy']; r['manually_adjudicated']=False; r['adjudication_reason']=''
        if key(r) in expected:
            assert r['status']=='comparison_review'
            reason=decisions[key(r)[:2]]; r.update(execution_accuracy='0',status='adjudicated_incorrect',manually_adjudicated=True,adjudication_reason=reason)
            audit.append(dict(configuration=r['configuration'],question_id=r['question_id'],stage=r['stage'],execution_accuracy=0,reason=reason,generated_sql=r['final_sql_query']))
    assert all(r['execution_accuracy'] in ('0','1') for r in rows)
    summary=[]
    for d in ['all']+sorted({r['database'] for r in rows}):
      for k in ('all','simple','medium','complex'):
       for c in configs:
        for s in stages:
         group=[r for r in rows if r['configuration']==c and r['stage']==s and (d=='all' or r['database']==d) and (k=='all' or r['complexity']==k)]
         if group:
          n=len(group); correct=sum(int(r['execution_accuracy']) for r in group)
          summary.append(dict(database=d,complexity=k,configuration=c,stage=s,n=n,correct=correct,incorrect=n-correct,pending=0,execution_accuracy=correct/n,execution_success_rate=sum(r['independent_execution_success'].lower()=='true' for r in group)/n))
    lookup={key(r):r['execution_accuracy'] for r in rows}; assert len(transitions)==240
    for t in transitions:
        c,q=t['configuration'],t['question_id']; pre,post=[lookup[c,q,s] for s in stages]
        t['automated_transition']=t['transition']; t['pre_accuracy']=pre; t['post_accuracy']=post
        t['transition']={('1','1'):'preserved_correct',('0','1'):'improved',('1','0'):'deteriorated',('0','0'):'remained_incorrect'}[pre,post]
    rs=[]
    for c in configs:
        counts=Counter(t['transition'] for t in transitions if t['configuration']==c)
        rs.append(dict(configuration=c,n=sum(counts.values()),**{k:counts[k] for k in ('preserved_correct','improved','deteriorated','remained_incorrect','pending')}))
    overall=[r for r in summary if r['database']==r['complexity']=='all']; assert [r['correct'] for r in overall]==[20,20,20,20,20,20,21,21]
    outputs={'scores_adjudicated.csv':rows,'summary_adjudicated.csv':summary,'reflection_transitions_adjudicated.csv':transitions,'reflection_summary_adjudicated.csv':rs}
    manifest=a/'manual_adjudication.json'; assert not any((a/n).exists() for n in outputs) and not manifest.exists()
    for n,data in outputs.items(): write(a/n,data)
    with manifest.open('x',encoding='utf-8') as f: json.dump(dict(adjudicated_at=datetime.now(timezone.utc).isoformat(),run_id=run.name,policy='strict execution accuracy',source_scores_sha256=digest(source),source_transitions_sha256=digest(trans),source_results_sha256=digest(run/'results.json'),adjudications=audit,outputs_sha256={n:digest(a/n) for n in outputs}),f,indent=2)
    print(json.dumps(overall,indent=2)); print(json.dumps(rs,indent=2)); print('Adjudicated stage scores:',len(audit)); print('Pending: 0'); print('Original scores preserved: True'); print('FULL S0-S3 ADJUDICATION PASSED')
if __name__=='__main__': main()
