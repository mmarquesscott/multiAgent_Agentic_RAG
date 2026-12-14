"""Evaluate the completed blinded relevance audit using only the standard library."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_csv(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames and set(fields) <= set(reader.fieldnames), f'Missing columns: {path}')
        rows = list(reader)
    require(all(None not in r and all(v is not None for v in r.values()) for r in rows), f'Malformed CSV: {path}')
    require(len(rows) == 90 and len({r['audit_id'] for r in rows}) == 90, f'Expected 90 unique audit IDs: {path}')
    return {r['audit_id']: r for r in rows}


def metrics(rows, weighted=False):
    m = [[0.0]*3 for _ in range(3)]
    for r in rows:
        m[r['manual_grade']][r['llm_grade']] += r['design_weight'] if weighted else 1
    n = sum(map(sum, m))
    a = [sum(row) for row in m]
    b = [sum(m[i][j] for i in range(3)) for j in range(3)]
    def kappa(power):
        def cost(i,j):
            return float(i != j) if power == 0 else (abs(i-j)/2)**power
        observed = sum(cost(i,j)*m[i][j] for i in range(3) for j in range(3))/n
        expected = sum(cost(i,j)*a[i]*b[j] for i in range(3) for j in range(3))/n**2
        return 1-observed/expected if expected else None
    return dict(sample_size=len(rows), weight_total=n, exact_agreement=sum(m[i][i] for i in range(3))/n,
                cohen_kappa=kappa(0), linear_weighted_kappa=kappa(1), quadratic_weighted_kappa=kappa(2),
                overestimation_rate=sum(m[i][j] for i in range(3) for j in range(i+1,3))/n,
                underestimation_rate=sum(m[i][j] for i in range(3) for j in range(i))/n,
                mean_absolute_error=sum(abs(i-j)*m[i][j] for i in range(3) for j in range(3))/n,
                severe_disagreement_rate=(m[0][2]+m[2][0])/n,
                grade_agreement_given_llm={str(i):m[i][i]/b[i] if b[i] else None for i in range(3)},
                grade_agreement_given_manual={str(i):m[i][i]/a[i] if a[i] else None for i in range(3)}, confusion_matrix=m)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def evaluate(root, completed, out, dry_run=False):
    keypath=root/'restricted/llm_answer_key.csv'
    manifest=root/'restricted/sampling_configuration.json'
    original=root/'manual_relevance_audit.csv'
    cfg=json.loads(manifest.read_text(encoding='utf-8-sig'))
    require(cfg['validation']=='PASS' and cfg['sample']==90 and cfg['population']==543, 'Unexpected sampling configuration')
    # Normalise Windows and Unix path separators.
    output_hashes = {
        key.replace("\\", "/"): value
        for key, value in cfg["output_hashes"].items()
    }

    for p in (keypath, original):
        relative_path = p.relative_to(root).as_posix()

        require(
            relative_path in output_hashes,
            f"Missing hash in sampling configuration: {relative_path}"
        )

        require(
            sha(p) == output_hashes[relative_path],
            f"Frozen input hash mismatch: {p}"
        )
    fields=['audit_id','question','retrieved_chunk','manual_grade','manual_reason']
    manual=read_csv(completed, fields)
    blind=read_csv(original, fields)
    key=read_csv(keypath,['audit_id','experiment','question_id','chunk_id','llm_grade','llm_reason','question_sha256','chunk_sha256'])
    require(manual.keys()==blind.keys()==key.keys(), 'Audit ID mismatch')
    strata={(s['experiment'],int(s['llm_grade'])):s for s in cfg['strata']}
    require(set(strata)=={(e,g) for e in ('E3a','E3b') for g in range(3)} and len(cfg['strata'])==6, 'Invalid strata')
    require(sum(s['population'] for s in strata.values())==543, 'Population mismatch')
    rows=[]
    for aid,r in sorted(manual.items()):
        k=key[aid]
        # Excel may convert embedded LF to CRLF; accept only newline representation changes.
        for field,h in [('question','question_sha256'),('retrieved_chunk','chunk_sha256')]:
            require(digest(blind[aid][field])==k[h], f'Original text hash mismatch: {aid} {field}')
            require(r[field].replace('\r\n','\n')==blind[aid][field].replace('\r\n','\n'), f'Edited assessment text: {aid} {field}')
        require(r['manual_grade'].strip() in ('0','1','2'), f'Missing/invalid manual grade: {aid}')
        require(r['manual_reason'].strip(), f'Missing manual reason: {aid}')
        require(k['llm_grade'] in ('0','1','2'), f'Invalid LLM grade: {aid}')
        g=int(k['llm_grade']); h=int(r['manual_grade']); s=strata[k['experiment'],g]
        require(s['sample']==15 and s['population']>=15 and abs(s['design_weight']-s['population']/15)<1e-9, 'Invalid design weight')
        rows.append(dict(audit_id=aid,experiment=k['experiment'],question_id=k['question_id'],chunk_id=k['chunk_id'],manual_grade=h,llm_grade=g,design_weight=s['population']/15, difference=g-h,manual_reason=r['manual_reason'],llm_reason=k['llm_reason']))
    require(Counter((r['experiment'],r['llm_grade']) for r in rows)==Counter({k:15 for k in strata}), 'Stratum counts mismatch')
    require(len({(r['experiment'],r['question_id'],r['chunk_id']) for r in rows})==90,'Duplicate question-chunk pair')
    print('Validation: PASS; 90 completed pairs; 6 strata of 15; frozen source hashes verified.')
    if dry_run: return
    require(not out.exists() or not any(out.iterdir()), f'Output directory not empty: {out}; choose --output to preserve previous results')
    results=[]; matrices=[]; grades=[]; summary=[]
    for group in ('E3a','E3b','Combined'):
        subset=[r for r in rows if group=='Combined' or r['experiment']==group]
        for weighted in (False,True):
            mode='design_weighted' if weighted else 'unweighted'
            m=metrics(subset,weighted)
            results.append(dict(group=group,estimator=mode,**m))
            summary.append(dict(group=group,estimator=mode,**{k:v for k,v in m.items() if not isinstance(v,(dict,list))}))
            for i in range(3):
                grades.append(dict(group=group,estimator=mode,grade=i,agreement_given_llm=m['grade_agreement_given_llm'][str(i)],agreement_given_manual=m['grade_agreement_given_manual'][str(i)]))
                for j in range(3): matrices.append(dict(group=group,estimator=mode,manual_grade=i,llm_grade=j,count_or_estimated_total=m['confusion_matrix'][i][j]))
            print(f"{group:8} {mode:16} agreement={m['exact_agreement']:.4f}; kappa={m['cohen_kappa']}")
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'agreement_summary.csv',summary)
    write_csv(out/'confusion_matrices.csv',matrices)
    write_csv(out/'grade_agreement.csv',grades)
    write_csv(out/'paired_judgements.csv',rows)
    report=dict(validation='PASS',input_hashes={str(p):sha(p) for p in (completed,original,keypath,manifest)},script_hash=sha(Path(__file__)),results=results,limitations=['Researcher-led audit is not independent expert validation unless independently assessed.','Balanced sampling by LLM grade is disproportionate; unweighted estimates describe the sample, design-weighted estimates describe the frozen judged pool.','Pairs may share questions or chunks; no independent-observation confidence intervals or significance tests are reported.','Weighted confusion cells are estimated population totals, not observed counts.','Agreement does not establish clinical correctness or exhaustive retrieval relevance.','No original retrieval metrics are modified; sensitivity analysis requires a separate experiment.'])
    (out/'agreement_results.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('Saved:',out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit-dir',type=Path,default=Path(__file__).resolve().parents[1]/'data/evaluation/relevance_audit')
    p.add_argument('--completed',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    try: evaluate(a.audit_dir,a.completed or a.audit_dir/'manual_relevance_audit_completed.csv',a.output or a.audit_dir/'results',a.dry_run)
    except (ValueError, OSError, KeyError) as e: p.exit(1,f'Validation failed: {e}\n')
