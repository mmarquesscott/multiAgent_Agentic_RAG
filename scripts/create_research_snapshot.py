"""Run from project root with all RAG/database writers stopped."""
import argparse, csv, hashlib, json, shutil, sqlite3, subprocess
from pathlib import Path
from datetime import datetime, timezone

p = argparse.ArgumentParser()
p.add_argument('--destination', required=True, type=Path)
a = p.parse_args()
root = Path.cwd().resolve()
dest = a.destination.resolve()
if dest == root or root in dest.parents:
    raise SystemExit('Destination must be outside project.')
if dest.exists():
    raise SystemExit('Destination already exists; refusing overwrite.')
dbs = ['data/CPMS_RAG.db', 'data/BPoR_RAG.db']
resources = ['data/website_chunks.json','data/NIHR_glossary.txt','data/chroma_db','data/semantic_layers/bpor_semantic_layer.json','data/semantic_layers/cpms_semantic_layer.json','data/terminology/bpor_category_conditions.csv','data/terminology/bpor_terminology.json','data/terminology/cpms_clinical_terminology.json','data/terminology/cpms_clinical_terminology_summary.json','data/terminology/domain_terminology.py','data/Evaluation','data/final_regression','data/sql_evaluation_questions.json','data/evaluation_questions.json','evaluation_environment.txt','evaluation_resource_hashes.csv']
def git(*args):
    return subprocess.check_output(['git',*args], cwd=root)
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
files = []
for name in resources:
    src = root/name
    if not src.exists(): raise SystemExit(f'Missing resource: {name}')
    files.extend(sorted(x for x in src.rglob('*') if x.is_file()) if src.is_dir() else [src])
for name in dbs:
    if not (root/name).is_file(): raise SystemExit(f'Missing database: {name}')
for f in files:
    if f.is_symlink() or root not in f.resolve().parents: raise SystemExit(f'Unsafe source: {f}')
    if f.name.lower().startswith('.env') or f.suffix.lower() in {'.pem','.key'} or f.name.lower() in {'credentials.json','secrets.json'}: raise SystemExit(f'Possible credential file: {f}')
base = git('rev-parse','HEAD').decode().strip()
branch = git('branch','--show-current').decode().strip()
patch = git('diff','--cached','--binary','--no-ext-diff')
dest.mkdir(parents=True)
(dest/'INCOMPLETE').write_text('Do not use until verification succeeds.\n')
rows = []
for name in dbs:
    print('Backing up',name,flush=True)
    target=dest/name; target.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect((root/name).as_uri()+'?mode=ro',uri=True) as source, sqlite3.connect(target) as out:
        source.backup(out,pages=4096)
        result=out.execute('PRAGMA quick_check').fetchall()
        if result != [('ok',)]: raise RuntimeError(f'Integrity check failed: {name}: {result}')
    source.close(); out.close()
    rows.append([name,target.stat().st_size,sha(target),'sqlite_backup_quick_check_ok'])
for f in files:
    name=f.relative_to(root); target=dest/name; target.parent.mkdir(parents=True,exist_ok=True)
    before=sha(f); shutil.copy2(f,target); after=sha(target)
    if before!=after or sha(f)!=before: raise RuntimeError(f'File changed or copy mismatch: {name}')
    rows.append([name.as_posix(),target.stat().st_size,after,'byte_copy_verified'])
(dest/'staged_code.patch').write_bytes(patch)
meta={'created_utc':datetime.now(timezone.utc).isoformat(),'git_base_commit':base,'git_branch':branch,'staged_patch_sha256':sha(dest/'staged_code.patch'),'configuration':{'dense_k':20,'sparse_k':20,'candidate_k':20,'final_k':3,'dense_weight':0.6,'sparse_weight':0.4,'embedding_model':'text-embedding-3-small','collection':'nihr_rag','remove_stop_words':False,'sql_model':'gpt-4o-mini','reflection_model':'gpt-4o-mini','reflection_context_chars':25000,'context_optimisation':True,'reflection_retries':2,'sql_max_iterations':10,'sql_max_execution_time':60},'configuration_basis':'Previously inspected source excerpts; not dynamically measured','limitations':'Staged patch requires base commit. Not a complete archive of unstaged code or historical experiment artifacts. SQLite backup hashes identify destination snapshots, not source bytes.'}
(dest/'snapshot_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
for name in ['staged_code.patch','snapshot_metadata.json']:
    f=dest/name; rows.append([name,f.stat().st_size,sha(f),'generated'])
with (dest/'snapshot_manifest.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['relative_path','bytes','sha256','verification']); w.writerows(rows)
for name,size,digest,_ in rows:
    f=dest/name
    if f.stat().st_size!=size or sha(f)!=digest: raise RuntimeError(f'Final verification failed: {name}')
(dest/'INCOMPLETE').unlink()
print(f'Snapshot verified: {len(rows)} files at {dest}')
