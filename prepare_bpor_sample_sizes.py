"""Prepare BPoR sample sizes without modifying the source database.
Run: python prepare_bpor_sample_sizes.py --source data/BPoR.db
Only Python standard-library modules are required.
"""
import argparse
import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

NUM = r'(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.0+)?'
UNIT = r'patients?|participants?|volunteers?|schools?|practices?|restaurants?|hospitals?|sites?|centres?|centers?'
UNITS = {'patient':'patients','participant':'participants','volunteer':'volunteers','school':'schools','practice':'practices','restaurant':'restaurants','hospital':'hospitals','site':'sites','centre':'centres','center':'centres','centers':'centres'}
COLS = {'plannedSampleSize':'INTEGER','ukSampleSize':'INTEGER','sampleSizeUnit':'TEXT','sampleSizeQualifier':'TEXT','sampleSizeParseStatus':'TEXT'}

def number(s):
    if not re.fullmatch(NUM, s.strip()):
        return None
    n = int(s.strip().replace(',', '').split('.')[0])
    return n if 0 <= n <= 9223372036854775807 else None

def unit(s):
    return UNITS.get(s, s) if s else 'unspecified'

def parse(raw):
    # Return overall, UK, unit, qualifier, status.
    if raw is None or not str(raw).strip():
        return None, None, None, 'missing', 'missing'
    s = ' '.join(str(raw).lower().split())
    if re.fullmatch(r'not provided at time of registration\.?|not specified\.?|n/?a|unknown', s):
        return None, None, None, 'missing', 'not_provided'
    if 'deferral of publication' in s:
        return None, None, None, 'missing', 'not_provided'
    if re.search(r'(?:planned|uk) sample size\s*:', s):
        parts = s.split(';')
        values = {}
        for part in parts:
            m = re.fullmatch(r'\s*(planned|uk) sample size\s*:\s*(.*?)\s*', part)
            if not m or m[1] in values:
                return None, None, 'unspecified', 'other', 'ambiguous'
            values[m[1]] = number(m[2])
        p, u = values.get('planned'), values.get('uk')
        if p is not None and u is not None and u > p:
            return None, None, 'unspecified', 'other', 'invalid'
        if p is None and u is None:
            return None, None, 'unspecified', 'other', 'ambiguous'
        return p, u, 'unspecified', 'exact', 'parsed_structured' if p is not None and u is not None else 'parsed_partial'
    m = re.fullmatch(rf'({NUM})(?:\s+({UNIT}))?\.?', s)
    if m:
        n = number(m[1])
        return n, None, unit(m[2]), 'exact', 'parsed_exact' if n is not None else 'invalid'
    m = re.fullmatch(rf'({NUM})(?:\s+({UNIT}))?\s*\(\s*({NUM})\s+in each (?:arm|group)\s*\)\.?', s)
    if m:
        n, per = number(m[1]), number(m[3])
        if n is not None and per and n >= 2*per and n % per == 0:
            return n, None, unit(m[2]), 'exact', 'parsed_exact'
        return None, None, unit(m[2]), 'other', 'ambiguous'
    found = re.findall(rf'\b({UNIT})\b', s)
    units = {unit(x) for x in found}
    u = next(iter(units)) if len(units)==1 else 'unspecified'
    for pattern, qualifier in [(r'\b(?:per|each) (?:arm|group)\b','per_group'),(r'^(?:approximately|about|around|circa)\b','approximate'),(r'^up to\b','maximum'),(r'^at least\b','minimum'),(r'^more than\b','exclusive_minimum'),(rf'^{NUM}\s*(?:[-–—]|to)\s*{NUM}\b','range')]:
        if re.search(pattern,s):
            return None, None, u, qualifier, 'non_exact_target'
    if re.fullmatch(r'-[0-9]+(?:\.0+)?',s):
        return None, None, u, 'other', 'invalid'
    return None, None, u, 'other', 'ambiguous'

def digest(conn):
    h = hashlib.sha256()
    for row in conn.execute('SELECT idtrial, targetSampleSize FROM studyBPoR ORDER BY idtrial'):
        h.update(repr(tuple(row)).encode('utf-8') + b'\n')
    return h.hexdigest()

def run(source, output, reports):
    source, output, reports = map(Path, (source, output, reports))
    if not source.is_file(): raise FileNotFoundError(source)
    if source.resolve() == output.resolve() or output.exists():
        raise FileExistsError('Output must be a new database; existing files are never overwritten.')
    reports.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path = reports/'bpor_sample_size_quality_report.json'
    csv_path = reports/'bpor_sample_size_unparsed.csv'
    if report_path.exists() or csv_path.exists(): raise FileExistsError('Report files already exist; choose a new report directory.')
    src = sqlite3.connect(source.resolve().as_uri()+'?mode=ro', uri=True)
    dst = None
    try:
        dst = sqlite3.connect(output)
        src.backup(dst)
        before = digest(dst)
        rows = dst.execute('SELECT idtrial, sourceName, targetSampleSize FROM studyBPoR').fetchall()
        existing = {r[1].lower() for r in dst.execute('PRAGMA table_info(studyBPoR)')}
        if existing.intersection(k.lower() for k in COLS): raise ValueError('Derived columns already exist in source.')
        counts, qualifiers, units = Counter(), Counter(), Counter()
        sources = defaultdict(Counter)
        unresolved, updates = [], []
        with dst:
            for name, dtype in COLS.items(): dst.execute(f'ALTER TABLE studyBPoR ADD COLUMN {name} {dtype}')
            for ident, origin, raw in rows:
                p,u,un,q,status = parse(raw)
                updates.append((p,u,un,q,status,ident))
                counts[status]+=1; qualifiers[q]+=1; units[un or 'missing']+=1
                sc = sources[str(origin or 'unknown').strip()]
                sc['records']+=1; sc[status]+=1
                sc['overall_positive']+=int(p is not None and p>0)
                sc['uk_positive']+=int(u is not None and u>0)
                if status not in ('parsed_exact','parsed_structured','missing','not_provided'):
                    unresolved.append((ident,origin,raw,p,u,un,q,status))
            dst.executemany('UPDATE studyBPoR SET plannedSampleSize=?, ukSampleSize=?, sampleSizeUnit=?, sampleSizeQualifier=?, sampleSizeParseStatus=? WHERE idtrial=?',updates)
            total, distinct = dst.execute('SELECT COUNT(*), COUNT(DISTINCT idtrial) FROM studyBPoR').fetchone()
            if total != len(rows) or distinct != total or digest(dst)!=before: raise RuntimeError('Original row/target validation failed.')
            invalid = dst.execute("SELECT COUNT(*) FROM studyBPoR WHERE (plannedSampleSize IS NOT NULL AND (typeof(plannedSampleSize)!='integer' OR plannedSampleSize<0)) OR (ukSampleSize IS NOT NULL AND (typeof(ukSampleSize)!='integer' OR ukSampleSize<0)) OR ukSampleSize>plannedSampleSize OR sampleSizeParseStatus IS NULL").fetchone()[0]
            if invalid: raise RuntimeError(f'{invalid} invalid derived rows')
            if dst.execute('PRAGMA integrity_check').fetchall()!=[('ok',)]: raise RuntimeError('SQLite integrity check failed')
        report = {'source':str(source),'output':str(output),'records_before':len(rows),'records_after':total,'distinct_ids':distinct,'matches_profiled_51660':total==51660,'original_id_target_sha256':before,'validation_passed':True,'parse_status':dict(counts),'qualifiers':dict(qualifiers),'units':dict(units),'by_source':dict(sources),'positive_overall':sum(c['overall_positive'] for c in sources.values()),'positive_uk':sum(c['uk_positive'] for c in sources.values()),'unparsed_or_partial_records':len(unresolved),'limitations':['Unspecified units are not assumed to be people.','Unlabelled numeric targets are treated as overall targets, subject to source semantics.','Non-exact targets remain NULL; original text is preserved.','Zero is preserved but excluded from positive-target counts.']}
        with csv_path.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f); w.writerow(['idtrial','sourceName','targetSampleSize',*COLS]); w.writerows(unresolved)
        report_path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
        print(json.dumps(report,indent=2)); print('Reports:',reports)
    except Exception:
        if dst: dst.close(); dst=None
        output.unlink(missing_ok=True); report_path.unlink(missing_ok=True); csv_path.unlink(missing_ok=True)
        raise
    finally:
        src.close()
        if dst: dst.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('data/BPoR.db'))
    p.add_argument('--output',type=Path,default=Path('data/BPoR_RAG.db'))
    p.add_argument('--reports',type=Path,default=Path('data/bpor_sample_size_reports'))
    a=p.parse_args(); run(a.source,a.output,a.reports)

if __name__=='__main__': main()
