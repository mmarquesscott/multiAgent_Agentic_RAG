"""Read-only CPMS reference vocabulary and assignment integrity audit."""
import argparse
import csv
import hashlib
import json
import sqlite3
from pathlib import Path


def norm(value):
    return ' '.join(str(value).split()).casefold() if value is not None else ''


def audit(database, terminology, output):
    database, terminology, output = map(Path, (database, terminology, output))
    resource = json.loads(terminology.read_text(encoding='utf-8'))
    refs = {k: {r['reference_id']: r for r in resource[k]} for k in ('specialties', 'subspecialties')}
    for k, records in refs.items():
        if len(records) != len(resource[k]) or not records:
            raise ValueError(f'Invalid reference IDs in {k}')
    if any(r['parent_specialty_id'] not in refs['specialties'] for r in refs['subspecialties'].values()):
        raise ValueError('Orphan reference subspecialty')
    checks = {f'V{i:02}': {'groups': 0, 'affected_rows': 0} for i in range(1, 13)}
    issues, audits = [], {'specialties': [], 'subspecialties': []}
    seen = {k: set() for k in refs}
    totals = {}

    def flag(code, table, detail, count, key):
        checks[code]['groups'] += 1
        checks[code]['affected_rows'] += count
        issues.append(dict(check=code, table=table, detail=detail, affected_rows=count, key=str(key)))

    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as con:
        con.execute('PRAGMA query_only=ON')
        con.execute('BEGIN')
        for kind, table, idcol, namecol in [('specialties','StudySpecialty','SpecialtyId','Specialty'), ('subspecialties','StudySubSpecialty','SubSpecialtyId','Subspecialty')]:
            sub = kind == 'subspecialties'
            cols = f'{idcol}, {namecol}' + (', SpecialtyId, Specialty' if sub else '')
            totals[table] = con.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
            for row in con.execute(f'SELECT {cols}, COUNT(*) FROM {table} GROUP BY {cols}'):
                rid, name, n = row[0], row[1], row[-1]
                ref = refs[kind].get(rid)
                errors = []
                def fail(code, detail):
                    errors.append(code)
                    flag(code, table, detail, n, row[:-1])
                if rid is None or not norm(name) or (sub and (row[2] is None or not norm(row[3]))):
                    fail('V09', 'Missing ID or blank classification name')
                if ref is None:
                    fail('V03' if sub else 'V01', 'Unknown reference ID')
                else:
                    seen[kind].add(rid)
                    if norm(name) != norm(ref['canonical_term']):
                        fail('V04' if sub else 'V02', 'Name differs from reference')
                    if not ref['reference_active']:
                        flag('V08', table, 'Inactive reference classification in use', n, rid)
                    if sub and row[2] != ref['parent_specialty_id']:
                        fail('V05', 'Parent ID differs from reference')
                if sub:
                    parent = refs['specialties'].get(row[2])
                    if parent is None or norm(row[3]) != norm(parent['canonical_term']):
                        fail('V05', 'Parent ID/name pair not supported by reference')
                audits[kind].append(dict(reference_id=rid, database_name=name, reference_name=ref['canonical_term'] if ref else None, reference_active=ref['reference_active'] if ref else None, parent_id=row[2] if sub else None, parent_name=row[3] if sub else None, assignment_count=n, status='FAIL' if errors else 'PASS', checks=';'.join(sorted(set(errors)))))
        for kind, code in [('specialties','V06'),('subspecialties','V07')]:
            for rid in sorted(refs[kind].keys()-seen[kind]):
                flag(code, kind, 'Reference ID not observed in database', 0, rid)
        for code, predicate in [('V10','p.Id IS NULL'),('V11','p.Id IS NOT NULL AND (s.SpecialtyId IS NULL OR p.SpecialtyId IS NULL OR s.SpecialtyId <> p.SpecialtyId)'),('V12','p.Id IS NOT NULL AND (s.StudyId IS NULL OR p.StudyId IS NULL OR s.StudyId <> p.StudyId)')]:
            for row in con.execute(f'SELECT s.Id, s.StudySpecilatyId, s.StudyId, s.SpecialtyId FROM StudySubSpecialty s LEFT JOIN StudySpecialty p ON s.StudySpecilatyId=p.Id WHERE {predicate}'):
                flag(code,'StudySubSpecialty','Assignment link missing or inconsistent',1,row)
    informational = {'V06','V07','V08'}
    for code, result in checks.items():
        result['status'] = 'REPORT_ONLY' if code in informational else ('FAIL' if result['groups'] else 'PASS')
    verified = all(r['status'] != 'FAIL' for r in checks.values()) and all(totals.values())
    report = dict(database=str(database), terminology_sha256=hashlib.sha256(terminology.read_bytes()).hexdigest(), assignment_rows=totals, observed_reference_ids={k:len(v) for k,v in seen.items()}, database_mapping_verified=verified, checks=checks, notes=['Names compared with whitespace collapse and Unicode casefold.', 'Counts across checks can overlap; affected_rows counts check occurrences, not unique records.', 'Unused reference IDs and inactive reference usage are informational.', 'Verification covers observed records only; no database or terminology file modified.'])
    output.mkdir(parents=True, exist_ok=True)
    def write_csv(filename, rows, fields):
        with (output/filename).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    fields=['reference_id','database_name','reference_name','reference_active','parent_id','parent_name','assignment_count','status','checks']
    for kind, filename in [('specialties','cpms_specialty_mapping_audit.csv'),('subspecialties','cpms_subspecialty_mapping_audit.csv')]:
        write_csv(filename,audits[kind],fields)
    write_csv('cpms_terminology_discrepancies.csv',[r for r in issues if r['check'] not in informational],['check','table','detail','affected_rows','key'])
    write_csv('cpms_terminology_observations.csv',[r for r in issues if r['check'] in informational],['check','table','detail','affected_rows','key'])
    (output/'cpms_terminology_validation_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--database',default='data/CPMS_RAG.db')
    p.add_argument('--terminology',default='data/terminology/cpms_clinical_terminology.json')
    p.add_argument('--output-dir',default='data/terminology/validation')
    a=p.parse_args()
    report=audit(a.database,a.terminology,a.output_dir)
    print(json.dumps(report,indent=2,ensure_ascii=False))
    raise SystemExit(0 if report['database_mapping_verified'] else 1)
