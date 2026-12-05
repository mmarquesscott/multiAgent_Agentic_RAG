"""Offline character-budget sensitivity analysis of validated B/C reports."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMITS = (15000, 18000, 20000, 21000, 25000, 30000)


def load_report(path, expected_ids):
    raw = path.read_bytes()
    report = json.loads(raw)
    rows = report['results']
    if (report['total'] != report['passed'] or report['gaps'] != 0
            or len(rows) != len(expected_ids)
            or {r['id'] for r in rows} != set(expected_ids)):
        raise ValueError(f'Incomplete or unsuccessful report: {path}')
    for r in rows:
        b, c = r['original'], r['projected']
        if (r['passed'] is not True or type(b) is not int or type(c) is not int
                or not 0 < c <= b or r['exceeds_limit'] != (c > 20000)):
            raise ValueError(f'Invalid scenario: {r}')
    return rows, raw


def analyse(rows, key, limit):
    oversized = [r['id'] for r in rows if r[key] > limit]
    return dict(limit=limit, total=len(rows), within=len(rows)-len(oversized),
                oversized=len(oversized), oversized_ids=oversized,
                coverage_percent=100*(len(rows)-len(oversized))/len(rows),
                excess_characters=sum(max(0,r[key]-limit) for r in rows),
                largest=max(r[key] for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--optimiser', type=Path, default=ROOT/'data/semantic_context_optimiser_results.json')
    p.add_argument('--terminology', type=Path, default=ROOT/'data/terminology_context_preservation_results.json')
    p.add_argument('--output', type=Path, default=ROOT/'data/semantic_context_budget_results.json')
    a = p.parse_args()
    if a.output.resolve() in {a.optimiser.resolve(),a.terminology.resolve()}:
        p.error('Output must differ from inputs')
    original, raw1 = load_report(a.optimiser, [f'{db}{i:02}' for db in ('CP','BP') for i in range(1,7)])
    terminology, raw2 = load_report(a.terminology, [f'TP{i:02}' for i in range(1,11)])
    groups = {'original':original,'terminology':terminology,'combined':original+terminology}
    results = {}
    for name, rows in groups.items():
        results[name] = {config:[analyse(rows,key,n) for n in LIMITS] for config,key in [('B','original'),('C','projected')]}
    rows = groups['combined']
    checks = {'scenario_count':len(rows)==22,'unique_ids':len({r['id'] for r in rows})==22,
              'nonincreasing_sizes':all(r['projected']<=r['original'] for r in rows),
              'monotonic_coverage':all(all(x['within']<=y['within'] for x,y in zip(series,series[1:])) for group in results.values() for series in group.values()),
              'boundary':analyse([{'id':'edge','projected':20000}],'projected',20000)['within']==1 and analyse([{'id':'edge','projected':20001}],'projected',20000)['within']==0,
              'source_reports_unchanged':a.optimiser.read_bytes()==raw1 and a.terminology.read_bytes()==raw2}
    report = dict(total=len(checks),passed=sum(checks.values()),gaps=sum(not v for v in checks.values()),checks=checks,
                  input_sha256={str(a.optimiser):hashlib.sha256(raw1).hexdigest(),str(a.terminology):hashlib.sha256(raw2).hexdigest()},
                  scenarios=[{k:r[k] for k in ('id','original','projected')} for r in rows],
                  minimum_observed_limit=max(r['projected'] for r in rows), sensitivity=results)
    for n,b,c in zip(LIMITS,results['combined']['B'],results['combined']['C']):
        print(f'{n:6} | B {b["within"]}/22 | C {c["within"]}/22 | C oversized: {c["oversized_ids"]}')
    print('Minimum observed limit:',report['minimum_observed_limit'])
    print('Checks:',checks)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Total: {report["total"]} Passed: {report["passed"]} Gaps: {report["gaps"]} Report: {a.output}')
    return int(bool(report['gaps']))

if __name__=='__main__':
    raise SystemExit(main())
