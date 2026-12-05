"""Run corrective reflection regression suites from the project root."""
import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SUITES = (
    ('test_sql_correction_policy', 32),
    ('test_reflection_correction_policy_integration', 20),
    ('test_sql_agent_correction_feedback', 30),
    ('test_sql_agent_backward_compatibility', 24),
    ('test_supervisor_correction_state', 12),
    ('test_sql_corrective_execution', 24),
    ('test_supervisor_cpms_corrective_execution', 18),
    ('test_supervisor_bpor_corrective_execution', 20),
    ('test_answer_correction_eligibility', 40),
    ('test_sql_answer_correction_agent', 64),
    ('test_supervisor_answer_correction', 40),
    ('test_evidence_recovery_pagination_baseline', 30),
)
SUMMARY = re.compile(r'^Passed:\s*(\d+)\s*/\s*(\d+)\s*;', re.M)

def assess(output, returncode, expected):
    matches = SUMMARY.findall(output)
    passed, total = map(int, matches[0]) if len(matches) == 1 else (None, None)
    return dict(passed=passed, total=total, expected=expected, returncode=returncode,
                success=returncode == 0 and passed == total == expected)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout', type=int, default=300, help='Seconds per suite')
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('timeout must be positive')
    root = Path.cwd()
    if not (root/'tests').is_dir() or not (root/'src').is_dir():
        parser.error('Run from the project root containing tests/ and src/')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = root/'data'/'corrective_reflection_regression'/stamp
    folder.mkdir(parents=True, exist_ok=False)
    # Archive existing JSON reports before the suites overwrite their usual outputs.
    import shutil
    archive = folder/'previous_reports'; archive.mkdir()
    for p in (root/'data').glob('*.json'):
        if p.is_file(): shutil.copy2(p, archive/p.name)
    rows = []
    for name, expected in SUITES:
        print(f'Running {name} ({expected}) ...', flush=True)
        started = datetime.now(timezone.utc)
        command = [sys.executable, '-m', 'tests.'+name]
        error = None
        try:
            proc = subprocess.run(command, cwd=root, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=args.timeout)
            output = proc.stdout.decode('utf-8', errors='replace')
            code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or b'').decode('utf-8', errors='replace')
            code = None; error = 'timeout'
        except OSError as exc:
            output = str(exc); code = None; error = type(exc).__name__
        log = folder/(name+'.log'); log.write_text(output, encoding='utf-8')
        row = assess(output, code, expected)
        row.update(module='tests.'+name, error=error, log=log.name,
                   seconds=(datetime.now(timezone.utc)-started).total_seconds())
        # Archive the fresh report only if its printed path resolves inside data/.
        paths = re.findall(r'^Passed:.*?;\s*report:\s*(.+?)\s*$', output, re.M)
        if len(paths)==1 and code is not None:
            p = (root/paths[0]).resolve()
            if p.is_relative_to((root/'data').resolve()) and p.is_file() and p.stat().st_mtime >= started.timestamp()-1:
                dest = folder/(name+'.json'); shutil.copy2(p,dest); row['report']=dest.name
        rows.append(row)
        print(f"  {row['passed']}/{row['total']} {'PASS' if row['success'] else 'FAIL'}", flush=True)
        report = dict(suites=rows, expected_scenarios=sum(n for _,n in SUITES),
                      reported_passed=sum(r['passed'] or 0 for r in rows),
                      reported_total=sum(r['total'] or 0 for r in rows),
                      successful_suites=sum(r['success'] for r in rows),
                      complete=len(rows)==len(SUITES),
                      success=len(rows)==len(SUITES) and all(r['success'] for r in rows))
        (folder/'regression_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"Suites: {report['successful_suites']}/{len(SUITES)}; reported scenarios: {report['reported_passed']}/{report['reported_total']}; expected: {report['expected_scenarios']}")
    print(f'Report: {folder / "regression_results.json"}')
    return 0 if report['success'] else 1

if __name__ == '__main__':
    raise SystemExit(main())
