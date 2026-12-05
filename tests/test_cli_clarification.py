"""Controlled clarification tests using actual CLI main; no live services."""
import json
import traceback
from pathlib import Path
from copy import deepcopy
from unittest.mock import Mock, patch
from contextlib import redirect_stdout
from io import StringIO
from scripts import ask_question_multi_agent as cli


def main():
    rows = []
    fallback = 'A fully verified SQL answer is not available.'
    for route in ('sql_cpms', 'sql_bpor'):
        expected = ('Please clarify the intended business definition or specialty assignment scope before I can provide a verified answer.' if route == 'sql_cpms' else 'Please clarify the intended business definition or requested study population before I can provide a verified answer.')
        cases = [
            ('consistent', {}, True),
            ('arbitrary_candidate', {'answer': 'UNVERIFIED_FACT_927'}, True),
            ('verified', {'answer_verified': True}, False),
            ('published', {'answer_published': True}, False),
            ('full_grade', {'context_grade': 'FULL'}, False),
            ('missing_verification', {}, False),
            ('associated_sources', {'sources': ['PRIVATE_SOURCE_927']}, True),
            ('none_grade', {'context_grade': 'NONE', 'sql_executed': False}, True),
        ]
        for label, overrides, allowed in cases:
            name = route + '_' + label
            state = dict(route=route, answer='CANDIDATE_927', sources=[], context_grade='PARTIAL', sql_executed=True, answer_verified=False, answer_published=False, correction_action='REQUEST_CLARIFICATION')
            state.update(overrides)
            if label == 'missing_verification':
                del state['answer_verified']
            before = deepcopy(state)
            agent = Mock(); agent.answer.return_value = state
            normalizer = Mock(); normalizer.expand.return_value = dict(original_query='question', expanded_query='question')
            stream = StringIO(); logger = Mock()
            try:
                with patch.object(cli, 'create_rag_agent', return_value=agent), patch.object(cli, 'SemanticQueryExpander', return_value=normalizer), patch.object(cli, 'setup_logging', return_value='controlled.log'), patch.object(cli, 'logger', logger), patch('builtins.input', side_effect=['question', 'quit']), redirect_stdout(stream):
                    cli.main()
                output = stream.getvalue()
                final_logs = [c.args for c in logger.info.call_args_list if c.args and '=== FINAL ANSWER ===' in str(c.args[0])]
                source_logs = [c.args for c in logger.debug.call_args_list if c.args and str(c.args[0]) == 'Source: %s']
                assert len(final_logs) == 1, 'Expected one final-answer log'
                message = expected if allowed else fallback
                assert message in output and message in repr(final_logs), 'Incorrect response'
                assert (fallback if allowed else expected) not in output, 'Unexpected alternative response'
                for marker in ('CANDIDATE_927', 'UNVERIFIED_FACT_927', 'PRIVATE_SOURCE_927'):
                    assert marker not in output and marker not in repr(final_logs) and marker not in repr(source_logs), 'Candidate or source exposed'
                assert not source_logs, 'Rejected sources logged'
                assert state == before, 'CLI mutated state'
                passed = True; error = None
            except Exception as exc:
                passed = False; error = repr(exc); traceback.print_exc()
            rows.append(dict(name=name, route=route, clarification_expected=allowed, passed=passed, error=error))
            print(name, 'PASS' if passed else 'FAIL', error or '')
    report = dict(total=len(rows), passed=sum(r['passed'] for r in rows), results=rows)
    p = Path('data/cli_clarification_results.json'); p.parent.mkdir(exist_ok=True)
    if p.exists(): p = p.with_name('cli_clarification_rerun.json')
    p.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"Passed: {report['passed']}/{report['total']}; report: {p}")
    return int(report['passed'] != report['total'])

if __name__ == '__main__': raise SystemExit(main())
