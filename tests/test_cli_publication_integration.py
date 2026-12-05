"""Exercise real CLI main with controlled Supervisor responses; no live services."""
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
    def run(name, route, overrides, allowed, clarification=False):
        marker = 'CANDIDATE_' + name
        source = 'SOURCE_' + name
        state = dict(route=route, answer=marker, sources=[source], context_grade='FULL',
                     sql_executed=True, answer_verified=True, answer_published=True,
                     correction_action='ACCEPT')
        state.update(overrides)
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
            assert (source in repr(source_logs)) is allowed, 'Source log mismatch'
            assert state == before, 'CLI mutated Supervisor state'
            if allowed:
                assert marker in output and marker in repr(final_logs), 'Valid answer suppressed'
            else:
                assert marker not in output and marker not in repr(final_logs), 'Rejected candidate exposed'
                assert 'A fully verified SQL answer is not available.' in output, 'Missing fallback'
            passed = True; error = None
            clarification_preserved = ('Please clarify' in output) if clarification else None
        except Exception as exc:
            passed = False; error = repr(exc); clarification_preserved = None
            traceback.print_exc()
        rows.append(dict(name=name, route=route, passed=passed, error=error, clarification_preserved=clarification_preserved))
        print(name, 'PASS' if passed else 'FAIL', error or '', 'clarification preserved: '+str(clarification_preserved) if clarification else '')
    for route in ('sql_cpms','sql_bpor'):
        for label, overrides in [('valid',{}),('unverified',{'answer_verified':False}),('missing_verification',{'answer_verified':None}),('unpublished',{'answer_published':False}),('partial',{'context_grade':'PARTIAL'}),('none',{'context_grade':'NONE'}),('failed',{'sql_executed':False}),('truthy_execution',{'sql_executed':1}),('truthy_publication',{'answer_published':'yes'}),('truthy_verification',{'answer_verified':1}),('stop',{'correction_action':'STOP'}),('blank',{'answer':'  '}),('null',{'answer':None}),('nontext',{'answer':42}),('clarify',{'correction_action':'REQUEST_CLARIFICATION','answer':'Please clarify your question.','answer_published':False})]:
            run(route+'_'+label,route,overrides,label=='valid',label=='clarify')
    for grade in ('FULL','PARTIAL','NONE'):
        run('website_'+grade,'website',dict(context_grade=grade,sql_executed=None,answer_verified=None,answer_published=None,correction_action=None),True)
    report=dict(total=len(rows),passed=sum(r['passed'] for r in rows),results=rows)
    p=Path('data/cli_publication_integration_results.json'); p.parent.mkdir(exist_ok=True)
    if p.exists(): p=p.with_name('cli_publication_integration_rerun.json')
    p.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"Passed: {report['passed']}/{report['total']}; report: {p}")
    return int(report['passed']!=report['total'])

if __name__=='__main__': raise SystemExit(main())
