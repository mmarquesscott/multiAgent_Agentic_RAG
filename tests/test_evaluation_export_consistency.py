"""Offline export integrity checks; synthetic evidence, temporary files only."""
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
from copy import deepcopy
from langchain_core.agents import AgentAction
from src.utils import evaluation_logger as log
from src.agents.supervisor_graph import MultiAgentRAGGraph
from tests.test_evaluation_export_baseline import evaluate


def run(case, path):
    read = lambda: json.loads(path.read_text(encoding='utf-8'))
    save = log.save_evaluation_record
    if case == 'EC01':
        original = {'question_id':'Q1','nested':{'values':[1,2]}}
        saved = save(original)
        original['nested']['values'].append(3)
        saved['nested']['values'].append(4)
        assert read()[0]['nested']['values'] == [1,2]
    elif case == 'EC02':
        path.write_text(json.dumps([{'question_id':'old','generated_answer':'legacy'}]), encoding='utf-8')
        save({'question_id':'old','generated_answer':'new'})
        assert len(read()) == 2 and read()[0]['generated_answer'] == 'legacy'
    elif case == 'EC03':
        action = AgentAction(tool='sql_db_query', tool_input={'query':'SELECT 1'}, log='synthetic')
        save({'question_id':'Q','steps':[(action,'[(1,)]')]})
        item = read()[0]['steps'][0]
        assert item[0]['data']['tool_input'] == {'query':'SELECT 1'} and item[1] == '[(1,)]'
    elif case in ('EC04','EC05','EC06'):
        save({'question_id':'Q','run_id':'unique'})
        before = path.read_bytes()
        bad = {'question_id':'Q2'}
        if case == 'EC04': bad['run_id'] = 'unique'
        if case == 'EC05': bad['value'] = float('nan')
        if case == 'EC06': bad['value'] = object()
        try: save(bad)
        except (ValueError, TypeError): pass
        else: raise AssertionError('Invalid record accepted')
        assert path.read_bytes() == before and not list(path.parent.glob('*.tmp'))
    elif case == 'EC07':
        path.write_text('{broken', encoding='utf-8')
        before = path.read_bytes()
        try: save({'question_id':'Q'})
        except ValueError: pass
        else: raise AssertionError('Corrupt collection overwritten')
        assert path.read_bytes() == before
    elif case in ('EC08','EC09'):
        g = MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
        g.answer_agent = Mock(); g.answer_agent.generate.return_value = 'website answer'
        state = dict(question='Q',original_question='Q',current_question='Q',question_id='W',question_type='simple',website_context='web evidence',dataset_context='',context_grade='FULL',website_docs=[],dataset_docs=[],evaluation_mode=case=='EC08')
        out = g.generate_answer(state)
        assert out['answer'] == 'website answer'
        if case == 'EC08':
            r = read()[0]; assert r['generated_answer'] == out['answer'] and r['retrieved_contexts'] == ['web evidence'] and r['run_id']
        else: assert not path.exists()
    elif case in ('EC10','EC11'):
        g = MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
        g.graph = Mock(); g.graph.invoke.return_value = {'route':'sql_cpms' if case=='EC10' else 'sql_bpor','answer':'synthetic'}
        out = g.answer('Q', evaluation_mode=False)
        assert out['answer'] == 'synthetic' and not path.exists()
    else:
        db = 'CPMS_RAG' if case in ('EC12','EC14') else 'BPoR'
        checks, observed = evaluate(db, 'EE05' if case in ('EC12','EC13') else 'EE06', path)
        assert all(checks.values()), checks
        state = observed['state']; r = read()[-1]; cycles = state['sql_correction_history']
        assert r['sql_cycle_assessments'] == state['sql_cycle_assessments']
        assert r['initial_sql_result'] == cycles[0]['result'].get('final_sql_result')
        assert r['final_sql_result'] == cycles[-1]['result'].get('final_sql_result')
        assert r['initial_candidate_answer'] == state['initial_candidate_answer']
        assert r['final_candidate_answer'] == state['final_candidate_answer']
        assert r['total_response_seconds'] >= 0
        assert r['published_answer'] == (state['answer'] if state['answer_published'] else None)
        before = deepcopy(r); state['sql_correction_history'].clear()
        assert read()[-1] == before


def main():
    rows=[]
    for i in range(1,16):
        case=f'EC{i:02d}'
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'evaluation.json'
                with patch.object(log,'OUTPUT_FILE',path): run(case,path)
            rows.append(dict(case=case,passed=True)); print(case,'PASS')
        except Exception as exc:
            rows.append(dict(case=case,passed=False,error_type=type(exc).__name__,error=str(exc))); print(case,'FAIL',repr(exc))
    passed=sum(r['passed'] for r in rows)
    report=Path('data/evaluation_export_consistency_results.json'); report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(dict(total=len(rows),passed=passed,results=rows),indent=2),encoding='utf-8')
    print(f'Passed: {passed}/{len(rows)}; report: {report}')
    return int(passed!=len(rows))

if __name__=='__main__': raise SystemExit(main())
