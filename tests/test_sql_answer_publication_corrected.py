"""Offline baseline of actual Supervisor SQL route publication decisions.
Run from project root: python -m tests.test_sql_answer_publication
Mocks upstream components; does not test UI rendering or live SQL/LLM accuracy.
"""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from src.agents.supervisor_graph import MultiAgentRAGGraph

ROOT = Path(__file__).resolve().parents[1]
MARKER = 'UNVERIFIED_TEST_ANSWER_84721'
CASES = [
    ('verified', 'FULL', True, '[(7,)]', 'FULL', True),
    ('partial', 'PARTIAL', True, '[(7,)]', 'PARTIAL', False),
    ('none', 'NONE', True, '[(7,)]', 'NONE', False),
    ('explicit execution failure', 'FULL', False, 'Error: no such table: Test', 'NONE', False),
    ('no query evidence', 'FULL', True, None, 'NONE', False),
    ('zero count', 'FULL', True, '[(0,)]', 'FULL', True),
    ('unexpected grade', 'INVALID', True, '[(7,)]', None, False),
    ('error observation despite success flag', 'FULL', True, 'Error: no such table: Test', 'NONE', False),
    ('truncated observation despite success flag', 'FULL', True, 'RESULT TRUNCATED', 'NONE', False),
    ('failure flag with successful observation', 'FULL', False, '[(7,)]', 'NONE', False),
]

def run_case(database, case):
    name, grade, executed, observation, expected_grade, publish = case
    graph = MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
    graph.question_intent_identifier = Mock()
    graph.question_intent_identifier.identify.return_value = {'confirmed_intents': ['aggregate_count']}
    graph.reflection_agent = Mock()
    graph.reflection_agent.grade_context.return_value = grade
    graph.reflection_agent.last_validation_result = {'test_fixture': True}
    selector = Mock()
    selector.get_context.return_value = json.dumps({'database': database, 'tables': []})
    agent = Mock()
    table = 'Study' if database == 'CPMS' else 'studyBPoR'
    sql = f'SELECT COUNT(*) FROM {table}'
    proposed = 'Verified count: 0' if name == 'zero count' else MARKER
    steps = [] if observation is None else [(SimpleNamespace(tool='sql_db_query', tool_input=sql), observation)]
    agent.answer.return_value = {'answer': proposed, 'sql_executed': executed, 'intermediate_steps': steps}
    suffix = database.lower()
    setattr(graph, f'{suffix}_semantic_selector', selector)
    setattr(graph, f'sql_agent_{suffix}', agent)
    state = {'question': 'How many studies?', 'expanded_question': 'How many studies?'}
    result = getattr(graph, f'run_sql_{suffix}')(state)
    answer = result.get('answer')
    actual_grade = result.get('context_grade')
    actual_flag = result.get('answer_published')
    leaked = isinstance(answer, str) and proposed in answer and not publish
    checks = {
        'publication_flag': actual_flag is publish,
        'grade': actual_grade == expected_grade if expected_grade is not None else actual_grade != 'FULL',
        'answer': answer == proposed if publish else isinstance(answer, str) and bool(answer.strip()) and not leaked,
    }
    return {'database': database, 'scenario': name, 'expected_grade': expected_grade,
            'actual_grade': actual_grade, 'expected_published': publish, 'actual_published': actual_flag,
            'answer': answer, 'unverified_answer_exposed': leaked,
            'reflection_calls': graph.reflection_agent.grade_context.call_count,
            'checks': checks, 'passed': all(checks.values())}

def main():
    rows = []
    for database in ('CPMS', 'BPoR'):
        for case in CASES:
            try:
                row = run_case(database, case)
            except Exception as exc:
                row = {'database': database, 'scenario': case[0], 'passed': False, 'error': repr(exc)}
            row['id'] = f'AP{len(rows)+1:02d}'
            rows.append(row)
            print(f"{row['id']}: {'PASSED' if row['passed'] else 'GAP'} | {database} | {case[0]} | {row.get('checks', row.get('error'))}")
    summary = {'total': len(rows), 'passed': sum(r['passed'] for r in rows),
               'gaps': sum(not r['passed'] for r in rows),
               'unverified_answers_exposed': sum(r.get('unverified_answer_exposed', False) for r in rows),
               'unexpected_publication_flags': sum(r.get('actual_published') is True and r.get('expected_published') is False for r in rows),
               'test_errors': sum('error' in r for r in rows)}
    path = ROOT / 'data/sql_answer_publication_corrected.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'summary': summary, 'cases': rows}, indent=2), encoding='utf-8')
    for key, value in summary.items(): print(f'{key}: {value}')
    print(f'Report: {path}')
    return 1 if summary['gaps'] else 0

if __name__ == '__main__':
    raise SystemExit(main())
