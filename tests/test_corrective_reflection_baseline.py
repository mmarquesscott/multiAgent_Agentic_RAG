"""Controlled baseline for SQL reflection orchestration; no database or API calls."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from src.agents.supervisor_graph import MultiAgentRAGGraph


def run_case(database, grade, executed):
    graph = MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
    query = 'SELECT COUNT(*) FROM ' + ('Study' if database == 'CPMS' else 'studyBPoR')
    observation = '[(7,)]' if executed else 'Error: no such column: example'
    proposed = 'There are 7 studies.'
    action = SimpleNamespace(tool='sql_db_query', tool_input={'query': query})
    history = [{'query_id': 1, 'query': query, 'result': observation,
                'sql_executed': executed, 'result_complete': executed,
                'result_truncated': False, 'execution_error': None if executed else observation}]
    agent = Mock()
    agent.answer.return_value = dict(answer=proposed, output=proposed,
        sql_executed=executed, intermediate_steps=[(action, observation)],
        execution_history=history, accepted_execution_history=history if executed else [])
    graph.sql_agent_cpms = graph.sql_agent_bpor = agent
    graph.cpms_semantic_selector = graph.bpor_semantic_selector = Mock()
    graph.cpms_semantic_selector.get_context.return_value = '{"tables":[]}'
    graph.question_intent_identifier = Mock()
    graph.question_intent_identifier.identify.return_value = {'confirmed_intents': ['aggregate_count']}
    graph.reflection_agent = Mock()
    graph.reflection_agent.grade_context.return_value = grade
    graph.reflection_agent.last_validation_result = {'context_grade': grade,
        'llm_validation': {'aggregation_correctness': 'FAIL' if grade == 'PARTIAL' else 'PASS'}}
    state = {'question': 'How many studies are there?', 'expanded_question': 'How many studies are there?'}
    method = graph.run_sql_cpms if database == 'CPMS' else graph.run_sql_bpor
    result = method(state)
    expected_grade = grade if executed else 'NONE'
    expected_publish = executed and grade == 'FULL'
    expected_reflections = 0 if database == 'BPoR' and not executed else 1
    checks = {
        'single_sql_agent_invocation': agent.answer.call_count == 1,
        'reflection_invocations': graph.reflection_agent.grade_context.call_count == expected_reflections,
        'grade': result['context_grade'] == expected_grade,
        'publication_flag': result['answer_published'] is expected_publish,
        'publication_content': (result['answer'] == proposed) == expected_publish,
        'original_question_preserved': all(c.kwargs.get('question') == state['question'] for c in graph.reflection_agent.grade_context.call_args_list),
    }
    return {'database': database, 'input_grade': grade, 'executed': executed,
        'checks': checks, 'passed': all(checks.values()),
        'sql_agent_calls': agent.answer.call_count,
        'reflection_calls': graph.reflection_agent.grade_context.call_count,
        'correction_gap_observed': executed and grade == 'PARTIAL' and agent.answer.call_count == 1,
        'actual_grade': result['context_grade'], 'answer_published': result['answer_published']}


def main():
    results = []
    for database in ('CPMS', 'BPoR'):
        for grade, executed in [('FULL', True), ('PARTIAL', True), ('NONE', True), ('NONE', False)]:
            try:
                row = run_case(database, grade, executed)
            except Exception as exc:
                row = {'database': database, 'input_grade': grade, 'executed': executed,
                       'passed': False, 'error': repr(exc)}
            results.append(row)
            print(json.dumps(row, ensure_ascii=False))
    report = {'scenarios': len(results), 'passed': sum(r['passed'] for r in results),
              'correction_gaps_observed': sum(r.get('correction_gap_observed', False) for r in results), 'results': results}
    path = Path('data/corrective_reflection_baseline.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"Passed: {report['passed']}/{report['scenarios']}; correction gaps: {report['correction_gaps_observed']}; report: {path}")
    return 0 if report['passed'] == report['scenarios'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
