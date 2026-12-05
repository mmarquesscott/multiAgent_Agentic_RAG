"""Test per-question correction state without APIs or database access."""
import json
from pathlib import Path
from unittest.mock import Mock
from src.agents.supervisor_graph import AgentState, MultiAgentRAGGraph

EXPECTED = dict(reflection_retry_count=0, max_reflection_retries=2,
    correction_action=None, correction_feedback=None, reflection_history=[],
    sql_correction_history=[], initial_sql_query=None, initial_context_grade=None,
    correction_termination_reason=None)

def main():
    graph = MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
    graph.graph = Mock()
    graph.graph.invoke.side_effect = lambda state: state
    results = []
    def check(name, condition):
        results.append({'test': name, 'passed': bool(condition)})
        print(name, 'PASS' if condition else 'FAIL')
    check('state_schema', set(EXPECTED) <= set(AgentState.__annotations__))
    first = graph.answer('How many CPMS studies?')
    check('initial_defaults', all(first[k] == v for k,v in EXPECTED.items()))
    check('website_retry_independence', first['retry_count']==0 and first['max_retries']==2)
    check('question_preserved', first['original_question']=='How many CPMS studies?')
    first['reflection_history'].append({'grade':'PARTIAL'})
    first['sql_correction_history'].append({'sql':'SELECT 1'})
    first['reflection_retry_count']=1
    second = graph.answer('How many BPoR studies?', expanded_question='Expanded BPoR question', evaluation_mode=True, question_id='B01')
    check('new_question_defaults', all(second[k] == v for k,v in EXPECTED.items()))
    check('history_isolation', first['reflection_history'] is not second['reflection_history'] and first['sql_correction_history'] is not second['sql_correction_history'])
    check('history_fields_independent', second['reflection_history'] is not second['sql_correction_history'])
    check('normalisation_preserved', second['current_question']=='Expanded BPoR question' and second['original_question']=='How many BPoR studies?')
    check('evaluation_metadata_preserved', second['evaluation_mode'] is True and second['question_id']=='B01')
    third = graph.answer('What is NIHR?')
    check('website_question_defaults', all(third[k]==v for k,v in EXPECTED.items()))
    check('publication_defaults', third['answer_published'] is None and third['sql_executed'] is None)
    check('one_graph_invocation_per_question', graph.graph.invoke.call_count==3)
    passed=sum(r['passed'] for r in results)
    report=Path('data/supervisor_correction_state_results.json'); report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps({'passed':passed,'total':len(results),'results':results},indent=2),encoding='utf-8')
    print(f'Passed: {passed}/{len(results)}; report: {report}')
    if passed != len(results): raise SystemExit(1)

if __name__=='__main__': main()
