"""Offline integration of actual selector and supervisor methods."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.utils.semantic_context_selector import SemanticContextSelector
from src.terminology.cpms_terminology import CPMSTerminology

class TestSupervisorCPMSContext(unittest.TestCase):
    def setUp(self):
        self.g = MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
        self.g.question_intent_identifier = QuestionIntentIdentifier()
        self.g.graph = Mock()
        self.g.graph.invoke.side_effect = lambda state: state
        self.g.cpms_semantic_selector = Mock(wraps=SemanticContextSelector(Path(__file__).resolve().parents[1] / 'data/semantic_layers/cpms_semantic_layer.json'))
        self.g.sql_agent_cpms = Mock()
        self.g.reflection_agent = Mock()
        self.g.reflection_agent.grade_context.return_value = 'PARTIAL'
        self.g.reflection_agent.last_validation_result = {}
        self.matcher = CPMSTerminology()

    def check_scope(self, q, scope, matches=None):
        matches = self.matcher.identify_terms(q) if matches is None else matches
        sql = 'SELECT COUNT(*) FROM StudySpecialty WHERE IsManagingSpecialty = 1'
        state = self.g.answer(q, normalisation_result={'cpms_terminology_matches': matches})
        def answer(**kwargs):
            self.assertEqual(self.g.cpms_semantic_selector.get_context.call_count, 1)
            self.assertEqual(json.loads(kwargs['semantic_context'])['specialty_assignment_context']['scope'], scope)
            return {'answer':'synthetic', 'sql_executed':True, 'intermediate_steps':[(SimpleNamespace(tool='sql_db_query', tool_input=sql), '[(1,)]')]}
        self.g.sql_agent_cpms.answer.side_effect = answer
        result = self.g.run_sql_cpms(state)
        calls = self.g.cpms_semantic_selector.get_context.call_args_list
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertEqual(call.kwargs['question'], q)
            self.assertEqual(call.kwargs['intent_context'], result['question_intent_context'])
            self.assertEqual(call.kwargs['cpms_terminology_matches'], matches)
        self.assertEqual(calls[0].kwargs['sql_query'], '')
        self.assertEqual(calls[1].kwargs['sql_query'], sql)
        pre = json.loads(result['pre_sql_semantic_context'])
        post = json.loads(result['post_sql_semantic_context'])
        self.assertEqual(pre['specialty_assignment_context'], post['specialty_assignment_context'])
        self.assertEqual(self.g.reflection_agent.grade_context.call_args.kwargs['semantic_context'], result['post_sql_semantic_context'])
        return post['specialty_assignment_context']

    def test_unrestricted(self):
        self.assertTrue(self.check_scope('How many Cancer studies?', 'unrestricted')['prohibit_assignment_filter'])

    def test_managing(self):
        self.assertEqual(self.check_scope('How many Cancer managing specialty studies?', 'managing_only')['required_filter']['value'], 1)

    def test_non_managing(self):
        self.assertEqual(self.check_scope('How many Diabetes non-managing specialty studies?', 'non_managing_only')['required_filter']['value'], 0)

    def test_unresolved(self):
        context = self.check_scope(
            'Total recruitment for Cancer MS',
            'unresolved'
        )

        self.assertFalse(context['resolved'])
        self.assertIsNone(context['required_filter'])
        self.assertIsNone(context['prohibit_assignment_filter'])

if __name__ == '__main__':
    unittest.main(verbosity=2)
