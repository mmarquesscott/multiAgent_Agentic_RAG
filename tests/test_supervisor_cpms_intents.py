"""Offline supervisor method tests; no API calls, graph compilation or SQL execution."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from src.agents.supervisor_graph import MultiAgentRAGGraph
from src.utils.question_intent_identifier import QuestionIntentIdentifier
from src.terminology.cpms_terminology import CPMSTerminology

class TestSupervisorCPMSIntents(unittest.TestCase):
    def setUp(self):
        self.graph = MultiAgentRAGGraph.__new__(MultiAgentRAGGraph)
        self.graph.question_intent_identifier = QuestionIntentIdentifier()
        self.graph.graph = Mock()
        self.graph.graph.invoke.side_effect = lambda state: state
        self.graph.cpms_semantic_selector = Mock()
        self.graph.cpms_semantic_selector.get_context.return_value = '{"tables": []}'
        self.graph.sql_agent_cpms = Mock()
        self.graph.sql_agent_cpms.answer.return_value = {'answer':'synthetic', 'sql_executed':True, 'intermediate_steps':[(SimpleNamespace(tool='sql_db_query', tool_input='SELECT 1'), '[(1,)]')]}
        self.graph.reflection_agent = Mock()
        self.graph.reflection_agent.grade_context.return_value = 'FULL'
        self.graph.reflection_agent.last_validation_result = {}
        self.terminology = CPMSTerminology()

    def test_state_and_scope(self):
        for q, scope in [('How many Cancer studies?', 'unrestricted'), ('How many studies have Cancer as their managing specialty?', 'managing_only'), ('How many studies have Cancer as a non-managing specialty?', 'non_managing_only')]:
            with self.subTest(q=q):
                matches = self.terminology.identify_terms(q)
                state = self.graph.answer(q, normalisation_result={'cpms_terminology_matches':matches})
                self.assertEqual(state['cpms_terminology_matches'], matches)
                result = self.graph.run_sql_cpms(state)
                context = result['question_intent_context']
                self.assertEqual(context['specialty_assignment_context']['scope'], scope)
                self.assertEqual(result['question_intents'], context['confirmed_intents'])

    def test_missing_metadata(self):
        state = self.graph.answer('How many Cancer studies?')
        self.assertEqual(state['cpms_terminology_matches'], [])
        result = self.graph.run_sql_cpms(state)
        self.assertEqual(result['question_intent_context']['specialty_assignment_context']['scope'], 'unresolved')

    def test_original_and_expanded_forwarded_before_sql(self):
        q = 'How many Cancer studies?'
        expanded = q + ' (NIHR)'
        matches = self.terminology.identify_terms(q)
        state = self.graph.answer(q, expanded_question=expanded, normalisation_result={'cpms_terminology_matches':matches})
        identifier = Mock(wraps=self.graph.question_intent_identifier)
        self.graph.question_intent_identifier = identifier
        original_answer = self.graph.sql_agent_cpms.answer.return_value
        def answer(**kwargs):
            identifier.identify.assert_called_once_with(question=q, database='CPMS', normalized_question=expanded, canonical_concepts=[], cpms_terminology_matches=matches)
            self.assertEqual(kwargs['question'], expanded)
            return original_answer
        self.graph.sql_agent_cpms.answer.side_effect = answer
        self.graph.run_sql_cpms(state)

if __name__ == '__main__':
    unittest.main(verbosity=2)
