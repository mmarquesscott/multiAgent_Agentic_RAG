"""Offline policy tests; no LLM or database calls."""
import unittest
from src.agents.reflection_agent import ReflectionAgent

class TestReflectionRuleProtection(unittest.TestCase):
    def check_policy(self, check, allowed, expected, responses=None):
        context = ReflectionAgent._prepare_validation_context({'all_rule_checks':[check]})
        self.assertEqual(len(context['semantic_assessment_tasks']), int(allowed))
        self.assertEqual(len(context['deterministic_rule_checks']), int(not allowed))
        if responses is None:
            responses = [{'rule_id':check['rule_id'], 'status':'PASS', 'evidence':'LLM claim'}]
        result = ReflectionAgent._consolidate_rule_checks([check], responses)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['status'], expected)
        self.assertTrue(result[0]['mandatory'])
        if not allowed:
            self.assertEqual(result[0], check)

    def rule(self, **kwargs):
        return dict({'rule_id':'CPMS_SPECIALTY_SCOPE_001', 'validation_type':'specialty_assignment_scope', 'mandatory':True, 'status':'UNKNOWN', 'validation_method':'llm_required', 'llm_required':True, 'llm_resolution_allowed':True, 'evidence':'Original evidence'}, **kwargs)

    def test_allowed(self): self.check_policy(self.rule(), True, 'PASS')
    def test_protected_reasons(self):
        for reason in ('unresolved_question_intent','conflicting_semantic_context','missing_semantic_context','invalid_semantic_context','sql_parse_failure'):
            with self.subTest(reason=reason):
                self.check_policy(self.rule(uncertainty_type=reason, llm_resolution_allowed=False, llm_required=False, validation_method='deterministic'), False, 'UNKNOWN')
    def test_conflicting_method(self): self.check_policy(self.rule(llm_resolution_allowed=False), False, 'UNKNOWN')
    def test_missing_permission(self):
        rule=self.rule(); del rule['llm_resolution_allowed']; self.check_policy(rule, False, 'UNKNOWN')
    def test_invalid_permission(self): self.check_policy(self.rule(llm_resolution_allowed='true'), False, 'UNKNOWN')
    def test_not_required(self): self.check_policy(self.rule(llm_required=False), False, 'UNKNOWN')
    def test_pass_preserved(self): self.check_policy(self.rule(status='PASS'), False, 'PASS', [{'rule_id':'CPMS_SPECIALTY_SCOPE_001','status':'FAIL'}])
    def test_fail_preserved(self): self.check_policy(self.rule(status='FAIL'), False, 'FAIL')
    def test_duplicate_assessments(self):
        response={'rule_id':'CPMS_SPECIALTY_SCOPE_001','status':'PASS'}
        self.check_policy(self.rule(), True, 'UNKNOWN', [response,response])
    def test_no_assessment(self): self.check_policy(self.rule(), True, 'UNKNOWN', [])
    def test_not_applicable_override(self): self.check_policy(self.rule(), True, 'UNKNOWN', [{'rule_id':'CPMS_SPECIALTY_SCOPE_001','status':'NOT_APPLICABLE'}])
    def test_legacy(self): self.check_policy({'rule_id':'BPOR_TEST','mandatory':True,'status':'UNKNOWN','validation_method':'llm_required'}, True, 'PASS')

if __name__ == '__main__': unittest.main(verbosity=2)
