"""Fail-closed eligibility for answer-only correction; no database access."""
from .sql_correction_policy import DIMENSIONS


def answer_correction_eligibility(result, validation):
    """Return (eligible, reason). Conservative: all accepted records must be complete."""
    if not isinstance(result, dict) or not isinstance(validation, dict):
        return False, 'Missing result or validation'
    if result.get('sql_executed') is not True:
        return False, 'SQL not successfully executed'
    query, value = result.get('final_sql_query'), result.get('final_sql_result')
    if not isinstance(query, str) or not query.strip() or not isinstance(value, str) or not value.strip():
        return False, 'Missing final SQL or result'
    records = result.get('accepted_execution_history')
    if not isinstance(records, list) or not records:
        return False, 'Missing accepted execution records'
    for record in records:
        if (not isinstance(record, dict) or record.get('database') != result.get('database')
                or not isinstance(record.get('query'), str) or not record['query'].strip()
                or not isinstance(record.get('result'), str) or not record['result'].strip()
                or record.get('sql_executed') is not True or record.get('result_complete') is not True
                or record.get('result_truncated') is not False or record.get('execution_error')):
            return False, 'Incomplete or inconsistent accepted execution record'
    matching = [r for r in records if r['query'] == query]
    if not matching or any(r['result'] != value for r in matching):
        return False, 'Final SQL result does not match execution records'
    dims = validation.get('llm_validation')
    if not isinstance(dims, dict) or validation.get('sql_context_truncated') is not False:
        return False, 'Incomplete validation context'
    required = {'evidence_relevance', 'business_concept_alignment', 'evidence_completeness'}
    for dim in DIMENSIONS:
        allowed = {'FAIL'} if dim == 'answer_faithfulness' else {'PASS'} if dim in required else {'PASS', 'NOT_APPLICABLE'}
        if dims.get(dim) not in allowed:
            return False, 'Ineligible validation dimension: ' + dim
    if validation.get('mandatory_rule_compliance') not in ('PASS', 'NOT_APPLICABLE'):
        return False, 'Unresolved mandatory compliance'
    checks = validation.get('consolidated_rule_checks')
    if not isinstance(checks, list) or any(not isinstance(c, dict) or c.get('status') not in ('PASS', 'NOT_APPLICABLE') for c in checks):
        return False, 'Unresolved rule assessment'
    return True, 'Complete consistent evidence and answer-only failure'
