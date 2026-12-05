"""Conservative, independent correction decisions for SQL reflection."""
from enum import Enum


class CorrectionAction(str, Enum):
    ACCEPT = 'ACCEPT'
    REGENERATE_SQL = 'REGENERATE_SQL'
    REGENERATE_ANSWER = 'REGENERATE_ANSWER'
    RETRIEVE_EVIDENCE = 'RETRIEVE_EVIDENCE'
    REQUEST_CLARIFICATION = 'REQUEST_CLARIFICATION'
    STOP = 'STOP'


DIMENSIONS = ('evidence_relevance', 'business_concept_alignment',
              'entity_grain_correctness', 'aggregation_correctness',
              'temporal_correctness', 'mandatory_rule_compliance',
              'evidence_completeness', 'answer_faithfulness')
SQL_DIMENSIONS = {'entity_grain_correctness', 'aggregation_correctness', 'temporal_correctness'}
STRUCTURAL_RULES = {'row_count', 'distinct_aggregation', 'required_filter', 'exclude_null',
                    'exclude_blank', 'required_column', 'required_order_by', 'required_limit',
                    'specialty_assignment_scope'}


def decide_correction(validation, *, sql_executed, result_truncated=False,
                      retry_count=0, max_retries=2):
    """Return a decision only; never execute SQL or publish an answer.

    Supply the current cycle's validation snapshot and confirmed execution flags.
    Unclassified failures and incomplete validation fail closed.
    """
    if any(type(n) is not int or n < 0 for n in (retry_count, max_retries)):
        raise ValueError('Retry counts must be nonnegative integers')
    failed, rule_ids, instructions = [], [], []
    def decision(action, reason):
        return dict(action=action.value, retry_allowed=action in {
            CorrectionAction.REGENERATE_SQL, CorrectionAction.REGENERATE_ANSWER,
            CorrectionAction.RETRIEVE_EVIDENCE}, reason=reason,
            failed_dimensions=failed, failed_rule_ids=rule_ids,
            correction_instructions=instructions)
    stop = lambda reason: decision(CorrectionAction.STOP, reason)
    if type(sql_executed) is not bool or type(result_truncated) is not bool:
        return stop('Invalid execution flags')
    if not isinstance(validation, dict):
        return stop('Missing validation snapshot')
    llm = validation.get('llm_validation')
    det = validation.get('deterministic_validation')
    checks = validation.get('consolidated_rule_checks', [])
    trace = validation.get('context_optimisation') or {}
    if not isinstance(trace, dict) or trace.get('error'):
        return stop('Invalid semantic context')
    if not isinstance(checks, list) or any(not isinstance(c, dict) for c in checks):
        return stop('Invalid rule assessments')
    raw = det.get('all_rule_checks', []) if isinstance(det, dict) else []
    if not isinstance(raw, list) or any(not isinstance(c, dict) for c in raw):
        return stop('Invalid deterministic assessments')
    uncertainties = {c.get('uncertainty_type') for c in raw + checks if c.get('status') == 'UNKNOWN'}
    if uncertainties & {'conflicting_semantic_context', 'missing_semantic_context', 'invalid_semantic_context', 'sql_parse_failure'}:
        return stop('Protected semantic or parsing uncertainty')
    if 'unresolved_question_intent' in uncertainties:
        return decision(CorrectionAction.REQUEST_CLARIFICATION, 'Question intent is unresolved')
    if isinstance(det, dict) and det.get('sql_parsed') is False:
        return stop('SQL parsing failed')
    if not isinstance(llm, dict) or any(llm.get(k) not in {'PASS','FAIL','UNKNOWN','NOT_APPLICABLE'} for k in DIMENSIONS):
        return stop('Incomplete structured validation')
    statuses = {k: llm[k] for k in DIMENSIONS}
    compliance = validation.get('mandatory_rule_compliance')
    if compliance not in {'PASS','FAIL','UNKNOWN','NOT_APPLICABLE'}:
        return stop('Missing consolidated compliance')
    statuses['mandatory_rule_compliance'] = compliance
    failed.extend(k for k,v in statuses.items() if v == 'FAIL')
    violations = [c for c in checks if c.get('status') == 'FAIL']
    rule_ids.extend(dict.fromkeys(c['rule_id'] for c in violations if isinstance(c.get('rule_id'), str)))
    unknown = any(v == 'UNKNOWN' for v in statuses.values()) or any(c.get('status') == 'UNKNOWN' and c.get('mandatory', True) for c in checks)
    grade = validation.get('context_grade')
    if grade == 'FULL':
        if sql_executed and not result_truncated and validation.get('sql_context_truncated') is False and not failed and not unknown and not violations and statuses['evidence_relevance'] == 'PASS':
            return decision(CorrectionAction.ACCEPT, 'Successful fully verified cycle')
        return stop('Inconsistent FULL validation')
    if grade not in {'PARTIAL','NONE'}:
        return stop('Invalid validation grade')
    if retry_count >= max_retries:
        return stop('Reflection retry budget exhausted')
    if not sql_executed:
        return stop('Execution failure requires separate diagnosis')
    if trace.get('exceeds_limit') or (validation.get('sql_context_truncated') and not result_truncated):
        return stop('Context limitation requires separate diagnosis')
    if unknown:
        return stop('Unresolved validation uncertainty')
    structural = bool(violations) and all(c.get('validation_type') in STRUCTURAL_RULES and c.get('validation_method') == 'deterministic' for c in violations)
    # A deterministic count_query FAIL currently means no count was found.
    # Do not infer recovery from UNKNOWN or arbitrary LLM rule failures.
    missing_count = bool(violations) and all(
        c.get('validation_type') == 'count_query'
        and c.get('validation_method') == 'deterministic'
        and (c.get('failure_type') == 'missing_count_evidence'
             or ('failure_type' not in c and c.get('evidence') ==
                 'No corresponding count query was found in the supplied SQL execution history.'))
        for c in violations)
    if (missing_count and statuses['evidence_completeness'] == 'FAIL'
            and statuses['evidence_relevance'] == 'PASS'
            and statuses['business_concept_alignment'] == 'PASS'
            and not (set(failed) & SQL_DIMENSIONS)):
        instructions.append('Execute a separate COUNT(*) query over the same table and filters as the record query, without LIMIT or OFFSET. Preserve the requested population and retrieve all required evidence in this cycle.')
        return decision(CorrectionAction.RETRIEVE_EVIDENCE, 'Required count evidence is missing')
    if violations and not structural:
        return stop('Unclassified rule violation')
    if compliance == 'FAIL' and not structural:
        return stop('Mandatory violation has no confirmed structural correction')
    if set(failed) & {'business_concept_alignment','evidence_relevance'}:
        return stop('Semantic or relevance failure requires diagnosis')
    if set(failed) & SQL_DIMENSIONS or structural:
        instructions.extend(f'Correct {k} while preserving original intent and documented rules.' for k in failed if k in SQL_DIMENSIONS)
        instructions.extend(str(c.get('evidence') or c.get('rule_id') or 'Correct structural violation') for c in violations)
        return decision(CorrectionAction.REGENERATE_SQL, 'Confirmed SQL structural or analytical failure')
    if result_truncated or 'evidence_completeness' in failed:
        instructions.append('Recover complete evidence without changing requested population or metric.')
        return decision(CorrectionAction.RETRIEVE_EVIDENCE, 'Incomplete execution evidence')
    if failed == ['answer_faithfulness']:
        instructions.append('Revise answer using existing verified SQL evidence only.')
        return decision(CorrectionAction.REGENERATE_ANSWER, 'Answer-only failure')
    return stop('No confirmed corrective action')
