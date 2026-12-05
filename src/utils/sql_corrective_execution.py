"""Bounded SQL correction orchestration; no database or LLM dependencies."""
from copy import deepcopy
from time import perf_counter
from .sql_correction_policy import decide_correction
from .answer_correction_eligibility import answer_correction_eligibility


def run_corrective_execution(*, question, database, semantic_context,
                             execute_sql, reflect, max_retries=2,
                             regenerate_answer=None):
    """Callbacks: execute_sql(question, context, feedback), reflect(question, result).

    reflect returns a fresh validation snapshot. Optional regenerate_answer
    returns only a replacement answer string; SQL evidence remains unchanged.
    The caller must bind callbacks to the selected database and semantic intent.
    No answer is published by this utility.
    """
    if type(max_retries) is not int or not 0 <= max_retries <= 2:
        raise ValueError('max_retries must be an integer between 0 and 2')
    history = []
    retries = 0
    feedback = None
    result = None
    action = 'STOP'
    reason = 'No validated cycle'
    accepted = False
    run_start = perf_counter()
    while True:
        cycle_start = perf_counter()
        cycle_type = feedback['action'] if feedback else 'INITIAL_SQL'
        cycle = dict(cycle=retries, cycle_type=cycle_type,
                     feedback=deepcopy(feedback), sql_executed_in_cycle=False,
                     sql_evidence_reused=False, sql_invoked_in_cycle=False,
                     timing=dict(sql_agent_seconds=None, reflection_seconds=None,
                                 answer_correction_seconds=None, total_cycle_seconds=None))
        history.append(cycle)
        phase = 'execution'
        try:
            if feedback and feedback['action'] == 'REGENERATE_ANSWER':
                phase = 'answer_correction'
                cycle['sql_evidence_reused'] = True
                cycle['result'] = deepcopy(result)
                cycle['result']['answer_verified'] = False
                started = perf_counter()
                try:
                    revised = regenerate_answer(question, deepcopy(result), deepcopy(feedback))
                finally:
                    cycle['timing']['answer_correction_seconds'] = perf_counter() - started
                if not isinstance(revised, str) or not revised.strip():
                    raise ValueError('Missing revised answer')
                result = deepcopy(result)
                result['answer'] = revised
            else:
                result = None
                cycle['sql_invoked_in_cycle'] = True
                started = perf_counter()
                try:
                    result = deepcopy(execute_sql(question, semantic_context, deepcopy(feedback)))
                finally:
                    cycle['timing']['sql_agent_seconds'] = perf_counter() - started
            if not isinstance(result, dict) or result.get('database') != database:
                raise ValueError('Invalid result or database mismatch')
            result['answer_verified'] = False
            cycle['result'] = deepcopy(result)
            cycle['sql_executed_in_cycle'] = cycle['sql_invoked_in_cycle'] and (result.get('sql_executed') is True or result.get('any_sql_executed') is True)
            phase = 'evidence_validation'
            query = result.get('final_sql_query')
            records = result.get('accepted_execution_history') or []
            matching = [r for r in records if r.get('query') == query]
            complete = bool(matching) and all(r.get('sql_executed') is True and r.get('result_complete') is True and r.get('result_truncated') is False and not r.get('execution_error') for r in matching)
            truncated = any(r.get('result_truncated') is True for r in matching)
            phase = 'reflection'
            started = perf_counter()
            try:
                validation = deepcopy(reflect(question, deepcopy(result)))
            finally:
                cycle['timing']['reflection_seconds'] = perf_counter() - started
            cycle['validation'] = deepcopy(validation)
            phase = 'correction_policy'
            decision = decide_correction(validation, sql_executed=result.get('sql_executed'), result_truncated=truncated, retry_count=retries, max_retries=max_retries)
            cycle['decision'] = deepcopy(decision)
            action, reason = decision['action'], decision['reason']
            if action == 'ACCEPT':
                # Until evidence roles are explicitly tracked, require every
                # accepted-attempt query record to be complete and consistent.
                all_complete = isinstance(records, list) and bool(records) and all(
                    isinstance(r, dict) and r.get('database') == database
                    and isinstance(r.get('query'), str) and bool(r['query'].strip())
                    and isinstance(r.get('result'), str) and bool(r['result'].strip())
                    and r.get('sql_executed') is True
                    and r.get('result_complete') is True
                    and r.get('result_truncated') is False
                    and not r.get('execution_error') for r in records)
                final_value = result.get('final_sql_result')
                consistent = bool(matching) and all(r.get('result') == final_value for r in matching)
                accepted = complete and all_complete and consistent and isinstance(query, str) and bool(query.strip()) and isinstance(result.get('answer'), str) and bool(result['answer'].strip())
                if accepted:
                    result['answer_verified'] = True
                    history[-1]['result']['answer_verified'] = True
                else:
                    action, reason = 'STOP', 'Missing complete or consistent accepted execution evidence'
                break
            if not decision['retry_allowed'] or retries >= max_retries:
                break
            if action == 'REGENERATE_ANSWER' and regenerate_answer is None:
                action, reason = 'STOP', 'Answer correction callback unavailable'
                break
            if action == 'REGENERATE_ANSWER':
                eligible, eligibility_reason = answer_correction_eligibility(result, validation)
                if not eligible:
                    action, reason = 'STOP', eligibility_reason
                    break
            if not isinstance(query, str) or not query.strip():
                action, reason = 'STOP', 'Previous SQL unavailable'
                break
            feedback = dict(deepcopy(decision), previous_sql=query)
            history[-1].update(effective_action=action, effective_reason=reason)
            retries += 1
        except Exception as exc:
            action, reason = 'STOP', f'Correction cycle failed: {type(exc).__name__}'
            accepted = False
            cycle.update(error_type=type(exc).__name__, error_phase=phase)
            if 'result' in cycle:
                cycle['result']['answer_verified'] = False
            break
        finally:
            cycle['timing']['total_cycle_seconds'] = perf_counter() - cycle_start
    if history:
        history[-1].update(effective_action=action, effective_reason=reason)
    return dict(accepted=accepted, answer=result['answer'] if accepted else None,
                correction_action=action, correction_termination_reason=reason,
                reflection_retry_count=retries, max_reflection_retries=max_retries,
                total_corrective_seconds=perf_counter() - run_start, cycles=history)
