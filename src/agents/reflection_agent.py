import re
from time import perf_counter
from copy import deepcopy
import json

from typing import Optional, Literal, Any, Dict, List, Union
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

import logging

logger = logging.getLogger(__name__)

from src.utils.sql_semantic_validator import (
    SQLSemanticValidator
)

from src.utils.semantic_context_optimiser import optimise_context

ValidationStatus = Literal[
    "PASS",
    "FAIL",
    "UNKNOWN",
    "NOT_APPLICABLE"
]

class BusinessRuleValidation(BaseModel):

    rule_id: Optional[str] = Field(
        default=None,
        description=(
            "The exact rule identifier from the "
            "semantic layer, when available."
        )
    )

    rule: str = Field(
        description=(
            "The applicable documented business rule "
            "or semantic requirement."
        )
    )

    status: ValidationStatus = Field(
        description=(
            "Whether the applicable requirement is "
            "satisfied by the SQL, retrieved evidence, "
            "contextual interpretation or proposed "
            "answer, according to the scope of the rule."
        )
    )

    evidence: str = Field(
        description=(
            "Specific evidence supporting the assessment. "
            "Depending on the rule, this may include SQL "
            "expressions, execution results, database "
            "attributes, semantic definitions or claims "
            "in the proposed answer. For UNKNOWN, identify "
            "the specific missing evidence and explain "
            "why compliance cannot be established."
        )
    )

class ReflectionValidation(BaseModel):

    evidence_relevance: ValidationStatus

    business_concept_alignment: ValidationStatus

    entity_grain_correctness: ValidationStatus

    aggregation_correctness: ValidationStatus

    temporal_correctness: ValidationStatus

    mandatory_rule_compliance: ValidationStatus

    evidence_completeness: ValidationStatus

    answer_faithfulness: ValidationStatus

    business_rule_checks: list[BusinessRuleValidation] = Field(
        description=(
            "Individual evidence-based assessments of "
            "applicable mandatory business rules, including "
            "structural SQL, contextual semantic and "
            "answer-level requirements. Independently "
            "assess every delegated semantic requirement. "
            "Return one assessment per structured rule_id. "
            "Return an empty list only when no applicable "
            "assessable requirements can be identified. "
            "Report unresolved applicability or missing "
            "semantic definitions in the issues field."
        )
    )

    issues: list[str] = Field(
        default_factory=list
    )

    reasoning: str

class ReflectionAgent:
    """
    Evaluates evidence sufficiency and semantic correctness
    for a multi-agent RAG system.

    Supports:
        - Website retrieval
        - Dataset retrieval
        - SQL database retrieval

    SQL-specific validation is generic and can be used
    across multiple databases.

    The agent evaluates evidence sufficiency and semantic
    correctness before final answer generation.

    When a proposed answer is supplied, the agent also
    evaluates its faithfulness to the retrieved evidence.

    Validation is generic and applicable across multiple
    databases and retrieval sources.
    """

    VALID_GRADES = {"FULL", "PARTIAL", "NONE"}

    SQL_ERROR_PATTERNS = [
        r"^\s*Error:",
        r"sqlite3\.\w*Error",
        r"sqlalchemy\.exc\.",
        r"no such column:",
        r"no such table:",
        r"syntax error",
        r"database is locked",
        r"context_length_exceeded",
        r"RESULT TRUNCATED",
        r"OUTPUT TRUNCATED",
    ]

    SQL_SEMANTIC_VALIDATION = """
    When evaluating SQL evidence, assess semantic
    correctness independently of SQL execution success.

    1. QUESTION ALIGNMENT

    Verify that all explicit requirements in the
    original question are represented in the SQL.

    Verify that the query measures the business
    concept requested by the user.

    Do not introduce assumptions, filters or
    requirements that are not supported by the
    question or documented business definitions.

    Evaluate semantic intent rather than merely
    the presence of matching keywords.

    Distinguish records that satisfy the requested
    concept from records that merely mention it.

    Do not assume that textual similarity establishes
    business or clinical relevance.

    2. TABLE AND COLUMN SELECTION

    Verify that the selected tables, columns and
    joins correspond to the requested business
    concepts.

    Verify that relationships between tables are
    consistent with the documented semantic layer.

    Consider complementary columns identified by
    the semantic layer when a single column cannot
    adequately establish semantic relevance.

    Verify that the retrieved columns provide
    sufficient evidence to validate the requested
    business concept.

    Do not assume that a column used for filtering
    necessarily provides sufficient evidence for
    semantic verification.

    Verify that essential supporting evidence has
    not been removed solely to reduce result size.

    3. GRAIN AND AGGREGATION

    Verify that the aggregation matches the grain
    of the requested entity.

    Distinguish records, events, entities and
    distinct entities.

    Verify grouping, aggregation, distinct counts,
    calculations and denominators.

    Identify potential double counting caused by
    one-to-many or many-to-many relationships.

    Verify that aggregation considers all qualifying
    records rather than an arbitrarily limited subset.

    4. TEMPORAL CORRECTNESS

    Verify that date columns, reference dates,
    reporting periods, comparison operators and
    calculations match the question.

    Distinguish current status from historical
    status and recorded historical activity.

    Do not interpret historical activity as evidence
    of current status without supporting data.

    Do not use current status to establish historical
    status unless the available evidence supports
    that interpretation.

    5. FILTERS AND DATA QUALITY

    Verify that all mandatory filters, exclusions
    and status conditions have been applied.

    Verify that NULL, empty and invalid values are
    handled according to the relevant business rules.

    Identify unnecessary filters that could exclude
    valid records or distort the requested metric.

    Verify that textual predicates correctly
    represent the intended business concept.

    A LIKE predicate or keyword match does not
    guarantee semantic relevance.

    Distinguish positive evidence from:

    - Negated classifications
    - Background information
    - Exclusion criteria
    - Incidental mentions
    - Ambiguous classifications
    - Unrelated contextual references

    Consider the context of negated expressions.

    Do not automatically exclude a record solely
    because it contains a negated reference when
    other evidence establishes its relevance.

    Distinguish exact categorical matching from
    free-text candidate retrieval.

    Verify that substring matching does not
    incorrectly include contradictory categories
    or statuses.

    Do not assume that keyword matching retrieves
    all semantically relevant records.

    If retrieved records contradict the requested
    business concept, identify the filtering
    limitation explicitly.

    6. ENTITY-LEVEL SEMANTICS

    Verify that attributes and statuses belong to
    the correct business entity.

    Do not infer the status of one entity from the
    status of another related entity without a
    documented business rule supporting that inference.

    7. BUSINESS DEFINITIONS

    Apply relevant database semantic definitions,
    metric definitions and business rules.

    Distinguish mandatory business rules from
    optional recommendations.

    If an essential business definition is missing
    or ambiguous, do not assume it is correct.

    Evaluate the actual SQL and retrieved evidence
    against the applicable semantic rules.

    Do not assign PASS merely because the SQL
    references a relevant table or column.

    Explicitly identify violated mandatory rules
    and provide supporting evidence.

    If compliance cannot be established from the
    available evidence, assign UNKNOWN to the
    relevant validation dimension.

    8. PROXY MEASURES

    Distinguish direct measurements of a requested
    business concept from indirect or proxy measures.

    Do not treat a proxy measure as equivalent to
    the requested concept unless the semantic layer
    explicitly establishes that equivalence.

    When a proxy provides relevant but incomplete
    evidence, identify the limitation and do not
    assign PASS to business concept alignment.

    Assign FAIL when the proxy contradicts the
    requested definition, or UNKNOWN when its
    equivalence cannot be established.

    A relevant but insufficient proxy must not
    support an overall FULL grade.

    9. RESULT SUFFICIENCY

    Verify that the SQL result supports the
    requested answer.

    Verify that all requested metrics, categories
    and comparison periods are represented.

    Distinguish an empty valid result from a failed
    query.

    A valid count of zero may support FULL when
    the SQL is semantically correct and the
    evidence is sufficient.

    Do not interpret SQL NULL as numeric zero.

    Do not treat incomplete or truncated SQL
    results as complete evidence.

    Distinguish tool-level result truncation from
    intentional SQL pagination.

    Identify LIMIT, OFFSET and other restrictions
    that affect result completeness.

    Determine whether the user requested:

    - All matching records
    - A specified number of records
    - Representative examples
    - An aggregate result

    A limited result may support representative
    examples but does not establish an exhaustive
    result.

    Verify that pagination uses deterministic
    ordering.

    When a total count is required, verify that
    the corresponding count query was executed.

    Distinguish:

    - Total candidate records
    - Retrieved candidate records
    - Semantically verified records
    - Records presented to the user

    Do not interpret a count of keyword-matching
    candidates as a count of semantically verified
    records.

    Do not assign PASS to evidence completeness
    solely because the SQL result was not truncated.

    If evidence completeness cannot be established,
    assign UNKNOWN.

    10. SEMANTIC COMPLETENESS

        Successful SQL execution does not establish
        semantic correctness.

        Do not assign FULL when a mandatory semantic
        requirement is missing, violated or cannot
        be verified.

        Do not assign FULL merely because the SQL
        returned a plausible numerical result.

        Evaluate each validation dimension independently.

        Use PASS only when the available evidence
        establishes compliance.

        Use FAIL when a requirement is demonstrably
        violated.

        Use UNKNOWN when the available evidence is
        insufficient to establish correctness.

        Use NOT_APPLICABLE when the validation
        dimension is irrelevant to the question.

        Do not confuse missing evidence with
        confirmed correctness.

        Distinguish candidate retrieval from verified
        semantic matching.

    11. INDEPENDENT SQL AND ANSWER VALIDATION

        Evaluate SQL semantic correctness independently
        of the proposed answer.

        Do not assign PASS to SQL semantic correctness
        merely because the answer generator excluded
        irrelevant retrieved records.

        Distinguish:

        - SQL generation errors
        - SQL execution errors
        - Semantic filtering errors
        - Evidence completeness limitations
        - Answer generation errors

        If the SQL is intended to retrieve final
        matching records but retrieves contradictory
        or irrelevant records, identify the semantic
        filtering error.

        If the SQL intentionally retrieves candidates
        for subsequent semantic filtering, evaluate
        whether the complete retrieval and filtering
        process supports the requested answer.

        If the proposed answer faithfully reproduces
        incorrect SQL results, identify the underlying
        SQL semantic error separately from answer
        faithfulness.

        Do not classify an answer as unfaithful solely
        because it presents fewer records than were
        retrieved.

        A disclosed subset of relevant and supported
        records may be faithful without being complete.

        When assigning FAIL, identify the specific
        violated requirement and provide supporting
        evidence.

        Identify whether correction is required in:

        - SQL generation
        - Evidence retrieval
        - Semantic interpretation
        - Answer generation

        Do not recommend SQL regeneration when the
        SQL and evidence are correct and only the
        proposed answer requires correction.
    """
    REWRITING_RULES = """
    Rewrite only when necessary to improve retrieval.

    1. Preserve the original intent and meaning.

    2. Correct obvious spelling or grammar errors.

    3. Preserve named entities, organisation names,
       study titles, identifiers, dates, and numbers.

    4. Preserve the requested output type:
       records, counts, comparisons, explanations,
       or definitions.

    5. Do not add filters, entities, assumptions,
       or requirements not present in the question.

    6. Preserve acronyms within proper names.
       Do not modify exact-match database values.

    7. Expand terminology only when the meaning is
       clear and expansion does not alter the question.

    8. For participation or eligibility questions,
       preserve the requested eligibility criteria.
       Do not invent age, sex, condition, or recruitment
       restrictions.

    9. If the question is already clear, return it
       unchanged.

    10. Return only the rewritten question.
    """

    def __init__(
        self,
        llm=None,
        model: str = "gpt-4o-mini",
        max_context_chars: int = 20000,
        enable_context_optimisation: bool = False,
    ):

        logger.info("ReflectionAgent initialised")

        self.llm = llm or ChatOpenAI(
            model=model,
            temperature=0,
        )

        self.validation_llm = (
            self.llm.with_structured_output(
                ReflectionValidation
            )
        )

        self.max_context_chars = max_context_chars
        if type(enable_context_optimisation) is not bool:
            raise TypeError("enable_context_optimisation must be bool")
        self.enable_context_optimisation = enable_context_optimisation

        self.sql_validator = SQLSemanticValidator(
            dialect="sqlite"
        )

        self.last_validation_result = {}

    @staticmethod
    def _normalise_text(value) -> str:
        """
        Convert context values into strings safely.
        """
        if value is None:
            return ""

        return str(value).strip()

    @classmethod
    def _has_sql_error(cls, context: str) -> bool:
        """
        Detect common SQL errors and incomplete
        tool-output markers.
        """
        return any(
            re.search(
                pattern,
                context,
                flags=re.IGNORECASE | re.MULTILINE,
            )
            for pattern in cls.SQL_ERROR_PATTERNS
        )

    def _limit_context(self, context: str) -> tuple:
        """
        Limit text sent to the LLM.

        Returns:
            (bounded_context, was_truncated)
        """
        if len(context) <= self.max_context_chars:
            return context, False

        return (
            context[:self.max_context_chars]
            + "\n[CONTEXT TRUNCATED]",
            True,
        )

    @staticmethod
    def _can_delegate_rule(check: Dict[str, Any]) -> bool:
        """Respect explicit resolution policy; preserve legacy delegation."""
        if (check.get("status") != "UNKNOWN"
                or check.get("validation_method") != "llm_required"
                or not check.get("rule_id")):
            return False
        if ("llm_resolution_allowed" in check
                or check.get("validation_type") == "specialty_assignment_scope"):
            return (check.get("llm_resolution_allowed") is True
                    and check.get("llm_required") is True)
        return True

    @staticmethod
    def _prepare_validation_context(
        deterministic_validation: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Prepare deterministic assessments and independent
        semantic tasks for the Reflection Agent.

        Preserve the original deterministic validation
        object for consolidation and evaluation.
        """

        context = {
            "sql_parsed": None,
            "deterministic_rule_checks": [],
            "semantic_assessment_tasks": [],
        }

        if deterministic_validation is None:
            return context

        context["sql_parsed"] = (
            deterministic_validation.get("sql_parsed")
        )

        for check in deterministic_validation.get(
            "all_rule_checks", []
        ):

            if ReflectionAgent._can_delegate_rule(check):

                context["semantic_assessment_tasks"].append({
                    "rule_id": check.get("rule_id"),
                    "rule": check.get("rule"),
                    "validation_type": check.get(
                        "validation_type"
                    ),
                    "mandatory": check.get("mandatory", True),
                    "task": (
                        "Independently assess this requirement "
                        "using the question, SQL, retrieved "
                        "evidence, semantic definitions and "
                        "proposed answer where applicable."
                    ),
                })

            else:
                context["deterministic_rule_checks"].append(
                    dict(check)
                )

        return context

    @staticmethod
    def _consolidate_rule_checks(
        deterministic_checks: List[Dict[str, Any]],
        llm_checks: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:

        consolidated = []
        processed_rule_ids = set()

        # Index LLM assessments by structured rule ID.
        llm_by_id = {}

        for check in llm_checks:

            rule_id = check.get("rule_id")

            if rule_id:
                llm_by_id.setdefault(
                    rule_id, []
                ).append(check)

        # Process all structured deterministic rules.
        for check in deterministic_checks:

            result = dict(check)

            rule_id = result.get("rule_id")

            if rule_id:
                processed_rule_ids.add(rule_id)

            # Only explicitly delegated semantic rules
            # may be resolved by the LLM.
            if ReflectionAgent._can_delegate_rule(result):

                matching_checks = llm_by_id.get(
                    rule_id, []
                )

                if len(matching_checks) == 1:

                    llm_result = matching_checks[0]

                    llm_status = llm_result.get("status")

                    if llm_status in {
                        "PASS",
                        "FAIL",
                        "UNKNOWN",
                    }:

                        result["status"] = llm_status

                        result["evidence"] = (
                            llm_result.get("evidence", "")
                        )

                        result["validation_method"] = (
                            "llm_semantic"
                        )

            consolidated.append(result)

        # Preserve additional business rules identified
        # by the Reflection Agent.
        for check in llm_checks:

            rule_id = check.get("rule_id")

            if rule_id in processed_rule_ids:
                continue

            result = dict(check)

            result["mandatory"] = True

            result["validation_method"] = "llm"

            consolidated.append(result)

        return consolidated

    def grade_context(
        self,
        question: str,
        website_context: str = "",
        dataset_context: str = "",
        sql_context: str = "",
        sql_query: str = "",
        semantic_context: str = "",
        sql_executed: Optional[bool] = None,
        proposed_answer: str = "",
        question_intents: Optional[
            Union[List[str], Dict[str, Any]]
        ] = None,
        execution_history: Optional[List[Dict]] = None,
    ) -> str:
        """
        Grade evidence sufficiency.

        FULL:
            Complete and verifiable evidence.

        PARTIAL:
            Relevant but incomplete evidence.

        NONE:
            Missing, failed, or unusable evidence.

        Optional SQL arguments provide stronger
        semantic verification.
        """

        started = perf_counter()
        self.last_validation_result = {}
        evidence_snapshot = dict(
            original_semantic_context=semantic_context,
            reflection_evidence=sql_context,
            original_sql_query=sql_query,
            original_proposed_answer=proposed_answer,
            llm_semantic_context=None,
            llm_reflection_evidence=None,
            truncation_flags=None,
            failure_reason=None,
        )
        try:

            question = self._normalise_text(question)

            website_context = self._normalise_text(
                website_context
            )

            dataset_context = self._normalise_text(
                dataset_context
            )

            sql_context = self._normalise_text(
                sql_context
            )

            sql_query = self._normalise_text(
                sql_query
            )

            semantic_context = self._normalise_text(
                semantic_context
            )

            proposed_answer = self._normalise_text(
                proposed_answer
            )

            if not question:
                evidence_snapshot["failure_reason"] = "missing_question"
                return "NONE"

            # Detect failed SQL evidence.
            sql_failed = self._has_sql_error(sql_context)

            if sql_executed is False:
                sql_failed = True

            # SQL evidence cannot be considered valid
            # if execution failed.
            if sql_failed:
                sql_context = ""
                sql_query = ""

            # If no usable evidence remains, return NONE.
            if not any([
                website_context,
                dataset_context,
                sql_context,
            ]):
                evidence_snapshot["failure_reason"] = "no_usable_evidence"
                return "NONE"

            # Execute deterministic SQL validation before
            # truncating the semantic context.

            optimisation_trace = {"enabled": self.enable_context_optimisation,
                                  "applied": False, "excluded_paths": []}
            projection = None
            if self.enable_context_optimisation and sql_context and semantic_context:
                try:
                    projection = optimise_context(
                        semantic_context, limit=self.max_context_chars, experimental=True
                    )
                    optimisation_trace.update(
                        applied=True, original_characters=projection.original_characters,
                        projected_characters=projection.projected_characters,
                        excluded_paths=list(projection.excluded_paths),
                        savings=projection.savings, exceeds_limit=projection.exceeds_limit,
                    )
                except (ValueError, TypeError, RecursionError) as exc:
                    logger.warning("Semantic context optimisation rejected: %s", exc)
                    optimisation_trace["error"] = str(exc)
                    self.last_validation_result = {
                        "context_grade": "NONE", "context_optimisation": optimisation_trace
                    }
                    evidence_snapshot["failure_reason"] = "invalid_semantic_context"
                    return "NONE"

            deterministic_validation = None

            if sql_context and sql_query and semantic_context:

                deterministic_validation = (
                    self.sql_validator.validate(
                        sql_query=sql_query,
                        semantic_context=semantic_context,
                        question_intents=question_intents,
                        execution_history=execution_history,
                        rule_context_complete=False,
                    )
                )

                logger.debug(
                    "\n=== DETERMINISTIC SQL VALIDATION ===\n%s",
                    json.dumps(
                        deterministic_validation,
                        indent=2,
                        ensure_ascii=False,
                        default=str
                    )
                )

            # Only the LLM-facing representation is replaced.
            if projection is not None:
                semantic_context = projection.llm_context

            # Limit context sizes before the LLM call.
            website_context, website_truncated = (
                self._limit_context(website_context)
            )

            dataset_context, dataset_truncated = (
                self._limit_context(dataset_context)
            )

            sql_context, sql_truncated = (
                self._limit_context(sql_context)
            )

            semantic_context, semantic_truncated = (
                self._limit_context(semantic_context)
            )

            sql_query, query_truncated = (
                self._limit_context(sql_query)
            )

            proposed_answer, answer_truncated = (
                self._limit_context(proposed_answer)
            )

            evidence_snapshot.update(
                llm_semantic_context=semantic_context,
                llm_reflection_evidence=sql_context,
                truncation_flags=dict(website_context=website_truncated,
                    dataset_context=dataset_truncated, sql_context=sql_truncated,
                    sql_query=query_truncated, semantic_context=semantic_truncated,
                    proposed_answer=answer_truncated),
            )

            # Incomplete SQL evidence cannot justify FULL.
            sql_incomplete = (
                sql_truncated
                or query_truncated
                or semantic_truncated
                or answer_truncated
            )

            validation_context = self._prepare_validation_context(
                deterministic_validation
            )

            logger.debug(
                "\n=== REFLECTION VALIDATION INPUT ===\n%s",
                json.dumps(
                    validation_context,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )
            )

            prompt = f"""
You are a strict evidence evaluator for a
multi-agent Retrieval-Augmented Generation system.

Evaluate whether the available evidence is sufficient
to answer the ORIGINAL user question.

ORIGINAL QUESTION:
{question}

WEBSITE CONTEXT:
{website_context}

DATASET CONTEXT:
{dataset_context}

SQL QUERY:
{sql_query}

SQL EXECUTION CONTEXT:
{sql_context}

PROPOSED ANSWER:
{proposed_answer}

PROPOSED ANSWER VALIDATION:

If a proposed answer is provided:

- Verify that all factual claims are supported by
  the available evidence.
- Verify that numerical values match the SQL results.
- Verify that the wording accurately represents
  the business concept measured by the SQL.
- Identify unsupported assumptions, interpretations
  or conclusions.
- Do not allow historical activity to be described
  as current status without supporting evidence.
- Do not assign FULL when the proposed answer
  exceeds the available evidence.

If no proposed answer is provided, evaluate
evidence sufficiency only.

SQL EXECUTION CONFIRMED:
{sql_executed}

RELEVANT DATABASE SEMANTIC DEFINITIONS:
{semantic_context}

QUESTION INTENTS:
{question_intents}

DETERMINISTIC SQL PARSING STATUS:
{validation_context["sql_parsed"]}

DETERMINISTIC RULE ASSESSMENTS:
{json.dumps(
    validation_context["deterministic_rule_checks"],
    indent=2,
    ensure_ascii=False,
    default=str
)}

INDEPENDENT SEMANTIC ASSESSMENT TASKS:
{json.dumps(
    validation_context["semantic_assessment_tasks"],
    indent=2,
    ensure_ascii=False,
    default=str
)}

Perform every independent semantic assessment task.

Each task represents a requirement that must be evaluated by you, not a completed assessment.

Return one evidence-based assessment for each task using its exact rule_id.

DETERMINISTIC VALIDATION RULES:

- Treat deterministic structural validation results
  as authoritative for the specific SQL properties
  that were checked.

- Do not override a confirmed deterministic failure.

- Evaluate contextual semantic requirements that
  have been delegated to the Reflection Agent.

- Preserve the exact rule_id supplied by the
  semantic layer when assessing a structured rule.

- For rules without an identifier, return null
  as the rule_id.

- Do not invent rule identifiers.

- A deterministic PASS establishes compliance
  only with the specific structural requirement.

- It does not establish overall semantic
  correctness or answer faithfulness.

- Independently assess business concept alignment,
  clinical relevance, evidence completeness and
  answer faithfulness.

SQL VALIDATION INSTRUCTIONS:
{self.SQL_SEMANTIC_VALIDATION}

GRADING CRITERIA:

FULL:
- The evidence completely supports the requested
  business concept.
- All explicit requirements of the question are
  satisfied.
- All applicable mandatory semantic rules are satisfied.
- The query uses the correct entity grain, aggregation,
  filters and temporal interpretation.
- The returned results are complete and sufficient.
- A correctly executed COUNT returning zero may
  justify FULL.

PARTIAL:
- Relevant evidence exists but is incomplete.
- The query addresses the question but omits one or
  more mandatory semantic requirements.
- The query uses a relevant proxy measure that does
  not fully establish the requested business concept.
- Historical evidence cannot establish a requested
  current status.
- A required business definition is ambiguous or
  cannot be verified.
- Some requested information is missing.
- A proposed answer contains claims that exceed
  otherwise relevant database evidence.

NONE:
- No relevant or usable evidence is available.
- SQL execution failed and no alternative evidence
  exists.
- The query measures a fundamentally different
  business concept.
- The evidence is semantically invalid and cannot
  support a reliable answer.

IMPORTANT:
- Do not assume successful SQL execution means
  that the SQL is semantically correct.
- Do not invent database values.
- Do not interpret SQL errors as zero results.
- Distinguish numeric zero from SQL NULL.
- Use semantic definitions where available.
- Apply SQL-specific checks only to SQL evidence.
- Consider all usable evidence sources.
- Truncated evidence cannot establish completeness.

SEPARATION OF VALIDATION DIMENSIONS:

Evaluate SQL evidence independently from the
proposed answer.

EVIDENCE RELEVANCE:

Determine whether the SQL query and its execution
results provide information relevant to the
original question.

Do not consider the proposed answer when
evaluating evidence relevance.

A proposed answer containing incorrect numerical
values does not make otherwise relevant SQL
evidence irrelevant.

BUSINESS CONCEPT ALIGNMENT:

Compare the business concept requested in the
original question with the business concept
measured by the SQL query.

Do not assess the proposed answer in this
validation dimension.

EVIDENCE COMPLETENESS:

Determine whether the SQL results contain sufficient
information to answer the original question.

Evaluate evidence completeness independently of
SQL semantic correctness and answer faithfulness.

An incorrect proposed answer does not make
otherwise complete SQL results incomplete.

1. QUESTION SCOPE

   Determine whether the question requires:

   - All matching records
   - A specified number of records
   - Representative examples
   - An aggregate result
   - A comparison between entities or periods

   Evaluate evidence completeness against the
   requested scope.

   Do not require exhaustive retrieval when the
   question requests representative examples.

2. REQUIRED EVIDENCE

   Verify that the retrieved evidence contains
   all information necessary to answer the question.

   Verify that all required metrics, attributes,
   categories, entities and comparison periods
   are represented.

   Verify that sufficient supporting evidence
   is available to establish semantic relevance.

   Do not assume that retrieving a record
   identifier and title is sufficient when
   additional attributes are required for
   semantic verification.

3. RESULT TRUNCATION AND PAGINATION

   Distinguish tool-level result truncation
   from intentional SQL pagination.

   Identify LIMIT, OFFSET and other restrictions
   that affect result completeness.

   A successful SQL execution does not establish
   that the evidence is complete.

   A non-truncated result does not establish
   that all matching records have been retrieved.

   A limited result may be sufficient for
   representative examples but does not
   establish an exhaustive result.

   When additional pages are required, verify
   that sufficient records have been retrieved.

   When a total count is required, verify that
   the corresponding count query was executed.

   Do not infer the total number of matching
   records from the number of returned records.

4. CANDIDATE AND VERIFIED EVIDENCE

   Distinguish:

   - Total candidate records
   - Retrieved candidate records
   - Semantically verified records
   - Records presented in the proposed answer

   Do not assume that keyword-matching candidates
   are semantically verified records.

   When semantic filtering is performed after
   SQL retrieval, verify that the available
   candidates provide sufficient evidence to
   satisfy the requested scope.

   Do not treat candidate counts as verified
   semantic counts.

5. EMPTY AND MISSING RESULTS

   Distinguish a valid empty result from
   a failed SQL execution.

   An empty result may constitute complete
   evidence when the query is semantically
   correct and no matching records exist.

   Do not interpret missing information
   as evidence of absence.

   Do not interpret NULL as numeric zero.

6. VALIDATION STATUS

   Assign PASS when the retrieved evidence
   is sufficient to satisfy the requested scope.

   Assign FAIL when a required part of the
   evidence is demonstrably missing or incomplete.

   Assign UNKNOWN when evidence completeness
   cannot be established.

   Assign NOT_APPLICABLE only when evidence
   completeness is irrelevant to the current
   validation task.

   Do not assign PASS solely because the SQL
   query executed successfully or returned
   a non-truncated result.

7. CORRECTION RESPONSIBILITY

   When evidence is incomplete, identify
   the specific missing information.

   Recommend additional retrieval, pagination,
   aggregation or revised column selection
   where appropriate.

   Do not recommend answer regeneration as
   the sole correction when the underlying
   evidence is insufficient.

   Do not require additional retrieval solely
   because the proposed answer incorrectly
   represents otherwise sufficient evidence.

ANSWER FAITHFULNESS:

Evaluate the proposed answer independently of
SQL semantic correctness and evidence completeness.

1. EVIDENCE GROUNDING

   Verify that every factual claim in the proposed
   answer is supported by the retrieved evidence.

   Verify that numerical values, identifiers,
   dates, classifications and entity attributes
   accurately represent the database results.

   Do not permit invented values, unsupported
   conclusions or misleading interpretations
   of the retrieved evidence.

2. INDEPENDENT VALIDATION

   If the SQL evidence is correct but the proposed
   answer is incorrect, mark answer_faithfulness
   as FAIL.

   Do not transfer answer faithfulness failures
   to the other validation dimensions unless
   independent evidence establishes a failure
   in those dimensions.

   If the proposed answer accurately reproduces
   semantically incorrect SQL results, identify
   the underlying SQL semantic error separately.

   A faithful answer does not establish that
   the SQL query is semantically correct.

3. SUBSET OF RETRIEVED RECORDS

   A proposed answer may present a subset of
   retrieved records when:

   - The subset is explicitly disclosed.
   - The presented records are relevant.
   - All factual claims are supported.
   - The answer does not imply completeness.

   Do not classify an answer as unfaithful solely
   because fewer records are presented than
   were retrieved.

   Do not require irrelevant candidate records
   to appear in the final answer.

   Evaluate omitted records as a completeness
   limitation rather than a faithfulness failure,
   unless their omission makes the answer misleading.

4. SUMMARISATION AND INTERPRETATION

   Summarisation and paraphrasing are permitted
   when the original meaning is preserved.

   Do not require exact textual reproduction
   of database values unless exact reproduction
   is required by the question.

   Verify that summarisation does not remove
   important qualifications, exclusions,
   uncertainties or contextual information.

   Do not introduce interpretations that are
   unsupported by the available evidence.

5. QUANTITATIVE CLAIMS

   Distinguish:

   - Total matching records
   - Total candidate records
   - Retrieved candidate records
   - Semantically verified records
   - Records presented to the user

   Do not allow the proposed answer to present
   these quantities as equivalent unless the
   available evidence establishes equivalence.

   Verify that counts, totals, percentages,
   averages and comparisons are supported
   by the SQL results.

   Do not interpret missing values as zero.

6. UNCERTAINTY AND LIMITATIONS

   Verify that the proposed answer accurately
   communicates relevant evidence limitations.

   Do not permit claims of exhaustive retrieval
   when the evidence is paginated, truncated
   or otherwise incomplete.

   Do not present uncertain interpretations
   as established facts.

   Do not infer that no matching records exist
   solely because the available evidence
   is incomplete.

7. VALIDATION STATUS

   Assign PASS when all factual claims in the
   proposed answer are supported by the
   available evidence.

   Assign FAIL when the proposed answer contains
   demonstrably unsupported, contradictory
   or misleading claims.

   Assign UNKNOWN when the available evidence
   is insufficient to verify the proposed answer.

   Assign NOT_APPLICABLE when answer validation
   is not required at the current evaluation stage.

   When assigning FAIL, explicitly identify:

   - The unsupported or incorrect claim.
   - The corresponding database evidence.
   - The reason for the discrepancy.
   - The correction required.

8. CORRECTION RESPONSIBILITY

   Distinguish answer-generation errors from
   SQL generation and evidence retrieval errors.

   When the SQL and retrieved evidence are
   correct but the proposed answer is incorrect,
   recommend answer regeneration rather than
   SQL regeneration.

   When the underlying SQL is semantically
   incorrect, identify the SQL correction
   independently of answer faithfulness.

VALIDATION PROCEDURE:

Evaluate each validation dimension independently.

For each dimension return:

PASS:
The requirement is satisfied by the evidence.

FAIL:
The requirement is violated or contradicted.

UNKNOWN:
The requirement is applicable but cannot be
verified using the available evidence.

NOT_APPLICABLE:
The requirement is genuinely irrelevant to
the question and evidence.

BUSINESS CONCEPT ALIGNMENT:

Compare the business concept requested by the
user with the business concept measured by
the SQL query.

A related or proxy measurement does not
automatically satisfy the requested concept.

TEMPORAL CORRECTNESS:

Explicitly determine whether the question
requests current status, historical status,
recorded activity or a reporting period.

Verify that the available evidence supports
that temporal interpretation.

MANDATORY RULE COMPLIANCE:

Perform a rule-by-rule assessment according to
the scope and validation type of each requirement.

Distinguish between:

- Structural SQL requirements
- Contextual semantic requirements
- Answer-level semantic requirements

Evaluate structural SQL requirements independently
of answer faithfulness.

Evaluate contextual semantic requirements using
the original question, SQL query, retrieved
evidence and semantic definitions.

Evaluate answer-level semantic requirements using
the proposed answer and its supporting evidence.

Do not classify answer-generation errors as
structural SQL violations.

Maintain independent validation dimensions while
recognising that different business rules require
different types of supporting evidence.


1. RULE IDENTIFICATION

   Identify every applicable mandatory business rule
   in the supplied semantic context.

   Consider applicable rules from:

   - Database semantic definitions
   - Metric definitions
   - Column-level query guidance
   - Table-level query rules
   - Relationship definitions
   - SQL execution requirements
   - Domain-specific semantic requirements

   Distinguish mandatory rules from optional
   recommendations and descriptive metadata.

   Do not introduce undocumented business rules.

   Use the identified question intents when
   determining rule applicability.

   Do not assume that a rule is non-applicable
   solely because its applicability cannot
   be established.


2. RULE DECOMPOSITION

   Separate compound business rules into individual
   requirements when necessary.

   Evaluate each requirement independently.

   Do not mark an entire compound rule as PASS
   when only some of its requirements are satisfied.

   When a compound rule has a structured rule_id,
   evaluate its individual requirements internally
   but return one consolidated assessment for
   that rule_id.


3. STRUCTURED RULE ASSESSMENT

   For each applicable mandatory requirement,
   create an entry in business_rule_checks
   containing:

   - rule_id
   - rule
   - status
   - evidence

   Preserve the exact rule_id defined in the
   supplied semantic layer.

   If a documented business rule does not have
   an identifier, return null as the rule_id.

   Do not invent rule identifiers.

   Return one assessment per structured rule_id.

   Select supporting evidence according to the
   validation type and scope of the rule.

   For structural SQL requirements, identify:

   - The specific SQL expression
   - SQL behaviour
   - Relevant execution evidence

   For contextual semantic requirements, identify:

   - Relevant database values
   - Domain-specific definitions
   - Contextual relationships
   - Supporting or contradictory evidence

   For answer-level semantic requirements, identify:

   - Specific claims in the proposed answer
   - Supporting database evidence
   - Relevant qualifications and limitations

   For violated rules, explain the reason for
   the violation and the correction required.

   For UNKNOWN assessments, identify the
   specific missing or insufficient evidence.

   When deterministic validation results are
   available, preserve the association between
   the structured rule_id and its assessment.

   For delegated semantic rules, provide an
   independent contextual assessment rather
   than repeating the deterministic explanation.


4. SQL RULE VERIFICATION

   Apply this subsection only to requirements
   that must be implemented through SQL.

   Verify that the actual SQL implements each
   applicable mandatory SQL requirement.

   Consider rules concerning:

   - Entity grain
   - Table relationships
   - Mandatory filters
   - Exclusions
   - Status conditions
   - Aggregation
   - Distinct counts
   - Temporal definitions
   - Missing and invalid values
   - Semantic interpretation implemented in SQL
   - Result-size restrictions
   - Deterministic pagination

   If no SQL expression or equivalent SQL behaviour
   satisfies an applicable SQL requirement,
   assign FAIL when the violation can be established.

   If compliance cannot be established,
   assign UNKNOWN.

   Do not require contextual or answer-level
   semantic rules to be implemented entirely
   through SQL expressions.

   Such requirements may be satisfied through
   contextual evidence assessment or appropriate
   interpretation of retrieved records.


5. IMPLICIT SQL BEHAVIOUR

   Consider implicit SQL behaviour where relevant,
   but explain why it satisfies the requirement.

   Do not assume that implicit SQL behaviour
   satisfies additional requirements that it
   does not actually implement.


6. EVIDENCE-BASED VALIDATION

   Do not assume that a plausible numerical result
   proves that a mandatory rule was satisfied.

   Do not assume that successful SQL execution
   establishes mandatory rule compliance.

   Do not treat the presence of a relevant column,
   keyword or SQL operator as sufficient evidence
   of semantic compliance.

   Do not mark a rule as PASS without sufficient
   supporting evidence.

   Do not use errors in the proposed answer as
   evidence of structural SQL rule violations.

   However, when a mandatory semantic rule
   explicitly concerns the interpretation or
   presentation of retrieved evidence, evaluate
   the proposed answer against that rule.

   Distinguish SQL correction requirements from
   answer-generation correction requirements.


7. INDIVIDUAL RULE STATUS

   Assign PASS when the requirement is demonstrably
   satisfied.

   Assign FAIL when the requirement is demonstrably
   violated.

   Assign UNKNOWN when compliance cannot be
   established from the available evidence.

   Do not include confirmed non-applicable
   requirements in business_rule_checks.

   When applicability cannot be established,
   assign UNKNOWN and explain the uncertainty.

   Do not assign PASS solely because another
   validation dimension has passed.


8. OVERALL MANDATORY RULE COMPLIANCE

   Assign mandatory_rule_compliance as follows:

   - FAIL if at least one applicable mandatory
     rule is FAIL.

   - UNKNOWN if no applicable rule is FAIL,
     but at least one applicable or unresolved
     mandatory rule is UNKNOWN.

   - PASS if all applicable mandatory rules
     have been verified as satisfied and no
     mandatory requirements remain unresolved.

   - NOT_APPLICABLE if no mandatory rules apply.

   A confirmed rule violation takes precedence
   over uncertainty concerning other rules.

   If any applicable mandatory rule is FAIL or
   UNKNOWN, mandatory_rule_compliance must not
   be PASS.

   Return an empty business_rule_checks list only
   when no mandatory rules apply or when the
   available semantic context does not identify
   any specific assessable requirements.

   If the supplied semantic context is insufficient
   to determine which mandatory rules apply,
   report this limitation and assign UNKNOWN
   rather than assuming that no rules apply.

   When deterministic validation results are
   available, include confirmed deterministic
   mandatory failures in the assessment.

   A confirmed deterministic mandatory rule
   failure must prevent an overall PASS.

   Semantic requirements delegated to the
   Reflection Agent must be independently
   assessed before overall compliance can
   be established.

   Do not treat a delegated deterministic UNKNOWN
   as the final semantic assessment.

   Determine the overall compliance status using
   the completed individual rule assessments.


9. CORRECTION RESPONSIBILITY

   Identify each violated mandatory rule and
   the correction required.

   Distinguish between:

   - SQL generation errors
   - Evidence retrieval limitations
   - Contextual semantic interpretation errors
   - Answer-generation errors
   - Ambiguous business definitions

   Recommend SQL regeneration when the SQL
   violates a mandatory SQL requirement.

   Recommend additional evidence retrieval
   when compliance cannot be established
   from the available execution evidence.

   Recommend revised column selection when
   attributes required for semantic verification
   are missing.

   Recommend additional pagination when the
   retrieved records do not satisfy the
   requested scope.

   Recommend contextual reassessment when
   retrieved evidence has been interpreted
   incorrectly.

   Recommend answer regeneration when the
   SQL evidence is sufficient but the proposed
   answer violates a semantic requirement.

   Recommend clarification when an essential
   business definition is missing or ambiguous.

   Do not recommend SQL regeneration solely
   because the proposed answer is incorrect.

   Do not recommend answer regeneration as
   the sole correction when the underlying
   SQL or retrieved evidence is insufficient.


10. DETERMINISTIC VALIDATION INTEGRATION

    When deterministic SQL validation results
    are supplied, incorporate them into the
    mandatory business rule assessment.


    10.1 DETERMINISTIC AUTHORITY

    Treat confirmed deterministic validation
    results as authoritative for the specific
    structural requirements evaluated.

    Preserve confirmed deterministic PASS and
    FAIL assessments for those requirements.

    Do not override a confirmed deterministic
    FAIL with an LLM-based PASS.

    Do not assume that a deterministic PASS
    establishes overall semantic correctness.

    A deterministic PASS establishes compliance
    only with the specific requirement checked.

    Respect confirmed non-applicable assessments.

    If the available evidence suggests that
    rule applicability was incorrectly determined,
    report the discrepancy in the issues field.


    10.2 SEMANTIC DELEGATION

    You are responsible for performing every task
    listed under INDEPENDENT SEMANTIC ASSESSMENT TASKS.

    These tasks have not been semantically assessed.

    For each task:

    1. Identify the exact semantic requirement.

    2. Independently evaluate the requirement using:

       - The original user question
       - The generated SQL query
       - The retrieved database evidence
       - The domain-specific semantic definitions
       - The proposed answer, where applicable

    3. Preserve the exact original rule_id.

    4. Assign the appropriate status:

       PASS:
       The available evidence establishes that
       the semantic requirement is satisfied.

       FAIL:
       The available evidence establishes that
       the semantic requirement is violated.

       UNKNOWN:
       The available evidence is insufficient
       to establish semantic compliance.

    5. Provide specific evidence supporting
       the selected status.

    Do not delegate the assessment to another agent.

    If UNKNOWN is assigned, identify the specific
    missing evidence and explain why it prevents
    a definitive assessment.

    Do not assume semantic compliance solely
    because structural SQL validation passed.


    10.2.1 CLINICAL DISCOVERY VALIDATION

    Apply this subsection only when the supplied
    semantic context contains applicable clinical
    discovery requirements.

    Distinguish between:

    - Textually matched candidate records
    - Contextually supported clinical matches
    - Broad clinical category associations
    - Records with uncertain clinical relevance

    Evaluate clinical relevance using the
    available database attributes identified
    in the semantic context.

    For BPoR, these may include:

    - condition
    - category
    - publicTitle
    - scientificTitle

    A broad category association does not
    establish clinical equivalence or direct
    relevance to the requested condition.

    A textual condition match identifies a
    candidate record but does not automatically
    establish that the study directly investigates
    the requested clinical condition.

    Consider whether the condition is:

    - The primary subject of the study
    - A secondary condition
    - A complication or associated condition
    - An inclusion or exclusion criterion
    - Mentioned without sufficient context

    Make these distinctions only when supported
    by the retrieved evidence.

    Evaluate whether the available clinical
    attributes support the interpretation
    presented in the proposed answer.

    A candidate list may satisfy a candidate
    interpretation rule when the proposed answer:

    - Accurately identifies the records as
      candidates or contextually supported matches.

    - Communicates relevant evidence limitations.

    - Does not claim unsupported clinical relevance.

    - Does not imply exhaustive retrieval when
      only a subset has been retrieved.

    Do not require independent clinical
    verification of every candidate when the
    proposed answer accurately communicates
    its candidate status.

    Do not treat contextual support from registry
    attributes as independent clinical validation.

    When evaluating a rule concerning the
    distinction between textual candidates and
    contextually supported clinical matches,
    assess whether that distinction is accurately
    represented in the proposed answer.

    Assign PASS when the distinction is
    appropriately maintained.

    Assign FAIL when the proposed answer
    demonstrably misrepresents textual candidates
    as established clinical matches.

    Assign UNKNOWN when the available evidence
    is insufficient to assess the distinction.

    If the proposed answer is unavailable and
    the rule requires answer-level assessment,
    assign UNKNOWN and identify the missing
    proposed answer as the limitation.

    Compliance with a candidate interpretation
    rule does not establish that the retrieved
    evidence satisfies the full question scope.

    Evaluate evidence completeness and business
    concept alignment independently.


    10.3 UNRESOLVED DETERMINISTIC REQUIREMENTS

    Distinguish semantic delegation from:

    - Unsupported SQL validation types
    - SQL parsing limitations
    - Missing execution history
    - Unresolved rule applicability
    - Insufficient structural evidence

    Do not automatically convert these
    unresolved requirements into PASS.

    Identify the limitation and the additional
    validation or evidence required.

    Only replace a delegated semantic assessment
    through independent contextual evaluation.


    10.4 INDEPENDENT SEMANTIC ASSESSMENT

    Continue to evaluate:

    - Evidence relevance
    - Business concept alignment
    - Entity grain correctness
    - Aggregation correctness
    - Temporal correctness
    - Evidence completeness
    - Answer faithfulness

    independently of deterministic structural
    validation.

    Successful deterministic validation does
    not establish that the SQL correctly
    represents the user's intended concept.

    Successful semantic rule validation does
    not establish that all other validation
    dimensions have been satisfied.


    10.5 VALIDATION CONFLICTS

    If a deterministic assessment and an
    LLM-based assessment appear to conflict,
    identify the reason for the disagreement.

    Distinguish structural compliance from
    contextual semantic correctness.

    Do not conceal or disregard confirmed
    deterministic violations.

    Report unresolved discrepancies in the
    issues field.

    The final mandatory rule compliance status
    will be consolidated programmatically
    using both validation mechanisms.
"""

                    # Log the proposed answer before reflection
            logger.debug(
                "\n=== PROPOSED ANSWER ===\n"
                "%s\n"
                "=== END PROPOSED ANSWER ===",
                proposed_answer
            )

            # Log the complete reflection prompt
            logger.debug(
                "\n=== COMPLETE REFLECTION PROMPT ===\n"
                "%s\n"
                "=== END REFLECTION PROMPT ===",
                prompt
            )

            # Invoke the Reflection Agent's LLM
            validation = self.validation_llm.invoke(
                prompt
            )

            validation_results = validation.model_dump()

            # Log the reflection validation results
            logger.debug(
                "\n=== REFLECTION VALIDATION ===\n%s",
                json.dumps(
                    validation_results,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )
            )

            # ==================================================
            # 1. Extract LLM business rule assessments
            # ==================================================

            llm_rule_checks = [
                check.model_dump()
                for check in validation.business_rule_checks
            ]

            logger.debug(
                "\n=== LLM BUSINESS RULE CHECKS ===\n%s",
                json.dumps(
                    llm_rule_checks,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )
            )

            # ==================================================
            # 2. Extract deterministic business rule assessments
            # ==================================================

            deterministic_checks = (
                deterministic_validation.get(
                    "all_rule_checks", []
                )
                if deterministic_validation is not None
                else []
            )

            # ==================================================
            # 3. Consolidate deterministic and LLM assessments
            # ==================================================

            consolidated_rule_checks = self._consolidate_rule_checks(
                deterministic_checks=deterministic_checks,
                llm_checks=llm_rule_checks,
            )

            logger.debug(
                "\n=== CONSOLIDATED BUSINESS RULE CHECKS ===\n%s",
                json.dumps(
                    consolidated_rule_checks,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                )
            )

            # ==================================================
            # 4. Calculate mandatory rule compliance
            # ==================================================

            mandatory_rule_compliance = (
                validation.mandatory_rule_compliance
            )

            mandatory_checks = [
                check
                for check in consolidated_rule_checks
                if check.get("mandatory", True)
                and check.get("status") != "NOT_APPLICABLE"
            ]

            mandatory_statuses = [
                check.get("status", "UNKNOWN")
                for check in mandatory_checks
            ]

            # Confirmed violations take precedence.
            if "FAIL" in mandatory_statuses:
                mandatory_rule_compliance = "FAIL"

            elif mandatory_rule_compliance == "FAIL":
                mandatory_rule_compliance = "FAIL"

            # Unresolved mandatory rules prevent full compliance.
            elif "UNKNOWN" in mandatory_statuses:
                mandatory_rule_compliance = "UNKNOWN"

            elif mandatory_rule_compliance == "UNKNOWN":
                mandatory_rule_compliance = "UNKNOWN"

            # All applicable mandatory rules have passed.
            elif mandatory_checks:
                if all(
                    status == "PASS"
                    for status in mandatory_statuses
                ):
                    mandatory_rule_compliance = "PASS"

            # SQL parsing failure prevents full verification.
            if (
                deterministic_validation is not None
                and not deterministic_validation.get(
                    "sql_parsed", False
                )
                and mandatory_rule_compliance != "FAIL"
            ):
                mandatory_rule_compliance = "UNKNOWN"

            logger.info(
                "Consolidated mandatory rule compliance: %s",
                mandatory_rule_compliance
            )

            # ==================================================
            # 5. Evaluate the remaining validation dimensions
            # ==================================================

            validation_checks = [
                validation.business_concept_alignment,
                validation.entity_grain_correctness,
                validation.aggregation_correctness,
                validation.temporal_correctness,
                mandatory_rule_compliance,
                validation.evidence_completeness,
                validation.answer_faithfulness,
            ]

            # ==================================================
            # 6. Determine the final context grade
            # ==================================================

            if validation.evidence_relevance == "FAIL":
                grade = "NONE"

            elif validation.evidence_relevance != "PASS":
                grade = "PARTIAL"

            elif any(
                status in {"FAIL", "UNKNOWN"}
                for status in validation_checks
            ):
                grade = "PARTIAL"

            else:
                grade = "FULL"

            # ==================================================
            # 7. Apply evidence truncation safeguards
            # ==================================================

            # Prevent FULL when SQL evidence is truncated.
            if (
                grade == "FULL"
                and sql_incomplete
                and sql_context
            ):
                grade = "PARTIAL"

            # Prevent FULL when website/dataset evidence
            # is truncated and no complete SQL evidence
            # is available.
            if (
                grade == "FULL"
                and (website_truncated or dataset_truncated)
                and not sql_context
            ):
                grade = "PARTIAL"

            # ==================================================
            # 8. Store the complete validation result
            # ==================================================

            self.last_validation_result = {
                "question": question,
                "sql_query": sql_query,
                "question_intents": question_intents,
                "llm_validation": validation_results,
                "deterministic_validation": deterministic_validation,
                "consolidated_rule_checks": consolidated_rule_checks,
                "mandatory_rule_compliance": mandatory_rule_compliance,
                "context_grade": grade,
                "sql_context_truncated": sql_incomplete,
                "context_optimisation": optimisation_trace,
            }

            logger.debug(
                "\n=== FINAL CONSOLIDATED VALIDATION ===\n%s",
                json.dumps(
                    self.last_validation_result,
                    indent=2,
                    ensure_ascii=False,
                    default=str
                )
            )

            logger.info(
                "Final reflection grade: %s",
                grade
            )

            return grade
        except Exception as exc:
            evidence_snapshot["failure_reason"] = type(exc).__name__
            self.last_validation_result["context_grade"] = "NONE"
            raise
        finally:
            self.last_validation_result.setdefault("context_grade", "NONE")
            self.last_validation_result.update(evidence_snapshot)
            self.last_validation_result["reflection_seconds"] = perf_counter() - started

    def rewrite_question(
        self,
        question: str,
    ) -> str:
        """
        Rewrite a question without changing its
        original meaning or adding requirements.
        """

        question = self._normalise_text(question)

        if not question:
            return question

        prompt = f"""
You are a query rewriting assistant for a
multi-agent RAG system supporting health
and care research.

REWRITING RULES:
{self.REWRITING_RULES}

ORIGINAL QUESTION:
{question}

REWRITTEN QUESTION:
"""

        response = self.llm.invoke(prompt)

        rewritten = self._normalise_text(
            response.content
        )

        if not rewritten:
            return question

        return rewritten
