import argparse
import csv
import json
import logging
import sqlite3
import time
import re
import sqlglot

from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from functools import lru_cache

from pathlib import Path
from datetime import datetime
from collections import Counter
from statistics import mean

from scripts.ask_question_multi_agent import create_rag_agent

from src.retrieval.semantic_query_expander import (
    SemanticQueryExpander
)

from src.utils.logging_config import setup_logging

# Imports and configuration

import argparse
import csv
import json
import logging
import sqlite3
import time

from pathlib import Path
from datetime import datetime
from collections import Counter
from statistics import mean

from scripts.ask_question_multi_agent import create_rag_agent

from src.retrieval.semantic_query_expander import (
    SemanticQueryExpander
)

from data.terminology.domain_terminology import DOMAIN_TERMINOLOGY

from src.utils.logging_config import setup_logging

normalizer = SemanticQueryExpander(
    terminology=DOMAIN_TERMINOLOGY
)


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BENCHMARK_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "bpor_cpms_rag_evaluation.json" # "sql_benchmark.json"
)

DATABASES = {
    "BPOR": PROJECT_ROOT / "data" / "BPoR.db",
    "CPMS": PROJECT_ROOT / "data" / "CPMS_RAG.db"
}

SEMANTIC_LAYER_PATHS = {
    "BPOR": (
        PROJECT_ROOT
        / "data"
        / "semantic_layers"
        / "bpor_semantic_layer.json"
    ),
    "CPMS": (
        PROJECT_ROOT
        / "data"
        / "semantic_layers"
        / "cpms_semantic_layer.json"
    ),
}

EXPECTED_ROUTES = {
    "BPOR": "sql_bpor",
    "CPMS": "sql_cpms"
}

OUTPUT_ROOT = (
    PROJECT_ROOT / "results" / "sql_evaluation"
)

# Load the benchmark and execute SQL

def load_benchmark(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        benchmark = json.load(file)

    if "domains" not in benchmark:
        raise ValueError(
            "Benchmark does not contain a domains section."
        )

    return benchmark


def execute_sql(database_path, sql):
    result = {
        "success": False,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "error": None
    }

    if not sql or not isinstance(sql, str):
        result["error"] = "SQL query is missing."
        return result

    if not database_path.exists():
        result["error"] = (
            f"Database not found: {database_path}"
        )
        return result

    connection = None

    try:
        connection = sqlite3.connect(
            database_path.resolve().as_uri() + "?mode=ro",
            uri=True
        )

        connection.execute("PRAGMA query_only = ON")

        cursor = connection.execute(sql)

        if cursor.description is None:
            raise ValueError(
                "SQL did not return a result set."
            )

        rows = cursor.fetchall()

        result["success"] = True

        result["columns"] = [
            column[0]
            for column in cursor.description
        ]

        result["rows"] = [
            list(row) for row in rows
        ]

        result["row_count"] = len(rows)

    except Exception as error:
        result["error"] = str(error)

    finally:
        if connection is not None:
            connection.close()

    return result

# Calculate Precision, Recall and F1

def calculate_prf(expected, predicted):

    # Initialise a consistent evaluation structure.
    result = {
        "true_positives": None,
        "false_positives": None,
        "false_negatives": None,
        "expected_count": None,
        "predicted_count": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "exact_match": None,
        "evaluation_status": None,
    }

        # =====================================
    # 1. CONVERT AVAILABLE INPUTS TO SETS
    # =====================================

    if expected is not None:

        expected = set(expected)

        result["expected_count"] = len(expected)

    if predicted is not None:

        predicted = set(predicted)

        result["predicted_count"] = len(predicted)

    # =====================================
    # 2. CHECK INPUT AVAILABILITY
    # =====================================

    if expected is None:

        result["evaluation_status"] = (
            "MISSING_REFERENCE_ANNOTATION"
        )

        return result

    if predicted is None:

        result["evaluation_status"] = (
            "MISSING_PREDICTION"
        )

        return result

    # =====================================
    # 3. CALCULATE CLASSIFICATION COUNTS
    # =====================================

    tp = len(expected & predicted)

    fp = len(predicted - expected)

    fn = len(expected - predicted)

    # =====================================
    # 4. PRECISION, RECALL AND F1
    # =====================================

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else None
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else None
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn > 0
        else None
    )

    # =====================================
    # 5. EXACT SET MATCH
    # =====================================

    exact_match = int(
        expected == predicted
    )

    # =====================================
    # 6. EVALUATION STATUS
    # =====================================

    if not expected and not predicted:

        evaluation_status = (
            "CORRECT_EMPTY_PREDICTION"
        )

    else:

        evaluation_status = "COMPARED"

    # =====================================
    # 7. RETURN RESULTS
    # =====================================

    result.update({

        "true_positives": tp,

        "false_positives": fp,

        "false_negatives": fn,

        "expected_count": len(expected),

        "predicted_count": len(predicted),

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "exact_match": exact_match,

        "evaluation_status": evaluation_status,

    })

    return result

def safe_mean(values):

    valid_values = [
        value for value in values
        if value is not None
    ]

    return (
        mean(valid_values)
        if valid_values
        else None
    )


# Compare generated SQL results with ground truth

def normalise_value(value):

    if isinstance(value, float):
        return round(value, 6)

    if isinstance(value, bytes):
        return value.hex()

    return value


def normalise_rows(rows):

    return [
        tuple(
            normalise_value(value)
            for value in row
        )
        for row in rows
    ]

def align_result_columns(
    expected_columns,
    predicted_columns,
    column_mapping=None,
):
    """
    Align generated result columns with ground-truth columns.

    Additional generated columns are permitted.
    Missing or ambiguous required columns are not.
    """

    column_mapping = column_mapping or {}

    expected_names = [
        str(column).strip().casefold()
        for column in expected_columns
    ]

    predicted_names = [
        str(column).strip().casefold()
        for column in predicted_columns
    ]

    column_mapping = {
        str(key).strip().casefold():
        str(value).strip().casefold()
        for key, value in column_mapping.items()
    }

    aligned_indices = []

    for expected_name in expected_names:

        target_name = column_mapping.get(
            expected_name,
            expected_name,
        )

        matches = [
            index
            for index, predicted_name
            in enumerate(predicted_names)
            if predicted_name == target_name
        ]

        # Do not guess missing or ambiguous columns.
        if len(matches) != 1:
            return None

        aligned_indices.append(matches[0])

    # Prevent one generated column from being used
    # for multiple ground-truth columns.
    if len(set(aligned_indices)) != len(aligned_indices):
        return None

    return aligned_indices

def compare_sql_results(
    expected,
    predicted,
    order_sensitive=False,
    column_mapping=None,
):

    # Initialise evaluation metrics.
    comparison = {
        "execution_accuracy": None,
        "strict_execution_accuracy": None,
        "result_precision": None,
        "result_recall": None,
        "result_f1": None,
        "comparison_status": None,
        "column_alignment": None,
        "column_alignment_method": None,
        "expected_row_count": None,
        "generated_row_count": None,
        "additional_columns": [],
    }

    # =====================================
    # 1. VALIDATE SQL EXECUTION
    # =====================================

    if not expected["success"]:

        comparison["comparison_status"] = (
            "INVALID_GROUND_TRUTH"
        )

        return comparison

    if not predicted["success"]:

        comparison["execution_accuracy"] = 0
        comparison["strict_execution_accuracy"] = 0

        comparison["comparison_status"] = (
            "GENERATED_SQL_FAILED"
        )

        return comparison

    # =====================================
    # 2. EXTRACT RESULTS
    # =====================================

    expected_columns = expected["columns"]
    predicted_columns = predicted["columns"]

    expected_rows = normalise_rows(
        expected["rows"]
    )

    original_predicted_rows = normalise_rows(
        predicted["rows"]
    )

    comparison["expected_row_count"] = len(
        expected_rows
    )

    comparison["generated_row_count"] = len(
        original_predicted_rows
    )

    # =====================================
    # 3. STRICT EXECUTION ACCURACY
    # =====================================

    if len(expected_columns) != len(predicted_columns):

        strict_match = False

    elif order_sensitive:

        strict_match = (
            expected_rows == original_predicted_rows
        )

    else:

        strict_match = (
            Counter(expected_rows)
            == Counter(original_predicted_rows)
        )

    comparison["strict_execution_accuracy"] = int(
        strict_match
    )

    # =====================================
    # 4. ALIGN RESULT COLUMNS
    # =====================================

    aligned_indices = align_result_columns(
        expected_columns,
        predicted_columns,
        column_mapping=column_mapping,
    )

    if aligned_indices is not None:

        alignment_method = "COLUMN_NAME_ALIGNMENT"

    elif (
        len(expected_columns) == 1
        and len(predicted_columns) == 1
        and not column_mapping
    ):

        # Allow equivalent scalar projections,
        # including different aggregate aliases.
        aligned_indices = [0]

        alignment_method = "SINGLE_COLUMN_POSITIONAL"

    else:

        comparison["comparison_status"] = (
            "COLUMN_ALIGNMENT_UNRESOLVED"
        )

        return comparison

    comparison["column_alignment"] = aligned_indices

    comparison["column_alignment_method"] = (
        alignment_method
    )

    # Identify additional generated columns.
    comparison["additional_columns"] = [
        column
        for index, column in enumerate(predicted_columns)
        if index not in aligned_indices
    ]

    # =====================================
    # 5. PROJECT GENERATED RESULTS
    # =====================================

    predicted_rows = [
        tuple(
            row[index]
            for index in aligned_indices
        )
        for row in original_predicted_rows
    ]

    # Preserve duplicate rows.
    expected_counter = Counter(expected_rows)
    predicted_counter = Counter(predicted_rows)

    # =====================================
    # 6. EXECUTION ACCURACY
    # =====================================

    if order_sensitive:

        exact_match = (
            expected_rows == predicted_rows
        )

    else:

        exact_match = (
            expected_counter == predicted_counter
        )

    # =====================================
    # 7. PRECISION, RECALL AND F1
    # =====================================

    tp = sum(
        (expected_counter & predicted_counter).values()
    )

    fp = sum(
        (predicted_counter - expected_counter).values()
    )

    fn = sum(
        (expected_counter - predicted_counter).values()
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else None
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else None
    )

    f1 = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn > 0
        else None
    )

    # =====================================
    # 8. RETURN EVALUATION RESULTS
    # =====================================

    comparison.update({
        "execution_accuracy": int(exact_match),
        "result_precision": precision,
        "result_recall": recall,
        "result_f1": f1,
        "comparison_status": "COMPARED",
        "true_positive_rows": tp,
        "false_positive_rows": fp,
        "false_negative_rows": fn,
    })

    return comparison

# Compare study identifiers
# This function measures whether the correct study records were retrieved, independently of differences in other selected columns.

def compare_study_identifiers(
    expected,
    predicted,
    domain
):

    identifier = {
        "BPOR": "trialIdentifyingNumber",
        "CPMS": "StudyId"
    }.get(domain)

    if not identifier:
        return None

    if not expected["success"] or not predicted["success"]:
        return None

    expected_columns = [
        column.lower()
        for column in expected["columns"]
    ]

    predicted_columns = [
        column.lower()
        for column in predicted["columns"]
    ]

    identifier = identifier.lower()

    if (
        identifier not in expected_columns
        or identifier not in predicted_columns
    ):
        return None

    expected_index = expected_columns.index(identifier)
    predicted_index = predicted_columns.index(identifier)

    expected_ids = [
        row[expected_index]
        for row in expected["rows"]
        if row[expected_index] is not None
    ]

    predicted_ids = [
        row[predicted_index]
        for row in predicted["rows"]
        if row[predicted_index] is not None
    ]

    return calculate_prf(
        expected_ids,
        predicted_ids
    )


# Integration with your existing Multi-Agent RAG
# This enables the existing evaluation mode and preserves the question identifier and difficulty level.

def run_rag_question(agent, normalizer, item):

    question = item["question"]

    start_time = time.perf_counter()

    # Execute semantic query normalisation.
    normalisation_result = normalizer.expand(question)

    # Verify the normalisation output.
    if not isinstance(normalisation_result, dict):
        raise TypeError(
            "SemanticQueryExpander.expand() must return "
            "a dictionary."
        )

    # Use the same normalisation process as the
    # interactive RAG application.
    original_question = normalisation_result["original_query"]
    expanded_question = normalisation_result["expanded_query"]

    # Execute the complete RAG workflow.
    rag_result = agent.answer(
        question=original_question,
        expanded_question=expanded_question,
        evaluation_mode=True,
        question_id=item["id"],
        question_type=item["difficulty"].lower(),
        normalisation_result=normalisation_result,
    )

    elapsed_time = time.perf_counter() - start_time

    # Verify the Supervisor Graph output.
    if not isinstance(rag_result, dict):
        raise TypeError(
            "The RAG answer method must return a dictionary "
            "containing the evaluation state."
        )

    # Preserve the existing evaluation return structure.
    return {
        "normalisation_result": normalisation_result,
        "expanded_question": expanded_question,
        "rag_result": rag_result,
        "response_time_seconds": elapsed_time,
    }

# Extract the evaluation information
### These two functions are the main sections we may need to adjust after inspecting the exact return values of the  current MultiAgentRAGGraph.answer() and SemanticQueryExpander.expand() methods.

def extract_rag_outputs(run):

    result = run["rag_result"]
    normalisation = run["normalisation_result"]

    validation = (
        result.get("sql_validation_result") or {}
    )

    # SQL execution histories
    full_history = result.get(
        "sql_full_execution_history"
    )

    accepted_history = result.get(
        "sql_accepted_execution_history"
    )

    validation_history = result.get(
        "sql_execution_history"
    )

    # Identify the first executed SQL query.
    initial_sql = next(
        (
            entry["query"]
            for entry in (full_history or [])
            if entry.get("query")
        ),
        None,
    )

    # Identify the final accepted SQL query.
    final_accepted_sql = next(
        (
            entry["query"]
            for entry in reversed(accepted_history or [])
            if entry.get("query")
            and entry.get("sql_executed") is True
            and entry.get("result_complete") is True
        ),
        None,
    )

    # SQL query selected by the Supervisor.
    supervisor_sql = result.get("sql_query")

    return {

        # =====================================
        # SEMANTIC NORMALISATION
        # =====================================

        "original_question": normalisation.get(
            "original_query"
        ),

        "normalised_question": run["expanded_question"],

        "canonical_concepts": normalisation.get(
            "canonical_concepts"
        ),

        "protected_entities": normalisation.get(
            "protected_entities"
        ),

        "semantic_expansions": normalisation.get(
            "expansions"
        ),

        "ambiguous_terms": normalisation.get(
            "ambiguous_terms"
        ),

        "related_terms": normalisation.get(
            "related_terms"
        ),

        "bpor_terminology_matches": normalisation.get(
            "bpor_terminology_matches"
        ),

        "normalisation_result": normalisation,

        # =====================================
        # ROUTING
        # =====================================

        "selected_route": result.get("route"),

        # =====================================
        # STRUCTURED INFORMATION RETRIEVAL
        # =====================================

        "initial_sql": initial_sql,

        "final_accepted_sql": final_accepted_sql,

        "supervisor_sql": supervisor_sql,

        # Preserve existing evaluation key.
        "generated_sql": (
            final_accepted_sql or supervisor_sql
        ),

        "sql_executed": result.get("sql_executed"),

        "sql_context": result.get("sql_context"),

        "sql_execution_history": validation_history,

        "sql_full_execution_history": full_history,

        "sql_accepted_execution_history": accepted_history,

        "sql_query_count": (
            len(full_history)
            if full_history is not None
            else None
        ),

        "sources": result.get("sources"),

        # =====================================
        # SEMANTIC CONTEXT RETRIEVAL
        # =====================================

        "pre_sql_semantic_context": result.get(
            "pre_sql_semantic_context"
        ),

        "post_sql_semantic_context": result.get(
            "post_sql_semantic_context"
        ),

        # Preserve existing evaluation key.
        "semantic_context": result.get(
            "semantic_context"
        ),

        "question_intents": result.get(
            "question_intents"
        ),

        # =====================================
        # PROPOSED ANSWER
        # =====================================

        "proposed_answer": result.get("sql_answer"),

        # =====================================
        # REFLEXIVE VALIDATION
        # =====================================

        "context_grade": result.get("context_grade"),

        "reflection_context_grade": validation.get(
            "context_grade"
        ),

        "reflection_validation_available": bool(
            validation
        ),

        "reflection_validation": validation,

        "mandatory_rule_compliance": validation.get(
            "mandatory_rule_compliance"
        ),

        "deterministic_validation": validation.get(
            "deterministic_validation"
        ),

        "llm_validation": validation.get(
            "llm_validation"
        ),

        "consolidated_rule_checks": validation.get(
            "consolidated_rule_checks"
        ),

        "sql_context_truncated": validation.get(
            "sql_context_truncated"
        ),

        # =====================================
        # FINAL RESPONSE
        # =====================================

        "final_answer": result.get("answer"),

        "answer_published": result.get(
            "answer_published"
        ),

        # =====================================
        # SYSTEM PERFORMANCE
        # =====================================

        "response_time_seconds": run[
            "response_time_seconds"
        ],
    }

def compare_normalisation_terms(expected, predicted):

    # =====================================
    # 1. VALIDATE AND NORMALISE EACH INPUT
    # =====================================

    def normalise_terms(values):

        if values is None:
            return None

        if not isinstance(values, list):
            return None

        if not all(
            isinstance(value, str)
            for value in values
        ):
            return None

        return [
            value.strip().casefold()
            for value in values
            if value.strip()
        ]

    # =====================================
    # 2. PROCESS INPUTS INDEPENDENTLY
    # =====================================

    normalised_expected = normalise_terms(
        expected
    )

    normalised_predicted = normalise_terms(
        predicted
    )

    # =====================================
    # 3. CALCULATE EVALUATION METRICS
    # =====================================

    return calculate_prf(
        expected=normalised_expected,
        predicted=normalised_predicted,
    )

def evaluate_entity_preservation(
    expected_entities,
    normalised_question,
):

    result = {
        "preservation_accuracy": None,
        "expected_entity_count": None,
        "preserved_entity_count": None,
        "preserved_entities": [],
        "missing_entities": [],
    }

    if not isinstance(expected_entities, list):
        return result

    if not isinstance(normalised_question, str):
        return result

    if not all(
        isinstance(entity, str)
        for entity in expected_entities
    ):
        return result

    expected_entities = list(dict.fromkeys(
        entity.strip().casefold()
        for entity in expected_entities
        if entity.strip()
    ))

    normalised_question = normalised_question.casefold()

    preserved = []
    missing = []

    for entity in expected_entities:

        pattern = (
            r"(?<!\w)"
            + re.escape(entity)
            + r"(?!\w)"
        )

        if re.search(pattern, normalised_question):
            preserved.append(entity)
        else:
            missing.append(entity)

    result.update({
        "expected_entity_count": len(expected_entities),

        "preserved_entity_count": len(preserved),

        "preserved_entities": preserved,

        "missing_entities": missing,

        "preservation_accuracy": (
            len(preserved) / len(expected_entities)
            if expected_entities
            else None
        ),
    })

    return result

def compare_terminology_mappings(
    expected,
    predicted,
    fields,
):

    if not isinstance(expected, list):
        return calculate_prf(None, None)

    if not isinstance(predicted, list):
        return calculate_prf(None, None)

    def extract_mappings(records):

        mappings = []

        for record in records:

            if not isinstance(record, dict):
                return None

            values = []

            for field in fields:

                value = record.get(field)

                if not isinstance(value, str):
                    return None

                values.append(
                    value.strip().casefold()
                )

            mappings.append(tuple(values))

        return mappings

    expected_mappings = extract_mappings(expected)
    predicted_mappings = extract_mappings(predicted)

    return calculate_prf(
        expected_mappings,
        predicted_mappings,
    )

def evaluate_ambiguity_detection(item, outputs):

    expected = item.get(
        "expected_ambiguous_terms"
    )

    predicted = outputs.get(
        "ambiguous_terms"
    )

    if not isinstance(predicted, list):
        return calculate_prf(None, None)

    if not all(
        isinstance(record, dict)
        and isinstance(record.get("term"), str)
        for record in predicted
    ):
        return calculate_prf(None, None)

    predicted_terms = [
        record["term"]
        for record in predicted
    ]

    return compare_normalisation_terms(
        expected,
        predicted_terms,
    )

def evaluate_protected_entity_identification(
    item,
    outputs,
):

    expected = item.get(
        "expected_protected_entities"
    )

    predicted = outputs.get(
        "protected_entities"
    )

    if not isinstance(predicted, list):
        return calculate_prf(None, None)

    if not all(
        isinstance(entity, dict)
        and isinstance(entity.get("text"), str)
        for entity in predicted
    ):
        return calculate_prf(None, None)

    predicted_entities = [
        entity["text"]
        for entity in predicted
    ]

    return compare_normalisation_terms(
        expected,
        predicted_entities,
    )

def evaluate_bpor_terminology(item, outputs):

    expected = item.get(
        "expected_bpor_terms"
    )

    predicted = outputs.get(
        "bpor_terminology_matches"
    )

    if not isinstance(predicted, list):
        return calculate_prf(None, None)

    if not all(
        isinstance(match, dict)
        and isinstance(match.get("original"), str)
        for match in predicted
    ):
        return calculate_prf(None, None)

    predicted_terms = [
        match["original"]
        for match in predicted
    ]

    return compare_normalisation_terms(
        expected,
        predicted_terms,
    )

def evaluate_bpor_safeguards(outputs):

    matches = outputs.get(
        "bpor_terminology_matches"
    )

    result = {
        "applicable_matches": None,
        "compliant_matches": None,
        "safeguard_compliance": None,
        "violations": [],
    }

    if not isinstance(matches, list):
        return result

    applicable = 0
    compliant = 0
    violations = []

    for match in matches:

        if not isinstance(match, dict):
            return result

        protected = match.get("protected") is True
        negated = match.get("negated") is True

        if not (protected or negated):
            continue

        applicable += 1

        if match.get("allow_category_expansion") is False:

            compliant += 1

        else:

            violations.append({
                "term": match.get("original"),
                "protected": protected,
                "negated": negated,
                "allow_category_expansion": match.get(
                    "allow_category_expansion"
                ),
            })

    result.update({
        "applicable_matches": applicable,

        "compliant_matches": compliant,

        "safeguard_compliance": (
            compliant / applicable
            if applicable > 0
            else None
        ),

        "violations": violations,
    })

    return result

# Evaluate the individual architectural stages

# Semantic normalisation
# I recommend using qualified column names such as Study.StudyId and StudyParticipantActivity.StudyId to avoid ambiguity between tables in CPMS.

def evaluate_normalisation(item, outputs):

    # =====================================
    # 1. CANONICAL CONCEPT IDENTIFICATION
    # =====================================

    canonical_metrics = compare_normalisation_terms(
        expected=item.get(
            "expected_canonical_concepts"
        ),
        predicted=outputs.get(
            "canonical_concepts"
        ),
    )

    # =====================================
    # 2. PROTECTED ENTITY PRESERVATION
    # =====================================

    entity_preservation = evaluate_entity_preservation(
        expected_entities=item.get(
            "expected_preserved_entities"
        ),
        normalised_question=outputs.get(
            "normalised_question"
        ),
    )

    # =====================================
    # 3. TERMINOLOGY MAPPING
    # =====================================

    terminology_mapping_metrics = (
        compare_terminology_mappings(
            expected=item.get(
                "expected_terminology_mappings"
            ),
            predicted=outputs.get(
                "semantic_expansions"
            ),
            fields=("original", "canonical"),
        )
    )

    # =====================================
    # 4. AMBIGUITY DETECTION
    # =====================================

    ambiguity_metrics = evaluate_ambiguity_detection(
        item,
        outputs,
    )

    # =====================================
    # 5. CANDIDATE INTERPRETATIONS
    # =====================================

    candidate_metrics = compare_terminology_mappings(
        expected=item.get(
            "expected_ambiguity_candidates"
        ),
        predicted=outputs.get(
            "ambiguous_terms"
        ),
        fields=("term", "candidate"),
    )

    # =====================================
    # 6. RELATED TERMINOLOGY
    # =====================================

    related_term_metrics = (
        compare_terminology_mappings(
            expected=item.get(
                "expected_related_terms"
            ),
            predicted=outputs.get(
                "related_terms"
            ),
            fields=("term", "related_to"),
        )
    )

    # =====================================
    # 7. RETURN EVALUATION RESULTS
    # =====================================

    return {

        # Preserve existing summary compatibility.
        **canonical_metrics,

        # Quantitative metrics.
        "canonical_concepts": canonical_metrics,

        "entity_preservation": entity_preservation,

        "terminology_mapping_metrics":
            terminology_mapping_metrics,

        "ambiguity_detection_metrics":
            ambiguity_metrics,

        "ambiguity_candidate_metrics":
            candidate_metrics,

        "related_term_metrics":
            related_term_metrics,

        # Metrics requiring further verification.
        "protected_entity_identification":
            evaluate_protected_entity_identification(
                item,
                outputs,
            ),

        "semantic_expansion_metrics": None,

        "disambiguation_accuracy": None,

        "bpor_terminology_metrics":
            evaluate_bpor_terminology(
                item,
                outputs,
            ),

        "bpor_safeguard_metrics":
            evaluate_bpor_safeguards(
                outputs,
            ),

        "query_intent_preserved": None,

        # Reference annotations.
        "expected_canonical_concepts": item.get(
            "expected_canonical_concepts"
        ),

        "expected_entities": item.get(
            "expected_preserved_entities"
        ),

        "expected_terminology_mappings": item.get(
            "expected_terminology_mappings"
        ),

        "expected_ambiguous_terms": item.get(
            "expected_ambiguous_terms"
        ),

        "expected_ambiguity_candidates": item.get(
            "expected_ambiguity_candidates"
        ),

        "expected_related_terms": item.get(
            "expected_related_terms"
        ),

        # Actual semantic normalisation outputs.
        "original_question": outputs.get(
            "original_question"
        ),

        "normalised_question": outputs.get(
            "normalised_question"
        ),

        "predicted_canonical_concepts": outputs.get(
            "canonical_concepts"
        ),

        "predicted_protected_entities": outputs.get(
            "protected_entities"
        ),

        "semantic_expansions": outputs.get(
            "semantic_expansions"
        ),

        "ambiguous_terms": outputs.get(
            "ambiguous_terms"
        ),

        "related_terms": outputs.get(
            "related_terms"
        ),

        "bpor_terminology_matches": outputs.get(
            "bpor_terminology_matches"
        ),
    }


def extract_semantic_context_elements(context):

    if isinstance(context, str):

        if not context.strip():
            return None

        try:
            context = json.loads(context)

        except json.JSONDecodeError:
            return None

    if not isinstance(context, dict):
        return None

    if not isinstance(context.get("tables"), list):
        return None

    elements = {
        "database": context.get("database"),
        "tables": [],
        "columns": [],
        "relationships": [],
        "metrics": [],
        "query_rules": [],
        "query_rule_keys": [],
        "validation_rules": [],
        "validation_rule_ids": [],
        "tables_with_grain": [],
        "tables_with_guidance": [],
        "bpor_terms": [],
        "terminology_interpretation_rules": context.get(
            "terminology_interpretation_rules", []
        ),
    }

    # =====================================
    # 1. EXTRACT TABLE-LEVEL INFORMATION
    # =====================================

    for table in context["tables"]:

        table_name = table.get("table")

        if not table_name:
            continue

        elements["tables"].append(table_name)

        # Table grain.
        if table.get("grain"):
            elements["tables_with_grain"].append(
                table_name
            )

        # Query guidance.
        if table.get("query_guidance"):
            elements["tables_with_guidance"].append(
                table_name
            )

        # =================================
        # 2. EXTRACT QUALIFIED COLUMNS
        # =================================

        for column in table.get("columns", []):

            column_name = column.get("name")

            if column_name:

                elements["columns"].append(
                    f"{table_name}.{column_name}"
                )

        # =================================
        # 3. EXTRACT DOMAIN METRICS
        # =================================

        for metric in table.get("metrics", []):

            if not isinstance(metric, dict):
                continue

            metric_name = metric.get("name")

            if not metric_name:
                continue

            metric_key = f"{table_name}.{metric_name}"

            # Record selected domain metric.
            elements["metrics"].append(metric_key)

            # Extract metric-level business rules.
            for rule in metric.get("business_rules", []):

                if isinstance(rule, str) and rule.strip():

                    normalised_rule = " ".join(rule.split())

                    elements["query_rules"].append({
                        "table": table_name,
                        "metric": metric_name,
                        "rule": rule,
                    })

                    elements["query_rule_keys"].append(
                        f"{metric_key}::{normalised_rule}"
                    )

            # Extract metric-level validation rules.
            for rule in metric.get("validation_rules", []):

                if not isinstance(rule, dict):
                    continue

                elements["validation_rules"].append({
                    "table": table_name,
                    "metric": metric_name,
                    "rule": rule,
                })

                rule_id = rule.get("rule_id")

                if isinstance(rule_id, str) and rule_id.strip():

                    elements["validation_rule_ids"].append(
                        rule_id.strip()
                    )


                # =================================
        # 4. EXTRACT BUSINESS RULES
        # =================================

        for rule in table.get("query_rules", []):

            elements["query_rules"].append({
                "table": table_name,
                "rule": rule,
            })

            if isinstance(rule, str) and rule.strip():

                normalised_rule = " ".join(
                    rule.split()
                )

                rule_key = (
                    f"{table_name}::{normalised_rule}"
                )

                elements["query_rule_keys"].append(
                    rule_key
                )

        # =================================
        # 5. EXTRACT VALIDATION RULES
        # =================================

        for rule in table.get("validation_rules", []):

            elements["validation_rules"].append({
                "table": table_name,
                "rule": rule,
            })

            if isinstance(rule, dict):

                rule_id = rule.get("rule_id")

                if isinstance(rule_id, str) and rule_id.strip():

                    elements["validation_rule_ids"].append(
                        rule_id.strip()
                    )

    # =====================================
    # 6. EXTRACT RELATIONSHIPS
    # =====================================

    for relationship in context.get(
        "relationships", []
    ):

        from_table = relationship.get("from_table")
        from_column = relationship.get("from_column")

        to_table = relationship.get("to_table")
        to_column = relationship.get("to_column")

        if all([
            from_table,
            from_column,
            to_table,
            to_column,
        ]):

            relationship_name = (
                f"{from_table}.{from_column}"
                f" -> "
                f"{to_table}.{to_column}"
            )

            elements["relationships"].append(
                relationship_name
            )

    # =====================================
    # 7. EXTRACT BPOR TERMINOLOGY
    # =====================================

    for match in context.get(
        "bpor_terminology_matches", []
    ):

        original = match.get("original")

        if isinstance(original, str):

            elements["bpor_terms"].append(
                original
            )

    return elements

def measure_semantic_context_size(context):

    result = {
        "character_count": None,
        "word_count": None,
        "token_count": None,
        "token_encoding": None,
    }

    if context is None:
        return result

    if isinstance(context, dict):

        context = json.dumps(
            context,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    if not isinstance(context, str):
        return result

    if not context.strip():
        return result

    result["character_count"] = len(context)

    result["word_count"] = len(
        context.split()
    )

    try:

        import tiktoken

        encoding = tiktoken.get_encoding(
            "o200k_base"
        )

        result["token_count"] = len(
            encoding.encode(
                context,
                disallowed_special=(),
            )
        )

        result["token_encoding"] = (
            "o200k_base"
        )

    except ImportError:

        pass

    return result

@lru_cache(maxsize=2)
def measure_full_semantic_layer_size(domain):

    domain = str(domain).strip().upper()

    result = {
        "domain": domain,
        "semantic_layer_path": None,
        "character_count": None,
        "word_count": None,
        "token_count": None,
        "token_encoding": None,
        "evaluation_status": "BASELINE_UNAVAILABLE",
        "error": None,
    }

    path = SEMANTIC_LAYER_PATHS.get(domain)

    if path is None:
        result["error"] = "Unknown semantic layer domain"
        return result

    result["semantic_layer_path"] = str(path)

    try:

        with path.open("r", encoding="utf-8-sig") as file:
            full_semantic_layer = json.load(file)

        if not isinstance(full_semantic_layer, dict):
            result["error"] = "Invalid semantic layer structure"
            return result

        if not isinstance(full_semantic_layer.get("tables"), list):
            result["error"] = "Semantic layer tables unavailable"
            return result

        size = measure_semantic_context_size(
            full_semantic_layer
        )

        result.update(size)

        if result["token_count"] is not None:
            result["evaluation_status"] = "BASELINE_MEASURED"
        else:
            result["error"] = "Token count unavailable"

    except (OSError, ValueError) as exc:

        result["error"] = str(exc)

    return result

def evaluate_single_semantic_context(
    item,
    context,
    stage,
):

    elements = extract_semantic_context_elements(
        context
    )

    context_size = measure_semantic_context_size(
        context
    )

    # =====================================
    # 1. RETRIEVE REFERENCE ANNOTATIONS
    # =====================================

    def get_expected(field):

        stage_field = (
            f"expected_{stage}_{field}"
        )

        common_field = (
            f"expected_{field}"
        )

        if stage_field in item:

            return item[stage_field]

        return item.get(common_field)


        # =====================================
    # 2. HANDLE UNAVAILABLE CONTEXT
    # =====================================

    if elements is None:

        return {
            "stage": stage,

            "evaluation_status":
                "CONTEXT_UNAVAILABLE",

            "database": None,

            "table_metrics":
                compare_normalisation_terms(
                    expected=get_expected("tables"),
                    predicted=None,
                ),

            "column_metrics":
                compare_normalisation_terms(
                    expected=get_expected("columns"),
                    predicted=None,
                ),

            "relationship_metrics":
                compare_normalisation_terms(
                    expected=get_expected("relationships"),
                    predicted=None,
                ),

            "domain_metric_metrics":
                compare_normalisation_terms(
                    expected=get_expected("metrics"),
                    predicted=None,
                ),

            "bpor_terminology_metrics":
                compare_normalisation_terms(
                    expected=get_expected("bpor_terms"),
                    predicted=None,
                ),

            "grain_metrics":
                compare_normalisation_terms(
                    expected=get_expected("tables"),
                    predicted=None,
                ),

            "business_rule_metrics":
                compare_normalisation_terms(
                    expected=get_expected("business_rules"),
                    predicted=None,
                ),

            "validation_rule_metrics":
                compare_normalisation_terms(
                    expected=get_expected("validation_rules"),
                    predicted=None,
                ),

            "context_size": context_size,

            "selected_table_count": None,

            "selected_column_count": None,

            "selected_relationship_count": None,

            "selected_metric_count": None,

            "selected_query_rule_count": None,

            "selected_validation_rule_count": None,

            "selected_elements": None,
        }

    # =====================================
    # 3. TABLE SELECTION
    # =====================================

    table_metrics = compare_normalisation_terms(
        expected=get_expected("tables"),
        predicted=elements["tables"],
    )

    # =====================================
    # 4. COLUMN SELECTION
    # =====================================

    column_metrics = compare_normalisation_terms(
        expected=get_expected("columns"),
        predicted=elements["columns"],
    )

    # =====================================
    # 5. RELATIONSHIP SELECTION
    # =====================================

    relationship_metrics = (
        compare_normalisation_terms(
            expected=get_expected(
                "relationships"
            ),
            predicted=elements[
                "relationships"
            ],
        )
    )

    # =====================================
    # 6. DOMAIN METRIC SELECTION
    # =====================================

    domain_metric_metrics = (
        compare_normalisation_terms(
            expected=get_expected("metrics"),
            predicted=elements["metrics"],
        )
    )

    # =====================================
    # 7. BPOR TERMINOLOGY SELECTION
    # =====================================

    terminology_metrics = (
        compare_normalisation_terms(
            expected=get_expected(
                "bpor_terms"
            ),
            predicted=elements["bpor_terms"],
        )
    )

    # =====================================
    # 8. TABLE GRAIN COVERAGE
    # =====================================

    grain_metrics = (
        compare_normalisation_terms(
            expected=get_expected("tables"),
            predicted=elements[
                "tables_with_grain"
            ],
        )
    )

    # =====================================
    # 9. BUSINESS RULE COVERAGE
    # =====================================

    business_rule_metrics = (
        compare_normalisation_terms(
            expected=get_expected("business_rules"),
            predicted=elements["query_rule_keys"],
        )
    )

    # =====================================
    # 10. VALIDATION RULE COVERAGE
    # =====================================

    validation_rule_metrics = (
        compare_normalisation_terms(
            expected=get_expected("validation_rules"),
            predicted=elements["validation_rule_ids"],
        )
    )

    # =====================================
    # 11. RETURN EVALUATION RESULTS
    # =====================================

    return {
        "stage": stage,

        "evaluation_status": "CONTEXT_EXTRACTED",

        "database": elements["database"],

        "table_metrics": table_metrics,

        "column_metrics": column_metrics,

        "relationship_metrics":
            relationship_metrics,

        "domain_metric_metrics":
            domain_metric_metrics,

        "bpor_terminology_metrics":
            terminology_metrics,

        "grain_metrics": grain_metrics,

        "business_rule_metrics": business_rule_metrics,

        "validation_rule_metrics": validation_rule_metrics,

        "context_size": context_size,

        "selected_table_count": len(
            set(elements["tables"])
        ),

        "selected_column_count": len(
            set(elements["columns"])
        ),

        "selected_relationship_count": len(
            set(elements["relationships"])
        ),

        "selected_metric_count": len(
            set(elements["metrics"])
        ),

        "selected_query_rule_count": len(
            elements["query_rules"]
        ),

        "selected_validation_rule_count": len(
            elements["validation_rules"]
        ),

        "selected_elements": elements,
    }

@lru_cache(maxsize=2)
def load_full_semantic_schema(domain):
    """
    Load the complete semantic layer schema for
    independent SQL column resolution.
    """

    domain = str(domain).strip().upper()

    path = SEMANTIC_LAYER_PATHS.get(domain)

    if path is None:
        raise ValueError(
            f"Unknown semantic layer domain: {domain}"
        )

    with path.open("r", encoding="utf-8-sig") as file:
        semantic_layer = json.load(file)

    schema = {}

    for table in semantic_layer.get("tables", []):

        table_name = table.get("table")

        if not table_name:
            continue

        columns = {}

        for column in table.get("columns", []):

            column_name = column.get("name")

            if not column_name:
                continue

            columns[column_name] = "UNKNOWN"

        if columns:
            schema[table_name] = columns

    if not schema:
        raise ValueError(
            f"No schema definitions found for {domain}"
        )

    return schema

def extract_sql_referenced_columns(sql_query, domain):
    """
    Extract distinct physical database columns
    referenced in a SQL query using SQLGlot.

    Resolve table aliases and query scopes using
    the verified full semantic schema.
    """

    result = {
        "evaluation_status": "SQL_UNAVAILABLE",
        "referenced_columns": [],
        "referenced_column_count": None,
        "unresolved_references": [],
        "error": None,
    }

    if not isinstance(sql_query, str) or not sql_query.strip():
        return result

    try:

        schema = load_full_semantic_schema(domain)

        # Case-insensitive lookup preserving original names
        table_lookup = {
            table.casefold(): table
            for table in schema
        }

        column_lookup = {
            table.casefold(): {
                column.casefold(): column
                for column in columns
            }
            for table, columns in schema.items()
        }

        # Parse a single SQL statement
        statements = sqlglot.parse(
            sql_query,
            read="sqlite"
        )

        if len(statements) != 1:
            raise ValueError(
                "Expected exactly one SQL statement."
            )

        parsed_query = statements[0]

        if not isinstance(parsed_query, exp.Query):
            raise ValueError(
                "Expected a read-only SQL query."
            )

        # Qualify column references using the full schema
        qualified_query = qualify(
            parsed_query,
            dialect="sqlite",
            schema=schema,
            expand_stars=True,
            validate_qualify_columns=True,
            quote_identifiers=False,
        )

        referenced_columns = set()
        unresolved_references = set()

        # Analyse each SQL query scope
        for scope in traverse_scope(qualified_query):

            for column in scope.columns:

                if column.is_star:
                    unresolved_references.add(
                        column.sql(dialect="sqlite")
                    )
                    continue

                source_alias = column.table

                source = scope.sources.get(source_alias)

                # Resolve correlated references
                parent_scope = scope.parent

                while source is None and parent_scope is not None:

                    source = parent_scope.sources.get(
                        source_alias
                    )

                    parent_scope = parent_scope.parent

                # Physical database table
                if isinstance(source, exp.Table):

                    table_key = source.name.casefold()
                    column_key = column.name.casefold()

                    physical_table = table_lookup.get(
                        table_key
                    )

                    physical_column = column_lookup.get(
                        table_key, {}
                    ).get(column_key)

                    if physical_table and physical_column:

                        referenced_columns.add(
                            f"{physical_table}.{physical_column}"
                        )

                    else:

                        unresolved_references.add(
                            column.sql(dialect="sqlite")
                        )

                # Derived table, subquery or CTE.
                # Its underlying columns are inspected
                # through its own query scope.
                elif source is not None and hasattr(
                    source, "expression"
                ):
                    continue

                else:

                    unresolved_references.add(
                        column.sql(dialect="sqlite")
                    )

        result["referenced_columns"] = sorted(
            referenced_columns
        )

        result["unresolved_references"] = sorted(
            unresolved_references
        )

        if unresolved_references:

            result["evaluation_status"] = (
                "UNRESOLVED_REFERENCES"
            )

        else:

            result["referenced_column_count"] = len(
                referenced_columns
            )

            result["evaluation_status"] = (
                "COLUMNS_EXTRACTED"
            )

    except Exception as exc:

        result["evaluation_status"] = (
            "COLUMN_EXTRACTION_FAILED"
        )

        result["error"] = str(exc)

    return result

def evaluate_sql_column_coverage(
    sql_column_extraction,
    context_elements
):
    """
    Measure the coverage of SQL-referenced physical
    columns in the selected semantic context.

    Return an unavailable score when extraction fails,
    context is unavailable, or no physical columns
    are referenced.
    """

    result = {
        "evaluation_status": "NOT_EVALUATED",
        "sql_extraction_status": None,
        "sql_referenced_columns": None,
        "sql_referenced_column_count": None,
        "selected_context_column_count": None,
        "covered_columns": None,
        "covered_column_count": None,
        "missing_columns": None,
        "missing_column_count": None,
        "additional_context_columns": None,
        "additional_context_column_count": None,
        "unresolved_references": [],
        "sql_column_coverage": None,
        "error": None,
    }

    # -----------------------------------------
    # 1. Check SQL column extraction
    # -----------------------------------------

    if not isinstance(sql_column_extraction, dict):

        result["evaluation_status"] = (
            "SQL_EXTRACTION_UNAVAILABLE"
        )

        return result

    extraction_status = sql_column_extraction.get(
        "evaluation_status"
    )

    result["sql_extraction_status"] = extraction_status

    result["unresolved_references"] = (
        sql_column_extraction.get(
            "unresolved_references", []
        )
    )

    result["error"] = sql_column_extraction.get(
        "error"
    )

    if extraction_status != "COLUMNS_EXTRACTED":

        result["evaluation_status"] = (
            "SQL_EXTRACTION_UNAVAILABLE"
        )

        return result

    # -----------------------------------------
    # 2. Normalise SQL-referenced columns
    # -----------------------------------------

    sql_columns = {
        column.strip().casefold(): column.strip()
        for column in sql_column_extraction.get(
            "referenced_columns", []
        )
        if isinstance(column, str) and column.strip()
    }

    result["sql_referenced_columns"] = sorted(
        sql_columns.values()
    )

    result["sql_referenced_column_count"] = len(
        sql_columns
    )

    # -----------------------------------------
    # 3. Check semantic context availability
    # -----------------------------------------

    if (
        not isinstance(context_elements, dict)
        or not isinstance(
            context_elements.get("columns"), list
        )
    ):

        result["evaluation_status"] = (
            "CONTEXT_UNAVAILABLE"
        )

        return result

    # -----------------------------------------
    # 4. Normalise selected context columns
    # -----------------------------------------

    context_columns = {
        column.strip().casefold(): column.strip()
        for column in context_elements["columns"]
        if isinstance(column, str) and column.strip()
    }

    result["selected_context_column_count"] = len(
        context_columns
    )

    # -----------------------------------------
    # 5. Compare SQL and context columns
    # -----------------------------------------

    sql_keys = set(sql_columns)
    context_keys = set(context_columns)

    covered_keys = sql_keys & context_keys

    missing_keys = sql_keys - context_keys

    additional_keys = context_keys - sql_keys

    result["covered_columns"] = sorted(
        sql_columns[key]
        for key in covered_keys
    )

    result["covered_column_count"] = len(
        covered_keys
    )

    result["missing_columns"] = sorted(
        sql_columns[key]
        for key in missing_keys
    )

    result["missing_column_count"] = len(
        missing_keys
    )

    result["additional_context_columns"] = sorted(
        context_columns[key]
        for key in additional_keys
    )

    result["additional_context_column_count"] = len(
        additional_keys
    )

    # -----------------------------------------
    # 6. Calculate SQL column coverage
    # -----------------------------------------

    if not sql_keys:

        result["evaluation_status"] = (
            "NO_PHYSICAL_COLUMNS_REFERENCED"
        )

        return result

    result["sql_column_coverage"] = (
        len(covered_keys) / len(sql_keys)
    )

    result["evaluation_status"] = "COMPARED"

    return result


def evaluate_semantic_context(item, outputs):

    # =====================================
    # 1. PRE-SQL SEMANTIC CONTEXT
    # =====================================

    pre_sql_context = outputs.get(
        "pre_sql_semantic_context"
    )

    pre_sql_metrics = evaluate_single_semantic_context(
        item=item,
        context=pre_sql_context,
        stage="pre_sql",
    )

    # =====================================
    # 2. POST-SQL SEMANTIC CONTEXT
    # =====================================

    post_sql_context = outputs.get(
        "post_sql_semantic_context"
    )

    post_sql_metrics = evaluate_single_semantic_context(
        item=item,
        context=post_sql_context,
        stage="post_sql",
    )

    # =====================================
    # 3. IDENTIFY DATABASE DOMAIN
    # =====================================

    route_to_domain = {
        "sql_bpor": "BPOR",
        "sql_cpms": "CPMS",
    }

    domain = route_to_domain.get(
        outputs.get("selected_route")
    )

    # =====================================
    # 4. SQL COLUMN REFERENCE EXTRACTION
    # Step C.1
    # =====================================

    sql_column_reference_source = "supervisor_sql"

    sql_reference_query = outputs.get(
        sql_column_reference_source
    )

    sql_column_extraction = extract_sql_referenced_columns(
        sql_query=sql_reference_query,
        domain=domain,
    )

    # =====================================
    # 5. PRE-SQL AND POST-SQL COLUMN COVERAGE
    # Step C.2
    # =====================================

    pre_sql_column_coverage = evaluate_sql_column_coverage(
        sql_column_extraction=sql_column_extraction,
        context_elements=pre_sql_metrics.get(
            "selected_elements"
        ),
    )

    post_sql_column_coverage = evaluate_sql_column_coverage(
        sql_column_extraction=sql_column_extraction,
        context_elements=post_sql_metrics.get(
            "selected_elements"
        ),
    )

    pre_sql_metrics["sql_column_coverage"] = (
        pre_sql_column_coverage
    )

    post_sql_metrics["sql_column_coverage"] = (
        post_sql_column_coverage
    )

    # =====================================
    # 6. COMPARE SQL COLUMN COVERAGE
    # Step C.3
    # =====================================

    pre_coverage_score = pre_sql_column_coverage[
        "sql_column_coverage"
    ]

    post_coverage_score = post_sql_column_coverage[
        "sql_column_coverage"
    ]

    sql_column_coverage_change = None

    if (
        pre_coverage_score is not None
        and post_coverage_score is not None
    ):

        sql_column_coverage_change = (
            post_coverage_score
            - pre_coverage_score
        )

    # =====================================
    # 7. EXTRACT CONTEXT TOKEN COUNTS
    # =====================================

    pre_tokens = pre_sql_metrics[
        "context_size"
    ]["token_count"]

    post_tokens = post_sql_metrics[
        "context_size"
    ]["token_count"]

    # =====================================
    # 8. FULL SEMANTIC LAYER BASELINE
    # =====================================

    full_context_size = measure_full_semantic_layer_size(
        domain
    )

    full_tokens = full_context_size["token_count"]

    pre_sql_token_reduction = None
    post_sql_token_reduction = None

    if full_tokens is not None and full_tokens > 0:

        if (
            pre_tokens is not None
            and pre_sql_metrics["evaluation_status"]
            == "CONTEXT_EXTRACTED"
        ):

            pre_sql_token_reduction = (
                100 * (1 - pre_tokens / full_tokens)
            )

        if (
            post_tokens is not None
            and post_sql_metrics["evaluation_status"]
            == "CONTEXT_EXTRACTED"
        ):

            post_sql_token_reduction = (
                100 * (1 - post_tokens / full_tokens)
            )

    # =====================================
    # 9. COMPARE CONTEXT SIZE
    # =====================================

    token_difference = None
    percentage_change = None

    if (
        pre_tokens is not None
        and post_tokens is not None
    ):

        token_difference = (
            post_tokens - pre_tokens
        )

        if pre_tokens > 0:

            percentage_change = (
                100 * token_difference / pre_tokens
            )

    # =====================================
    # 10. COMPARE COLUMN RECALL
    # =====================================

    pre_column_recall = pre_sql_metrics[
        "column_metrics"
    ]["recall"]

    post_column_recall = post_sql_metrics[
        "column_metrics"
    ]["recall"]

    column_recall_change = None

    # Only compare recall directly when both
    # stages use the same reference columns.

    pre_expected_columns = item.get(
        "expected_pre_sql_columns",
        item.get("expected_columns"),
    )

    post_expected_columns = item.get(
        "expected_post_sql_columns",
        item.get("expected_columns"),
    )

    if (
        pre_column_recall is not None
        and post_column_recall is not None
        and pre_expected_columns is not None
        and post_expected_columns is not None
        and set(pre_expected_columns)
        == set(post_expected_columns)
    ):

        column_recall_change = (
            post_column_recall
            - pre_column_recall
        )

    # =====================================
    # 11. RETURN SEMANTIC CONTEXT EVALUATION
    # Step C.4
    # =====================================

    return {

        "pre_sql": pre_sql_metrics,

        "post_sql": post_sql_metrics,

        "sql_column_reference_source":
            sql_column_reference_source,

        "sql_column_reference_query":
            sql_reference_query,

        "sql_column_extraction":
            sql_column_extraction,

        "context_comparison": {

            "baseline_domain":
                domain,

            "full_semantic_layer_size":
                full_context_size,

            "full_semantic_layer_tokens":
                full_tokens,

            "pre_sql_tokens":
                pre_tokens,

            "post_sql_tokens":
                post_tokens,

            "pre_sql_token_reduction_percentage":
                pre_sql_token_reduction,

            "post_sql_token_reduction_percentage":
                post_sql_token_reduction,

            "token_difference":
                token_difference,

            "token_percentage_change":
                percentage_change,

            "column_recall_change":
                column_recall_change,

            "pre_sql_column_coverage":
                pre_coverage_score,

            "post_sql_column_coverage":
                post_coverage_score,

            "sql_column_coverage_change":
                sql_column_coverage_change,
        },

        # Compatibility with existing
        # evaluation summary functions.

        "table_metrics":
            post_sql_metrics["table_metrics"],

        "column_metrics":
            post_sql_metrics["column_metrics"],

        "business_rule_metrics":
            post_sql_metrics.get(
                "business_rule_metrics"
            ),
    }


# Reflexive validation

def evaluate_reflection(item, outputs):

    grade = outputs.get("context_grade")

    expert_valid = item.get(
        "expert_proposed_answer_valid"
    )

    if grade not in {"FULL", "PARTIAL", "NONE"}:
        agent_accepts = None
    else:
        agent_accepts = grade == "FULL"

    result = {
        "context_grade": grade,
        "agent_accepts": agent_accepts,
        "expert_valid": expert_valid,
        "validation_correct": None,
        "classification": None
    }

    if not isinstance(expert_valid, bool):
        return result

    if agent_accepts is None:
        return result

    result["validation_correct"] = int(
        agent_accepts == expert_valid
    )

    if agent_accepts and expert_valid:
        result["classification"] = "TP"

    elif agent_accepts and not expert_valid:
        result["classification"] = "FP"

    elif not agent_accepts and expert_valid:
        result["classification"] = "FN"

    else:
        result["classification"] = "TN"

    return result

# Combine all evaluation stages

def evaluate_question(
    agent,
    normalizer,
    domain,
    item
):

    database_path = DATABASES[domain]

    logger.info(
        "Evaluating %s | %s",
        item["id"],
        item["question"]
    )

    expected_result = execute_sql(
        database_path,
        item["ground_truth_sql"]
    )

    evaluation = {
        "question_id": item["id"],
        "domain": domain,
        "difficulty": item["difficulty"],
        "question": item["question"],
        "ground_truth_sql": item["ground_truth_sql"],
        "ground_truth_result": expected_result,
        "sql_source": item.get("sql_source"),
        "error": None
    }

    try:
        run = run_rag_question(
            agent,
            normalizer,
            item
        )

        outputs = extract_rag_outputs(run)

        route = outputs["selected_route"]

        routing_accuracy = (
            int(route == EXPECTED_ROUTES[domain])
            if route is not None
            else None
        )

        if routing_accuracy == 1:

            generated_result = execute_sql(
                database_path,
                outputs["generated_sql"]
            )

        else:
            generated_result = {
                "success": False,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "error": "Expected database route not confirmed."
            }

        sql_comparison = compare_sql_results(
            expected_result,
            generated_result,
            order_sensitive=item.get(
                "order_sensitive",
                False
            )
        )

        identifier_comparison = (
            compare_study_identifiers(
                expected_result,
                generated_result,
                domain
            )
        )

        evaluation.update({

            "semantic_normalisation":
                evaluate_normalisation(item, outputs),

            "routing": {
                "expected_route": EXPECTED_ROUTES[domain],
                "selected_route": route,
                "accuracy": routing_accuracy
            },

            "structured_retrieval": {
                "generated_sql": outputs["generated_sql"],
                "execution_success": int(
                    generated_result["success"]
                ),
                "generated_result": generated_result,
                **sql_comparison,
                "identifier_comparison": identifier_comparison
            },

            "semantic_context_retrieval":
                evaluate_semantic_context(item, outputs),

            "reflexive_validation":
                evaluate_reflection(item, outputs),

            "final_response": {
                "answer": outputs["final_answer"],
                "proposed_answer": outputs["proposed_answer"],
                "answer_published": outputs["answer_published"],
                "answer_correctness": None,
                "faithfulness": None,
                "answer_relevance": None,
                "expert_review_required": True
            },

            "diagnostics": outputs,

            "response_time_seconds":
                outputs["response_time_seconds"]
        })

    except Exception as error:

        evaluation["error"] = str(error)

        logger.exception(
            "Evaluation failed for %s",
            item["id"]
        )

    return evaluation

# Generate separate results for BPoR and CPMS

# Aggregate the evaluation metrics

def get_nested(record, *keys):

    value = record

    for key in keys:

        if not isinstance(value, dict):
            return None

        value = value.get(key)

    return value


def summarise_results(results):

    metric_paths = {

        "normalisation_precision":
            ("semantic_normalisation", "precision"),

        "normalisation_recall":
            ("semantic_normalisation", "recall"),

        "normalisation_f1":
            ("semantic_normalisation", "f1"),

        "routing_accuracy":
            ("routing", "accuracy"),

        "sql_execution_success_rate":
            ("structured_retrieval", "execution_success"),

        "sql_execution_accuracy":
            ("structured_retrieval", "execution_accuracy"),

        "result_precision":
            ("structured_retrieval", "result_precision"),

        "result_recall":
            ("structured_retrieval", "result_recall"),

        "result_f1":
            ("structured_retrieval", "result_f1"),

        "identifier_f1":
            (
                "structured_retrieval",
                "identifier_comparison",
                "f1"
            ),

        "semantic_table_f1":
            (
                "semantic_context_retrieval",
                "tables",
                "f1"
            ),

        "semantic_column_f1":
            (
                "semantic_context_retrieval",
                "columns",
                "f1"
            ),

        "business_rule_recall":
            (
                "semantic_context_retrieval",
                "business_rules",
                "recall"
            ),

        "reflection_accuracy":
            (
                "reflexive_validation",
                "validation_correct"
            ),

        "answer_correctness":
            ("final_response", "answer_correctness"),

        "answer_faithfulness":
            ("final_response", "faithfulness"),

        "answer_relevance":
            ("final_response", "answer_relevance"),

        "answer_coverage":
            ("final_response", "answer_published"),

        "average_response_time_seconds":
            ("response_time_seconds",)
    }

    summary = {
        "total_questions": len(results),

        "completed_questions": sum(
            result.get("error") is None
            for result in results
        ),

        "failed_questions": sum(
            result.get("error") is not None
            for result in results
        ),

        "invalid_ground_truth": sum(
            not result["ground_truth_result"]["success"]
            for result in results
        ),

        "metrics": {},
        "metric_sample_sizes": {}
    }

    for metric, path in metric_paths.items():

        values = [
            get_nested(result, *path)
            for result in results
        ]

        summary["metrics"][metric] = safe_mean(values)

        summary["metric_sample_sizes"][metric] = sum(
            value is not None
            for value in values
        )

    classifications = Counter(
        get_nested(
            result,
            "reflexive_validation",
            "classification"
        )
        for result in results
    )

    tp = classifications["TP"]
    fp = classifications["FP"]
    fn = classifications["FN"]
    tn = classifications["TN"]

    summary["reflection_confusion_matrix"] = {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }

    summary["metrics"]["false_acceptance_rate"] = (
        fp / (fp + tn)
        if fp + tn > 0
        else None
    )

    summary["metrics"]["false_rejection_rate"] = (
        fn / (fn + tp)
        if fn + tp > 0
        else None
    )

    summary["metric_sample_sizes"][
        "false_acceptance_rate"
    ] = fp + tn

    summary["metric_sample_sizes"][
        "false_rejection_rate"
    ] = fn + tp

    summary["reflection_grades"] = dict(
        Counter(
            get_nested(
                result,
                "reflexive_validation",
                "context_grade"
            ) or "UNAVAILABLE"
            for result in results
        )
    )

    return summary

# Save JSON and CSV results

def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            default=str
        )


def save_csv(rows, path):

    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
        )
    )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


def save_domain_results(domain, results, output_root):

    domain_path = output_root / domain

    save_json(
        results,
        domain_path / "question_results.json"
    )

    summary = summarise_results(results)

    save_json(
        summary,
        domain_path / "summary.json"
    )

    difficulty_results = {}

    for difficulty in ["Simple", "Medium", "Complex"]:

        subset = [
            result
            for result in results
            if result["difficulty"].casefold()
            == difficulty.casefold()
        ]

        if subset:
            difficulty_results[difficulty] = (
                summarise_results(subset)
            )

    save_json(
        difficulty_results,
        domain_path / "difficulty_summary.json"
    )

    csv_rows = []

    for result in results:

        csv_rows.append({

            "question_id": result["question_id"],
            "difficulty": result["difficulty"],
            "question": result["question"],

            "normalisation_f1": get_nested(
                result,
                "semantic_normalisation",
                "f1"
            ),

            "routing_accuracy": get_nested(
                result,
                "routing",
                "accuracy"
            ),

            "sql_execution_success": get_nested(
                result,
                "structured_retrieval",
                "execution_success"
            ),

            "sql_execution_accuracy": get_nested(
                result,
                "structured_retrieval",
                "execution_accuracy"
            ),

            "result_f1": get_nested(
                result,
                "structured_retrieval",
                "result_f1"
            ),

            "semantic_table_f1": get_nested(
                result,
                "semantic_context_retrieval",
                "tables",
                "f1"
            ),

            "semantic_column_f1": get_nested(
                result,
                "semantic_context_retrieval",
                "columns",
                "f1"
            ),

            "context_grade": get_nested(
                result,
                "reflexive_validation",
                "context_grade"
            ),

            "ground_truth_sql":
                result["ground_truth_sql"],

            "generated_sql": get_nested(
                result,
                "structured_retrieval",
                "generated_sql"
            ),

            "proposed_answer": get_nested(
                result,
                "final_response",
                "proposed_answer"
            ),

            "final_answer": get_nested(
                result,
                "final_response",
                "answer"
            ),

            "expert_proposed_answer_valid": None,
            "expert_semantic_sql_correct": None,
            "expert_final_answer_correct": None,
            "expert_faithfulness": None,
            "expert_comments": None,

            "response_time_seconds": result.get(
                "response_time_seconds"
            ),

            "error": result.get("error")
        })

    save_csv(
        csv_rows,
        domain_path / "question_results.csv"
    )

    return summary

# Main evaluation function

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate the SQL Multi-Agent RAG."
    )

    parser.add_argument(
        "--benchmark",
        type=Path,
        default=BENCHMARK_PATH
    )

    parser.add_argument(
        "--domain",
        choices=["BPOR", "CPMS", "ALL"],
        default="ALL"
    )

    parser.add_argument(
        "--difficulty",
        choices=["Simple", "Medium", "Complex", "ALL"],
        default="ALL"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be greater than zero.")

    log_file = setup_logging()

    print(f"Log file: {log_file}")

    benchmark = load_benchmark(args.benchmark)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_root = OUTPUT_ROOT / timestamp

    output_root.mkdir(
        parents=True,
        exist_ok=True
    )

    agent = create_rag_agent()

    # Use the same terminology configuration as your
    # interactive RAG application.
    normalizer = SemanticQueryExpander(
        terminology=DOMAIN_TERMINOLOGY
    )

    overall_summary = {}

    for domain, domain_data in benchmark["domains"].items():

        domain = domain.upper()

        if domain not in DATABASES:
            continue

        if args.domain != "ALL" and domain != args.domain:
            continue

        questions = domain_data["questions"]

        if args.difficulty != "ALL":

            questions = [
                item
                for item in questions
                if item["difficulty"].casefold()
                == args.difficulty.casefold()
            ]

        if args.limit is not None:
            questions = questions[:args.limit]

        results = []

        print(f"\nEvaluating domain: {domain}")
        print(f"Questions: {len(questions)}")

        for index, item in enumerate(questions, start=1):

            print(
                f"[{index}/{len(questions)}] "
                f"{item['id']} - {item['question']}"
            )

            result = evaluate_question(
                agent,
                normalizer,
                domain,
                item
            )

            results.append(result)

            # Save progress after every question.
            save_json(
                results,
                output_root
                / domain
                / "question_results.json"
            )

        overall_summary[domain] = save_domain_results(
            domain,
            results,
            output_root
        )

    save_json(
        overall_summary,
        output_root / "overall_summary.json"
    )

    comparison_rows = []

    for domain, summary in overall_summary.items():

        comparison_rows.append({
            "domain": domain,
            "total_questions": summary["total_questions"],
            "completed_questions": summary["completed_questions"],
            "failed_questions": summary["failed_questions"],
            **summary["metrics"]
        })

    save_csv(
        comparison_rows,
        output_root / "domain_comparison.csv"
    )

    print("\nEvaluation completed.")
    print(f"Results saved to: {output_root}")


if __name__ == "__main__":
    main()