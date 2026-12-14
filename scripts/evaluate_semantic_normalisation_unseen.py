
import json
import csv
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

from data.terminology.domain_terminology import (
    DOMAIN_TERMINOLOGY
)

from src.retrieval.semantic_query_expander import (
    SemanticQueryExpander
)


# =====================================================
# CONFIGURATION
# =====================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

EVALUATION_DIR = ROOT_DIR / "data" / "evaluation"

DATASET_PATH = (
    EVALUATION_DIR / "semantic_normalisation_unseen_questions.json"
)

EXPERIMENT_NAME = "generalisation"

OUTPUT_DIR = (
    EVALUATION_DIR
    / "semantic_normalisation"
    / EXPERIMENT_NAME
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def normalise(value):
    return str(value).strip().casefold()


def to_set(values):
    return {
        normalise(value)
        for value in values
        if value
    }


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else None


def calculate_prf(tp, fp, fn):

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    return precision, recall, f1


def entity_key(text):
    return normalise(text.strip().strip('"“”'))


# =====================================================
# LOAD AND VALIDATE DATASET
# =====================================================

with DATASET_PATH.open("r", encoding="utf-8") as file:
    questions = json.load(file)

assert len(questions) == 30, "Expected 30 questions."

assert len({
    q["question_id"] for q in questions
}) == 30, "Duplicate question IDs."

category_counts = Counter(
    q["category"] for q in questions
)

assert len(category_counts) == 6

assert all(
    count == 5
    for count in category_counts.values()
)

print("Dataset validation: PASSED")


# =====================================================
# INITIALISE SEMANTIC NORMALISER
# =====================================================

normalizer = SemanticQueryExpander(
    terminology=DOMAIN_TERMINOLOGY,
    enable_bpor_terminology=False
)


# =====================================================
# EVALUATE INDIVIDUAL QUESTIONS
# =====================================================

def evaluate_question(item):

    question = item["question"]

    result = normalizer.expand(question)

    actual_query = result["expanded_query"]

    # -------------------------------------------------
    # 1. CANONICAL CONCEPT RECOGNITION
    # -------------------------------------------------

    expected_concepts = to_set(
        item["expected_canonical_concepts"]
    )

    actual_concepts = to_set(
        result.get("canonical_concepts", [])
    )

    true_positives = (
        expected_concepts & actual_concepts
    )

    false_positives = (
        actual_concepts - expected_concepts
    )

    false_negatives = (
        expected_concepts - actual_concepts
    )

    tp = len(true_positives)
    fp = len(false_positives)
    fn = len(false_negatives)

    precision, recall, f1 = calculate_prf(
        tp, fp, fn
    )

    concepts_correct = (
        expected_concepts == actual_concepts
    )

    # -------------------------------------------------
    # 2. QUERY EXPANSION
    # -------------------------------------------------

    expansion_correct = (
        actual_query == item["expected_expanded_query"]
    )

    actual_query_change = (
        actual_query != question
    )

    query_change_correct = (
        actual_query_change
        == item["expected_query_change"]
    )

    original_query_preserved = (
        result["original_query"] == question
    )

    # -------------------------------------------------
    # 3. AMBIGUITY DETECTION
    # -------------------------------------------------

    expected_ambiguity = to_set(
        item["expected_ambiguous_candidates"]
    )

    actual_ambiguity = to_set([
        match["candidate"]
        for match in result.get("ambiguous_terms", [])
    ])

    ambiguity_correct = (
        expected_ambiguity == actual_ambiguity
    )

    ambiguity_tp = len(
        expected_ambiguity & actual_ambiguity
    )

    ambiguity_fp = len(
        actual_ambiguity - expected_ambiguity
    )

    ambiguity_fn = len(
        expected_ambiguity - actual_ambiguity
    )

    # -------------------------------------------------
    # 4. PROTECTED ENTITIES
    # -------------------------------------------------

    expected_entities = item.get(
        "protected_entities", []
    )

    detected_entities = [
        entity["text"]
        for entity in result.get(
            "protected_entities", []
        )
    ]

    expected_entity_keys = {
        entity_key(entity)
        for entity in expected_entities
    }

    detected_entity_keys = {
        entity_key(entity)
        for entity in detected_entities
    }

    protected_detected = sum(
        entity_key(entity) in detected_entity_keys
        for entity in expected_entities
    )

    protected_preserved = sum(
        entity in actual_query
        for entity in expected_entities
    )

    protection_correct = (
        expected_entity_keys == detected_entity_keys
        and protected_preserved == len(expected_entities)
    )

    # -------------------------------------------------
    # 5. FORBIDDEN CANONICAL CONCEPTS
    # -------------------------------------------------

    forbidden_concepts = to_set(
        item.get("forbidden_canonical_concepts", [])
    )

    forbidden_detected = (
        actual_concepts & forbidden_concepts
    )

    forbidden_concepts_correct = (
        len(forbidden_detected) == 0
    )

    # -------------------------------------------------
    # 6. OVERALL QUESTION RESULT
    # -------------------------------------------------

    overall_pass = all([
        concepts_correct,
        expansion_correct,
        ambiguity_correct,
        protection_correct,
        forbidden_concepts_correct,
        query_change_correct,
        original_query_preserved
    ])

    return {
        "question_id": item["question_id"],
        "category": item["category"],
        "question": question,

        "expected_expanded_query":
            item["expected_expanded_query"],

        "actual_expanded_query":
            actual_query,

        "expected_concepts":
            sorted(expected_concepts),

        "actual_concepts":
            sorted(actual_concepts),

        "true_positive_concepts":
            sorted(true_positives),

        "false_positive_concepts":
            sorted(false_positives),

        "false_negative_concepts":
            sorted(false_negatives),

        "tp": tp,
        "fp": fp,
        "fn": fn,

        "concept_precision": precision,
        "concept_recall": recall,
        "concept_f1": f1,

        "concepts_correct":
            concepts_correct,

        "expansion_correct":
            expansion_correct,

        "expected_query_change":
            item["expected_query_change"],

        "actual_query_change":
            actual_query_change,

        "query_change_correct":
            query_change_correct,

        "original_query_preserved":
            original_query_preserved,

        "expected_ambiguity":
            sorted(expected_ambiguity),

        "actual_ambiguity":
            sorted(actual_ambiguity),

        "ambiguity_correct":
            ambiguity_correct,

        "ambiguity_tp": ambiguity_tp,
        "ambiguity_fp": ambiguity_fp,
        "ambiguity_fn": ambiguity_fn,

        "expected_protected_entities":
            expected_entities,

        "detected_protected_entities":
            detected_entities,

        "protected_expected":
            len(expected_entities),

        "protected_detected":
            protected_detected,

        "protected_preserved":
            protected_preserved,

        "protection_correct":
            protection_correct,

        "forbidden_concepts_detected":
            sorted(forbidden_detected),

        "forbidden_concepts_correct":
            forbidden_concepts_correct,

        "overall_pass":
            overall_pass,

        "intent_preservation_manual":
            None,

        "raw_normalisation_result":
            result
    }


# =====================================================
# EXECUTE EVALUATION
# =====================================================

results = []

print("\n=== SEMANTIC NORMALISATION EVALUATION ===")
print(f"Experiment: {EXPERIMENT_NAME}")
print(f"Questions: {len(questions)}")
print(f"Terminology entries: {len(DOMAIN_TERMINOLOGY)}")
print("BPoR terminology enabled: False\n")

for item in questions:

    evaluation = evaluate_question(item)

    results.append(evaluation)

    status = (
        "PASS"
        if evaluation["overall_pass"]
        else "FAIL"
    )

    print(
        f'{evaluation["question_id"]} | '
        f'{evaluation["category"]} | '
        f'{status}'
    )

    if not evaluation["overall_pass"]:

        if evaluation["false_positive_concepts"]:
            print(
                "  False positives:",
                evaluation["false_positive_concepts"]
            )

        if evaluation["false_negative_concepts"]:
            print(
                "  False negatives:",
                evaluation["false_negative_concepts"]
            )

        if not evaluation["expansion_correct"]:
            print("  Incorrect query expansion")

            print(
                "  Expected:",
                evaluation["expected_expanded_query"]
            )

            print(
                "  Actual:",
                evaluation["actual_expanded_query"]
            )

        if not evaluation["ambiguity_correct"]:
            print("  Incorrect ambiguity detection")

            print(
                "  Expected:",
                evaluation["expected_ambiguity"]
            )

            print(
                "  Actual:",
                evaluation["actual_ambiguity"]
            )

        if not evaluation["protection_correct"]:
            print("  Protected entity failure")

            print(
                "  Expected:",
                evaluation["expected_protected_entities"]
            )

            print(
                "  Detected:",
                evaluation["detected_protected_entities"]
            )

        if not evaluation["forbidden_concepts_correct"]:
            print(
                "  Forbidden concepts:",
                evaluation["forbidden_concepts_detected"]
            )


# =====================================================
# AGGREGATE EVALUATION METRICS
# =====================================================

def summarise(rows, category):

    total = len(rows)

    tp = sum(row["tp"] for row in rows)
    fp = sum(row["fp"] for row in rows)
    fn = sum(row["fn"] for row in rows)

    precision, recall, f1 = calculate_prf(
        tp, fp, fn
    )

    ambiguity_precision, ambiguity_recall, ambiguity_f1 = (
        calculate_prf(
            sum(row["ambiguity_tp"] for row in rows),
            sum(row["ambiguity_fp"] for row in rows),
            sum(row["ambiguity_fn"] for row in rows)
        )
    )

    protected_total = sum(
        row["protected_expected"]
        for row in rows
    )

    controls = [
        row for row in rows
        if row["category"] == "control"
    ]

    overlaps = [
        row for row in rows
        if row["category"] == "overlapping_terminology"
    ]

    def accuracy(field):

        return safe_divide(
            sum(bool(row[field]) for row in rows),
            total
        )

    return {
        "category": category,
        "questions": total,

        "concept_tp": tp,
        "concept_fp": fp,
        "concept_fn": fn,

        "concept_precision_micro":
            precision,

        "concept_recall_micro":
            recall,

        "concept_f1_micro":
            f1,

        "concept_exact_match_accuracy":
            accuracy("concepts_correct"),

        "exact_expansion_accuracy":
            accuracy("expansion_correct"),

        "query_change_accuracy":
            accuracy("query_change_correct"),

        "ambiguity_exact_match_accuracy":
            accuracy("ambiguity_correct"),

        "ambiguity_precision_micro":
            ambiguity_precision,

        "ambiguity_recall_micro":
            ambiguity_recall,

        "ambiguity_f1_micro":
            ambiguity_f1,

        "protected_entity_detection_rate":
            safe_divide(
                sum(
                    r["protected_detected"]
                    for r in rows
                ),
                protected_total
            ),

        "protected_entity_preservation_rate":
            safe_divide(
                sum(
                    r["protected_preserved"]
                    for r in rows
                ),
                protected_total
            ),

        "overlap_handling_accuracy":
            safe_divide(
                sum(
                    r["concepts_correct"]
                    and r["expansion_correct"]
                    and r["forbidden_concepts_correct"]
                    for r in overlaps
                ),
                len(overlaps)
            ),

        "unnecessary_expansion_rate":
            safe_divide(
                sum(
                    r["actual_query_change"]
                    for r in controls
                ),
                len(controls)
            ),

        "overall_pass_rate":
            accuracy("overall_pass"),

        "passed_questions":
            sum(r["overall_pass"] for r in rows),

        "failed_questions":
            sum(not r["overall_pass"] for r in rows)
    }


# =====================================================
# OVERALL AND CATEGORY-LEVEL RESULTS
# =====================================================

grouped_results = defaultdict(list)

for row in results:

    grouped_results[row["category"]].append(row)

summary = [
    summarise(results, "OVERALL")
]

for category, rows in grouped_results.items():

    summary.append(
        summarise(rows, category)
    )


# =====================================================
# EXPORT JSON RESULTS
# =====================================================

json_path = (
    OUTPUT_DIR / "semantic_normalisation_results.json"
)

with json_path.open("w", encoding="utf-8") as file:

    json.dump(
        {
            "experiment": EXPERIMENT_NAME,

            "timestamp": datetime.now().isoformat(),

            "configuration": {
                "bpor_terminology_enabled": False,
                "terminology_entries":
                    len(DOMAIN_TERMINOLOGY),
                "total_questions":
                    len(questions)
            },

            "summary": summary,

            "results": results
        },
        file,
        indent=2,
        ensure_ascii=False,
        default=str
    )


# =====================================================
# EXPORT DETAILED CSV
# =====================================================

csv_path = (
    OUTPUT_DIR / "semantic_normalisation_results.csv"
)

csv_rows = []

for row in results:

    csv_row = {}

    for key, value in row.items():

        if key == "raw_normalisation_result":
            continue

        if isinstance(value, (list, dict)):

            value = json.dumps(
                value,
                ensure_ascii=False
            )

        csv_row[key] = value

    csv_rows.append(csv_row)

with csv_path.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=csv_rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(csv_rows)


# =====================================================
# EXPORT SUMMARY CSV
# =====================================================

summary_path = (
    OUTPUT_DIR / "semantic_normalisation_summary.csv"
)

with summary_path.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=summary[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary)


# =====================================================
# PRINT OVERALL SUMMARY
# =====================================================

print("\n=== OVERALL RESULTS ===")

for key, value in summary[0].items():

    if value is None:
        value = "N/A"

    elif isinstance(value, float):
        value = f"{value:.4f}"

    print(f"{key}: {value}")


# =====================================================
# PRINT CATEGORY-LEVEL SUMMARY
# =====================================================

print("\n=== RESULTS BY CATEGORY ===")

for row in summary[1:]:

    print(
        f'{row["category"]}: '
        f'{row["passed_questions"]}/'
        f'{row["questions"]} passed '
        f'({row["overall_pass_rate"]:.2%})'
    )


# =====================================================
# PRINT OUTPUT FILES
# =====================================================

print("\n=== OUTPUT FILES ===")

print(json_path)
print(csv_path)
print(summary_path)

print("\nEvaluation completed.")
